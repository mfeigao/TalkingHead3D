"""yolo_seg.py — Python port of the YOLOv5-seg teeth detector from
guidemiaviewer/web/src/dsd/dsdDetect.js.

Loads `teeth.onnx` (~145 MB, ships with the DSD viewer at
public/dsd/teeth.onnx and on the B2 bucket as
`files.cympha.com/file/Cympha/GuideMia Software/teeth.onnx`) via
onnxruntime, runs letterboxed 640×640 inference, NMS-filters the
prototypical-mask + box output, and returns per-tooth boxes in
original-image-pixel coordinates.

No DSD code is modified — this is a pure port of the detection /
NMS / unletterbox stages from dsdDetect.js (same `conf=0.30`,
`iou=0.45` defaults the DSD JS uses).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

INPUT = 640
# Per-row stride of the YOLOv5-seg output:
#   4 box (cx, cy, w, h) + 1 obj + 1 cls + 32 prototype-mask coefficients = 38
NO = 38

_session: ort.InferenceSession | None = None
_session_path: str | None = None


def _get_session(model_path: Path) -> ort.InferenceSession:
    """Lazy-load the teeth.onnx session (CPU EP, all graph opts)."""
    global _session, _session_path
    p = str(model_path)
    if _session is None or _session_path != p:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _session = ort.InferenceSession(p, opts, providers=["CPUExecutionProvider"])
        _session_path = p
    return _session


def _letterbox(
    img_bgr: np.ndarray, size: int = INPUT, color: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, float, float]:
    """Resize-with-aspect-preserve to fit inside `size×size`, pad with `color`.

    Mirrors the JS `preprocess` in dsdDetect.js: aspect-preserved resize
    + centred padding to 640×640.
    """
    H, W = img_bgr.shape[:2]
    r = min(size / W, size / H)
    nw, nh = round(W * r), round(H * r)
    dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
    out = np.full((size, size, 3), color, dtype=np.uint8)
    rsz = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = int(round(dh))
    left = int(round(dw))
    out[top : top + nh, left : left + nw] = rsz
    return out, r, dw, dh


def _xywh2xyxy(cx: float, cy: float, w: float, h: float) -> list[float]:
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


def _iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    inter = w * h
    aA = (a[2] - a[0]) * (a[3] - a[1])
    aB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aA + aB - inter + 1e-9)


def _nms(out0: np.ndarray, conf: float = 0.30, iou_thr: float = 0.45):
    """Single-class NMS on the YOLOv5-seg output. Returns list of (box, score)."""
    cands: list[tuple[list[float], float]] = []
    for i in range(out0.shape[0]):
        b = out0[i]
        obj = float(b[4])
        if obj < conf:
            continue
        score = obj * float(b[5])
        if score < conf:
            continue
        cands.append((_xywh2xyxy(float(b[0]), float(b[1]), float(b[2]), float(b[3])), score))
    cands.sort(key=lambda x: -x[1])
    keep: list[tuple[list[float], float]] = []
    dead = [False] * len(cands)
    for i, (bi, si) in enumerate(cands):
        if dead[i]:
            continue
        keep.append((bi, si))
        if len(keep) >= 1000:
            break
        for j in range(i + 1, len(cands)):
            if not dead[j] and _iou(bi, cands[j][0]) > iou_thr:
                dead[j] = True
    return keep


def detect_teeth_boxes(
    img_bgr: np.ndarray,
    model_path: Path | str,
    conf: float = 0.30,
    iou_thr: float = 0.45,
) -> list[tuple[float, float, float, float, float]]:
    """Detect per-tooth boxes in ORIGINAL-image-pixel coordinates.

    Returns list of (x1, y1, x2, y2, score) tuples.
    """
    sess = _get_session(Path(model_path))
    H0, W0 = img_bgr.shape[:2]
    img, r, dw, dh = _letterbox(img_bgr)
    # BGR uint8 → RGB float32 [0,1] CHW NCHW
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = rgb.transpose(2, 0, 1)[None, ...]
    out = sess.run(None, {sess.get_inputs()[0].name: chw})
    out0 = out[0][0]  # (n_candidates, NO=38)
    kept = _nms(out0, conf, iou_thr)
    boxes: list[tuple[float, float, float, float, float]] = []
    for (x1, y1, x2, y2), score in kept:
        # unletterbox: subtract pad, divide by scale, clip to image bounds
        ox1 = max(0.0, min(W0, (x1 - dw) / r))
        oy1 = max(0.0, min(H0, (y1 - dh) / r))
        ox2 = max(0.0, min(W0, (x2 - dw) / r))
        oy2 = max(0.0, min(H0, (y2 - dh) / r))
        if ox2 > ox1 and oy2 > oy1:
            boxes.append((float(ox1), float(oy1), float(ox2), float(oy2), float(score)))
    return boxes


def boxes_to_pixel_mask(
    boxes: list[tuple[float, float, float, float, float]],
    height: int,
    width: int,
) -> np.ndarray:
    """Union all detected box interiors into a single binary mask (uint8 0/255)."""
    out = np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2, _ in boxes:
        ix1 = max(0, int(round(x1)))
        iy1 = max(0, int(round(y1)))
        ix2 = min(width, int(round(x2)))
        iy2 = min(height, int(round(y2)))
        if ix2 > ix1 and iy2 > iy1:
            out[iy1:iy2, ix1:ix2] = 255
    return out


def dsd_detect_teeth(
    bgr_img: np.ndarray,
    teeth_onnx_path,
    sam_segment_fn,
    photo_pil,
    meta,
    lm3d,
    *,
    yolo_crop_xyxy: tuple[int, int, int, int] | None = None,
    conf: float = 0.30,
    iou_thr: float = 0.45,
    min_area_frac: float = 0.0008,
    max_area_frac: float = 0.15,
    max_grow: int = 3,
):
    """Faithful port of dsdDetect.js detectTeethCore — runs YOLOv5-seg →
    per-tooth MobileSAM → multi-source label-image resolution → BFS gap
    fill → per-tooth contour. Returns the per-tooth label image (int32
    of shape H×W; 0 = background, 1..N = tooth labels) so downstream
    code can extract per-tooth masks WITHOUT overlap.

    No "smart" overlap merging or other coverups: pixels go FIRST-COME-
    FIRST-SERVED to the tooth whose YOLO detection has the highest
    confidence. Lower-confidence detections get only the pixels they
    claim that aren't already taken — overlap is structurally
    impossible in the output.

    Args:
      bgr_img: HxWx3 BGR full image (numpy uint8).
      teeth_onnx_path: path to teeth.onnx (YOLOv5-seg).
      sam_segment_fn: project's `_sam_segment_teeth(img, meta, lm3d, box_override_px=...)`.
      photo_pil, meta, lm3d: passed through to sam_segment_fn unchanged.

    Returns:
      (label_image, boxes, scores):
        label_image: (H, W) int32; 0 = background, k = tooth k
        boxes: list of YOLO boxes (x1,y1,x2,y2) for tooth k=1..N
        scores: list of YOLO confidence scores for tooth k=1..N
    """
    import cv2 as _cv2

    H0, W0 = bgr_img.shape[:2]

    # 1. YOLO on the mouth-ROI crop (so teeth occupy enough of the
    #    640-letterbox input for the detector to fire at every tooth).
    if yolo_crop_xyxy is not None:
        cx0, cy0, cx1, cy1 = yolo_crop_xyxy
        crop = bgr_img[cy0:cy1, cx0:cx1]
        boxes_in_crop = detect_teeth_boxes(crop, teeth_onnx_path, conf=conf, iou_thr=iou_thr)
        boxes = [(x1 + cx0, y1 + cy0, x2 + cx0, y2 + cy0, s) for x1, y1, x2, y2, s in boxes_in_crop]
        # Min/max area thresholds use the CROP area (= the area the detector
        # operated on) — same as dsdDetect.js's convention.
        crop_area = (cx1 - cx0) * (cy1 - cy0)
        min_area = crop_area * min_area_frac
        max_area = crop_area * max_area_frac
    else:
        boxes = detect_teeth_boxes(bgr_img, teeth_onnx_path, conf=conf, iou_thr=iou_thr)
        min_area = W0 * H0 * min_area_frac
        max_area = W0 * H0 * max_area_frac
    if not boxes:
        return np.zeros((H0, W0), dtype=np.int32), [], []

    # 2. Per-box MobileSAM call. Each mask: largestComponent + area filter.
    #    Assign pixels to the FIRST tooth that claims them (= highest-conf wins).
    label_img = np.zeros((H0, W0), dtype=np.int32)
    kept_boxes: list[tuple[float, float, float, float]] = []
    kept_scores: list[float] = []
    next_label = 0
    for x1, y1, x2, y2, score in boxes:
        sam_result = sam_segment_fn(
            photo_pil, meta, lm3d, box_override_px=(x1, y1, x2, y2),
        )
        if sam_result is None:
            continue
        mask, _ = sam_result
        # largestComponent — drop SAM specks
        from mask_helpers import largest_component_4conn  # type: ignore
        clean = largest_component_4conn(mask)
        area = int((clean > 0).sum())
        if area < min_area or area > max_area:
            continue
        # First-come pixel claim. labels[p] = 0 → unclaimed → assign.
        next_label += 1
        unclaimed = (clean > 0) & (label_img == 0)
        label_img[unclaimed] = next_label
        kept_boxes.append((x1, y1, x2, y2))
        kept_scores.append(float(score))

    if next_label == 0:
        return label_img, [], []

    # 3. Multi-source BFS gap fill — each tooth label grows into adjacent
    #    tooth-LIKE, unclaimed pixels up to max_grow steps. Identical to
    #    dsdDetect.js `gapFill` (it admits only "toothLikeMask" pixels).
    from mask_helpers import tooth_like_mask_hsv  # type: ignore
    tl = tooth_like_mask_hsv(bgr_img)
    # Each BFS step: dilate any-labeled mask, admit only newly-touched
    # unclaimed-tooth-like pixels. The dilated label propagates from each
    # neighbour separately so two labels can't merge into one.
    for step in range(max_grow):
        if not (label_img > 0).any():
            break
        # For each direction (4-conn), shift labels and admit pixels
        # that are unclaimed AND tooth-like AND adjacent to a label.
        # Process in a way that two labels can't claim the SAME pixel
        # in the same step (each pixel gets at most one shift's claim).
        unclaimed = (label_img == 0) & (tl > 0)
        if not unclaimed.any():
            break
        admitted = np.zeros_like(label_img)
        # shift up (label at y+1 grows up)
        admitted[:-1] = np.where(
            (admitted[:-1] == 0) & unclaimed[:-1] & (label_img[1:] > 0),
            label_img[1:], admitted[:-1])
        # shift down
        admitted[1:] = np.where(
            (admitted[1:] == 0) & unclaimed[1:] & (label_img[:-1] > 0),
            label_img[:-1], admitted[1:])
        # shift left
        admitted[:, :-1] = np.where(
            (admitted[:, :-1] == 0) & unclaimed[:, :-1] & (label_img[:, 1:] > 0),
            label_img[:, 1:], admitted[:, :-1])
        # shift right
        admitted[:, 1:] = np.where(
            (admitted[:, 1:] == 0) & unclaimed[:, 1:] & (label_img[:, :-1] > 0),
            label_img[:, :-1], admitted[:, 1:])
        new_assignments = (admitted != 0) & (label_img == 0)
        if not new_assignments.any():
            break
        label_img[new_assignments] = admitted[new_assignments]

    # FINAL PASS: drop sliver labels left over from overlapping detections.
    # When two YOLO boxes overlap heavily and the lower-conf box loses all
    # its meaningful pixels to the higher-conf box, what remains is a
    # narrow strip of unclaimed pixels at the boundary — a degenerate
    # tooth. Same cleanup DSD does via "if (localContour.length < 8)
    # continue;" — but here we drop labels whose final claimed area is
    # below the same min_area threshold.
    final_boxes: list[tuple[float, float, float, float]] = []
    final_scores: list[float] = []
    new_label = 0
    clean_img = np.zeros_like(label_img)
    for old_lab in range(1, next_label + 1):
        px = (label_img == old_lab)
        area = int(px.sum())
        if area < min_area:
            continue
        new_label += 1
        clean_img[px] = new_label
        # original kept_boxes/scores are in detection order = label order
        if old_lab <= len(kept_boxes):
            final_boxes.append(kept_boxes[old_lab - 1])
            final_scores.append(kept_scores[old_lab - 1])
    return clean_img, final_boxes, final_scores


def sam_per_tooth_masks(
    bgr_img,
    boxes,
    sam_segment_fn,
    photo_pil,
    meta,
    lm3d,
    min_box_px: int = 40,
):
    """For each YOLO box, run MobileSAM with that box as the prompt and
    return per-tooth binary masks (each shape H×W uint8 0/255).

    Args:
      bgr_img: numpy HxWx3 BGR (used only for shape info / fallback).
      boxes:   list of (x1, y1, x2, y2, score) — full-image pixel coords.
      sam_segment_fn: the project's `_sam_segment_teeth(img, meta, lm3d,
                      box_override_px=...)` callable.
      photo_pil: the PIL Image (as required by sam_segment_fn).
      meta, lm3d: passed through unchanged to sam_segment_fn.
      min_box_px: skip very small boxes (likely false detections).

    Returns:
      list of (mask, box, score) tuples. mask is uint8 0/255 HxW; box is
      the YOLO box (x1, y1, x2, y2); score is the YOLO confidence.
    """
    out = []
    for box in boxes:
        x1, y1, x2, y2, score = box
        if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
            continue
        sam_result = sam_segment_fn(
            photo_pil, meta, lm3d,
            box_override_px=(x1, y1, x2, y2),
        )
        if sam_result is None:
            continue
        mask, _ = sam_result
        # If SAM returned an empty mask (rare but possible), skip.
        if not mask.any():
            continue
        out.append((mask, (x1, y1, x2, y2), score))
    return out
