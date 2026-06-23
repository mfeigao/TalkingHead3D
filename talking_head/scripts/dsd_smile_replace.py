"""DSD smile-replacement stage.

Warps a `DSDHelper` retracted-teeth clinical photo into the source
talking-head photo's coordinate frame so its teeth bbox aligns with
the source teeth bbox, then composites the result.

This is a pipeline STAGE (not an in-place hack). It reads two photos
and writes ONE output. The downstream `15_build_mouth_meshes.py`
consumes that output via the `--teeth-photo-override` flag, gated
by `99_build_prayer_video.py` based on whether a DSDHelper photo
exists in the input dir.

Workflow:
  1. Load both photos.
  2. Detect teeth bboxes on each via YOLOv5-seg (port from DSD).
  3. Compute affine transform (scale + translate) so the DSDHelper
     teeth bbox center + size matches the source teeth bbox.
  4. Warp DSDHelper at the same resolution as the source.
  5. Composite: where the warp has valid pixels (with 3 px erosion
     to avoid the warp's black-edge seam), use the warped helper;
     elsewhere preserve the source photo (lip / face skin / etc.).
  6. Save the composite to --output.

CLI:
  python dsd_smile_replace.py \\
      --input-dir "InputPicturesForPrototype - 2" \\
      --dsd-helper DSDHelper.jpg \\
      --source mouth_showing_teeth.jpg \\
      --output prototype/output/track2/lips_parted_dsd_replaced.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_seg import detect_teeth_boxes  # type: ignore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEETH_ONNX = Path(
    "D:/PIEDEV/React_VTK_Viewer/guidemiaviewer/web/public/dsd/teeth.onnx"
)


def teeth_bbox(
    bgr_img: np.ndarray, teeth_onnx: Path, label: str
) -> tuple[float, float, float, float]:
    """Run YOLO on the full image and return the union bbox of all teeth boxes.

    Suitable for a DSDHelper-style retracted close-up where the mouth
    fills the frame.
    """
    boxes = detect_teeth_boxes(bgr_img, teeth_onnx, conf=0.30, iou_thr=0.45)
    if not boxes:
        raise RuntimeError(f"YOLO found no teeth in {label}")
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    print(
        f"  [{label}] {len(boxes)} teeth boxes -> union "
        f"({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})  "
        f"size {x2 - x1:.0f}x{y2 - y1:.0f}"
    )
    return x1, y1, x2, y2


def teeth_bbox_on_mouth_roi(
    bgr_img: np.ndarray, teeth_onnx: Path, label: str
) -> tuple[float, float, float, float]:
    """For a full-face source photo, crop to a generous mouth ROI
    (central-lower 1/3 in portrait, central-mid 1/3 in landscape) before
    YOLO so the teeth occupy enough of the 640-letterbox input.
    """
    H, W = bgr_img.shape[:2]
    if H > W:  # portrait
        rx0 = int(W * 0.30)
        rx1 = int(W * 0.70)
        ry0 = int(H * 0.55)
        ry1 = int(H * 0.75)
    else:  # landscape
        rx0 = int(W * 0.35)
        rx1 = int(W * 0.65)
        ry0 = int(H * 0.55)
        ry1 = int(H * 0.75)
    crop = bgr_img[ry0:ry1, rx0:rx1]
    boxes = detect_teeth_boxes(crop, teeth_onnx, conf=0.30, iou_thr=0.45)
    if not boxes:
        raise RuntimeError(f"YOLO found no teeth in {label} (mouth ROI crop)")
    boxes_full = [
        (x1 + rx0, y1 + ry0, x2 + rx0, y2 + ry0, s)
        for x1, y1, x2, y2, s in boxes
    ]
    x1 = min(b[0] for b in boxes_full)
    y1 = min(b[1] for b in boxes_full)
    x2 = max(b[2] for b in boxes_full)
    y2 = max(b[3] for b in boxes_full)
    print(
        f"  [{label}] {len(boxes_full)} teeth boxes -> union "
        f"({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})  "
        f"size {x2 - x1:.0f}x{y2 - y1:.0f}"
    )
    return x1, y1, x2, y2


def warp_dsd_helper_to_source(
    source_bgr: np.ndarray,
    dsd_bgr: np.ndarray,
    teeth_onnx: Path,
) -> np.ndarray:
    """Returns the composite: warped DSDHelper teeth pasted into the
    source photo's pixel frame, with the source's face / lip /
    background preserved outside the teeth region."""
    src_H, src_W = source_bgr.shape[:2]
    print(f"  source: {src_W}x{src_H}")
    print(f"  dsd helper: {dsd_bgr.shape[1]}x{dsd_bgr.shape[0]}")
    print("  Running YOLO on SOURCE photo (mouth ROI) ...")
    src_bbox = teeth_bbox_on_mouth_roi(source_bgr, teeth_onnx, "SOURCE")
    print("  Running YOLO on DSD HELPER (full image) ...")
    dsd_bbox = teeth_bbox(dsd_bgr, teeth_onnx, "DSD")

    ox1, oy1, ox2, oy2 = src_bbox
    dx1, dy1, dx2, dy2 = dsd_bbox
    ow, oh = ox2 - ox1, oy2 - oy1
    dw, dh = dx2 - dx1, dy2 - dy1
    sx = ow / max(dw, 1e-6)
    sy = oh / max(dh, 1e-6)
    s = (sx + sy) / 2.0
    ocx, ocy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
    dcx, dcy = (dx1 + dx2) / 2, (dy1 + dy2) / 2
    tx = ocx - s * dcx
    ty = ocy - s * dcy
    M = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float32)
    print(
        f"  affine: scale={s:.3f}, translate=({tx:.0f}, {ty:.0f})  "
        f"DSD teeth center ({dcx:.0f}, {dcy:.0f}) -> source ({ocx:.0f}, {ocy:.0f})"
    )

    warped = cv2.warpAffine(
        dsd_bgr, M, (src_W, src_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    # Mask of valid (non-black-border) warped pixels, eroded by 3 px
    # to avoid sampling the warp's edge-interpolated black seam.
    nonzero = (warped.sum(axis=2) > 0).astype(np.uint8) * 255
    nonzero = cv2.erode(
        nonzero, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=2,
    )
    result = source_bgr.copy()
    valid = nonzero > 0
    result[valid] = warped[valid]
    return result, src_bbox


def main() -> int:
    p = argparse.ArgumentParser(description="DSD smile-replacement stage")
    p.add_argument(
        "--input-dir", type=Path,
        default=ROOT / "InputPicturesForPrototype - 2",
        help="Directory containing the source talking-head photos.",
    )
    p.add_argument(
        "--source", type=str, default="mouth_showing_teeth.jpg",
        help="Source talking-head photo filename inside --input-dir "
             "(the lips_parted role photo).",
    )
    p.add_argument(
        "--dsd-helper", type=str, default="DSDHelper.jpg",
        help="Retracted-teeth clinical photo filename inside --input-dir.",
    )
    p.add_argument(
        "--output", type=Path,
        default=ROOT / "prototype" / "output" / "track2"
                / "lips_parted_dsd_replaced.jpg",
        help="Path to write the composite image.",
    )
    p.add_argument(
        "--teeth-onnx", type=Path, default=DEFAULT_TEETH_ONNX,
        help="Path to YOLOv5-seg teeth.onnx (from the DSD viewer repo).",
    )
    p.add_argument(
        "--save-diag-crop", action="store_true",
        help="Also save a diagnostic crop around the source teeth bbox "
             "to <output>.diag.png.",
    )
    args = p.parse_args()

    src_path = args.input_dir / args.source
    dsd_path = args.input_dir / args.dsd_helper
    if not src_path.exists():
        print(f"[err] source not found: {src_path}")
        return 1
    if not dsd_path.exists():
        print(f"[err] dsd helper not found: {dsd_path}")
        return 1
    if not args.teeth_onnx.exists():
        print(f"[err] teeth.onnx not found: {args.teeth_onnx}")
        return 1

    source_bgr = cv2.imread(str(src_path))
    dsd_bgr = cv2.imread(str(dsd_path))
    print(f"Source:    {src_path}")
    print(f"DSDHelper: {dsd_path}")

    result, src_bbox = warp_dsd_helper_to_source(
        source_bgr, dsd_bgr, args.teeth_onnx,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), result)
    print(f"\n[ok] wrote {args.output}")

    if args.save_diag_crop:
        ox1, oy1, ox2, oy2 = src_bbox
        diag = result[
            int(oy1 - 100):int(oy2 + 100),
            int(ox1 - 100):int(ox2 + 100),
        ]
        diag_path = args.output.with_suffix(".diag.png")
        cv2.imwrite(str(diag_path), diag)
        print(f"[ok] diag crop -> {diag_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
