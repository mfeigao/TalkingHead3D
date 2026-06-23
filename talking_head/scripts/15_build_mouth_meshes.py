"""Build three textured planar meshes for the inside of the mouth:

  - upper_teeth: behind the upper lip, attached to the skull
  - lower_teeth: behind the lower lip, attached to the JAW (drops with mouth_open)
  - mouth_interior: behind both arches, the dark cavity

Inputs come from photos + landmarks we already have in the head bundle:

  - upper / lower teeth textures come from mouth_showing_teeth.jpg
    (the lips-parted source, with the teeth visible between the lips).
    The MediaPipe inner-lip landmark bounding box defines the 2D crop.
  - mouth_interior texture comes from mouth_wideopen.jpg (the same photo
    that drives the mouth_open morph). When the mouth is wide open the
    interior is fully visible.

Each region is turned into a SUBDIVIDED planar quad (a regular grid of
verts in the X-Y plane at a chosen Z) with per-vertex colors sampled
from the cropped texture. Per-vertex colors integrate naturally with
the existing rig (which already uses base_colors) — no shader changes
needed.

The renderer (13_render_frames.py) will:
  - concatenate these verts/triangles/colors onto the rig at load time
    (handled by 12_morph_rig.py — this script just emits the .npz)
  - drive the LOWER_TEETH region with `mouth_open` weight (translate
    those verts down by JAW_DROP_MM * mouth_open_weight)
  - apply the same head_weight = 1 (all in HEAD region) so they rotate
    with the head

The bundle's `tpsLandmarks3D` are in mesh-space (mm), with the same
coordinate system as base_points. Conversion 3D ↔ 2D image pixel:
  image_px = cx + mesh_X / scalePixToMm
  image_py = cy - mesh_Y / scalePixToMm   (image Y is down, mesh Y is up)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "InputPicturesForPrototype"
BUNDLE_PATH = INPUT_DIR / "head_meshes.json"

OUT_DIR = ROOT / "prototype" / "output" / "track2"
OUT_NPZ = OUT_DIR / "mouth_meshes.npz"

# MediaPipe FaceMesh inner-lip landmark indices. These four corners
# define the 2D and 3D bounding box of the inner mouth.
INNER_LIP_LEFT = 308          # left mouth corner (subject's left = camera right)
INNER_LIP_RIGHT = 78           # right mouth corner
UPPER_INNER_MIDLINE = 13       # midpoint of upper inner lip
LOWER_INNER_MIDLINE = 14       # midpoint of lower inner lip

# Per-vertex colors mean each vert IS a "texel," so the grid determines
# the effective texture resolution. We target ~0.35 mm vert spacing in
# BOTH axes — finer than a pixel at our render resolution, so teeth +
# interior look sharp. Grids are aspect-matched to each quad's bbox so
# the texture isn't stretched (a 65 × 11 mm teeth strip uses ~186 × 31
# verts, not a uniform 192 × 96 that would over-sample the short axis).
TARGET_VERT_SPACING_MM = 0.2   # ~24k verts per quad — uses ~50% of source pixels.
                               # Lower = sharper but more verts. 0.1 = native source res.
GRID_NX_DEFAULT = 192   # fallback only — actual grids per quad below
GRID_NY_DEFAULT = 96


def _aspect_grid(x_range_mm: float, y_range_mm: float) -> tuple[int, int]:
    """Pick (nx, ny) so vert spacing is ~TARGET_VERT_SPACING_MM in both
    axes. Caps each dim to [16, 256] to keep total verts bounded."""
    nx = max(16, min(256, int(round(x_range_mm / TARGET_VERT_SPACING_MM))))
    ny = max(16, min(256, int(round(y_range_mm / TARGET_VERT_SPACING_MM))))
    return nx, ny

# Z offsets behind the lip plane. Negative = further from camera.
# (Mesh +Z is toward the camera; the face sits around Z ≈ 0 to +35 mm.)
# Pushed deeper than the original -8 / -18 so the planar quads stay
# safely BEHIND the head mesh's lip-corner verts even when the patient's
# dental arch is strongly curved (incisors near the lip, canines/molars
# much further back). A flat quad can't model arch curvature directly,
# but sitting deeper means the lip-rim verts always occlude the quad
# corners — no more teeth fragments poking out at the mouth corners.
UPPER_TEETH_Z_OFFSET = -18.0      # behind the upper inner-lip line (V109).
                                   # Teeth visible through the cut lip hole.
                                  # 3 mm further back vs -15 to read as deeper
                                  # in the mouth (less coplanar with the lip).
LOWER_TEETH_Z_OFFSET = -22.0      # 4 mm further back than upper. User report:
                                  # 3 mm offset still felt coplanar at our
                                  # camera distance — 4 mm reads clearly.
# Bite-close shift: input photo has lips parted (teeth visible) so the
# upper and lower segments end up too far apart in Y. Shift each side
# toward the bite line so the rendered teeth read as anatomically
# at-rest — NOT fully articulated (the natural at-rest position has
# a small occlusal gap, ~1 mm each side, not edge-to-edge contact).
# Shift formula: max(0, (photo_gap - REST_OCCLUSAL_GAP_MM) / 2)
# Texture sampling is done on the ORIGINAL (un-shifted) quad so the
# visible pixels stay correct; only the 3D placement moves.
BITE_CLOSE_SHIFT_MM = 0.0      # floor — set to 0 so adaptive can compute
                                # smaller shifts when gap is small
REST_OCCLUSAL_GAP_MM = 0.0     # was 2.0 — gap was hiding the lower teeth
                                # behind the lower lip at moderate jaw drop.
                                # With MOUTH_OPEN_FACTOR=1, lower teeth need
                                # to start AT the bite line so they're
                                # visible as soon as the jaw moves.
INTERIOR_Z_OFFSET = -32.0         # well behind the teeth plane

# Lateral / vertical padding (in mm) added around the landmark bbox so
# we capture a sliver of gum / lip-interior outside the strict tooth
# polygon — keeps the quad edges from cutting off mid-tooth.
TEETH_PAD_MM = 1.5
# Interior quad needs to extend PAST both teeth quads (laterally and
# vertically) so the lip-cut HOLE in the face mesh is fully covered.
# Without a margin, the lateral corners of the lip-cut HOLE expose the
# void behind the meshes — visible as a dark patch at the mouth corners.
INTERIOR_PAD_MM = 5.0


# Optional override map: role -> absolute path. Populated from CLI in
# main(). When a role is keyed here, _load_photo_meta() reads pixels
# from the override path instead of bundle/<filename>, but keeps the
# bundle's meta (landmarks, dimensions) intact. The override image
# MUST match the bundle photo's dimensions exactly — landmarks are in
# pixel coords against those dimensions.
_PHOTO_PATH_OVERRIDES: dict[str, Path] = {}


def _load_photo_meta(bundle: dict, role: str) -> tuple[Image.Image, dict, np.ndarray]:
    """Returns (PIL image, photo meta dict, landmarks_3d as (N,3) array)."""
    photo = next(p for p in bundle["photos"] if p["role"] == role)
    meta = photo["meta"]
    override = _PHOTO_PATH_OVERRIDES.get(role)
    src_path = override if override is not None else INPUT_DIR / meta["filename"]
    img = Image.open(src_path).convert("RGB")
    if img.size != (meta["imageW"], meta["imageH"]):
        raise RuntimeError(
            f"[{role}] override image {src_path} size {img.size} does not "
            f"match bundle dims ({meta['imageW']}, {meta['imageH']}). "
            f"DSD smile-replace must preserve source pixel dimensions."
        )
    if override is not None:
        print(f"  [override] {role}: {src_path}")
    lm3d = np.array(meta["tpsLandmarks3D"], dtype=np.float32)
    return img, meta, lm3d


# MobileSAM ONNX paths (same weights the viewer uses for DSD).
_SAM_ENC_PATH = ROOT_FOR_MODELS = Path(__file__).resolve().parents[2] / "models" / "mobilesam_encoder.onnx"
_SAM_DEC_PATH = Path(__file__).resolve().parents[2] / "models" / "mobilesam_decoder.onnx"
_SAM_SZ = 1024
_SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_SAM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def _sam_segment_teeth(
    img: Image.Image, meta: dict, lm3d: np.ndarray,
    prior_mask_full: np.ndarray | None = None,
    box_override_px: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Run MobileSAM on the teeth photo.

    Default box prompt = the inner-lip bounding box from the lip
    landmarks. Override (`box_override_px`) with a tighter, teeth-
    specific box (e.g. union of per-tooth YOLOv5 boxes) to localise
    SAM onto just the teeth extent and exclude lateral dark corners.

    `prior_mask_full` (optional): a full-image-size uint8 0/255 binary
    mask passed to SAM as a `mask_input` prior. Used when we want SAM
    to refine a hint mask (e.g., union of YOLOv5-seg per-tooth boxes)
    rather than starting from box-only.

    Returns (mask uint8 0/255 of shape (H, W), box_px (x0,y0,x1,y1)) or
    None if models aren't available.
    """
    if not _SAM_ENC_PATH.exists() or not _SAM_DEC_PATH.exists():
        return None
    try:
        import onnxruntime as ort
    except Exception:
        return None
    import cv2  # local import — only used in SAM path

    # Image as BGR uint8.
    arr = np.asarray(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    H0, W0 = bgr.shape[:2]

    # Inner-lip bbox in image pixels via meta.scalePixToMm.
    scale_px = float(meta["scalePixToMm"])
    cx = float(meta["cx"])
    cy = float(meta["cy"])
    if box_override_px is not None:
        box_px = tuple(float(v) for v in box_override_px)  # type: ignore[assignment]
    else:
        inner_pts = lm3d[[INNER_LIP_LEFT, INNER_LIP_RIGHT,
                          UPPER_INNER_MIDLINE, LOWER_INNER_MIDLINE]]
        inner_px = np.column_stack([
            cx + inner_pts[:, 0] / scale_px,
            cy - inner_pts[:, 1] / scale_px,
        ])
        x_min_p, y_min_p = inner_px.min(axis=0)
        x_max_p, y_max_p = inner_px.max(axis=0)
        box_px = (float(x_min_p), float(y_min_p), float(x_max_p), float(y_max_p))

    # Preprocess image for SAM: resize longest side to 1024, normalize, pad.
    scale = _SAM_SZ / max(W0, H0)
    rw, rh = round(W0 * scale), round(H0 * scale)
    resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    rgb_norm = (cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
                - _SAM_MEAN) / _SAM_STD
    padded = np.zeros((_SAM_SZ, _SAM_SZ, 3), dtype=np.float32)
    padded[:rh, :rw] = rgb_norm
    chw = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)

    enc = ort.InferenceSession(str(_SAM_ENC_PATH),
                                providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(_SAM_DEC_PATH),
                                providers=["CPUExecutionProvider"])
    embeddings = enc.run(None, {"image": chw})[0]

    pc = np.array([[
        [box_px[0] * scale, box_px[1] * scale],
        [box_px[2] * scale, box_px[3] * scale],
    ]], dtype=np.float32)
    pl = np.array([[2.0, 3.0]], dtype=np.float32)

    # Build SAM mask_input prior from `prior_mask_full` if provided.
    # SAM's decoder expects a 256×256 LOGIT-space mask aligned with the
    # SAM internal coordinate frame (= the same top-left-padded 1024×1024
    # space used for the encoded image). We resize the full-image binary
    # mask using the same `scale` factor, place it at the top-left of a
    # 1024×1024 canvas, then downsample to 256×256 and convert to logits
    # (high positive value where mask is set, high negative where unset).
    mask_input_arr = np.zeros((1, 1, 256, 256), dtype=np.float32)
    has_mask_input = np.zeros((1,), dtype=np.float32)
    if prior_mask_full is not None and prior_mask_full.any():
        bin_mask = (prior_mask_full > 0).astype(np.uint8)
        resized_mask = cv2.resize(bin_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
        padded_mask = np.zeros((_SAM_SZ, _SAM_SZ), dtype=np.uint8)
        padded_mask[:rh, :rw] = resized_mask
        mask256 = cv2.resize(padded_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        # Logits: ±20 with sign according to mask membership.
        mask_logit = (mask256.astype(np.float32) * 2.0 - 1.0) * 20.0
        mask_input_arr[0, 0] = mask_logit
        has_mask_input[0] = 1.0

    mask_logits = dec.run(None, {
        "image_embeddings": embeddings,
        "point_coords": pc,
        "point_labels": pl,
        "mask_input": mask_input_arr,
        "has_mask_input": has_mask_input,
        "orig_im_size": np.array([H0, W0], dtype=np.float32),
    })[0]
    mask = (mask_logits[0, 0] > 0).astype(np.uint8) * 255
    return mask, box_px


def _bite_gap_bounds_py(
    mask: np.ndarray, bgr_img: np.ndarray,
    brightness_frac: float = 0.65,
) -> tuple[int, int] | None:
    """Locate the bite-gap dark band INSIDE the SAM tooth mask. Returns
    (gap_top_py, gap_bot_py) in image pixels — the Y range of the dark
    band (median across columns with a detectable gap). gap_top_py is
    BELOW the last upper-tooth pixel; gap_bot_py is ABOVE the first
    lower-tooth pixel. Use these as bounds for the UPPER and LOWER
    teeth quads so neither samples the dark bite-line pixels.
    """
    import cv2 as _cv2
    gray = _cv2.cvtColor(bgr_img, _cv2.COLOR_BGR2GRAY)
    gap_tops: list[int] = []
    gap_bots: list[int] = []
    for col_x in range(mask.shape[1]):
        col_mask = mask[:, col_x] > 0
        if col_mask.sum() < 10:
            continue
        rows = np.where(col_mask)[0]
        col_b = gray[rows, col_x]
        if col_b.max() == 0:
            continue
        thresh = col_b.max() * brightness_frac
        bright = (col_b >= thresh).astype(np.int8)
        diffs = np.diff(bright)
        dim_starts = np.where(diffs == -1)[0] + 1
        dim_ends = np.where(diffs == 1)[0]
        for s, e in zip(dim_starts, dim_ends):
            if e - s + 1 > 5:  # min meaningful gap
                gap_tops.append(int(rows[s]))
                gap_bots.append(int(rows[e]))
                break
    if not gap_tops:
        return None
    return int(np.median(gap_tops)), int(np.median(gap_bots))


def _max_dark_band_within_mask(
    mask: np.ndarray, bgr_img: np.ndarray,
    brightness_frac: float = 0.65,
) -> tuple[float, float, float]:
    """For each column inside the SAM tooth mask, look at the brightness
    profile and find the longest dim run flanked by bright runs (= bite
    gap). Returns (max_gap_len_px, median_top_row_px, median_bot_row_px)
    across the columns that have a gap — the top row is the actual
    upper-teeth incisal edge in the photo, and the bottom row is the
    lower-teeth incisal edge."""
    import cv2  # local import — same as elsewhere in this file
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    max_gap = 0
    tops: list[int] = []
    bots: list[int] = []
    for col_x in range(mask.shape[1]):
        col_mask = mask[:, col_x] > 0
        if col_mask.sum() < 10:
            continue
        rows = np.where(col_mask)[0]
        col_b = gray[rows, col_x]
        if col_b.max() == 0:
            continue
        thresh = col_b.max() * brightness_frac
        bright = (col_b >= thresh).astype(np.int8)
        diffs = np.diff(bright)
        dim_starts = np.where(diffs == -1)[0] + 1
        dim_ends = np.where(diffs == 1)[0]
        for s, e in zip(dim_starts, dim_ends):
            gap_len = int(e - s + 1)
            if gap_len > max_gap:
                max_gap = gap_len
            # Record the gap top/bot row IN IMAGE COORDS — `s` and `e`
            # are indices into the masked-row array, not image rows.
            tops.append(int(rows[s]))
            bots.append(int(rows[e]))
    if not tops:
        return float(max_gap), 0.0, 0.0
    return (
        float(max_gap),
        float(np.median(tops)),
        float(np.median(bots)),
    )


def _split_teeth_mask_into_upper_lower(
    sam_mask: np.ndarray, bgr_img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split a combined SAM teeth mask into two semantic sub-masks
    (upper, lower) by finding the per-column bite line (the darkest
    row in each column of the mask) and assigning each pixel based on
    which side of the bite-line curve it falls on.

    The bite line is a CURVE (per-column Y), not a single horizontal
    row. It can follow the dental arch, tilt, or be asymmetric.

    Returns (upper_mask, lower_mask) both shape == sam_mask.shape,
    uint8 0/255. Returns None if the photo doesn't have a usable bite
    gap signal — caller should fall back.
    """
    import cv2
    ys, xs = np.where(sam_mask > 0)
    if len(ys) == 0:
        return None
    y_top, y_bot = int(ys.min()), int(ys.max())
    x_left, x_right = int(xs.min()), int(xs.max())
    mask_h = max(1, y_bot - y_top)
    mask_w = max(1, x_right - x_left)

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Sentinel for non-mask pixels — high value so they don't win the
    # per-column argmin search.
    masked_gray = np.where(sam_mask > 0, gray, 1e6)

    # Per-column bite-line Y: for each column inside the SAM mask, find
    # the darkest row among rows belonging to the mask, restricted to
    # the middle 60% of that column's mask extent (so we don't pick the
    # upper gum line or the lower jaw line as the bite line).
    H, W = sam_mask.shape
    bite_y = np.full(W, -1, dtype=np.int32)
    for cx in range(x_left, x_right + 1):
        col = sam_mask[:, cx] > 0
        if col.sum() < 5:
            continue
        rows_in_mask = np.where(col)[0]
        cy_top = int(rows_in_mask.min())
        cy_bot = int(rows_in_mask.max())
        cy_h = cy_bot - cy_top
        # Search only the middle 60% of this column's mask span.
        search_top = cy_top + int(cy_h * 0.20)
        search_bot = cy_bot - int(cy_h * 0.20)
        if search_bot <= search_top:
            continue
        col_strip = masked_gray[search_top:search_bot + 1, cx]
        bite_y[cx] = int(np.argmin(col_strip) + search_top)

    # Validate: at least 50% of mask columns should have a bite line.
    valid_cols = bite_y[x_left:x_right + 1] >= 0
    if valid_cols.sum() < mask_w * 0.5:
        return None

    # Median-filter the bite line across columns to suppress per-column
    # noise (a tooth's interdental gap can momentarily be darker than
    # the actual bite line). Use a kernel ~5% of mask width.
    kw = max(5, mask_w // 20)
    if kw % 2 == 0:
        kw += 1
    # Only filter columns that have a valid bite_y (>= 0). Build an
    # interpolated bite_y for invalid columns.
    valid_idx = np.where(bite_y >= 0)[0]
    if len(valid_idx) == 0:
        return None
    bite_y_full = bite_y.copy()
    if len(valid_idx) < W:
        bite_y_full = np.interp(
            np.arange(W), valid_idx, bite_y[valid_idx],
        ).astype(np.int32)
    # Rolling median across columns. Values are pixel-Y row indices,
    # outside uint8 range so cv2.medianBlur won't work; do it by hand.
    pad = kw // 2
    padded = np.pad(bite_y_full, pad, mode="edge")
    bite_y_smoothed = np.array([
        int(np.median(padded[i:i + kw])) for i in range(W)
    ], dtype=np.int32)

    # Step: assign every SAM-mask pixel by which side of bite_y_smoothed
    # it falls on. Vectorize via meshgrid.
    y_grid = np.arange(H).reshape(-1, 1).repeat(W, axis=1)
    bite_grid = bite_y_smoothed.reshape(1, -1).repeat(H, axis=0)
    upper_mask = ((sam_mask > 0) & (y_grid <= bite_grid)).astype(np.uint8) * 255
    lower_mask = ((sam_mask > 0) & (y_grid >  bite_grid)).astype(np.uint8) * 255

    # Validation: each sub-mask should be at least 10% of SAM area.
    sam_area = int((sam_mask > 0).sum())
    if int((upper_mask > 0).sum()) < sam_area * 0.10:
        return None
    if int((lower_mask > 0).sum()) < sam_area * 0.10:
        return None

    return upper_mask, lower_mask


def _max_inter_band_gap_px(mask: np.ndarray) -> float:
    """Find the largest vertical gap between two teeth bands across all
    mask columns. For each column scan top→bottom: a tooth pixel run,
    then a gap of zeros, then another tooth run = a 2-band column. The
    POSTERIOR (lateral) columns typically have the worst gap because
    the bite is slightly open there — back molars don't quite touch.
    The center / anterior columns may have a single contiguous band
    (incisors touching), reporting 0 gap.

    Returns the MAX gap height in image pixels across all columns.
    """
    max_gap = 0
    for col_x in range(mask.shape[1]):
        col = (mask[:, col_x] > 0).astype(np.int8)
        if col.sum() == 0:
            continue
        diffs = np.diff(col)
        starts = np.where(diffs == 1)[0] + 1
        ends = np.where(diffs == -1)[0]
        if col[0]:
            starts = np.insert(starts, 0, 0)
        if col[-1]:
            ends = np.append(ends, len(col) - 1)
        if len(starts) < 2:
            continue
        # First gap between band 1 and band 2.
        gap = int(starts[1]) - int(ends[0])
        if gap > max_gap:
            max_gap = gap
    return float(max_gap)


def _mesh_bounds_from_sam_mask(
    mask: np.ndarray, meta: dict,
) -> tuple[float, float, float, float, float] | None:
    """From a uint8 0/255 tooth mask, derive mesh-space bounds:
    (x_min_mm, x_max_mm, y_top_mm, y_bot_mm, bite_y_mm).

    bite_y is the image row inside the mask where mask coverage narrows
    the most (the bite gap) — falls back to the centroid Y if no clear
    narrowing is found (closed bite case).
    """
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    scale_px = float(meta["scalePixToMm"])
    cx = float(meta["cx"])
    cy = float(meta["cy"])

    x_min_p, x_max_p = int(xs.min()), int(xs.max())
    y_top_p, y_bot_p = int(ys.min()), int(ys.max())

    # Per-row mask coverage count to find the bite line: in the photo
    # the row with the FEWEST mask pixels between upper and lower teeth
    # rows is the bite seam. Restrict to the middle 60% of the bbox so
    # we don't pick row 0 of the upper teeth (no teeth yet).
    row_counts = (mask[y_top_p:y_bot_p + 1] > 0).sum(axis=1)
    band_lo = int(0.20 * len(row_counts))
    band_hi = int(0.80 * len(row_counts))
    band = row_counts[band_lo:band_hi]
    if len(band) > 0 and band.min() < row_counts.max() * 0.7:
        bite_offset = int(np.argmin(band)) + band_lo
        bite_p = y_top_p + bite_offset
    else:
        # No clear gap → fall back to mask centroid Y.
        bite_p = int(ys.mean())

    # Image pixel → mesh mm (Y is flipped).
    x_min_mm = (x_min_p - cx) * scale_px
    x_max_mm = (x_max_p - cx) * scale_px
    y_top_mm = (cy - y_top_p) * scale_px
    y_bot_mm = (cy - y_bot_p) * scale_px
    bite_y_mm = (cy - bite_p) * scale_px
    return (
        float(x_min_mm), float(x_max_mm),
        float(y_top_mm), float(y_bot_mm),
        float(bite_y_mm),
    )


def find_upper_teeth_incisal_y_mm(
    img: Image.Image, meta: dict,
    x_min_mm: float, x_max_mm: float,
    y_min_mm: float, y_max_mm: float,
) -> float:
    """Find the mesh-Y of the upper-teeth incisal edge (the bottom of
    the upper teeth row) in the mouth_wideopen photo.

    Why mouth_wideopen, not mouth_showing_teeth: when the jaw drops, a
    clear dark gap appears between upper and lower teeth. When the
    mouth is just slightly parted (mouth_showing_teeth), upper and
    lower teeth often touch — no reliable gap.

    Algorithm: HSV-threshold for bright pixels (teeth). In the UPPER
    HALF of the inner-lip Y range, find the LOWEST row that contains
    teeth pixels. That row's Y is the upper-teeth incisal.

    Upper teeth are skull-attached, so this mesh-Y is the same in any
    pose. We can use it as the upper/lower split point on the
    mouth_showing_teeth quads regardless of how much that photo's
    teeth touch.
    """
    scale = float(meta["scalePixToMm"])
    cx = float(meta["cx"])
    cy = float(meta["cy"])
    img_arr = np.asarray(img)
    H, W = img_arr.shape[:2]
    x_lo = max(0, int(round(cx + x_min_mm / scale)))
    x_hi = min(W, int(round(cx + x_max_mm / scale)))
    y_top_px = max(0, int(round(cy - y_max_mm / scale)))
    y_bot_px = min(H, int(round(cy - y_min_mm / scale)))
    y_mid_px = (y_top_px + y_bot_px) // 2
    if x_hi <= x_lo or y_mid_px <= y_top_px + 1:
        return (y_min_mm + y_max_mm) / 2.0
    upper_strip = img_arr[y_top_px:y_mid_px, x_lo:x_hi]
    bri = upper_strip.max(axis=2)
    teeth_mask = bri > 130   # bright pixels = teeth-like
    rows_with_teeth = teeth_mask.any(axis=1)
    if not rows_with_teeth.any():
        return (y_min_mm + y_max_mm) / 2.0
    last_teeth_row_idx = int(np.where(rows_with_teeth)[0].max())
    incisal_px = y_top_px + last_teeth_row_idx
    incisal_y_mm = (cy - incisal_px) * scale
    return float(incisal_y_mm)


def find_lower_teeth_incisal_y_mm(
    img: Image.Image, meta: dict,
    x_min_mm: float, x_max_mm: float,
    y_min_mm: float, y_max_mm: float,
    jaw_drop_compensation_mm: float = 0.0,
) -> float:
    """Find the mesh-Y of the lower-teeth incisal edge (TOP of the lower
    teeth row) in the mouth_wideopen photo. Search the LOWER half.

    Lower teeth move with the jaw, so the wideopen Y is the JAW-DROPPED
    position. Caller passes jaw_drop_compensation_mm to shift this
    incisal back UP to where it sits in the lips_parted pose.
    """
    scale = float(meta["scalePixToMm"])
    cx = float(meta["cx"])
    cy = float(meta["cy"])
    img_arr = np.asarray(img)
    H, W = img_arr.shape[:2]
    x_lo = max(0, int(round(cx + x_min_mm / scale)))
    x_hi = min(W, int(round(cx + x_max_mm / scale)))
    y_top_px = max(0, int(round(cy - y_max_mm / scale)))
    y_bot_px = min(H, int(round(cy - y_min_mm / scale)))
    y_mid_px = (y_top_px + y_bot_px) // 2
    if x_hi <= x_lo or y_bot_px <= y_mid_px + 1:
        return (y_min_mm + y_max_mm) / 2.0
    lower_strip = img_arr[y_mid_px:y_bot_px, x_lo:x_hi]
    bri = lower_strip.max(axis=2)
    teeth_mask = bri > 130
    rows_with_teeth = teeth_mask.any(axis=1)
    if not rows_with_teeth.any():
        return (y_min_mm + y_max_mm) / 2.0
    first_teeth_row_idx = int(np.where(rows_with_teeth)[0].min())
    incisal_px = y_mid_px + first_teeth_row_idx
    incisal_y_mm = (cy - incisal_px) * scale + jaw_drop_compensation_mm
    return float(incisal_y_mm)


def _mesh_xy_to_image_px(x_mm: float, y_mm: float, meta: dict) -> tuple[float, float]:
    """Convert a mesh-space (X, Y) in mm to image pixel coords using the
    photo's recon meta. Image Y is flipped relative to mesh Y."""
    scale = float(meta["scalePixToMm"])
    cx = float(meta["cx"])
    cy = float(meta["cy"])
    px = cx + x_mm / scale
    py = cy - y_mm / scale
    return px, py


def _build_planar_quad(
    img: Image.Image, meta: dict,
    x0_mm: float, x1_mm: float, y0_mm: float, y1_mm: float, z_mm: float,
    grid_nx: int = GRID_NX_DEFAULT, grid_ny: int = GRID_NY_DEFAULT,
    sub_mask: np.ndarray | None = None,
    out_of_mask_color: tuple[int, int, int] = (15, 8, 6),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a subdivided planar quad in the X-Y plane at the given Z.
    Bounds are mesh-space mm. Per-vertex colors are sampled from `img`
    by converting each grid point's mesh-XY back to image pixels.

    If `sub_mask` is provided (uint8 mask same shape as the image),
    vertices whose sampled pixel is OUTSIDE the mask get the
    `out_of_mask_color` (a dark cavity tone by default) instead of the
    photo color. This filters wrong-region pixels (e.g., upper-teeth
    pixels accidentally inside the lower-quad's Y range) without
    changing the quad's geometry.

    Returns (verts (N,3), triangles (M,3) ints, colors (N,3) uint8).

    When a `sub_mask` is provided, the mesh is built as a proper
    TRIANGULATED region following the mask's CONTOUR boundary — not a
    rectangular grid. Steps:
      1. Extract the mask's outer contour (cv2.findContours).
      2. Sample a regular interior point grid, keeping only points
         that lie inside the mask.
      3. Constrained Delaunay triangulate (contour + interior).
      4. Drop triangles whose centroid falls outside the mask.
    The resulting mesh has ONE source of truth (the SAM mask) for
    upper-vs-lower membership: no vertex is ever inside the opposite
    teeth's region. Eliminates the lateral bite-line crescents
    structurally.

    Without a sub_mask, falls back to a regular rectangular grid.
    """
    img_arr = np.asarray(img)
    H_img, W_img = img_arr.shape[:2]

    cx_meta = float(meta["cx"])
    cy_meta = float(meta["cy"])
    scale_meta = float(meta["scalePixToMm"])

    def _pixel_to_mesh_xy(px_arr, py_arr):
        x_mm = (px_arr - cx_meta) * scale_meta
        y_mm = (cy_meta - py_arr) * scale_meta
        return x_mm.astype(np.float32), y_mm.astype(np.float32)

    if sub_mask is None:
        # Rectangular fallback: regular grid (unchanged legacy path).
        xs = np.linspace(x0_mm, x1_mm, grid_nx, dtype=np.float32)
        ys = np.linspace(y1_mm, y0_mm, grid_ny, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        verts = np.stack(
            [xx, yy, np.full_like(xx, z_mm)], axis=-1
        ).reshape(-1, 3)
        colors = np.zeros((verts.shape[0], 3), dtype=np.uint8)
        for i, (vx, vy, _vz) in enumerate(verts):
            px, py = _mesh_xy_to_image_px(float(vx), float(vy), meta)
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < W_img and 0 <= iy < H_img:
                colors[i] = img_arr[iy, ix]
            else:
                colors[i] = (0, 0, 0)
        # Triangulate the grid into a triangle strip pair per cell.
        # Winding [tl, br, tr] / [tl, bl, br] makes the normal point
        # in +Z (toward the camera) — front-facing, won't be culled.
        tris: list[list[int]] = []
        for j in range(grid_ny - 1):
            for i in range(grid_nx - 1):
                tl = j * grid_nx + i
                tr = j * grid_nx + (i + 1)
                bl = (j + 1) * grid_nx + i
                br = (j + 1) * grid_nx + (i + 1)
                tris.append([tl, br, tr])
                tris.append([tl, bl, br])
        return (
            verts,
            np.array(tris, dtype=np.int32),
            colors,
        )

    # Mask-driven triangulated mesh path.
    import cv2 as _cv2
    from scipy.spatial import Delaunay as _Delaunay  # type: ignore[import]

    mask_u8 = (sub_mask > 0).astype(np.uint8) * 255
    contours, _ = _cv2.findContours(
        mask_u8, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint8),
        )
    # Use the largest external contour (the tooth-arch outline).
    boundary = max(contours, key=lambda c: _cv2.contourArea(c))
    boundary_pts = boundary.reshape(-1, 2)  # (N, 2) in (px, py)

    # Subsample the boundary for a manageable count without losing
    # the contour shape — every K-th point, with a minimum step in
    # pixel arc length so dense corners don't blow up the mesh.
    BOUNDARY_STEP_PX = 6
    if boundary_pts.shape[0] > BOUNDARY_STEP_PX * 3:
        boundary_pts = boundary_pts[::BOUNDARY_STEP_PX]

    # Interior point grid (in pixel space), kept only if inside mask.
    x_px_step = max(1, int(round((x1_mm - x0_mm) / scale_meta / grid_nx)))
    y_px_step = max(1, int(round((y1_mm - y0_mm) / scale_meta / grid_ny)))
    py0_px = int(round(cy_meta - y1_mm / scale_meta))  # top pixel-row
    py1_px = int(round(cy_meta - y0_mm / scale_meta))  # bottom pixel-row
    px0_px = int(round(cx_meta + x0_mm / scale_meta))
    px1_px = int(round(cx_meta + x1_mm / scale_meta))
    py0_px, py1_px = max(0, min(py0_px, py1_px)), min(mask_u8.shape[0], max(py0_px, py1_px))
    px0_px, px1_px = max(0, min(px0_px, px1_px)), min(mask_u8.shape[1], max(px0_px, px1_px))
    interior_pts: list[tuple[int, int]] = []
    for py in range(py0_px, py1_px, max(1, y_px_step)):
        for px in range(px0_px, px1_px, max(1, x_px_step)):
            if mask_u8[py, px] > 0:
                interior_pts.append((px, py))
    interior_arr = np.array(interior_pts, dtype=np.float64) if interior_pts else np.zeros((0, 2))

    # Combine boundary + interior into one 2D point set.
    all_pts_px = np.vstack([boundary_pts.astype(np.float64), interior_arr])
    # Dedup (in case interior overlaps boundary).
    all_pts_px = np.unique(all_pts_px, axis=0)

    # 2D Delaunay over pixel space.
    try:
        tri = _Delaunay(all_pts_px)
    except Exception as _exc:
        print(f"  [warn] Delaunay failed ({_exc}); falling back to rectangle grid")
        sub_mask = None  # this won't reach again; just fall back manually
        xs = np.linspace(x0_mm, x1_mm, grid_nx, dtype=np.float32)
        ys = np.linspace(y1_mm, y0_mm, grid_ny, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        verts = np.stack(
            [xx, yy, np.full_like(xx, z_mm)], axis=-1
        ).reshape(-1, 3)
        colors = np.zeros((verts.shape[0], 3), dtype=np.uint8)
        return verts, np.zeros((0, 3), dtype=np.int32), colors

    # Drop triangles whose centroid falls OUTSIDE the mask. This
    # cleanly carves out any region the Delaunay hull bridged across
    # concavities in the contour (e.g., the inter-arch gap).
    # Triangle winding may be inconsistent vs the rectangular meshes,
    # but the renderer uses double-sided materials so winding doesn't
    # affect visibility.
    centroids_px = all_pts_px[tri.simplices].mean(axis=1)
    cx_int = np.round(centroids_px[:, 0]).astype(np.int32).clip(0, mask_u8.shape[1] - 1)
    cy_int = np.round(centroids_px[:, 1]).astype(np.int32).clip(0, mask_u8.shape[0] - 1)
    inside = mask_u8[cy_int, cx_int] > 0
    tris_in = tri.simplices[inside]

    # Convert pixel points to mesh-XY and assemble verts at fixed Z.
    pts_x_mm, pts_y_mm = _pixel_to_mesh_xy(
        all_pts_px[:, 0], all_pts_px[:, 1],
    )
    verts = np.stack(
        [pts_x_mm, pts_y_mm, np.full_like(pts_x_mm, z_mm)], axis=-1
    ).astype(np.float32)

    # Sample colors at each vert from the photo at its pixel position.
    colors = np.zeros((verts.shape[0], 3), dtype=np.uint8)
    px_arr = all_pts_px[:, 0].astype(np.int32).clip(0, W_img - 1)
    py_arr = all_pts_px[:, 1].astype(np.int32).clip(0, H_img - 1)
    colors = img_arr[py_arr, px_arr][:, :3].astype(np.uint8)

    return verts, tris_in.astype(np.int32), colors


def main() -> int:
    global INPUT_DIR, BUNDLE_PATH
    import argparse
    parser = argparse.ArgumentParser(description="Build mouth-mesh PNG textures + planar quads.")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR,
                        help=f"Source-photo directory (default: {INPUT_DIR.name})")
    parser.add_argument(
        "--teeth-photo-override", type=Path, default=None,
        help="Override the lips_parted photo path (e.g. a DSD smile-replaced "
             "composite from dsd_smile_replace.py). Must match the bundle "
             "photo's pixel dimensions.",
    )
    args = parser.parse_args()
    INPUT_DIR = args.input_dir
    BUNDLE_PATH = INPUT_DIR / "head_meshes.json"
    if args.teeth_photo_override is not None:
        _PHOTO_PATH_OVERRIDES["lips_parted"] = args.teeth_photo_override

    if not BUNDLE_PATH.exists():
        print(f"[err] missing bundle: {BUNDLE_PATH}")
        return 1
    print(f"Input dir: {INPUT_DIR}")
    bundle = json.loads(BUNDLE_PATH.read_text("utf-8"))

    # --- Source 1: mouth_showing_teeth.jpg (lips_parted) → upper + lower teeth
    teeth_img, teeth_meta, teeth_lm = _load_photo_meta(bundle, "lips_parted")
    print(f"Teeth source:  {teeth_meta['filename']}  ({teeth_meta['imageW']}x{teeth_meta['imageH']})")

    # V79 baseline: NO Procrustes. The teeth quads stay in lips_parted's
    # coordinate frame — same subject, same camera setup, the frames are
    # close enough that explicit registration introduces more error than
    # it removes. We do still need neutral's landmarks for the X-center
    # alignment (see below).
    _, _, neutral_lm = _load_photo_meta(bundle, "neutral")

    # 3D inner-lip bbox.
    inner_pts = teeth_lm[[INNER_LIP_LEFT, INNER_LIP_RIGHT,
                          UPPER_INNER_MIDLINE, LOWER_INNER_MIDLINE]]
    inner_z_mean = float(inner_pts[:, 2].mean())

    # Per-tooth teeth segmentation (full DSD pipeline port):
    #   1. YOLOv5-seg (`teeth.onnx`) → per-tooth bounding boxes (mouth-
    #      ROI crop input).
    #   2. MobileSAM PER BOX → per-tooth raw masks.
    #   3. Multi-source label image: each pixel goes FIRST-COME-FIRST-
    #      SERVED to the highest-conf tooth that claims it. Overlap
    #      between adjacent SAM masks is resolved structurally.
    #   4. Multi-source BFS gap-fill into adjacent tooth-like pixels.
    #   5. Sliver drop: kill labels whose final area < min_area_frac.
    #   → label_img: HxW int32 with non-overlapping tooth labels 1..N.
    #
    # Each tooth becomes its own polygon mesh in the rig, expanded
    # outward 0.25 mm from its own centroid so adjacent teeth overlap
    # slightly and inter-tooth gaps close in the render.
    #
    # Fallback (no teeth.onnx) → single-arch lip-landmark-box SAM
    # (legacy behaviour) so the build doesn't break in environments
    # without the YOLO weights.
    label_img = None
    sam_result = None
    teeth_yolo_crop_xyxy = None
    try:
        from yolo_seg import dsd_detect_teeth  # type: ignore[import]
        teeth_onnx_path = Path(
            "D:/PIEDEV/React_VTK_Viewer/guidemiaviewer/web/public/dsd/teeth.onnx"
        )
        if not teeth_onnx_path.exists():
            raise FileNotFoundError(teeth_onnx_path)
        import cv2 as _cv2
        full_bgr = _cv2.cvtColor(np.asarray(teeth_img), _cv2.COLOR_RGB2BGR)
        full_H, full_W = full_bgr.shape[:2]
        _scale_px = float(teeth_meta["scalePixToMm"])
        _cx_meta = float(teeth_meta["cx"])
        _cy_meta = float(teeth_meta["cy"])
        _inner_pts = teeth_lm[[INNER_LIP_LEFT, INNER_LIP_RIGHT,
                               UPPER_INNER_MIDLINE, LOWER_INNER_MIDLINE]]
        _inner_px = np.column_stack([
            _cx_meta + _inner_pts[:, 0] / _scale_px,
            _cy_meta - _inner_pts[:, 1] / _scale_px,
        ])
        _x_min_p, _y_min_p = _inner_px.min(axis=0)
        _x_max_p, _y_max_p = _inner_px.max(axis=0)
        _w_pad = (_x_max_p - _x_min_p) * 0.5
        _h_pad = (_y_max_p - _y_min_p) * 1.5
        _rx0 = max(0, int(_x_min_p - _w_pad))
        _ry0 = max(0, int(_y_min_p - _h_pad))
        _rx1 = min(full_W, int(_x_max_p + _w_pad))
        _ry1 = min(full_H, int(_y_max_p + _h_pad))
        teeth_yolo_crop_xyxy = (_rx0, _ry0, _rx1, _ry1)
        label_img, _yolo_boxes, _yolo_scores = dsd_detect_teeth(
            full_bgr, teeth_onnx_path,
            _sam_segment_teeth, teeth_img, teeth_meta, teeth_lm,
            yolo_crop_xyxy=teeth_yolo_crop_xyxy,
        )
        n_teeth = int(label_img.max())
        if n_teeth > 0:
            # Synthesize a "sam_result"-shape return so downstream code
            # that expects sam_result keeps working: the mask is the
            # union of all per-tooth labels (i.e., the per-tooth-derived
            # arch envelope). The box is the union bbox of all teeth.
            full_mask = ((label_img > 0).astype(np.uint8) * 255)
            ys_a, xs_a = np.where(full_mask > 0)
            sam_result = (
                full_mask,
                (
                    float(xs_a.min()), float(ys_a.min()),
                    float(xs_a.max()), float(ys_a.max()),
                ),
            )
            print(f"[per-tooth] dsd_detect_teeth → {n_teeth} non-overlapping "
                  f"tooth labels; arch envelope = {int((full_mask>0).sum())} px")
        else:
            print("[per-tooth] no labels produced; falling back to lip-box SAM")
            label_img = None
    except (ImportError, FileNotFoundError) as _exc:
        print(f"[per-tooth] unavailable ({_exc}); falling back to lip-box SAM")
    except Exception as _exc:
        print(f"[per-tooth] ERROR ({_exc}); falling back to lip-box SAM")
        label_img = None
    if sam_result is None:
        sam_result = _sam_segment_teeth(teeth_img, teeth_meta, teeth_lm)
    sam_bounds = None
    adaptive_shift_mm = BITE_CLOSE_SHIFT_MM   # fallback to hardcoded
    # Per-quad sub-masks for color filtering. Stay None unless the SAM
    # split succeeds. _build_planar_quad receives these to ensure each
    # quad only samples pixels from its semantic teeth region, blocking
    # the lower-quad from sampling upper-teeth pixels (and vice versa).
    upper_sub_mask: np.ndarray | None = None
    lower_sub_mask: np.ndarray | None = None
    # Natural overbite from the SAM split — lower teeth top above upper
    # teeth bottom in the parted photo (positive value = normal overbite).
    # Used later in the lower-shift to PRESERVE the photo's natural
    # overbite instead of forcing pure occlusion (which destroys the
    # 2-3 mm vertical buffer the lower teeth need to stay above LM 14).
    photo_overbite_mm: float | None = None
    # SAM-derived lateral X extent of the LOWER teeth mask (in mm).
    # Used to shrink the lower-quad's X bounds to where actual teeth
    # exist in the photo, instead of letting the quad extend laterally
    # to the inner-lip-corner clamp (where the sub_mask would paint
    # cavity color, producing the visible dark patches at mouth corners).
    lower_sam_x_lo_mm: float | None = None
    lower_sam_x_hi_mm: float | None = None
    # SAM-derived bite-line Y boundaries. u_lowest_bite_out = bottom-
    # most Y of the UPPER teeth mask; l_highest_bite_out = top-most Y
    # of the LOWER teeth mask. Used to make each quad's bite-line
    # edge sit at its OWN mask boundary (not the AVG), so the quad's
    # bite-edge row samples teeth pixels in its sub_mask instead of
    # falling into the bite-line gap where the sub_mask = 0 (cavity
    # color, the visible dark band between upper and lower teeth).
    u_lowest_bite_out: float | None = None
    l_highest_bite_out: float | None = None
    if sam_result is not None:
        mask, box_px = sam_result
        sam_bounds = _mesh_bounds_from_sam_mask(mask, teeth_meta)
        if sam_bounds is not None:
            x_min, x_max, upper_y, lower_y, mid_y = sam_bounds
            x_min -= TEETH_PAD_MM
            x_max += TEETH_PAD_MM
            # Adaptive bite-close shift via DARK-BAND detection inside
            # the SAM mask. SAM tends to segment upper + lower teeth as
            # one contiguous region (so simple band-counting reports
            # 0 gap), but the dark bite line is still visible as a dim
            # row of pixels inside the mask. Per column, find the
            # longest dim band flanked by bright bands; max across
            # columns = the posterior gap to close. Each side shifts
            # half this amount so the gap is fully covered.
            import cv2 as _cv2  # local import
            teeth_bgr = _cv2.cvtColor(
                np.asarray(teeth_img), _cv2.COLOR_RGB2BGR,
            )
            # Try to split SAM mask into upper / lower sub-masks. If
            # successful (teeth visibly disconnected), each quad will
            # filter its photo-sample by its respective sub-mask so the
            # lower-quad can't pick up upper-teeth pixels (and vice
            # versa) regardless of what Y-bounds the quad has.
            split_result = _split_teeth_mask_into_upper_lower(mask, teeth_bgr)
            if split_result is not None:
                upper_sub_mask, lower_sub_mask = split_result
                # If we have a per-tooth label image from the DSD pipeline,
                # use it to re-derive the per-arch masks: each tooth label
                # goes to the arch where it overlaps more. Per-tooth labels
                # are non-overlapping by construction (from
                # dsd_detect_teeth), so the per-arch unions stay clean.
                upper_tooth_labs: list[int] = []
                lower_tooth_labs: list[int] = []
                if label_img is not None and label_img.max() > 0:
                    upper_re = np.zeros_like(upper_sub_mask)
                    lower_re = np.zeros_like(lower_sub_mask)
                    for _lab in range(1, int(label_img.max()) + 1):
                        _px = (label_img == _lab)
                        if not _px.any():
                            continue
                        _u_ov = int((_px & (upper_sub_mask > 0)).sum())
                        _l_ov = int((_px & (lower_sub_mask > 0)).sum())
                        if _u_ov > _l_ov:
                            upper_re[_px] = 255
                            upper_tooth_labs.append(_lab)
                        else:
                            lower_re[_px] = 255
                            lower_tooth_labs.append(_lab)
                    upper_sub_mask = upper_re
                    lower_sub_mask = lower_re
                    print(f"  [per-tooth] upper labels = {upper_tooth_labs}; "
                          f"lower labels = {lower_tooth_labs}")
                u_px = int((upper_sub_mask > 0).sum())
                l_px = int((lower_sub_mask > 0).sum())
                print(f"  [SAM-split] upper sub-mask = {u_px} px, "
                      f"lower sub-mask = {l_px} px (combined = "
                      f"{u_px + l_px} / {int((mask > 0).sum())} SAM px)")
                # DSD-style cleanup of each sub-mask (Python port of
                # guidemiaviewer/web/src/dsd/mask.js + dsdDetect.js
                # post-processing): drop SAM speckle, then BFS-grow
                # into adjacent tooth-coloured pixels SAM may have
                # under-segmented at the boundary. Removes the need
                # for the bite-line inpaint / cover-up paint.
                from mask_helpers import (
                    largest_component_4conn,
                    tooth_like_mask_hsv,
                    gap_fill_bfs,
                )
                _tooth_like = tooth_like_mask_hsv(teeth_bgr)
                upper_sub_mask = largest_component_4conn(upper_sub_mask)
                lower_sub_mask = largest_component_4conn(lower_sub_mask)
                upper_sub_mask = gap_fill_bfs(
                    upper_sub_mask, _tooth_like, max_grow=3,
                )
                lower_sub_mask = gap_fill_bfs(
                    lower_sub_mask, _tooth_like, max_grow=3,
                )
                u_px2 = int((upper_sub_mask > 0).sum())
                l_px2 = int((lower_sub_mask > 0).sum())
                print(f"  [dsd-clean] largestComponent + gapFill BFS(3) → "
                      f"upper {u_px}→{u_px2} px, lower {l_px}→{l_px2} px")
                # Override the buggy `lower_incisal_y_mm` (which came from
                # the dim-runs detection and pointed deep inside the upper
                # teeth area) with the actual mask extents. The TOP of
                # the lower-mask IS the bite line in the photo by
                # construction; same for the BOTTOM of the upper-mask.
                # NB: must compute cy_p / scale_px first — they're set a
                # few lines below in the original flow, so do it here.
                _cy = float(teeth_meta["cy"])
                _scale = float(teeth_meta["scalePixToMm"])
                _u_ys = np.where(upper_sub_mask > 0)[0]
                _l_ys = np.where(lower_sub_mask > 0)[0]
                # upper_mask.max = LOWEST bite point (column where bite
                # is at the largest pixel Y = lateral/molar columns).
                # lower_mask.min = HIGHEST bite point (column where bite
                # is at the smallest pixel Y = central incisors).
                # The dental arch is curved → these can differ by a few
                # mm. Use their AVERAGE as the rectangular quads'
                # shared bite-line Y — minimizes the curve-following
                # error symmetrically between central and lateral.
                u_lowest_bite = (_cy - int(_u_ys.max())) * _scale
                l_highest_bite = (_cy - int(_l_ys.min())) * _scale
                bite_line_y_mm = 0.5 * (u_lowest_bite + l_highest_bite)
                # Capture the natural overbite (lower top − upper bottom)
                # for later use in lower-teeth shift. Positive value = the
                # normal anatomical overbite where lower teeth top sits
                # ABOVE upper teeth bottom (preserved from the SAM-split
                # photo geometry, not a fixed constant).
                photo_overbite_mm = float(l_highest_bite - u_lowest_bite)
                # Capture the LOWER SAM mask's lateral X extent (in mm)
                # for the lower-quad's X bounds — pulls the quad inward
                # to where teeth actually exist in the photo, avoiding
                # the dark cavity-color patches at the lateral corners.
                _cx_meta = float(teeth_meta["cx"])
                _l_xs = np.where(lower_sub_mask > 0)[1]
                lower_sam_x_lo_mm = float((int(_l_xs.min()) - _cx_meta) * _scale)
                lower_sam_x_hi_mm = float((int(_l_xs.max()) - _cx_meta) * _scale)
                # Promote the per-mask bite-line Y boundaries to outer
                # scope. Each quad will use its OWN boundary as its
                # bite-line edge, not the AVG — preventing the cavity
                # color from rendering on the quad's bite-line row.
                u_lowest_bite_out = float(u_lowest_bite)
                l_highest_bite_out = float(l_highest_bite)
                upper_incisal_y_mm_from_mask = bite_line_y_mm
                lower_incisal_y_mm_from_mask = bite_line_y_mm
                # Top of upper mask in mesh (gum line / highest point of
                # upper teeth in photo). Used to size the upper quad's
                # TOP edge so the full visible upper teeth render, not
                # just a fixed-height crown crop.
                upper_top_y_from_mask = (
                    (_cy - int(_u_ys.min())) * _scale
                )
                lower_y_from_mask = (
                    (_cy - int(_l_ys.max())) * _scale
                )  # bottom of lower-mask in photo = lower jaw
                print(f"  [SAM-split] mask-derived bite line: "
                      f"u_lowest={u_lowest_bite:.2f}, "
                      f"l_highest={l_highest_bite:.2f}, "
                      f"avg={bite_line_y_mm:.2f}  "
                      f"(arch curve = {abs(u_lowest_bite-l_highest_bite):.2f} mm)")
                # Save debug overlay for visual confirmation.
                try:
                    overlay = teeth_bgr.copy()
                    uc, _ = _cv2.findContours(
                        upper_sub_mask, _cv2.RETR_EXTERNAL,
                        _cv2.CHAIN_APPROX_SIMPLE,
                    )
                    lc, _ = _cv2.findContours(
                        lower_sub_mask, _cv2.RETR_EXTERNAL,
                        _cv2.CHAIN_APPROX_SIMPLE,
                    )
                    _cv2.drawContours(overlay, uc, -1, (0, 0, 255), 4)
                    _cv2.drawContours(overlay, lc, -1, (255, 0, 0), 4)
                    h, w = overlay.shape[:2]
                    sc = 800.0 / max(h, w)
                    ov_small = _cv2.resize(
                        overlay, (int(w * sc), int(h * sc)),
                    )
                    diag_dir = OUT_DIR / "diag"
                    diag_dir.mkdir(parents=True, exist_ok=True)
                    _cv2.imwrite(
                        str(diag_dir / "sam_split_upper_lower.png"),
                        ov_small,
                    )
                    # Also save each sub-mask SEPARATELY (photo + the
                    # sub-mask tinted, cropped to the mouth region) so
                    # the upper/lower segmentation can be inspected on
                    # its own without the other mask occluding it.
                    H_img, W_img = teeth_bgr.shape[:2]
                    _all = upper_sub_mask | lower_sub_mask
                    _ys_all, _xs_all = np.where(_all > 0)
                    _y0 = max(0, int(_ys_all.min()) - 30)
                    _y1 = min(H_img, int(_ys_all.max()) + 30)
                    _x0 = max(0, int(_xs_all.min()) - 30)
                    _x1 = min(W_img, int(_xs_all.max()) + 30)
                    for _name, _m, _color in [
                        ("upper", upper_sub_mask, (0, 0, 255)),  # BGR red
                        ("lower", lower_sub_mask, (255, 0, 0)),  # BGR blue
                    ]:
                        _ov = teeth_bgr.copy().astype(np.float32)
                        _tint = np.zeros_like(_ov)
                        _tint[..., 0], _tint[..., 1], _tint[..., 2] = _color
                        _msk3 = (_m > 0)[..., None]
                        _ov = np.where(_msk3, 0.5 * _ov + 0.5 * _tint, _ov)
                        _ov = _ov.clip(0, 255).astype(np.uint8)
                        _crop = _ov[_y0:_y1, _x0:_x1]
                        _cv2.imwrite(
                            str(diag_dir / f"sam_split_{_name}_only.png"),
                            _crop,
                        )
                    print(f"  [diag] saved per-mask split overlays -> "
                          f"{diag_dir / 'sam_split_upper_only.png'}, "
                          f"{diag_dir / 'sam_split_lower_only.png'}")
                    print(f"  [diag] saved split overlay -> "
                          f"{diag_dir / 'sam_split_upper_lower.png'}")
                except Exception:
                    pass
            else:
                print(f"  [SAM-split] FALLBACK: teeth not cleanly "
                      f"separable; will sample without sub-mask filter "
                      f"(pre-fix behavior — wrong-region pixel bleed "
                      f"may be visible)")
            scale_px = float(teeth_meta["scalePixToMm"])
            cx_p = float(teeth_meta["cx"])
            cy_p = float(teeth_meta["cy"])
            max_gap_px, gap_top_p, gap_bot_p = _max_dark_band_within_mask(
                mask, teeth_bgr,
            )
            max_gap_mm = max_gap_px * scale_px
            # Convert dark-band top/bot row positions from image pixels
            # to mesh-frame Y (mm). gap_top_p has the smallest pixel Y
            # (highest on the face) = the upper-teeth incisal edge.
            upper_incisal_y_mm = (cy_p - gap_top_p) * scale_px
            lower_incisal_y_mm = (cy_p - gap_bot_p) * scale_px
            # If the SAM split succeeded, prefer the mask-derived
            # incisal positions over the dim-runs guess — the masks are
            # the source of truth. Each quad uses its OWN mask boundary
            # for its bite-line edge (not the AVG of upper+lower) so
            # that the bite-line row of each quad samples teeth pixels
            # IN ITS SUB_MASK instead of falling in the bite-line GAP
            # between the masks (= cavity color, the dark band artifact).
            if (upper_sub_mask is not None
                    and u_lowest_bite_out is not None
                    and l_highest_bite_out is not None):
                upper_incisal_y_mm = u_lowest_bite_out   # upper quad's BOTTOM at upper mask's bottom
                lower_incisal_y_mm = l_highest_bite_out  # lower quad's TOP at lower mask's top
                lower_y = lower_y_from_mask
                mid_y = (upper_incisal_y_mm + lower_incisal_y_mm) * 0.5
            # Adaptive shift: close the photo's bite gap, minus the
            # natural rest occlusal gap (2 mm total = 1 mm each side).
            adaptive_shift_mm = max(
                BITE_CLOSE_SHIFT_MM,
                (max_gap_mm - REST_OCCLUSAL_GAP_MM) / 2.0,
            )
            print(f"MobileSAM tooth bbox in mesh space: "
                  f"X=[{x_min:.2f}, {x_max:.2f}]  upper_Y={upper_y:.2f}  "
                  f"lower_Y={lower_y:.2f}  bite_Y={mid_y:.2f}  "
                  f"z_lip={inner_z_mean:.2f}")
            print(f"  posterior dark-band gap: {max_gap_px:.0f} px = "
                  f"{max_gap_mm:.2f} mm → bite-close shift per side: "
                  f"{adaptive_shift_mm:.2f} mm (floor: {BITE_CLOSE_SHIFT_MM})")
            # DIAGNOSTIC: save the photo overlaid with the SAM mask outline
            # plus the gap_top_p / gap_bot_p horizontal lines (the rows
            # the code interprets as upper- and lower-incisal). This is
            # one-shot per build, lets the user verify whether SAM is
            # actually segmenting teeth or some other dark region.
            try:
                diag_dir = OUT_DIR / "diag"
                diag_dir.mkdir(parents=True, exist_ok=True)
                overlay = teeth_bgr.copy()
                # SAM mask outline: green
                contours, _ = _cv2.findContours(
                    (mask > 0).astype(np.uint8),
                    _cv2.RETR_EXTERNAL,
                    _cv2.CHAIN_APPROX_SIMPLE,
                )
                _cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
                # gap_top_p (= upper_incisal in pixel coords): red horizontal line
                gtop = int(round(gap_top_p))
                gbot = int(round(gap_bot_p))
                _cv2.line(
                    overlay, (0, gtop), (overlay.shape[1], gtop),
                    (0, 0, 255), 3,
                )
                _cv2.putText(
                    overlay,
                    f"gap_top_p={gtop} -> upper_incisal_y_mm={upper_incisal_y_mm:.2f}",
                    (20, max(40, gtop - 15)),
                    _cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
                )
                # gap_bot_p (= lower_incisal in pixel coords): blue horizontal line
                _cv2.line(
                    overlay, (0, gbot), (overlay.shape[1], gbot),
                    (255, 0, 0), 3,
                )
                _cv2.putText(
                    overlay,
                    f"gap_bot_p={gbot} -> lower_incisal_y_mm={lower_incisal_y_mm:.2f}",
                    (20, min(overlay.shape[0] - 20, gbot + 50)),
                    _cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2,
                )
                # Center reference: cy_p (origin of mesh Y conversion)
                _cv2.line(
                    overlay, (0, int(cy_p)), (overlay.shape[1], int(cy_p)),
                    (0, 255, 255), 1,
                )
                _cv2.putText(
                    overlay, f"cy_p={int(cy_p)} (mesh Y=0)",
                    (20, int(cy_p) - 10),
                    _cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
                )
                # Resize to manageable PNG (full 3024px is huge)
                h, w = overlay.shape[:2]
                scale = 800.0 / max(h, w)
                overlay_small = _cv2.resize(
                    overlay, (int(w * scale), int(h * scale)),
                )
                out_png = diag_dir / "sam_seg_overlay.png"
                _cv2.imwrite(str(out_png), overlay_small)
                print(f"  [diag] saved SAM overlay -> {out_png}")
            except Exception as e:
                print(f"  [diag] SAM overlay failed: {e}")
    if sam_bounds is None:
        print("Falling back to landmark-based bbox (no SAM models or seg failed)")
        x_min = float(inner_pts[:, 0].min()) - TEETH_PAD_MM
        x_max = float(inner_pts[:, 0].max()) + TEETH_PAD_MM
        upper_y = float(teeth_lm[UPPER_INNER_MIDLINE, 1])
        lower_y = float(teeth_lm[LOWER_INNER_MIDLINE, 1])
        mid_y = (upper_y + lower_y) / 2.0
        print(f"Inner-lip bbox in mesh space: "
              f"X=[{x_min:.2f}, {x_max:.2f}]  upper_Y={upper_y:.2f}  "
              f"lower_Y={lower_y:.2f}  mid_Y={mid_y:.2f}  z_lip={inner_z_mean:.2f}")

    # V79-style placement. Two key tweaks per the user's review:
    # (1) X-CENTER both quads on the FACE VERTICAL CENTERLINE (the
    #     midpoint of the inner-lip midline landmarks LM 13 and LM 14
    #     in neutral). SAM bounds can be slightly off-center; this
    #     guarantees the teeth line up with the face's mirror axis.
    # (2) Use bite-band top/bot rows directly for the quad's Y bounds
    #     (no dark-gap pixels included in the quad — quad bottom IS
    #     the upper teeth incisal edge in source).
    face_mid_x = float(neutral_lm[UPPER_INNER_MIDLINE, 0])
    sam_x_center = 0.5 * (x_min + x_max)
    x_shift = face_mid_x - sam_x_center
    x_min += x_shift
    x_max += x_shift
    print(f"  X recentered: SAM center {sam_x_center:.2f} → face midline "
          f"{face_mid_x:.2f}, shift {x_shift:+.2f} mm")

    # Upper-teeth mesh — built from the cleaned upper SAM sub-mask via
    # the DSD-style pipeline (mask_helpers.build_polygon_mesh):
    #   trace_contour → smooth_closed(96 pts) → vtk_triangulate_polygon_2d
    # The mesh follows the actual upper-arch outline (no rectangular
    # grid, no scipy.Delaunay, no interior points injected). The
    # bite-line gap between this mesh and the lower mesh is left
    # uncovered — the interior quad sits behind both and renders the
    # natural mouth-cavity dark stripe there.
    from mask_helpers import build_polygon_mesh, build_per_tooth_jaw_mesh
    if label_img is not None and upper_tooth_labs:
        # PER-TOOTH jaw mesh: each upper tooth → its own polygon mesh,
        # expanded outward 0.25 mm from its centroid to close inter-
        # tooth gaps, all concatenated into one upper arch mesh.
        upper_verts, upper_tris, upper_colors = build_per_tooth_jaw_mesh(
            label_img, upper_tooth_labs,
            np.asarray(teeth_img), teeth_meta,
            z_mm=inner_z_mean + UPPER_TEETH_Z_OFFSET,
            n_pts=64, expand_mm=0.25,
        )
        print(f"  [per-tooth] upper jaw mesh: {len(upper_tooth_labs)} teeth → "
              f"{len(upper_verts)} verts, {len(upper_tris)} tris")
    else:
        upper_verts, upper_tris, upper_colors = build_polygon_mesh(
            upper_sub_mask,
            np.asarray(teeth_img),
            teeth_meta,
            z_mm=inner_z_mean + UPPER_TEETH_Z_OFFSET,
            n_pts=96,
        )
    # Apply the same face-midline X re-centering used elsewhere so
    # the teeth line up with the face's mirror axis.
    upper_verts[:, 0] += x_shift
    u_y0 = float(upper_verts[:, 1].min())
    u_y1 = float(upper_verts[:, 1].max())
    print(f"\nBuilding UPPER TEETH polygon mesh: "
          f"{len(upper_verts)} verts, {len(upper_tris)} tris, "
          f"Y[{u_y0:.2f},{u_y1:.2f}]")
    # LANDMARK-ANCHORED VERTICAL POSITION. The photo's mesh-coord
    # frame can drift relative to the rig's frame; the photo-derived
    # u_y0 is NOT trustworthy as an absolute Y. Anchor the upper-teeth
    # incisal to the RIG's neutral upper-inner-lip midline (LM 13) by
    # rule:  incisal edge Y = LM 13 Y − UPPER_INCISAL_BELOW_LIP_MM.
    UPPER_INCISAL_BELOW_LIP_MM = 1.0
    lm13_y = float(neutral_lm[UPPER_INNER_MIDLINE, 1])
    target_u_y0 = lm13_y - UPPER_INCISAL_BELOW_LIP_MM
    upper_shift = target_u_y0 - u_y0
    upper_verts[:, 1] += upper_shift
    print(f"  [upper-anchor] LM 13 Y = {lm13_y:.2f}; "
          f"target incisal Y = {target_u_y0:.2f}; "
          f"shift = {upper_shift:+.2f} mm "
          f"(was {u_y0:.2f}→{u_y0 + upper_shift:.2f}; "
          f"gum was {u_y1:.2f}→{u_y1 + upper_shift:.2f})")
    # Brightness gradient: 100% at incisal (bottom of upper mesh in mesh-Y),
    # 70% at the gum line (top). Natural depth/shadow read.
    u_y_min = float(upper_verts[:, 1].min())
    u_y_max = float(upper_verts[:, 1].max())
    u_span = max(u_y_max - u_y_min, 1e-3)
    t_u = (upper_verts[:, 1] - u_y_min) / u_span
    UPPER_GUM_DARKEN = 0.70
    factor_u = 1.0 - (1.0 - UPPER_GUM_DARKEN) * t_u
    upper_colors = (
        upper_colors.astype(np.float32) * factor_u[:, None]
    ).clip(0, 255).astype(np.uint8)
    print(f"  upper-teeth: {len(upper_verts)} verts, {len(upper_tris)} tris, "
          f"gradient 1.00→{UPPER_GUM_DARKEN:.2f}")

    # Lower teeth quad: top = dark-band BOTTOM row (= lower teeth
    # incisal in source), bottom = lower teeth bottom (SAM) - pad.
    # X bounds CLAMPED to the inner-lip-corner X positions (LM 308/78)
    # with a small inward inset. Why: the SAM mask includes the
    # lateral molars (~3 mm past the inner-lip corner). When the jaw
    # drops, the inner-lip corners move down too, exposing those
    # lateral molar pixels as visible "fangs" at the mouth corners.
    # Clamping the quad's X to the inner-lip corners ensures the
    # lower-teeth-quad's lateral edges sit INSIDE the lip-corner line.
    # Lower-teeth mesh — built from the cleaned lower SAM sub-mask via
    # the same DSD-style polygon triangulation as the upper. No
    # rectangular grid, no manual X clamping, no SAM-X-tightening,
    # no inset against the inner-lip corners — the polygon naturally
    # follows the lower SAM contour after gap-fill.
    if label_img is not None and lower_tooth_labs:
        lower_verts, lower_tris, lower_colors = build_per_tooth_jaw_mesh(
            label_img, lower_tooth_labs,
            np.asarray(teeth_img), teeth_meta,
            z_mm=inner_z_mean + LOWER_TEETH_Z_OFFSET,
            n_pts=64, expand_mm=0.25,
        )
        print(f"  [per-tooth] lower jaw mesh: {len(lower_tooth_labs)} teeth → "
              f"{len(lower_verts)} verts, {len(lower_tris)} tris")
    else:
        lower_verts, lower_tris, lower_colors = build_polygon_mesh(
            lower_sub_mask,
            np.asarray(teeth_img),
            teeth_meta,
            z_mm=inner_z_mean + LOWER_TEETH_Z_OFFSET,
            n_pts=96,
        )
    lower_verts[:, 0] += x_shift
    l_y0 = float(lower_verts[:, 1].min())
    l_y1 = float(lower_verts[:, 1].max())
    print(f"\nBuilding LOWER TEETH polygon mesh: "
          f"{len(lower_verts)} verts, {len(lower_tris)} tris, "
          f"Y[{l_y0:.2f},{l_y1:.2f}]")
    # Bite closure as a HARD GEOMETRIC CONSTRAINT, not an adaptive
    # heuristic. The previous code summed an adaptive band-gap shift +
    # a 2 mm "extra up" — on some source photos (this one) it overshot
    # by ~10 mm and pushed the lower teeth quad's TOP above the upper
    # teeth quad's BOTTOM. The lower-quad's top rows (which sample the
    # lower-teeth incisal pixels) then rendered as a "second row of
    # teeth" underneath the actual upper teeth in the rendered face.
    #
    # Replacement: pull lower-top to upper-bottom MINUS the rest
    # occlusal gap. Snapping lower-top exactly to upper-bottom (no gap)
    # caused a visible "second row" artifact: the lower-quad's TOP rows
    # sample LOWER-incisal pixels from the source photo (also cream
    # tooth-colored) and rendered immediately below the upper-quad's
    # bottom rows, looking like a duplicate. Leaving a 2 mm occlusal
    # gap puts the lower-quad's top BELOW the rest lip line, so it's
    # hidden in REST pose and only becomes visible when the jaw drops
    # and the lower teeth shift down with it.
    # ONE-TIME bake at quad-construction. Never re-applied at render.
    # Lower-teeth top is anchored to NEUTRAL LM 14 with a delta
    # CALCULATED from two photo-derived terms (no fixed offset):
    #
    #   anchor_delta = upper_bottom_above_LM14_neutral + photo_overbite
    #
    # where:
    #   upper_bottom_above_LM14_neutral
    #       = (LM13_neutral − UPPER_INCISAL_BELOW_LIP_MM) − LM14_neutral
    #     = how far the UPPER teeth bottom sits above LM 14 in the
    #       neutral pose (depends on the neutral LM 13/14 spacing).
    #   photo_overbite
    #       = l_highest_bite − u_lowest_bite (from the SAM split)
    #     = the natural overbite — how far lower teeth top sits ABOVE
    #       upper teeth bottom in the parted/teeth photo (typically
    #       +2-3 mm because upper teeth extend downward past lower).
    #
    # The two terms together yield the lower teeth top's position
    # relative to neutral LM 14, preserving the photo's overbite
    # geometry. With the closed-mouth neutral photo + normal overbite,
    # this gives a small positive rest buffer above LM 14 — teeth
    # visible at rest, gradually disappearing at large jaw drops with
    # the 1.1× cap.
    #
    # Fallback (no SAM split → no photo_overbite_mm): use the previous
    # occlusion behavior so we don't break.
    lm14_y = float(neutral_lm[LOWER_INNER_MIDLINE, 1])
    upper_bottom_above_lm14_mm = target_u_y0 - lm14_y
    if photo_overbite_mm is not None:
        anchor_delta_mm = upper_bottom_above_lm14_mm + photo_overbite_mm
    else:
        anchor_delta_mm = upper_bottom_above_lm14_mm - REST_OCCLUSAL_GAP_MM
    target_l_y1 = lm14_y + anchor_delta_mm
    lower_shift = target_l_y1 - l_y1
    lower_verts[:, 1] += lower_shift
    derived_rest_buffer_mm = anchor_delta_mm   # = visible amount above LM 14 at rest
    # NB: removed the per-vertex incisal→gum darkening gradient (was
    # 0.80 → 0.55 multiplier). With the new lower-teeth placement the
    # gradient no longer aligned with the actual visible teeth — the
    # dark band fell on the wrong rows and looked bad. The SAM-derived
    # photo sample already carries the natural shading from the photo,
    # so the synthetic darkening was redundant.
    _ob_term = (f"{photo_overbite_mm:+.2f} mm photo overbite"
                if photo_overbite_mm is not None
                else f"−{REST_OCCLUSAL_GAP_MM:.1f} mm rest gap (fallback)")
    print(f"  verts={len(lower_verts)}, tris={len(lower_tris)} "
          f"(lower_shift = {lower_shift:+.2f}mm: lower-top Y={target_l_y1:.2f} "
          f"= LM14_neutral ({lm14_y:.2f}) + anchor_delta {anchor_delta_mm:+.2f} mm "
          f"[= upper-bottom-above-LM14 {upper_bottom_above_lm14_mm:+.2f} mm + {_ob_term}] "
          f"→ DERIVED REST BUFFER {derived_rest_buffer_mm:+.2f} mm of teeth visible "
          f"above LM 14 at rest (disappears at lip_drop ≈ "
          f"{max(0.0, derived_rest_buffer_mm) / 0.1:.1f} mm with 1.1× cap))")

    # --- Source 2: mouth_wideopen.jpg → mouth_interior
    interior_img, interior_meta, interior_lm = _load_photo_meta(bundle, "mouth_open")
    print(f"\nInterior source: {interior_meta['filename']}  "
          f"({interior_meta['imageW']}x{interior_meta['imageH']})")

    # Interior X bbox comes from the LIPS_PARTED photo, NOT the wide-open
    # photo. When the mouth is wide open, the lips actually narrow
    # horizontally (rounded "o" shape) and using that narrower X leaves
    # the interior too narrow to cover the lip hole at moderate parting
    # — background shows through at the lateral edges. The lips_parted
    # photo has the maximum horizontal mouth width, so use it to size X.
    # Y still comes from mouth_wideopen (tallest vertical extent).
    inner_pts_o = interior_lm[[INNER_LIP_LEFT, INNER_LIP_RIGHT,
                                UPPER_INNER_MIDLINE, LOWER_INNER_MIDLINE]]
    o_xmin = x_min - INTERIOR_PAD_MM   # from lips_parted bbox (already padded by TEETH_PAD_MM)
    o_xmax = x_max + INTERIOR_PAD_MM
    o_ymin = float(interior_lm[LOWER_INNER_MIDLINE, 1]) - INTERIOR_PAD_MM
    o_ymax = float(interior_lm[UPPER_INNER_MIDLINE, 1]) + INTERIOR_PAD_MM
    o_z = float(inner_pts_o[:, 2].mean())
    print(f"Interior bbox in mesh space: "
          f"X=[{o_xmin:.2f}, {o_xmax:.2f}]  Y=[{o_ymin:.2f}, {o_ymax:.2f}]  z_lip={o_z:.2f}")

    i_nx, i_ny = _aspect_grid(o_xmax - o_xmin, o_ymax - o_ymin)
    print(f"\nBuilding MOUTH INTERIOR quad ({i_nx}x{i_ny} verts, "
          f"bbox {o_xmax-o_xmin:.1f}x{o_ymax-o_ymin:.1f} mm) ...")
    interior_verts, interior_tris, interior_colors = _build_planar_quad(
        interior_img, interior_meta,
        o_xmin, o_xmax, o_ymin, o_ymax,
        o_z + INTERIOR_Z_OFFSET,
        grid_nx=i_nx, grid_ny=i_ny,
    )
    # Stretch the interior quad's PHOTO SAMPLING so its lateral verts
    # sample the wideopen photo's CENTRAL dark-cavity content, not the
    # lip-corner tissue. Without this, the interior quad's lateral verts
    # sample LIP TISSUE pixels (visible in mouth_wideopen.jpg at the
    # mouth corners) → that's the dark-pink artifact at our render's
    # lateral mouth corners. By shrinking the X (and Y) sampling
    # coordinates inward before mapping to photo pixels, we map the
    # full interior-quad mesh-X range onto the CENTRAL portion of the
    # wideopen photo (= the dark cavity), stretching it laterally.
    # Mesh geometry stays unchanged; only the color sample position
    # per vert is adjusted.
    INTERIOR_PHOTO_X_STRETCH = 0.55   # sample from central 55% of X range
    INTERIOR_PHOTO_Y_STRETCH = 0.85   # mild Y compress to also dodge upper/lower lip rims
    interior_img_arr = np.asarray(interior_img)
    H_int, W_int = interior_img_arr.shape[:2]
    _cx_int = float(interior_meta["cx"])
    _cy_int = float(interior_meta["cy"])
    _scale_int = float(interior_meta["scalePixToMm"])
    new_int_colors = interior_colors.copy()
    for _i, (vx, vy, _vz) in enumerate(interior_verts):
        sx_mm = float(vx) * INTERIOR_PHOTO_X_STRETCH
        sy_mm = float(vy) * INTERIOR_PHOTO_Y_STRETCH
        px = _cx_int + sx_mm / _scale_int
        py = _cy_int - sy_mm / _scale_int
        ix = int(round(px)); iy = int(round(py))
        if 0 <= ix < W_int and 0 <= iy < H_int:
            new_int_colors[_i] = interior_img_arr[iy, ix]
    interior_colors = new_int_colors
    print(f"  verts={len(interior_verts)}, tris={len(interior_tris)} "
          f"(photo sampled with x×{INTERIOR_PHOTO_X_STRETCH:.2f}, y×{INTERIOR_PHOTO_Y_STRETCH:.2f} stretch)")

    # --- Save all three meshes into a single npz with role tags.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_NPZ,
        upper_verts=upper_verts.astype(np.float32),
        upper_tris=upper_tris.astype(np.int32),
        upper_colors=upper_colors.astype(np.uint8),
        lower_verts=lower_verts.astype(np.float32),
        lower_tris=lower_tris.astype(np.int32),
        lower_colors=lower_colors.astype(np.uint8),
        interior_verts=interior_verts.astype(np.float32),
        interior_tris=interior_tris.astype(np.int32),
        interior_colors=interior_colors.astype(np.uint8),
    )
    print(f"\n[ok] {OUT_NPZ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
