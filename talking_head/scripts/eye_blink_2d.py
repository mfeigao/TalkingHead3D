"""2D eye-region cross-fade for blink animation.

Replaces mesh-based eye morph (which causes triangle compression /
stretching artifacts on the eyelids). The mesh stays at "eyes open"
geometry; per-frame we cross-fade pixels in the eye region between
warped eye_open.jpg and eye_close.jpg textures using a Y-clipped
paste so the lid appears to descend (not opacity-fade).

Helpers:
  load_eye_textures(dir) → (eye_open_img, eye_close_img, eye_open_lm_px,
                             eye_close_lm_px)
  apply_eye_crossfade(frame_rgb, current_lm_2d_px, textures, blink_w)
                       → modified frame_rgb (in place via copy)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# MediaPipe eye landmark IDs.
R_OUTER, R_INNER = 33, 133
L_OUTER, L_INNER = 263, 362
R_EYE_POLY = [33, 7, 163, 144, 145, 153, 154, 155,
              133, 173, 157, 158, 159, 160, 161, 246]
L_EYE_POLY = [263, 249, 390, 373, 374, 380, 381, 382,
              362, 398, 384, 385, 386, 387, 388, 466]
R_UPPER_MID, R_LOWER_MID = 159, 145
L_UPPER_MID, L_LOWER_MID = 386, 374


def load_eye_textures(dir_path: Path) -> dict[str, Any] | None:
    """Load eye_open.jpg, eye_close.jpg + 2D landmark positions from a
    pre-built `eye_textures/` directory. Returns None if files are
    missing (caller will skip the crossfade pass)."""
    base = Path(dir_path)
    open_path = base / "eye_open.jpg"
    close_path = base / "eye_close.jpg"
    lm_path = base / "landmarks_2d.json"
    if not (open_path.exists() and close_path.exists() and lm_path.exists()):
        return None
    open_img = cv2.imread(str(open_path))
    close_img = cv2.imread(str(close_path))
    if open_img is None or close_img is None:
        return None
    lm = json.loads(lm_path.read_text("utf-8"))
    return {
        "open_img": open_img,
        "close_img": close_img,
        "open_lm_px": np.array(lm["eye_open"], dtype=np.float32),
        "close_lm_px": np.array(lm["eye_closed"], dtype=np.float32),
    }


def _affine_for_eye(
    src_lm: np.ndarray, dst_lm: np.ndarray,
    outer_id: int, inner_id: int, upper_id: int, lower_id: int,
) -> np.ndarray:
    """SIMILARITY transform from the two eye-corner landmarks. Uniform
    scale + rotation + translation (4 DOF, no shear). This normalizes
    the source photo's eye size to the current frame's eye size — pure
    translation made the iris render at the source photo's pixel
    scale, which differed from the current rendered-frame scale and
    made the eyeballs look enlarged. A 3rd point (eye-center) is NOT
    used — it lies at the closed lid in the close photo and at the
    open mid-eye in the open photo, which introduces shear and
    squeezes the iris vertically."""
    src_pts = np.array([src_lm[outer_id], src_lm[inner_id]],
                       dtype=np.float32).reshape(-1, 1, 2)
    dst_pts = np.array([dst_lm[outer_id], dst_lm[inner_id]],
                       dtype=np.float32).reshape(-1, 1, 2)
    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
    return M


def _feathered_eye_mask(
    eye_poly_px: np.ndarray, shape: tuple[int, int],
    expand_px: int = 12, feather_px: int = 10,
) -> np.ndarray:
    """Soft alpha mask covering the eye polygon (expanded + blurred)."""
    H, W = shape
    mask = np.zeros((H, W), dtype=np.uint8)
    pts = eye_poly_px.astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    if expand_px > 0:
        k = np.ones((expand_px, expand_px), dtype=np.uint8)
        mask = cv2.dilate(mask, k)
    if feather_px > 0:
        ksize = feather_px * 2 + 1
        mask = cv2.GaussianBlur(mask, (ksize, ksize), feather_px / 2)
    return (mask.astype(np.float32) / 255.0)[:, :, None]


def apply_eye_crossfade(
    frame_rgb: np.ndarray,
    current_lm_2d_px: np.ndarray,
    textures: dict[str, Any],
    blink_weight: float,
) -> np.ndarray:
    """Apply Y-clipped paste blink to the rendered frame.

    `current_lm_2d_px`: (N, 2) array of mediapipe landmark positions
    PROJECTED TO SCREEN PIXELS for the current frame (accounting for
    head rotation + body burst). N must be ≥ 467.
    `blink_weight`: 0 (fully open) to 1 (fully closed).
    """
    # NEUTRAL state = pass-through. The mesh already renders the
    # neutral photo's eye region via vertex colors, so that IS the
    # "eyes open" state — no overlay needed.
    if blink_weight <= 1e-3:
        return frame_rgb

    # cv2 works in BGR; pyrender returns RGB. Convert in & out.
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    out = bgr.astype(np.float32).copy()

    close_img = textures["close_img"]
    close_lm = textures["close_lm_px"]

    for outer, inner, upper, lower, poly_ids in [
        (R_OUTER, R_INNER, R_UPPER_MID, R_LOWER_MID, R_EYE_POLY),
        (L_OUTER, L_INNER, L_UPPER_MID, L_LOWER_MID, L_EYE_POLY),
    ]:
        A_close = _affine_for_eye(close_lm, current_lm_2d_px, outer, inner, upper, lower)
        warped_close = cv2.warpAffine(close_img, A_close, (W, H)).astype(np.float32)

        # Y-clipped paste: upper lid descends from its open position
        # toward the lower lid. ABOVE current_lid_y → close-photo lid
        # skin replaces the mesh; BELOW → mesh pass-through (still
        # showing the open eye from the neutral texture).
        open_lid_y = float(current_lm_2d_px[upper, 1])
        lower_lid_y = float(current_lm_2d_px[lower, 1])
        current_lid_y = open_lid_y + blink_weight * (lower_lid_y - open_lid_y)

        ys = np.arange(H, dtype=np.float32)[:, None]
        FEATHER = 2.5
        vert_alpha = np.clip(
            (current_lid_y - ys) / (2.0 * FEATHER) + 0.5,
            0.0, 1.0,
        )
        vert_alpha = np.broadcast_to(vert_alpha[:, :, None], (H, W, 3))
        # Above lid (vert_alpha~1): use close-photo content.
        # Below lid (vert_alpha~0): use the rendered mesh as-is.
        blended = vert_alpha * warped_close + (1.0 - vert_alpha) * out

        # Composite into out via feathered eye-polygon alpha.
        poly_px = current_lm_2d_px[poly_ids]
        eye_alpha = _feathered_eye_mask(poly_px, (H, W))
        out = eye_alpha * blended + (1.0 - eye_alpha) * out

    return cv2.cvtColor(out.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
