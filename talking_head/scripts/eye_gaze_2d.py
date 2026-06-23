"""2D iris-shift overlay to simulate procedural eye movements.

The mesh already renders the eye region with vertex colors baked from
the neutral photo — including the iris. To "move" the eyes per frame
we extract a circular iris disc from the rendered frame, paste it
back at a shifted position, and fill the vacated original-iris spot
with a sample of nearby sclera color.

Iris position + radius come from MediaPipe iris landmarks (478-model):
  - Right eye: center=468, perimeter=469-472
  - Left  eye: center=473, perimeter=474-477

The gaze schedule generates small offsets in pixel space:
  - Default: gaze near (0, 0) center with low-amplitude noise.
  - Occasional saccades: 150-200ms ballistic shift to a random target
    within ±5 px, hold briefly, then return.

Helpers:
  build_iris_info(neutral_lm_3d) ->
      {center_3d_R, center_3d_L, radius_3d} — anchors in mesh space.
  gaze_schedule(duration_s, seed) ->
      list[tuple[float, float, float]]: (start_t, end_t, target_dx, target_dy)
  gaze_offset(t, schedule) -> (dx, dy) in pixels at time t.
  apply_iris_shift(frame_rgb, iris_R_px, iris_L_px, radius_px, dx, dy)
      -> modified frame_rgb.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

R_IRIS_CENTER, R_IRIS_PERIM = 468, (469, 470, 471, 472)
L_IRIS_CENTER, L_IRIS_PERIM = 473, (474, 475, 476, 477)


def build_iris_info(lm_3d: np.ndarray) -> dict:
    """Extract iris-center 3D anchors + average radius from a 478-landmark
    array (in mesh-space mm). Returns dict to embed in the rig."""
    if lm_3d.shape[0] < 478:
        return {}
    R_c = lm_3d[R_IRIS_CENTER, :3].astype(np.float32)
    L_c = lm_3d[L_IRIS_CENTER, :3].astype(np.float32)
    R_r = float(np.mean([
        np.linalg.norm(lm_3d[p, :3] - R_c) for p in R_IRIS_PERIM
    ]))
    L_r = float(np.mean([
        np.linalg.norm(lm_3d[p, :3] - L_c) for p in L_IRIS_PERIM
    ]))
    return {
        "iris_R_center_3d": R_c,
        "iris_L_center_3d": L_c,
        "iris_radius_mm": 0.5 * (R_r + L_r),
    }


def gaze_schedule(
    duration_s: float, seed: int = 17
) -> list[tuple[float, float, float, float]]:
    """List of (start, end, dx_px, dy_px) saccade events. The dx/dy is the
    TARGET offset during the event window — gaze_offset interpolates
    along the window."""
    rng = np.random.RandomState(seed)
    out: list[tuple[float, float, float, float]] = []
    t = 0.4  # first saccade a bit after start
    while t < duration_s:
        # Saccade duration: 60-120 ms (fast).
        dur = float(rng.uniform(0.06, 0.12))
        # Saccade amplitude. Iris may move freely; the eyelid Y clip
        # in apply_iris_shift naturally occludes the iris when it goes
        # above the upper lid or below the lower lid (mimics real
        # eyelid occlusion).
        dx = float(rng.uniform(-8.0, 8.0))
        dy = float(rng.uniform(-3.0, 3.0))
        out.append((t, t + dur, dx, dy))
        # Hold period after the saccade: 0.8-2.4 s before next saccade.
        gap = float(rng.uniform(0.8, 2.4))
        t += dur + gap
    return out


def gaze_offset(
    t: float, schedule: list[tuple[float, float, float, float]]
) -> tuple[float, float]:
    """Evaluate the gaze schedule at time t. Cosine ease in/out within
    each saccade window; gaze returns to (0, 0) between saccades. The
    NEXT saccade's target accumulates from the previous resting offset
    (which is 0)."""
    last_end = 0.0
    last_target = (0.0, 0.0)
    for start, end, tx, ty in schedule:
        if t < start:
            # Between saccades — gaze at last target, decaying back to 0
            # over the gap.
            gap_frac = (t - last_end) / max(start - last_end, 1e-6)
            decay = 0.5 + 0.5 * math.cos(math.pi * min(1.0, gap_frac))
            return last_target[0] * decay, last_target[1] * decay
        if t <= end:
            # Inside the saccade window: ease 0 -> target.
            phase = (t - start) / max(end - start, 1e-6)
            ease = 0.5 - 0.5 * math.cos(math.pi * phase)
            return tx * ease, ty * ease
        last_end = end
        last_target = (tx, ty)
    # After the last saccade — decay to 0.
    decay = max(0.0, 1.0 - (t - last_end) / 1.0)
    return last_target[0] * decay, last_target[1] * decay


def _sample_iris_ring_color(
    bgr: np.ndarray, cx: int, cy: int, r: int
) -> np.ndarray:
    """Mean color of a thin ring just OUTSIDE r. With the full-iris
    shift (r ≈ 0.95 × iris_radius), sampling at r+1..r+3 picks up
    SCLERA pixels (the white/pink eye area surrounding the iris). The
    original iris location is backfilled with this sclera color before
    the moved iris is composited at the shifted position. Brightest-
    pixel selection (75th percentile) keeps the lashes/lid skin from
    biasing the sample dark."""
    H, W = bgr.shape[:2]
    ring_inner = r + 1
    ring_outer = r + 3
    ys, xs = np.ogrid[-ring_outer:ring_outer + 1, -ring_outer:ring_outer + 1]
    d2 = xs ** 2 + ys ** 2
    mask = (d2 >= ring_inner ** 2) & (d2 <= ring_outer ** 2)
    y0, y1 = max(0, cy - ring_outer), min(H, cy + ring_outer + 1)
    x0, x1 = max(0, cx - ring_outer), min(W, cx + ring_outer + 1)
    mh, mw = y1 - y0, x1 - x0
    if mh <= 0 or mw <= 0:
        return np.array([100, 80, 60], dtype=np.uint8)  # brownish fallback
    patch = bgr[y0:y1, x0:x1]
    sub_mask = mask[
        (ring_outer - (cy - y0)):(ring_outer - (cy - y0) + mh),
        (ring_outer - (cx - x0)):(ring_outer - (cx - x0) + mw),
    ]
    pixels = patch[sub_mask]
    if pixels.size == 0:
        return np.array([220, 215, 210], dtype=np.uint8)  # pale sclera fallback
    # 75th-percentile-bright pixels only — sclera is the brightest part
    # of the eye area, lashes/lid skin would bias the mean dark.
    brightness = pixels.astype(np.int32).sum(axis=1)
    bright_thr = float(np.percentile(brightness, 75))
    top = pixels[brightness >= bright_thr]
    if top.size == 0:
        return pixels.mean(axis=0).astype(np.uint8)
    return top.mean(axis=0).astype(np.uint8)


def apply_iris_shift(
    frame_rgb: np.ndarray,
    iris_R_px: tuple[float, float],
    iris_L_px: tuple[float, float],
    radius_px: float,
    dx_px: float,
    dy_px: float,
    eyelid_R: tuple[float, float] | None = None,
    eyelid_L: tuple[float, float] | None = None,
) -> np.ndarray:
    """Shift each iris disc by (dx, dy) pixels. Fills the original disc
    location with sampled sclera color, then composites the disc back
    at the shifted position with a feathered circular mask.

    eyelid_R / eyelid_L: optional (upper_y, lower_y) tuples in screen
    pixels. When provided, the shifted iris is CLIPPED to stay within
    the eyelid Y range — anything pasted ABOVE the upper lid or BELOW
    the lower lid is suppressed. This matches anatomy: real eyelids
    occlude the upper/lower portion of the iris during gaze shifts.
    """
    if abs(dx_px) < 0.5 and abs(dy_px) < 0.5:
        return frame_rgb

    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    out = bgr.copy()

    # Shift the FULL iris (pupil + iris ring) — user observed that the
    # 60% pupil-core approach left a stationary outer ring around the
    # shifting pupil, which read as broken motion. The whole iris disc
    # moves together now. Feather kept wide so the disc edge fades
    # smoothly into the surrounding sclera/lashes.
    r = max(2, int(round(0.95 * radius_px)))
    pad = r + 8
    yy, xx = np.mgrid[-pad:pad + 1, -pad:pad + 1].astype(np.float32)
    dist = np.sqrt(xx ** 2 + yy ** 2)
    FEATHER = 6.0
    soft = np.clip((r + 0.5 - dist) / FEATHER + 0.5, 0.0, 1.0)

    # Translated copy of the whole frame (source pixels for the iris disc
    # at its shifted position). Done once and reused for both eyes.
    M = np.array([[1.0, 0.0, dx_px], [0.0, 1.0, dy_px]], dtype=np.float32)
    translated = cv2.warpAffine(bgr, M, (W, H), borderMode=cv2.BORDER_REPLICATE)

    for (cx_f, cy_f), eyelid in (
        (iris_R_px, eyelid_R), (iris_L_px, eyelid_L),
    ):
        cx, cy = int(round(cx_f)), int(round(cy_f))

        # Step 1: SMOOTH the area at the ORIGINAL iris location with a
        # Gaussian blur. Inside the iris-disc soft mask, the local
        # patch is replaced by a heavily blurred version of itself.
        # The iris pattern smears into the surrounding sclera/lashes
        # tones, so when the (sharp) iris is composited at the shifted
        # position below, there's no harsh light-colored ring left at
        # the original location — just a soft fade that blends with
        # the surrounding eye area.
        y0, y1 = max(0, cy - pad), min(H, cy + pad + 1)
        x0, x1 = max(0, cx - pad), min(W, cx + pad + 1)
        if y1 - y0 < 2 * r or x1 - x0 < 2 * r:
            continue
        local_cy, local_cx = cy - y0, cx - x0
        sm = soft[
            (pad - local_cy):(pad - local_cy + (y1 - y0)),
            (pad - local_cx):(pad - local_cx + (x1 - x0)),
        ][:, :, None]
        patch_now = out[y0:y1, x0:x1]
        # Heavy blur — sigma scales with iris radius so larger eyes
        # get proportionally more smoothing. r/2.5 ≈ 10 px for our
        # iris ≈ 25 px radius.
        sigma_blur = max(3.0, r / 2.5)
        blurred_patch = cv2.GaussianBlur(
            patch_now, (0, 0), sigmaX=sigma_blur, sigmaY=sigma_blur,
        ).astype(np.float32)
        patch_now_f = patch_now.astype(np.float32)
        out[y0:y1, x0:x1] = (sm * blurred_patch + (1.0 - sm) * patch_now_f)\
            .clip(0, 255).astype(np.uint8)

        # Step 2: paste the iris disc at the shifted position.
        sx, sy = int(round(cx + dx_px)), int(round(cy + dy_px))
        sy0, sy1 = max(0, sy - pad), min(H, sy + pad + 1)
        sx0, sx1 = max(0, sx - pad), min(W, sx + pad + 1)
        if sy1 - sy0 < 2 * r or sx1 - sx0 < 2 * r:
            continue
        local_sy, local_sx = sy - sy0, sx - sx0
        sm2 = soft[
            (pad - local_sy):(pad - local_sy + (sy1 - sy0)),
            (pad - local_sx):(pad - local_sx + (sx1 - sx0)),
        ][:, :, None].copy()
        # Eyelid clip: kill the iris paste outside the eyelid Y range so
        # the iris can't render ABOVE the upper lid or BELOW the lower
        # lid. Real eyelids occlude the iris during gaze shifts; this
        # mimics that occlusion in 2D image space.
        if eyelid is not None:
            upper_y, lower_y = eyelid
            # Pixel-row indices in [sy0, sy1) of the composite slab:
            row_global_y = np.arange(sy0, sy1).reshape(-1, 1, 1)
            inside = (row_global_y >= int(round(upper_y))) & (row_global_y <= int(round(lower_y)))
            sm2 = sm2 * inside.astype(sm2.dtype)
        dst = translated[sy0:sy1, sx0:sx1].astype(np.float32)
        cur = out[sy0:sy1, sx0:sx1].astype(np.float32)
        out[sy0:sy1, sx0:sx1] = (sm2 * dst + (1.0 - sm2) * cur)\
            .clip(0, 255).astype(np.uint8)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
