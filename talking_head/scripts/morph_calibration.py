"""Shared morph-scale calibration logic.

Used by both 12_morph_rig.py (at rig build, so the jaw_drop TPS can
operate on the same scaled lip/mouth-open contributions that render will
apply) and 13_render_frames.py (at worker init, as a fallback when the
rig was built without precomputed scales).

The four module-level constants are the SINGLE SOURCE OF TRUTH for the
auto-calibration ceilings + targets.
"""

from __future__ import annotations

import numpy as np

# Fallback scale ceilings (cap on the auto-derived scale; the auto value
# is typically much smaller and dominates). Apply per-photo if the source
# disp is degenerate or empty.
LIP_PARTED_SCALE = 0.7
MOUTH_OPEN_SCALE = 0.5

# Target peak lip movement at audio = 1.0. These determine the
# auto-derived scales via `target / max_disp`.
TARGET_LIP_PARTING_MM = 3.5    # peak lips_parted contribution
TARGET_JAW_DROP_MM    = 5.0    # peak mouth_open MORPH contribution
                                # (separate from the synthetic disp_jaw_drop
                                # whose own per-video max is JAW_DROP_MM)


def auto_calibrate_morph_scales(
    base_points: np.ndarray,
    disp_lip_parted: np.ndarray,
    disp_mouth_open: np.ndarray,
) -> tuple[float, float]:
    """Compute lp_scale and mo_scale that bring the peak lip-area
    displacements down to the TARGET_*_MM values.

    Falls back to the hard ceilings (LIP_PARTED_SCALE / MOUTH_OPEN_SCALE)
    if the lip region has no verts or displacements are degenerate.

    The lip-area mask is a coarse XY box around the lip region that
    captures both the upper and lower lip mesh verts at neutral.
    """
    pts = base_points
    lip_area = (
        (pts[:, 1] > -50) & (pts[:, 1] < -20) & (np.abs(pts[:, 0]) < 35)
    )
    if lip_area.sum() == 0:
        return LIP_PARTED_SCALE, MOUTH_OPEN_SCALE
    lp_max = float(np.linalg.norm(disp_lip_parted[lip_area], axis=1).max())
    mo_max = float(np.linalg.norm(disp_mouth_open[lip_area], axis=1).max())
    lp_scale = min(TARGET_LIP_PARTING_MM / max(lp_max, 1e-6), LIP_PARTED_SCALE)
    mo_scale = min(TARGET_JAW_DROP_MM    / max(mo_max, 1e-6), MOUTH_OPEN_SCALE)
    return lp_scale, mo_scale
