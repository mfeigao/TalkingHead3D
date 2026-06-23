"""Render the Track 2 talking-head animation to a PNG frame sequence.

Per frame (at 25 fps over the full audio duration):
  1. Compute morph weights for that frame:
     - lip_parted, mouth_open : from 11_audio_viseme.py output
     - eye_blink              : procedural (gaussian-jittered timing)
  2. Deform the base mesh:
     verts = base + sum(weights[role] * disp[role])
  3. Apply procedural head sway (rotation around Y/X axes, ±10° cap).
  4. Render the deformed mesh via pyrender's offscreen renderer with the
     mesh's per-vertex colors.
  5. Save PNG.

Inputs:
  prototype/output/track2/morph_rig.npz        (from 12_morph_rig.py)
  prototype/output/track2/viseme_frames.json   (from 11_audio_viseme.py)

Outputs:
  prototype/output/track2/frames/frame_NNNNN.png

CLI:
  --frame N            : render only frame N (default: 0 — useful for tuning)
  --all                : render every frame
  --width / --height   : output resolution (default 1080x1920, locked v1 spec)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Pyrender's OffscreenRenderer uses pyglet's hidden-window mode on Windows
# by default. Do NOT set PYOPENGL_PLATFORM=egl here — EGL is a Linux/Mac
# backend and is missing from typical Windows installs (raises ImportError
# at OpenGL.platform load time).

import pyrender  # noqa: E402
import trimesh   # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
RIG_PATH = ROOT / "prototype" / "output" / "track2" / "morph_rig.npz"
RIG_META_PATH = ROOT / "prototype" / "output" / "track2" / "morph_rig.json"
VISEME_PATH = ROOT / "prototype" / "output" / "track2" / "viseme_frames.json"
FRAMES_DIR = ROOT / "prototype" / "output" / "track2" / "frames"

# Tooth-sprite composite (optional — disabled if files missing).
TOOTH_SPRITE_PATH = ROOT / "prototype" / "output" / "track2" / "tooth_sprite.png"
TOOTH_SPRITE_META_PATH = ROOT / "prototype" / "output" / "track2" / "tooth_sprite_meta.json"
# Bundle JSON for landmark lookup (needed to position the sprite at the mouth).
INPUT_DIR = ROOT / "InputPicturesForPrototype"
BUNDLE_PATH = INPUT_DIR / "head_meshes.json"

# Tooth-sprite composite controls.
# Opacity goes from 0 (lips closed) to 1 (lips parted enough to see teeth)
# linearly between these thresholds on the lip_parted weight.
TOOTH_OPACITY_THRESHOLD_LOW = 0.10   # below this: teeth invisible
TOOTH_OPACITY_THRESHOLD_HIGH = 0.30  # above this: teeth fully opaque
# Sprite scale relative to mesh-space mouth width.
# Sprite source covers ~47 mm of mouth area; the rendered face's mouth is
# the projection of those same mm. We scale by (rendered mouth width /
# source mouth width). This stays stable across head-pose changes.
TOOTH_SCALE_FUDGE = 1.0

# Locked Track 2 v1 spec (matches Track 1's compose output).
DEFAULT_W = 1080
DEFAULT_H = 1920
DEFAULT_FPS = 25

# Morph-weight controls (override via CLI if needed).
# The mouth_open + lip_parted reference photos are EXTREMES (full yawn,
# lips fully parted). Audio-driven weights of 1.0 would hit those extremes
# on loud syllables — too theatrical for normal speech. Scale + cap them
# to natural-talking range. These come from visual review of v1 output.
# Morph-weight clamps. These are AUTO-CALIBRATED at rig-load time based on
# the actual displacement magnitudes in the rig's lip region (see
# auto_calibrate_morph_scales). The constants here are FALLBACK defaults
# in case calibration fails or the rig has degenerate displacements.
# Target peak lip movement at audio=1.0:
#   - lips_parted contributes ~3 mm of vertical lip aperture
#   - mouth_open contributes ~2 mm of jaw drop
# = ~5 mm total parting, which is a natural-speech range.
LIP_PARTED_SCALE = 0.7    # fallback only; auto-calibrated overrides
LIP_PARTED_MAX = 0.7
MOUTH_OPEN_SCALE = 0.5
MOUTH_OPEN_MAX = 0.5
TARGET_LIP_PARTING_MM = 3.5    # peak lip-parted contribution at audio=1.0 (was 5.0)
TARGET_JAW_DROP_MM = 5.0       # peak mouth-open MORPH contribution at audio=1.0
                               # in the lip area. Safe to bump because the
                               # morph is now GATED to verts at/below the lip
                               # seam — upper lip is excluded so over-scaling
                               # no longer makes it wave. 5 mm gives a
                               # visibly-wider mouth aperture on loud vowels.
EYE_CLOSED_BOOST = 0.85        # cap blink at ~85% closure so the lid never
                               # fully reaches the eye center — natural blinks
                               # in talking-head videos rarely look fully shut
                               # (and 100% close exposes the lower-lid open-
                               # photo content awkwardly at the transition)


def auto_calibrate_morph_scales(rig: dict) -> tuple[float, float]:
    """Compute (lip_parted_scale, mouth_open_scale) based on the rig's actual
    displacement magnitudes in the lip region. Returns scales that bring
    peak audio-driven motion to the target physical mm above.

    Falls back to the hardcoded defaults if the lip region has no verts
    or displacements are degenerate."""
    pts = rig["base_points"]
    lip_area = (
        (pts[:, 1] > -50) & (pts[:, 1] < -20) & (np.abs(pts[:, 0]) < 35)
    )
    if lip_area.sum() == 0:
        return LIP_PARTED_SCALE, MOUTH_OPEN_SCALE
    lp_max = float(np.linalg.norm(rig["disp_lip_parted"][lip_area], axis=1).max())
    mo_max = float(np.linalg.norm(rig["disp_mouth_open"][lip_area], axis=1).max())
    lp_scale = min(TARGET_LIP_PARTING_MM / max(lp_max, 1e-6), LIP_PARTED_SCALE)
    mo_scale = min(TARGET_JAW_DROP_MM / max(mo_max, 1e-6), MOUTH_OPEN_SCALE)
    return lp_scale, mo_scale

# Lip-closure correction is now AUTO-DERIVED at rig build time from the
# inner-lip-landmark Y gap (see 12_morph_rig.py). Loaded from the rig's
# `lip_closure_correction` field. Falls back to 0 (no correction) if the
# rig was built before this was added.

# Head-rotation skinning. The HEAD envelope's lateral half-width and
# bottom edge are derived directly from the rig's face landmarks and
# mesh, not hardcoded:
#   half-width  = max |X| over the face landmarks (the widest face
#                 landmark; everything LATERALLY beyond it is either
#                 shoulder mesh or non-face extrapolation)
#   bottom edge = topmost Y of any TRIANGULATED mesh vertex with
#                 |X| > face_x_max AND Y < chin_y (i.e. the actual
#                 shoulder edge — the highest point the shoulder
#                 silhouette reaches)
#
# Smooth radial falloff outside that envelope means triangles spanning
# the boundary get C¹-continuous interpolated weights — no shear, so
# the shoulders don't appear to rotate even when the head does.
HEAD_FADE_MM = 10.0            # cosine fade band thickness outside the envelope
PIVOT_BELOW_CHIN_MM = 25.0     # rotation pivot sits inside the neck zone

# Jaw drop magnitude — multiplied by the CALIBRATED mouth_open weight
# (mo_w, not the raw audio) so jaw motion stays in proportion to the
# lip-parting morph instead of running away on loud syllables.
# Global mouth-open scale. 1.0 = baseline (~7 mm peak lower-teeth /
# ~8 mm peak chin via disp_jaw_drop). 2.0 doubles both — wider mouth
# motion, useful when the audio is more expressive or for emphatic
# delivery. Applied at render time, no rig rebuild needed.
MOUTH_OPEN_FACTOR = 1.0
JAW_DROP_MM = 8.0    # peak lower-teeth drop at audio = 1.0. Multiplied
                      # by MOUTH_OPEN_FACTOR at render time.

# Lip-saturation cap (2026-06-22). The lower lip follows the chin 1:1
# up to LIP_SAT_MM, then stops while the chin (and the lower teeth)
# keep dropping. ANATOMICAL_MAXJD_MM is the global anatomical limit;
# LIP_SAT_MM = 0.5 × that. For the current 8 mm rig the cap never
# fires (8 < 12.5); it only matters if the rig is rebuilt at a
# larger amplitude (e.g. 20-25 mm).
ANATOMICAL_MAXJD_MM = 25.0
LIP_SAT_MM = 0.5 * ANATOMICAL_MAXJD_MM   # = 12.5 mm
# Master kill switch for the jaw-drop pipeline (lower-teeth Y shift +
# face-mesh TPS jaw_disp). Lip-parted / mouth-open lip morphs are
# NOT affected. Turn off while we iterate on teeth/segmentation; the
# entire face just keeps its lip motion without the chin dropping.
JAW_DROP_ENABLED = True

# Procedural drivers — see STATUS.md.
#
# Head motion: SCHEDULE of motion bursts separated by stillness intervals.
# During a burst the head moves in some combination of yaw/pitch/roll
# with a smooth bell-curve envelope (ease in → peak → ease out). Between
# bursts the head is still.
#
# Per-burst random amplitudes by axis:
#   - Yaw   (left/right turn): 3-6° (60% chance of activation)
#   - Pitch (up/down nod):     2-4° (40% chance of activation)
#   - Roll  (left/right TILT): 5-15° (40% chance of activation)
# At least one axis is always non-zero per burst (yaw is the fallback).
#
# Other schedule parameters:
#   - Initial settle:        2.0 sec
#   - Burst duration:        3.0 — 5.0 sec
#   - Intra-burst frequency: 0.2 — 0.35 Hz
#   - Inter-burst gap:       4.0 — 8.0 sec

# Continuous multi-octave head motion: 5 sine bands per axis, all at
# IRRATIONAL frequencies (no simple ratios) so the combined pattern
# never repeats and doesn't have the back-and-forth pendulum signature
# of a 3-band model. The bands cover from very slow drift (~25 s arc)
# to micro-jitter (~1.2 s) so multiple time scales overlay.
#
# Bands per axis (Hz, with mean periods):
#   very slow:  0.038 - 0.051     (~20 - 26 s)
#   slow:       0.097 - 0.121     (~8 - 10 s)
#   medium:     0.197 - 0.231     (~4 - 5 s)
#   fast:       0.413 - 0.487     (~2 - 2.5 s)
#   micro:      0.776 - 0.913     (~1.1 - 1.3 s)
# Each axis uses a different combination so yaw / pitch / roll never
# move in lockstep. Phases are random-looking (radians) for the same
# reason. Amplitudes scale down at higher frequencies so the fast bands
# contribute texture, not large excursions.

# Global head + body motion scale. 1.0 = baseline (subtle). 2.0 matches
# online talking-head motion. Multiplied into both head rotation amps
# and body-burst trans/rot below.
MOTION_FACTOR = 2.0
HEAD_YAW_AMPS = tuple(MOTION_FACTOR * a for a in (0.8, 0.5, 0.4, 0.2, 0.15))
HEAD_PITCH_AMPS = tuple(MOTION_FACTOR * a for a in (0.5, 0.3, 0.3, 0.15, 0.1))
HEAD_ROLL_AMPS = tuple(MOTION_FACTOR * a for a in (0.7, 0.4, 0.3, 0.2, 0.15))

HEAD_YAW_FREQS = (0.043, 0.108, 0.231, 0.487, 0.851)
HEAD_PITCH_FREQS = (0.051, 0.121, 0.218, 0.413, 0.776)
HEAD_ROLL_FREQS = (0.038, 0.097, 0.197, 0.439, 0.913)

HEAD_YAW_PHASES = (0.32, 1.74, 4.21, 2.05, 5.83)
HEAD_PITCH_PHASES = (2.11, 5.52, 3.07, 0.48, 4.36)
HEAD_ROLL_PHASES = (4.63, 2.81, 1.38, 5.17, 0.74)

# Brow / forehead procedural driver. Smooth sum-of-sines at sub-Hz
# frequencies (the natural cadence of speech-related eyebrow motion),
# centered so the brow is usually at ~30 % lift with occasional
# emphasis up to ~80 % and occasional flat-rest at 0 %. Completely
# decoupled from the blink schedule — the eye and brow morphs share
# no driver.
BROW_LIFT_AMPS = (0.22, 0.16, 0.10, 0.07)
BROW_LIFT_FREQS = (0.073, 0.181, 0.343, 0.617)
BROW_LIFT_PHASES = (1.23, 3.47, 5.89, 2.04)
BROW_LIFT_BIAS = 0.30   # DC offset → typical resting lift


def brow_lift_weight(t: float) -> float:
    """Brow-raise morph weight at time t. Range [0, 1]."""
    two_pi = 2.0 * math.pi
    s = sum(a * math.sin(two_pi * f * t + p)
            for a, f, p in zip(BROW_LIFT_AMPS, BROW_LIFT_FREQS, BROW_LIFT_PHASES))
    return max(0.0, min(1.0, BROW_LIFT_BIAS + s))


def _head_motion_schedule(duration_s: float, seed: int = 43) -> None:
    """Continuous motion is parameter-free at runtime — there's no
    discrete schedule. Kept as a no-op so the call site doesn't need
    to know whether the implementation is keyframed or analytical."""
    return None


def head_yaw_pitch_roll_deg(t: float, _schedule=None) -> tuple[float, float, float]:
    """Return (yaw, pitch, roll) in degrees at time t. Each axis is a
    sum-of-sines at three frequency bands so the head is always moving
    subtly — never freezes — and the combination of axes feels organic
    rather than choreographed."""
    two_pi = 2.0 * math.pi
    yaw = sum(a * math.sin(two_pi * f * t + p)
              for a, f, p in zip(HEAD_YAW_AMPS, HEAD_YAW_FREQS, HEAD_YAW_PHASES))
    pitch = sum(a * math.sin(two_pi * f * t + p)
                for a, f, p in zip(HEAD_PITCH_AMPS, HEAD_PITCH_FREQS, HEAD_PITCH_PHASES))
    roll = sum(a * math.sin(two_pi * f * t + p)
               for a, f, p in zip(HEAD_ROLL_AMPS, HEAD_ROLL_FREQS, HEAD_ROLL_PHASES))
    return (yaw, pitch, roll)


# Body-burst motion. The head's skinning leaves the body fully static —
# which reads as "frozen" in long clips. Real people make occasional
# small whole-body adjustments (settling into the chair, shifting
# weight). Add sparse rigid-body bursts: every ~8-15 s a small (~3 mm,
# ~1°) translation + rotation applied to the ENTIRE mesh, with a
# cosine-bell envelope so each burst eases in and out.
BODY_BURST_TRANS_MM = 3.0      # peak translation per axis (±)
BODY_BURST_ROT_DEG = 1.0       # peak rotation per axis (±)
BODY_BURST_DUR_S = (2.0, 3.5)  # burst duration range
BODY_BURST_GAP_S = (8.0, 15.0) # gap between bursts
BODY_BURST_SETTLE_S = 4.0      # initial settle before first burst


def _body_burst_schedule(duration_s: float, seed: int = 51) -> list[tuple]:
    """Return [(start, end, dx, dy, dz, rx, ry, rz)] burst events.
    Each burst has random small translation + rotation; envelope ramps
    up to peak at midpoint then back to zero."""
    rng = np.random.RandomState(seed)
    out: list[tuple] = []
    t = BODY_BURST_SETTLE_S
    while t < duration_s - 2.0:
        dur = float(rng.uniform(*BODY_BURST_DUR_S))
        dx = float(rng.uniform(-BODY_BURST_TRANS_MM, BODY_BURST_TRANS_MM))
        dy = float(rng.uniform(-BODY_BURST_TRANS_MM, BODY_BURST_TRANS_MM))
        dz = float(rng.uniform(-BODY_BURST_TRANS_MM, BODY_BURST_TRANS_MM))
        rx = float(rng.uniform(-BODY_BURST_ROT_DEG, BODY_BURST_ROT_DEG))
        ry = float(rng.uniform(-BODY_BURST_ROT_DEG, BODY_BURST_ROT_DEG))
        rz = float(rng.uniform(-BODY_BURST_ROT_DEG, BODY_BURST_ROT_DEG))
        out.append((t, t + dur, dx, dy, dz, rx, ry, rz))
        gap = float(rng.uniform(*BODY_BURST_GAP_S))
        t += dur + gap
    return out


def body_burst_transform(t: float, schedule: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Return (R 3x3, t_vec 3) for the body transform at time t. Identity
    when no burst is active."""
    for (start, end, dx, dy, dz, rx, ry, rz) in schedule:
        if start <= t < end:
            phase = (t - start) / (end - start)
            env = 0.5 - 0.5 * math.cos(2 * math.pi * phase)  # cosine bell
            R = head_rotation_matrix(ry * env, rx * env, rz * env)
            return R, np.array([dx * env, dy * env, dz * env], dtype=np.float32)
        if t < start:
            break
    return np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)

# Eye blinks — gaussian-jittered timing, ~200-300ms envelope.
# Pre-compute blink event times deterministically so each frame's render
# matches across reruns of the same audio.
def _blink_schedule(duration_s: float, seed: int = 42) -> list[tuple[float, float]]:
    """Return [(start_t, end_t)] pairs covering the duration."""
    rng = np.random.RandomState(seed)
    out: list[tuple[float, float]] = []
    t = 0.5  # first blink after half a second of "settle"
    while t < duration_s:
        # Blink lasts 200-300ms.
        dur = float(rng.uniform(0.20, 0.30))
        out.append((t, t + dur))
        # Gap until next blink: 2.5-5.5s, gaussian jitter around midpoint.
        gap = float(rng.uniform(2.5, 5.5))
        t += dur + gap
    return out

def blink_weight(t: float, schedule: list[tuple[float, float]]) -> float:
    """Envelope: 0 → 1 (at midpoint) → 0 over the blink window."""
    for start, end in schedule:
        if start <= t <= end:
            # Cosine ease 0..1..0 across the window.
            phase = (t - start) / (end - start)  # 0..1
            return 0.5 - 0.5 * math.cos(2 * math.pi * phase)
        if t < start:
            break
    return 0.0


def load_rig(path: Path) -> dict:
    """Load the npz morph rig built by 12_morph_rig.py.

    Also attempts to load sibling eye_textures/ directory for the 2D
    eye crossfade. If present, rig["eye_textures"] = dict with
    open_img, close_img, open_lm_px, close_lm_px arrays.
    """
    z = np.load(path)
    rig = {
        "base_points":     z["base_points"],
        "base_triangles":  z["base_triangles"],
        "base_colors":     z["base_colors"] if "base_colors" in z.files else None,
        "base_normals":    z["base_normals"] if "base_normals" in z.files else None,
        "disp_lip_parted": z["disp_lip_parted"],
        "disp_mouth_open": z["disp_mouth_open"],
        "disp_eye_closed": z["disp_eye_closed"],
        "disp_brow_raise": z["disp_brow_raise"] if "disp_brow_raise" in z.files else None,
        "disp_jaw_drop": z["disp_jaw_drop"] if "disp_jaw_drop" in z.files else None,
        "glasses_xy_shadow":
            (z["glasses_xy_shadow"].astype(bool) if "glasses_xy_shadow" in z.files else None),
        "glasses_front_z":
            (float(z["glasses_front_z"]) if "glasses_front_z" in z.files else None),
        "chin_landmark":   z["chin_landmark"] if "chin_landmark" in z.files else None,
        "neutral_landmarks": z["neutral_landmarks"] if "neutral_landmarks" in z.files else None,
        "lip_closure_correction":
            float(z["lip_closure_correction"]) if "lip_closure_correction" in z.files else 0.0,
        "lower_teeth_mask": (z["lower_teeth_mask"].astype(bool)
                             if "lower_teeth_mask" in z.files else None),
        "upper_teeth_mask": (z["upper_teeth_mask"].astype(bool)
                             if "upper_teeth_mask" in z.files else None),
        "lower_lip_inner_vert_idx": (int(z["lower_lip_inner_vert_idx"])
                                     if "lower_lip_inner_vert_idx" in z.files else None),
        "lower_lip_inner_base_y": (float(z["lower_lip_inner_base_y"])
                                    if "lower_lip_inner_base_y" in z.files else None),
        "bg_color": (z["bg_color"].astype(np.uint8) if "bg_color" in z.files else None),
    }
    # Load eye-blink textures from sibling eye_textures/ dir.
    try:
        from eye_blink_2d import load_eye_textures as _load_eye_tex
        eye_dir = Path(path).parent / "eye_textures"
        et = _load_eye_tex(eye_dir)
        if et is not None:
            rig["eye_textures"] = et
            print(f"  [eye-blink] loaded textures from {eye_dir.name}/")
    except Exception as _e:
        print(f"  [eye-blink] WARN: couldn't load eye_textures: {_e}")
    return rig


def level_rig_inplace(
    rig: dict, head_weight: np.ndarray
) -> float:
    """Roll-level the rig in place — but ONLY the head. Computes the angle
    between the forehead→chin landmark line and screen vertical (+Y),
    then applies a Z-rotation around the chin pivot. The rotation is
    blended by `head_weight` so the body (shoulders, collar, chest)
    stays horizontal — only the head + hair tilts to vertical, exactly
    like the runtime head rotation.

    Earlier version rotated the ENTIRE mesh including the body, which
    visibly tilted the shoulders by the same 5° even though the body
    was already horizontal in the source. The fix mirrors runtime: same
    pivot, same weight buffer.

    Returns the detected tilt angle in degrees (for logging).
    """
    if rig.get("neutral_landmarks") is None or rig.get("chin_landmark") is None:
        return 0.0
    lm = rig["neutral_landmarks"]
    FOREHEAD, CHIN = 10, 152
    vec = lm[FOREHEAD] - lm[CHIN]
    angle_rad = math.atan2(float(vec[0]), float(vec[1]))
    angle_deg = math.degrees(angle_rad)
    if abs(angle_deg) < 0.05:
        return angle_deg
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    # Pivot: same as runtime head rotation (chin nudged into the neck).
    pivot = rig["chin_landmark"].copy()
    pivot[1] = float(rig["chin_landmark"][1]) - PIVOT_BELOW_CHIN_MM
    # Skin-rotate base_points (points: rotate around pivot, blend by weight).
    base = rig["base_points"]
    rotated = ((base - pivot) @ Rz.T) + pivot
    rig["base_points"] = (base + head_weight[:, None] * (rotated - base)).astype(np.float32)
    # Landmarks: all on the face → uniformly rotate (no weight blend).
    rig["neutral_landmarks"] = (
        ((rig["neutral_landmarks"] - pivot) @ Rz.T) + pivot
    ).astype(np.float32)
    rig["chin_landmark"] = (
        ((rig["chin_landmark"] - pivot) @ Rz.T) + pivot
    ).astype(np.float32)
    # Displacements are 3D VECTORS (not points), so rotate without pivot;
    # blend by skinning weight so body verts (where disp is TPS leakage)
    # are unaffected.
    # 2026-06-22: added disp_jaw_drop. Was missing — disp_jaw_drop is
    # computed in the pre-leveling rig coordinate frame; without rotating
    # it here, after leveling the mesh, the jaw_drop pulled at the tilted
    # face-Y angle instead of straight down → "all moving to wrong
    # direction" on tilted source photos.
    for k in ("disp_lip_parted", "disp_mouth_open", "disp_eye_closed",
              "disp_brow_raise", "disp_jaw_drop"):
        d = rig.get(k)
        if d is None:
            continue
        rotated_d = d @ Rz.T
        rig[k] = (d + head_weight[:, None] * (rotated_d - d)).astype(np.float32)
    return angle_deg


def derive_head_envelope(
    verts: np.ndarray, triangles: np.ndarray, landmarks: np.ndarray, chin_y: float
) -> tuple[float, float]:
    """Compute the head envelope (head_x_max, shoulder_top_y) from the
    rig's actual landmarks and rendered (triangulated) mesh.

    head_x_max:  max |X| of any TRIANGULATED mesh vertex ABOVE chin_y —
                  this captures the full visible head silhouette including
                  hair, ears, glasses. Using face-landmark width alone
                  (~75 mm here) clips the hair (~86 mm); using the rendered
                  silhouette ensures the hair rotates with the head.

    shoulder_top_y:  topmost Y of any TRIANGULATED vertex with
                      |X| > head_x_max  AND  Y <= chin_y. This is where
                      the shoulder edge (mesh beyond the head silhouette)
                      reaches its highest point — the boundary between
                      neck and shoulder.
    """
    used = np.zeros(len(verts), dtype=bool)
    used[triangles.flatten()] = True
    # head_x_max: lateral extent of the rendered head silhouette above chin.
    head_mask = used & (verts[:, 1] > chin_y)
    if head_mask.sum() == 0:
        head_x_max = float(np.abs(landmarks[:, 0]).max())
    else:
        head_x_max = float(np.abs(verts[head_mask, 0]).max())
    # shoulder_top_y: topmost Y of mesh extending laterally past the head.
    shoulder_mask = used & (np.abs(verts[:, 0]) > head_x_max) & (verts[:, 1] <= chin_y)
    if shoulder_mask.sum() == 0:
        return head_x_max, chin_y - 5.0
    shoulder_top_y = float(verts[shoulder_mask, 1].max())
    return head_x_max, shoulder_top_y


def compute_skinning_weights(
    verts: np.ndarray, head_x_max: float, shoulder_top_y: float
) -> np.ndarray:
    """Per-vertex weight for head rotation. Smooth radial envelope around
    the rendered head silhouette.

      dx = max(|X| - head_x_max, 0)        — distance outside lateral band
      dy = max(shoulder_top_y - Y, 0)       — distance below shoulder top
      d  = sqrt(dx^2 + dy^2)

      weight = 1.0  if d <= 0          (inside envelope: face + hair)
             = cosine fade 1.0 → 0.0  over [0, HEAD_FADE_MM]
             = 0.0  if d >= HEAD_FADE_MM   (shoulders + body)

    head_x_max is derived from the rendered triangulated mesh above chin
    (covers hair at the temples/sides). shoulder_top_y is derived from
    the highest mesh edge beyond head_x_max. Same mask is applied to
    morph displacements so the body stays static across rotation AND
    TPS morph."""
    dx = np.maximum(np.abs(verts[:, 0]) - head_x_max, 0.0)
    dy = np.maximum(shoulder_top_y - verts[:, 1], 0.0)
    d = np.sqrt(dx ** 2 + dy ** 2)
    t = np.clip(1.0 - d / HEAD_FADE_MM, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


def apply_skinned_rotation(
    verts: np.ndarray, R: np.ndarray, pivot: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Rotate the vertices around `pivot` by R, then blend with the original
    by per-vertex weight. Vertices with weight=1 are fully rotated; weight=0
    are unchanged."""
    rotated = ((verts - pivot) @ R.T) + pivot
    return verts + weights[:, None] * (rotated - verts)


def deform_mesh(
    rig: dict, lp_w: float, mo_w: float, bl_w: float, br_w: float = 0.0
) -> np.ndarray:
    """Apply weighted morph deltas to the base mesh. Vectorised.

    `lip_closure_correction` (auto-derived at rig build time from inner-
    lip-landmark Y gap) is folded into lp_w so the rest pose lands at
    fully-closed lips even when the source neutral photo had them
    slightly parted.

    `br_w` drives the synthetic brow_raise morph (built analytically in
    12_morph_rig.py — brow lifts +Y, central forehead lifts a fraction).
    Decoupled from the blink: shares no driver with bl_w.

    `head_weight` (the same mask used for rotation skinning) is applied
    to the displacements so the morph TPS field doesn't leak into the
    body region.
    """
    correction = float(rig.get("lip_closure_correction") or 0.0)
    effective_lp = lp_w + correction
    weight = rig["head_weight"][:, None]  # (N, 1) for broadcasting

    # Mouth-open displacement is restricted to verts AT OR BELOW the
    # inner upper-lip seam. The photo-derived mouth_open morph moves
    # both lips (upper lifts, lower drops), but we want only the LOWER
    # jaw + lower lip to drop when the mouth opens — the upper lip
    # should stay still. Without this gate, scaling up mo_w to open
    # the mouth wider also distorts the upper lip ("upper lip waving").
    mo_disp = rig["disp_mouth_open"]
    nlm = rig.get("neutral_landmarks")
    if nlm is not None:
        lip_seam_y = float(nlm[13, 1])
        # Gate: 1 below seam, 0 above, narrow cosine ramp around it
        # (~2 mm) so we don't introduce a hard seam-line tear.
        base_y = rig["base_points"][:, 1]
        RAMP = 2.0
        mo_gate = np.clip(
            (lip_seam_y - base_y) / RAMP + 0.5, 0.0, 1.0,
        )[:, None]
        mo_disp = mo_disp * mo_gate

    morph_sum = (
        effective_lp * rig["disp_lip_parted"]
        + mo_w * mo_disp
        + bl_w * rig["disp_eye_closed"]
    )
    if rig.get("disp_brow_raise") is not None and br_w != 0.0:
        morph_sum = morph_sum + br_w * rig["disp_brow_raise"]
    base = rig["base_points"]
    morphed = base + weight * morph_sum

    # Z-clamp at the glasses frame: any non-glasses vert in the glasses
    # XY shadow whose morphed Z would push past the front of the frame
    # gets reverted to its rest position. Prevents the face skin from
    # poking THROUGH the glasses as the lip / brow morphs push verts
    # forward (without this, the lower frame edge tears visibly).
    g_z = rig.get("glasses_front_z")
    g_xy = rig.get("glasses_xy_shadow")
    if g_z is not None and g_xy is not None:
        push_in_front = (morphed[:, 2] > g_z) & g_xy
        if push_in_front.any():
            morphed[push_in_front] = base[push_in_front]
    return morphed.astype(np.float32)


def load_tooth_sprite() -> dict | None:
    """Load the tooth sprite + meta + mouth-anchor landmark positions.

    Returns a dict with:
      - 'sprite_img': PIL.Image RGBA at native size
      - 'sprite_w_mm', 'sprite_h_mm': sprite dimensions in mesh-space mm
      - 'mouth_center_mesh': (3,) np.float32 — anchor point in mesh-space mm
      - 'mouth_width_mesh': float — mouth width in mm (for sprite scaling)

    Returns None if any of the required files are missing — the renderer
    silently skips the composite step in that case.
    """
    if not TOOTH_SPRITE_PATH.exists() or not TOOTH_SPRITE_META_PATH.exists():
        return None
    if not BUNDLE_PATH.exists():
        return None

    from PIL import Image
    sprite_img = Image.open(TOOTH_SPRITE_PATH).convert("RGBA")
    meta = json.loads(TOOTH_SPRITE_META_PATH.read_text("utf-8"))
    bundle = json.loads(BUNDLE_PATH.read_text("utf-8"))

    # Sprite was extracted from the LIPS_PARTED photo; use that photo's
    # scalePixToMm to convert sprite-pixel size → mesh-space millimetres.
    lp_entry = next((p for p in bundle["photos"] if p["role"] == "lips_parted"), None)
    if lp_entry is None:
        return None
    spm = float(lp_entry["meta"]["scalePixToMm"])
    sprite_w_mm = meta["sprite_w"] * spm
    sprite_h_mm = meta["sprite_h"] * spm

    # Mouth anchor: use the neutral photo's landmark index 13 (upper-lip
    # bottom centre — anatomically the spot where lips part to reveal upper
    # teeth) for the sprite centre. Fall back to averaging mouth corners
    # (61 + 291) if that index is missing.
    neutral_entry = next((p for p in bundle["photos"] if p["role"] == "neutral"), None)
    if neutral_entry is None:
        return None
    lm_neutral = np.array(neutral_entry["meta"]["tpsLandmarks3D"], dtype=np.float32)
    if lm_neutral.shape[0] > 291:
        mouth_left = lm_neutral[61]
        mouth_right = lm_neutral[291]
        # Anchor slightly UP from the line between corners so the sprite
        # sits along the upper-lip line, not in the middle of the mouth.
        mouth_center = (mouth_left + mouth_right) / 2.0
        # Pull up slightly along Y axis to reach the upper-lip bottom.
        mouth_center[1] += 3.0  # millimetres above the corner line
        mouth_width = float(np.linalg.norm(mouth_right - mouth_left))
    else:
        return None

    return {
        "sprite_img": sprite_img,
        "sprite_w_mm": sprite_w_mm,
        "sprite_h_mm": sprite_h_mm,
        "sprite_w_source_px": float(meta["sprite_w"]),
        "mouth_center_mesh": mouth_center.astype(np.float32),
        "mouth_width_mesh": mouth_width,
        "mouth_width_source_px": mouth_width / spm,  # source-photo px equivalent
        "source_scale_pix_to_mm": spm,
    }


def composite_tooth_sprite(
    rgba_frame: np.ndarray,
    sprite_data: dict,
    rotation: np.ndarray,
    centroid: np.ndarray,
    cam_pose: np.ndarray,
    yfov: float,
    aspect: float,
    width: int,
    height: int,
    lip_parted_weight: float,
    head_roll_deg: float,
) -> np.ndarray:
    """Composite the tooth sprite onto a rendered RGBA frame.

    The sprite is anchored at the mesh's mouth-centre landmark, with the
    same head-rotation transform applied as to the mesh, then projected
    to screen pixels. Scaled by (rendered mouth width / sprite mouth
    width) so it stays the right size as the head rotates / moves.

    Opacity ramps from 0 (lips closed) to 1 (lips parted enough to see
    teeth) linearly between TOOTH_OPACITY_THRESHOLD_LOW and _HIGH.
    """
    if lip_parted_weight < TOOTH_OPACITY_THRESHOLD_LOW:
        return rgba_frame  # teeth invisible

    # Opacity ramp.
    if lip_parted_weight >= TOOTH_OPACITY_THRESHOLD_HIGH:
        opacity = 1.0
    else:
        denom = TOOTH_OPACITY_THRESHOLD_HIGH - TOOTH_OPACITY_THRESHOLD_LOW
        opacity = (lip_parted_weight - TOOTH_OPACITY_THRESHOLD_LOW) / denom

    # Apply head rotation to the mouth anchor point (same transform as
    # vertices: rotate around mesh centroid).
    anchor_world = (sprite_data["mouth_center_mesh"] - centroid) @ rotation.T + centroid
    # Project to screen.
    px, py, zc = project_3d_to_pixel(anchor_world, cam_pose, yfov, aspect, width, height)
    if math.isnan(px) or math.isnan(py):
        return rgba_frame

    # Compute screen-space sprite size: project a second point one mouth-
    # width away from the anchor and measure pixel distance.
    side_world = anchor_world + np.array(
        [sprite_data["mouth_width_mesh"], 0.0, 0.0], dtype=np.float32
    )
    spx, _spy, _ = project_3d_to_pixel(side_world, cam_pose, yfov, aspect, width, height)
    if math.isnan(spx):
        return rgba_frame
    mouth_width_screen_px = abs(spx - px)
    if mouth_width_screen_px < 5.0:
        return rgba_frame  # too small to draw

    # Scale the sprite so it covers the same proportion of the rendered
    # mouth as it did of the source photo. Equivalent to
    #   sprite_screen_w = sprite_source_w × (mouth_screen_w / mouth_source_w)
    scale_factor = TOOTH_SCALE_FUDGE * mouth_width_screen_px / sprite_data["mouth_width_source_px"]
    target_sprite_w = int(round(sprite_data["sprite_img"].size[0] * scale_factor))
    target_sprite_h = int(round(sprite_data["sprite_img"].size[1] * scale_factor))
    if target_sprite_w < 4 or target_sprite_h < 2:
        return rgba_frame

    from PIL import Image
    sprite_resized = sprite_data["sprite_img"].resize(
        (target_sprite_w, target_sprite_h), Image.LANCZOS
    )
    # Rotate by NEGATIVE head roll so the sprite tilts with the head.
    if abs(head_roll_deg) > 0.5:
        sprite_resized = sprite_resized.rotate(
            -head_roll_deg, resample=Image.BICUBIC, expand=True
        )

    # Apply opacity by scaling the alpha channel.
    if opacity < 1.0:
        alpha = sprite_resized.split()[-1]
        alpha = alpha.point(lambda a: int(a * opacity))
        sprite_resized.putalpha(alpha)

    # Composite onto the RGBA frame at (px, py) centred.
    sw, sh = sprite_resized.size
    paste_x = int(round(px - sw / 2.0))
    paste_y = int(round(py - sh / 2.0))

    # Convert frame to PIL for compositing, then back to numpy.
    if rgba_frame.shape[2] == 3:
        # add full-opaque alpha for compositing
        alpha_full = np.full(
            (rgba_frame.shape[0], rgba_frame.shape[1], 1), 255, dtype=np.uint8
        )
        rgba_frame_4 = np.concatenate([rgba_frame, alpha_full], axis=2)
    else:
        rgba_frame_4 = rgba_frame
    frame_pil = Image.fromarray(rgba_frame_4, "RGBA")
    frame_pil.alpha_composite(sprite_resized, dest=(paste_x, paste_y))
    out = np.array(frame_pil)
    # Return as RGB (drop alpha) to match the renderer's color output shape.
    return out[:, :, :3]


def build_pyrender_scene(
    width: int, height: int, bg_color: np.ndarray | None = None
) -> pyrender.Scene:
    """Set up the offscreen scene: camera, background, ambient.

    Lighting note: our mesh has per-vertex RGB sampled directly from the
    source photo — those colors ALREADY embed the photo's lighting
    (highlights on the nose, shadows under the chin, etc.). Adding more
    ambient + directional light on top over-exposes the result (washed-out
    look noted by the user when comparing MeshLab vs the rendered video).
    Two ways to handle this in pyrender:
      1. Full ambient (1.0), no directional, vertex colors render close
         to their stored values modulated only by ambient (still slightly
         darkened by the PBR shader's baseColor handling).
      2. RenderFlags.FLAT at render time — bypasses lighting entirely.
    We do (1) here AND use FLAT at render time for true colour fidelity.

    Background: if `bg_color` is provided (uint8 RGB sampled from the
    neutral source photo's corners), the scene matches that backdrop.
    Otherwise defaults to white. pyrender's `bg_color` is RGBA in [0,1].
    """
    if bg_color is not None:
        bg = [float(bg_color[0]) / 255.0, float(bg_color[1]) / 255.0,
              float(bg_color[2]) / 255.0, 1.0]
    else:
        bg = [1.0, 1.0, 1.0, 1.0]
    scene = pyrender.Scene(
        bg_color=bg,
        ambient_light=[1.0, 1.0, 1.0],
    )
    return scene


def make_camera_for_mesh(
    verts: np.ndarray, width: int, height: int,
    face_landmarks: np.ndarray | None = None,
) -> tuple:
    """Place a perspective camera framing the mesh vertically. Returns
    (camera, pose, yfov, aspect). Pose matrix puts the camera at +Z
    looking toward -Z; yfov/aspect are returned for downstream projection
    of arbitrary 3D points to screen pixels (e.g. compositing the tooth
    sprite at the mouth-landmark position).

    `face_landmarks`: if provided, use them (LM 10 forehead, LM 152 chin)
    to derive view_top_y / view_bot_y, ignoring spurious far-out mesh
    verts (body/shoulder/background reconstruction artifacts that can be
    way above the face — Y up to +209 vs face top ~+85). When None,
    falls back to the mesh-extent heuristic.
    """
    # Frame anchored so the mesh BOTTOM sits BELOW the visible viewport
    # (off-screen). Without this anchoring the camera framed the whole
    # mesh including the recon's cut-off-chest area, which leaves a
    # visible "bg strip" between the bust and the image bottom edge.
    TOP_HEADROOM_MM = 15.0
    BOTTOM_OVERSHOOT_MM = 30.0
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    cx = (mn[0] + mx[0]) / 2.0
    # Use FULL mesh extent for vertical framing (so the body/shoulders
    # are visible, not just head). With ORTHOGRAPHIC projection, the
    # large vertical extent doesn't cause an off-axis perspective
    # shift — Z stays decoupled from screen XY.
    view_top_y = float(mx[1]) + TOP_HEADROOM_MM
    view_bot_y = float(mn[1]) + BOTTOM_OVERSHOOT_MM
    # Zoom-out factor: expand viewport vertically (and horizontally
    # via aspect) so the subject doesn't fill the frame edge to edge.
    ZOOM_OUT_FACTOR = 1.30
    h_orig = view_top_y - view_bot_y
    cy_temp = (view_top_y + view_bot_y) / 2.0
    h_new = h_orig * ZOOM_OUT_FACTOR
    view_top_y = cy_temp + h_new / 2.0
    view_bot_y = cy_temp - h_new / 2.0
    # NB: face_landmarks parameter retained for compatibility; not used
    # under ortho framing.
    _ = face_landmarks
    cy = (view_top_y + view_bot_y) / 2.0
    h = view_top_y - view_bot_y

    aspect = width / height
    # Orthographic (parallel) camera — no perspective foreshortening,
    # no off-axis screen-Y shift when changing a vertex's Z.
    ymag = h / 2.0
    xmag = ymag * aspect
    # znear/zfar must encompass the entire mesh's depth from the camera.
    # Camera will sit at cam_z = mx[2] + dist; the farthest scene point
    # is at world Z = mn[2]. Provide generous bounds (the face mesh has
    # Z range ~140 mm so a 1000 mm zfar is safe).
    camera = pyrender.OrthographicCamera(xmag=xmag, ymag=ymag,
                                          znear=0.1, zfar=2000.0)
    pose = np.eye(4)
    pose[0, 3] = cx
    pose[1, 3] = cy
    pose[2, 3] = float(mx[2]) + 200.0   # any value > max scene Z so we look in -Z
    # Ortho camera: yfov=0 signals "use ortho", with ymag as 5th value.
    # Callers that project landmarks to pixels can pass ymag to
    # project_3d_to_pixel via the ortho_ymag kwarg.
    return camera, pose, 0.0, aspect, ymag


def project_3d_to_pixel(
    point_world: np.ndarray,
    cam_pose: np.ndarray,
    yfov: float,
    aspect: float,
    width: int,
    height: int,
    ortho_ymag: float | None = None,
) -> tuple[float, float, float]:
    """Project a single 3D world-space point to pixel coords + depth.

    pyrender convention: camera looks down -Z in camera-space; pose
    matrix places the camera in world. Returns (px, py, z_cam) where
    z_cam < 0 means the point is IN FRONT of the camera. py increases
    downward (image convention).

    Perspective by default. If `ortho_ymag` is supplied (or yfov<=0),
    uses orthographic projection with that half-extent on Y.
    """
    inv_pose = np.linalg.inv(cam_pose)
    point_h = np.append(point_world, 1.0)
    point_cam = inv_pose @ point_h  # (4,) — camera-space coords
    xc, yc, zc = float(point_cam[0]), float(point_cam[1]), float(point_cam[2])
    if ortho_ymag is not None or yfov <= 0.0:
        # Orthographic projection — no perspective division. ymag is the
        # half-extent in camera Y; xmag = ymag * aspect.
        ymag = ortho_ymag if ortho_ymag is not None else 1.0
        xmag = ymag * aspect
        x_ndc = xc / xmag
        y_ndc = yc / ymag
        px = (x_ndc + 1.0) * 0.5 * width
        py = (1.0 - y_ndc) * 0.5 * height
        return (px, py, zc)
    if zc >= -1e-6:
        # Behind the camera. Caller should skip drawing.
        return (float("nan"), float("nan"), zc)
    # Perspective projection. NDC range [-1, 1].
    fy = 1.0 / math.tan(yfov / 2.0)
    fx = fy / aspect
    x_ndc = fx * xc / -zc
    y_ndc = fy * yc / -zc
    px = (x_ndc + 1.0) * 0.5 * width
    py = (1.0 - y_ndc) * 0.5 * height
    return (px, py, zc)


def head_rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Rotation matrix for head motion. Applied to mesh vertices.

    Conventions (mesh-space axes after recon):
      yaw   = around Y axis  (left/right turn)
      pitch = around X axis  (up/down nod)
      roll  = around Z axis  (left/right tilt — head tipping toward shoulders)
    Order: pitch → roll → yaw. Roll-after-pitch keeps the tilt visually
    consistent (the head tilts around the viewing axis regardless of pitch).
    """
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    # X (pitch)
    Rx = np.array([
        [1, 0, 0],
        [0, cp, -sp],
        [0, sp, cp],
    ], dtype=np.float32)
    # Z (roll)
    Rz = np.array([
        [cr, -sr, 0],
        [sr,  cr, 0],
        [0,   0,  1],
    ], dtype=np.float32)
    # Y (yaw)
    Ry = np.array([
        [cy, 0, sy],
        [0, 1, 0],
        [-sy, 0, cy],
    ], dtype=np.float32)

    return (Ry @ Rz @ Rx).astype(np.float32)


def _render_verts_with_upper_tint(
    renderer: pyrender.OffscreenRenderer,
    rig: dict,
    verts: np.ndarray,
    width: int,
    height: int,
    out_path: Path,
) -> None:
    """Diagnostic helper. Render the given verts (no further morphs)
    with the UPPER-TEETH subset tinted red so its rendered position is
    visually identifiable. Saves to out_path. Skips silently if no
    upper_teeth_mask is in the rig.
    """
    upper_mask = rig.get("upper_teeth_mask")
    lower_mask = rig.get("lower_teeth_mask")
    base_colors = rig.get("base_colors")
    if upper_mask is None or not upper_mask.any() or base_colors is None:
        return
    # No tint — show actual teeth/interior photo-sampled colors.
    # The upper-teeth quad's Z was forced to 100 in 15_build_mouth_meshes.py
    # for this diagnostic, so it renders in front of the lip mesh.
    tinted = base_colors.copy()
    diag_verts = verts

    tri_mesh = trimesh.Trimesh(
        vertices=diag_verts,
        faces=rig["base_triangles"],
        vertex_colors=tinted,
        process=False,
    )
    mesh = pyrender.Mesh.from_trimesh(tri_mesh, smooth=True)
    # Render double-sided so triangle winding doesn't matter — meshes
    # built by different paths (rectangular grid for skin, Delaunay
    # for teeth quads) can be visible from either face direction.
    for _prim in mesh.primitives:
        if _prim.material is not None:
            _prim.material.doubleSided = True
    scene = build_pyrender_scene(width, height, bg_color=rig.get("bg_color"))
    scene.add(mesh)
    # Frame camera against the ORIGINAL verts (with head still in place)
    # so the camera doesn't pull back to fit the pushed-down head — we
    # want the same view as the normal render, but with the head invisible.
    camera, cam_pose, *_rest = make_camera_for_mesh(
        verts, width, height,
        face_landmarks=rig.get("neutral_landmarks"),
    )
    scene.add(camera, pose=cam_pose)
    color, _depth = renderer.render(scene, flags=pyrender.RenderFlags.FLAT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    imageio.imwrite(str(out_path), color)
    print(f"  [diag] upper-teeth stage -> {out_path}")


def render_frame(
    renderer: pyrender.OffscreenRenderer,
    rig: dict,
    blink_sched: list[tuple[float, float]],
    motion_sched: list[tuple],
    frame_idx: int,
    fps: int,
    viseme_frames: list[dict],
    width: int,
    height: int,
    gaze_sched: list[tuple[float, float, float, float]] | None = None,
    dump_stages_dir: Path | None = None,
) -> np.ndarray:
    """Render one frame. Returns (H, W, 3) uint8 RGB."""
    t = frame_idx / fps

    # Get weights for this frame.
    # MORPH WEIGHT CLAMPING:
    # The mouth_open morph target is the user's "wide open" reference photo
    # (jaw fully dropped). At audio weight 1.0 the rendered mouth gets to
    # that extreme — way too wide for normal talking. Clamp it to a
    # natural-speech maximum.
    vf = viseme_frames[min(frame_idx, len(viseme_frames) - 1)]
    # Auto-calibrated scales (set on rig at load time) override the
    # module-level defaults — they normalize lip motion to ~3 mm parting
    # / ~2 mm jaw drop regardless of how exaggerated the source photo's
    # "lips parted" / "mouth open" pose was.
    lp_scale = rig.get("lip_parted_scale", LIP_PARTED_SCALE)
    mo_scale = rig.get("mouth_open_scale", MOUTH_OPEN_SCALE)
    lp_w = min(float(vf["lip_parted"]) * lp_scale, lp_scale)
    mo_w = min(float(vf["mouth_open"]) * mo_scale, mo_scale)
    # Eye-closed displacement is small in many recons (~3-4 mm max), so
    # blink_weight=1.0 only closes ~30-40% of the eye opening. Multiply
    # to amplify the eyelid travel to a full close while keeping the
    # envelope's smooth in/out shape.
    bl_w = blink_weight(t, blink_sched) * EYE_CLOSED_BOOST
    # If we have eye textures, do the blink in 2D (image space) instead
    # of mesh morph. Pass bl_w_mesh = 0 to deform_mesh so the eyelid
    # mesh stays at OPEN geometry (no triangle compression artifacts).
    bl_w_mesh = 0.0 if rig.get("eye_textures") is not None else bl_w
    # Synthetic brow / forehead motion, decoupled from blink.
    br_w = brow_lift_weight(t)

    # Deform base mesh. (Mouth-mesh verts have zero displacement in the
    # rig — they ride the base mesh statically through this step.)
    verts = deform_mesh(rig, lp_w, mo_w, bl_w_mesh, br_w)

    # DIAG checkpoint A: AFTER audio morphs (lp_w/mo_w/bl_w/br_w), BEFORE
    # any jaw work. Renders this state with upper teeth tinted red so
    # the user can visually confirm where the upper-teeth quad sits.
    if dump_stages_dir is not None:
        _render_verts_with_upper_tint(
            renderer, rig, verts.copy(), width, height,
            dump_stages_dir / f"upper_stage_audio_f{frame_idx:05d}.png",
        )

    audio_mo = float(vf["mouth_open"])
    mask = rig.get("lower_teeth_mask")

    # Face-mesh JAW DROP via the TPS-built disp_jaw_drop morph
    # (3-round, topology-composed — same architecture as lp_w/mo_w).
    # Driven directly by audio_mo (raw): at audio=1.0, chin landmark
    # drops JAW_DROP_MAX_MM (= 8 mm in 12_morph_rig.py). Applied BEFORE
    # the rigid lower-teeth drop because the rigid drop needs to read
    # the deformed position of the lower-lip-inner vert.
    jaw_disp = rig.get("disp_jaw_drop")
    if JAW_DROP_ENABLED and audio_mo > 1e-3 and jaw_disp is not None:
        head_w = rig.get("head_weight")
        # Lip + chin region drop, capped at LIP_SAT_MM = 12.5 mm.
        # The rig encodes the field at peak audio=1.0 → JAW_DROP_MM drop;
        # the cap scales by min(audio_mo, LIP_SAT_MM/JAW_DROP_MM) so
        # the lip stops at 12.5 mm even if the rig amplitude is larger.
        # For the current 8 mm rig the cap never fires (audio_mo ≤ 1.0
        # → drop ≤ 8 mm < 12.5 mm).
        chin_drop_mm = audio_mo * JAW_DROP_MM * MOUTH_OPEN_FACTOR
        lip_drop_mm = min(chin_drop_mm, LIP_SAT_MM * MOUTH_OPEN_FACTOR)
        scale = lip_drop_mm / max(JAW_DROP_MM, 1e-6)
        if head_w is not None:
            verts += scale * head_w[:, None] * jaw_disp
        else:
            verts += scale * jaw_disp
        if frame_idx == 0 or (frame_idx % 100 == 0 and audio_mo > 0.5):
            sat = "SATURATED" if lip_drop_mm < chin_drop_mm - 1e-3 else "linear"
            print(f"  [jaw-debug] frame {frame_idx}: audio_mo={audio_mo:.3f}, "
                  f"chin_drop={chin_drop_mm:.2f} mm, "
                  f"lip_drop={lip_drop_mm:.2f} mm ({sat}, "
                  f"LIP_SAT_MM={LIP_SAT_MM:.1f})")

    # Rigid lower-teeth Y drop, 1:1 with the jaw drop (cap removed
    # 2026-06-22). Lower teeth are mandible-attached and drop the
    # SAME amount as the chin — the earlier 1.1× lip-drop cap kept
    # them behind the visible lip aperture but decoupled them from
    # the jaw and caused visible lag.
    if JAW_DROP_ENABLED and mask is not None and mask.any():
        teeth_drop = JAW_DROP_MM * audio_mo * MOUTH_OPEN_FACTOR
        verts[mask, 1] -= teeth_drop
        if frame_idx == 0 or (frame_idx % 100 == 0 and audio_mo > 0.5):
            print(f"  [teeth-jaw] frame {frame_idx}: "
                  f"audio_mo={audio_mo:.3f}, teeth_drop={teeth_drop:.2f} mm "
                  f"(1:1 jaw follow, no lip cap)")

    # DIAG checkpoint B: AFTER jaw work (lower-teeth Y shift + TPS
    # disp_jaw_drop). Mouth meshes are zero-padded on disp_jaw_drop, so
    # upper teeth SHOULD be unmoved from stage A; lower teeth SHOULD be
    # shifted down by JAW_DROP_MM * audio_mo * MOUTH_OPEN_FACTOR.
    if dump_stages_dir is not None:
        _render_verts_with_upper_tint(
            renderer, rig, verts.copy(), width, height,
            dump_stages_dir / f"upper_stage_jaw_f{frame_idx:05d}.png",
        )

    # Apply head motion. All sub-meshes (face, hair, teeth, interior)
    # are in the HEAD region of head_weight = 1, so they rotate together.
    yaw, pitch, roll = head_yaw_pitch_roll_deg(t, motion_sched)
    R = head_rotation_matrix(yaw, pitch, roll)

    chin = rig.get("chin_landmark")
    if chin is not None:
        pivot = chin.copy()
        pivot[1] = float(chin[1]) - PIVOT_BELOW_CHIN_MM
        verts = apply_skinned_rotation(verts, R, pivot, rig["head_weight"])
    else:
        centroid = verts.mean(axis=0).copy()
        verts = ((verts - centroid) @ R.T) + centroid

    # Body-burst rigid transform: small whole-mesh shift + rotation,
    # active only during sparse bursts. Applied AFTER head rotation so
    # head motion stays relative to the body while the body itself
    # makes occasional small adjustments (settling, weight shift).
    # Rotation pivots at the rig's stored body centroid (computed once
    # from the BASE mesh at load time, so it doesn't shift frame to frame).
    body_sched = rig.get("body_burst_sched") or []
    R_body = np.eye(3, dtype=np.float32)
    t_body = np.zeros(3, dtype=np.float32)
    body_pivot = rig.get("body_pivot", np.zeros(3, dtype=np.float32))
    if body_sched:
        R_body, t_body = body_burst_transform(t, body_sched)
        verts = ((verts - body_pivot) @ R_body.T) + body_pivot + t_body

    # Build pyrender mesh with per-vertex colors.
    tri_mesh = trimesh.Trimesh(
        vertices=verts,
        faces=rig["base_triangles"],
        vertex_colors=rig["base_colors"] if rig["base_colors"] is not None else None,
        process=False,  # don't re-process — preserves vertex correspondence
    )
    mesh = pyrender.Mesh.from_trimesh(tri_mesh, smooth=True)
    # Render double-sided so triangle winding doesn't matter — meshes
    # built by different paths (rectangular grid for skin/interior,
    # Delaunay-from-mask for teeth quads) can be visible from either
    # face direction without manual winding bookkeeping.
    for _prim in mesh.primitives:
        if _prim.material is not None:
            _prim.material.doubleSided = True

    # Build the scene fresh each frame (cheap; lets us re-place the camera
    # against the deformed bounds).
    scene = build_pyrender_scene(width, height, bg_color=rig.get("bg_color"))
    scene.add(mesh)
    camera, cam_pose, yfov, aspect, ortho_ymag = make_camera_for_mesh(
        verts, width, height,
        face_landmarks=rig.get("neutral_landmarks"),
    )
    scene.add(camera, pose=cam_pose)

    # FLAT shader: skip PBR lighting computation, render vertex colors as-is.
    # The teeth + interior textured quads + face all use per-vertex colors
    # baked from photo data; PBR would add unwanted lighting on top.
    color, _depth = renderer.render(scene, flags=pyrender.RenderFlags.FLAT)

    # 2D eye overlays: iris shift (gaze) + lid descent (blink). Both
    # need projected mediapipe landmark px positions, so we compute lm_px
    # once and reuse. Skip the whole pass if there's no neutral_landmarks.
    nlm = rig.get("neutral_landmarks")
    eye_tex = rig.get("eye_textures")
    needs_gaze = gaze_sched is not None
    needs_blink = eye_tex is not None and bl_w > 1e-3
    if nlm is not None and (needs_gaze or needs_blink):
        # Iris/blink overlays. project_3d_to_pixel handles both
        # perspective (yfov > 0) and ortho (ortho_ymag != None) via
        # the ortho_ymag kwarg.
        lm_world = nlm.astype(np.float64)
        if chin is not None:
            pivot_lm = chin.copy()
            pivot_lm[1] = float(chin[1]) - PIVOT_BELOW_CHIN_MM
            lm_world = (lm_world - pivot_lm) @ R.T + pivot_lm
        else:
            centroid_lm = nlm.mean(axis=0)
            lm_world = (lm_world - centroid_lm) @ R.T + centroid_lm
        if body_sched:
            lm_world = (lm_world - body_pivot) @ R_body.T + body_pivot + t_body
        lm_px = np.zeros((len(lm_world), 2), dtype=np.float64)
        for i, p in enumerate(lm_world):
            px_x, px_y, _z = project_3d_to_pixel(
                p, cam_pose, yfov, aspect, width, height,
                ortho_ymag=ortho_ymag,
            )
            lm_px[i, 0] = px_x
            lm_px[i, 1] = px_y

        # Iris shift first — moves the iris discs while eyes are open.
        # Skipped during a strong blink: with the lid descending, the
        # iris is mostly hidden anyway.
        if needs_gaze and lm_world.shape[0] >= 478 and bl_w < 0.6:
            from eye_gaze_2d import apply_iris_shift, gaze_offset
            dx, dy = gaze_offset(t, gaze_sched)
            if abs(dx) > 0.3 or abs(dy) > 0.3:
                iris_R_px = (float(lm_px[468, 0]), float(lm_px[468, 1]))
                iris_L_px = (float(lm_px[473, 0]), float(lm_px[473, 1]))
                # Iris radius: mean distance from center to perimeter (project
                # one perimeter point and take the distance).
                R_perim_px = np.array([
                    lm_px[469], lm_px[470], lm_px[471], lm_px[472],
                ])
                r_R = float(np.linalg.norm(
                    R_perim_px - lm_px[468], axis=1
                ).mean())
                L_perim_px = np.array([
                    lm_px[474], lm_px[475], lm_px[476], lm_px[477],
                ])
                r_L = float(np.linalg.norm(
                    L_perim_px - lm_px[473], axis=1
                ).mean())
                radius_px = 0.5 * (r_R + r_L)
                # Eyelid Y bounds in screen pixels — used by apply_iris_shift
                # to clip the iris paste so it can't render above the upper
                # lid or below the lower lid (mimics real eyelid occlusion).
                # MediaPipe FaceMesh: right eye upper/lower lid centers 159/145,
                # left eye 386/374.
                eyelid_R = (float(lm_px[159, 1]), float(lm_px[145, 1]))
                eyelid_L = (float(lm_px[386, 1]), float(lm_px[374, 1]))
                color = apply_iris_shift(
                    color, iris_R_px, iris_L_px, radius_px, dx, dy,
                    eyelid_R=eyelid_R, eyelid_L=eyelid_L,
                )

        if needs_blink:
            from eye_blink_2d import apply_eye_crossfade
            color = apply_eye_crossfade(color, lm_px, eye_tex, float(bl_w))
    return color


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Track 2 frames.")
    parser.add_argument("--frame", type=int, default=None,
                        help="Render only this single frame index (default: render frame at viseme peak)")
    parser.add_argument("--all", action="store_true",
                        help="Render every frame in viseme_frames.json")
    parser.add_argument("--width", type=int, default=DEFAULT_W)
    parser.add_argument("--height", type=int, default=DEFAULT_H)
    parser.add_argument("--out-dir", type=Path, default=FRAMES_DIR)
    parser.add_argument("--dump-upper-stages", type=Path, default=None,
                        help="When set, also save TWO debug PNGs for the rendered frame: one AFTER audio morphs (before jaw work) and one AFTER jaw work, both with the upper-teeth quad tinted red. Path is the output directory.")
    args = parser.parse_args()

    if not RIG_PATH.exists():
        print(f"[err] missing {RIG_PATH} — run 12_morph_rig.py first")
        return 1
    if not VISEME_PATH.exists():
        print(f"[err] missing {VISEME_PATH} — run 11_audio_viseme.py first")
        return 1

    rig = load_rig(RIG_PATH)
    print(f"Loaded rig: {rig['base_points'].shape[0]} verts, "
          f"{rig['base_triangles'].shape[0]} tris, "
          f"colors={'yes' if rig['base_colors'] is not None else 'no'}")

    # Pre-compute the skinning weight from the BASE mesh once. This single
    # weight buffer drives both:
    #   - rotation (rig["head_weight"] multiplied into the rotation delta)
    #   - morph displacement (deform_mesh multiplies each disp by it so
    #     the TPS field doesn't leak into the body)
    # Envelope (face_x_max, shoulder_top_y) is derived from the rig's
    # actual face landmarks + triangulated mesh — no hardcoded magic numbers.
    if rig.get("chin_landmark") is not None and rig.get("neutral_landmarks") is not None:
        # 1) Derive envelope + skinning weight from the UNLEVELED mesh.
        #    These are what we'll use to confine the leveling rotation
        #    to the head only (so the body stays horizontal).
        chin_y_pre = float(rig["chin_landmark"][1])
        head_x_max, shoulder_top_y = derive_head_envelope(
            rig["base_points"], rig["base_triangles"],
            rig["neutral_landmarks"], chin_y_pre,
        )
        pre_weight = compute_skinning_weights(
            rig["base_points"], head_x_max, shoulder_top_y
        )
        # 2) Apply leveling using the SAME weight as runtime rotation:
        #    head fully rotates, body stays put, neck blends.
        applied_roll = level_rig_inplace(rig, pre_weight)
        if abs(applied_roll) > 0.05:
            print(f"Baseline level: detected forehead-chin tilt of "
                  f"{applied_roll:+.2f} deg from vertical, applied Z-rotation "
                  f"to the HEAD region (body left untouched)")
        # 3) Re-derive envelope + skinning weight from the now-leveled mesh,
        #    since the chin and head landmarks have shifted slightly.
        chin_y = float(rig["chin_landmark"][1])
        head_x_max, shoulder_top_y = derive_head_envelope(
            rig["base_points"], rig["base_triangles"],
            rig["neutral_landmarks"], chin_y,
        )
        rig["head_weight"] = compute_skinning_weights(
            rig["base_points"], head_x_max, shoulder_top_y
        )
        rig["head_x_max"] = head_x_max
        rig["shoulder_top_y"] = shoulder_top_y
        w = rig["head_weight"]
        n_head = int((w == 1.0).sum())
        n_body = int((w == 0.0).sum())
        n_blend = int(((w > 0.0) & (w < 1.0)).sum())
        print(
            f"Head envelope (derived from rendered silhouette): "
            f"head_x_max={head_x_max:.1f} mm, "
            f"shoulder_top_y={shoulder_top_y:.1f} mm "
            f"(chin_y={chin_y:.1f}, neck zone height = {chin_y - shoulder_top_y:.1f} mm)"
        )
        print(
            f"Skinning weight: HEAD (w=1) {n_head} ({100*n_head/len(w):.0f}%) / "
            f"BLEND (0<w<1) {n_blend} ({100*n_blend/len(w):.0f}%) / "
            f"BODY (w=0) {n_body} ({100*n_body/len(w):.0f}%)"
        )
    else:
        # Fallback: everything rotates and morphs fully (old behavior).
        rig["head_weight"] = np.ones(len(rig["base_points"]), dtype=np.float32)

    viseme_data = json.loads(VISEME_PATH.read_text("utf-8"))
    fps = int(viseme_data["fps"])
    n_frames = int(viseme_data["n_frames"])
    viseme_frames = viseme_data["frames"]
    print(f"Viseme track: {n_frames} frames @ {fps} fps "
          f"({viseme_data['duration_s']:.2f}s)")

    blink_sched = _blink_schedule(viseme_data["duration_s"])
    print(f"Procedural blinks: {len(blink_sched)} events scheduled")

    # Gaze (iris-shift) schedule — procedural saccades + decays back to
    # center. Skipped during strong blinks since the iris is hidden.
    from eye_gaze_2d import gaze_schedule as _gaze_schedule
    gaze_sched = _gaze_schedule(viseme_data["duration_s"])
    print(f"Procedural saccades: {len(gaze_sched)} events scheduled")
    rig["gaze_sched"] = gaze_sched

    motion_sched = _head_motion_schedule(viseme_data["duration_s"])
    print(
        f"Head motion: continuous multi-octave sum-of-sines per axis "
        f"(yaw amps={HEAD_YAW_AMPS}, pitch amps={HEAD_PITCH_AMPS}, "
        f"roll amps={HEAD_ROLL_AMPS})"
    )

    # Body-burst schedule + a fixed pivot stored on the rig dict so each
    # frame's body transform uses the same rotation center. Pivot = centroid
    # of the base mesh (computed once from rest pose so it doesn't drift
    # frame-to-frame).
    rig["body_burst_sched"] = _body_burst_schedule(viseme_data["duration_s"])
    rig["body_pivot"] = rig["base_points"].mean(axis=0).astype(np.float32)

    # Auto-calibrate the lip / jaw morph scales so peak audio-driven motion
    # lands at the target physical mm regardless of how exaggerated the
    # source photo's "lips parted" / "mouth open" pose was.
    lp_scale, mo_scale = auto_calibrate_morph_scales(rig)
    rig["lip_parted_scale"] = lp_scale
    rig["mouth_open_scale"] = mo_scale
    print(
        f"Morph auto-calibration: lip_parted_scale={lp_scale:.4f} "
        f"(target {TARGET_LIP_PARTING_MM:.1f} mm parting), "
        f"mouth_open_scale={mo_scale:.4f} "
        f"(target {TARGET_JAW_DROP_MM:.1f} mm jaw drop)"
    )
    n_bursts = len(rig["body_burst_sched"])
    print(
        f"Body bursts: {n_bursts} events over {viseme_data['duration_s']:.0f}s "
        f"(±{BODY_BURST_TRANS_MM:.0f} mm trans, ±{BODY_BURST_ROT_DEG:.0f}° rot)"
    )

    # Mouth meshes (upper/lower teeth + interior) are concatenated INTO
    # the rig by 12_morph_rig.py — they ride with the rig and need no
    # separate runtime load. The 2D sprite compositor is gone.
    if rig.get("lower_teeth_mask") is not None and rig["lower_teeth_mask"].any():
        n_lower = int(rig["lower_teeth_mask"].sum())
        print(f"Mouth meshes embedded in rig: lower_teeth_mask = {n_lower} verts "
              f"(jaw drop = {JAW_DROP_MM} mm × mouth_open weight)")
    else:
        print("Mouth meshes NOT present in rig (rebuild with 15_build_mouth_meshes.py + 12_morph_rig.py)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    renderer = pyrender.OffscreenRenderer(args.width, args.height)
    try:
        if args.all:
            indices = range(n_frames)
        elif args.frame is not None:
            indices = [args.frame]
        else:
            # Default: pick a frame near the peak of mouth_open weight, plus
            # frame 0, so the user has a quick visual confirmation of both
            # static and animated states.
            mo = np.array([f["mouth_open"] for f in viseme_frames])
            peak = int(mo.argmax())
            indices = [0, peak, n_frames - 1]

        for i in indices:
            color = render_frame(
                renderer, rig, blink_sched, motion_sched, i, fps, viseme_frames,
                args.width, args.height, gaze_sched=gaze_sched,
                dump_stages_dir=args.dump_upper_stages,
            )
            from PIL import Image
            path = args.out_dir / f"frame_{i:05d}.png"
            Image.fromarray(color).save(path)
            print(f"  [ok] {path.name}")
    finally:
        renderer.delete()

    return 0


if __name__ == "__main__":
    sys.exit(main())
