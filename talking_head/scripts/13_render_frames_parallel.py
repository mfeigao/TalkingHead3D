"""Parallel version of 13_render_frames.py via multiprocessing.Pool.

Same output as the sequential version — only the render loop runs across
N worker processes. Each worker:
  - Loads the rig once via the initializer (~3-4 s startup, ~42 MB RAM)
  - Sets up its own pyrender OffscreenRenderer (OpenGL contexts don't
    cross process boundaries)
  - Computes the skinning weights / leveling / schedules once
  - Then pulls frame indices from the pool's queue and renders them

Expected ~4-6× speedup over sequential at N=6 workers (GPU saturates
around 5-7 simultaneous renders at this triangle count; disk and PNG
encode also start to bottleneck).

Usage:
    python prototype/scripts/13_render_frames_parallel.py [--workers 6]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

# Reuse the sequential module's helpers + constants via importlib (the
# `13_*` filename can't be imported directly).
_SCRIPT_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "rf_seq", _SCRIPT_DIR / "13_render_frames.py"
)
rf = importlib.util.module_from_spec(_spec)
sys.modules["rf_seq"] = rf
_spec.loader.exec_module(rf)

# Per-worker globals — populated by init_worker.
_W: dict = {}


def init_worker(rig_path: str, viseme_path: str, width: int, height: int) -> None:
    """Each worker process runs this once. Loads rig, sets up renderer +
    schedules, mirrors the rig-prep block from rf.main()."""
    import pyrender
    rig = rf.load_rig(Path(rig_path))

    if rig.get("chin_landmark") is not None and rig.get("neutral_landmarks") is not None:
        chin_y_pre = float(rig["chin_landmark"][1])
        head_x_max, shoulder_top_y = rf.derive_head_envelope(
            rig["base_points"], rig["base_triangles"],
            rig["neutral_landmarks"], chin_y_pre,
        )
        pre_w = rf.compute_skinning_weights(
            rig["base_points"], head_x_max, shoulder_top_y
        )
        rf.level_rig_inplace(rig, pre_w)
        chin_y = float(rig["chin_landmark"][1])
        head_x_max, shoulder_top_y = rf.derive_head_envelope(
            rig["base_points"], rig["base_triangles"],
            rig["neutral_landmarks"], chin_y,
        )
        rig["head_weight"] = rf.compute_skinning_weights(
            rig["base_points"], head_x_max, shoulder_top_y
        )
    else:
        rig["head_weight"] = np.ones(len(rig["base_points"]), dtype=np.float32)

    viseme_data = json.loads(Path(viseme_path).read_text("utf-8"))

    # Body-burst motion: rigid whole-mesh transform with sparse activation.
    rig["body_burst_sched"] = rf._body_burst_schedule(viseme_data["duration_s"])
    rig["body_pivot"] = rig["base_points"].mean(axis=0).astype(np.float32)

    # Auto-calibrated morph scales (per-rig normalization of lip motion).
    lp_scale, mo_scale = rf.auto_calibrate_morph_scales(rig)
    rig["lip_parted_scale"] = lp_scale
    rig["mouth_open_scale"] = mo_scale

    _W["rig"] = rig
    _W["renderer"] = pyrender.OffscreenRenderer(width, height)
    _W["fps"] = int(viseme_data["fps"])
    _W["viseme_frames"] = viseme_data["frames"]
    _W["blink_sched"] = rf._blink_schedule(viseme_data["duration_s"])
    _W["motion_sched"] = rf._head_motion_schedule(viseme_data["duration_s"])
    from eye_gaze_2d import gaze_schedule as _gaze_schedule
    _W["gaze_sched"] = _gaze_schedule(viseme_data["duration_s"])
    _W["width"] = width
    _W["height"] = height


def render_one(arg: tuple) -> int:
    """Render and save one frame. Returns the frame index for progress reporting."""
    from PIL import Image
    frame_idx, out_dir_str = arg
    color = rf.render_frame(
        _W["renderer"], _W["rig"],
        _W["blink_sched"], _W["motion_sched"],
        frame_idx, _W["fps"], _W["viseme_frames"],
        _W["width"], _W["height"],
        gaze_sched=_W["gaze_sched"],
    )
    Image.fromarray(color).save(Path(out_dir_str) / f"frame_{frame_idx:05d}.png")
    return frame_idx


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel Track 2 frame renderer.")
    parser.add_argument("--rig", type=Path, default=rf.RIG_PATH)
    parser.add_argument("--viseme", type=Path, default=rf.VISEME_PATH)
    parser.add_argument("--out-dir", type=Path, default=rf.FRAMES_DIR)
    parser.add_argument("--width", type=int, default=rf.DEFAULT_W)
    parser.add_argument("--height", type=int, default=rf.DEFAULT_H)
    parser.add_argument("--workers", type=int, default=6,
                        help="Number of worker processes (default: 6).")
    parser.add_argument("--progress-every", type=int, default=100,
                        help="Print progress every N frames (default: 100).")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Render only the first N frames (default: full track).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    viseme_data = json.loads(args.viseme.read_text("utf-8"))
    n_frames = int(viseme_data["n_frames"])
    if args.max_frames is not None and args.max_frames < n_frames:
        n_frames = args.max_frames
        print(f"[render] capped to first {n_frames} frames")

    print(f"Parallel render: {n_frames} frames | {args.workers} workers | "
          f"rig={args.rig.name} | out_dir={args.out_dir}")
    t0 = time.time()

    # Spawn context is mandatory on Windows; explicit here for clarity.
    ctx = mp.get_context("spawn")
    tasks = [(i, str(args.out_dir)) for i in range(n_frames)]
    with ctx.Pool(
        processes=args.workers,
        initializer=init_worker,
        initargs=(str(args.rig), str(args.viseme), args.width, args.height),
    ) as pool:
        done = 0
        for _ in pool.imap_unordered(render_one, tasks, chunksize=4):
            done += 1
            if done % args.progress_every == 0 or done == n_frames:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (n_frames - done) / rate if rate > 0 else 0
                print(f"  {done}/{n_frames} ({100*done/n_frames:.1f}%) | "
                      f"{rate:.2f} fps | elapsed {elapsed:.0f}s | ETA {eta:.0f}s",
                      flush=True)

    total = time.time() - t0
    print(f"\nDONE: {n_frames} frames in {total:.0f}s ({n_frames/total:.2f} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
