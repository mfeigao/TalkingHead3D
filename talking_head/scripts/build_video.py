"""End-to-end Track 2 video build, parameterized by input directory.

Chains the per-stage scripts in order and records per-stage wall time so we
can attribute slowness to the right place. Always uses the PARALLEL frame
renderer (3.77× faster than sequential).

Stages:
  1. (optional) 11_merge_multiview.py — only if the bundle has any photo
     entry with view != "front" (multi-view present). Otherwise skipped.
  2. 15_build_mouth_meshes.py — extracts upper/lower teeth + mouth-interior
     textured planar quads from the source photos.
  3. 12_morph_rig.py — builds the morph rig (TPS displacements + glasses-
     rigid mask + background-color detection + concatenated mouth meshes).
  4. 13_render_frames_parallel.py — renders all frames using N workers.
  5. 14_compose_video.py — frames + audio → MP4 with the given filename.

Usage:
  python prototype/scripts/build_video.py \
      --input-dir "InputPicturesForPrototype - 2" \
      --out talking_head_v25.mp4 \
      --workers 6
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "prototype" / "scripts"
OUT_DIR = ROOT / "prototype" / "output" / "track2"
PY = sys.executable


def run_stage(label: str, cmd: list[str]) -> tuple[float, int]:
    """Run a subprocess, print live output, return (elapsed_s, returncode)."""
    print(f"\n── {label} ──")
    print(f"$ {' '.join(str(c) for c in cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd)
    elapsed = time.time() - t0
    print(f"── {label} done in {elapsed:.1f}s (exit {res.returncode}) ──")
    return elapsed, res.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end Track 2 video build.")
    parser.add_argument("--input-dir", type=Path,
                        default=ROOT / "InputPicturesForPrototype",
                        help="Directory with PLY files + bundle JSON + source photos.")
    parser.add_argument("--out", type=str, default="talking_head.mp4",
                        help="Output MP4 filename (placed in prototype/output/track2/).")
    parser.add_argument("--workers", type=int, default=6,
                        help="Parallel renderer worker count (default: 6).")
    parser.add_argument("--skip-mouth", action="store_true",
                        help="Skip mouth-mesh rebuild (reuse existing mouth_meshes.npz).")
    parser.add_argument("--no-mouth", action="store_true",
                        help="Build with NO mouth meshes at all (diagnostic: lips only, no teeth/interior).")
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    if not input_dir.exists():
        print(f"[err] input dir not found: {input_dir}")
        return 1
    out_mp4 = OUT_DIR / args.out
    print(f"Input dir:  {input_dir}")
    print(f"Output MP4: {out_mp4}")
    print(f"Workers:    {args.workers}")

    bundle_path = input_dir / "head_meshes.json"
    if not bundle_path.exists():
        print(f"[err] missing bundle: {bundle_path}")
        return 1
    # If the bundle has any non-front view entries (a deprecated multi-view
    # attempt), strip them — downstream consumes only the front PLY per role.
    # See project_marketing_video_multiview_deferred.md in memory for why.
    bundle = json.loads(bundle_path.read_text("utf-8"))
    front_only = [p for p in bundle.get("photos", []) if p.get("view", "front") == "front"]
    if len(front_only) < len(bundle.get("photos", [])):
        bundle["photos"] = front_only
        bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        print(f"Stripped non-front view entries from bundle ({len(front_only)} photos remain)")

    timings: dict[str, float] = {}

    # Stage 1: mouth meshes.
    if args.no_mouth:
        # Remove any existing mouth_meshes.npz so morph_rig sees no
        # mouth meshes and builds the rig without teeth/interior.
        npz = OUT_DIR / "mouth_meshes.npz"
        if npz.exists():
            npz.unlink()
        print("\n── 1. mouth meshes: SKIPPED (--no-mouth: lips-only diagnostic) ──")
        timings["mouth_meshes"] = 0.0
    elif args.skip_mouth and (OUT_DIR / "mouth_meshes.npz").exists():
        print("\n── 1. mouth meshes: SKIPPED (--skip-mouth) ──")
        timings["mouth_meshes"] = 0.0
    else:
        t, rc = run_stage("1. mouth meshes", [
            PY, str(SCRIPTS / "15_build_mouth_meshes.py"),
            "--input-dir", str(input_dir),
        ])
        timings["mouth_meshes"] = t
        if rc != 0:
            return rc

    # Stage 2: morph rig.
    t, rc = run_stage("2. morph rig", [
        PY, str(SCRIPTS / "12_morph_rig.py"),
        "--input-dir", str(input_dir),
    ])
    timings["morph_rig"] = t
    if rc != 0:
        return rc

    # Stage 3: parallel frame render.
    t, rc = run_stage("3. parallel render", [
        PY, str(SCRIPTS / "13_render_frames_parallel.py"),
        "--workers", str(args.workers),
    ])
    timings["render_frames"] = t
    if rc != 0:
        return rc

    # Stage 4: compose video.
    t, rc = run_stage("4. compose video", [
        PY, str(SCRIPTS / "14_compose_video.py"),
        "--out", str(out_mp4),
    ])
    timings["compose"] = t
    if rc != 0:
        return rc

    # Summary
    total = sum(timings.values())
    print("\n" + "=" * 60)
    print(f"BUILD COMPLETE — total {total:.1f}s ({total/60:.1f} min)")
    print("=" * 60)
    for name, t in timings.items():
        pct = 100.0 * t / total if total > 0 else 0.0
        print(f"  {name:<22} {t:>7.1f}s  ({pct:>4.1f}%)")
    print(f"\nOutput: {out_mp4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
