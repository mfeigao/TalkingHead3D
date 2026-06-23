"""Track 2 final step: PNG frame sequence + audio → MP4.

Mirrors Track 1's compose pattern (06_compose_deck.py) — uses the ffmpeg
binary that imageio_ffmpeg ships so we don't depend on a system install.

Inputs:
    prototype/output/track2/frames/frame_NNNNN.png   (from 13_render_frames.py --all)
    prototype/output/audio/full.wav                  (from 02_voiceover.py — same audio as Track 1)

Output:
    prototype/output/track2/talking_head.mp4

Encoding: libx264 yuv420p, AAC 192kbps, 25 fps, CRF 20. Matches the spec
of Track 1's dental-clm-vertical.mp4 so downstream tools (the slide-deck
composer if we ever integrate) handle both consistently.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
FRAMES_DIR = ROOT / "prototype" / "output" / "track2" / "frames"
DEFAULT_AUDIO = ROOT / "prototype" / "output" / "audio" / "full.wav"
DEFAULT_OUT = ROOT / "prototype" / "output" / "track2" / "talking_head.mp4"

DEFAULT_FPS = 25


def main() -> int:
    parser = argparse.ArgumentParser(description="Compose Track 2 frames + audio into MP4.")
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=FRAMES_DIR,
        help=f"Frame PNG directory (default: {FRAMES_DIR})",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=DEFAULT_AUDIO,
        help=f"Input WAV (default: {DEFAULT_AUDIO})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output MP4 (default: {DEFAULT_OUT})",
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    args = parser.parse_args()

    if not args.frames_dir.exists():
        print(f"[err] frames dir not found: {args.frames_dir}")
        return 1
    frames = sorted(args.frames_dir.glob("frame_*.png"))
    if not frames:
        print(f"[err] no frame_*.png files in {args.frames_dir}")
        return 1
    if not args.audio.exists():
        print(f"[err] audio file not found: {args.audio}")
        return 1

    print(f"Frames: {len(frames)} in {args.frames_dir.name}/")
    print(f"Audio:  {args.audio.name}")
    print(f"FPS:    {args.fps}")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # ffmpeg invocation:
    #   - `-framerate <fps>` BEFORE `-i` so the image-sequence input knows
    #     the playback rate (default 25 → frame N plays at t = N/25).
    #   - `-pattern_type sequence -start_number 0` works with our 0-indexed
    #     PNGs; the `-i` glob handles missing frames silently otherwise.
    #   - `-c:v libx264 -pix_fmt yuv420p -preset fast -crf 20` matches
    #     Track 1's compose. yuv420p is the broadcast-compatible chroma.
    #   - `-c:a aac -b:a 192k -ar 44100` re-encodes audio to AAC stereo.
    #   - `-shortest` clamps output to the shorter of (frames, audio) — in
    #     case frame count and audio duration don't line up exactly.
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-framerate", str(args.fps),
        "-start_number", "0",
        "-i", str(args.frames_dir / "frame_%05d.png"),
        "-i", str(args.audio),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "20",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-shortest",
        str(args.out),
    ]
    print(f"Encoding -> {args.out}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[err] ffmpeg exited with code {result.returncode}")
        return 1

    size_mb = args.out.stat().st_size / 1024 / 1024
    print(f"[ok] {args.out} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
