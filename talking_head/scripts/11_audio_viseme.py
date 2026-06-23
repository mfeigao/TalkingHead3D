"""Audio → per-frame morph weights for the Track 2 talking-head rig.

For a v1 prototype, we don't need wav2vec2's full phoneme classification.
The morph rig only consumes TWO weight time series:
  - lip_parted_weight  ∈ [0, 1]  (lips opening apart)
  - mouth_open_weight  ∈ [0, 1]  (jaw dropping for wide vowels)

These can be derived from cheap audio features that correlate well with
mouth shape:

  - RMS energy → how loud / how open the mouth is. Quiet = closed, loud = open.
  - Spectral centroid → vowel "brightness". Wide vowels (/a/, /æ/) have
    LOWER centroid (more low-frequency energy); narrow vowels (/i/, /e/)
    have HIGHER centroid. We map this to "lips parted but not wide".

Empirically this gives readable lip sync for talking-head footage — the
mouth opens on stressed syllables and the lips part on between-vowel
transitions. It's not the fidelity of a viseme classifier, but it ships
in a day and the v2 upgrade (wav2vec2 → 39 phonemes → viseme weights via
lookup table) drops in as a swap of this one script.

Inputs:
    prototype/output/audio/full.wav     (default; --audio overrides)

Outputs:
    prototype/output/track2/viseme_frames.json
        { audio_path, fps, duration_s, frames: [
              { t, lip_parted, mouth_open }, ...
          ] }
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIO = ROOT / "prototype" / "output" / "audio" / "full.wav"
OUT_DIR = ROOT / "prototype" / "output" / "track2"
OUT_PATH = OUT_DIR / "viseme_frames.json"

DEFAULT_FPS = 25  # matches Track 1's compose pipeline


def _smooth(x: np.ndarray, kernel_radius: int = 1) -> np.ndarray:
    """Lightweight box-filter smoothing — reduces frame-to-frame jitter
    without destroying short syllables. radius=1 → 3-tap moving average."""
    if kernel_radius <= 0:
        return x
    k = 2 * kernel_radius + 1
    pad = np.concatenate([np.full(kernel_radius, x[0]), x, np.full(kernel_radius, x[-1])])
    out = np.convolve(pad, np.ones(k) / k, mode="valid")
    return out


def _normalize(x: np.ndarray, low_pct: float = 5.0, high_pct: float = 95.0) -> np.ndarray:
    """Scale into [0, 1] via percentile clipping. Robust to outliers
    (single loud frame won't squash everything else into [0, 0.1])."""
    lo = float(np.percentile(x, low_pct))
    hi = float(np.percentile(x, high_pct))
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def audio_to_viseme_weights(audio_path: Path, fps: int = DEFAULT_FPS) -> dict:
    """Read WAV → per-frame (lip_parted, mouth_open) weights at `fps`.

    Mapping rationale (after normalisation to [0, 1]):
      - mouth_open = high RMS frames (loud syllables, vowels)
      - lip_parted = moderate RMS frames (where mouth is open but not wide)
                     blended with inverse-centroid (low centroid → wide vowel
                     → less "lip_parted", more "mouth_open").
    """
    # Load audio. librosa returns float32 in [-1, 1].
    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    duration_s = len(y) / float(sr)
    n_frames = int(np.ceil(duration_s * fps))

    # Hop length aligned to the target fps so each output frame = one
    # input window. e.g. 16 kHz audio @ 25 fps → hop = 640 samples.
    hop = max(1, int(round(sr / fps)))
    # Frame length ≈ 2× hop gives gentle overlap so features stabilise
    # across the boundary.
    win = hop * 2

    # RMS — loudness per frame. The librosa default uses a centred frame,
    # so we get n = ceil(len(y)/hop) values.
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop, center=True)[0]
    # Spectral centroid — "centre of mass" of the spectrum per frame.
    # Wide-open vowels have lower centroid than narrow ones.
    cent = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=win, hop_length=hop, center=True
    )[0]

    # Align to n_frames (rms/cent length can be off-by-one).
    def _resample(arr: np.ndarray, n: int) -> np.ndarray:
        if len(arr) == n:
            return arr
        # Linear resample to exactly n samples.
        xp = np.linspace(0, 1, num=len(arr))
        xq = np.linspace(0, 1, num=n)
        return np.interp(xq, xp, arr)

    rms = _resample(rms, n_frames)
    cent = _resample(cent, n_frames)

    # Smooth + normalise.
    rms = _smooth(rms, kernel_radius=1)
    cent = _smooth(cent, kernel_radius=1)
    rms_n = _normalize(rms, 5, 95)
    cent_n = _normalize(cent, 5, 95)

    # Mouth open = loudness, modulated by "low brightness" (wide vowels).
    # Lips parted = loudness, modulated by "high brightness" (narrow vowels +
    # transitions). The two are partially complementary; combining like this
    # gives a 2-state morph profile that responds to both stress and articulation.
    mouth_open = rms_n * (1.0 - 0.5 * cent_n)
    lip_parted = rms_n * (0.3 + 0.7 * cent_n)
    # Re-normalize so each channel uses the full [0, 1] range.
    mouth_open = _normalize(mouth_open, 5, 95)
    lip_parted = _normalize(lip_parted, 5, 95)

    frames = []
    for i in range(n_frames):
        frames.append(
            {
                "t": round(i / fps, 4),
                "lip_parted": float(round(lip_parted[i], 4)),
                "mouth_open": float(round(mouth_open[i], 4)),
            }
        )

    return {
        "audio_path": str(audio_path),
        "fps": fps,
        "duration_s": round(duration_s, 4),
        "n_frames": n_frames,
        "frames": frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audio → viseme weights for Track 2.")
    parser.add_argument(
        "--audio",
        type=Path,
        default=DEFAULT_AUDIO,
        help=f"Path to input WAV (default: {DEFAULT_AUDIO})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Output frame rate (default: {DEFAULT_FPS})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_PATH,
        help=f"Output JSON path (default: {OUT_PATH})",
    )
    args = parser.parse_args()

    if not args.audio.exists():
        print(f"[err] audio file not found: {args.audio}")
        return 1

    print(f"Loading audio: {args.audio}")
    result = audio_to_viseme_weights(args.audio, fps=args.fps)
    print(
        f"  duration={result['duration_s']}s, fps={result['fps']}, "
        f"frames={result['n_frames']}"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[ok] wrote {args.out}")

    # Quick sanity summary of the resulting curves.
    lp = np.array([f["lip_parted"] for f in result["frames"]])
    mo = np.array([f["mouth_open"] for f in result["frames"]])
    print(f"  lip_parted: mean={lp.mean():.3f}, std={lp.std():.3f}, max={lp.max():.3f}")
    print(f"  mouth_open: mean={mo.mean():.3f}, std={mo.std():.3f}, max={mo.max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
