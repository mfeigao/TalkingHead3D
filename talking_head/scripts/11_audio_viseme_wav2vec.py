"""Audio → viseme weights via wav2vec2 phoneme classifier.

Replaces the librosa RMS+centroid-based 11_audio_viseme.py with a
phoneme-aware driver. Same `viseme_frames.json` schema so the rest of
the pipeline (13_render_frames, 14_compose_video) doesn't change.

Model: vitouphy/wav2vec2-xls-r-300m-phoneme (ONNX, ~1.2 GB).
- Audio backbone: XLS-R 300M, multilingual (53 languages)
- Output head: CTC over a 43-phoneme English ARPABET-style inventory
- For non-English audio (e.g. Chinese), the multilingual backbone
  maps acoustic features to the nearest English phoneme via CTC.
  This yields approximate but visually-acceptable viseme weights —
  the vowel mouth shapes especially carry over cleanly.

Pipeline:
  1. Load audio, resample to 16 kHz mono, zero-mean unit-variance normalise.
  2. Run wav2vec2 ONNX → per-frame phoneme logits at ~50 Hz native rate.
  3. Softmax → phoneme probabilities (T, 45).
  4. Dot product against per-phoneme (lp, mo) weight vectors → per-
     frame (lip_parted, mouth_open) values.
  5. Resample 50 Hz → target fps (typically 25 Hz).
  6. EMA smoothing to suppress per-frame jitter.
  7. Write viseme_frames.json.

Usage:
    python 11_audio_viseme_wav2vec.py --audio path/to/audio.wav
    [--out path/to/viseme_frames.json]
    [--fps 25]
    [--ema-window 3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "onnx-models" / "wav2vec2-phoneme"

# Phoneme → (lip_parted_weight, mouth_open_weight)
# Categories follow the standard viseme groups; values are starting
# points tuned for the 2-morph rig (lp + mo).
PHONEME_VISEME_MAP: dict[str, tuple[float, float]] = {
    # silence / closed bilabial — mouth closed, lips together
    "|":     (0.00, 0.00),    "h#":    (0.00, 0.00),    "spn":   (0.00, 0.00),
    "[UNK]": (0.00, 0.00),    "[PAD]": (0.00, 0.00),
    "m":     (0.00, 0.00),    "b":     (0.00, 0.00),    "p":     (0.00, 0.00),

    # labiodental — lower lip touches upper teeth
    "f":     (0.25, 0.05),    "v":     (0.25, 0.05),

    # dental / alveolar — tongue tip, lips slightly parted
    "t":     (0.40, 0.15),    "d":     (0.40, 0.15),    "dx":    (0.40, 0.15),
    "n":     (0.40, 0.15),    "s":     (0.40, 0.15),    "z":     (0.40, 0.15),
    "th":    (0.40, 0.15),    "dh":    (0.40, 0.15),    "l":     (0.45, 0.20),

    # postalveolar / affricate — lips slightly rounded
    "sh":    (0.50, 0.25),    "ch":    (0.50, 0.25),    "jh":    (0.50, 0.25),
    "r":     (0.45, 0.25),    "er":    (0.45, 0.30),

    # velar / glottal
    "k":     (0.45, 0.30),    "g":     (0.45, 0.30),    "ng":    (0.45, 0.30),
    "hh":    (0.40, 0.30),

    # rounded vowels / glide (lip pucker — collapses to lp/mo in 2D)
    "ow":    (0.55, 0.40),    "oy":    (0.60, 0.55),    "uh":    (0.50, 0.30),
    "uw":    (0.45, 0.25),    "w":     (0.40, 0.20),

    # mid vowels
    "eh":    (0.75, 0.45),    "ey":    (0.75, 0.50),    "ih":    (0.65, 0.35),
    "iy":    (0.70, 0.30),    "y":     (0.55, 0.25),

    # open vowels
    "aa":    (0.90, 0.75),    "ae":    (0.85, 0.70),    "ah":    (0.80, 0.60),
    "aw":    (0.95, 0.80),    "ay":    (0.95, 0.80),
}


def load_audio_16k_mono(path: Path) -> np.ndarray:
    """Load audio file, downmix to mono, resample to 16 kHz."""
    data, sr = sf.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = int(np.gcd(int(sr), 16000))
        up, down = 16000 // g, sr // g
        data = resample_poly(data, up, down)
    return data.astype(np.float32)


def normalize_zero_mean_unit_var(audio: np.ndarray) -> np.ndarray:
    """Wav2Vec2FeatureExtractor's do_normalize convention."""
    return (audio - audio.mean()) / (audio.std() + 1e-7)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--audio", type=Path, required=True,
                   help="Path to the audio file (wav/mp3/...).")
    p.add_argument("--out", type=Path,
                   default=ROOT / "prototype" / "output" / "track2" / "viseme_frames.json",
                   help="Output viseme_frames.json path.")
    p.add_argument("--fps", type=int, default=25,
                   help="Target frame rate of the output viseme stream "
                        "(default 25 — matches the render fps).")
    p.add_argument("--smooth-sigma", type=float, default=1.2,
                   help="Gaussian smoothing sigma in OUTPUT frames "
                        "(default 1.2 ~= 50 ms FWHM at 25 fps; just under "
                        "one phoneme so peaks survive while CTC jitter is "
                        "killed). Bidirectional. 0 = no smoothing.")
    p.add_argument("--lp-boost", type=float, default=2.5,
                   help="Multiplier applied to lip_parted output (capped at 1.0). "
                        "Librosa-driven viseme had mean ~0.4 on speech; wav2vec2 "
                        "phoneme aggregation is ~5x lower, so boost to compensate. "
                        "1.0 = raw phoneme-weighted output.")
    p.add_argument("--mo-boost", type=float, default=5.0,
                   help="Multiplier applied to mouth_open output (capped at 1.0). "
                        "Same rationale as --lp-boost; jaw_drop needs the boost "
                        "more since it scales raw by JAW_DROP_MM.")
    args = p.parse_args()

    if not args.audio.exists():
        print(f"[err] audio not found: {args.audio}")
        return 1
    if not (MODEL_DIR / "model.onnx").exists():
        print(f"[err] wav2vec2-phoneme ONNX missing at {MODEL_DIR}")
        return 1

    print(f"Loading audio: {args.audio}")
    audio = load_audio_16k_mono(args.audio)
    audio = normalize_zero_mean_unit_var(audio)
    duration_s = len(audio) / 16000.0
    print(f"  16 kHz mono: {duration_s:.2f}s ({len(audio)} samples)")

    print(f"Loading wav2vec2-phoneme ONNX from {MODEL_DIR}")
    sess = ort.InferenceSession(
        str(MODEL_DIR / "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name
    print(f"  Inference on {duration_s:.0f}s audio (CPU)...")
    logits = sess.run(None, {input_name: audio[None].astype(np.float32)})[0][0]
    T, V = logits.shape
    native_fps = T / duration_s
    print(f"  logits: shape=(T={T}, V={V}), native frame rate = {native_fps:.1f} fps")

    # Softmax (numerically stable)
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=-1, keepdims=True)

    # Build per-phoneme lp/mo weight vectors aligned to vocab IDs
    vocab = json.loads((MODEL_DIR / "vocab.json").read_text("utf-8"))
    lp_vec = np.zeros(V, dtype=np.float32)
    mo_vec = np.zeros(V, dtype=np.float32)
    unmapped = []
    for tok, idx in vocab.items():
        if tok in PHONEME_VISEME_MAP:
            lp_vec[idx], mo_vec[idx] = PHONEME_VISEME_MAP[tok]
        else:
            unmapped.append(tok)
    if unmapped:
        print(f"  [warn] {len(unmapped)} unmapped phonemes (default 0): {unmapped}")

    # Strip CTC blank + non-phoneme tokens, renormalize. Wav2Vec2's
    # CTC blanks ([PAD]) dominate frame-by-frame (typical 60-80% of
    # frames) and do NOT represent silence — they're the model's "no
    # new phoneme here" output during an ongoing utterance. For viseme
    # purposes, the underlying phoneme matters; blanks should not pull
    # viseme weights toward zero. spn/h#/|/[UNK] are also non-phoneme.
    SPEECH_THRESHOLD = 0.05  # frame is silence if non-blank prob < 5%
    non_viseme_tokens = ["[PAD]", "[UNK]", "spn", "h#", "|"]
    non_viseme_ids = [vocab[t] for t in non_viseme_tokens if t in vocab]
    phoneme_probs = probs.copy()
    phoneme_probs[:, non_viseme_ids] = 0.0
    phoneme_sum = phoneme_probs.sum(axis=-1, keepdims=True)
    is_speech = phoneme_sum.squeeze(-1) > SPEECH_THRESHOLD
    # Renormalize speech frames so phoneme probs sum to 1
    phoneme_probs_renorm = phoneme_probs.copy()
    phoneme_probs_renorm[is_speech] = (
        phoneme_probs[is_speech] / phoneme_sum[is_speech]
    )
    # Silence frames stay all-zero (lp = mo = 0)
    n_speech = int(is_speech.sum())
    print(
        f"  CTC-renorm: {n_speech}/{T} frames as speech ({100*n_speech/T:.0f}%); "
        f"rest treated as silence (lp=mo=0)"
    )

    # Per-frame probability-weighted viseme value
    model_lp = phoneme_probs_renorm @ lp_vec
    model_mo = phoneme_probs_renorm @ mo_vec

    # Resample from native fps to target
    n_out = max(1, int(round(duration_s * args.fps)))
    src_t = np.linspace(0.0, duration_s, T, endpoint=False)
    dst_t = np.linspace(0.0, duration_s, n_out, endpoint=False)
    lp_out = np.interp(dst_t, src_t, model_lp)
    mo_out = np.interp(dst_t, src_t, model_mo)

    # Amplitude boost (calibrate to librosa-equivalent statistics).
    # Wav2vec2 phoneme aggregation produces values ~5x lower than the
    # librosa RMS+centroid driver. Boost + clip so the same render
    # constants (JAW_DROP_MM, mo_scale) produce comparable visual motion.
    lp_out = np.clip(lp_out * args.lp_boost, 0.0, 1.0)
    mo_out = np.clip(mo_out * args.mo_boost, 0.0, 1.0)

    # Bidirectional Gaussian smoothing — wav2vec2's CTC output alternates
    # between phoneme predictions and blanks at 20 ms, and the boost
    # amplifies those oscillations into visible lip trembling. A centered
    # Gaussian (~100 ms FWHM) covers ~2-3 phonemes and eliminates the
    # high-frequency jitter without lagging the signal in time the way
    # a causal EMA would.
    if args.smooth_sigma > 0:
        from scipy.ndimage import gaussian_filter1d
        lp_out = gaussian_filter1d(lp_out, sigma=args.smooth_sigma, mode="reflect")
        mo_out = gaussian_filter1d(mo_out, sigma=args.smooth_sigma, mode="reflect")

    # Write JSON
    frames = [
        {"lip_parted": float(lp), "mouth_open": float(mo)}
        for lp, mo in zip(lp_out, mo_out)
    ]
    out = {
        "fps": args.fps,
        "duration_s": duration_s,
        "n_frames": len(frames),
        "frames": frames,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ok] wrote {len(frames)} frames @ {args.fps} fps to {args.out}")

    lp_arr = np.array(lp_out)
    mo_arr = np.array(mo_out)
    print(f"  lip_parted: min={lp_arr.min():.3f}, max={lp_arr.max():.3f}, mean={lp_arr.mean():.3f}")
    print(f"  mouth_open: min={mo_arr.min():.3f}, max={mo_arr.max():.3f}, mean={mo_arr.mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
