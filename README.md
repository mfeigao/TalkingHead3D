# TalkingHead3D

**A photo-based 3D talking-head pipeline.** Capture 4-5 reference photos of a person, generate a 3D mesh-deformation rig, then drive lip-sync and expressions from audio — all in Python + ONNX. No server required. No PyTorch at inference. Designed to be browser-deployable via [`onnxruntime-web`](https://onnxruntime.ai/docs/get-started/with-javascript/web.html).

## What it does

- **Builds a per-subject 3D rig** from MediaPipe face landmarks on 4-5 reference photos (neutral + lips parted + mouth open + eyes closed + eyes open).
- **Generates per-frame viseme weights** from audio via a multilingual phoneme-classifier (wav2vec2 XLS-R + phoneme→viseme lookup), or a lightweight librosa amplitude+centroid driver.
- **Renders frames** by deforming the neutral mesh via TPS (thin-plate-spline) morphs gated by per-frame weights.
- **Mux audio + frames** into the final video.

## What it doesn't do

- No end-to-end audio→pixels learned model (= no Wav2Lip / VASA / EMO style generation).
- No per-subject training. Setup is just MediaPipe landmark detection + TPS solve. Minutes per subject.
- No head turn beyond ~10°. The TPS rig is designed for near-frontal poses.
- Voice cloning, script generation, and emotion timing are not in scope; this is a pure audio→video pipeline.

## Quick start

```bash
# 1. Clone + set up venv
git clone https://github.com/mfeigao/TalkingHead3D.git
cd TalkingHead3D
python -m venv .venv
.venv/Scripts/activate           # Windows
# source .venv/bin/activate      # Linux/Mac
pip install -r requirements.txt

# 2. Download the ONNX models (MobileSAM + wav2vec2-phoneme; ~1.5 GB)
python scripts/download_models.py

# 3. Provide your reference photos + audio
# (See examples/README.md for what's expected)

# 4. Build the rig + viseme + render + compose
python talking_head/scripts/99_build_prayer_video.py \
    --input-dir /path/to/your/photos \
    --audio /path/to/audio.wav \
    --out output/my_talking_head.mp4
```

See [`docs/USAGE.md`](docs/USAGE.md) for capture protocol, expected file layout, and configuration options.

## Architecture

```
  4-5 reference photos ────┐
                           ├──► MediaPipe landmarks ──► TPS rig (rig.npz)
                           │                                  │
                           │                                  │
  audio.wav ──► wav2vec2 ──► phoneme→viseme ──► viseme_frames.json
                                                              │
                                                              ▼
                                  pyrender: deform mesh per-frame
                                                              │
                                                              ▼
                                                       frames/*.png
                                                              │
                                              audio + frames ─►  ffmpeg mux
                                                              │
                                                              ▼
                                                      output.mp4
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full pipeline (3-round TPS, lip-cut topology, jaw_drop sub-morph, leveling, etc.).

## Status

Currently at **v198** (Track 2 milestone). Pre-release quality:
- Lip-sync works for English + Chinese audio (wav2vec2 XLS-R multilingual phonemes).
- Jaw drop, lip aperture, eye blinks, and head motion all render.
- Known limitations: 2-morph palette (no smile, no rounded vowels) — work-in-progress.
- See [`CHANGELOG.md`](CHANGELOG.md) for milestone progression.

## License

[Apache 2.0](LICENSE). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for licenses of bundled dependencies (MediaPipe, wav2vec2, MobileSAM, MMYOLO-trained teeth detector, etc.).

## Contributing

Issues and PRs welcome. See [`docs/USAGE.md`](docs/USAGE.md) for the development workflow.
