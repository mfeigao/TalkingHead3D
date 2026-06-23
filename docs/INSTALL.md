# Installation

TalkingHead3D has two virtual environments:

- **`.venv`** — runtime inference (lightweight, no PyTorch). Required for normal use.
- **`.build-venv`** — one-time ONNX export of the wav2vec2 phoneme model (heavier, with PyTorch). Required only if you re-export the model from HuggingFace.

Most users only need `.venv`.

## System requirements

- **Python 3.11 or 3.12** (other versions may work but are untested)
- **Windows 10/11, macOS, or Linux** (Windows tested most thoroughly)
- **CPU** — works fine. Renders ~1-2 frames/sec sequentially, ~10 fps in parallel.
- **GPU** (optional) — only used for the optional wav2vec2 ONNX re-export step. Inference runs on CPU via `onnxruntime`.
- **~3 GB disk** for the downloaded models (MobileSAM ~150 MB, wav2vec2-phoneme ~1.2 GB, optional teeth detector ~150 MB).

## Quick install (runtime only)

```bash
git clone https://github.com/mfeigao/TalkingHead3D.git
cd TalkingHead3D

# Create runtime venv
python -m venv .venv
.venv/Scripts/activate           # Windows
# source .venv/bin/activate      # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Download the ONNX models (~1.5 GB)
python scripts/download_models.py
```

## Optional: build-venv (for re-exporting wav2vec2 ONNX)

You only need this if you want to use a different phoneme model than the one
`scripts/download_models.py` provides, or if you want to re-export from a fork
of the HuggingFace model.

```bash
python -m venv .build-venv
.build-venv/Scripts/activate
pip install -r build-requirements.txt

# Re-export wav2vec2-phoneme to ONNX
python talking_head/scripts/export_wav2vec2_phoneme.py
```

The exported `.onnx` lands in `onnx-models/wav2vec2-phoneme/`.

## Optional: environment variables

For the optional server-side TTS step (`99_build_prayer_video.py`), copy
`.env.example` to `.env` and fill in your `OPENAI_API_KEY`. The core
talking-head pipeline does NOT need this — it's only used when you want
text → audio synthesis as part of the build.

```bash
cp .env.example .env
# edit .env, fill in OPENAI_API_KEY=sk-...
```

## Verifying the install

```bash
.venv/Scripts/python.exe -c "import talking_head; print(talking_head.__version__)"
.venv/Scripts/python.exe talking_head/scripts/12_morph_rig.py --help
.venv/Scripts/python.exe talking_head/scripts/13_render_frames.py --help
```

If these all run without import errors, the install is good.

## Troubleshooting

**`ModuleNotFoundError: pyrender`** — pyrender has tricky native dependencies on Windows; make sure you used `pip install` not `conda install`.

**ONNX model download fails** — `download_models.py` fetches from HuggingFace public endpoints. If you're behind a proxy, set `HF_HUB_HTTP_PROXY` or use the HuggingFace CLI's auth flow.

**`onnxruntime` GPU errors** — by default we use the CPU provider. If you want GPU acceleration, install `onnxruntime-gpu` instead of `onnxruntime` and ensure CUDA 12.x is on the path. Inference works fine on CPU; GPU only matters for batch/throughput scenarios.

**Render output is blank** — verify your `head_meshes.json` bundle has the correct landmark coordinates. See [USAGE.md](USAGE.md) for the photo capture protocol.
