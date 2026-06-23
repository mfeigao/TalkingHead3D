"""Export a multilingual wav2vec2 phoneme model to ONNX.

Model: vitouphy/wav2vec2-xls-r-300m-phoneme
- 300M params (XLS-R 300M base, multilingual audio backbone trained
  on Common Voice + VoxPopuli + BABEL + MLS across 53 languages)
- Fine-tuned for IPA-phoneme CTC prediction
- Multilingual on both the audio side and the phoneme vocab, so it
  works on the prayer audio (Chinese) and English voiceovers alike.
- safetensors variant available → bypasses the torch.load 2.6 cutoff
  enforced by transformers 4.53+ for the pytorch_model.bin format.

Switched from facebook/wav2vec2-lv-60-espeak-cv-ft on 2026-06-22
because that model only ships pytorch_model.bin (no safetensors),
which fails the security check with our torch 2.3.1 + transformers
4.53.3 combo.

Output: onnx-models/wav2vec2-phoneme/model.onnx (+ tokenizer JSON).

Run from .build-venv (PyTorch present):
    .build-venv/Scripts/python.exe prototype/scripts/export_wav2vec2_phoneme.py

After export, runtime inference happens in .venv via onnxruntime (no
PyTorch). Same pattern as the existing wav2vec2-base-960h export.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from optimum.exporters.onnx import main_export

OUT = Path(__file__).resolve().parents[2] / "onnx-models" / "wav2vec2-phoneme"
OUT.mkdir(parents=True, exist_ok=True)

main_export(
    model_name_or_path="vitouphy/wav2vec2-xls-r-300m-phoneme",
    output=str(OUT),
    # CTC ASR head → phoneme logits at the temporal axis
    task="automatic-speech-recognition",
    opset=14,
    dtype="fp32",
)
print(f"Wrote ONNX to {OUT}")
