"""Download the ONNX models that TalkingHead3D needs at runtime.

Downloads to ./onnx-models/ and ./models/ (both gitignored). Run once after
clone. Idempotent — won't re-download if files already exist.

Models pulled:
  - mobilesam_encoder.onnx + mobilesam_decoder.onnx   (~150 MB total)
  - wav2vec2-phoneme/model.onnx + tokenizer JSONs     (~1.2 GB)
  - teeth.onnx (MMYOLO-trained dental detector)       (~150 MB, optional)
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]

# ─── MobileSAM (Apache 2.0, from ChaoningZhang/MobileSAM) ─────────────
MOBILESAM_BASE = "https://huggingface.co/dhkim2810/MobileSAM/resolve/main"
MOBILESAM_FILES = [
    ("mobilesam_encoder.onnx", f"{MOBILESAM_BASE}/mobile_sam.onnx", "models"),
    ("mobilesam_decoder.onnx", f"{MOBILESAM_BASE}/mobile_sam_decoder.onnx", "models"),
]

# ─── wav2vec2-phoneme (Apache 2.0, from vitouphy/wav2vec2-xls-r-300m-phoneme) ─
# NOTE: this is a large download (~1.2 GB).
# If you prefer to use a smaller / different model, edit
# `talking_head/scripts/export_wav2vec2_phoneme.py` and run it from .build-venv.
WAV2VEC_BASE = "https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-phoneme/resolve/main"
WAV2VEC_FILES = [
    ("vocab.json", f"{WAV2VEC_BASE}/vocab.json", "onnx-models/wav2vec2-phoneme"),
    ("preprocessor_config.json", f"{WAV2VEC_BASE}/preprocessor_config.json",
     "onnx-models/wav2vec2-phoneme"),
    ("config.json", f"{WAV2VEC_BASE}/config.json",
     "onnx-models/wav2vec2-phoneme"),
    # The .onnx itself is not on HuggingFace as a standalone file — it must
    # be exported. Print a note about that below.
]


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  [skip] {dest.name} already exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [get]  {url} -> {dest}")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:
        print(f"  [err]  failed: {e}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skip-wav2vec", action="store_true",
                   help="Skip wav2vec2-phoneme download (1.2 GB)")
    p.add_argument("--skip-mobilesam", action="store_true",
                   help="Skip MobileSAM download")
    args = p.parse_args()

    if not args.skip_mobilesam:
        print("Downloading MobileSAM ONNX files...")
        for filename, url, subdir in MOBILESAM_FILES:
            download(url, ROOT / subdir / filename)
        print()

    if not args.skip_wav2vec:
        print("Downloading wav2vec2-phoneme tokenizer/config files...")
        for filename, url, subdir in WAV2VEC_FILES:
            download(url, ROOT / subdir / filename)
        print()
        print("NOTE: The wav2vec2-phoneme .onnx model file is large (~1.2 GB)")
        print("      and must be exported once from the PyTorch checkpoint.")
        print("      Run from .build-venv:")
        print()
        print("        python talking_head/scripts/export_wav2vec2_phoneme.py")
        print()
        print("      This downloads the HuggingFace checkpoint + writes the")
        print("      ONNX file to onnx-models/wav2vec2-phoneme/model.onnx.")
        print()

    print("Done.")
    print()
    print("teeth.onnx (MMYOLO-trained dental detector) is NOT downloaded by")
    print("this script. It is an optional dependency for the DSD smile-")
    print("replacement feature only. If you need it, contact the maintainer")
    print("or use --no-dsd-helper to disable the feature.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
