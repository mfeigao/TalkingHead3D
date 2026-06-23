#!/usr/bin/env bash
# One-shot setup script for Linux/macOS.
# Creates .venv, installs runtime requirements, downloads ONNX models.
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Creating .venv (Python 3.11+)"
python3 -m venv .venv
source .venv/bin/activate

echo "==> Installing runtime dependencies"
pip install --upgrade pip
pip install -r requirements.txt

echo "==> Downloading ONNX models (~1.5 GB)"
python scripts/download_models.py

echo
echo "Setup complete."
echo "To activate the venv:   source .venv/bin/activate"
echo "See docs/USAGE.md for what to do next."
