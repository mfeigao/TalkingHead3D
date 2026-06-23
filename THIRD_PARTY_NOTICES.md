# Third-Party Notices

TalkingHead3D depends on the following third-party software and pretrained
models. Each is used under its own license terms.

---

## Python runtime dependencies

| Package | License | Purpose |
|---------|---------|---------|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Apache 2.0 | 478-landmark face mesh detection from photos |
| [NumPy](https://numpy.org/) | BSD-3-Clause | Numerical arrays |
| [SciPy](https://scipy.org/) | BSD-3-Clause | RBFInterpolator (TPS), signal processing |
| [scikit-image](https://scikit-image.org/) | BSD-3-Clause | Image processing utilities |
| [pyrender](https://github.com/mmatl/pyrender) | MIT | OffscreenRenderer for 3D mesh rasterisation |
| [trimesh](https://trimesh.org/) | MIT | Mesh I/O + Trimesh wrappers |
| [Pillow (PIL)](https://python-pillow.org/) | HPND | Image I/O |
| [OpenCV](https://opencv.org/) | Apache 2.0 (4.x) | Image transforms, warping |
| [soundfile](https://github.com/bastibe/python-soundfile) | BSD-3-Clause | Audio I/O |
| [librosa](https://librosa.org/) | ISC | Optional alternate audio→viseme driver |
| [onnxruntime](https://onnxruntime.ai/) | MIT | ONNX model inference (runtime path) |
| [matplotlib](https://matplotlib.org/) | PSF-based, BSD-compatible | `matplotlib.path.Path` for polygon checks |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | BSD-2-Clause + bundled ffmpeg LGPL | Video encoding |
| [igl (libigl-python-bindings)](https://github.com/libigl/libigl-python-bindings) | MPL 2.0 | Mesh cut operations |
| [VTK](https://vtk.org/) | BSD-3-Clause | Polygon triangulation, clip operations |

## Build-time dependencies (.build-venv, model export only)

| Package | License | Purpose |
|---------|---------|---------|
| [PyTorch](https://pytorch.org/) | BSD-3-Clause | ONNX export of HuggingFace models |
| [HuggingFace Transformers](https://github.com/huggingface/transformers) | Apache 2.0 | Model architecture definitions |
| [HuggingFace Optimum](https://github.com/huggingface/optimum) | Apache 2.0 | `main_export` ONNX conversion |

---

## Pretrained models

| Model | Source | License | Notes |
|-------|--------|---------|-------|
| **MobileSAM** (encoder + decoder ONNX) | [ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM) | Apache 2.0 | Per-tooth mask refinement, optional |
| **wav2vec2-xls-r-300m-phoneme** | [vitouphy/wav2vec2-xls-r-300m-phoneme](https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-phoneme) on HF | Apache 2.0 | Multilingual phoneme classifier for the audio→viseme driver. ONNX-exported via `talking_head/scripts/export_wav2vec2_phoneme.py` |
| **teeth.onnx** (optional, DSD smile-replace feature only) | YOLOv5-seg architecture, trained with [MMYOLO](https://github.com/open-mmlab/mmyolo) on dental intraoral data | Apache 2.0 | Used only if the optional smile-replace feature is enabled. Trained using MMYOLO (OpenMMLab's clean-room Apache 2.0 reimplementation of YOLOv5 architecture), NOT Ultralytics. Weights are independent of Ultralytics' codebase. |

---

## Architecture references (academic, not licensable)

The talking-head pipeline implements ideas from the following academic
papers; the architecture descriptions are public knowledge, not subject to
license terms. Implementations in this repository are independent.

- Thin-plate-spline interpolation: Bookstein, F. L. (1989).
- YOLOv5-seg architecture (referenced via MMYOLO reimplementation): Jocher et al.
- MediaPipe FaceMesh: Kartynnik et al. (2019), Google.
- Wav2Vec2 architecture: Baevski et al. (2020), Meta AI.
- MobileSAM: Zhang et al. (2023).

---

## Optional / disabled-by-default dependencies

The repository contains references to the following models, which are NOT
required for the core talking-head pipeline. If unused, no license obligation
applies.

- `dsd_smile_replace.py` and `yolo_seg.py` together use the MMYOLO-trained
  teeth detector for the optional DSD smile-replacement feature. Disable with
  `--no-dsd-helper` in `99_build_prayer_video.py`.
