# Examples

Sample data is **not bundled** in this OSS release for personal-privacy reasons (the development subject's photos cannot be redistributed). To use the pipeline, you'll need to provide your own materials:

## What you need

### 1. Reference photos of a subject

5 photos in one directory:

```
my_subject/
├── neutral.jpg              # mouth closed, neutral
├── mouth_showing_teeth.jpg  # lips parted, teeth visible
├── mouth_wideopen.jpg       # mouth wide open
├── eye_close.jpg            # eyes closed
└── eye_open.jpg             # eyes wide open
```

See [`docs/USAGE.md`](../docs/USAGE.md) for the capture protocol.

### 2. A landmark bundle (`head_meshes.json`)

This file in the same directory describes MediaPipe landmarks per photo.

> **Note**: The preprocessing pipeline that generates `head_meshes.json` from raw photos is not yet included in this OSS release (it lives in a separate internal tool). For v0.1.0 you'll need to generate it via MediaPipe directly, or wait for v0.2 which will include a `preprocess_photos.py` helper.

### 3. An audio file

Any common format (`.wav`, `.mp3`, `.m4a`, etc.); the pipeline converts to 16 kHz mono internally.

## Suggested public-domain sources for testing

- **Face photos**: [CelebA-HQ](https://github.com/tkarras/progressive_growing_of_gans) (research only); [FFHQ](https://github.com/NVlabs/ffhq-dataset) (Creative Commons subjects); [Generated.photos](https://generated.photos/) (synthetic CC0 faces, AI-generated)
- **Audio**: [LibriSpeech](https://www.openslr.org/12) (CC-BY 4.0); [LJ Speech](https://keithito.com/LJ-Speech-Dataset/) (Public Domain); short clips from [Internet Archive](https://archive.org/) public domain spoken-word collections

## After running the pipeline

Output lands in `output/` (gitignored). Inspect the rendered `.mp4`, the per-frame PNGs in `output/track2/frames/`, and the viseme weights in `output/track2/viseme_frames.json`.

## Bundling sample data

If you want to contribute sample data for the OSS release, please ensure the photos and audio are licensed CC0 or equivalent. Open an issue first to discuss.
