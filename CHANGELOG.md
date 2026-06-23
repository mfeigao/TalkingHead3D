# Changelog

All notable changes to TalkingHead3D, organized by milestone version. Earlier
versions ran in a private research repo; the OSS release starts at the most
recent milestone (v198).

## v0.1.0 — OSS Initial Release (2026-06-22)

First public release. Pre-release quality:
- 3D talking-head pipeline from 4-5 reference photos
- wav2vec2 + librosa audio→viseme drivers
- Apache 2.0 license; MMYOLO-trained teeth detector (no Ultralytics/AGPL dependency)
- Documentation: README + ARCHITECTURE + INSTALL + USAGE
- Sample data placeholders in `examples/`

Tracks all milestones from v179 → v198 of the research codebase.

---

## Pre-OSS milestones (research repo, for context)

### v198 — wav2vec2 viseme driver tuned (2026-06-22)
- Replaced librosa RMS+centroid driver with multilingual wav2vec2 phoneme classifier
- ONNX-exported `vitouphy/wav2vec2-xls-r-300m-phoneme` (~1.2 GB)
- Phoneme→viseme lookup table for English ARPABET phonemes (multilingual via XLS-R backbone)
- Amplitude boost (`--lp-boost 2.5`, `--mo-boost 5.0`) calibrates to librosa-equivalent magnitudes
- Bidirectional Gaussian smoothing (σ=0.9, ~36 ms FWHM) suppresses CTC blank/phoneme alternation jitter
- Same `viseme_frames.json` schema as librosa driver — interchangeable

### v191 — Morphed-source jaw_drop + delta clamping (2026-06-22)
- jaw_drop TPS now operates in the post-lip-morph reference frame
- Sources = scaled morphed landmarks (lp_scale × lp_delta + mo_scale × mo_gate × mo_delta)
- Query points = scaled morphed mesh
- Lip cosine on JAW_BLUE_IDS (incl. 4 added inner-lip landmarks 95/402/318/324)
- Path-classifier extending cosine to ~41 chin-tissue landmarks
- Target Y clamped to prevent upward jaw_drop motion (eliminates triangular upward stretches at lip corners)
- disp_jaw_drop added to level_rig_inplace's rotation loop (was missing — caused tilted-photo jaw direction artifacts)
- Lower teeth follow jaw 1:1; LIP_SAT_MM = 12.5 mm render-time saturation cap
- DSD smile-replace promoted to first-class pipeline stage (auto-runs if DSDHelper photo present, --no-dsd-helper to disable)

### v184 — DSD smile-replacement pipeline (2026-06-22)
- Promoted from one-off script to a proper pipeline stage
- `dsd_smile_replace.py` parameterized (no in-place overwrite)
- Auto-runs when DSDHelper.jpg is present in input directory
- `15_build_mouth_meshes.py` accepts `--teeth-photo-override <path>`

### v183 — Initial v179 milestone polish
- Lower teeth follow jaw 1:1 (lip-drop cap removed)
- `JAW_BLUE_FRAC` 0.25 → 1.0 (lip drops 1:1 with chin in central column)
- `LIP_SAT_MM = 12.5` render-time saturation cap

### v179 — Committed milestone (= start of OSS history)
- DSD per-tooth pipeline with YOLOv5-seg (MMYOLO-trained) + MobileSAM refinement
- 3-round TPS topology composition for lip cut
- Procedural eye blink, head motion, gaze, body burst schedules
- 8 mm jaw drop amplitude

---

The full version-by-version progression lives in commit messages; this changelog
covers only the user-visible architecture milestones.
