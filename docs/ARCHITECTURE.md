# Architecture

The high-level pipeline:

```
   Reference photos ──► MediaPipe landmarks (per photo)
                                │
                                ▼
                       Procrustes alignment + IOD normalization
                                │
                                ▼
                    3-round Thin-Plate-Spline (TPS) solve
                                │
                                ▼
                        rig.npz  ← per-morph 3D displacement fields
                                │
                                │
                      audio.wav ──► wav2vec2 phoneme classifier
                                       │
                                       ▼
                            viseme_frames.json (per-frame lp, mo weights)
                                │      │
                                ▼      ▼
                       pyrender: deform neutral mesh per frame
                                │
                                ▼
                            frames/*.png
                                │
                          + audio.wav
                                │
                                ▼  (ffmpeg)
                            output.mp4
```

## The 3D rig (`12_morph_rig.py`)

### Inputs

- A neutral mesh derived from the neutral photo (vertices, triangles, per-vertex colors + normals + UV)
- MediaPipe landmarks for each photo role (`neutral`, `lips_parted`, `mouth_open`, `eye_closed`, `eye_open`)

### Outputs (`rig.npz`)

- `base_points` — neutral mesh vertices (N × 3)
- `base_triangles` — triangle indices (M × 3)
- `base_colors`, `base_normals`, `base_tcoords` — per-vertex attributes
- `disp_lip_parted` — per-vertex 3D displacement to morph neutral → lips-parted (N × 3)
- `disp_mouth_open` — same, for mouth-open
- `disp_eye_closed` — same, for eye-closed (blink)
- `disp_brow_raise` — synthetic morph (no source photo)
- `disp_jaw_drop` — synthetic morph for audio-driven jaw movement
- Plus metadata (chin landmark, head weight, neck anchors, lip closure correction, etc.)

### TPS solve details

Each photo morph is computed via 3 rounds of TPS interpolation:

- **Round 1 (upper-lip side)** — solves the displacement field for landmarks NOT in the lower-inner-lip set. Used for the upper-region mesh vertices after the lip cut.
- **Round 2 (lower-lip side)** — solves for landmarks NOT in the upper-inner-lip set. Used for the lower-region mesh vertices.
- **Round 3 (rest)** — solves for landmarks NOT in any inner-lip set. Used for non-lip mesh vertices.

The 3-round split + topology-based composition prevents the lips from interpolating across the lip seam (which would smooth them together).

### Lip cut (cut_lip_hole)

To allow the upper and lower lips to morph independently, the mesh is cut along the inner-lip line using libigl's `cut_mesh` (clean topological cut, no triangle deletion). This produces an upper region and lower region that share no vertices along the cut, so TPS morphs on one side don't bleed into the other.

### jaw_drop morph (synthetic, audio-driven)

Unlike the photo-based morphs, `disp_jaw_drop` is generated procedurally:
- The lower-mandible silhouette + lower-lip landmarks are designated as "blue" anchors (JAW_BLUE_IDS)
- A cosine curve maps lip X position to drop amount (0 at lip corners, max at lip center)
- The TPS sources are computed in the post-lip-morph reference frame (= "morphed sources") so the displacement is applied at the right place
- Target Y is clamped so the jaw drop never pulls verts upward
- See `12_morph_rig.py` lines ~2370-2600 for the details

### Leveling (`level_rig_inplace` in `13_render_frames.py`)

After loading the rig, the head is rotated to upright (forehead-chin axis aligned to screen vertical). The rotation also applies to the displacement fields (including jaw_drop) so they remain consistent with the leveled mesh.

## Audio → viseme drivers

### wav2vec2 phoneme classifier (`11_audio_viseme_wav2vec.py`, recommended)

- ONNX-exported from `vitouphy/wav2vec2-xls-r-300m-phoneme` (~1.2 GB)
- Multilingual audio backbone (53 languages); English ARPABET phoneme output head
- Audio → 50 fps phoneme logits → softmax → strip CTC blanks + renormalise → dot product with per-phoneme (lp, mo) weight table
- Outputs per-frame `(lip_parted, mouth_open)` weights, smoothed with Gaussian σ=0.9

### librosa amplitude driver (`11_audio_viseme.py`, legacy)

- RMS + spectral centroid heuristic
- No model required, instant
- Less phoneme-correct but simpler

Both produce `viseme_frames.json` with the same schema.

## Rendering (`13_render_frames.py`, `13_render_frames_parallel.py`)

Per-frame, in order:

1. Read `(lp, mo)` weights from `viseme_frames.json` at the frame index
2. Calibrate to per-rig scales (`lp_scale`, `mo_scale` from `morph_calibration.py`)
3. Compute eye blink, brow raise, head motion from procedural schedules
4. Deform the neutral mesh: `verts = base + lp_w · disp_lp + mo_w · disp_mo + bl_w · disp_eye + br_w · disp_brow + audio_mo · disp_jaw_drop`
5. Apply rigid lower-teeth drop (`teeth_drop = JAW_DROP_MM · audio_mo`)
6. Apply head pose rotation (yaw/pitch/roll from procedural schedule)
7. Render via pyrender at the target resolution
8. Save as PNG frame

The parallel renderer runs 6 workers by default; each worker loads the rig once and renders frames concurrently.

## Composition (`14_compose_video.py`)

Frame PNGs + audio WAV → MP4 via `imageio-ffmpeg`. ffmpeg uses `-shortest` so the video is clamped to the shorter of frames vs audio.

## Optional: DSD smile-replacement (`dsd_smile_replace.py` + `yolo_seg.py` + `15_build_mouth_meshes.py`)

If a clinical retracted-teeth photo (`DSDHelper.jpg`) is present in the input directory:

1. YOLOv5-seg (MMYOLO-trained; see THIRD_PARTY_NOTICES) detects teeth bbox in both photos
2. Uniform-scale affine warp aligns helper teeth to source teeth
3. Composite: warp valid pixels overlay source, source preserved elsewhere
4. Mouth-mesh build uses the warped composite as the lips_parted teeth source

Disable with `--no-dsd-helper` in `99_build_prayer_video.py`.
