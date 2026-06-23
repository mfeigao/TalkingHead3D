"""Load + validate Track 2 face-recon + DSD artifacts from disk.

Entry point for the Python-side morph-rig pipeline. Reads the PLY meshes
written by the JS harness, the slim bundle JSON (with the 468 shared-
correspondence landmarks per photo + per-photo meta), and the DSD tooth-
detection JSONs. Reports what's present and what's missing.

Inputs (default location: D:/PIEDEV/MarketingVideoMaker/InputPicturesForPrototype/):
  - mesh_{role}_*.ply  : 5 PLY files (one per role) with per-vertex RGB
  - morph_meshes.json  : slim bundle (landmarks + per-photo meta + PLY filenames)
  - teeth_{role}_*.json : DSD tooth detection per photo (lips_parted, mouth_open)

This is a validation script — run it once after the JS harness completes
to confirm all downstream inputs are usable before building the rig.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData

# Windows console default is CP1252 which chokes on a few unicode glyphs
# we use in the report — match Track 1 scripts.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "InputPicturesForPrototype"

# Photo roles. Order matters for some downstream pipelines (the morph rig
# uses index 0 = neutral as the base).
ROLES = ["neutral", "lips_parted", "mouth_open", "eye_open", "eye_closed"]


# ── data shapes ───────────────────────────────────────────────────────────
@dataclass
class ReconMesh:
    role: str
    ply_path: Path
    num_points: int
    num_cells: int
    points: np.ndarray         # (N, 3) float32 — mesh-space mm
    triangles: np.ndarray      # (M, 3) int32
    colors: np.ndarray | None  # (N, 3) uint8 — per-vertex RGB sampled from photo
    normals: np.ndarray | None # (N, 3) float32
    tcoords: np.ndarray | None # (N, 2) float32 — original photo UV


@dataclass
class BundlePhoto:
    role: str
    filename: str
    ply_filename: str
    num_points: int
    num_cells: int
    landmarks_3d: np.ndarray | None  # (468, 3) float32 in mesh-space mm
    image_w: int
    image_h: int
    scale_pix_to_mm: float
    cx: float
    cy: float
    key_landmarks_3d: np.ndarray | None  # (4, 3) — left eye, right eye, nose tip, mouth centre


@dataclass
class ToothDetection:
    role: str
    json_path: Path
    filename: str
    image_w: int
    image_h: int
    teeth: list  # raw per-tooth dicts from the harness (label, box, polygon, mask, ...)


# ── PLY ────────────────────────────────────────────────────────────────────
def _role_from_ply_name(stem: str) -> str:
    """Filename convention:
        `mesh_<role>_<photo_basename>.ply`  (face-only mode)
        `head_<role>_<photo_basename>.ply`  (head mode — depth-based)
    Role can be one of ROLES; the rest is freeform photo filename."""
    for prefix in ("head_", "mesh_"):
        if stem.startswith(prefix):
            rest = stem[len(prefix):]
            for r in ROLES:
                if rest.startswith(r + "_") or rest == r:
                    return r
    return "unknown"


def load_ply(path: Path) -> ReconMesh:
    """Read one PLY file and return a ReconMesh. Handles ASCII + binary PLY;
    optional per-vertex normals / colors / UVs are picked up if present."""
    pd = PlyData.read(str(path))
    v = pd["vertex"].data
    names = v.dtype.names

    points = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)

    normals = None
    if {"nx", "ny", "nz"}.issubset(names):
        normals = np.column_stack([v["nx"], v["ny"], v["nz"]]).astype(np.float32)

    colors = None
    if {"red", "green", "blue"}.issubset(names):
        colors = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.uint8)

    tcoords = None
    if {"u", "v"}.issubset(names):
        tcoords = np.column_stack([v["u"], v["v"]]).astype(np.float32)

    # Faces: plyfile returns a struct-array where each row's `vertex_indices`
    # is itself a numpy array. Stack into an (M, 3) Int32 array; assume all
    # faces are triangles (the JS PLY writer enforces this — non-triangles
    # are filtered before serialisation).
    faces = pd["face"].data["vertex_indices"]
    triangles = np.array([list(f) for f in faces], dtype=np.int32)

    return ReconMesh(
        role=_role_from_ply_name(path.stem),
        ply_path=path,
        num_points=int(points.shape[0]),
        num_cells=int(triangles.shape[0]),
        points=points,
        triangles=triangles,
        colors=colors,
        normals=normals,
        tcoords=tcoords,
    )


# ── bundle JSON ────────────────────────────────────────────────────────────
def load_bundle(path: Path) -> dict[str, BundlePhoto]:
    """Returns role -> BundlePhoto. The bundle is "slim" — full mesh data
    lives in the PLYs; this carries 468 landmarks per photo + per-photo meta."""
    data = json.loads(path.read_text("utf-8"))
    out: dict[str, BundlePhoto] = {}
    for p in data.get("photos", []):
        meta = p.get("meta", {})
        # tpsLandmarks3D from the harness is an array of [x,y,z] triplets.
        tps_raw = meta.get("tpsLandmarks3D")
        landmarks = np.array(tps_raw, dtype=np.float32) if tps_raw else None
        if landmarks is not None and landmarks.ndim == 2 and landmarks.shape[1] != 3:
            landmarks = landmarks.reshape(-1, 3)
        key_raw = meta.get("keyLandmarks3D")
        key_lm = np.array(key_raw, dtype=np.float32) if key_raw else None
        out[p["role"]] = BundlePhoto(
            role=p["role"],
            filename=p["filename"],
            ply_filename=p.get("ply_filename", ""),
            num_points=p.get("numPoints", 0),
            num_cells=p.get("numCells", 0),
            landmarks_3d=landmarks,
            image_w=meta.get("imageW", 0),
            image_h=meta.get("imageH", 0),
            scale_pix_to_mm=float(meta.get("scalePixToMm", 1.0)),
            cx=float(meta.get("cx", 0.0)),
            cy=float(meta.get("cy", 0.0)),
            key_landmarks_3d=key_lm,
        )
    return out


# ── DSD tooth-detection JSON ───────────────────────────────────────────────
def _role_from_dsd_name(name: str) -> str:
    for r in ROLES:
        if r in name:
            return r
    return "unknown"


def load_dsd(path: Path) -> ToothDetection:
    data = json.loads(path.read_text("utf-8"))
    return ToothDetection(
        role=_role_from_dsd_name(path.name),
        json_path=path,
        filename=data.get("filename", ""),
        image_w=int(data.get("imageW", 0)),
        image_h=int(data.get("imageH", 0)),
        teeth=data.get("teeth", []),
    )


# ── report ────────────────────────────────────────────────────────────────
def discover_ply_files(input_dir: Path) -> tuple[list[Path], str]:
    """Return (sorted PLY paths, mode) where mode is 'head' or 'face'.

    Prefer head_*.ply (depth-based, includes hair/neck/body) when present;
    fall back to mesh_*.ply (face-only) if no head files exist. We don't
    mix the two modes — their coordinate systems and mesh topologies
    differ, so the morph rig must operate on one consistent set.
    """
    heads = sorted(input_dir.glob("head_*.ply"))
    if heads:
        return heads, "head"
    return sorted(input_dir.glob("mesh_*.ply")), "face"


def discover_bundle_path(input_dir: Path, mode: str) -> Path:
    """Pick the bundle JSON matching the PLY mode."""
    if mode == "head":
        return input_dir / "head_meshes.json"
    return input_dir / "morph_meshes.json"


def main() -> int:
    print("=== Track 2 artifact loader ===")
    print(f"Input dir: {INPUT_DIR}")
    if not INPUT_DIR.exists():
        print(f"[err] missing input directory")
        return 1

    # PLYs — prefer head mode (with hair/neck/body) when present.
    plys, mode = discover_ply_files(INPUT_DIR)
    print(f"\n--- PLY meshes ({len(plys)}, mode={mode}) ---")
    meshes: dict[str, ReconMesh] = {}
    for ply in plys:
        try:
            m = load_ply(ply)
            meshes[m.role] = m
            colour = "yes" if m.colors is not None else "no"
            uv = "yes" if m.tcoords is not None else "no"
            nrm = "yes" if m.normals is not None else "no"
            print(
                f"  [ok] {ply.name}: role={m.role}, verts={m.num_points}, "
                f"tris={m.num_cells}, colors={colour}, uvs={uv}, normals={nrm}"
            )
        except Exception as e:
            print(f"  [err] {ply.name}: {e}")

    missing_roles = [r for r in ROLES if r not in meshes]
    if missing_roles:
        print(f"  WARN: missing PLY roles: {missing_roles}")

    # Bundle (matches the PLY mode picked above)
    bundle_path = discover_bundle_path(INPUT_DIR, mode)
    print(f"\n--- Bundle JSON ({bundle_path.name}) ---")
    bundle: dict[str, BundlePhoto] = {}
    if bundle_path.exists():
        try:
            bundle = load_bundle(bundle_path)
            print(f"  [ok] {bundle_path.name}: {len(bundle)} photo entries")
            for role, bp in bundle.items():
                lm_desc = (
                    f"{bp.landmarks_3d.shape}" if bp.landmarks_3d is not None else "MISSING"
                )
                print(
                    f"    role={role}: landmarks={lm_desc}, scale={bp.scale_pix_to_mm:.4f}, "
                    f"image={bp.image_w}x{bp.image_h}, ply={bp.ply_filename}"
                )
        except Exception as e:
            print(f"  [err] {bundle_path.name}: {e}")
    else:
        print(f"  [MISSING] {bundle_path.name}")
        print(
            "  >> In the JS harness page, click the\n"
            "       '[download] ALL meshes (morph source bundle)' link\n"
            f"     and save to {INPUT_DIR}/"
        )

    # DSD tooth-detection JSONs
    dsd_jsons = sorted(INPUT_DIR.glob("teeth_*.json"))
    print(f"\n--- DSD tooth detections ({len(dsd_jsons)}) ---")
    dsd: dict[str, ToothDetection] = {}
    for j in dsd_jsons:
        try:
            d = load_dsd(j)
            dsd[d.role] = d
            print(
                f"  [ok] {j.name}: role={d.role}, teeth={len(d.teeth)}, "
                f"image={d.image_w}x{d.image_h}"
            )
        except Exception as e:
            print(f"  [err] {j.name}: {e}")

    missing_dsd_roles = [r for r in ["lips_parted", "mouth_open"] if r not in dsd]
    if missing_dsd_roles:
        print(f"  [MISSING] DSD roles: {missing_dsd_roles}")
        print(
            "  >> In the JS harness page, click the\n"
            "       '[download] tooth detections for ...' link(s)\n"
            f"     and save to {INPUT_DIR}/"
        )

    # Summary
    print("\n=== Summary ===")
    ok_plys = len(meshes) == len(ROLES)
    # Landmarks: 468 (face-only) or 478 (head, with iris) are both valid.
    # The morph rig truncates to the first 468 either way.
    ok_bundle = len(bundle) == len(ROLES) and all(
        bp.landmarks_3d is not None
        and bp.landmarks_3d.ndim == 2
        and bp.landmarks_3d.shape[0] >= 468
        and bp.landmarks_3d.shape[1] == 3
        for bp in bundle.values()
    )
    ok_dsd = all(r in dsd for r in ["lips_parted", "mouth_open"])
    print(f"  PLYs ({len(ROLES)} expected): {'OK' if ok_plys else 'INCOMPLETE'}")
    print(f"  Bundle landmarks:            {'OK' if ok_bundle else 'INCOMPLETE'}")
    print(f"  DSD tooth detections:        {'OK' if ok_dsd else 'INCOMPLETE'}")
    print(
        "\n"
        "Ready for downstream scripts:" + ("" if (ok_plys and ok_bundle) else " NOT YET")
    )
    if not (ok_plys and ok_bundle and ok_dsd):
        print("  Address the [MISSING] / WARN items above first.")

    return 0 if (ok_plys and ok_bundle and ok_dsd) else 2


if __name__ == "__main__":
    sys.exit(main())
