"""Build the Track 2 morph rig from the per-photo landmarks.

The morph rig consists of:
  - The BASE mesh (= neutral photo's PLY): vertices + triangles + per-vertex
    RGB + UVs + normals. ~461k verts, ~922k tris.
  - One PRECOMPUTED DISPLACEMENT FIELD per morph direction, sampled at every
    base-mesh vertex. Computed once via TPS interpolation from the 468
    shared-correspondence MediaPipe landmarks.

Morph directions (additive deltas from neutral):
  - lip_parted  : neutral → lips_parted
  - mouth_open  : neutral → mouth_open
  - eye_closed  : neutral → eye_closed   (blink)

At render time, each frame's deformed vertices are a weighted SUM:
  deformed[i] = base[i]
              + lp_w  * disp_lip_parted[i]
              + mo_w  * disp_mouth_open[i]
              + bl_w  * disp_eye_closed[i]

This is correct because TPS interpolation is LINEAR in the displacement
values at the control points — solving TPS once per direction and then
linearly combining the results is mathematically equivalent to solving
TPS per frame with summed displacements at the landmarks. Much faster.

Inputs:
  InputPicturesForPrototype/morph_meshes.json     (landmarks per photo)
  InputPicturesForPrototype/mesh_neutral_*.ply    (base mesh)

Output:
  prototype/output/track2/morph_rig.npz
    keys:
      base_points       (N, 3) float32  — neutral mesh vertices
      base_triangles    (M, 3) int32
      base_colors       (N, 3) uint8
      base_normals      (N, 3) float32  or absent
      base_tcoords      (N, 2) float32  or absent
      disp_lip_parted   (N, 3) float32  — per-vertex displacement at full weight
      disp_mouth_open   (N, 3) float32
      disp_eye_closed   (N, 3) float32
      role_filenames    json metadata
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "InputPicturesForPrototype"
OUT_DIR = ROOT / "prototype" / "output" / "track2"
OUT_PATH = OUT_DIR / "morph_rig.npz"

# Roles whose landmarks define the morph deltas relative to neutral.
MORPH_ROLES = ["lips_parted", "mouth_open", "eye_closed"]

# Synthetic brow-raise morph. Has no source photo — built analytically by
# moving brow landmarks UP, with everything else anchored at zero. Drives
# the rest of the brow + forehead skin naturally via TPS (smooth gradient
# from brow=+3 mm to FACE_OVAL=0). Decoupled from blinks entirely.
#
# An earlier version explicitly added "forehead lift" landmarks to also
# move +1.5 mm Y. That created a center-vs-edge gradient (center lifted,
# FACE_OVAL perimeter anchored) which produced a dome-like up/down
# strangeness in the upper forehead. Dropping forehead landmarks
# entirely lets the TPS find the natural falloff from brow to perimeter.
BROW_LANDMARK_IDS = [
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,           # right brow
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,   # left brow
]
BROW_RAISE_BROW_DY_MM = 3.0


# ── load 10_load_artifacts as a module (numeric prefix blocks normal import) ─
def _import_loader_module():
    """Loads 10_load_artifacts.py as a module — the numeric prefix blocks
    a plain `import` so we use importlib. The module must be registered in
    sys.modules BEFORE exec_module() because @dataclass introspects
    sys.modules[cls.__module__] at decorator time."""
    name = "track2_loader"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parent / "10_load_artifacts.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


UPPER_INNER_LIP_IDS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER_INNER_LIP_IDS = [324, 318, 402, 317, 14, 87, 178, 88, 95]

# MediaPipe outer-lip loop, split upper / lower. These need the same
# upper/lower split as inner-lip in the three-round TPS or the outer lip
# rim doesn't morph (upper-outer landmarks have +Y deltas, lower-outer
# have -Y deltas — mixing them in a single round causes cross-cancellation
# at the lip outer rim, same problem as inner-lip but at a larger radius).
UPPER_OUTER_LIP_IDS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
LOWER_OUTER_LIP_IDS = [375, 321, 405, 314, 17, 84, 181, 91, 146]


def _stack_extras(
    boundary_pos: np.ndarray | None,
    boundary_delta: np.ndarray | None,
    glasses_pos: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Combine boundary-vert TPS extras (with their deltas) and glasses-
    frame anchors (with zero deltas) into a single (positions, deltas)
    pair suitable for the `extra_sources`/`extra_deltas` args of
    `_fit_tps_displacement`. Returns (None, None) if both inputs are None."""
    if glasses_pos is None:
        return boundary_pos, boundary_delta
    glasses_delta = np.zeros_like(glasses_pos)
    if boundary_pos is None:
        return glasses_pos, glasses_delta
    return (
        np.vstack([boundary_pos, glasses_pos]),
        np.vstack([boundary_delta, glasses_delta]),
    )


def cut_lip_hole_vtk(
    base_points: np.ndarray,
    base_triangles: np.ndarray,
    landmarks: np.ndarray,
    base_colors: np.ndarray | None = None,
    base_normals: np.ndarray | None = None,
) -> tuple:
    """Cut the lip hole using VTK's vtkClipPolyData with a 2D polygon
    selection loop. The polygon is built from the inner-lip landmarks
    (with separation if neutral lips are closed). VTK clips the face
    mesh against the polygon (effectively a vertical prism in Z),
    creating new boundary vertices EXACTLY on the polygon edge and
    automatically interpolating all per-vertex attributes (colors,
    normals, etc.).

    Architecture per user spec 2026-06-19:
      1. Project all 20 inner-lip landmarks to plane Z=100 (only X, Y matter)
      2. Build upper polyline (sorted by X ascending) and lower polyline
         (sorted by X descending), connect into a closed loop
      3. If upper-line Y at any X coincides with lower-line Y (closed
         lips), shift upper +0.05 mm and lower −0.05 mm to keep the
         polygon non-degenerate
      4. Wrap as vtkImplicitSelectionLoop with normal +Z (the implicit
         function defines "inside the 2D loop projected through all Z")
      5. vtkClipPolyData clips the face mesh against this implicit function
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    # 1. Project landmarks to Z=100 plane (only X, Y from the 3D landmarks).
    upper_xy = landmarks[UPPER_INNER_LIP_IDS, :2].astype(np.float64).copy()
    lower_xy = landmarks[LOWER_INNER_LIP_IDS, :2].astype(np.float64).copy()

    # 2. Per-point separation to avoid polygon self-intersection AT THE
    # CORNERS where upper and lower X ranges differ (e.g., upper X range
    # is wider than lower; an upper landmark at X just past the leftmost
    # lower X clamps lower to its leftmost Y, which may still leave upper
    # BELOW lower at that X).
    # Two passes:
    #   1. For each upper landmark, if it sits on or below the lower line
    #      at its X (with np.interp clamping at the lower line's endpoints),
    #      shift it UP to be MIN_GAP_MM above
    #   2. For each lower landmark, mirror against the (now-updated) upper
    # Global ±0.05 shift was insufficient because the clamping at the X
    # extremes (where one line ends before the other) creates inversions.
    # DIAGNOSTIC: bump MIN_GAP to 2 mm to test whether thinness is what's
    # preventing VTK's vertex-based clipper from removing the interior.
    MIN_GAP_MM = 2.0
    lower_sort = np.argsort(lower_xy[:, 0])
    lower_x_sorted = lower_xy[lower_sort, 0]
    lower_y_sorted = lower_xy[lower_sort, 1]
    for i in range(len(upper_xy)):
        ux = upper_xy[i, 0]
        ly_at_ux = float(np.interp(ux, lower_x_sorted, lower_y_sorted))
        if upper_xy[i, 1] < ly_at_ux + MIN_GAP_MM:
            upper_xy[i, 1] = ly_at_ux + MIN_GAP_MM
    upper_sort = np.argsort(upper_xy[:, 0])
    upper_x_sorted = upper_xy[upper_sort, 0]
    upper_y_sorted = upper_xy[upper_sort, 1]
    for i in range(len(lower_xy)):
        lx = lower_xy[i, 0]
        uy_at_lx = float(np.interp(lx, upper_x_sorted, upper_y_sorted))
        if lower_xy[i, 1] > uy_at_lx - MIN_GAP_MM:
            lower_xy[i, 1] = uy_at_lx - MIN_GAP_MM

    # 3. Build closed polygon: upper sorted left→right, lower sorted right→left.
    upper_sorted = upper_xy[np.argsort(upper_xy[:, 0])]
    lower_sorted = lower_xy[np.argsort(-lower_xy[:, 0])]
    polygon_xy = np.vstack([upper_sorted, lower_sorted])

    # 4. Build an EXPLICIT 3D prism mesh by extruding the polygon along Z.
    # This is your spec: extrude the polygon, use the prism mesh as the
    # cutter. vtkImplicitSelectionLoop with a thin polygon was effectively
    # degenerate (splits at boundary but no removal of "inside"). A real
    # 3D prism via vtkImplicitPolyDataDistance gives proper signed
    # distance with negative-inside / positive-outside.
    polygon_xy = polygon_xy[::-1].copy()   # CCW for consistent winding
    poly_pts = vtk.vtkPoints()
    for x, y in polygon_xy:
        poly_pts.InsertNextPoint(float(x), float(y), -100.0)
    poly_cell = vtk.vtkPolygon()
    poly_cell.GetPointIds().SetNumberOfIds(len(polygon_xy))
    for i in range(len(polygon_xy)):
        poly_cell.GetPointIds().SetId(i, i)
    polys = vtk.vtkCellArray()
    polys.InsertNextCell(poly_cell)
    polygon_pd = vtk.vtkPolyData()
    polygon_pd.SetPoints(poly_pts)
    polygon_pd.SetPolys(polys)
    # Extrude in +Z by 300 mm — prism spans Z=[-100, +200], comfortably
    # enclosing the face mesh (face Z range is ~[-100, +35]).
    extrude = vtk.vtkLinearExtrusionFilter()
    extrude.SetInputData(polygon_pd)
    extrude.SetExtrusionTypeToVectorExtrusion()
    extrude.SetVector(0.0, 0.0, 300.0)
    extrude.CappingOn()
    extrude.Update()
    prism_raw = extrude.GetOutput()
    # Force consistent outward normals — vtkLinearExtrusionFilter doesn't
    # guarantee this, and vtkImplicitPolyDataDistance's sign depends on
    # surface normal direction.
    normals_filter = vtk.vtkPolyDataNormals()
    normals_filter.SetInputData(prism_raw)
    normals_filter.ConsistencyOn()
    normals_filter.AutoOrientNormalsOn()
    normals_filter.SplittingOff()
    normals_filter.Update()
    prism_pd = normals_filter.GetOutput()
    # Convert prism to implicit function for clipping
    loop = vtk.vtkImplicitPolyDataDistance()
    loop.SetInput(prism_pd)

    # 5. Build face polydata.
    face_pts = vtk.vtkPoints()
    face_pts.SetData(numpy_to_vtk(base_points.astype(np.float32), deep=True))
    face_polys = vtk.vtkCellArray()
    n_tri = len(base_triangles)
    cells_flat = np.empty(n_tri * 4, dtype=np.int64)
    cells_flat[0::4] = 3
    cells_flat[1::4] = base_triangles[:, 0]
    cells_flat[2::4] = base_triangles[:, 1]
    cells_flat[3::4] = base_triangles[:, 2]
    face_polys.SetCells(n_tri, numpy_to_vtk(cells_flat, deep=True, array_type=vtk.VTK_ID_TYPE))
    face_polydata = vtk.vtkPolyData()
    face_polydata.SetPoints(face_pts)
    face_polydata.SetPolys(face_polys)

    # Attach colors / normals so VTK interpolates them at the new boundary
    # verts. Use AddArray (NOT SetScalars) for colors — otherwise VTK
    # treats them as the clip scalar and they get clobbered.
    if base_colors is not None:
        c_arr = numpy_to_vtk(base_colors.astype(np.uint8), deep=True)
        c_arr.SetName("Colors")
        face_polydata.GetPointData().AddArray(c_arr)
    if base_normals is not None:
        n_arr = numpy_to_vtk(base_normals.astype(np.float32), deep=True)
        n_arr.SetName("Normals")
        face_polydata.GetPointData().SetNormals(n_arr)

    # Attach a float "OrigID" scalar — original verts get their integer
    # index; new boundary verts created at clip-edge intersections get an
    # INTERPOLATED (fractional) ID. We detect "is this a new boundary vert?"
    # by checking if OrigID has a non-zero fractional part. Robust against
    # VTK's reindexing of the output point array.
    orig_id = np.arange(len(base_points), dtype=np.float64)
    id_arr = numpy_to_vtk(orig_id, deep=True)
    id_arr.SetName("OrigID")
    face_polydata.GetPointData().AddArray(id_arr)

    # Clip. The vtkImplicitSelectionLoop function returns NEGATIVE for
    # points inside the loop, POSITIVE outside. vtkClipPolyData keeps
    # cells where the function is POSITIVE (default, InsideOut off) — so
    # this KEEPS the outside and removes the lip area (inside).
    clipper = vtk.vtkClipPolyData()
    clipper.SetInputData(face_polydata)
    clipper.SetClipFunction(loop)
    clipper.GenerateClipScalarsOff()
    clipper.InsideOutOff()  # default; KEEP outside (positive) → remove inside (negative)
    clipper.Update()
    clipped = clipper.GetOutput()

    # 6. Extract clipped mesh.
    n_v_orig = len(base_points)
    new_points = vtk_to_numpy(clipped.GetPoints().GetData()).astype(np.float32).copy()
    n_v_new = len(new_points)

    cells_array = vtk_to_numpy(clipped.GetPolys().GetData())
    # cells_array layout: [3, i0, i1, i2, 3, i0, i1, i2, ...]
    new_triangles = cells_array.reshape(-1, 4)[:, 1:4].astype(np.int32).copy()
    n_removed = n_tri - len(new_triangles)

    # Extract interpolated colors / normals back.
    new_colors = None
    if base_colors is not None:
        ca = clipped.GetPointData().GetArray("Colors")
        if ca is not None:
            new_colors = vtk_to_numpy(ca).astype(np.uint8).copy()
    new_normals = None
    if base_normals is not None:
        na = clipped.GetPointData().GetNormals()
        if na is not None:
            new_normals = vtk_to_numpy(na).astype(np.float32).copy()

    # 7. Identify boundary verts via OrigID: VTK may reindex / compactify
    # the output points (n_v_new can be less than n_v_orig if unused verts
    # were dropped). Original verts have integer OrigID; new boundary
    # verts (created at line-edge intersections) have INTERPOLATED OrigID
    # with a fractional component.
    id_array = clipped.GetPointData().GetArray("OrigID")
    new_ids = vtk_to_numpy(id_array).astype(np.float64)
    is_new = np.abs(new_ids - np.round(new_ids)) > 1e-3
    boundary_idx = np.where(is_new)[0].astype(np.int32)
    if len(boundary_idx) > 0:
        midline_y = float((upper_xy[:, 1].mean() + lower_xy[:, 1].mean()) / 2.0)
        bv_pos = new_points[boundary_idx]
        upper_bv_arr = boundary_idx[bv_pos[:, 1] > midline_y]
        lower_bv_arr = boundary_idx[bv_pos[:, 1] <= midline_y]
    else:
        upper_bv_arr = np.array([], dtype=np.int32)
        lower_bv_arr = np.array([], dtype=np.int32)

    return (new_points, new_triangles, upper_bv_arr, lower_bv_arr,
            new_colors, new_normals, n_removed)


def cut_lip_hole(
    base_points: np.ndarray,
    base_triangles: np.ndarray,
    landmarks: np.ndarray,
    base_colors: np.ndarray | None = None,
    base_normals: np.ndarray | None = None,
) -> tuple:
    """Delete-only lip cut (handles bridging cleanly).

      1. Geodesic upper / lower paths via Dijkstra. Share endpoints at
         the lip corners.
      2. DELETE every triangle that contains ANY path vert. The hole
         spans the 1-ring of each path vert, removing both the strip
         AND any triangle that bridges via a path vert at the rim.
      3. Boundary verts: mesh verts that survive (in kept triangles)
         and were also in some deleted triangle — the hole rim.
         Excludes path verts themselves (they're orphaned by step 2).
      4. Classify boundary verts as upper or lower by Y vs per-X
         landmark midline.
      5. Keep largest connected component.

    Returns:
      new_points (== base_points, no duplication), new_triangles,
      upper_bv, lower_bv, new_colors, new_normals, n_removed.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    n_orig = len(base_points)
    base_pts_64 = base_points.astype(np.float64)

    # ============================================================
    # 1. BUILD THE TWO INNER-LIP LINES with merged endpoints.
    # ============================================================
    upper_lm = landmarks[UPPER_INNER_LIP_IDS, :3].astype(np.float64)
    lower_lm = landmarks[LOWER_INNER_LIP_IDS, :3].astype(np.float64)
    upper_lm_sorted = upper_lm[np.argsort(upper_lm[:, 0])]
    lower_lm_sorted_interior = lower_lm[np.argsort(lower_lm[:, 0])]
    # Lower inner-lip is SHORTER than upper (no corner landmarks). To
    # close the loop, stretch the lower line at each end via several
    # linearly-interpolated intermediate points between the upper-lip
    # corner (78 / 308) and the first / last actual lower landmark.
    # A single endpoint jump (just the corner) creates a long chord
    # that the geodesic can short-cut across the lip area.
    LEFT_CORNER_ID = 78
    RIGHT_CORNER_ID = 308
    left_corner = landmarks[LEFT_CORNER_ID, :3].astype(np.float64)
    right_corner = landmarks[RIGHT_CORNER_ID, :3].astype(np.float64)

    def _linear_stretch(corner_xyz, first_lm_xyz, n_segments=6):
        # Return n_segments-1 intermediate points between the corner
        # and the first lower landmark (exclusive of both endpoints).
        if n_segments <= 1:
            return np.empty((0, 3), dtype=np.float64)
        ts = np.linspace(0.0, 1.0, n_segments + 1)[1:-1]
        return corner_xyz[None, :] + ts[:, None] * (
            first_lm_xyz - corner_xyz
        )[None, :]

    left_stretch = _linear_stretch(left_corner, lower_lm_sorted_interior[0])
    right_stretch = _linear_stretch(
        right_corner, lower_lm_sorted_interior[-1]
    )
    # right_stretch goes from right corner toward last lower landmark.
    # Reverse so the full lower_with_corners array stays in L→R X order.
    right_stretch_rev = right_stretch[::-1]
    lower_with_corners = np.vstack([
        left_corner[None, :],
        left_stretch,
        lower_lm_sorted_interior,
        right_stretch_rev,
        right_corner[None, :],
    ])

    # Smooth each polyline (cubic spline through landmarks, parametrised
    # by arc length) and densely resample BEFORE snapping. The raw
    # mediapipe inner-lip lines have only ~11 / ~9 sparse landmarks,
    # which when snapped directly to nearest mesh verts produce zigzag
    # paths that Dijkstra then threads through — creating mixed-fan
    # triangles at every Y-zigzag. A smooth pre-snap polyline keeps
    # the snap targets close to a continuous curve, so the final geodesic
    # path zigzags far less.
    from scipy.interpolate import CubicSpline as _CubicSpline
    N_RESAMPLE = 40

    def _smooth_resample(polyline: np.ndarray, n_out: int) -> np.ndarray:
        # Arc-length-parametrised cubic-spline resample. Endpoints
        # preserved exactly; interior smoothed and uniformly resampled.
        seg = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
        t = np.concatenate([[0.0], np.cumsum(seg)])
        if t[-1] < 1e-9:
            return polyline.copy()
        cs = _CubicSpline(t, polyline, bc_type="natural")
        t_new = np.linspace(0.0, t[-1], n_out)
        return cs(t_new)

    upper_smooth = _smooth_resample(upper_lm_sorted, N_RESAMPLE)
    lower_smooth = _smooth_resample(lower_with_corners, N_RESAMPLE)

    # Independent snap of the dense smoothed polylines. Most consecutive
    # resampled points snap to the same mesh vert (since they're closer
    # together than the mesh resolution); we dedup adjacent duplicates
    # so Dijkstra steps between distinct verts only.
    tree = cKDTree(base_pts_64)
    _, upper_nn = tree.query(upper_smooth)
    _, lower_nn = tree.query(lower_smooth)

    def _dedup_adjacent(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return arr
        keep = np.ones(len(arr), dtype=bool)
        keep[1:] = arr[1:] != arr[:-1]
        return arr[keep]

    upper_landmark_verts = _dedup_adjacent(upper_nn.astype(np.int64))
    lower_landmark_verts = _dedup_adjacent(lower_nn.astype(np.int64))

    # ============================================================
    # 2. GEODESIC PATHS via Dijkstra on the mesh edge graph.
    # ============================================================
    a = base_triangles[:, 0]
    b = base_triangles[:, 1]
    c = base_triangles[:, 2]
    src = np.concatenate([a, b, c, b, c, a])
    dst = np.concatenate([b, c, a, a, b, c])
    edge_len = np.linalg.norm(base_pts_64[src] - base_pts_64[dst], axis=1)
    graph = csr_matrix((edge_len, (src, dst)), shape=(n_orig, n_orig))

    def geodesic_polyline(landmark_verts: np.ndarray) -> list[int]:
        if len(landmark_verts) == 0:
            return []
        full = [int(landmark_verts[0])]
        for i in range(len(landmark_verts) - 1):
            v_a = int(landmark_verts[i])
            v_b = int(landmark_verts[i + 1])
            if v_a == v_b:
                continue
            _, preds = dijkstra(graph, indices=v_a, return_predecessors=True)
            seg: list[int] = []
            v = v_b
            steps = 0
            while v != v_a and v >= 0 and steps < n_orig:
                seg.append(int(v))
                v = int(preds[v])
                steps += 1
            if v != v_a:
                continue
            seg.reverse()
            full.extend(seg)
        return full

    upper_path = geodesic_polyline(upper_landmark_verts)
    if not upper_path:
        return (base_points.copy(), base_triangles.astype(np.int32),
                np.array([], dtype=np.int32), np.array([], dtype=np.int32),
                base_colors, base_normals, 0)

    # Use the SAME graph for both paths. Step 3 below splits coincident
    # verts (V → V_split for any vert that's in BOTH paths), so even if
    # Dijkstra returns the same mesh verts for both paths, the resulting
    # path verts after step 3 have different IDs.
    lower_path = geodesic_polyline(lower_landmark_verts)
    upper_set_diag = set(upper_path)
    lower_set_diag = set(lower_path)
    shared_diag = upper_set_diag & lower_set_diag
    print(f"  [path-diag] upper_path={len(upper_path)} verts, "
          f"lower_path={len(lower_path)} verts, "
          f"shared mesh verts before split = {len(shared_diag)}")
    if not upper_path or not lower_path:
        return (base_points.copy(), base_triangles.astype(np.int32),
                np.array([], dtype=np.int32), np.array([], dtype=np.int32),
                base_colors, base_normals, 0)

    # ============================================================
    # 3-5 (NEW). CUT via libigl.cut_mesh.
    # Build the cut-edge set (union of upper-path and lower-path edges),
    # convert to a per-face-per-edge int32 mask, call igl.cut_mesh —
    # which duplicates verts along cut edges and rewires faces. NO
    # triangle deletion, NO mixed-fan handling. Then BFS from upper /
    # lower outer-lip seeds to classify which V_cut indices end up on
    # each side; those become upper_bv / lower_bv for the morph anchors.
    # ============================================================
    import igl as _igl
    from collections import defaultdict as _defaultdict, deque as _deque

    def _path_edges(path):
        out = set()
        for i in range(len(path) - 1):
            u, v = int(path[i]), int(path[i + 1])
            if u != v:
                out.add((min(u, v), max(u, v)))
        return out

    cut_edges = _path_edges(upper_path) | _path_edges(lower_path)
    overlap_edges = _path_edges(upper_path) & _path_edges(lower_path)
    print(f"  [igl-cut] cut edges: {len(cut_edges)} (overlap: {len(overlap_edges)})")

    cuts_mask = np.zeros((len(base_triangles), 3), dtype=np.int32)
    for fi, tri in enumerate(base_triangles):
        v0, v1, v2 = int(tri[0]), int(tri[1]), int(tri[2])
        if (min(v0, v1), max(v0, v1)) in cut_edges:
            cuts_mask[fi, 0] = 1
        if (min(v1, v2), max(v1, v2)) in cut_edges:
            cuts_mask[fi, 1] = 1
        if (min(v2, v0), max(v2, v0)) in cut_edges:
            cuts_mask[fi, 2] = 1
    n_flagged = int(cuts_mask.sum())
    print(f"  [igl-cut] face-edge slots flagged: {n_flagged} (expect ~2x {len(cut_edges)} = {2 * len(cut_edges)})")

    V_cut, F_cut = _igl.cut_mesh(
        base_pts_64,
        base_triangles.astype(np.int32),
        cuts_mask,
    )
    n_new_total = len(V_cut)
    n_added = n_new_total - n_orig
    print(f"  [igl-cut] V: {n_orig} -> {n_new_total} ({n_added} duplicates), "
          f"F: {len(F_cut)} (unchanged)")

    # Connected-components diagnosis: count distinct mesh pieces after
    # the cut. We expect ONE main piece (the face). Any extra small
    # pieces are isolated chunks the cut detached — they cause the
    # "dangling" artifacts the user sees because the lip line doesn't
    # touch them, so morph TPS can't pull them back. Drop them via
    # largest-component cleanup.
    from scipy.sparse import csr_matrix as _csr_matrix
    from scipy.sparse.csgraph import connected_components as _cc
    n_total_pts = len(V_cut)
    f_src = np.concatenate([F_cut[:, 0], F_cut[:, 1], F_cut[:, 2]])
    f_dst = np.concatenate([F_cut[:, 1], F_cut[:, 2], F_cut[:, 0]])
    adj_cut = _csr_matrix(
        (np.ones(len(f_src), dtype=np.int8), (f_src, f_dst)),
        shape=(n_total_pts, n_total_pts),
    )
    n_comp_cut, vlab_cut = _cc(adj_cut, directed=False)
    tri_labels_cut = vlab_cut[F_cut[:, 0]]
    comp_sizes_cut = np.bincount(tri_labels_cut, minlength=n_comp_cut)
    sorted_sizes_cut = sorted(comp_sizes_cut.tolist(), reverse=True)
    n_real_cut = int((comp_sizes_cut > 0).sum())
    print(f"  [igl-cut] components after cut: {n_real_cut} pieces, "
          f"top-10 tri sizes={sorted_sizes_cut[:10]}")
    largest_comp_cut = int(np.argmax(comp_sizes_cut))
    keep_tri_mask = tri_labels_cut == largest_comp_cut
    n_dropped = int((~keep_tri_mask).sum())
    if n_dropped > 0:
        print(f"  [igl-cut] DROPPING {n_dropped} triangles in {n_real_cut - 1} "
              f"disconnected pieces (keeping largest component only)")
        F_cut = F_cut[keep_tri_mask]

    # Propagate colors/normals to duplicated verts: each new vert sits
    # at exactly the position of some original vert; find that original
    # via kd-tree and copy its attributes.
    if n_added > 0:
        orig_tree = cKDTree(base_pts_64)
        _, src_idx = orig_tree.query(V_cut[n_orig:])
        new_colors = (
            np.vstack([base_colors, base_colors[src_idx]])
            if base_colors is not None else None
        )
        new_normals = (
            np.vstack([base_normals, base_normals[src_idx]])
            if base_normals is not None else None
        )
    else:
        new_colors = base_colors
        new_normals = base_normals

    # BFS from upper-outer-lip seed (lm 0) and lower-outer-lip seed (lm 17)
    # through F_cut adjacency, X-bounded to the lip region. Yields disjoint
    # upper / lower regions because the cut topologically separates the
    # two sides.
    u_xs_diag, _u_ys_diag, _l_xs_diag, _l_ys_diag = _build_per_x_midline_curves(
        landmarks
    )
    lip_x_min_bfs = float(u_xs_diag[0])
    lip_x_max_bfs = float(u_xs_diag[-1])
    post_tree = cKDTree(V_cut)
    _, upper_seed = post_tree.query(landmarks[0, :3].astype(np.float64))
    _, lower_seed = post_tree.query(landmarks[17, :3].astype(np.float64))
    upper_seed = int(upper_seed)
    lower_seed = int(lower_seed)

    vn = _defaultdict(set)
    for tri in F_cut:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        vn[a].add(b); vn[a].add(c)
        vn[b].add(a); vn[b].add(c)
        vn[c].add(a); vn[c].add(b)

    def _bfs(seed):
        visited = set()
        queue = _deque([seed])
        while queue:
            v = queue.popleft()
            if v in visited:
                continue
            visited.add(v)
            for nb in vn.get(v, ()):
                if nb in visited:
                    continue
                if not (lip_x_min_bfs <= V_cut[nb, 0] <= lip_x_max_bfs):
                    continue
                queue.append(nb)
        return visited

    upper_region_set = _bfs(upper_seed)
    lower_region_set = _bfs(lower_seed)
    bfs_overlap = upper_region_set & lower_region_set
    print(f"  [igl-cut] BFS upper={len(upper_region_set)}, "
          f"lower={len(lower_region_set)}, overlap={len(bfs_overlap)}")

    # Build upper_bv / lower_bv: V_cut indices that are positionally at
    # a path vert (original or duplicate) AND reached by the matching
    # BFS. These are the cut-boundary verts the morph TPS anchors at.
    upper_path_pts = base_pts_64[np.array(sorted(set(upper_path)), dtype=np.int64)]
    lower_path_pts = base_pts_64[np.array(sorted(set(lower_path)), dtype=np.int64)]
    u_tree = cKDTree(upper_path_pts)
    l_tree = cKDTree(lower_path_pts)
    EPS_POS = 1e-6
    u_dist, _ = u_tree.query(V_cut)
    l_dist, _ = l_tree.query(V_cut)
    is_at_upper_path = u_dist < EPS_POS
    is_at_lower_path = l_dist < EPS_POS

    upper_bv_list = [
        v for v in upper_region_set
        if is_at_upper_path[v] or is_at_lower_path[v]
    ]
    lower_bv_list = [
        v for v in lower_region_set
        if is_at_upper_path[v] or is_at_lower_path[v]
    ]
    upper_bv = np.array(upper_bv_list, dtype=np.int32)
    lower_bv = np.array(lower_bv_list, dtype=np.int32)
    print(f"  [igl-cut] upper_bv={len(upper_bv)}, lower_bv={len(lower_bv)}")

    # Final boundary smooth: Laplacian-smooth the cut-boundary verts.
    # Path-vert positions get moved slightly, smoothing the mesh-vert
    # quantization zigzag at the slit edge. Runs AFTER upper_bv /
    # lower_bv (which need pre-smooth positions for the path-vert
    # positional match) but uses identical INDICES — the bv arrays
    # stay valid since only V_cut positions change, not indices.
    _f_a = np.concatenate([F_cut[:, 0], F_cut[:, 1], F_cut[:, 2]]).astype(np.int64)
    _f_b = np.concatenate([F_cut[:, 1], F_cut[:, 2], F_cut[:, 0]]).astype(np.int64)
    _f_emin = np.minimum(_f_a, _f_b)
    _f_emax = np.maximum(_f_a, _f_b)
    _f_keys = _f_emin * np.int64(n_total_pts) + _f_emax
    _f_unique, _f_counts = np.unique(_f_keys, return_counts=True)
    _f_boundary_keys = _f_unique[_f_counts == 1]
    _f_bnd_a = (_f_boundary_keys // np.int64(n_total_pts)).astype(np.int64)
    _f_bnd_b = (_f_boundary_keys % np.int64(n_total_pts)).astype(np.int64)

    _b_a = np.concatenate([base_triangles[:, 0], base_triangles[:, 1], base_triangles[:, 2]]).astype(np.int64)
    _b_b = np.concatenate([base_triangles[:, 1], base_triangles[:, 2], base_triangles[:, 0]]).astype(np.int64)
    _b_emin = np.minimum(_b_a, _b_b)
    _b_emax = np.maximum(_b_a, _b_b)
    _b_keys = _b_emin * np.int64(n_orig) + _b_emax
    _b_unique, _b_counts = np.unique(_b_keys, return_counts=True)
    _b_boundary_keys = _b_unique[_b_counts == 1]
    _base_bnd = set(int(x) for x in np.unique(
        np.concatenate([
            _b_boundary_keys // np.int64(n_orig),
            _b_boundary_keys % np.int64(n_orig),
        ])
    ))
    _bnd_adj: dict[int, list[int]] = _defaultdict(list)
    for a, b in zip(_f_bnd_a, _f_bnd_b):
        _bnd_adj[int(a)].append(int(b))
        _bnd_adj[int(b)].append(int(a))
    _cut_bnd_verts = sorted(v for v in _bnd_adj.keys() if v not in _base_bnd)
    print(f"  [igl-cut] cut-boundary verts: {len(_cut_bnd_verts)}, "
          f"smoothing 5 iters")
    _V_smooth = V_cut.astype(np.float64).copy()
    for _ in range(5):
        _new_buf: dict[int, np.ndarray] = {}
        for v in _cut_bnd_verts:
            nbs = _bnd_adj.get(v, [])
            if not nbs:
                continue
            avg = np.mean(_V_smooth[nbs], axis=0)
            _new_buf[v] = 0.5 * _V_smooth[v] + 0.5 * avg
        for v, pos in _new_buf.items():
            _V_smooth[v] = pos
    V_cut = _V_smooth.astype(V_cut.dtype)

    new_points = V_cut.astype(base_points.dtype)
    final_triangles = F_cut.astype(np.int32)
    n_removed = 0
    upper_region_idx = np.array(sorted(upper_region_set), dtype=np.int32)
    lower_region_idx = np.array(sorted(lower_region_set), dtype=np.int32)
    return (new_points, final_triangles, upper_bv, lower_bv,
            new_colors, new_normals, n_removed,
            upper_region_idx, lower_region_idx)


def _cut_lip_hole_OLD_DEPRECATED(*args, **kwargs):
    # Old hand-rolled cut logic kept below for reference / fallback.
    # NOT called; cut_lip_hole above returns before reaching this.
    raise RuntimeError("deprecated cut path called")

    new_points_list: list[np.ndarray] = []
    new_colors_list: list[np.ndarray] | None = None
    new_normals_list: list[np.ndarray] | None = None

    def materialise_copy(v: int, side: str = "neutral") -> int:
        # Copy at exactly the source position. No Y offset.
        del side
        new_idx = len(new_points_list)
        src_arr = new_points_list[v]
        new_points_list.append(np.array(src_arr, copy=True))
        if new_colors_list is not None:
            new_colors_list.append(np.array(new_colors_list[v], copy=True))
        if new_normals_list is not None:
            new_normals_list.append(np.array(new_normals_list[v], copy=True))
        return new_idx

    upper_set = set(upper_path)
    # Split coincident verts including the SHARED ENDPOINTS (corners
    # A and E). Previously these were skipped, leaving the lower face
    # connected to the upper side via the shared corner. After this
    # change: at each shared corner mesh vert V, create V_split and
    # have lower-face triangles use V_split → corner cut opens both
    # sides on morph.
    triangles_modified = base_triangles.copy()
    mixed_tri_mask = np.zeros(len(triangles_modified), dtype=bool)
    # Track, for each ORIGINAL path vert, its strip-side split copy.
    # split_map[v] = v_split (the strip-side index for v).
    split_map: dict[int, int] = {}

    # We split EVERY path vert (upper and lower). For each path vert V,
    # the "strip side" is the side toward the OTHER path:
    #   - upper-path V (V in upper_path only): strip side = BELOW V
    #   - lower-path V (V in lower_path only): strip side = ABOVE V
    #   - coincident V (in both paths): the strip degenerates at V; we
    #     pick BELOW as the split direction (V_split represents the
    #     lower side at V).
    upper_path_set_only = set(upper_path)
    lower_path_set_only = set(lower_path)
    all_path_verts = upper_path_set_only | lower_path_set_only

    def split_path_vert(v: int, split_below: bool):
        """Create v_split. Reassign triangles to use v_split if they sit
        on the strip side. split_below=True → strip side is BELOW v;
        False → strip side is ABOVE v."""
        v_split = materialise_copy(v)
        split_map[v] = v_split
        v_y = float(base_pts_64[v, 1])
        tri_has_v = (triangles_modified == v).any(axis=1)
        v_tri_idx = np.where(tri_has_v)[0]
        if len(v_tri_idx) == 0:
            return v_split
        all_pts_64 = np.array(new_points_list, dtype=np.float64)
        tri = triangles_modified[v_tri_idx]
        is_v = (tri == v)
        other_ys_min = np.where(is_v, np.inf, all_pts_64[tri, 1]).min(axis=1)
        other_ys_max = np.where(is_v, -np.inf, all_pts_64[tri, 1]).max(axis=1)
        EPS = 1e-9
        pure_above = other_ys_min > v_y + EPS
        pure_below = other_ys_max < v_y - EPS
        mixed = ~pure_above & ~pure_below
        # Reassign strip-side triangles to use v_split.
        if split_below:
            strip_indices = v_tri_idx[pure_below]
        else:
            strip_indices = v_tri_idx[pure_above]
        for ti in strip_indices:
            for j in range(3):
                if int(triangles_modified[ti, j]) == v:
                    triangles_modified[ti, j] = v_split
        # Mixed: bridging triangle, delete (REVIEW LATER — see todos).
        mixed_tri_mask[v_tri_idx[mixed]] = True
        return v_split

    # Build lower_path_indexed: for coincident verts in lower_path, use
    # the v_split as the lower-path-side reference.
    lower_path_indexed: list[int] = []
    for v in lower_path:
        if v in upper_path_set_only:
            # Coincident — split now (below = strip side) and use v_split
            # as the lower-path reference.
            if v not in split_map:
                v_split = split_path_vert(v, split_below=True)
            else:
                v_split = split_map[v]
            lower_path_indexed.append(v_split)
        else:
            lower_path_indexed.append(v)

    # Now handle non-coincident upper-path verts.
    for v in upper_path_set_only - lower_path_set_only:
        if v not in split_map:
            split_path_vert(v, split_below=True)

    # And non-coincident lower-path verts (strip side is ABOVE for these).
    for v in lower_path_set_only - upper_path_set_only:
        if v not in split_map:
            split_path_vert(v, split_below=False)

    n_mixed_deleted = int(mixed_tri_mask.sum())
    if n_mixed_deleted > 0:
        print(f"  [path-diag] deleted {n_mixed_deleted} mixed-fan triangles "
              f"(verts straddling a path vert's Y)")
    triangles_modified = triangles_modified[~mixed_tri_mask]

    # Build the closed loop: upper L→R, then lower interior R→L. Drop
    # the shared endpoints once each so they appear exactly once in
    # the loop sequence (the polygon closes automatically).
    upper_part = list(upper_path)
    if len(lower_path_indexed) >= 2:
        lower_interior_reversed = lower_path_indexed[-2:0:-1]
    else:
        lower_interior_reversed = []
    loop_verts: list[int] = upper_part + lower_interior_reversed

    # ============================================================
    # 4. SPLIT ALL POINTS ON THE LOOP. For each loop vert V, create a
    #    copy V'. Then REPLACE every reference to V in OUTSIDE-loop
    #    triangles (the main face) with V'. The original V is left
    #    only in INSIDE-loop triangles (the strip) — or orphaned if
    #    the strip is empty (closed-lip case).
    # ============================================================
    # Step-4 duplication. Use materialise_copy's side parameter so the
    # Y offset is baked into the copy at creation — upper-path copies
    # +0.05 mm in Y, lower-interior copies -0.05 mm. Keeps the two
    # sides of every coincident loop vert at distinct positions.
    upper_path_set_local = set(upper_path)
    lower_interior_set = set(lower_path_indexed[1:-1])
    copy_map: dict[int, int] = {}
    for v in loop_verts:
        if v in copy_map:
            continue
        if v in upper_path_set_local:
            side = "upper"
        elif v in lower_interior_set:
            side = "lower"
        else:
            side = "neutral"
        copy_map[v] = materialise_copy(v, side=side)

    # ============================================================
    # 4 (NEW). OUTSIDE-LOOP REWRITE.
    # We do NOT distinguish upper face from lower face. The cheek
    # connects them and they live in one topological region — the
    # main mesh. Classify each triangle as inside loop (strip) or
    # outside loop (main mesh) using a 2D point-in-polygon test on
    # the centroid. Then rewrite all path-vert refs in OUTSIDE-loop
    # triangles to COPY2. Strip triangles keep originals.
    # ============================================================
    # TOPOLOGICAL inside-loop test (no centroid, no polygon).
    # A triangle is "inside the loop" iff it contains a vert from
    # upper_path AND a vert from lower_path_indexed — i.e. it spans
    # the cut. Every other triangle is OUTSIDE the loop and gets its
    # path-vert refs rewritten to COPY2.
    n_tris = len(triangles_modified)
    cur_pts = np.array(new_points_list, dtype=np.float64)
    upper_path_arr = np.array(sorted(set(upper_path)), dtype=np.int64)
    lower_path_arr = np.array(sorted(set(lower_path_indexed)),
                              dtype=np.int64)
    has_upper_path = np.isin(triangles_modified, upper_path_arr).any(axis=1)
    has_lower_path = np.isin(triangles_modified, lower_path_arr).any(axis=1)
    inside_loop_mask = has_upper_path & has_lower_path
    outside_loop_mask = ~inside_loop_mask

    all_path_set = set(upper_path) | set(lower_path_indexed)
    new_triangles = triangles_modified.copy()
    rewrite_idx = np.where(outside_loop_mask)[0]
    for i in rewrite_idx:
        for j in range(3):
            vv = int(new_triangles[i, j])
            if vv in all_path_set and vv in copy_map:
                new_triangles[i, j] = copy_map[vv]

    upper_region = set(int(i) for i in np.where(outside_loop_mask)[0])
    lower_region: set[int] = set()   # not used in single-COPY2 model
    overlap: set[int] = set()
    if len(upper_path) >= 2:
        shared_endpoints = {upper_path[0], upper_path[-1]}
    else:
        shared_endpoints = set()
    points_so_far = cur_pts

    new_points = np.array(new_points_list, dtype=base_points.dtype)
    new_colors = (
        np.array(new_colors_list, dtype=base_colors.dtype)
        if new_colors_list is not None else base_colors
    )
    new_normals = (
        np.array(new_normals_list, dtype=base_normals.dtype)
        if new_normals_list is not None else base_normals
    )

    # ============================================================
    # 5. SELECT THE LARGEST CONNECTED REGION. After step 4 the main
    #    face (outside loop, using copies) is one connected piece;
    #    the strip (inside loop, using originals) is a separate piece;
    #    any tiny disconnected bits are removed.
    # ============================================================
    n_total = len(new_points)
    new_src_arr = np.concatenate([
        new_triangles[:, 0], new_triangles[:, 1], new_triangles[:, 2]
    ])
    new_dst_arr = np.concatenate([
        new_triangles[:, 1], new_triangles[:, 2], new_triangles[:, 0]
    ])
    adj = csr_matrix(
        (np.ones(len(new_src_arr), dtype=np.int8), (new_src_arr, new_dst_arr)),
        shape=(n_total, n_total),
    )
    n_components, vert_labels = connected_components(adj, directed=False)
    tri_labels = vert_labels[new_triangles[:, 0]]
    comp_sizes = np.bincount(tri_labels, minlength=n_components)
    sorted_sizes = sorted(comp_sizes.tolist(), reverse=True)[:5]
    unique_verts_in_tris = np.unique(new_triangles.flatten())
    n_orphans_total = n_total - len(unique_verts_in_tris)
    base_unique = np.unique(base_triangles.flatten())
    base_orphans = n_orig - len(base_unique)
    n_real_components = int((comp_sizes > 0).sum())
    cut_added_orphans = n_orphans_total - base_orphans
    print(f"  [cut-diag] real components with triangles: {n_real_components}; "
          f"top-5 sizes={sorted_sizes}")
    print(f"  [cut-diag] orphans: base mesh had {base_orphans} pre-existing; "
          f"cut added {cut_added_orphans} (= loop originals left in disconnected pieces)")

    # Bridging diagnostic: a NON-PATH vert that appears in BOTH upper-
    # region triangles (now using COPY2 for path-vert refs) AND strip /
    # inside-loop triangles (using originals) would bridge the cut.
    strip_tri_indices = [
        ti for ti in range(n_tris)
        if ti not in upper_region and ti not in lower_region
    ]
    main_tri_indices = list(upper_region | lower_region)
    main_verts = (np.unique(new_triangles[main_tri_indices].flatten())
                  if main_tri_indices else np.array([], dtype=np.int64))
    strip_verts = (np.unique(new_triangles[strip_tri_indices].flatten())
                   if strip_tri_indices else np.array([], dtype=np.int64))
    shared_main_strip = np.intersect1d(main_verts, strip_verts)
    all_path_set_arr = np.array(
        sorted(int(x) for x in (
            set(copy_map.keys()) | set(copy_map.values())
            | shared_endpoints
        )),
        dtype=np.int64,
    )
    bridging = np.setdiff1d(shared_main_strip, all_path_set_arr)
    print(f"  [cut-diag] upper-region tris={len(upper_region)}, "
          f"lower-region tris={len(lower_region)}, strip tris={len(strip_tri_indices)}, "
          f"shared (main↔strip)={len(shared_main_strip)}, "
          f"BRIDGING NON-PATH VERTS={len(bridging)}")
    # Write the loop polygon to a PLY for visual inspection.
    try:
        from pathlib import Path as _Path
        loop_pts_3d = points_so_far[np.array(loop_verts)]
        dbg_dir = _Path("prototype/output/track2")
        dbg_dir.mkdir(parents=True, exist_ok=True)
        with open(dbg_dir / "debug_loop_polygon.ply", "w") as f:
            n = len(loop_pts_3d)
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {n}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write(f"element edge {n}\nproperty int vertex1\nproperty int vertex2\n")
            f.write("end_header\n")
            for p in loop_pts_3d:
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
            for i in range(n):
                f.write(f"{i} {(i + 1) % n}\n")
        print(f"  [cut-diag] wrote loop polygon ({n} verts) to debug_loop_polygon.ply")
    except Exception as _e:
        print(f"  [cut-diag] (failed to write loop polygon: {_e})")

    largest_comp = int(np.argmax(comp_sizes))
    keep_tri_mask = tri_labels == largest_comp
    final_triangles = new_triangles[keep_tri_mask].astype(np.int32)
    n_removed = int(np.sum(~keep_tri_mask))

    # ============================================================
    # 6. BOUNDARY VERTS — COPIES of the upper-path verts go in upper_bv
    #    (anchored to upper-lip target), COPIES of the lower-path
    #    interior go in lower_bv (anchored to lower-lip target). Shared
    #    endpoints (78, 308) go to upper_bv since they're upper-lip
    #    landmarks anatomically.
    # ============================================================
    upper_path_set = set(upper_path)
    lower_interior_originals = set(
        v for v in lower_path[1:-1] if v not in upper_path_set
    )
    upper_bv_list = []
    for v in upper_path_set:
        cv = copy_map.get(v)
        if cv is not None and vert_labels[cv] == largest_comp:
            upper_bv_list.append(cv)
    lower_bv_list = []
    for v in lower_interior_originals:
        cv = copy_map.get(v)
        if cv is not None and vert_labels[cv] == largest_comp:
            lower_bv_list.append(cv)
    # Also handle coincident-split verts: they came from materialise_copy
    # during step 3 and got added to copy_map in step 4 as a separate
    # entry. They should anchor to LOWER lip.
    for ldx in lower_path_indexed[1:-1]:
        if ldx >= n_orig:   # this was a split copy
            cv = copy_map.get(ldx)
            if cv is not None and vert_labels[cv] == largest_comp:
                lower_bv_list.append(cv)
    # Corner splits (A_split at lower_path_indexed[0], E_split at
    # lower_path_indexed[-1]) are NOT in loop_verts (the polygon is
    # closed by the upper-path corners A and E), so they have no
    # step-4 copy. Add the step-3 split copies themselves to lower_bv.
    for endpoint_pos in (0, -1):
        ldx = lower_path_indexed[endpoint_pos]
        if ldx >= n_orig and vert_labels[ldx] == largest_comp:
            lower_bv_list.append(ldx)

    upper_bv = np.array(upper_bv_list, dtype=np.int32)
    lower_bv = np.array(lower_bv_list, dtype=np.int32)

    return (new_points, final_triangles, upper_bv, lower_bv,
            new_colors, new_normals, n_removed)


def detect_and_subsample_glasses_anchors(
    base_points: np.ndarray,
    base_triangles: np.ndarray,
    base_colors: np.ndarray,
    neutral_landmarks: np.ndarray,
    n_subsample: int = 300,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Detect the glasses-frame mesh verts (dark pixels near eye/brow
    landmarks, large connected components), then SUBSAMPLE to a small
    set of spatially-uniform points usable as fixed (zero-delta) TPS
    source points.

    Returns (subsampled_positions (K, 3), full_glasses_mask (N,)) or
    (None, None) if no vertex colors / no glasses detected. The full
    mask is returned in case the caller still needs it (e.g., for
    diagnostics or Z-clamp data).

    Why subsample: adding all ~5000-10000 glasses verts to every TPS
    solve makes the solve O(N^3) prohibitive. 150 spatially-uniform
    points along the frame are enough to constrain the TPS field to
    stay near zero around the entire frame.
    """
    if base_colors is None:
        return None, None

    EYE_LM_IDS = [
        33, 7, 163, 144, 145, 153, 154, 155, 133,
        173, 157, 158, 159, 160, 161, 246,
        263, 249, 390, 373, 374, 380, 381, 382, 362,
        398, 384, 385, 386, 387, 388, 466,
        70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
        300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
    ]
    eye_lm = neutral_landmarks[EYE_LM_IDS]
    iod = float(np.linalg.norm(neutral_landmarks[33] - neutral_landmarks[263]))
    NEAR_RADIUS_MM = iod * 0.4
    SEED_BRIGHTNESS_MAX = 90
    MIN_COMPONENT_EXTENT_MM = 30.0
    MARGIN_MM = 2.0

    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components as scc

    eye_tree = cKDTree(eye_lm)
    dist_to_eye, _ = eye_tree.query(base_points, k=1)
    in_region = dist_to_eye < NEAR_RADIUS_MM
    brightness = base_colors.max(axis=1)
    seed = in_region & (brightness <= SEED_BRIGHTNESS_MAX)

    n_verts = len(base_points)
    tris = base_triangles
    edges_src = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2],
                                 tris[:, 1], tris[:, 2], tris[:, 0]])
    edges_dst = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0],
                                 tris[:, 0], tris[:, 1], tris[:, 2]])
    both_in = seed[edges_src] & seed[edges_dst]
    adj = csr_matrix(
        (np.ones(int(both_in.sum()), dtype=np.int8),
         (edges_src[both_in], edges_dst[both_in])),
        shape=(n_verts, n_verts),
    )
    n_components, labels = scc(adj, directed=False)
    extents = np.zeros(n_components, dtype=np.float32)
    for cid in range(n_components):
        comp_mask = (labels == cid) & seed
        if comp_mask.sum() == 0:
            continue
        pts = base_points[comp_mask]
        bbox = pts.max(axis=0) - pts.min(axis=0)
        extents[cid] = float(max(bbox[0], bbox[1]))
    large_components = np.where(extents >= MIN_COMPONENT_EXTENT_MM)[0]
    glasses_mask = np.isin(labels, large_components) & seed

    if not glasses_mask.any():
        return None, np.zeros(n_verts, dtype=bool)

    # Spatial margin: pull in adjacent verts so the rigid zone smooths.
    tree = cKDTree(base_points[glasses_mask])
    dists, _ = tree.query(base_points, k=1)
    glasses_mask = glasses_mask | (dists < MARGIN_MM)

    # 2D-UNIFORM SUBSAMPLING. Bin the mask verts into a 2D grid in the
    # XY plane sized to give ~n_subsample non-empty cells, then take
    # one representative vert per cell. This guarantees lens tops,
    # bottoms, sides, bridge, AND temples each get at least one anchor
    # — unlike the previous "sort by X, take every Kth" which gave
    # uniform X coverage but could miss whole high-curvature segments
    # in Y. With these gaps the TPS field could deform parts of the
    # frame perimeter, which is exactly the artifact the user flagged.
    g_idx = np.where(glasses_mask)[0]
    g_pts = base_points[g_idx]
    g_xy_min = g_pts[:, :2].min(axis=0)
    g_xy_max = g_pts[:, :2].max(axis=0)
    extent = g_xy_max - g_xy_min + 1e-6
    # Grid aspect matched to frame bbox aspect so cells are roughly square
    # n_x * n_y ≈ n_subsample;  n_x / n_y = extent_x / extent_y
    n_x = max(1, int(np.sqrt(float(n_subsample) * extent[0] / extent[1])))
    n_y = max(1, n_subsample // n_x)
    cell_x_size = extent[0] / n_x
    cell_y_size = extent[1] / n_y
    cell_x_idx = np.clip(
        ((g_pts[:, 0] - g_xy_min[0]) / cell_x_size).astype(int), 0, n_x - 1
    )
    cell_y_idx = np.clip(
        ((g_pts[:, 1] - g_xy_min[1]) / cell_y_size).astype(int), 0, n_y - 1
    )
    cell_id = cell_x_idx * n_y + cell_y_idx
    _, first_per_cell = np.unique(cell_id, return_index=True)
    subsampled = g_idx[first_per_cell]
    anchor_pos = base_points[subsampled].astype(np.float32)
    return anchor_pos, glasses_mask


def _build_per_x_midline_curves(neutral_landmarks: np.ndarray) -> tuple:
    """Build sorted-by-X arrays of the inner-lip upper and lower landmark
    positions for use with np.interp. The midline at any X is then
    (upper_y_at_x + lower_y_at_x) / 2 — a CURVE that follows the lip
    arch, not a horizontal line.

    EXTENDS the lower line at both ends to meet the upper inner-lip
    corners (landmarks 78 / 308) via linearly-interpolated stretch
    points. Without this, np.interp clamps the lower Y at the lower
    line's natural endpoint X for any X past that endpoint — including
    the corner X positions where the upper line continues. The
    midline at those positions then becomes (upper_corner_y +
    clamped_lower_endpoint_y) / 2 which is far off the true lip
    parting line, misclassifying nearby mesh verts (upper-side verts
    getting assigned to lower morph, or vice versa).

    Returns (u_xs, u_ys, l_xs, l_ys), each sorted ascending by X.
    """
    upper_2d = neutral_landmarks[UPPER_INNER_LIP_IDS, :2].astype(np.float32)
    lower_2d = neutral_landmarks[LOWER_INNER_LIP_IDS, :2].astype(np.float32)
    u_order = np.argsort(upper_2d[:, 0])
    l_order = np.argsort(lower_2d[:, 0])
    u_sorted = upper_2d[u_order]
    l_sorted_interior = lower_2d[l_order]

    # Extend lower to the upper corners via stretch points.
    LEFT_CORNER_ID = 78
    RIGHT_CORNER_ID = 308
    left_corner_2d = neutral_landmarks[LEFT_CORNER_ID, :2].astype(np.float32)
    right_corner_2d = neutral_landmarks[RIGHT_CORNER_ID, :2].astype(np.float32)

    def _stretch_xy(corner_xy, first_xy, n=6):
        if n <= 1:
            return np.empty((0, 2), dtype=np.float32)
        ts = np.linspace(0.0, 1.0, n + 1)[1:-1].astype(np.float32)
        return corner_xy[None, :] + ts[:, None] * (
            first_xy - corner_xy
        )[None, :]

    left_stretch_xy = _stretch_xy(left_corner_2d, l_sorted_interior[0])
    right_stretch_xy = _stretch_xy(right_corner_2d, l_sorted_interior[-1])
    right_stretch_xy_rev = right_stretch_xy[::-1]
    l_sorted = np.vstack([
        left_corner_2d[None, :],
        left_stretch_xy,
        l_sorted_interior,
        right_stretch_xy_rev,
        right_corner_2d[None, :],
    ])
    return (
        u_sorted[:, 0],
        u_sorted[:, 1],
        l_sorted[:, 0],
        l_sorted[:, 1],
    )


def _classify_above_per_x_midline(
    query_xy: np.ndarray,
    u_xs: np.ndarray,
    u_ys: np.ndarray,
    l_xs: np.ndarray,
    l_ys: np.ndarray,
) -> np.ndarray:
    """For each query point's (X, Y), return True if Y is above the
    per-X midline (Y > midline_at_x). Midline_at_x is the local average
    of the inner-lip upper and lower Y values interpolated at the
    query's X — a curve that follows the lip arch."""
    upper_y_at_x = np.interp(query_xy[:, 0], u_xs, u_ys)
    lower_y_at_x = np.interp(query_xy[:, 0], l_xs, l_ys)
    midline_y_at_x = (upper_y_at_x + lower_y_at_x) / 2.0
    return query_xy[:, 1] > midline_y_at_x


def compute_boundary_vert_deltas_known_sides(
    base_points: np.ndarray,
    upper_bv_indices: np.ndarray,
    lower_bv_indices: np.ndarray,
    neutral_landmarks: np.ndarray,
    target_landmarks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple]:
    """X-interpolate the inner-lip landmark deltas onto the pre-classified
    boundary vert sets. The clipper already produced verts EXACTLY on
    each line and classified them, so no Y vs midline test needed."""
    upper_lm_pos = neutral_landmarks[UPPER_INNER_LIP_IDS]
    upper_lm_target = target_landmarks[UPPER_INNER_LIP_IDS]
    upper_lm_delta = upper_lm_target - upper_lm_pos
    lower_lm_pos = neutral_landmarks[LOWER_INNER_LIP_IDS]
    lower_lm_target = target_landmarks[LOWER_INNER_LIP_IDS]
    lower_lm_delta = lower_lm_target - lower_lm_pos

    u_order = np.argsort(upper_lm_pos[:, 0])
    u_xs = upper_lm_pos[u_order, 0]
    u_dx = upper_lm_delta[u_order]
    l_order = np.argsort(lower_lm_pos[:, 0])
    l_xs = lower_lm_pos[l_order, 0]
    l_dx = lower_lm_delta[l_order]

    upper_bv_pos = base_points[upper_bv_indices].astype(np.float32)
    upper_bv_delta = np.zeros((len(upper_bv_indices), 3), dtype=np.float32)
    for axis in range(3):
        upper_bv_delta[:, axis] = np.interp(upper_bv_pos[:, 0], u_xs, u_dx[:, axis])

    lower_bv_pos = base_points[lower_bv_indices].astype(np.float32)
    lower_bv_delta = np.zeros((len(lower_bv_indices), 3), dtype=np.float32)
    for axis in range(3):
        lower_bv_delta[:, axis] = np.interp(lower_bv_pos[:, 0], l_xs, l_dx[:, axis])

    midline_curves = _build_per_x_midline_curves(neutral_landmarks)
    return (upper_bv_pos, upper_bv_delta, lower_bv_pos, lower_bv_delta,
            midline_curves)


def compute_boundary_vert_deltas_split(
    base_points: np.ndarray,
    boundary_verts: np.ndarray,
    neutral_landmarks: np.ndarray,
    target_landmarks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple]:
    """Split version for three-round TPS. Returns:
      (upper_bv_pos, upper_bv_delta, lower_bv_pos, lower_bv_delta,
       midline_curves)
    where midline_curves = (u_xs, u_ys, l_xs, l_ys) for the per-X midline
    curve that the caller uses to classify mesh verts at combine time.

    Each boundary vert is classified upper or lower using the PER-X
    midline curve (follows the lip arch), not a horizontal midline.
    Fixes the corner-misclassification bug where upper landmark Y can
    overlap lower landmark Y at the corners — a horizontal midline
    misclassified those corner upper-lip verts as LOWER.
    """
    upper_lm_pos = neutral_landmarks[UPPER_INNER_LIP_IDS]
    upper_lm_target = target_landmarks[UPPER_INNER_LIP_IDS]
    upper_lm_delta = upper_lm_target - upper_lm_pos

    lower_lm_pos = neutral_landmarks[LOWER_INNER_LIP_IDS]
    lower_lm_target = target_landmarks[LOWER_INNER_LIP_IDS]
    lower_lm_delta = lower_lm_target - lower_lm_pos

    midline_curves = _build_per_x_midline_curves(neutral_landmarks)

    bv_pos = base_points[boundary_verts]
    is_upper = _classify_above_per_x_midline(bv_pos[:, :2], *midline_curves)

    u_order = np.argsort(upper_lm_pos[:, 0])
    u_xs = upper_lm_pos[u_order, 0]
    u_dx = upper_lm_delta[u_order]

    l_order = np.argsort(lower_lm_pos[:, 0])
    l_xs = lower_lm_pos[l_order, 0]
    l_dx = lower_lm_delta[l_order]

    upper_bv_pos = bv_pos[is_upper].astype(np.float32)
    upper_bv_delta = np.zeros((is_upper.sum(), 3), dtype=np.float32)
    for axis in range(3):
        upper_bv_delta[:, axis] = np.interp(upper_bv_pos[:, 0], u_xs, u_dx[:, axis])

    lower_bv_pos = bv_pos[~is_upper].astype(np.float32)
    lower_bv_delta = np.zeros(((~is_upper).sum(), 3), dtype=np.float32)
    for axis in range(3):
        lower_bv_delta[:, axis] = np.interp(lower_bv_pos[:, 0], l_xs, l_dx[:, axis])

    return (
        upper_bv_pos, upper_bv_delta,
        lower_bv_pos, lower_bv_delta,
        midline_curves,
    )


def _point_in_polygon_2d(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Ray-casting point-in-polygon test, pure numpy. Cast a ray in +X
    from each point; count edge crossings (odd → inside).
    points:  (N, 2) float
    polygon: (M, 2) float (closed loop; first vertex implicit at the end)
    Returns: (N,) bool
    """
    x = points[:, 0]
    y = points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    n = len(polygon)
    for i in range(n):
        x0, y0 = polygon[i]
        x1, y1 = polygon[(i + 1) % n]
        if y0 == y1:
            continue  # horizontal edge can't be crossed by a horizontal ray
        # Ensure y0 < y1
        if y0 > y1:
            x0, x1 = x1, x0
            y0, y1 = y1, y0
        cond_y = (y > y0) & (y <= y1)
        # x of intersection at row y
        x_int = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        cond_x = x < x_int
        inside ^= (cond_y & cond_x)
    return inside


def _fit_tps_displacement(
    source_landmarks: np.ndarray,
    target_landmarks: np.ndarray,
    query_points: np.ndarray,
    outer_anchor_mask: np.ndarray | None = None,
    far_anchors: np.ndarray | None = None,
    smoothing: float = 0.5,
    extra_sources: np.ndarray | None = None,
    extra_deltas: np.ndarray | None = None,
    debug_label: str | None = None,
) -> np.ndarray:
    """Fit a thin-plate-spline displacement field and evaluate it at all
    query points.

    The TPS solve includes:
      - 468 face landmarks at their measured displacements
        (or zeroed if `outer_anchor_mask` marks them as anchors).
      - Optional `far_anchors`: (K, 3) points outside the face region with
        zero displacement. These prevent the field from extrapolating the
        face morph into the hair / neck / shoulders. Without them, the
        whole head visibly squishes when the mouth opens — the field has
        no reason to stay still away from the face.
    """
    deltas = target_landmarks - source_landmarks  # (N, 3)
    if outer_anchor_mask is not None:
        deltas = deltas.copy()
        deltas[outer_anchor_mask] = 0

    if far_anchors is not None and far_anchors.shape[0] > 0:
        # Stack the face landmarks + far anchors. Far anchors have zero
        # displacement (their source and target positions are identical).
        all_sources = np.vstack([source_landmarks, far_anchors])
        all_deltas = np.vstack([deltas, np.zeros_like(far_anchors)])
    else:
        all_sources = source_landmarks
        all_deltas = deltas

    # Extra sources: boundary verts on the lip-hole edge, each with a delta
    # computed by 1D X-interpolation from same-side inner-lip landmarks
    # (see compute_boundary_vert_deltas). These provide the TPS with
    # well-separated, correctly-classified constraints around the lip
    # hole — eliminating the singularity from the coincident inner-lip
    # landmark pair (13 and 14 at the same XYZ with opposite Y deltas).
    if extra_sources is not None and extra_sources.shape[0] > 0:
        all_sources = np.vstack([all_sources, extra_sources])
        all_deltas = np.vstack([all_deltas, extra_deltas])

    # DEBUG AUDIT: print every TPS source point that sits ABOVE the brow
    # area (Y > UPPER_AUDIT_Y_MM) AND has a non-trivial delta. If any
    # such point exists, it's a CONCRETE source for forehead morphing —
    # those points actively pull the TPS field away from zero up there
    # by construction. With user's standing audit, print all of them.
    if debug_label is not None:
        UPPER_AUDIT_Y_MM = 60.0       # above the brow top (~Y=60)
        DELTA_AUDIT_THRESHOLD = 0.05  # mm; bigger means "moves"
        delta_mags = np.linalg.norm(all_deltas, axis=1)
        upper_area = all_sources[:, 1] > UPPER_AUDIT_Y_MM
        moves = delta_mags > DELTA_AUDIT_THRESHOLD
        problem = upper_area & moves
        n_upper = int(upper_area.sum())
        n_problem = int(problem.sum())
        if n_problem > 0:
            print(
                f"  [AUDIT {debug_label}] *** {n_problem} of {n_upper} upper-area "
                f"(Y > {UPPER_AUDIT_Y_MM:.0f}) TPS sources HAVE MOVEMENT "
                f"(|delta| > {DELTA_AUDIT_THRESHOLD}) ***"
            )
            problem_idx = np.where(problem)[0]
            for i in problem_idx[:30]:
                s = all_sources[i]
                d = all_deltas[i]
                print(
                    f"    src@({s[0]:+7.2f},{s[1]:+7.2f},{s[2]:+7.2f})  "
                    f"delta=({d[0]:+6.2f},{d[1]:+6.2f},{d[2]:+6.2f})  "
                    f"|delta|={delta_mags[i]:5.2f}mm"
                )
            if n_problem > 30:
                print(f"    ... and {n_problem - 30} more")
        else:
            print(
                f"  [AUDIT {debug_label}] clean: {n_upper} upper-area "
                f"(Y > {UPPER_AUDIT_Y_MM:.0f}) TPS sources all at zero delta"
            )

    # NOTE: smoothing was hardcoded to 1.0 here (ignoring the `smoothing`
    # parameter passed in by the caller). That meant brow_raise ran at
    # smoothing=1.0 instead of the intended 0.0, with the consequence
    # that anchored forehead landmarks had residual non-zero displacement
    # (the smoothing > 0 doesn't exactly honor anchors). Now respects
    # the caller's value.
    rbf = RBFInterpolator(
        all_sources, all_deltas, kernel="thin_plate_spline", smoothing=smoothing,
    )
    return rbf(query_points).astype(np.float32)  # (M, 3)


def _generate_far_anchors(
    base_points: np.ndarray,
    landmarks: np.ndarray,
    min_distance_mm: float = 60.0,
    n_anchors: int = 40,
) -> np.ndarray:
    """Sample base-mesh vertices that are FAR from any face landmark.

    These become zero-displacement anchors in the TPS solve, confining the
    morph deformation to the face region. Without them, the TPS field has
    no boundary condition outside the 468-landmark cluster and the whole
    head squishes when the face morphs.

    Picks the K vertices whose nearest-landmark distance is largest,
    subsampled uniformly so they spatially cover the entire "far" region
    (hair, neck, shoulders).
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(landmarks)
    nearest_dist, _ = tree.query(base_points, k=1)

    # All vertices farther than min_distance_mm from any face landmark.
    far_indices = np.where(nearest_dist > min_distance_mm)[0]
    if far_indices.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    # Subsample uniformly — sort by distance, take every Kth.
    if far_indices.size > n_anchors:
        step = far_indices.size // n_anchors
        far_indices = far_indices[::step][:n_anchors]

    return base_points[far_indices].astype(np.float32)


# MediaPipe FaceMesh FACE_OVAL — the 36 documented landmark indices that
# form the face perimeter. Sourced from
#   @mediapipe/tasks-vision → FaceLandmarker.FACE_LANDMARKS_FACE_OVAL
# (a list of edge pairs; the set of unique indices below is its vertex set).
# MediaPipe guarantees these indices are stable across photos of the same
# model version — each index has a fixed anatomical meaning (e.g. 10 = top
# of forehead, 152 = chin tip, 234 = left cheek edge).
FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)


def _outer_ring_mask(n_landmarks: int) -> np.ndarray:
    """Boolean mask of length n_landmarks; True at indices that are part of
    MediaPipe's documented face-oval perimeter."""
    mask = np.zeros(n_landmarks, dtype=bool)
    for i in FACE_OVAL_INDICES:
        if i < n_landmarks:
            mask[i] = True
    return mask


# MediaPipe inner-lip landmark indices.
# 13 = upper lip bottom (inner edge), 14 = lower lip top (inner edge).
# The vertical gap between these = the "lip openness" of the photo.
UPPER_LIP_INNER_IDX = 13
LOWER_LIP_INNER_IDX = 14

# MediaPipe landmark 4 = nose tip. Used as the dividing line between
# "upper face" (forehead, eyes, upper cheeks) and "lower face" (lower
# cheeks, lips, jaw, chin). For mouth/lip morphs, every landmark above
# the nose tip's Y is pinned to zero displacement — the lip-parted /
# mouth-open photos legitimately move jaw and lips DOWN, and without
# explicit upper-face anchors the TPS field smoothly propagates some of
# that downward motion into the eyes / forehead / hair, deforming the
# upper face.
NOSE_TIP_LANDMARK_INDEX = 4

# MediaPipe nose landmarks below the nose-tip Y that should ALSO be
# anchored during lip/mouth morphs — outer nostrils, alae, nose-cheek
# junction. Without these the TPS interpolation lets the lip motion
# propagate up into the nostril region, distorting the nose. The
# philtrum / nose-lip junction landmarks (94, 164, 0) are NOT anchored
# here so the upper lip area can still move naturally.
NOSE_ANCHOR_LANDMARK_IDS = (
    # Nose tip / under-nose strip
    1, 2, 5, 19, 94,
    # Outer nostrils + rim
    98, 327, 102, 331,
    # Alae + widest nose width
    75, 305, 49, 279,
    # Lateral nose (under-eye to nose)
    60, 290, 64, 294,
    # Under-nostril / nose-cheek base
    99, 328, 240, 460,
    # Nasolabial / nose-cheek junction (the area that USED to be free
    # below the nose-tip threshold but visually belongs to the nose,
    # not the cheek)
    219, 439, 218, 438, 235, 455,
    # Philtrum sides (small contribution but reduces nostril flare
    # leaking down to the upper-lip outer ring)
    37, 267,
)

# Anatomically RIGID landmark indices — points that don't move when the
# subject smiles, blinks, opens mouth, or otherwise morphs. Used to
# Procrustes-align each non-neutral photo's landmarks onto neutral's
# coordinate frame so we cancel per-photo pose / scale / centering noise
# WITHOUT washing out the real morph signal (chin / lip / eyelid motion).
#
# Eye CORNERS (not eyelids — corners are bony, don't move with blink):
#   33  = right eye outer corner
#   133 = right eye inner corner
#   362 = left eye inner corner
#   263 = left eye outer corner
# Nose BRIDGE (top of nose, between eyes — doesn't move with mouth or eyes):
#   168 = nose bridge top
#   6   = nose bridge between eyebrows
#   197 = nose bridge mid
# Ear tragus (only present in some MediaPipe configs; safe to include).
RIGID_LANDMARK_INDICES = (33, 133, 362, 263, 168, 6, 197)


def _parametric_eye_close_target(
    neutral: np.ndarray, current_target: np.ndarray,
) -> np.ndarray:
    """Replace the eye-perimeter landmarks in `current_target` with a
    parametric closure: upper-lid center drops to eye-vertical-center;
    corners stay at neutral position; intermediate upper-lid landmarks
    taper linearly with lateral distance from center. Lower lid moves
    up by 20% of the corresponding upper drop. Same logic per eye.

    Returns a new (N, 3) array; only the eye landmarks differ from
    current_target.
    """
    # MediaPipe eye landmark groups.
    R_OUTER, R_INNER = 33, 133
    L_OUTER, L_INNER = 263, 362
    # Upper-lid arc from outer corner to inner corner (excluding corners).
    R_UPPER_LID = [246, 161, 160, 159, 158, 157, 173]
    L_UPPER_LID = [466, 388, 387, 386, 385, 384, 398]
    # Lower-lid arc.
    R_LOWER_LID = [7, 163, 144, 145, 153, 154, 155]
    L_LOWER_LID = [249, 390, 373, 374, 380, 381, 382]
    LOWER_FRAC = 0.2   # lower-lid moves up by 20% of upper drop

    out = current_target.copy()

    def _close_eye(outer_id, inner_id, upper_ids, lower_ids):
        # Corners: fix to neutral position (zero displacement).
        out[outer_id] = neutral[outer_id]
        out[inner_id] = neutral[inner_id]
        # Use neutral positions of corners + lids to define geometry.
        cx = 0.5 * (neutral[outer_id, 0] + neutral[inner_id, 0])
        half_w = abs(neutral[outer_id, 0] - neutral[inner_id, 0]) * 0.5
        if half_w < 1e-6:
            return
        # Eye vertical center: midpoint of upper-lid center and lower-lid
        # center Y values (in neutral). Upper drops to this Y at full
        # closure.
        upper_center_id = upper_ids[len(upper_ids) // 2]
        lower_center_id = lower_ids[len(lower_ids) // 2]
        eye_center_y = 0.5 * (
            neutral[upper_center_id, 1] + neutral[lower_center_id, 1]
        )
        # SMOOTH closed-lid CURVE. Target Y = cosine-tapered lerp from
        # corner_y (average of outer + inner corner) to eye_center_y.
        # We do NOT use each landmark's own neutral Y as the base — the
        # neutral Ys are slightly noisy per landmark (MediaPipe doesn't
        # land them on a perfect arc), and using them as the base would
        # propagate that noise into the closed shape as wavy bumps.
        # Building the target purely from corner_y + eye_center_y +
        # cosine taper gives a clean smooth arc.
        corner_y = 0.5 * (neutral[outer_id, 1] + neutral[inner_id, 1])
        def _taper(x_val):
            t = min(1.0, abs(x_val - cx) / half_w)
            return 0.5 * (1.0 + float(np.cos(np.pi * t)))
        for lid_id in upper_ids:
            x = neutral[lid_id, 0]
            weight = _taper(x)
            # Lerp from corner_y (at weight=0) to eye_center_y (at weight=1).
            new_y = corner_y + weight * (eye_center_y - corner_y)
            out[lid_id, 0] = neutral[lid_id, 0]
            out[lid_id, 1] = new_y
            out[lid_id, 2] = neutral[lid_id, 2]
        for lid_id in lower_ids:
            x = neutral[lid_id, 0]
            weight = _taper(x) * LOWER_FRAC
            new_y = corner_y + weight * (eye_center_y - corner_y)
            out[lid_id, 0] = neutral[lid_id, 0]
            out[lid_id, 1] = new_y
            out[lid_id, 2] = neutral[lid_id, 2]

    _close_eye(R_OUTER, R_INNER, R_UPPER_LID, R_LOWER_LID)
    _close_eye(L_OUTER, L_INNER, L_UPPER_LID, L_LOWER_LID)
    return out


def _upper_face_mask(landmarks: np.ndarray) -> np.ndarray:
    """Boolean mask: True for landmarks above the nose-tip Y.
    Used to anchor the upper face during lip/mouth morphs."""
    nose_y = float(landmarks[NOSE_TIP_LANDMARK_INDEX, 1])
    return landmarks[:, 1] > nose_y


def _lower_face_mask(landmarks: np.ndarray) -> np.ndarray:
    """Boolean mask: True for landmarks at or below the nose-tip Y.
    Used to anchor the lower face during eye morphs (so a blink doesn't
    propagate down through the cheeks)."""
    nose_y = float(landmarks[NOSE_TIP_LANDMARK_INDEX, 1])
    return landmarks[:, 1] <= nose_y


def _procrustes_align(
    target: np.ndarray, reference: np.ndarray, anchor_mask: np.ndarray
) -> np.ndarray:
    """Similarity-align (rotation + uniform scale + translation) `target`
    onto `reference` using the anchor-masked landmarks for the fit.

    Why uniform scale (Umeyama 1991, not strict Kabsch): per-photo recon
    produces slightly different scalePixToMm values (3% spread observed in
    your bundle: 0.356 → 0.368). That's real camera-distance / face-IPD
    variation across photos — not morph signal. Allowing uniform scale in
    the alignment absorbs it.

    Why uniform scale only (not affine): non-uniform scale would mask real
    morph shape changes (mouth_open does widen the face slightly).
    """
    src = target[anchor_mask]      # (K, 3) anchor points in target frame
    dst = reference[anchor_mask]   # (K, 3) anchor points in reference frame

    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    src_h = src - src_c
    dst_h = dst - dst_c

    # Umeyama similarity: SVD of cross-covariance gives rotation; trace
    # ratio gives scale.
    H = src_h.T @ dst_h / src.shape[0]
    U, S, Vt = np.linalg.svd(H)
    # Reflection guard.
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    var_src = float((src_h * src_h).sum() / src.shape[0])
    s = (S * np.array([1.0, 1.0, d])).sum() / max(var_src, 1e-12)
    t = dst_c - s * R @ src_c

    aligned = (s * (R @ target.T)).T + t
    return aligned


def main() -> int:
    global INPUT_DIR
    import argparse
    parser = argparse.ArgumentParser(description="Build the morph rig from a recon bundle.")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR,
                        help=f"Directory with PLY files + bundle JSON (default: {INPUT_DIR.name})")
    args = parser.parse_args()
    INPUT_DIR = args.input_dir

    loader = _import_loader_module()

    if not INPUT_DIR.exists():
        print(f"[err] missing input dir: {INPUT_DIR}")
        return 1
    print(f"Input dir: {INPUT_DIR}")

    # Pick PLY mode (head preferred when present) + matching bundle.
    plys, mode = loader.discover_ply_files(INPUT_DIR)
    bundle_path = loader.discover_bundle_path(INPUT_DIR, mode)
    print(f"PLY mode: {mode}  ({len(plys)} files)")
    print(f"Bundle:   {bundle_path.name}")
    if not bundle_path.exists():
        print(f"[err] missing bundle: {bundle_path}")
        return 1
    bundle = loader.load_bundle(bundle_path)

    # Identify and load the base mesh (neutral photo).
    if "neutral" not in bundle:
        print("[err] bundle missing 'neutral' role")
        return 1
    base_bp = bundle["neutral"]
    base_ply_path = INPUT_DIR / base_bp.ply_filename
    if not base_ply_path.exists():
        print(f"[err] missing base PLY: {base_ply_path}")
        return 1
    print(f"Loading base mesh: {base_ply_path.name}")
    base_mesh = loader.load_ply(base_ply_path)
    print(
        f"  verts={base_mesh.num_points}, tris={base_mesh.num_cells}, "
        f"colors={'yes' if base_mesh.colors is not None else 'no'}"
    )

    # Detect background color from the NEUTRAL photo. Sample only the TOP
    # corners (top-left + top-right strips) — bottom corners almost always
    # hit the subject's shirt + photo edge, which pulled the median toward
    # the shirt color (pinkish). Top corners hit pure backdrop above the
    # head, which is what we want.
    bg_color = None
    try:
        from PIL import Image as _Image
        neutral_photo_path = INPUT_DIR / base_bp.filename
        if neutral_photo_path.exists():
            img_arr = np.asarray(_Image.open(neutral_photo_path).convert("RGB"))
            H, W = img_arr.shape[:2]
            # Sample top strip width — narrow enough to skip the head,
            # wide enough to average noise. Heuristic: 10% of image height
            # for vertical strip, ~25% of width for horizontal extent per
            # corner (leaves a head-width gap in the middle).
            strip_h = max(1, H // 10)
            corner_w = max(1, W // 4)
            corners = np.concatenate([
                img_arr[:strip_h, :corner_w].reshape(-1, 3),
                img_arr[:strip_h, -corner_w:].reshape(-1, 3),
            ])
            bg_color = np.median(corners, axis=0).astype(np.uint8)
            print(f"Detected background color from {base_bp.filename} top corners: "
                  f"RGB({int(bg_color[0])}, {int(bg_color[1])}, {int(bg_color[2])})")
        else:
            print(f"[warn] cannot sample background — photo not found at {neutral_photo_path}")
    except Exception as e:
        print(f"[warn] background-color detection failed: {e!r}")

    # Verify all required morph-role landmarks are present.
    for r in MORPH_ROLES:
        if r not in bundle or bundle[r].landmarks_3d is None:
            print(f"[err] bundle missing landmarks for role={r}")
            return 1

    # Use whatever landmark count each photo carries — MediaPipe might emit
    # 468 (face only), 478 (with iris), or other counts in future model
    # versions. Don't assume.
    #
    # For TPS we need shared correspondence: landmarks[i] in photo A must
    # mean the same anatomical point as landmarks[i] in photo B. MediaPipe
    # guarantees this within a fixed model version (the index assignment is
    # part of the model). Take N = min(all counts) so the same index range
    # is valid across all 5 photos, even if some photos returned fewer.
    def _validate(arr: np.ndarray, role: str) -> int:
        if arr is None:
            raise ValueError(f"{role}: missing landmarks")
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"{role}: landmarks must be (N, 3); got {arr.shape}")
        return arr.shape[0]

    all_counts = {r: _validate(bundle[r].landmarks_3d, r) for r in loader.ROLES if r in bundle}
    n_landmarks = min(all_counts.values())
    print(f"\nLandmark counts per photo: {all_counts}")
    print(f"Using N = {n_landmarks} (min across photos)")

    # ── NORMALIZE per-photo scale using inter-ocular distance ────────────
    #
    # Each photo's recon produces landmarks at a slightly different absolute
    # scale (3-5% variation across the 5 photos in your bundle: scalePixToMm
    # ranges 0.356-0.368). Without correction, that scale drift gets encoded
    # as "head growing/shrinking" pulses in the rendered animation.
    #
    # Inter-ocular distance (outer eye corner to outer eye corner) is bony
    # and fixed in real life — it varies in the landmarks ONLY because of
    # per-photo recon scale drift. We use it to compute a uniform scale
    # factor mapping each photo's landmarks onto neutral's IOD. After this,
    # all 5 photos' landmarks live at the same effective scale.
    EYE_R, EYE_L = 33, 263  # outer corners

    def _iod(lm: np.ndarray) -> float:
        return float(np.linalg.norm(lm[EYE_R] - lm[EYE_L]))

    raw_landmarks = {
        r: bundle[r].landmarks_3d[:n_landmarks]
        for r in loader.ROLES if r in bundle
    }
    iod_neutral = _iod(raw_landmarks["neutral"])
    print(f"\nInter-ocular distance normalization (target = neutral's IOD = {iod_neutral:.2f} mm):")
    normalized_landmarks: dict[str, np.ndarray] = {}
    for role, lm in raw_landmarks.items():
        iod_r = _iod(lm)
        scale = iod_neutral / iod_r
        centroid = lm.mean(axis=0)
        normalized_landmarks[role] = ((lm - centroid) * scale) + centroid
        print(f"  {role}: raw IOD = {iod_r:.2f} mm → scale × {scale:.4f}")

    neutral_landmarks = normalized_landmarks["neutral"]

    # Use the full FACE_OVAL (36 landmarks) for both Procrustes alignment AND
    # TPS zero-displacement anchoring. Best balance for prototype v1:
    #   - More anchors = more stable similarity fit (rotation + uniform scale +
    #     translation)
    #   - Includes jaw — yes, jaw moves on mouth_open, but full-perimeter
    #     alignment averages over many points, so jaw drift is one signal
    #     among 36, not the dominant one.
    #
    # The fundamental tradeoff (no clean way around it for v1):
    #   - Anchoring jaw = treats some real morph as pose noise. mouth_open
    #     gets DAMPENED. Result is morph that looks reasonable at audio-
    #     driven weights (0.2–0.5).
    #   - Excluding jaw = fewer alignment anchors, noisier fit, residual drift
    #     leaks into all morphs.
    # The former is more forgiving. Accept it; iterate later if needed.
    full_outer = _outer_ring_mask(n_landmarks)
    alignment_mask = full_outer
    tps_anchor_mask = full_outer
    print(
        f"Anchor mask (full face oval): {int(full_outer.sum())} landmarks "
        f"— used for both Procrustes alignment and TPS zero-anchoring"
    )

    # FAR ANCHORS — synthetic zero-displacement anchor points outside the
    # face region (hair, neck, shoulders). Without these, the TPS field
    # extrapolates the face morph beyond the 468-landmark cluster and the
    # whole head visibly squishes / shoulders warp when the mouth opens.
    far_anchors = _generate_far_anchors(
        base_mesh.points, neutral_landmarks, min_distance_mm=60.0, n_anchors=40
    )
    print(
        f"Far anchors (synthetic, zero displacement): {far_anchors.shape[0]} mesh points "
        f"farther than 60 mm from any face landmark"
    )

    # CUT THE LIP HOLE EARLY (was previously after the TPS solve). We need
    # the BOUNDARY VERTS now so we can use them as additional TPS source
    # points for the lip / mouth morphs — each boundary vert is cleanly
    # classified as upper or lower (it sits unambiguously on one side of
    # the cut polygon) and gets a delta interpolated along X from the
    # same-side inner-lip landmarks. That replaces the previous fix-by-
    # smoothing approach: the TPS no longer has a coincident-source-with-
    # opposite-deltas singularity, so the field is smooth across the lip
    # rim and no mesh vert is misclassified.
    head_tris_initial = base_mesh.triangles.astype(np.int32)
    (new_head_points, head_tris_cut, upper_bv_idx, lower_bv_idx,
     new_head_colors, new_head_normals, n_lip_removed,
     upper_region_idx, lower_region_idx) = cut_lip_hole(
        base_mesh.points, head_tris_initial, neutral_landmarks,
        base_colors=base_mesh.colors,
        base_normals=base_mesh.normals,
    )
    # The clipper added new verts at the polygon edges. Replace the
    # base_mesh point/triangle/color/normal arrays so subsequent code
    # (TPS, mouth-mesh concat, save) sees the post-clip mesh.
    n_added = len(new_head_points) - len(base_mesh.points)
    base_mesh.points = new_head_points
    base_mesh.triangles = head_tris_cut
    if new_head_colors is not None:
        base_mesh.colors = new_head_colors
    if new_head_normals is not None:
        base_mesh.normals = new_head_normals
    # Pad tcoords with zeros for the new boundary verts so length matches
    # (UV isn't used by our FLAT-shaded renderer, but the sample-PLY
    # writer expects equal lengths).
    if base_mesh.tcoords is not None and n_added > 0:
        base_mesh.tcoords = np.vstack([
            base_mesh.tcoords,
            np.zeros((n_added, 2), dtype=base_mesh.tcoords.dtype),
        ])
    print(
        f"\nLip-hole cut (single-loop topology, all path verts replaced): removed "
        f"{n_lip_removed} head triangles, boundary verts: upper={len(upper_bv_idx)} "
        f"(copies, anchor to upper lip), lower={len(lower_bv_idx)} (copies, anchor to lower lip)"
    )

    # GLASSES-FRAME ANCHORS for TPS. Detect the glasses verts and
    # subsample to ~150 spatially-uniform points. These get added as
    # zero-delta extra sources to every TPS solve below, so the TPS
    # field is mathematically constrained to stay near zero around the
    # frame — no more shadow-area tearing from the old per-vertex zeroing
    # approach (which forced glasses verts to 0 displacement while the
    # surrounding face skin still morphed at full strength).
    glasses_anchor_pos, glasses_mask = detect_and_subsample_glasses_anchors(
        base_mesh.points, base_mesh.triangles,
        base_mesh.colors, neutral_landmarks,
    )
    if glasses_anchor_pos is not None:
        print(
            f"Glasses TPS anchors: {len(glasses_anchor_pos)} subsampled points "
            f"(from {int(glasses_mask.sum())} total glasses-mask verts)"
        )
    else:
        print("Glasses TPS anchors: NONE (no vertex colors or no frame detected)")

    # Compute per-vertex displacement field for each morph direction.
    # TPS-fit on the LANDMARK DELTAS so the resulting field IS the
    # displacement field at any 3D point.
    displacements = {}
    per_role_target_landmarks: dict[str, np.ndarray] = {}
    print(
        f"\nComputing TPS displacement fields (468 landmarks → "
        f"{base_mesh.num_points:,} vertices, {len(MORPH_ROLES)} directions)..."
    )
    # Pre-compute the upper-face anchor mask (landmarks above the nose tip).
    # For lip/mouth morphs, these landmarks get ZERO displacement applied —
    # the lip-parted / mouth-open photos move chin and lips DOWN, and
    # without explicit anchors the TPS field smoothly propagates some of
    # that into eyes / forehead / hair.
    upper_face = _upper_face_mask(neutral_landmarks)
    lower_face = _lower_face_mask(neutral_landmarks)
    print(f"Upper-face landmarks (above nose tip Y): {int(upper_face.sum())}")
    print(f"Lower-face landmarks (at/below nose tip Y): {int(lower_face.sum())}")

    # Lip-closure correction: factor of lip_parted delta to apply at the
    # base state so the rest pose looks CLOSED (the source neutral photo
    # may have had lips slightly parted). Derived from landmark Y gap
    # between upper-inner-lip (13) and lower-inner-lip (14):
    #   correction = -gap_neutral / gap_lip_parted_delta
    # Computed below when we process the lips_parted morph; clamped to
    # [-1, 0] so we don't over-close past the actual closed state.
    lip_closure_correction = 0.0

    for role in MORPH_ROLES:
        # Use IOD-normalized landmarks (all 5 photos now at same effective scale).
        target_raw = normalized_landmarks[role]

        # Procrustes-align target onto neutral. With IOD normalization done
        # already, this only handles rotation + translation (uniform scale
        # is still allowed for residual; should be ≈ 1.0).
        target_aligned = _procrustes_align(target_raw, neutral_landmarks, alignment_mask)

        # PARAMETRIC EYE-CLOSED TARGET. MediaPipe can't reliably detect
        # eyelid landmarks on a closed-eye photo — the landmarks land on
        # the closed lid skin without a visible eye opening, producing
        # noisy, discontinuous positions. Photo-derived deltas then make
        # the eyelids morph in jerky, asymmetric ways.
        #
        # Replace the photo-derived eye target with a smooth analytic
        # closure: upper lid CENTER drops to the eye-vertical-center,
        # lateral taper toward corners (corners stay anchored, full
        # closure at the middle). Lower lid moves up by 20% of the
        # upper drop. Same logic mirrored for both eyes.
        if role == "eye_closed":
            target_aligned = _parametric_eye_close_target(
                neutral_landmarks, target_aligned
            )

        # Pick per-morph anchor set:
        #   lip/mouth morphs: anchor outer ring + ALL upper-face landmarks.
        #                     Only the lower face (lips, jaw, chin) deforms.
        #   eye_closed: anchor outer ring + lower face + BROW landmarks.
        #               Only the eye perimeter contributes to the TPS field.
        #               Previously brows were left free → they moved a lot
        #               during every blink (coupled to the eye_closed source
        #               photo's brow relaxation). User wants brow motion
        #               DECOUPLED from blinking.
        if role in ("lips_parted", "mouth_open"):
            morph_anchor_mask = tps_anchor_mask | upper_face
            # Also pin the outer-nostril / alae landmarks (option 3 of
            # the nose-rigidity discussion): nose stays mostly fixed
            # during lip morphs, but the philtrum / upper lip area is
            # left free so the upper lip can still move naturally.
            for _idx in NOSE_ANCHOR_LANDMARK_IDS:
                if _idx < n_landmarks:
                    morph_anchor_mask[_idx] = True
        elif role == "eye_closed":
            # Anchor EVERYTHING except the 32 eye-perimeter landmarks.
            # Source photo has residual face shift (forehead +2 mm, lower
            # face shifts) on top of the actual eyelid closure (-4 mm).
            # Without anchoring forehead + cheeks, TPS distributes
            # displacement broadly → eyelids barely close and surrounding
            # face moves a lot. With this tight anchor, the displacement
            # field concentrates entirely on the eye area.
            EYE_PERIMETER_IDS = [
                33, 7, 163, 144, 145, 153, 154, 155, 133,
                173, 157, 158, 159, 160, 161, 246,
                263, 249, 390, 373, 374, 380, 381, 382, 362,
                398, 384, 385, 386, 387, 388, 466,
            ]
            morph_anchor_mask = np.ones(n_landmarks, dtype=bool)
            morph_anchor_mask[EYE_PERIMETER_IDS] = False
        else:
            morph_anchor_mask = tps_anchor_mask

        # Diagnostic: outer-ring drift before/after alignment.
        outer_drift = np.linalg.norm(
            target_raw[tps_anchor_mask] - neutral_landmarks[tps_anchor_mask], axis=1
        )
        outer_residual = np.linalg.norm(
            target_aligned[tps_anchor_mask] - neutral_landmarks[tps_anchor_mask], axis=1
        )

        # If this is the lips_parted morph, derive the lip-closure
        # correction factor from the inner-lip Y gap. The target REST
        # gap is REST_LIP_OPEN_MM (1 mm by default) — natural talking
        # rest has lips slightly parted, not fully clenched. With this
        # set to 0 the rest pose is fully closed; with 1 mm it sits
        # ~1 mm apart at silence.
        REST_LIP_OPEN_MM = 1.0
        if role == "lips_parted":
            gap_neutral = float(
                neutral_landmarks[UPPER_LIP_INNER_IDX, 1]
                - neutral_landmarks[LOWER_LIP_INNER_IDX, 1]
            )
            delta = target_aligned - neutral_landmarks
            gap_delta = float(
                delta[UPPER_LIP_INNER_IDX, 1] - delta[LOWER_LIP_INNER_IDX, 1]
            )
            if abs(gap_delta) > 1e-3:
                raw = (REST_LIP_OPEN_MM - gap_neutral) / gap_delta
                # Clamp: still capped at fully eliminating the parted
                # delta on the close side. On the open side, allow up
                # to +0.3 (30% of the wide-open photo) so we don't
                # accidentally over-open at rest.
                lip_closure_correction = float(max(-1.0, min(0.3, raw)))
            else:
                lip_closure_correction = 0.0
            print(
                f"        neutral inner-lip gap = {gap_neutral:.2f} mm, "
                f"morph delta gap = {gap_delta:.2f} mm, "
                f"rest open target = {REST_LIP_OPEN_MM:.1f} mm → "
                f"correction factor = {lip_closure_correction:.4f}"
            )

        # 1816 boundary verts snapped onto the lip lines = many points
        # near-collinear in 3D. RBF with smoothing=0 goes singular here.
        # Small smoothing (0.5) regularises without letting the frame
        # anchors leak (frame held by 117 glasses anchors + far anchors).
        if role in ("lips_parted", "mouth_open"):
            smoothing = 0.5
        else:
            smoothing = 0.0

        # For lip / mouth morphs: THREE-ROUND TPS architecture.
        #
        #   Round 1 (upper lip): includes UPPER inner-lip landmarks +
        #     upper boundary verts; EXCLUDES lower inner-lip landmarks.
        #   Round 2 (lower lip): includes LOWER inner-lip landmarks +
        #     lower boundary verts; EXCLUDES upper inner-lip landmarks.
        #   Round 3 (rest of face): no inner-lip landmarks at all, no
        #     boundary verts — purely the non-lip face deformation.
        #
        # Combine per mesh vert by region:
        #   - in lip region & Y > midline → use disp_upper
        #   - in lip region & Y < midline → use disp_lower
        #   - outside lip region          → use disp_rest
        #
        # Why this works: by NEVER mixing upper-side and lower-side
        # constraints in a single TPS solve, the coincident-source
        # singularity at landmarks 13 & 14 is mathematically impossible.
        # Each upper-rim mesh vert gets ONLY upward-pulling constraints;
        # each lower-rim mesh vert gets ONLY downward-pulling ones. No
        # cross-bleeding, no wave.
        t0 = time.perf_counter()
        if role in ("lips_parted", "mouth_open"):
            (upper_bv_pos, upper_bv_delta, lower_bv_pos, lower_bv_delta,
             midline_curves) = compute_boundary_vert_deltas_known_sides(
                base_mesh.points, upper_bv_idx, lower_bv_idx,
                neutral_landmarks, target_aligned,
            )
            u_xs, u_ys, l_xs, l_ys = midline_curves
            # poly_y_mid kept around as a single SCALAR Y for the lip-
            # region band test (within 10 mm of midline Y). The classification
            # of upper-vs-lower uses the per-X midline curve via
            # _classify_above_per_x_midline below.
            poly_y_mid = float(
                (neutral_landmarks[UPPER_INNER_LIP_IDS, 1].mean() +
                 neutral_landmarks[LOWER_INNER_LIP_IDS, 1].mean()) / 2.0
            )

            upper_inner_set = set(UPPER_INNER_LIP_IDS)
            lower_inner_set = set(LOWER_INNER_LIP_IDS)
            all_inner_set = upper_inner_set | lower_inner_set

            # Round 1: upper-lip. Exclude LOWER inner-lip landmarks.
            # Use the standard morph_anchor_mask (face oval + upper face
            # anchored at 0). The chin / jaw landmarks are LEFT IN with
            # their natural deltas — without them the cheek and lip-corner
            # motion stops cleanly at the lip region boundary, creating
            # the discontinuity that v43 had.
            r1_include = np.array(
                [i not in lower_inner_set for i in range(n_landmarks)], dtype=bool,
            )
            r1_extra_pos, r1_extra_delta = _stack_extras(
                upper_bv_pos, upper_bv_delta, glasses_anchor_pos,
            )
            disp_upper = _fit_tps_displacement(
                neutral_landmarks[r1_include], target_aligned[r1_include],
                base_mesh.points,
                outer_anchor_mask=morph_anchor_mask[r1_include],
                far_anchors=far_anchors,
                smoothing=smoothing,
                extra_sources=r1_extra_pos, extra_deltas=r1_extra_delta,
            )

            # Round 2: lower-lip. Mirror of round 1.
            r2_include = np.array(
                [i not in upper_inner_set for i in range(n_landmarks)], dtype=bool,
            )
            r2_extra_pos, r2_extra_delta = _stack_extras(
                lower_bv_pos, lower_bv_delta, glasses_anchor_pos,
            )
            disp_lower = _fit_tps_displacement(
                neutral_landmarks[r2_include], target_aligned[r2_include],
                base_mesh.points,
                outer_anchor_mask=morph_anchor_mask[r2_include],
                far_anchors=far_anchors,
                smoothing=smoothing,
                extra_sources=r2_extra_pos, extra_deltas=r2_extra_delta,
            )

            # Round 3: rest. Exclude ALL inner-lip landmarks; no boundary
            # verts. Glasses anchors still included so the rest-of-face
            # field doesn't tear at the frame either.
            r3_include = np.array(
                [i not in all_inner_set for i in range(n_landmarks)], dtype=bool,
            )
            r3_extra_pos, r3_extra_delta = _stack_extras(
                None, None, glasses_anchor_pos,
            )
            disp_rest = _fit_tps_displacement(
                neutral_landmarks[r3_include], target_aligned[r3_include],
                base_mesh.points,
                outer_anchor_mask=morph_anchor_mask[r3_include],
                far_anchors=far_anchors,
                smoothing=smoothing,
                extra_sources=r3_extra_pos, extra_deltas=r3_extra_delta,
            )

            # Three-category classification by the two lip lines:
            #   Y > upper inner-lip Y at vert's X  → use disp_upper
            #   Y < lower inner-lip Y at vert's X  → use disp_lower
            #   X outside lip X range              → use disp_rest (cheek)
            lip_x_min = float(u_xs[0])
            lip_x_max = float(u_xs[-1])
            in_x_range = (
                (base_mesh.points[:, 0] >= lip_x_min) &
                (base_mesh.points[:, 0] <= lip_x_max)
            )
            # TOPOLOGY-BASED classification from the igl.cut_mesh BFS
            # regions. The cut separates upper from lower along the lip
            # seam, so a vert in upper_region_idx is topologically on the
            # upper side regardless of its Y position — fixes the mixed-Y
            # triangle "bridge" problem the Y-test had with the new cut.
            n_mesh_pts = len(base_mesh.points)
            use_upper = np.zeros(n_mesh_pts, dtype=bool)
            use_lower = np.zeros(n_mesh_pts, dtype=bool)
            valid_u = upper_region_idx[upper_region_idx < n_mesh_pts]
            valid_l = lower_region_idx[lower_region_idx < n_mesh_pts]
            use_upper[valid_u] = True
            use_lower[valid_l] = True
            in_lip_region = use_upper | use_lower

            # NOSE FALLOFF: scale down displacement in the philtrum / nose
            # strip so the upper face stays still during lip morphs.
            # scale = 0 above philtrum top (LM 94); scale = 1 below upper
            # outer-lip top (LM 0); linear gradient in between. Anchored
            # forehead / nose-bridge area already has ~0 disp via the
            # upper-face anchor; this falloff catches the residual motion
            # that TPS smoothing lets bleed into the nostril area.
            _y_philtrum = float(neutral_landmarks[94, 1])
            _y_lip_top = float(neutral_landmarks[0, 1])
            _denom = max(_y_philtrum - _y_lip_top, 1e-6)
            _y_verts = base_mesh.points[:, 1].astype(np.float64)
            _nose_scale = np.clip(
                (_y_philtrum - _y_verts) / _denom,
                0.0, 1.0,
            ).astype(np.float32)
            # DEBUG MODE: replace TPS with uniform ±3mm to isolate
            # whether bridges come from TPS interaction or from
            # classification. Diagnostic uses uniform ±3 and looks
            # clean — if production with uniform also looks clean,
            # TPS is the cause; otherwise classification differs.
            UNIFORM_DEBUG = bool(int(os.environ.get("UNIFORM_DEBUG", "0")))
            if UNIFORM_DEBUG:
                disp = np.zeros_like(base_mesh.points)
                disp[use_upper, 1] = +3.0
                disp[use_lower, 1] = -3.0
                disp[upper_bv_idx, 1] = +3.0
                disp[lower_bv_idx, 1] = -3.0
                disp[upper_bv_idx, 0] = 0.0
                disp[upper_bv_idx, 2] = 0.0
                disp[lower_bv_idx, 0] = 0.0
                disp[lower_bv_idx, 2] = 0.0
                print("        [UNIFORM_DEBUG] forced disp = ±3mm Y by classification")
            else:
                disp = disp_rest.copy()
                disp[use_upper] = disp_upper[use_upper]
                disp[use_lower] = disp_lower[use_lower]
                # INDEX-BASED OVERRIDE for the cut boundary verts. Two
                # copies of a coincident loop vert have the SAME Y so the
                # position-based test above can't tell them apart — and
                # would assign both to the same lip side, undoing the
                # topology split. Force each boundary vert's displacement
                # by its INDEX (upper_bv → disp_upper, lower_bv → disp_lower).
                if len(upper_bv_idx):
                    disp[upper_bv_idx] = disp_upper[upper_bv_idx]
                if len(lower_bv_idx):
                    disp[lower_bv_idx] = disp_lower[lower_bv_idx]

            # Apply the nose-area Y falloff. Scales disp to ~0 in the
            # philtrum / nostril strip, full motion below the upper-lip
            # top. Reduces lip→nose motion bleed by ≥60% vs anchors alone.
            disp *= _nose_scale[:, None]

            print(
                f"        Three-round TPS combined: "
                f"upper={int(use_upper.sum())} verts, lower={int(use_lower.sum())} verts, "
                f"rest={int((~in_lip_region).sum())} verts"
            )
        else:
            # eye_closed / other single-pass morphs. Add glasses anchors
            # as extras so the frame doesn't tear.
            other_extra_pos, other_extra_delta = _stack_extras(
                None, None, glasses_anchor_pos,
            )
            disp = _fit_tps_displacement(
                neutral_landmarks, target_aligned, base_mesh.points,
                outer_anchor_mask=morph_anchor_mask,
                far_anchors=far_anchors,
                smoothing=smoothing,
                extra_sources=other_extra_pos, extra_deltas=other_extra_delta,
            )
        ms = (time.perf_counter() - t0) * 1000
        disp_mag = np.linalg.norm(disp, axis=1)
        print(
            f"  [ok] {role}: max-disp={disp_mag.max():.2f} mm, "
            f"mean-disp={disp_mag.mean():.2f} mm, {ms:.0f} ms"
        )
        print(
            f"        outer-ring drift before align: max={outer_drift.max():.2f} mm, "
            f"mean={outer_drift.mean():.2f} mm; "
            f"after align: max={outer_residual.max():.2f} mm"
        )
        displacements[role] = disp
        # Capture per-role target landmarks so jaw_drop can use them
        # as TPS sources at the post-morph positions. (Procrustes-aligned
        # targets — same coordinate frame as neutral_landmarks.)
        per_role_target_landmarks[role] = target_aligned

    # --- Synthetic brow_raise morph: no source photo, built analytically.
    # Brow landmarks lift +Y by BROW_RAISE_BROW_DY_MM, central forehead
    # landmarks lift +Y by BROW_RAISE_FOREHEAD_DY_MM (smaller — for a
    # graduated forehead-skin response), everything else anchored.
    # Decoupled from blink: drives via its own procedural weight at
    # render time. smoothing=0.0 so anchored landmarks stay put.
    print(
        f"\nBuilding synthetic brow_raise morph (brow +{BROW_RAISE_BROW_DY_MM} mm, "
        f"everything else anchored — TPS handles forehead falloff)..."
    )
    brow_target = neutral_landmarks.copy()
    for idx in BROW_LANDMARK_IDS:
        if idx < n_landmarks:
            brow_target[idx, 1] += BROW_RAISE_BROW_DY_MM
    brow_anchor_mask = np.ones(n_landmarks, dtype=bool)
    for idx in BROW_LANDMARK_IDS:
        if idx < n_landmarks:
            brow_anchor_mask[idx] = False
    brow_extra_pos, brow_extra_delta = _stack_extras(
        None, None, glasses_anchor_pos,
    )
    t0 = time.perf_counter()
    disp_brow_raise = _fit_tps_displacement(
        neutral_landmarks, brow_target, base_mesh.points,
        outer_anchor_mask=brow_anchor_mask,
        far_anchors=far_anchors,
        smoothing=0.0,
        extra_sources=brow_extra_pos, extra_deltas=brow_extra_delta,
    )
    ms_b = (time.perf_counter() - t0) * 1000
    br_mag = np.linalg.norm(disp_brow_raise, axis=1)
    print(
        f"  [ok] brow_raise: max-disp={br_mag.max():.2f} mm, "
        f"mean-disp={br_mag.mean():.4f} mm, {ms_b:.0f} ms"
    )
    displacements["brow_raise"] = disp_brow_raise

    # --- Compute SCALED MORPHED landmark + mesh positions (v191 fix).
    # The jaw_drop TPS sources must match what RENDER actually applies.
    # Render scales lp/mo by lp_scale / mo_scale (auto-calibrated from
    # the photo data) and applies a mo_gate (= clip(...) around lip seam Y).
    # Previously (v189) I used the UNSCALED photo deltas here, which put
    # the morphed landmarks 30-42 mm below neutral — far past what render
    # ever produces, leading to massive upward TPS corrections at lip
    # landmarks and visible triangular stretches in the chin tissue.
    # Now: use the same lp_scale, mo_scale, and gate formula as render.
    from morph_calibration import (
        auto_calibrate_morph_scales as _auto_calibrate,
    )

    lp_target_aligned = per_role_target_landmarks["lips_parted"]
    mo_target_aligned = per_role_target_landmarks["mouth_open"]
    _lp_scale_jaw, _mo_scale_jaw = _auto_calibrate(
        base_mesh.points,
        displacements["lips_parted"],
        displacements["mouth_open"],
    )
    lp_delta_at_lms = _lp_scale_jaw * (lp_target_aligned - neutral_landmarks)
    mo_delta_at_lms = _mo_scale_jaw * (mo_target_aligned - neutral_landmarks)
    # mo_gate matches the render's gate (`(lip_seam_y - y) / 2 + 0.5`).
    # The seam Y comes from LM 13 (upper inner lip midline) — data, not a
    # hardcoded constant. The RAMP = 2.0 is the only shared design value;
    # it's defined in 13_render_frames.py as RAMP and duplicated here.
    _MO_GATE_RAMP = 2.0
    _mo_lip_seam_y_lms = float(neutral_landmarks[13, 1])
    mo_gate_at_lms = np.clip(
        (_mo_lip_seam_y_lms - neutral_landmarks[:, 1]) / _MO_GATE_RAMP + 0.5,
        0.0, 1.0,
    ).astype(np.float32)
    mo_gated_delta_at_lms = mo_gate_at_lms[:, None] * mo_delta_at_lms
    morphed_landmarks = (
        neutral_landmarks
        + lp_delta_at_lms
        + mo_gated_delta_at_lms
    ).astype(np.float32)

    # MORPHED MESH: at full render weights = base + lp_scale × disp_lp
    # + mo_scale × mo_gate × disp_mo. This is what each mesh vert is at
    # at full lp_w + mo_w (= max viseme magnitude).
    _mo_gate_mesh = np.clip(
        (_mo_lip_seam_y_lms - base_mesh.points[:, 1]) / _MO_GATE_RAMP + 0.5,
        0.0, 1.0,
    ).astype(np.float32)
    morphed_mesh = (
        base_mesh.points
        + _lp_scale_jaw * displacements["lips_parted"]
        + _mo_scale_jaw * _mo_gate_mesh[:, None] * displacements["mouth_open"]
    ).astype(np.float32)
    print(
        f"  jaw_drop sources: using SCALED morphed landmark positions "
        f"(lp_scale={_lp_scale_jaw:.3f}, mo_scale={_mo_scale_jaw:.3f}). "
        f"Lower-inner-lip midline (LM 14) Y shift after scaled morph: "
        f"{morphed_landmarks[14, 1] - neutral_landmarks[14, 1]:+.2f} mm "
        f"(vs unscaled v189 shift = "
        f"{(lp_target_aligned[14, 1] - neutral_landmarks[14, 1]) + (mo_target_aligned[14, 1] - neutral_landmarks[14, 1]):+.2f})."
    )

    # --- Synthetic jaw_drop morph via MULTI-ROUND TPS (Plan A).
    # Same 3-round topology-split as lp_w / mo_w to keep the lip cut
    # clean. Round 1 upper-only, Round 2 lower-only, Round 3 rest;
    # composed by upper_region / lower_region BFS topology.
    JAW_DROP_MAX_MM = 8.0
    # Lower lip follows the chin 1:1 (2026-06-22, was 1/4). The JAW_BLUE_IDS
    # landmarks drop the full JAW_DROP_MAX_MM; combined with JAW_LOWER_IDS
    # chin-tip (152) also at full drop, the TPS field gives uniform Y
    # displacement in the central chin column between them.
    JAW_BLUE_FRAC = 1.0
    # Lower-lip + chin-philtrum landmarks that drop with the jaw at
    # JAW_BLUE_FRAC × JAW_DROP_MAX_MM. Includes both OUTER lower lip
    # (17, 84, 314, 181, 405) AND INNER lower lip midline (14, 178,
    # 88, 87, 317) — the inner-lip midline NEEDS to drop with the
    # jaw, otherwise the lower-teeth lip-cap (in 13_render_frames.py)
    # measures lip_drop=0 at the LM-14-nearest mesh vert and the
    # teeth never move. 18, 200 are chin philtrum below the lip.
    JAW_BLUE_IDS = (17, 84, 314, 18, 200, 87, 317, 181, 405,
                    14, 178, 88,
                    # 2026-06-22: added missing lower-inner-lip landmarks
                    # to densify the inner-lip cosine. Without them the
                    # inner lip alternates cosine anchors with 0-anchors
                    # (the upper-inner-lip line above), causing TPS to
                    # under-honor the inner-lip drop targets. The lip
                    # corners (78, 308) stay OUT — they're also in
                    # UPPER_INNER_LIP_IDS which would complicate the
                    # 3-round TPS composition.
                    95, 402, 318, 324)
    # Extended lower-jaw landmark set covering the full mandible
    # outline from chin tip (152) laterally toward the mandible angle.
    # Including more lateral landmarks at non-trivial weight makes the
    # jaw drop preserve its round/U shape instead of pinching narrow
    # at the chin while the sides stay anchored.
    JAW_LOWER_IDS = (
        152, 175, 199,           # chin midline
        148, 377,                # lateral chin
        176, 400,                # more lateral
        149, 378,                # lower jaw
        150, 379,                # further lateral
        136, 365,                # mandible mid-side
    )
    print(
        f"\nBuilding synthetic jaw_drop morph (3-round TPS, "
        f"max chin drop = {JAW_DROP_MAX_MM} mm)..."
    )
    # jaw_target defaults to source positions (= morphed landmarks) so
    # the jaw_anchor_mask=True landmarks contribute delta=0 at their
    # MORPHED positions. Affected landmarks below get their target's Y
    # overwritten to an ABSOLUTE Y (= neutral_Y + cosine_total). The
    # TPS solver then computes delta = target - source = absolute_Y
    # − morphed_Y = cosine_total − prior_morph_Y_delta. This makes the
    # jaw_drop contribute the REMAINING drop on top of the prior lip
    # morphs, so the lip lands at neutral_Y + cosine_total in total.
    jaw_target = morphed_landmarks.copy()
    jaw_anchor_mask = np.ones(n_landmarks, dtype=bool)
    # chin/mandible X-range computed from MORPHED landmarks (= neutral for
    # the mandible silhouette since lip morphs don't reach it, but we use
    # morphed_landmarks consistently for clarity).
    chin_x_jd = float(morphed_landmarks[152, 0])
    mand_half_w_jd = max(
        abs(float(morphed_landmarks[132, 0]) - chin_x_jd),
        abs(float(morphed_landmarks[361, 0]) - chin_x_jd),
        1.0,
    )
    import math as _math

    # Lip-line cosine curve parameters: derived from MORPHED lip-corner
    # positions, so if/when a future morph widens the mouth in X, the
    # cosine X-range updates automatically. Peak drop at the morphed lip
    # midline, zero at the morphed lip corners (LM 61 / 291).
    _lip_center_x = 0.5 * (float(morphed_landmarks[61, 0])
                           + float(morphed_landmarks[291, 0]))
    _lip_half_w = 0.5 * abs(float(morphed_landmarks[291, 0])
                             - float(morphed_landmarks[61, 0]))

    def _lip_cosine_dy(x: float) -> float:
        """Cosine taper, 0 at lip corners (and beyond), -JAW_DROP_MAX_MM at
        the lip midline X. Input X is the MORPHED X position."""
        t = abs(x - _lip_center_x) / max(_lip_half_w, 1e-6)
        if t >= 1.0:
            return 0.0
        return -JAW_DROP_MAX_MM * _math.cos(0.5 * _math.pi * t)

    # JAW_BLUE_IDS lip + chin-philtrum landmarks: absolute target Y =
    # neutral_Y + cosine_total. Cosine evaluated at the MORPHED X.
    # Delta at TPS = (neutral_Y + cosine) − morphed_Y = cosine − prior_morph.
    # CLAMP: target Y can't be ABOVE the morphed source Y (= no upward
    # pull from jaw_drop). If lp+mo already over-drops past the cosine
    # target, jaw_drop does nothing at that landmark instead of pulling
    # the lip back up (which produced the v189 triangular stretches).
    n_clamped_blue = 0
    for idx in JAW_BLUE_IDS:
        if idx < n_landmarks:
            morphed_x = float(morphed_landmarks[idx, 0])
            morphed_y = float(morphed_landmarks[idx, 1])
            cosine_total = _lip_cosine_dy(morphed_x)
            abs_target_y = float(neutral_landmarks[idx, 1]) + cosine_total
            # Clamp: keep target ≤ morphed Y (= delta ≤ 0 = no upward).
            # +Y is up, so "lower" = smaller Y. min() picks the lower.
            jaw_target[idx, 1] = min(abs_target_y, morphed_y)
            if abs_target_y > morphed_y:
                n_clamped_blue += 1
            jaw_anchor_mask[idx] = False
    # JAW_LOWER_IDS mandible silhouette: keeps the face-half-width cosine
    # for now. Same clamping rule.
    n_clamped_lower = 0
    for idx in JAW_LOWER_IDS:
        if idx < n_landmarks:
            x_dist = abs(float(morphed_landmarks[idx, 0]) - chin_x_jd)
            t = min(1.0, x_dist / mand_half_w_jd)
            weight = _math.cos(0.5 * _math.pi * t)
            morphed_y = float(morphed_landmarks[idx, 1])
            abs_target_y = (
                float(neutral_landmarks[idx, 1]) - weight * JAW_DROP_MAX_MM
            )
            jaw_target[idx, 1] = min(abs_target_y, morphed_y)
            if abs_target_y > morphed_y:
                n_clamped_lower += 1
            jaw_anchor_mask[idx] = False

    # --- Lower-lip-path classifier — divider built from MORPHED lower-
    # outer-lip landmark Y values (so the divider moves with the lip
    # morph). Lateral extension is horizontal at the morphed lip-corner Y.
    LOWER_LIP_PATH_LMS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291)
    _path_xy = morphed_landmarks[list(LOWER_LIP_PATH_LMS), :2].astype(np.float64)
    _path_xy = _path_xy[np.argsort(_path_xy[:, 0])]
    _path_x = _path_xy[:, 0]
    _path_y = _path_xy[:, 1]

    def _divider_y(x: float) -> float:
        if x <= _path_x[0]:
            return float(_path_y[0])
        if x >= _path_x[-1]:
            return float(_path_y[-1])
        return float(np.interp(x, _path_x, _path_y))

    _explicit_ids = set(JAW_BLUE_IDS) | set(JAW_LOWER_IDS)
    n_below = 0
    n_clamped_below = 0
    for i in range(n_landmarks):
        if i in _explicit_ids:
            continue
        x = float(morphed_landmarks[i, 0])
        y = float(morphed_landmarks[i, 1])
        if y >= _divider_y(x):
            continue
        dy = _lip_cosine_dy(x)
        if dy == 0.0:
            continue
        abs_target_y = float(neutral_landmarks[i, 1]) + dy
        # Clamp: no upward pull from jaw_drop.
        jaw_target[i, 1] = min(abs_target_y, y)
        if abs_target_y > y:
            n_clamped_below += 1
        jaw_anchor_mask[i] = False
        n_below += 1
    print(
        f"  jaw-drop classifier: {n_below} below-path landmarks given cos-tapered "
        f"deltas (curve=0 outside lip X range [{_path_x[0]:.1f}..{_path_x[-1]:.1f}]). "
        f"Clamped (no upward pull): BLUE={n_clamped_blue}, LOWER={n_clamped_lower}, "
        f"classifier={n_clamped_below}"
    )

    upper_inner_set_jd = set(UPPER_INNER_LIP_IDS)
    lower_inner_set_jd = set(LOWER_INNER_LIP_IDS)
    all_inner_set_jd = upper_inner_set_jd | lower_inner_set_jd

    # Anchor the neck/throat to ZERO displacement so jaw-drop TPS
    # doesn't drag it. Anchors follow the JAW OUTLINE landmarks
    # (MediaPipe FaceMesh's lower face oval) offset DOWN by N mm —
    # a curved anchor band PARALLEL to the jaw silhouette. The TPS
    # then smoothly interpolates from the jaw landmark drops to zero
    # at this anchor band ~25 mm below the jaw line.
    chin_y_falloff = float(neutral_landmarks[152, 1])
    JAW_OUTLINE_LMS = [
        234, 93, 132, 58, 172, 136, 150, 149, 176, 148,
        152,
        377, 400, 378, 379, 365, 397, 288, 361, 454,
    ]
    ANCHOR_OFFSET_BELOW_MM = 25.0
    jaw_lm_pos = neutral_landmarks[JAW_OUTLINE_LMS].astype(np.float32)
    neck_anchor_pos = jaw_lm_pos.copy()
    neck_anchor_pos[:, 1] -= ANCHOR_OFFSET_BELOW_MM
    neck_anchor_delta = np.zeros_like(neck_anchor_pos)
    print(f"  jaw-drop anchors: {len(neck_anchor_pos)} points along the "
          f"jaw-outline curve offset {ANCHOR_OFFSET_BELOW_MM} mm BELOW "
          f"the jaw line")
    # Stack neck anchors with the existing glasses anchors as extras.
    glasses_extra_pos, glasses_extra_delta = _stack_extras(
        None, None, glasses_anchor_pos,
    )
    if glasses_extra_pos is not None and glasses_extra_pos.size > 0:
        jaw_extra_pos = np.vstack([glasses_extra_pos, neck_anchor_pos])
        jaw_extra_delta = np.vstack([glasses_extra_delta, neck_anchor_delta])
    else:
        jaw_extra_pos = neck_anchor_pos
        jaw_extra_delta = neck_anchor_delta

    t0 = time.perf_counter()
    # TPS source = morphed_landmarks (post-lp + mo-gated). Query =
    # morphed_mesh. So the field is solved AND evaluated in the post-
    # lip-morph reference frame. At render time `disp_jaw_drop` is
    # added linearly on top of the morphed mesh (= base_mesh + disp_lp
    # + mo_gate × disp_mo at full weights), producing a total Y position
    # of neutral_Y + cosine_total at the lip and chin landmarks.
    # Round 1: upper-lip side. Exclude lower-inner-lip landmarks.
    r1_inc = np.array([i not in lower_inner_set_jd for i in range(n_landmarks)], dtype=bool)
    disp_upper_jd = _fit_tps_displacement(
        morphed_landmarks[r1_inc], jaw_target[r1_inc],
        morphed_mesh,
        outer_anchor_mask=jaw_anchor_mask[r1_inc],
        far_anchors=far_anchors,
        smoothing=0.5,
        extra_sources=jaw_extra_pos, extra_deltas=jaw_extra_delta,
    )
    # Round 2: lower-lip side. Exclude upper-inner-lip landmarks.
    r2_inc = np.array([i not in upper_inner_set_jd for i in range(n_landmarks)], dtype=bool)
    disp_lower_jd = _fit_tps_displacement(
        morphed_landmarks[r2_inc], jaw_target[r2_inc],
        morphed_mesh,
        outer_anchor_mask=jaw_anchor_mask[r2_inc],
        far_anchors=far_anchors,
        smoothing=0.5,
        extra_sources=jaw_extra_pos, extra_deltas=jaw_extra_delta,
    )
    # Round 3: rest. Exclude ALL inner-lip landmarks.
    r3_inc = np.array([i not in all_inner_set_jd for i in range(n_landmarks)], dtype=bool)
    disp_rest_jd = _fit_tps_displacement(
        morphed_landmarks[r3_inc], jaw_target[r3_inc],
        morphed_mesh,
        outer_anchor_mask=jaw_anchor_mask[r3_inc],
        far_anchors=far_anchors,
        smoothing=0.5,
        extra_sources=jaw_extra_pos, extra_deltas=jaw_extra_delta,
    )

    # Compose by topology (upper_region/lower_region from cut_lip_hole BFS).
    n_mesh_pts_jd = len(base_mesh.points)
    use_upper_jd = np.zeros(n_mesh_pts_jd, dtype=bool)
    use_lower_jd = np.zeros(n_mesh_pts_jd, dtype=bool)
    valid_u_jd = upper_region_idx[upper_region_idx < n_mesh_pts_jd]
    valid_l_jd = lower_region_idx[lower_region_idx < n_mesh_pts_jd]
    use_upper_jd[valid_u_jd] = True
    use_lower_jd[valid_l_jd] = True
    disp_jaw_drop = disp_rest_jd.copy()
    disp_jaw_drop[use_upper_jd] = disp_upper_jd[use_upper_jd]
    disp_jaw_drop[use_lower_jd] = disp_lower_jd[use_lower_jd]
    if len(upper_bv_idx):
        disp_jaw_drop[upper_bv_idx] = disp_upper_jd[upper_bv_idx]
    if len(lower_bv_idx):
        disp_jaw_drop[lower_bv_idx] = disp_lower_jd[lower_bv_idx]

    # REMOVED: post-TPS cosine Y falloff. Previously the displacement
    # was multiplied by a cosine ramp from 1.0 (at chin Y) to 0.0 (at
    # chin Y − TRANSITION_MM = 8 mm below). That created a HARD
    # horizontal seam where the displacement abruptly stopped at the
    # same Y across the full lateral width — visible as a flat squared
    # band below the chin during jaw drop. The TPS solve already drives
    # displacement to zero at the curved jaw-outline anchor band 25 mm
    # below the jaw silhouette, so the post-TPS cosine was both
    # redundant and harmful (it overrode the smooth TPS interpolation
    # with a sharp Y boundary).

    ms_j = (time.perf_counter() - t0) * 1000
    jd_mag = np.linalg.norm(disp_jaw_drop, axis=1)
    print(
        f"  [ok] jaw_drop (3-round): max-disp={jd_mag.max():.2f} mm, "
        f"mean-disp={jd_mag.mean():.4f} mm, {ms_j:.0f} ms "
        f"(upper={int(use_upper_jd.sum())} lower={int(use_lower_jd.sum())} verts, "
        f"falloff handled by TPS to jaw-outline anchor band)"
    )
    displacements["jaw_drop"] = disp_jaw_drop

    # Glasses-rigid handling: now done via TPS source anchors (added as
    # `extra_sources` with zero deltas to every TPS solve above). The
    # field is constrained by the solver to stay near zero around the
    # frame, so there's no need for the post-solve per-vertex zeroing
    # OR the runtime Z-clamp. Detection + subsampling was done earlier
    # in main (via detect_and_subsample_glasses_anchors). These two
    # fields are set to None so the rig save doesn't write Z-clamp
    # data that the renderer would otherwise still apply.
    glasses_xy_shadow_head = None
    glasses_front_z = None

    # --- Concatenate the mouth meshes (upper teeth, lower teeth, mouth
    # interior — built by 15_build_mouth_meshes.py) onto the rig.
    # Their verts get zero morph displacement (mouth meshes don't morph
    # with the lips). At render time the lower-teeth subset is also
    # translated downward by JAW_DROP_MM × mouth_open weight.
    head_pts = base_mesh.points.astype(np.float32)
    head_tris = base_mesh.triangles.astype(np.int32)
    head_colors = base_mesh.colors if base_mesh.colors is not None else None
    head_n = len(head_pts)

    # The lip hole was already cut earlier (before the TPS solve, so the
    # boundary verts could be used as TPS source points). Use the
    # already-cut triangle list.
    head_tris = head_tris_cut

    mouth_path = OUT_DIR / "mouth_meshes.npz"
    if mouth_path.exists():
        print(f"\nConcatenating mouth meshes from {mouth_path.name}")
        mm = np.load(mouth_path)
        all_verts = [head_pts]
        all_tris = [head_tris]
        all_colors = [head_colors] if head_colors is not None else None
        offset = head_n
        lower_teeth_mask = np.zeros(head_n, dtype=bool)  # head region: no jaw drive
        upper_teeth_mask = np.zeros(head_n, dtype=bool)  # diag-only: locate upper teeth verts
        for role in ("upper", "lower", "interior"):
            v = mm[f"{role}_verts"].astype(np.float32)
            t = mm[f"{role}_tris"].astype(np.int32) + offset
            c = mm[f"{role}_colors"].astype(np.uint8)
            all_verts.append(v)
            all_tris.append(t)
            if all_colors is not None:
                all_colors.append(c)
            mask_region = np.zeros(len(v), dtype=bool)
            if role == "lower":
                mask_region[:] = True  # mark as lower-teeth so the renderer drops these with the jaw
            lower_teeth_mask = np.concatenate([lower_teeth_mask, mask_region])
            upper_region = np.zeros(len(v), dtype=bool)
            if role == "upper":
                upper_region[:] = True
            upper_teeth_mask = np.concatenate([upper_teeth_mask, upper_region])
            print(f"  {role:>8}: {len(v)} verts, {len(t)} tris  (range {offset}..{offset+len(v)-1})")
            offset += len(v)
        base_points = np.concatenate(all_verts, axis=0).astype(np.float32)
        base_triangles = np.concatenate(all_tris, axis=0).astype(np.int32)
        base_colors = (np.concatenate(all_colors, axis=0).astype(np.uint8)
                       if all_colors is not None else None)
        # Pad displacement fields with zeros for the newly added verts —
        # mouth meshes are static under the lip / mouth_open / eye / brow morphs.
        zero_pad = np.zeros((offset - head_n, 3), dtype=np.float32)
        disp_lip_parted = np.concatenate([displacements["lips_parted"], zero_pad], axis=0)
        disp_mouth_open = np.concatenate([displacements["mouth_open"], zero_pad], axis=0)
        disp_eye_closed = np.concatenate([displacements["eye_closed"], zero_pad], axis=0)
        disp_brow_raise = np.concatenate([displacements["brow_raise"], zero_pad], axis=0)
        disp_jaw_drop = np.concatenate([displacements["jaw_drop"], zero_pad], axis=0)
        print(f"  Total rig verts after concat: {offset} (was {head_n} head only)")
    else:
        print(f"\n[warn] no mouth_meshes.npz; rig will have no teeth/interior")
        base_points = head_pts
        base_triangles = head_tris
        base_colors = head_colors
        disp_lip_parted = displacements["lips_parted"]
        disp_mouth_open = displacements["mouth_open"]
        disp_eye_closed = displacements["eye_closed"]
        disp_brow_raise = displacements["brow_raise"]
        disp_jaw_drop = displacements["jaw_drop"]
        lower_teeth_mask = np.zeros(head_n, dtype=bool)
        upper_teeth_mask = np.zeros(head_n, dtype=bool)

    # Locate the mesh vert closest (in XY) to the lower-inner-lip
    # landmark (MediaPipe LM 14). At render time we measure how far
    # this vert has dropped from its base Y position to cap the rigid
    # lower-teeth Y drop at 1.1× that.
    #
    # Search constraints (both important — without them lip_drop reads 0):
    #   1. HEAD VERTS ONLY (base_points[:head_n]) — the teeth and
    #      mouth-interior quads occupy similar XY as LM 14 but get
    #      ZERO-PADDED on disp_jaw_drop, so if the search picks one of
    #      those it'd always report lip_drop=0.
    #   2. Y BELOW the upper inner lip (LM 13's Y) — at the lip cut,
    #      LM 14's position is shared by both an upper-side cut vert
    #      and a lower-side cut vert. We need the lower-side one;
    #      filtering Y < LM13.y guarantees it.
    LM_LOWER_LIP_INNER = 14
    LM_UPPER_LIP_INNER = 13
    _ll_xy = neutral_landmarks[LM_LOWER_LIP_INNER, :2]
    _y_upper_lip = float(neutral_landmarks[LM_UPPER_LIP_INNER, 1])
    _head_pts = base_points[:head_n]
    _valid_idx = np.where(_head_pts[:, 1] < _y_upper_lip)[0]
    _xy_dists = np.linalg.norm(_head_pts[_valid_idx, :2] - _ll_xy, axis=1)
    lower_lip_inner_vert_idx = int(_valid_idx[np.argmin(_xy_dists)])
    lower_lip_inner_base_y = float(base_points[lower_lip_inner_vert_idx, 1])
    print(f"  lower-lip-inner-vert: idx={lower_lip_inner_vert_idx} (head-only, "
          f"Y<{_y_upper_lip:.2f}) at "
          f"({base_points[lower_lip_inner_vert_idx, 0]:.2f}, "
          f"{lower_lip_inner_base_y:.2f}, "
          f"{base_points[lower_lip_inner_vert_idx, 2]:.2f})  "
          f"LM14 target XY = ({_ll_xy[0]:.2f}, {_ll_xy[1]:.2f})")

    # Save the rig.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_points": base_points,
        "base_triangles": base_triangles,
        "disp_lip_parted": disp_lip_parted,
        "disp_mouth_open": disp_mouth_open,
        "disp_eye_closed": disp_eye_closed,
        "disp_brow_raise": disp_brow_raise,
        "disp_jaw_drop": disp_jaw_drop,
        **(
            {
                "glasses_xy_shadow": np.concatenate(
                    [glasses_xy_shadow_head,
                     np.zeros(len(base_points) - len(glasses_xy_shadow_head), dtype=bool)],
                    axis=0,
                ),
                "glasses_front_z": np.float32(glasses_front_z),
            }
            if glasses_xy_shadow_head is not None and glasses_front_z is not None
            else {}
        ),
        "neutral_landmarks": neutral_landmarks,
        "chin_landmark": neutral_landmarks[152].astype(np.float32),
        "lip_closure_correction": np.float32(lip_closure_correction),
        "lower_teeth_mask": lower_teeth_mask,
        "upper_teeth_mask": upper_teeth_mask,
        "lower_lip_inner_vert_idx": np.int32(lower_lip_inner_vert_idx),
        "lower_lip_inner_base_y": np.float32(lower_lip_inner_base_y),
        **({"bg_color": bg_color} if bg_color is not None else {}),
    }
    if base_colors is not None:
        payload["base_colors"] = base_colors
    if base_mesh.normals is not None:
        # Mouth-mesh normals not generated; pad with zeros so the array
        # stays aligned. pyrender will recompute normals from triangles
        # for un-normalled verts anyway.
        if len(base_points) > len(base_mesh.normals):
            pad = np.zeros((len(base_points) - len(base_mesh.normals), 3), dtype=np.float32)
            payload["base_normals"] = np.concatenate([base_mesh.normals, pad], axis=0)
        else:
            payload["base_normals"] = base_mesh.normals
    if base_mesh.tcoords is not None and len(base_mesh.tcoords) == len(base_points):
        payload["base_tcoords"] = base_mesh.tcoords

    np.savez_compressed(OUT_PATH, **payload)
    print(f"\n[ok] wrote {OUT_PATH}")
    print(f"  file size: {OUT_PATH.stat().st_size / 1024 / 1024:.1f} MB")

    # Export the eye-blink textures + landmark px positions for the
    # renderer's 2D eye crossfade. The renderer doesn't know the input
    # photo dir, so we copy what it needs next to the rig.
    eye_dir = OUT_PATH.parent / "eye_textures"
    try:
        import shutil as _shutil
        eye_dir.mkdir(parents=True, exist_ok=True)
        eye_lm_2d = {}
        for role_name, src_filename in (
            ("eye_open", "eye_open.jpg"),
            ("eye_closed", "eye_close.jpg"),
        ):
            bp = bundle.get(role_name)
            if bp is None or bp.landmarks_3d is None:
                continue
            src_path = INPUT_DIR / bp.filename
            if not src_path.exists():
                continue
            _shutil.copyfile(src_path, eye_dir / src_filename)
            lm3d = bp.landmarks_3d.astype(np.float64)
            scale_px = float(bp.scale_pix_to_mm)
            cx_p = float(bp.cx)
            cy_p = float(bp.cy)
            lm_px = np.column_stack([
                cx_p + lm3d[:, 0] / scale_px,
                cy_p - lm3d[:, 1] / scale_px,
            ])
            eye_lm_2d[role_name] = lm_px.tolist()
        if eye_lm_2d:
            (eye_dir / "landmarks_2d.json").write_text(
                json.dumps(eye_lm_2d), encoding="utf-8",
            )
            print(f"  [ok] eye textures + landmarks in {eye_dir}/")
    except Exception as _e:
        print(f"  [warn] eye-texture export failed: {_e}")

    # Also write a small JSON sidecar with metadata that's awkward in npz.
    meta_path = OUT_PATH.with_suffix(".json")
    meta = {
        "base_role": "neutral",
        "base_ply_filename": base_bp.ply_filename,
        "base_filename": base_bp.filename,
        "morph_roles": MORPH_ROLES,
        "n_points": int(base_mesh.num_points),
        "n_triangles": int(base_mesh.num_cells),
        "kernel": "thin_plate_spline",
        "n_landmarks": 468,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ok] wrote {meta_path}")

    # Sanity test: render a few sample weights as PLYs for inspection.
    samples_dir = OUT_DIR / "morph_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_weights = [
        ("neutral", 0.0, 0.0, 0.0),
        ("full_lips_parted", 1.0, 0.0, 0.0),
        ("full_mouth_open", 0.0, 1.0, 0.0),
        ("full_blink", 0.0, 0.0, 1.0),
        ("mid_smile", 0.6, 0.3, 0.0),
    ]
    print(f"\nWriting sample PLYs for visual inspection → {samples_dir.name}/")
    for name, lp, mo, bl in sample_weights:
        deformed = (
            base_mesh.points
            + lp * displacements["lips_parted"]
            + mo * displacements["mouth_open"]
            + bl * displacements["eye_closed"]
        ).astype(np.float32)
        _write_ply(
            samples_dir / f"sample_{name}.ply",
            deformed,
            base_mesh.triangles,
            base_mesh.colors,
            base_mesh.normals,
            base_mesh.tcoords,
        )
        print(f"  [ok] sample_{name}.ply  (lp={lp}, mo={mo}, bl={bl})")

    return 0


def _write_ply(
    path: Path,
    points: np.ndarray,
    triangles: np.ndarray,
    colors: np.ndarray | None,
    normals: np.ndarray | None,
    tcoords: np.ndarray | None,
) -> None:
    """Write an ASCII PLY matching the JS harness format — per-vertex RGB +
    UVs + normals — so MeshLab/Blender render the deformed sample with
    proper photo-baked color."""
    n = points.shape[0]
    m = triangles.shape[0]
    lines = ["ply", "format ascii 1.0", "comment Track 2 morph-rig sample"]
    lines.append(f"element vertex {n}")
    lines += ["property float x", "property float y", "property float z"]
    if normals is not None:
        lines += ["property float nx", "property float ny", "property float nz"]
    if colors is not None:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    if tcoords is not None:
        lines += ["property float u", "property float v"]
    lines.append(f"element face {m}")
    lines += ["property list uchar int vertex_indices", "end_header"]
    body = ["\n".join(lines)]
    for i in range(n):
        x, y, z = points[i]
        parts = [f"{x:.4f} {y:.4f} {z:.4f}"]
        if normals is not None:
            nx, ny, nz = normals[i]
            parts.append(f"{nx:.4f} {ny:.4f} {nz:.4f}")
        if colors is not None:
            r, g, b = colors[i]
            parts.append(f"{int(r)} {int(g)} {int(b)}")
        if tcoords is not None:
            u, v = tcoords[i]
            parts.append(f"{u:.4f} {v:.4f}")
        body.append(" ".join(parts))
    for i in range(m):
        a, b, c = triangles[i]
        body.append(f"3 {int(a)} {int(b)} {int(c)}")
    path.write_text("\n".join(body), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
