"""
DSD-style mask post-processing helpers — Python ports of guidemiaviewer's
web/src/dsd/mask.js and dsdDetect.js post-processing, plus a VTK-based
polygon triangulator. These turn a raw MobileSAM mask into a clean smoothed
polygon outline that we triangulate WITHOUT scipy.Delaunay and WITHOUT
injecting interior grid points.

Pipeline (per arch sub-mask):
  cleaned  = largest_component_4conn(sub_mask)
  cleaned  = gap_fill_bfs(cleaned, tooth_like_mask_hsv(photo_bgr), max_grow=3)
  contour  = trace_contour(cleaned)
  polygon  = smooth_closed(contour, n=96, passes=2, win=2)
  tris     = vtk_triangulate_polygon_2d(polygon)
  verts    = pixel-to-mesh map of polygon
  colors   = photo sampled at each polygon vertex pixel

No inpaint, no mask dilation, no cavity-color paint, no interior grid
points, no centroid-inside-mask filter. The bite-line area between upper
and lower arch meshes is intentionally left uncovered — the mouth-interior
quad sits behind both teeth meshes and renders through there naturally.
"""

from __future__ import annotations

import cv2
import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy


def largest_component_4conn(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected blob. Drops SAM noise / specks.

    Port of mask.js `largestComponent`.
    """
    m = (mask > 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n_labels <= 1:
        return mask.copy()
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + int(np.argmax(areas))
    return ((labels == largest).astype(np.uint8)) * 255


def tooth_like_mask_hsv(bgr_img: np.ndarray) -> np.ndarray:
    """Tooth-likely pixels: bright AND not pink. Port of dsdDetect.js
    `toothLikeMask`. Returns uint8 0/1 (NOT 0/255).
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV).astype(np.float32)
    # OpenCV H ∈ [0, 180]; the JS code uses H ∈ [0, 360]. Double H to match.
    H = hsv[..., 0] * 2.0
    S = hsv[..., 1] / 255.0
    V = hsv[..., 2]
    pink = ((H < 50) | (H > 320)) & (S > 0.27)
    return ((V > 110) & (~pink)).astype(np.uint8)


def restrict_to_tooth_like(
    mask: np.ndarray, tooth_like: np.ndarray
) -> np.ndarray:
    """Drop any pixel from `mask` that isn't tooth-like (bright + non-pink).
    Tightens an arch-envelope SAM mask onto the actual tooth pixels —
    dark lateral corners, bite-line shadows, and inter-tooth gaps are
    naturally excluded because their hue/value fails the tooth-like test.
    """
    return ((mask > 0) & (tooth_like > 0)).astype(np.uint8) * 255


def gap_fill_bfs(
    mask: np.ndarray, tooth_like: np.ndarray, max_grow: int = 3
) -> np.ndarray:
    """Multi-source BFS grow of `mask` into adjacent tooth-like pixels up to
    `max_grow` steps. Port of dsdDetect.js `gapFill`. Vectorised via iterative
    cv2.dilate so it's quick.

    The frontier only admits pixels that are also tooth-like — so it pulls in
    tooth slivers that SAM under-segmented at the boundary without leaking
    into lips/gums/background.
    """
    out = (mask > 0).astype(np.uint8) * 255
    tl = (tooth_like > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))  # 4-conn
    for _ in range(max_grow):
        dilated = cv2.dilate(out, kernel, iterations=1)
        new_pixels = (dilated > 0) & (out == 0)
        admit = new_pixels & (tl > 0)
        if not admit.any():
            break
        out[admit] = 255
    return out


def trace_contour(mask: np.ndarray) -> np.ndarray:
    """Trace the largest external boundary as (N, 2) (px, py) float32.

    Uses cv2.findContours with CHAIN_APPROX_NONE (Moore-neighbor equivalent —
    dense pixel trace, no chain-code compression).
    """
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    biggest = max(contours, key=cv2.contourArea)
    return biggest.reshape(-1, 2).astype(np.float32)


def smooth_closed(
    pts: np.ndarray, n: int = 96, passes: int = 2, win: int = 2
) -> np.ndarray:
    """Resample a closed polyline to `n` evenly-spaced points (by arc length)
    + apply `passes` rounds of moving-average smoothing with half-window `win`.

    Converts the pixel-staircase mask boundary into a smooth tooth-arch outline
    — same procedure as DSD's mask.js `smoothClosed` (which mimics the look of
    Python OpenCV cv2.contours on MobileSAM masks).
    """
    if len(pts) < 3:
        return pts.astype(np.float32).copy()
    loop = np.vstack([pts, pts[:1]])
    diffs = np.diff(loop, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1.0:
        return pts.astype(np.float32).copy()
    targets = np.linspace(0.0, total, n, endpoint=False, dtype=np.float64)
    seg_idx = np.searchsorted(cum, targets, side="right") - 1
    seg_idx = np.clip(seg_idx, 0, len(cum) - 2)
    t = (targets - cum[seg_idx]) / np.maximum(seg_lens[seg_idx], 1e-9)
    resampled = (
        loop[seg_idx] + t[:, None] * (loop[seg_idx + 1] - loop[seg_idx])
    ).astype(np.float32)
    r = resampled
    for _ in range(passes):
        new_r = np.zeros_like(r)
        for k in range(-win, win + 1):
            new_r += np.roll(r, -k, axis=0)
        new_r /= (2 * win + 1)
        r = new_r
    return r


def vtk_triangulate_polygon_2d(polygon_2d: np.ndarray) -> np.ndarray:
    """Triangulate a closed 2D polygon with VTK — NO Delaunay. Single
    `vtkPolygon` cell → `vtkTriangleFilter`, which ear-clips polygons
    into triangles and natively handles concave shapes (unlike Delaunay,
    which is convex-hull-based and would bridge concavities).

    Args:
      polygon_2d: (N, 2) ordered closed polygon (do NOT repeat first point).
    Returns:
      tris: (M, 3) int32 array of triangle indices into polygon_2d.
    """
    n = len(polygon_2d)
    if n < 3:
        return np.zeros((0, 3), dtype=np.int32)

    points = vtk.vtkPoints()
    points.SetNumberOfPoints(n)
    for i, (x, y) in enumerate(polygon_2d):
        points.SetPoint(i, float(x), float(y), 0.0)

    polygon = vtk.vtkPolygon()
    polygon.GetPointIds().SetNumberOfIds(n)
    for i in range(n):
        polygon.GetPointIds().SetId(i, i)

    cells = vtk.vtkCellArray()
    cells.InsertNextCell(polygon)

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)

    tri_filter = vtk.vtkTriangleFilter()
    tri_filter.SetInputData(polydata)
    tri_filter.PassVertsOff()
    tri_filter.PassLinesOff()
    tri_filter.Update()
    output = tri_filter.GetOutput()
    if output.GetNumberOfCells() == 0:
        return np.zeros((0, 3), dtype=np.int32)
    polys_data = vtk_to_numpy(output.GetPolys().GetData())
    return polys_data.reshape(-1, 4)[:, 1:].astype(np.int32)


def _expand_outward_from_centroid(
    verts: np.ndarray, expand_mm: float
) -> np.ndarray:
    """Push each vert OUTWARD from the polygon's XY centroid by `expand_mm`.
    Z is preserved. The tooth's center stays fixed; only the boundary
    grows. Used to close ~0.25 mm inter-tooth gaps between adjacent
    per-tooth meshes (each tooth expands outward, adjacent teeth then
    overlap slightly, gap disappears in the render).
    """
    if len(verts) == 0 or expand_mm <= 0:
        return verts
    centroid_xy = verts[:, :2].mean(axis=0)
    dir_vec = verts[:, :2] - centroid_xy
    norms = np.linalg.norm(dir_vec, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-9)
    grown_xy = centroid_xy + dir_vec * (1.0 + expand_mm / norms)
    out = verts.copy()
    out[:, :2] = grown_xy
    return out


def build_per_tooth_jaw_mesh(
    label_img: np.ndarray,
    tooth_labels: list[int],
    photo_rgb: np.ndarray,
    meta: dict,
    z_mm: float,
    n_pts: int = 64,
    smooth_passes: int = 2,
    smooth_win: int = 2,
    expand_mm: float = 0.25,
    color_inset_px: float = 8.0,
):
    """Build a CONCATENATED per-tooth jaw mesh from a label image.

    Each tooth (label k in `tooth_labels`) → its own clean polygon mesh
    via `build_polygon_mesh`, then expanded outward 0.25 mm from its
    own centroid to close inter-tooth gaps. The resulting per-tooth
    meshes are STACKED into one (verts, tris, colors) tuple — triangle
    indices are offset so the concatenation is geometrically correct.

    Returns (verts, tris, colors) for the entire jaw, OR empty arrays
    if no tooth produced a valid mesh.
    """
    all_v: list[np.ndarray] = []
    all_t: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    offset = 0
    for lab in tooth_labels:
        tooth_mask = ((label_img == lab).astype(np.uint8) * 255)
        verts, tris, colors = build_polygon_mesh(
            tooth_mask, photo_rgb, meta, z_mm=z_mm,
            n_pts=n_pts, smooth_passes=smooth_passes, smooth_win=smooth_win,
            color_inset_px=color_inset_px,
        )
        if len(verts) == 0 or len(tris) == 0:
            continue
        verts = _expand_outward_from_centroid(verts, expand_mm)
        all_v.append(verts)
        all_t.append(tris + offset)
        all_c.append(colors)
        offset += len(verts)
    if not all_v:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint8),
        )
    return (
        np.vstack(all_v).astype(np.float32),
        np.vstack(all_t).astype(np.int32),
        np.vstack(all_c).astype(np.uint8),
    )


def build_grid_mesh_from_mask(
    cleaned_mask: np.ndarray,
    photo_rgb: np.ndarray,
    meta: dict,
    z_mm: float,
    step_px: int = 6,
):
    """Build a dense INTERIOR-SAMPLED mesh from a binary mask. NOT Delaunay.

    Algorithm:
      1. Lay a regular grid of points (spacing = step_px) over the mask's
         bounding box.
      2. Keep only the points that fall INSIDE the mask.
      3. For each 2×2 grid cell where all 4 corners are inside, emit two
         triangles (= structured-quad triangulation).
      4. Each kept vertex samples its actual photo pixel.

    No Delaunay. No interior-point injection beyond the regular grid.
    Triangulation comes from the grid topology — adjacent grid neighbors
    are connected. The mesh's outer boundary follows the grid (slightly
    jagged at ~step_px resolution), trading exact smoothness for many
    interior sample points so triangle-interior color interpolation
    converges on the real photo content (= pixel-perfect-ish teeth).

    Returns (verts, tris, colors).
    """
    H_img, W_img = photo_rgb.shape[:2]
    mask = (cleaned_mask > 0).astype(np.uint8)
    if not mask.any():
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint8),
        )

    ys, xs = np.where(mask > 0)
    y_lo, y_hi = int(ys.min()), int(ys.max())
    x_lo, x_hi = int(xs.min()), int(xs.max())
    grid_w = max(2, (x_hi - x_lo) // step_px + 1)
    grid_h = max(2, (y_hi - y_lo) // step_px + 1)

    # For each grid intersection, check mask membership at the SAMPLE PIXEL.
    grid_idx = -np.ones((grid_h, grid_w), dtype=np.int64)
    pts_px: list[tuple[int, int]] = []
    for j in range(grid_h):
        py = y_lo + j * step_px
        if py >= H_img:
            continue
        for i in range(grid_w):
            px = x_lo + i * step_px
            if px >= W_img:
                continue
            if mask[py, px]:
                grid_idx[j, i] = len(pts_px)
                pts_px.append((px, py))
    if not pts_px:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint8),
        )
    pts_px_arr = np.array(pts_px, dtype=np.int32)

    # Structured triangulation: each grid cell with all 4 corners valid
    # contributes two triangles. Winding chosen so the +Z normal points
    # toward the camera (mesh-Y is up-positive while pixel-Y is down).
    tris: list[list[int]] = []
    for j in range(grid_h - 1):
        for i in range(grid_w - 1):
            tl = grid_idx[j, i]
            tr = grid_idx[j, i + 1]
            bl = grid_idx[j + 1, i]
            br = grid_idx[j + 1, i + 1]
            if tl < 0 or tr < 0 or bl < 0 or br < 0:
                continue
            tris.append([int(tl), int(br), int(tr)])
            tris.append([int(tl), int(bl), int(br)])
    tris_arr = (
        np.array(tris, dtype=np.int32)
        if tris
        else np.zeros((0, 3), dtype=np.int32)
    )

    # Pixel → mesh-frame conversion + colors from the photo.
    cx = float(meta["cx"])
    cy = float(meta["cy"])
    scale = float(meta["scalePixToMm"])
    pts_x_mm = ((pts_px_arr[:, 0].astype(np.float32) - cx) * scale)
    pts_y_mm = ((cy - pts_px_arr[:, 1].astype(np.float32)) * scale)
    verts = np.stack(
        [pts_x_mm, pts_y_mm, np.full_like(pts_x_mm, z_mm)], axis=-1
    ).astype(np.float32)
    colors = photo_rgb[pts_px_arr[:, 1], pts_px_arr[:, 0]][:, :3].astype(np.uint8)
    return verts, tris_arr, colors


def build_polygon_mesh(
    cleaned_mask: np.ndarray,
    photo_rgb: np.ndarray,
    meta: dict,
    z_mm: float,
    n_pts: int = 192,
    smooth_passes: int = 2,
    smooth_win: int = 2,
    color_inset_px: float = 8.0,
):
    """End-to-end: clean sub-mask → smoothed 2D polygon → VTK ear-clipping
    triangulation (concave-safe) → 3D mesh + per-vertex colors.

    Color sampling with INWARD INSET: each polygon vertex samples a photo
    pixel offset INWARD by `color_inset_px` toward the polygon centroid.
    Without the inset, boundary verts sample at the tooth/lip/gum edge
    and triangle interpolation across the mesh interior renders as
    "barely any teeth" — boundary pixels are NOT tooth-coloured. The
    inset moves each sample point inside the actual tooth region.
    Mesh GEOMETRY stays on the true polygon outline; only the color
    sample position is offset.
    """
    contour_px = trace_contour(cleaned_mask)
    if len(contour_px) < 8:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint8),
        )
    polygon_px = smooth_closed(
        contour_px, n=n_pts, passes=smooth_passes, win=smooth_win
    )
    tris = vtk_triangulate_polygon_2d(polygon_px)

    cx = float(meta["cx"])
    cy = float(meta["cy"])
    scale = float(meta["scalePixToMm"])
    pts_x_mm = ((polygon_px[:, 0] - cx) * scale).astype(np.float32)
    pts_y_mm = ((cy - polygon_px[:, 1]) * scale).astype(np.float32)
    verts = np.stack(
        [pts_x_mm, pts_y_mm, np.full_like(pts_x_mm, z_mm)], axis=-1
    )

    # Color sampling with inward offset toward the polygon centroid.
    centroid_px = polygon_px.mean(axis=0)
    dir_to_centroid = centroid_px - polygon_px
    norm = np.linalg.norm(dir_to_centroid, axis=1, keepdims=True) + 1e-6
    dir_unit = dir_to_centroid / norm
    sample_px = polygon_px + color_inset_px * dir_unit

    H_img, W_img = photo_rgb.shape[:2]
    sx = sample_px[:, 0].astype(np.int32).clip(0, W_img - 1)
    sy = sample_px[:, 1].astype(np.int32).clip(0, H_img - 1)
    colors = photo_rgb[sy, sx][:, :3].astype(np.uint8)

    return verts, tris, colors
