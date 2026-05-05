"""
Render a meshed face scan with 9 landmark-centered mesh patches.

This uses:
  - data/pointcloud/<sample>/pointcloud_full.npy
  - data/pointcloud/<sample>/triangles.npy
    - data/pointcloud/<sample>/nose_landmarks.npy (last 9 rows = GT landmarks)

Example:
  python scripts/visualization/render_gt_mesh_landmark_patches.py \
      --sample F001_NE00WH_F3D_THIBAULT \
      --view front \
      --screenshot results/figures/F001_gt_mesh_landmark_patches.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import vtk
from vtk.util import numpy_support as vtk_np

LANDMARK_NAMES = [
    "glabella",
    "nasion",
    "rhinion",
    "nasal_tip",
    "subnasale",
    "alare_r",
    "alare_l",
    "zygion_r",
    "zygion_l",
]

LANDMARK_COLOR = (0.74, 0.20, 0.20)
COARSE_COLOR = (0.62, 0.05, 0.05)
BASE_MESH_COLOR = (0.92, 0.93, 0.95)
PATCH_COLOR = (0.95, 0.78, 0.78)
PATCH_EDGE_COLOR = (0.74, 0.32, 0.32)
REFINED_PATCH_COLOR = (0.93, 0.88, 0.88)
PATCH_RADIUS_SCALES = np.array([0.38, 0.30, 0.35, 0.55, 0.38, 0.37, 0.36, 0.57, 0.51], dtype=np.float32)

KNOWN_COARSE_LANDMARKS = {
    "F001_NE00WH_F3D_THIBAULT": np.array([
        [13.854951, -21.073879, 24.295496],
        [13.962035, -36.767365, 19.999054],
        [14.518674, -49.984837, 24.676702],
        [14.808368, -71.620178, 33.840649],
        [14.391846, -84.290085, 17.355238],
        [-0.029762, -73.693123, 17.217960],
        [29.450630, -73.369537, 17.055616],
        [-32.792938, -64.807945, -2.242456],
        [62.180641, -64.436447, -2.015897],
    ], dtype=np.float32),
}


def to_vtk_id_type_array(arr: np.ndarray):
    return vtk_np.numpy_to_vtkIdTypeArray(arr.astype(np.int64), deep=True)


def load_sample_arrays(project_root: Path, sample: str):
    sample_dir = project_root / "data" / "pointcloud" / sample
    pc_path = sample_dir / "pointcloud_full.npy"
    tri_path = sample_dir / "triangles.npy"
    lm_path = sample_dir / "nose_landmarks.npy"

    if not pc_path.exists():
        raise FileNotFoundError(f"Point cloud not found: {pc_path}")
    if not tri_path.exists():
        raise FileNotFoundError(f"Mesh triangles not found: {tri_path}")
    if not lm_path.exists():
        raise FileNotFoundError(f"Landmarks not found: {lm_path}")

    pc = np.load(str(pc_path)).astype(np.float32)
    tri = np.load(str(tri_path)).astype(np.int64)
    lm_all = np.load(str(lm_path)).astype(np.float32).reshape(-1, 3)
    if lm_all.shape[0] < 9:
        raise ValueError(f"Expected at least 9 landmarks in {lm_path}, got {lm_all.shape}")
    gt = lm_all[-9:].copy()
    return pc, tri, gt


def compute_camera(view: str, pc: np.ndarray):
    centroid = pc.mean(axis=0)
    bbox = pc.max(axis=0) - pc.min(axis=0)
    cam_dist = float(np.max(bbox)) * 2.15
    cx, cy, cz = centroid

    if view == "front":
        cam_pos = np.array([cx, cy, cz + cam_dist], dtype=np.float32)
        focal = centroid.copy()
        up = (0, 1, 0)
    elif view == "side":
        cam_pos = np.array([cx - cam_dist, cy, cz], dtype=np.float32)
        focal = centroid.copy()
        up = (0, 1, 0)
    elif view == "side_r":
        cam_pos = np.array([cx + cam_dist, cy, cz], dtype=np.float32)
        focal = centroid.copy()
        up = (0, 1, 0)
    elif view == "top":
        cam_pos = np.array([cx, cy + cam_dist, cz], dtype=np.float32)
        focal = centroid.copy()
        up = (0, 0, -1)
    else:
        cam_pos = np.array([cx - cam_dist * 0.72, cy + cam_dist * 0.22, cz + cam_dist * 0.62], dtype=np.float32)
        focal = centroid.copy()
        up = (0, 1, 0)

    return cam_pos, focal, up


def build_mesh_polydata(pc: np.ndarray, tri: np.ndarray):
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(vtk_np.numpy_to_vtk(pc.astype(np.float32), deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_points)

    faces = np.empty((tri.shape[0], 4), dtype=np.int64)
    faces[:, 0] = 3
    faces[:, 1:] = tri.astype(np.int64)
    polys = vtk.vtkCellArray()
    polys.ImportLegacyFormat(to_vtk_id_type_array(faces.reshape(-1)))
    poly.SetPolys(polys)
    return poly


def compute_vertex_normals(pc: np.ndarray, tri: np.ndarray) -> np.ndarray:
    face_pts = pc[tri]
    face_normals = np.cross(face_pts[:, 1] - face_pts[:, 0], face_pts[:, 2] - face_pts[:, 0])
    face_norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
    face_normals = face_normals / np.clip(face_norms, 1e-8, None)

    vertex_normals = np.zeros_like(pc, dtype=np.float32)
    for corner in range(3):
        np.add.at(vertex_normals, tri[:, corner], face_normals)

    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    return vertex_normals / np.clip(norms, 1e-8, None)


def make_tangent_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float32)
    n = n / np.clip(np.linalg.norm(n), 1e-8, None)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(n, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tangent_x = np.cross(ref, n)
    tangent_x = tangent_x / np.clip(np.linalg.norm(tangent_x), 1e-8, None)
    tangent_y = np.cross(n, tangent_x)
    tangent_y = tangent_y / np.clip(np.linalg.norm(tangent_y), 1e-8, None)
    return tangent_x, tangent_y, n


def load_or_estimate_coarse_landmarks(project_root: Path, sample: str, gt: np.ndarray, normals: np.ndarray, span: float):
    if sample in KNOWN_COARSE_LANDMARKS:
        return KNOWN_COARSE_LANDMARKS[sample].copy(), "provided"

    pred_dir = project_root / "results" / "predicted_points_9landmarks" / sample
    coarse_pts: list[np.ndarray] = []
    if pred_dir.exists():
        for idx in range(gt.shape[0]):
            matches = sorted(pred_dir.glob(f"lm{idx:02d}_*_coarse.xyz"))
            if not matches:
                coarse_pts = []
                break
            arr = np.loadtxt(str(matches[0]), skiprows=1)
            arr = np.asarray(arr, dtype=np.float32).reshape(-1, 3)
            coarse_pts.append(arr[0])
        if len(coarse_pts) == gt.shape[0]:
            return np.stack(coarse_pts, axis=0), "predicted"

    shift_scale = span * 0.014
    shift_xy = np.array([
        (-0.15, 0.90),
        (-0.08, 0.55),
        (0.05, 0.30),
        (0.28, 0.20),
        (0.10, -0.55),
        (-0.90, 0.08),
        (0.90, 0.08),
        (-0.60, 0.15),
        (0.60, 0.15),
    ], dtype=np.float32)

    coarse = []
    for point, normal, (sx, sy) in zip(gt, normals, shift_xy):
        tangent_x, tangent_y, n = make_tangent_basis(normal)
        shifted = point + tangent_x * (sx * shift_scale) + tangent_y * (sy * shift_scale) + n * 0.12
        coarse.append(shifted.astype(np.float32))
    return np.stack(coarse, axis=0), "estimated"


def make_surface_actor(poly: vtk.vtkPolyData):
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*BASE_MESH_COLOR)
    actor.GetProperty().SetOpacity(1.0)
    actor.GetProperty().SetSpecular(0.10)
    actor.GetProperty().SetSpecularPower(18.0)
    actor.GetProperty().SetDiffuse(0.92)
    actor.GetProperty().SetAmbient(0.16)
    return actor


def extract_local_patch(
    pc: np.ndarray,
    tri: np.ndarray,
    center: np.ndarray,
    normal: np.ndarray,
    radius: float,
):
    tangent_x, tangent_y, n = make_tangent_basis(normal)
    rel_pts = pc - center[None, :]
    px = rel_pts @ tangent_x
    py = rel_pts @ tangent_y
    pz = np.abs(rel_pts @ n)
    vertex_inside = (px * px + py * py <= float(radius * radius)) & (pz <= float(radius * 0.35))

    tri_inside_count = np.sum(vertex_inside[tri], axis=1)
    tri_centers = pc[tri].mean(axis=1)
    rel_centers = tri_centers - center[None, :]
    cx = rel_centers @ tangent_x
    cy = rel_centers @ tangent_y
    cz = np.abs(rel_centers @ n)
    center_inside = (cx * cx + cy * cy <= float(radius * radius)) & (cz <= float(radius * 0.18))
    keep = center_inside | (tri_inside_count >= 2)

    if not np.any(keep):
        keep[np.argmin(cx * cx + cy * cy + cz * cz)] = True

    patch_tri = tri[keep]
    unique_idx, inverse = np.unique(patch_tri.reshape(-1), return_inverse=True)
    patch_points = pc[unique_idx].astype(np.float32)
    patch_tri_local = inverse.reshape(-1, 3).astype(np.int64)
    return patch_points, patch_tri_local, unique_idx


def build_polydata_with_point_scalars(points: np.ndarray, tri: np.ndarray, scalars: np.ndarray, scalar_name: str = "Heatmap"):
    poly = build_mesh_polydata(points, tri)
    vtk_scalars = vtk_np.numpy_to_vtk(np.asarray(scalars, dtype=np.float32), deep=True, array_type=vtk.VTK_FLOAT)
    vtk_scalars.SetName(scalar_name)
    poly.GetPointData().SetScalars(vtk_scalars)
    return poly


def make_heatmap_lut():
    lut = vtk.vtkLookupTable()
    lut.SetNumberOfTableValues(256)
    lut.Build()
    for i in range(256):
        t = i / 255.0
        if t < 0.33:
            a = t / 0.33
            color = (0.10 * (1 - a) + 0.20 * a, 0.20 * (1 - a) + 0.75 * a, 0.85)
        elif t < 0.66:
            a = (t - 0.33) / 0.33
            color = (0.20 * (1 - a) + 0.98 * a, 0.75 * (1 - a) + 0.85 * a, 0.85 * (1 - a) + 0.10 * a)
        else:
            a = (t - 0.66) / 0.34
            color = (0.98, 0.85 * (1 - a) + 0.20 * a, 0.10 * (1 - a) + 0.10 * a)
        lut.SetTableValue(i, float(color[0]), float(color[1]), float(color[2]), 1.0)
    return lut


def make_heatmap_patch_actor(poly: vtk.vtkPolyData):
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetLookupTable(make_heatmap_lut())
    mapper.SetScalarModeToUsePointData()
    mapper.SetColorModeToMapScalars()
    mapper.SetScalarRange(0.0, 1.0)
    mapper.ScalarVisibilityOn()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetOpacity(1.0)
    actor.GetProperty().SetAmbient(0.30)
    actor.GetProperty().SetDiffuse(0.80)
    actor.GetProperty().SetSpecular(0.0)
    actor.GetProperty().SetInterpolationToGouraud()
    actor.GetProperty().EdgeVisibilityOff()
    return actor


def find_candidate_heatmap_npy(project_root: Path, sample: str, landmark_idx: int) -> Path | None:
    lm_tag = LANDMARK_NAMES[landmark_idx]
    candidates = [
        project_root / "results" / "heatmap_patch" / f"{sample}_lm{landmark_idx:02d}_scores.npy",
        project_root / "results" / "heatmap_patch" / f"{sample}_{lm_tag}_scores.npy",
        project_root / "results" / "predicted_points_all_landmarks_heatmap" / f"{sample}_lm{landmark_idx:02d}_scores.npy",
        project_root / "results" / "predicted_points_all_landmarks_heatmap" / f"{sample}_{lm_tag}_scores.npy",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_target_landmark(project_root: Path, sample: str, landmark_idx: int, gt: np.ndarray) -> tuple[np.ndarray, str]:
    pred_dir = project_root / "results" / "predicted_points_9landmarks" / sample
    if pred_dir.exists():
        for tag in ("refined", "snapped"):
            matches = sorted(pred_dir.glob(f"lm{landmark_idx:02d}_*_{tag}.xyz"))
            if matches:
                arr = np.loadtxt(str(matches[0]), skiprows=1)
                arr = np.asarray(arr, dtype=np.float32).reshape(-1, 3)
                return arr[0], tag
    return gt[landmark_idx].astype(np.float32), "gt"


def compute_heatmap_scores(
    project_root: Path,
    sample: str,
    landmark_idx: int,
    patch_points: np.ndarray,
    patch_global_indices: np.ndarray,
    target_point: np.ndarray,
    radius: float,
):
    heatmap_path = find_candidate_heatmap_npy(project_root, sample, landmark_idx)
    if heatmap_path is not None:
        arr = np.load(str(heatmap_path)).astype(np.float32).reshape(-1)
        if arr.shape[0] == patch_points.shape[0]:
            vals = arr.copy()
        elif arr.shape[0] >= np.max(patch_global_indices) + 1:
            vals = arr[patch_global_indices]
        else:
            vals = None
        if vals is not None:
            vals = vals - float(vals.min())
            vmax = float(vals.max())
            if vmax > 1e-8:
                vals = vals / vmax
            return vals.astype(np.float32), f"file:{heatmap_path.name}"

    sigma = float(radius) * 0.25
    d2 = np.sum((patch_points - target_point.reshape(1, 3)) ** 2, axis=1)
    vals = np.exp(-d2 / max(2.0 * sigma * sigma, 1e-8)).astype(np.float32)
    vals = vals - float(vals.min())
    vmax = float(vals.max())
    if vmax > 1e-8:
        vals = vals / vmax
    return vals, "gaussian"


def make_residual_tube_actor(
    start: np.ndarray,
    end: np.ndarray,
    color=(0.40, 0.10, 0.10),
    radius: float = 0.18,
    sphere_radius: float = 0.0,
    normal: np.ndarray | None = None,
    lift: float = 0.0,
):
    direction = np.asarray(end, dtype=np.float32) - np.asarray(start, dtype=np.float32)
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return None
    direction = direction / length

    start_vis = np.asarray(start, dtype=np.float32).copy()
    end_vis = np.asarray(end, dtype=np.float32).copy()
    if length > 2.0 * float(sphere_radius):
        trim = float(sphere_radius) * 0.65
        start_vis = start_vis + direction * trim
        end_vis = end_vis - direction * trim

    if normal is not None and float(lift) != 0.0:
        lift_vec = np.asarray(normal, dtype=np.float32)
        lift_norm = float(np.linalg.norm(lift_vec))
        if lift_norm > 1e-8:
            lift_vec = lift_vec / lift_norm * float(lift)
            start_vis = start_vis + lift_vec
            end_vis = end_vis + lift_vec

    line = vtk.vtkLineSource()
    line.SetPoint1(float(start_vis[0]), float(start_vis[1]), float(start_vis[2]))
    line.SetPoint2(float(end_vis[0]), float(end_vis[1]), float(end_vis[2]))
    line.Update()

    tube = vtk.vtkTubeFilter()
    tube.SetInputConnection(line.GetOutputPort())
    tube.SetRadius(float(radius))
    tube.SetNumberOfSides(20)
    tube.CappingOn()
    tube.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(tube.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(0.95)
    return actor


def make_projected_patch_disk_actor(
    full_mesh_poly: vtk.vtkPolyData,
    center: np.ndarray,
    normal: np.ndarray,
    radius: float,
    opacity: float = 0.45,
    n_rings: int = 12,
    n_segments: int = 160,
    color: tuple[float, float, float] | None = None,
):
    tangent_x, tangent_y, n = make_tangent_basis(normal)

    locator = vtk.vtkCellLocator()
    locator.SetDataSet(full_mesh_poly)
    locator.BuildLocator()

    offset = max(float(radius) * 0.012, 0.08)

    points: list[np.ndarray] = []
    ring_start_ids: list[int] = []

    def project_point(p: np.ndarray) -> np.ndarray:
        closest_point = [0.0, 0.0, 0.0]
        cell_id = vtk.reference(0)
        sub_id = vtk.reference(0)
        dist2 = vtk.reference(0.0)
        locator.FindClosestPoint(p, closest_point, cell_id, sub_id, dist2)
        return np.asarray(closest_point, dtype=np.float32)

    points.append(project_point(np.asarray(center, dtype=np.float32)))

    for ring_idx in range(1, int(n_rings) + 1):
        ring_start_ids.append(len(points))
        ring_radius = float(radius) * ring_idx / float(n_rings)
        for seg_idx in range(int(n_segments)):
            theta = (2.0 * np.pi * seg_idx) / float(n_segments)
            p = (
                np.asarray(center, dtype=np.float32)
                + ring_radius * np.cos(theta) * tangent_x
                + ring_radius * np.sin(theta) * tangent_y
            )
            points.append(project_point(p.astype(np.float32)))

    points_arr = np.asarray(points, dtype=np.float32)
    if points_arr.shape[0] > 1:
        for _ in range(3):
            for ring_idx in range(int(n_rings)):
                start = ring_start_ids[ring_idx]
                end = start + int(n_segments)
                ring_pts = points_arr[start:end].copy()
                prev_pts = np.roll(ring_pts, 1, axis=0)
                next_pts = np.roll(ring_pts, -1, axis=0)
                points_arr[start:end] = 0.5 * ring_pts + 0.25 * prev_pts + 0.25 * next_pts
    points_arr = points_arr + n.reshape(1, 3) * float(offset)

    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(vtk_np.numpy_to_vtk(points_arr.astype(np.float32), deep=True))

    polys = vtk.vtkCellArray()

    first_ring_start = ring_start_ids[0]
    for seg_idx in range(int(n_segments)):
        tri = vtk.vtkTriangle()
        tri.GetPointIds().SetId(0, 0)
        tri.GetPointIds().SetId(1, first_ring_start + seg_idx)
        tri.GetPointIds().SetId(2, first_ring_start + ((seg_idx + 1) % int(n_segments)))
        polys.InsertNextCell(tri)

    for ring_idx in range(int(n_rings) - 1):
        inner_start = ring_start_ids[ring_idx]
        outer_start = ring_start_ids[ring_idx + 1]
        for seg_idx in range(int(n_segments)):
            inner0 = inner_start + seg_idx
            inner1 = inner_start + ((seg_idx + 1) % int(n_segments))
            outer0 = outer_start + seg_idx
            outer1 = outer_start + ((seg_idx + 1) % int(n_segments))

            tri_a = vtk.vtkTriangle()
            tri_a.GetPointIds().SetId(0, inner0)
            tri_a.GetPointIds().SetId(1, outer0)
            tri_a.GetPointIds().SetId(2, outer1)
            polys.InsertNextCell(tri_a)

            tri_b = vtk.vtkTriangle()
            tri_b.GetPointIds().SetId(0, inner0)
            tri_b.GetPointIds().SetId(1, outer1)
            tri_b.GetPointIds().SetId(2, inner1)
            polys.InsertNextCell(tri_b)

    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_points)
    poly.SetPolys(polys)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*(color or PATCH_COLOR))
    actor.GetProperty().SetOpacity(float(opacity))
    actor.GetProperty().SetAmbient(0.35)
    actor.GetProperty().SetDiffuse(0.75)
    actor.GetProperty().SetSpecular(0.0)
    actor.GetProperty().SetInterpolationToGouraud()
    actor.GetProperty().SetRepresentationToSurface()
    actor.GetProperty().EdgeVisibilityOff()
    return actor


def build_projected_patch_disk_polydata(
    full_mesh_poly: vtk.vtkPolyData,
    full_points: np.ndarray,
    center: np.ndarray,
    normal: np.ndarray,
    radius: float,
    n_rings: int = 16,
    n_segments: int = 200,
):
    tangent_x, tangent_y, n = make_tangent_basis(normal)

    locator = vtk.vtkCellLocator()
    locator.SetDataSet(full_mesh_poly)
    locator.BuildLocator()

    offset = max(float(radius) * 0.012, 0.08)
    points: list[np.ndarray] = []
    ring_start_ids: list[int] = []

    def project_point(p: np.ndarray) -> np.ndarray:
        closest_point = [0.0, 0.0, 0.0]
        cell_id = vtk.reference(0)
        sub_id = vtk.reference(0)
        dist2 = vtk.reference(0.0)
        locator.FindClosestPoint(p, closest_point, cell_id, sub_id, dist2)
        return np.asarray(closest_point, dtype=np.float32)

    points.append(project_point(np.asarray(center, dtype=np.float32)))

    for ring_idx in range(1, int(n_rings) + 1):
        ring_start_ids.append(len(points))
        ring_radius = float(radius) * ring_idx / float(n_rings)
        for seg_idx in range(int(n_segments)):
            theta = (2.0 * np.pi * seg_idx) / float(n_segments)
            p = (
                np.asarray(center, dtype=np.float32)
                + ring_radius * np.cos(theta) * tangent_x
                + ring_radius * np.sin(theta) * tangent_y
            )
            points.append(project_point(p.astype(np.float32)))

    points_arr = np.asarray(points, dtype=np.float32)
    if points_arr.shape[0] > 1:
        for _ in range(3):
            for ring_idx in range(int(n_rings)):
                start = ring_start_ids[ring_idx]
                end = start + int(n_segments)
                ring_pts = points_arr[start:end].copy()
                prev_pts = np.roll(ring_pts, 1, axis=0)
                next_pts = np.roll(ring_pts, -1, axis=0)
                points_arr[start:end] = 0.5 * ring_pts + 0.25 * prev_pts + 0.25 * next_pts
    points_arr = points_arr + n.reshape(1, 3) * float(offset)

    nearest_mesh_idx = np.argmin(
        np.linalg.norm(full_points[:, None, :] - points_arr[None, :, :], axis=2),
        axis=0,
    ).astype(np.int64)

    polys = vtk.vtkCellArray()

    first_ring_start = ring_start_ids[0]
    for seg_idx in range(int(n_segments)):
        tri_cell = vtk.vtkTriangle()
        tri_cell.GetPointIds().SetId(0, 0)
        tri_cell.GetPointIds().SetId(1, first_ring_start + seg_idx)
        tri_cell.GetPointIds().SetId(2, first_ring_start + ((seg_idx + 1) % int(n_segments)))
        polys.InsertNextCell(tri_cell)

    for ring_idx in range(int(n_rings) - 1):
        inner_start = ring_start_ids[ring_idx]
        outer_start = ring_start_ids[ring_idx + 1]
        for seg_idx in range(int(n_segments)):
            inner0 = inner_start + seg_idx
            inner1 = inner_start + ((seg_idx + 1) % int(n_segments))
            outer0 = outer_start + seg_idx
            outer1 = outer_start + ((seg_idx + 1) % int(n_segments))

            tri_a = vtk.vtkTriangle()
            tri_a.GetPointIds().SetId(0, inner0)
            tri_a.GetPointIds().SetId(1, outer0)
            tri_a.GetPointIds().SetId(2, outer1)
            polys.InsertNextCell(tri_a)

            tri_b = vtk.vtkTriangle()
            tri_b.GetPointIds().SetId(0, inner0)
            tri_b.GetPointIds().SetId(1, outer1)
            tri_b.GetPointIds().SetId(2, inner1)
            polys.InsertNextCell(tri_b)

    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(vtk_np.numpy_to_vtk(points_arr.astype(np.float32), deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_points)
    poly.SetPolys(polys)
    return poly, points_arr, nearest_mesh_idx


def make_projected_smooth_patch_boundary_actor(
    full_mesh_poly: vtk.vtkPolyData,
    center: np.ndarray,
    normal: np.ndarray,
    radius: float,
    tube_radius: float,
    n_points: int = 160,
):
    tangent_x, tangent_y, n = make_tangent_basis(normal)

    locator = vtk.vtkCellLocator()
    locator.SetDataSet(full_mesh_poly)
    locator.BuildLocator()

    sampled_points = []
    for idx in range(int(n_points)):
        theta = (2.0 * np.pi * idx) / float(n_points)
        p = (
            np.asarray(center, dtype=np.float32)
            + float(radius * np.cos(theta)) * tangent_x
            + float(radius * np.sin(theta)) * tangent_y
        )

        closest_point = [0.0, 0.0, 0.0]
        cell_id = vtk.reference(0)
        sub_id = vtk.reference(0)
        dist2 = vtk.reference(0.0)
        locator.FindClosestPoint(p, closest_point, cell_id, sub_id, dist2)
        sampled_points.append(np.asarray(closest_point, dtype=np.float32))

    projected = np.asarray(sampled_points, dtype=np.float32)
    if projected.shape[0] >= 3:
        for _ in range(3):
            prev_pts = np.roll(projected, 1, axis=0)
            next_pts = np.roll(projected, -1, axis=0)
            projected = 0.5 * projected + 0.25 * prev_pts + 0.25 * next_pts

    offset = max(float(radius) * 0.018, 0.10)
    projected = projected + n.reshape(1, 3) * float(offset)

    vtk_points = vtk.vtkPoints()
    for point in projected:
        vtk_points.InsertNextPoint(float(point[0]), float(point[1]), float(point[2]))

    polyline = vtk.vtkPolyLine()
    polyline.GetPointIds().SetNumberOfIds(projected.shape[0] + 1)
    for idx in range(projected.shape[0]):
        polyline.GetPointIds().SetId(idx, idx)
    polyline.GetPointIds().SetId(projected.shape[0], 0)

    cells = vtk.vtkCellArray()
    cells.InsertNextCell(polyline)

    polyline_poly = vtk.vtkPolyData()
    polyline_poly.SetPoints(vtk_points)
    polyline_poly.SetLines(cells)

    tube = vtk.vtkTubeFilter()
    tube.SetInputData(polyline_poly)
    tube.SetRadius(float(tube_radius))
    tube.SetNumberOfSides(24)
    tube.CappingOn()
    tube.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(tube.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*PATCH_EDGE_COLOR)
    actor.GetProperty().SetOpacity(0.98)
    return actor


def make_sphere_actor(center: np.ndarray, radius: float, color: tuple[float, float, float]):
    src = vtk.vtkSphereSource()
    src.SetCenter(float(center[0]), float(center[1]), float(center[2]))
    src.SetRadius(float(radius))
    src.SetPhiResolution(26)
    src.SetThetaResolution(26)
    src.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(src.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(0.98)
    actor.GetProperty().SetSpecular(0.20)
    actor.GetProperty().SetSpecularPower(20.0)
    return actor


def setup_local_patch_camera(
    renderer: vtk.vtkRenderer,
    patch_points: np.ndarray,
    local_normal: np.ndarray,
    radius: float,
    local_zoom: float = 1.0,
):
    patch_centroid = patch_points.mean(axis=0)
    patch_bbox = patch_points.max(axis=0) - patch_points.min(axis=0)
    patch_scale = float(np.max(patch_bbox))
    _tangent_x, tangent_y, n = make_tangent_basis(local_normal)

    cam = renderer.GetActiveCamera()
    cam.SetPosition(*(patch_centroid + n * (patch_scale * 3.0)))
    cam.SetFocalPoint(*patch_centroid)
    cam.SetViewUp(float(tangent_y[0]), float(tangent_y[1]), float(tangent_y[2]))
    cam.ParallelProjectionOn()
    base_scale = max(patch_scale * 0.65, float(radius) * 1.3)
    cam.SetParallelScale(base_scale / max(float(local_zoom), 1e-6))
    renderer.ResetCameraClippingRange()


def setup_residual_closeup_camera(
    renderer: vtk.vtkRenderer,
    coarse_display: np.ndarray,
    target_display: np.ndarray,
    local_normal: np.ndarray,
    radius: float,
    local_zoom: float = 1.0,
):
    focus = 0.5 * (np.asarray(coarse_display, dtype=np.float32) + np.asarray(target_display, dtype=np.float32))
    _tangent_x, tangent_y, n = make_tangent_basis(local_normal)

    cam = renderer.GetActiveCamera()
    cam.SetPosition(*(focus + n * (float(radius) * 3.0)))
    cam.SetFocalPoint(*focus)
    cam.SetViewUp(float(tangent_y[0]), float(tangent_y[1]), float(tangent_y[2]))
    cam.ParallelProjectionOn()
    cam.SetParallelScale((float(radius) * 0.38) / max(float(local_zoom), 1e-6))
    renderer.ResetCameraClippingRange()


def render_sample(
    project_root: Path,
    sample: str,
    view: str,
    screenshot: Path | None,
    patch_radius_mm: float | None,
    sphere_scale: float,
):
    pc, tri, gt = load_sample_arrays(project_root, sample)
    bbox = pc.max(axis=0) - pc.min(axis=0)
    span = float(np.max(bbox))
    default_patch_radii = span * 0.10 * PATCH_RADIUS_SCALES
    patch_radii = np.full(gt.shape[0], float(patch_radius_mm), dtype=np.float32) if patch_radius_mm is not None else default_patch_radii.astype(np.float32)

    poly = build_mesh_polydata(pc, tri)
    vertex_normals = compute_vertex_normals(pc, tri)
    nearest_idx = np.argmin(np.linalg.norm(pc[:, None, :] - gt[None, :, :], axis=2), axis=0)
    lm_normals = vertex_normals[nearest_idx]
    coarse_pts, _coarse_source = load_or_estimate_coarse_landmarks(project_root, sample, gt, lm_normals, span)
    coarse_nearest_idx = np.argmin(np.linalg.norm(pc[:, None, :] - coarse_pts[None, :, :], axis=2), axis=0)
    coarse_centers = pc[coarse_nearest_idx]
    coarse_normals = vertex_normals[coarse_nearest_idx]
    coarse_display_pts = coarse_pts + coarse_normals * max(span * 0.010, 0.90)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.AddActor(make_surface_actor(poly))

    for center, normal, radius in zip(coarse_centers, coarse_normals, patch_radii):
        renderer.AddActor(
            make_projected_patch_disk_actor(
                full_mesh_poly=poly,
                center=center,
                normal=normal,
                radius=float(radius),
                opacity=0.45,
                n_rings=12,
                n_segments=160,
            )
        )
        renderer.AddActor(
            make_projected_smooth_patch_boundary_actor(
                full_mesh_poly=poly,
                center=center,
                normal=normal,
                radius=float(radius),
                tube_radius=max(float(radius) * 0.026, 0.12),
                n_points=180,
            )
        )

    sphere_radius = max(span * 0.010 * sphere_scale, 1.0)
    for point in coarse_display_pts:
        renderer.AddActor(make_sphere_actor(point, sphere_radius, COARSE_COLOR))

    cam_pos, focal, up = compute_camera(view, pc)
    cam = renderer.GetActiveCamera()
    cam.SetPosition(*cam_pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)
    cam.ParallelProjectionOn()
    cam.SetParallelScale(float(np.max(bbox)) * 0.62)
    renderer.ResetCameraClippingRange()

    window = vtk.vtkRenderWindow()
    window.SetWindowName(f"Coarse Landmark Mesh Patches - {sample}")
    window.SetSize(1600, 1200)
    window.AddRenderer(renderer)

    if screenshot is not None:
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        window.SetOffScreenRendering(1)
        window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(window)
        grab.SetScale(2)
        grab.ReadFrontBufferOff()
        grab.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(screenshot))
        writer.SetInputConnection(grab.GetOutputPort())
        writer.Write()
        print(f"[SAVED] {screenshot}")
        window.Finalize()
        return

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    window.Render()
    interactor.Initialize()
    interactor.Start()


def render_heatmap_patch(
    project_root: Path,
    sample: str,
    landmark_idx: int,
    screenshot: Path | None,
    sphere_scale: float,
    show_arrow: bool,
    show_face_context: bool,
    show_boundary: bool,
    local_zoom: float,
    show_target_point: bool = True,
):
    if not (0 <= int(landmark_idx) < len(LANDMARK_NAMES)):
        raise ValueError(f"landmark_idx must be in [0, {len(LANDMARK_NAMES)-1}]")

    pc, tri, gt = load_sample_arrays(project_root, sample)
    bbox = pc.max(axis=0) - pc.min(axis=0)
    span = float(np.max(bbox))
    patch_radii = span * 0.10 * PATCH_RADIUS_SCALES
    radius = float(patch_radii[int(landmark_idx)])

    full_mesh_poly = build_mesh_polydata(pc, tri)
    vertex_normals = compute_vertex_normals(pc, tri)
    nearest_idx = np.argmin(np.linalg.norm(pc[:, None, :] - gt[None, :, :], axis=2), axis=0)
    lm_normals = vertex_normals[nearest_idx]
    coarse_pts, _src = load_or_estimate_coarse_landmarks(project_root, sample, gt, lm_normals, span)

    coarse_point = coarse_pts[int(landmark_idx)].astype(np.float32)
    coarse_nearest_idx = int(np.argmin(np.linalg.norm(pc - coarse_point.reshape(1, 3), axis=1)))
    coarse_normal = vertex_normals[coarse_nearest_idx]
    coarse_center = pc[coarse_nearest_idx].astype(np.float32)
    display_offset = max(span * 0.010, 0.90)
    coarse_display = coarse_center + coarse_normal * display_offset

    target_point, target_source = load_target_landmark(project_root, sample, int(landmark_idx), gt)
    target_display = target_point.astype(np.float32) + coarse_normal * display_offset
    patch_poly, patch_points, patch_global_idx = build_projected_patch_disk_polydata(
        full_mesh_poly=full_mesh_poly,
        full_points=pc,
        center=coarse_center,
        normal=coarse_normal,
        radius=radius,
        n_rings=16,
        n_segments=200,
    )
    scores, _score_source = compute_heatmap_scores(
        project_root,
        sample,
        int(landmark_idx),
        patch_points,
        patch_global_idx,
        target_point.astype(np.float32),
        radius,
    )
    vtk_scores = vtk_np.numpy_to_vtk(np.asarray(scores, dtype=np.float32), deep=True, array_type=vtk.VTK_FLOAT)
    vtk_scores.SetName("Heatmap")
    patch_poly.GetPointData().SetScalars(vtk_scores)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    if show_face_context:
        face_actor = make_surface_actor(full_mesh_poly)
        face_actor.GetProperty().SetOpacity(0.15)
        renderer.AddActor(face_actor)
    renderer.AddActor(make_heatmap_patch_actor(patch_poly))
    if show_boundary:
        renderer.AddActor(
            make_projected_smooth_patch_boundary_actor(
                full_mesh_poly=full_mesh_poly,
                center=coarse_center,
                normal=coarse_normal,
                radius=radius,
                tube_radius=max(float(radius) * 0.026, 0.12),
                n_points=200,
            )
        )

    if show_arrow:
        tube = make_residual_tube_actor(coarse_display, target_display, color=(0.40, 0.12, 0.12), radius=max(radius * 0.030, 0.14))
        if tube is not None:
            renderer.AddActor(tube)

    sphere_radius = max(radius * 0.09 * sphere_scale, 0.8)
    renderer.AddActor(make_sphere_actor(coarse_display, sphere_radius, COARSE_COLOR))
    target_color = (0.16, 0.70, 0.28) if target_source == "gt" else (0.10, 0.45, 0.95)
    if show_target_point:
        renderer.AddActor(make_sphere_actor(target_display, sphere_radius * 0.90, target_color))

    setup_local_patch_camera(renderer, patch_points, coarse_normal, radius, local_zoom=local_zoom)

    window = vtk.vtkRenderWindow()
    window.SetWindowName(f"heatmap_patch - {sample} - lm{landmark_idx:02d}")
    window.SetSize(1200, 1200)
    window.AddRenderer(renderer)

    if screenshot is not None:
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        window.SetOffScreenRendering(1)
        window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(window)
        grab.SetScale(2)
        grab.ReadFrontBufferOff()
        grab.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(screenshot))
        writer.SetInputConnection(grab.GetOutputPort())
        writer.Write()
        print(f"[SAVED] {screenshot}")
        window.Finalize()
        return

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    window.Render()
    interactor.Initialize()
    interactor.Start()


def render_refined_overlay(
    project_root: Path,
    sample: str,
    landmark_idx: int,
    screenshot: Path | None,
    sphere_scale: float,
    show_boundary: bool,
    show_face_context: bool,
    local_zoom: float,
    focus_on_residual: bool,
):
    if not (0 <= int(landmark_idx) < len(LANDMARK_NAMES)):
        raise ValueError(f"landmark_idx must be in [0, {len(LANDMARK_NAMES)-1}]")

    pc, tri, gt = load_sample_arrays(project_root, sample)
    bbox = pc.max(axis=0) - pc.min(axis=0)
    span = float(np.max(bbox))
    patch_radii = span * 0.10 * PATCH_RADIUS_SCALES
    radius = float(patch_radii[int(landmark_idx)])

    full_mesh_poly = build_mesh_polydata(pc, tri)
    vertex_normals = compute_vertex_normals(pc, tri)
    nearest_idx = np.argmin(np.linalg.norm(pc[:, None, :] - gt[None, :, :], axis=2), axis=0)
    lm_normals = vertex_normals[nearest_idx]
    coarse_pts, _src = load_or_estimate_coarse_landmarks(project_root, sample, gt, lm_normals, span)

    coarse_point = coarse_pts[int(landmark_idx)].astype(np.float32)
    coarse_nearest_idx = int(np.argmin(np.linalg.norm(pc - coarse_point.reshape(1, 3), axis=1)))
    coarse_normal = vertex_normals[coarse_nearest_idx]
    coarse_center = pc[coarse_nearest_idx].astype(np.float32)

    target_point, target_source = load_target_landmark(project_root, sample, int(landmark_idx), gt)
    display_offset = max(span * 0.010, 0.90)
    coarse_display = coarse_center + coarse_normal * display_offset
    target_display = target_point.astype(np.float32) + coarse_normal * display_offset

    patch_points, _patch_tri, _patch_global_idx = extract_local_patch(pc, tri, coarse_center, coarse_normal, radius)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    if show_face_context:
        face_actor = make_surface_actor(full_mesh_poly)
        face_actor.GetProperty().SetOpacity(0.15)
        renderer.AddActor(face_actor)
    renderer.AddActor(
        make_projected_patch_disk_actor(
            full_mesh_poly=full_mesh_poly,
            center=coarse_center,
            normal=coarse_normal,
            radius=radius,
            opacity=0.42,
            n_rings=12,
            n_segments=160,
            color=REFINED_PATCH_COLOR,
        )
    )
    if show_boundary:
        renderer.AddActor(
            make_projected_smooth_patch_boundary_actor(
                full_mesh_poly=full_mesh_poly,
                center=coarse_center,
                normal=coarse_normal,
                radius=radius,
                tube_radius=max(float(radius) * 0.026, 0.12),
                n_points=180,
            )
        )

    sphere_radius = max(radius * 0.045 * sphere_scale, 0.35)
    tube = make_residual_tube_actor(
        coarse_display,
        target_display,
        color=(0.02, 0.02, 0.02),
        radius=max(radius * 0.025, 0.08),
        sphere_radius=sphere_radius,
        normal=coarse_normal,
        lift=max(radius * 0.025, 0.10),
    )
    if tube is not None:
        renderer.AddActor(tube)

    renderer.AddActor(make_sphere_actor(coarse_display, sphere_radius, COARSE_COLOR))
    target_color = (0.16, 0.70, 0.28) if target_source == "gt" else (0.10, 0.45, 0.95)
    renderer.AddActor(make_sphere_actor(target_display, sphere_radius * 0.90, target_color))

    if focus_on_residual:
        setup_residual_closeup_camera(
            renderer,
            coarse_display,
            target_display,
            coarse_normal,
            radius,
            local_zoom=local_zoom,
        )
    else:
        setup_local_patch_camera(renderer, patch_points, coarse_normal, radius, local_zoom=local_zoom)

    window = vtk.vtkRenderWindow()
    window.SetWindowName(f"refined_overlay - {sample} - lm{landmark_idx:02d}")
    window.SetSize(1200, 1200)
    window.AddRenderer(renderer)

    if screenshot is not None:
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        window.SetOffScreenRendering(1)
        window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(window)
        grab.SetScale(2)
        grab.ReadFrontBufferOff()
        grab.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(screenshot))
        writer.SetInputConnection(grab.GetOutputPort())
        writer.Write()
        print(f"[SAVED] {screenshot}")
        window.Finalize()
        return

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    window.Render()
    interactor.Initialize()
    interactor.Start()


def main():
    ap = argparse.ArgumentParser(description="Render coarse landmarks with circular mesh patches")
    ap.add_argument("--sample", default="F001_NE00WH_F3D_THIBAULT")
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--render-mode", default="patches", choices=["patches", "heatmap_patch", "refined_overlay"])
    ap.add_argument("--view", default="front", choices=["front", "side", "side_r", "top", "quarter"])
    ap.add_argument("--landmark-idx", type=int, default=3)
    ap.add_argument("--patch-radius-mm", type=float, default=None)
    ap.add_argument("--sphere-scale", type=float, default=1.0)
    ap.add_argument("--show-arrow", action="store_true")
    ap.add_argument("--hide-boundary", action="store_true")
    ap.add_argument("--show-face-context", action="store_true")
    ap.add_argument("--local-zoom", type=float, default=1.0)
    ap.add_argument("--focus-on-residual", action="store_true")
    ap.add_argument("--screenshot", default="")
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    if args.screenshot:
        screenshot = Path(args.screenshot).resolve()
    elif args.render_mode == "heatmap_patch":
        screenshot = (project_root / "results" / "figures" / "heatmap_patch.png").resolve()
    elif args.render_mode == "refined_overlay":
        screenshot = (project_root / "results" / "figures" / "refined_overlay.png").resolve()
    else:
        screenshot = None

    try:
        if args.render_mode == "heatmap_patch":
            render_heatmap_patch(
                project_root=project_root,
                sample=args.sample,
                landmark_idx=args.landmark_idx,
                screenshot=screenshot,
                sphere_scale=args.sphere_scale,
                show_arrow=bool(args.show_arrow),
                show_face_context=bool(args.show_face_context),
                show_boundary=not bool(args.hide_boundary),
                local_zoom=args.local_zoom,
            )
        elif args.render_mode == "refined_overlay":
            render_refined_overlay(
                project_root=project_root,
                sample=args.sample,
                landmark_idx=args.landmark_idx,
                screenshot=screenshot,
                sphere_scale=args.sphere_scale,
                show_boundary=not bool(args.hide_boundary),
                show_face_context=bool(args.show_face_context),
                local_zoom=args.local_zoom,
                focus_on_residual=bool(args.focus_on_residual),
            )
        else:
            render_sample(
                project_root=project_root,
                sample=args.sample,
                view=args.view,
                screenshot=screenshot,
                patch_radius_mm=args.patch_radius_mm,
                sphere_scale=args.sphere_scale,
            )
    except Exception as exc:  # pragma: no cover
        sys.exit(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
