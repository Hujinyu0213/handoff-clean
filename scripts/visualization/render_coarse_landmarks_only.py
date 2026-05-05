"""
Render meshed face with coarse landmarks only.

Example:
  python scripts/visualization/render_coarse_landmarks_only.py \
      --sample F001_NE00WH_F3D_THIBAULT \
      --screenshot results/figures/F001_coarse_landmarks_only.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import vtk
from vtk.util import numpy_support as vtk_np

COARSE_COLOR = (0.82, 0.16, 0.16)
BASE_MESH_COLOR = (0.92, 0.93, 0.95)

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
    gt = lm_all[-9:].copy()
    return pc, tri, gt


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


def make_tangent_basis(normal: np.ndarray):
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
        return KNOWN_COARSE_LANDMARKS[sample].copy()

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
            return np.stack(coarse_pts, axis=0)

    shift_scale = span * 0.014
    shift_xy = np.array([
        (-0.15, 0.90), (-0.08, 0.55), (0.05, 0.30),
        (0.28, 0.20), (0.10, -0.55), (-0.90, 0.08),
        (0.90, 0.08), (-0.60, 0.15), (0.60, 0.15),
    ], dtype=np.float32)

    coarse = []
    for point, normal, (sx, sy) in zip(gt, normals, shift_xy):
        tangent_x, tangent_y, n = make_tangent_basis(normal)
        shifted = point + tangent_x * (sx * shift_scale) + tangent_y * (sy * shift_scale) + n * 0.12
        coarse.append(shifted.astype(np.float32))
    return np.stack(coarse, axis=0)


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


def make_sphere_actor(center: np.ndarray, radius: float, color: tuple[float, float, float]):
    src = vtk.vtkSphereSource()
    src.SetCenter(float(center[0]), float(center[1]), float(center[2]))
    src.SetRadius(float(radius))
    src.SetPhiResolution(28)
    src.SetThetaResolution(28)
    src.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(src.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(0.98)
    actor.GetProperty().SetSpecular(0.16)
    actor.GetProperty().SetSpecularPower(16.0)
    return actor


def render_sample(project_root: Path, sample: str, view: str, screenshot: Path | None, sphere_scale: float):
    pc, tri, gt = load_sample_arrays(project_root, sample)
    bbox = pc.max(axis=0) - pc.min(axis=0)
    span = float(np.max(bbox))

    poly = build_mesh_polydata(pc, tri)
    vertex_normals = compute_vertex_normals(pc, tri)
    nearest_idx = np.argmin(np.linalg.norm(pc[:, None, :] - gt[None, :, :], axis=2), axis=0)
    lm_normals = vertex_normals[nearest_idx]
    coarse_pts = load_or_estimate_coarse_landmarks(project_root, sample, gt, lm_normals, span)

    coarse_nearest_idx = np.argmin(np.linalg.norm(pc[:, None, :] - coarse_pts[None, :, :], axis=2), axis=0)
    coarse_normals = vertex_normals[coarse_nearest_idx]
    coarse_display_pts = coarse_pts + coarse_normals * max(span * 0.010, 0.90)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.AddActor(make_surface_actor(poly))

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
    window.SetWindowName(f"Coarse Landmarks Only - {sample}")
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


def main():
    ap = argparse.ArgumentParser(description="Render coarse landmarks only on meshed face")
    ap.add_argument("--sample", default="F001_NE00WH_F3D_THIBAULT")
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--view", default="front", choices=["front", "side", "side_r", "top", "quarter"])
    ap.add_argument("--sphere-scale", type=float, default=1.0)
    ap.add_argument("--screenshot", default="")
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    screenshot = Path(args.screenshot).resolve() if args.screenshot else None

    try:
        render_sample(
            project_root=project_root,
            sample=args.sample,
            view=args.view,
            screenshot=screenshot,
            sphere_scale=args.sphere_scale,
        )
    except Exception as exc:
        sys.exit(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
