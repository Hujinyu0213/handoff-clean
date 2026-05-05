"""
Render a meshed face scan with the 9 ground-truth landmarks and label names.

This uses:
  - data/pointcloud/<sample>/pointcloud_full.npy
  - data/pointcloud/<sample>/triangles.npy
  - data/pointcloud/<sample>/nose_landmarks.npy (last 9 rows = GT landmarks)

Example:
  python scripts/visualization/render_gt_mesh_landmarks.py \
      --sample F001_NE00WH_F3D_THIBAULT \
      --view quarter \
      --screenshot results/figures/F001_gt_mesh_9landmarks.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import vtk
from vtk.util import numpy_support as vtk_np

LANDMARK_NAMES = [
    "Glabella",
    "Nasion",
    "Rhinion",
    "Nasal Tip",
    "Subnasale",
    "Alare R",
    "Alare L",
    "Zygion R",
    "Zygion L",
]

LANDMARK_COLOR = (0.10, 0.38, 0.95)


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


def make_mesh_surface_and_edge_actors(pc: np.ndarray, tri: np.ndarray):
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

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)

    surface = vtk.vtkActor()
    surface.SetMapper(mapper)
    surface.GetProperty().SetColor(0.84, 0.86, 0.90)
    surface.GetProperty().SetOpacity(0.42)
    surface.GetProperty().SetSpecular(0.10)
    surface.GetProperty().SetSpecularPower(18.0)
    surface.GetProperty().SetDiffuse(0.90)
    surface.GetProperty().SetAmbient(0.18)

    edges = vtk.vtkActor()
    edges.SetMapper(mapper)
    edges.GetProperty().SetRepresentationToWireframe()
    edges.GetProperty().SetColor(0.34, 0.37, 0.45)
    edges.GetProperty().SetLineWidth(0.8)
    edges.GetProperty().SetOpacity(0.35)

    return surface, edges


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
    actor.GetProperty().SetOpacity(1.0)
    actor.GetProperty().SetSpecular(0.18)
    actor.GetProperty().SetSpecularPower(20.0)
    return actor


def make_label_actor(
    text: str,
    position: np.ndarray,
    color: tuple[float, float, float],
    justification: str = "left",
):
    actor = vtk.vtkBillboardTextActor3D()
    actor.SetInput(text)
    actor.SetPosition(float(position[0]), float(position[1]), float(position[2]))
    prop = actor.GetTextProperty()
    prop.SetFontFamilyToArial()
    prop.SetFontSize(40)
    prop.BoldOn()
    prop.ShadowOn()
    prop.SetColor(*color)
    prop.SetBackgroundColor(1.0, 1.0, 1.0)
    prop.SetBackgroundOpacity(0.55)
    if justification == "right":
        prop.SetJustificationToRight()
    else:
        prop.SetJustificationToLeft()
    return actor


def make_legend_actor(lines: list[str], pos=(16, 16), font_size=16):
    actor = vtk.vtkTextActor()
    actor.SetInput("\n".join(lines))
    prop = actor.GetTextProperty()
    prop.SetFontFamilyToArial()
    prop.SetFontSize(font_size)
    prop.SetColor(0.0, 0.0, 0.0)
    prop.ShadowOn()
    actor.SetPosition(*pos)
    return actor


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


def compute_label_positions(gt: np.ndarray, pc: np.ndarray):
    centroid = pc.mean(axis=0)
    bbox = pc.max(axis=0) - pc.min(axis=0)
    span = float(np.max(bbox))
    side_push = span * 0.030
    vertical_push = span * 0.010
    depth_push = span * 0.006

    # Keep labels beside each landmark while leaving enough separation to stay legible.
    x_scales = np.array([0.42, 0.40, 0.38, 0.46, 0.36, -0.62, 0.62, -0.52, 0.52], dtype=np.float32)
    y_scales = np.array([0.10, 0.02, -0.02, 2.20, -0.18, -0.04, -0.04, 0.10, 0.10], dtype=np.float32)
    z_scales = np.array([0.10, 0.06, 0.04, 0.06, 0.02, 0.02, 0.02, -0.02, -0.02], dtype=np.float32)

    label_positions = []
    for idx, point in enumerate(gt):
        direction = point - centroid
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            direction = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            direction = direction / norm
        offset = direction * (side_push * 0.20)
        offset[0] += x_scales[idx] * side_push
        offset[1] += y_scales[idx] * vertical_push
        offset[2] += z_scales[idx] * depth_push
        label_positions.append(point + offset)
    return np.asarray(label_positions, dtype=np.float32)
def render_sample(project_root: Path, sample: str, view: str, screenshot: Path | None, sphere_scale: float):
    pc, tri, gt = load_sample_arrays(project_root, sample)
    label_positions = compute_label_positions(gt, pc)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)

    surface, edges = make_mesh_surface_and_edge_actors(pc, tri)
    renderer.AddActor(surface)
    renderer.AddActor(edges)

    bbox = pc.max(axis=0) - pc.min(axis=0)
    sphere_radius = max(float(np.max(bbox)) * 0.010 * sphere_scale, 0.9)

    for idx, (name, point, label_pos) in enumerate(zip(LANDMARK_NAMES, gt, label_positions), start=1):
        renderer.AddActor(make_sphere_actor(point, sphere_radius, LANDMARK_COLOR))
        justification = "right" if float(label_pos[0]) < float(point[0]) else "left"
        renderer.AddActor(make_label_actor(f"{idx}. {name}", label_pos, LANDMARK_COLOR, justification=justification))

    cam_pos, focal, up = compute_camera(view, pc)
    cam = renderer.GetActiveCamera()
    cam.SetPosition(*cam_pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)

    renderer.ResetCameraClippingRange()

    window = vtk.vtkRenderWindow()
    window.SetWindowName(f"GT Mesh Landmarks - {sample}")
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
    ap = argparse.ArgumentParser(description="Render meshed face scan with 9 GT landmarks and labels")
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
    except Exception as exc:  # pragma: no cover
        sys.exit(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
