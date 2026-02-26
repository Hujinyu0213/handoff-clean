"""
VTK visualization of nasal tip predictions — side / 3-quarter view, small spheres.

Usage (screenshot):
  python scripts/visualization/view_vtk_nasal_tip.py \\
      --sample F001_NE00WH_F3D_THIBAULT \\
      --pred-dir results/predicted_points_nasal_tip \\
      --view side --screenshot results/figures/viz_F001_side.png

Usage (interactive window):
  python scripts/visualization/view_vtk_nasal_tip.py \\
      --sample F001_NE00WH_F3D_THIBAULT \\
      --pred-dir results/predicted_points_nasal_tip

Colour key:
  Red   = Stage2 refined prediction
  Green = Ground truth
  Cyan  = Snap-to-surface
  Orange= Stage1 coarse (smaller sphere)
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import vtk
import vtk.util.numpy_support


# ── helpers ────────────────────────────────────────────────────────────────────

def load_xyz(path: str) -> np.ndarray:
    pts = np.loadtxt(path, skiprows=1)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    return pts.astype(np.float64)


def make_pointcloud_actor(points: np.ndarray,
                          color=(0.0, 0.0, 0.0),
                          point_size: float = 2.0,
                          depth_axis: int = -1,
                          depth_cam_pos: np.ndarray = None) -> vtk.vtkActor:
    """Render a 3-D point cloud.
    If depth_cam_pos is given, points are coloured by distance to camera:
    closer = dark charcoal, farther = light grey — reveals surface shape.
    """
    n = len(points)

    vpts = vtk.vtkPoints()
    vpts.SetData(vtk.util.numpy_support.numpy_to_vtk(
        points.astype(np.float32), deep=True))

    # build vertex cells
    verts = vtk.vtkCellArray()
    n = len(points)
    # each cell: [1, point_id]   → flat int64 array
    cells = np.empty(2 * n, dtype=np.int64)
    cells[0::2] = 1
    cells[1::2] = np.arange(n, dtype=np.int64)
    verts.ImportLegacyFormat(
        vtk.util.numpy_support.numpy_to_vtkIdTypeArray(cells, deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(vpts)
    poly.SetVerts(verts)

    if depth_cam_pos is not None:
        dists = np.linalg.norm(points - depth_cam_pos, axis=1).astype(np.float32)
        dmin, dmax = dists.min(), dists.max()
        t = (dists - dmin) / max(dmax - dmin, 1e-6)
        # closest = dark (0.05), farthest = light (0.78)
        vals = (0.05 + t * 0.73).astype(np.float32)
        rgb_u8 = (np.stack([vals, vals, vals], axis=1) * 255).astype(np.uint8)
        colors_vtk = vtk.util.numpy_support.numpy_to_vtk(
            rgb_u8, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        colors_vtk.SetName("Colors")
        colors_vtk.SetNumberOfComponents(3)
        poly.GetPointData().SetScalars(colors_vtk)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
    else:
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    if depth_cam_pos is None:
        actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetPointSize(point_size)
    actor.GetProperty().RenderPointsAsSpheresOn()
    actor.GetProperty().SetOpacity(1.0)
    return actor


def make_sphere_actor(center: np.ndarray,
                      radius: float,
                      color: tuple,
                      opacity: float = 1.0) -> vtk.vtkActor:
    """Render a single landmark as a geometric sphere."""
    src = vtk.vtkSphereSource()
    src.SetCenter(float(center[0]), float(center[1]), float(center[2]))
    src.SetRadius(radius)
    src.SetPhiResolution(24)
    src.SetThetaResolution(24)
    src.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(src.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    return actor


def make_legend_actor(lines: list[str]) -> vtk.vtkTextActor:
    text = "\n".join(lines)
    ta = vtk.vtkTextActor()
    ta.SetInput(text)
    ta.GetTextProperty().SetFontSize(16)
    ta.GetTextProperty().SetColor(0.0, 0.0, 0.0)   # black text on white bg
    ta.GetTextProperty().SetFontFamilyToArial()
    ta.GetTextProperty().ShadowOn()
    ta.SetPosition(14, 14)
    return ta


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="VTK nasal tip visualiser (side view, small spheres)")
    ap.add_argument("--sample",        required=True,  help="Sample folder name, e.g. F001_NE00WH_F3D_THIBAULT")
    ap.add_argument("--project-root",  default=".",    help="Project root folder")
    ap.add_argument("--pred-dir",      default="",     help="Directory with .xyz files")
    ap.add_argument("--sphere-radius", type=float, default=1.0,
                    help="Landmark sphere radius in mm  (default 1.0)")
    ap.add_argument("--point-size",    type=float, default=2.5,
                    help="Point cloud GL point size in pixels (default 1.5)")
    ap.add_argument("--view", default="side",
                    choices=["side", "side_r", "front", "top", "quarter",
                             "nose_side", "nose_side_r", "nose_front", "nose_quarter"],
                    help="Camera preset. nose_* variants crop to local nose region.")
    ap.add_argument("--nose-radius", type=float, default=50.0,
                    help="Radius (mm) for nose-crop views (default 50 mm)")
    ap.add_argument("--screenshot",    default="",     help="PNG output path (omit for interactive window)")
    args = ap.parse_args()

    root     = Path(args.project_root).resolve()
    pred_dir = (Path(args.pred_dir).resolve()
                if args.pred_dir
                else root / "results" / "predicted_points_nasal_tip")

    pc_path      = root / "data" / "pointcloud" / args.sample / "pointcloud_full.npy"
    pred_file    = pred_dir / f"{args.sample}_predicted.xyz"
    gt_file      = pred_dir / f"{args.sample}_ground_truth.xyz"
    snapped_file = pred_dir / f"{args.sample}_predicted_snapped.xyz"
    coarse_file  = pred_dir / f"{args.sample}_coarse.xyz"

    if not pc_path.exists():
        sys.exit(f"[ERROR] Pointcloud not found: {pc_path}")
    if not pred_file.exists():
        sys.exit(f"[ERROR] Predicted xyz not found: {pred_file}")

    # ── load data ──────────────────────────────────────────────────────────────
    pc      = np.load(str(pc_path)).astype(np.float64)
    pred    = load_xyz(str(pred_file))[0]
    gt      = load_xyz(str(gt_file))[0]      if gt_file.exists()      else None
    snapped = load_xyz(str(snapped_file))[0] if snapped_file.exists() else None
    coarse  = load_xyz(str(coarse_file))[0]  if coarse_file.exists()  else None

    centroid  = pc.mean(axis=0)
    pc_range  = pc.max(axis=0) - pc.min(axis=0)
    max_span  = float(pc_range.max())
    cam_dist  = max_span * 1.8

    # ── decide which point cloud to show (full vs nose-cropped) ───────────────
    is_nose_view = args.view.startswith("nose_")
    base_view    = args.view[5:] if is_nose_view else args.view   # e.g. "side"

    if is_nose_view:
        # crop reference = GT if available, else refined prediction
        crop_center = gt if gt is not None else pred
        dists = np.linalg.norm(pc - crop_center, axis=1)
        pc_show = pc[dists <= args.nose_radius]
        if len(pc_show) < 20:          # fallback: use full cloud
            pc_show = pc
        pt_size  = max(args.point_size, 4.0)   # larger pts for close-up nose view
    else:
        pc_show  = pc
        pt_size  = args.point_size

    # ── camera position (computed before actors so depth-shading can use it) ──
    cx, cy, cz = centroid

    if is_nose_view:
        nc    = crop_center
        close = args.nose_radius * 1.5
        focal = nc.copy()
        if base_view == "side":
            cam_pos = np.array([nc[0] - close, nc[1], nc[2]])
            up = (0, 1, 0)
        elif base_view == "side_r":
            cam_pos = np.array([nc[0] + close, nc[1], nc[2]])
            up = (0, 1, 0)
        elif base_view == "front":
            cam_pos = np.array([nc[0], nc[1], nc[2] + close])
            up = (0, 1, 0)
        else:  # quarter
            cam_pos = np.array([nc[0] - close * 0.6, nc[1] + close * 0.2, nc[2] + close * 0.8])
            up = (0, 1, 0)
    else:
        focal   = np.array([cx, cy, cz + pc_range[2] * 0.1])
        if base_view == "side":
            cam_pos = np.array([cx - cam_dist, cy, cz]);          up = (0,  1, 0)
        elif base_view == "side_r":
            cam_pos = np.array([cx + cam_dist, cy, cz]);          up = (0,  1, 0)
        elif base_view == "front":
            cam_pos = np.array([cx, cy, cz + cam_dist]);          focal = centroid.copy(); up = (0, 1, 0)
        elif base_view == "top":
            cam_pos = np.array([cx, cy + cam_dist, cz]);          focal = centroid.copy(); up = (0, 0,-1)
        else:  # quarter
            cam_pos = np.array([cx - cam_dist*0.7, cy + cam_dist*0.25, cz + cam_dist*0.6]); focal = centroid.copy(); up = (0, 1, 0)

    # ── renderer ──────────────────────────────────────────────────────────────
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)

    # point cloud: depth-shaded for nose views, solid dark for full-head views
    if is_nose_view:
        renderer.AddActor(make_pointcloud_actor(
            pc_show, depth_cam_pos=cam_pos, point_size=pt_size))
    else:
        renderer.AddActor(make_pointcloud_actor(
            pc_show, color=(0.08, 0.08, 0.10), point_size=pt_size))

    r = args.sphere_radius
    if coarse is not None:
        renderer.AddActor(make_sphere_actor(coarse,  r * 0.55, (1.0, 0.65, 0.1),  opacity=0.85))
    if snapped is not None:
        renderer.AddActor(make_sphere_actor(snapped, r * 0.75, (0.15, 0.85, 1.0), opacity=0.95))
    if gt is not None:
        renderer.AddActor(make_sphere_actor(gt,      r,        (0.15, 1.0, 0.25), opacity=1.0))
    renderer.AddActor(make_sphere_actor(pred,        r,        (1.0, 0.18, 0.18), opacity=1.0))

    # ── coordinate axes box (depth/orientation cue) ───────────────────────────
    bounds = pc_show.flatten() if False else [
        pc_show[:,0].min(), pc_show[:,0].max(),
        pc_show[:,1].min(), pc_show[:,1].max(),
        pc_show[:,2].min(), pc_show[:,2].max(),
    ]
    cube_axes = vtk.vtkCubeAxesActor()
    cube_axes.SetBounds(*bounds)
    cube_axes.SetCamera(renderer.GetActiveCamera())
    cube_axes.SetXTitle("X (mm)")
    cube_axes.SetYTitle("Y (mm)")
    cube_axes.SetZTitle("Z (mm)")
    cube_axes.GetTitleTextProperty(0).SetColor(0.15, 0.15, 0.15)
    cube_axes.GetTitleTextProperty(1).SetColor(0.15, 0.15, 0.15)
    cube_axes.GetTitleTextProperty(2).SetColor(0.15, 0.15, 0.15)
    cube_axes.GetLabelTextProperty(0).SetColor(0.15, 0.15, 0.15)
    cube_axes.GetLabelTextProperty(1).SetColor(0.15, 0.15, 0.15)
    cube_axes.GetLabelTextProperty(2).SetColor(0.15, 0.15, 0.15)
    cube_axes.GetXAxesLinesProperty().SetColor(0.5, 0.1, 0.1)
    cube_axes.GetYAxesLinesProperty().SetColor(0.1, 0.5, 0.1)
    cube_axes.GetZAxesLinesProperty().SetColor(0.1, 0.1, 0.7)
    cube_axes.DrawXGridlinesOn()
    cube_axes.DrawYGridlinesOn()
    cube_axes.DrawZGridlinesOn()
    cube_axes.GetXAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
    cube_axes.GetYAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
    cube_axes.GetZAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
    cube_axes.SetFlyModeToStaticTriad()
    renderer.AddActor(cube_axes)

    # ── camera ────────────────────────────────────────────────────────────────
    cam = renderer.GetActiveCamera()
    cam.SetPosition(*cam_pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)
    renderer.ResetCameraClippingRange()

    # ── legend ────────────────────────────────────────────────────────────────
    legend_lines = [
        f"Sample: {args.sample}",
        f"View: {args.view}  |  sphere r={r:.1f} mm"
        + (f"  |  nose crop r={args.nose_radius:.0f} mm" if is_nose_view else ""),
        "",
        "Red    = Stage2 refined",
        "Green  = Ground truth",
        "Cyan   = Snap-to-surface",
        "Orange = Stage1 coarse",
    ]
    # add errors from meta file if present
    meta_path = pred_dir / f"{args.sample}_meta.txt"
    if meta_path.exists():
        legend_lines.append("")
        with open(meta_path) as fh:
            for line in fh:
                line = line.strip()
                if any(k in line for k in ("coarse", "refined", "Snapped", "Snap delta")):
                    legend_lines.append(line)

    renderer.AddActor2D(make_legend_actor(legend_lines))

    # ── render window ─────────────────────────────────────────────────────────
    win = vtk.vtkRenderWindow()
    win.SetSize(1600, 950)
    win.SetWindowName(f"Nasal Tip — {args.sample} — {args.view} view")
    win.AddRenderer(renderer)

    if args.screenshot:
        out = Path(args.screenshot)
        out.parent.mkdir(parents=True, exist_ok=True)
        win.SetOffScreenRendering(1)
        win.Render()
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(win)
        w2i.SetScale(2)          # 2× supersampling for crisp output
        w2i.Update()
        png = vtk.vtkPNGWriter()
        png.SetFileName(str(out))
        png.SetInputConnection(w2i.GetOutputPort())
        png.Write()
        print(f"[SAVED] {out}")
        win.Finalize()
    else:
        iren = vtk.vtkRenderWindowInteractor()
        iren.SetRenderWindow(win)
        style = vtk.vtkInteractorStyleTrackballCamera()
        iren.SetInteractorStyle(style)
        win.Render()
        print("Drag to rotate, scroll to zoom, right-drag to pan.  Close window to exit.")
        iren.Start()


if __name__ == "__main__":
    main()
