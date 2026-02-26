"""
VTK visualization of 9-landmark coarse-to-fine predictions.

Reads XYZ files from:  results/predicted_points_9landmarks/<sample>/

Colour key per landmark sphere:
  Orange (small)  = Stage1 coarse
  Red             = Stage2 refined
  Cyan            = Snap-to-surface
  Green (larger)  = Ground truth

Usage (interactive):
  python scripts/visualization/view_vtk_9landmarks.py --sample F001_NE00WH_F3D_THIBAULT

Usage (screenshot):
  python scripts/visualization/view_vtk_9landmarks.py --sample F001_NE00WH_F3D_THIBAULT \\
      --view front --screenshot results/figures/F001_9lm_front.png
"""
import argparse, os, sys
from pathlib import Path

import numpy as np
import vtk
import vtk.util.numpy_support

LANDMARK_NAMES = [
    "Glabella", "Nasion", "Rhinion",
    "Nasal_Tip", "Subnasale",
    "Alare_R", "Alare_L",
    "Zygion_R", "Zygion_L",
]

# Each landmark gets a distinct hue for GT sphere labels
LM_COLORS_GT = [
    (0.20, 1.00, 0.30),   # Glabella     — green
    (0.00, 0.85, 0.85),   # Nasion       — cyan-green
    (0.90, 0.80, 0.10),   # Rhinion      — yellow
    (1.00, 0.20, 0.20),   # Nasal Tip    — red
    (0.80, 0.30, 1.00),   # Subnasale    — violet
    (1.00, 0.55, 0.10),   # Alare R      — orange
    (0.10, 0.55, 1.00),   # Alare L      — blue
    (1.00, 0.30, 0.70),   # Zygion R     — pink
    (0.30, 0.90, 0.50),   # Zygion L     — teal
]


def load_xyz(path):
    pts = np.loadtxt(str(path), skiprows=1)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    return pts.astype(np.float64)


def make_pointcloud_actor(points, color=(0.08, 0.08, 0.10),
                          point_size=2.5, depth_cam_pos=None):
    n = len(points)
    vpts = vtk.vtkPoints()
    vpts.SetData(vtk.util.numpy_support.numpy_to_vtk(
        points.astype(np.float32), deep=True))

    cells = np.empty(2 * n, dtype=np.int64)
    cells[0::2] = 1
    cells[1::2] = np.arange(n, dtype=np.int64)
    verts = vtk.vtkCellArray()
    verts.ImportLegacyFormat(
        vtk.util.numpy_support.numpy_to_vtkIdTypeArray(cells, deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(vpts)
    poly.SetVerts(verts)

    if depth_cam_pos is not None:
        dists = np.linalg.norm(points - depth_cam_pos, axis=1).astype(np.float32)
        t = (dists - dists.min()) / max(dists.max() - dists.min(), 1e-6)
        vals = (0.05 + t * 0.73).astype(np.float32)
        rgb_u8 = (np.stack([vals, vals, vals], axis=1) * 255).astype(np.uint8)
        cv = vtk.util.numpy_support.numpy_to_vtk(
            rgb_u8, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        cv.SetName("Colors"); cv.SetNumberOfComponents(3)
        poly.GetPointData().SetScalars(cv)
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
    return actor


def make_sphere(center, radius, color, opacity=1.0):
    src = vtk.vtkSphereSource()
    src.SetCenter(*center.tolist())
    src.SetRadius(radius)
    src.SetPhiResolution(20)
    src.SetThetaResolution(20)
    src.Update()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(src.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    return actor


def add_cube_axes(renderer, bounds, cam):
    ca = vtk.vtkCubeAxesActor()
    ca.SetBounds(*bounds)
    ca.SetCamera(cam)
    for i in range(3):
        ca.GetTitleTextProperty(i).SetColor(0.15, 0.15, 0.15)
        ca.GetLabelTextProperty(i).SetColor(0.15, 0.15, 0.15)
    ca.GetXAxesLinesProperty().SetColor(0.5, 0.1, 0.1)
    ca.GetYAxesLinesProperty().SetColor(0.1, 0.5, 0.1)
    ca.GetZAxesLinesProperty().SetColor(0.1, 0.1, 0.7)
    ca.GetXAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
    ca.GetYAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
    ca.GetZAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
    ca.SetXTitle("X (mm)"); ca.SetYTitle("Y (mm)"); ca.SetZTitle("Z (mm)")
    ca.DrawXGridlinesOn(); ca.DrawYGridlinesOn(); ca.DrawZGridlinesOn()
    ca.SetFlyModeToStaticTriad()
    renderer.AddActor(ca)


def make_text_actor(text, pos=(14, 14), font_size=14):
    ta = vtk.vtkTextActor()
    ta.SetInput(text)
    ta.GetTextProperty().SetFontSize(font_size)
    ta.GetTextProperty().SetColor(0.0, 0.0, 0.0)
    ta.GetTextProperty().SetFontFamilyToArial()
    ta.SetPosition(*pos)
    return ta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample",       required=True)
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--pred-dir",     default="")
    ap.add_argument("--view",         default="front",
                    choices=["side", "side_r", "front", "top", "quarter",
                             "nose_front", "nose_side", "nose_quarter"])
    ap.add_argument("--nose-radius",  type=float, default=60.0)
    ap.add_argument("--sphere-radius",type=float, default=1.2)
    ap.add_argument("--point-size",   type=float, default=2.5)
    ap.add_argument("--show",         default="snapped",
                    choices=["coarse", "refined", "snapped", "all"],
                    help="Which prediction type to show (default: snapped + gt)")
    ap.add_argument("--screenshot",   default="")
    args = ap.parse_args()

    root     = Path(args.project_root).resolve()
    pred_dir = (Path(args.pred_dir).resolve()
                if args.pred_dir
                else root / "results" / "predicted_points_9landmarks" / args.sample)
    pc_path  = root / "data" / "pointcloud" / args.sample / "pointcloud_full.npy"

    if not pc_path.exists():
        sys.exit(f"[ERROR] Not found: {pc_path}")
    if not pred_dir.exists():
        sys.exit(f"[ERROR] Pred dir not found: {pred_dir}\n"
                 f"  Run eval_9landmarks_snap.py first.")

    pc = np.load(str(pc_path)).astype(np.float64)
    centroid = pc.mean(axis=0)
    pc_range = pc.max(0) - pc.min(0)
    cam_dist = float(pc_range.max()) * 1.8

    # ── load per-landmark xyz ──────────────────────────────────────────────────
    landmarks = {}   # j → {"coarse", "refined", "snapped", "gt"}
    for j, name in enumerate(LANDMARK_NAMES):
        d = {}
        for tag in ("coarse", "refined", "snapped", "gt"):
            f = pred_dir / f"lm{j:02d}_{name}_{tag}.xyz"
            if f.exists():
                d[tag] = load_xyz(f)[0]
        landmarks[j] = d

    if not landmarks[0]:
        sys.exit(f"[ERROR] No xyz files found in {pred_dir}")

    # ── camera setup ──────────────────────────────────────────────────────────
    is_nose = args.view.startswith("nose_")
    base_v  = args.view[5:] if is_nose else args.view

    cx, cy, cz = centroid
    if is_nose:
        # crop around centroid of all GT positions
        gt_pts = np.array([landmarks[j]["gt"] for j in range(9) if "gt" in landmarks[j]])
        nc = gt_pts.mean(axis=0) if len(gt_pts) else centroid
        close = args.nose_radius * 1.5
        focal = nc.copy()
        if base_v == "side":
            cam_pos = np.array([nc[0] - close, nc[1], nc[2]]); up = (0,1,0)
        elif base_v == "side_r":
            cam_pos = np.array([nc[0] + close, nc[1], nc[2]]); up = (0,1,0)
        elif base_v == "front":
            cam_pos = np.array([nc[0], nc[1], nc[2] + close]);  up = (0,1,0)
        else:  # quarter
            cam_pos = np.array([nc[0]-close*0.6, nc[1]+close*0.2, nc[2]+close*0.8]); up=(0,1,0)

        dists = np.linalg.norm(pc - nc, axis=1)
        pc_show = pc[dists <= args.nose_radius]
        if len(pc_show) < 20:
            pc_show = pc
        pt_size = max(args.point_size, 4.0)
    else:
        focal = centroid.copy()
        if base_v == "side":
            cam_pos = np.array([cx - cam_dist, cy, cz]);           up = (0, 1, 0)
        elif base_v == "side_r":
            cam_pos = np.array([cx + cam_dist, cy, cz]);           up = (0, 1, 0)
        elif base_v == "front":
            cam_pos = np.array([cx, cy, cz + cam_dist]);           up = (0, 1, 0)
        elif base_v == "top":
            cam_pos = np.array([cx, cy + cam_dist, cz]);           up = (0, 0,-1)
        else:  # quarter
            cam_pos = np.array([cx-cam_dist*0.7, cy+cam_dist*0.25, cz+cam_dist*0.6]); up=(0,1,0)
        pc_show  = pc
        pt_size  = args.point_size

    # ── renderer ──────────────────────────────────────────────────────────────
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)

    # point cloud
    if is_nose:
        renderer.AddActor(make_pointcloud_actor(pc_show, depth_cam_pos=cam_pos, point_size=pt_size))
    else:
        renderer.AddActor(make_pointcloud_actor(pc_show, color=(0.08, 0.08, 0.10), point_size=pt_size))

    # spheres per landmark — fixed colours per prediction type
    # Orange=coarse  Red=refined  Cyan=snapped  Green=GT
    COL_COARSE  = (1.00, 0.55, 0.10)   # orange
    COL_REFINED = (1.00, 0.18, 0.18)   # red
    COL_SNAPPED = (0.10, 0.85, 1.00)   # cyan
    COL_GT      = (0.15, 1.00, 0.25)   # green

    r = args.sphere_radius
    for j in range(9):
        d = landmarks[j]
        if "coarse"  in d: renderer.AddActor(make_sphere(d["coarse"],  r * 0.45, COL_COARSE,  opacity=0.70))
        if "refined" in d: renderer.AddActor(make_sphere(d["refined"], r * 0.60, COL_REFINED, opacity=0.85))
        if "snapped" in d: renderer.AddActor(make_sphere(d["snapped"], r * 0.75, COL_SNAPPED, opacity=0.90))
        if "gt"      in d: renderer.AddActor(make_sphere(d["gt"],      r,        COL_GT,      opacity=1.00))

    # coordinate axes
    b = [pc_show[:,0].min(), pc_show[:,0].max(),
         pc_show[:,1].min(), pc_show[:,1].max(),
         pc_show[:,2].min(), pc_show[:,2].max()]
    cam_obj = renderer.GetActiveCamera()
    cam_obj.SetPosition(*cam_pos); cam_obj.SetFocalPoint(*focal); cam_obj.SetViewUp(*up)
    add_cube_axes(renderer, b, cam_obj)
    renderer.ResetCameraClippingRange()

    # legend
    legend_lines = [
        f"Sample: {args.sample}",
        f"View: {args.view}  |  r={r:.1f} mm",
        "",
        "Orange (small) = Coarse (Stage1)",
        "Red            = Refined (Stage2)",
        "Cyan           = Snapped",
        "Green (large)  = Ground Truth",
        "",
    ]
    for j, name in enumerate(LANDMARK_NAMES):
        d = landmarks[j]
        err_str = ""
        if "snapped" in d and "gt" in d:
            err_str = f"  snap={np.linalg.norm(d['snapped']-d['gt']):.2f} mm"
        elif "refined" in d and "gt" in d:
            err_str = f"  ref={np.linalg.norm(d['refined']-d['gt']):.2f} mm"
        legend_lines.append(f"  L{j} {name.replace('_',' ')}{err_str}")
    renderer.AddViewProp(make_text_actor("\n".join(legend_lines), pos=(14, 14)))

    # ── render window ─────────────────────────────────────────────────────────
    win = vtk.vtkRenderWindow()
    win.AddRenderer(renderer)
    win.SetSize(1280, 900)
    win.SetWindowName(f"9 Landmarks — {args.sample}")

    if args.screenshot:
        win.SetOffScreenRendering(1)
        win.Render()
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(win); w2i.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(args.screenshot)
        writer.SetInputConnection(w2i.GetOutputPort())
        writer.Write()
        print(f"[SAVED] {args.screenshot}")
    else:
        iren = vtk.vtkRenderWindowInteractor()
        iren.SetRenderWindow(win)
        style = vtk.vtkInteractorStyleTrackballCamera()
        iren.SetInteractorStyle(style)
        win.Render()
        iren.Start()


if __name__ == "__main__":
    main()
