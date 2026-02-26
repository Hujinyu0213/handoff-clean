"""
VTK visualization of Heatmap predictions for ALL 9 landmarks.

Each landmark is shown with a unique colour.
  Solid sphere   = Predicted (heatmap soft-argmax)
  Wireframe ring = Ground truth (same colour, outlined)
  Small dot      = Stage1 coarse (grey)

Usage (interactive):
  python scripts/visualization/view_vtk_all_landmarks.py \\
      --sample F001_NE00WH_F3D_THIBAULT \\
      --pred-dir results/predicted_points_all_landmarks_heatmap/F001_NE00WH_F3D_THIBAULT \\
      --view front --project-root .

Usage (screenshot):
  python scripts/visualization/view_vtk_all_landmarks.py \\
      --sample F001_NE00WH_F3D_THIBAULT \\
      --pred-dir results/predicted_points_all_landmarks_heatmap/F001_NE00WH_F3D_THIBAULT \\
      --view front --project-root . --screenshot results/figures/viz_all_F001.png

Colour legend (by prediction type — same as view_vtk_9landmarks):
  Orange (small)  = Stage1 coarse
  Red             = Heatmap prediction (soft-argmax)
  Cyan            = Snapped to surface
  Green (larger)  = Ground truth
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import vtk
import vtk.util.numpy_support


# ── Fixed colours per prediction type (matches view_vtk_9landmarks style) ────
COL_COARSE  = (1.00, 0.55, 0.10)   # orange
COL_PRED    = (1.00, 0.18, 0.18)   # red
COL_SNAPPED = (0.10, 0.85, 1.00)   # cyan
COL_GT      = (0.15, 1.00, 0.25)   # green

LANDMARK_ORDER = [
    "glabella", "nasion", "rhinion", "nasal_tip", "subnasale",
    "alare_r", "alare_l", "zygion_r", "zygion_l"
]


# ── helpers ───────────────────────────────────────────────────────────────────

def load_xyz(path):
    if not os.path.exists(path):
        return None
    pts = np.loadtxt(path, skiprows=1)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    return pts[0].astype(np.float64)


def make_pointcloud_actor(points, color=(0.08, 0.08, 0.10),
                          point_size=2.0, depth_cam_pos=None):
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
        dmin, dmax = dists.min(), dists.max()
        t = (dists - dmin) / max(dmax - dmin, 1e-6)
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
    actor.GetProperty().SetOpacity(1.0)
    return actor


def make_sphere_actor(center, radius, color, opacity=1.0, wireframe=False):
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
    if wireframe:
        actor.GetProperty().SetRepresentationToWireframe()
        actor.GetProperty().SetLineWidth(2.0)
    return actor


def make_label_actor(text, position, color=(0.0, 0.0, 0.0), font_size=13):
    ta = vtk.vtkBillboardTextActor3D()
    ta.SetInput(text)
    ta.SetPosition(float(position[0]), float(position[1]), float(position[2]))
    ta.GetTextProperty().SetFontSize(font_size)
    ta.GetTextProperty().SetColor(*color)
    ta.GetTextProperty().SetFontFamilyToArial()
    ta.GetTextProperty().BoldOn()
    ta.GetTextProperty().SetJustificationToCentered()
    return ta


def make_legend_actor(lines, position=(14, 14), font_size=14):
    text = "\n".join(lines)
    ta = vtk.vtkTextActor()
    ta.SetInput(text)
    ta.GetTextProperty().SetFontSize(font_size)
    ta.GetTextProperty().SetColor(0.0, 0.0, 0.0)
    ta.GetTextProperty().SetFontFamilyToArial()
    ta.GetTextProperty().ShadowOn()
    ta.SetPosition(*position)
    return ta


def add_cube_axes(renderer, pc_show):
    bounds = [
        pc_show[:, 0].min(), pc_show[:, 0].max(),
        pc_show[:, 1].min(), pc_show[:, 1].max(),
        pc_show[:, 2].min(), pc_show[:, 2].max(),
    ]
    ca = vtk.vtkCubeAxesActor()
    ca.SetBounds(*bounds)
    ca.SetCamera(renderer.GetActiveCamera())
    ca.SetXTitle("X (mm)"); ca.SetYTitle("Y (mm)"); ca.SetZTitle("Z (mm)")
    for i in range(3):
        ca.GetTitleTextProperty(i).SetColor(0.2, 0.2, 0.2)
        ca.GetLabelTextProperty(i).SetColor(0.2, 0.2, 0.2)
    ca.GetXAxesLinesProperty().SetColor(0.5, 0.1, 0.1)
    ca.GetYAxesLinesProperty().SetColor(0.1, 0.5, 0.1)
    ca.GetZAxesLinesProperty().SetColor(0.1, 0.1, 0.7)
    ca.DrawXGridlinesOn(); ca.DrawYGridlinesOn(); ca.DrawZGridlinesOn()
    for i in range(3):
        ca.GetXAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
        ca.GetYAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
        ca.GetZAxesGridlinesProperty().SetColor(0.85, 0.85, 0.85)
    ca.SetFlyModeToStaticTriad()
    renderer.AddActor(ca)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="VTK all-9-landmarks heatmap visualiser")
    ap.add_argument("--sample",        required=True)
    ap.add_argument("--project-root",  default=".")
    ap.add_argument("--pred-dir",      default="")
    ap.add_argument("--sphere-radius", type=float, default=1.5)
    ap.add_argument("--point-size",    type=float, default=2.0)
    ap.add_argument("--view", default="front",
                    choices=["side", "side_r", "front", "top", "quarter",
                             "nose_front", "nose_side", "nose_quarter"])
    ap.add_argument("--nose-radius",   type=float, default=60.0)
    ap.add_argument("--show-labels",   action="store_true", default=False)
    ap.add_argument("--show",          default="snapped",
                    choices=["coarse", "pred", "snapped", "all"],
                    help="Which prediction type to show (default: snapped)")
    ap.add_argument("--landmarks", nargs="*", default=LANDMARK_ORDER,
                    help="Subset of landmarks to show (default: all 9)")
    ap.add_argument("--screenshot",    default="")
    args = ap.parse_args()

    root     = Path(args.project_root).resolve()
    pred_dir = (Path(args.pred_dir).resolve()
                if args.pred_dir
                else root / "results" / "predicted_points_all_landmarks_heatmap" / args.sample)

    pc_path = root / "data" / "pointcloud" / args.sample / "pointcloud_full.npy"
    if not pc_path.exists():
        sys.exit(f"[ERROR] Point cloud not found: {pc_path}")

    pc = np.load(str(pc_path)).astype(np.float64)
    centroid  = pc.mean(axis=0)
    pc_range  = pc.max(axis=0) - pc.min(axis=0)
    cam_dist  = float(pc_range.max()) * 1.8

    # Load all landmark XYZ files
    lm_data = {}
    for lm_tag in args.landmarks:
        pred_path    = pred_dir / f"{args.sample}_{lm_tag}_predicted.xyz"
        gt_path      = pred_dir / f"{args.sample}_{lm_tag}_ground_truth.xyz"
        coarse_path  = pred_dir / f"{args.sample}_{lm_tag}_coarse.xyz"
        snapped_path = pred_dir / f"{args.sample}_{lm_tag}_predicted_snapped.xyz"
        pred_pt = load_xyz(str(pred_path))
        if pred_pt is None:
            print(f"  [SKIP] {lm_tag} (no predicted xyz)"); continue
        lm_data[lm_tag] = {
            "pred":    pred_pt,
            "gt":      load_xyz(str(gt_path)),
            "coarse":  load_xyz(str(coarse_path)),
            "snapped": load_xyz(str(snapped_path)),
        }

    if not lm_data:
        sys.exit("[ERROR] No landmark XYZ files found. Run export_heatmap_xyz_all.py first.")

    # Camera setup
    is_nose = args.view.startswith("nose_")
    base_view = args.view[5:] if is_nose else args.view

    if is_nose:
        # Crop center: average of all GT points (or pred if no GT)
        ref_pts = []
        for d in lm_data.values():
            ref_pts.append(d["gt"] if d["gt"] is not None else d["pred"])
        crop_center = np.mean(ref_pts, axis=0)
        dists   = np.linalg.norm(pc - crop_center, axis=1)
        pc_show = pc[dists <= args.nose_radius]
        if len(pc_show) < 20: pc_show = pc
        pt_size = max(args.point_size, 4.0)
        nc      = crop_center
        close   = args.nose_radius * 1.5
        focal   = nc.copy()
        if base_view == "front":
            cam_pos = np.array([nc[0], nc[1], nc[2] + close]); up = (0, 1, 0)
        elif base_view == "side":
            cam_pos = np.array([nc[0] - close, nc[1], nc[2]]); up = (0, 1, 0)
        elif base_view == "side_r":
            cam_pos = np.array([nc[0] + close, nc[1], nc[2]]); up = (0, 1, 0)
        else:
            cam_pos = np.array([nc[0] - close*0.6, nc[1]+close*0.2, nc[2]+close*0.8]); up = (0, 1, 0)
    else:
        pc_show = pc
        pt_size = args.point_size
        cx, cy, cz = centroid
        focal = np.array([cx, cy, cz + pc_range[2] * 0.1])
        if base_view == "side":
            cam_pos = np.array([cx - cam_dist, cy, cz]); up = (0, 1, 0)
        elif base_view == "side_r":
            cam_pos = np.array([cx + cam_dist, cy, cz]); up = (0, 1, 0)
        elif base_view == "front":
            cam_pos = np.array([cx, cy, cz + cam_dist]); focal = centroid.copy(); up = (0, 1, 0)
        elif base_view == "top":
            cam_pos = np.array([cx, cy + cam_dist, cz]); focal = centroid.copy(); up = (0, 0, -1)
        else:  # quarter
            cam_pos = np.array([cx - cam_dist*0.7, cy + cam_dist*0.25, cz + cam_dist*0.6])
            focal = centroid.copy(); up = (0, 1, 0)

    # Build renderer
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)

    # Point cloud
    if is_nose:
        renderer.AddActor(make_pointcloud_actor(pc_show, depth_cam_pos=cam_pos, point_size=pt_size))
    else:
        renderer.AddActor(make_pointcloud_actor(pc_show, color=(0.08, 0.08, 0.10), point_size=pt_size))

    r = args.sphere_radius

    show = args.show  # coarse | pred | snapped | all

    # Add spheres for each landmark — fixed colours per type (same as view_vtk_9landmarks)
    for lm_tag, d in lm_data.items():
        pred   = d["pred"]
        gt     = d["gt"]
        coarse = d["coarse"]
        snapped = d["snapped"]

        if (show in ("coarse", "all")) and coarse  is not None:
            renderer.AddActor(make_sphere_actor(coarse,  r * 0.45, COL_COARSE,  opacity=0.70))
        if (show in ("pred",   "all")) and pred    is not None:
            renderer.AddActor(make_sphere_actor(pred,    r * 0.60, COL_PRED,    opacity=0.85))
        if (show in ("snapped","all")) and snapped is not None:
            renderer.AddActor(make_sphere_actor(snapped, r * 0.75, COL_SNAPPED, opacity=0.90))
        if gt is not None:
            renderer.AddActor(make_sphere_actor(gt,      r,        COL_GT,      opacity=1.00))

        # Label: landmark name near GT point
        if args.show_labels and gt is not None:
            label_pos = gt.copy()
            label_pos[1] += r * 2.5
            renderer.AddActor(make_label_actor(lm_tag, label_pos, color=(0.0, 0.0, 0.0), font_size=12))

    add_cube_axes(renderer, pc_show)

    # Camera
    cam = renderer.GetActiveCamera()
    cam.SetPosition(*cam_pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)
    renderer.ResetCameraClippingRange()

    # Legend
    show_labels_map = {
        "coarse":  "Orange (small) = Coarse (Stage1)",
        "pred":    "Red            = Heatmap prediction",
        "snapped": "Cyan           = Snapped",
        "all":     "Orange=Coarse  Red=Pred  Cyan=Snap",
    }
    legend = [
        f"Sample: {args.sample}",
        f"View: {args.view}  |  r={r:.1f} mm  |  show={show}",
        "",
        show_labels_map.get(show, ""),
        "Green (large)  = Ground Truth",
        "",
    ]
    # Load errors from meta file
    meta_path = pred_dir / f"{args.sample}_all_meta.txt"
    errors = {}
    if meta_path.exists():
        for line in open(meta_path):
            parts = line.strip().split()
            if len(parts) >= 4 and parts[0] in LANDMARK_ORDER:
                try: errors[parts[0]] = float(parts[2])
                except ValueError: pass

    for lm in LANDMARK_ORDER:
        if lm not in lm_data: continue
        d = lm_data[lm]
        if show in ("snapped", "all") and d["snapped"] is not None and d["gt"] is not None:
            err_str = f"  snap={np.linalg.norm(d['snapped']-d['gt']):.2f}mm"
        elif show in ("pred", "all") and d["pred"] is not None and d["gt"] is not None:
            err_str = f"  pred={np.linalg.norm(d['pred']-d['gt']):.2f}mm"
        elif lm in errors:
            err_str = f"  {errors[lm]:.2f}mm"
        else:
            err_str = ""
        legend.append(f"  {lm.replace('_',' '):<14}{err_str}")

    renderer.AddActor2D(make_legend_actor(legend, font_size=13))

    # Window title legend (right side) — color swatches as text chars
    win = vtk.vtkRenderWindow()
    win.SetSize(1280, 900)
    win.SetWindowName(f"9 Landmarks Heatmap — {args.sample}")
    win.AddRenderer(renderer)

    if args.screenshot:
        out = Path(args.screenshot)
        out.parent.mkdir(parents=True, exist_ok=True)
        win.SetOffScreenRendering(1)
        win.Render()
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(win)
        w2i.SetScale(2)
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
        iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        win.Render()
        print("Drag to rotate, scroll to zoom, right-drag to pan.  Close window to exit.")
        iren.Start()


if __name__ == "__main__":
    main()
