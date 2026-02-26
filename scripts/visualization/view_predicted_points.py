import argparse
from pathlib import Path

import numpy as np


def load_xyz(path: Path) -> np.ndarray:
    pts = np.loadtxt(path, skiprows=1)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    return pts.astype(np.float32)


def print_l2_errors(pred: np.ndarray, gt: np.ndarray):
    n = min(len(pred), len(gt))
    if n == 0:
        print("No points available for L2 error.")
        return

    pred_use = pred[:n]
    gt_use = gt[:n]
    dists = np.linalg.norm(pred_use - gt_use, axis=1)

    print("\n===== L2 Error (Pred vs GT) =====")
    print(f"Point count used: {n}")
    for i, d in enumerate(dists, start=1):
        print(f"Landmark {i:02d}: {d:.4f}")

    rmse = float(np.sqrt(np.mean((pred_use - gt_use) ** 2)))
    print("----- Summary -----")
    print(f"Mean L2:   {float(np.mean(dists)):.4f}")
    print(f"Median L2: {float(np.median(dists)):.4f}")
    print(f"Max L2:    {float(np.max(dists)):.4f}")
    print(f"RMSE xyz:  {rmse:.4f}")


def main():
    parser = argparse.ArgumentParser(description="View predicted landmark points on pointcloud/mesh")
    parser.add_argument("--sample", required=True, help="Sample folder name, e.g. F001_NE00WH_F3D_THIBAULT")
    parser.add_argument("--project-root", default=".", help="Project root folder")
    parser.add_argument("--pred-dir", default="", help="Directory containing .xyz files (default: results/predicted_points_stage2)")
    parser.add_argument("--mesh", default="", help="Optional mesh path (.stl/.ply/.obj)")
    parser.add_argument("--offscreen", action="store_true", help="Render without GUI window")
    parser.add_argument("--screenshot", default="", help="Output image path for offscreen or normal screenshot")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()

    pred_dir = Path(args.pred_dir).resolve() if args.pred_dir else root / "results" / "predicted_points_stage2"

    pc_file = root / "data" / "pointcloud" / args.sample / "pointcloud_full.npy"
    pred_file    = pred_dir / f"{args.sample}_predicted.xyz"
    gt_file      = pred_dir / f"{args.sample}_ground_truth.xyz"
    snapped_file = pred_dir / f"{args.sample}_predicted_snapped.xyz"

    if not pc_file.exists():
        raise FileNotFoundError(f"Pointcloud not found: {pc_file}")
    if not pred_file.exists():
        raise FileNotFoundError(f"Predicted points not found: {pred_file}")

    print(f"Loading pointcloud: {pc_file}")
    pointcloud = np.load(pc_file).astype(np.float32)
    print(f"Pointcloud points: {len(pointcloud)}")
    print(f"Loading predicted points: {pred_file}")
    pred = load_xyz(pred_file)
    gt = load_xyz(gt_file) if gt_file.exists() else None
    snapped = load_xyz(snapped_file) if snapped_file.exists() else None

    if gt is not None:
        print_l2_errors(pred, gt)
    else:
        print("GT file not found, skip L2 error calculation.")

    try:
        import pyvista as pv
    except Exception as e:
        raise RuntimeError("Please install pyvista first: pip install pyvista") from e

    if args.offscreen:
        print("Offscreen mode enabled")
    plotter = pv.Plotter(window_size=(1200, 850), off_screen=args.offscreen)

    # pointcloud (gray)
    plotter.add_points(pointcloud, color="lightgray", point_size=2, render_points_as_spheres=True)

    # predicted points (red)
    plotter.add_points(pred, color="red", point_size=18, render_points_as_spheres=True)

    # ground truth points (green, if available)
    if gt is not None:
        plotter.add_points(gt, color="lime", point_size=14, render_points_as_spheres=True)

    # snapped points (blue, if available)
    if snapped is not None:
        plotter.add_points(snapped, color="deepskyblue", point_size=12, render_points_as_spheres=True)

    # optional mesh
    if args.mesh:
        mesh_path = Path(args.mesh)
        if not mesh_path.is_absolute():
            mesh_path = (root / mesh_path).resolve()
        if not mesh_path.exists():
            raise FileNotFoundError(f"Mesh not found: {mesh_path}")
        print(f"Loading mesh: {mesh_path}")
        mesh = pv.read(str(mesh_path))
        plotter.add_mesh(mesh, color="white", opacity=0.25)

    plotter.add_text(
        f"Sample: {args.sample}\nGray=Pointcloud  Red=Pred  Green=GT  Blue=Snapped",
        position="upper_left",
        font_size=10,
    )
    plotter.show_grid()

    if args.offscreen:
        out_img = Path(args.screenshot) if args.screenshot else (root / "results" / "figures" / f"{args.sample}_overlay.png")
        out_img.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(out_img))
        print(f"Saved screenshot: {out_img}")
        plotter.close()
        return

    print("Opening VTK window... (terminal will wait until window is closed)")
    if args.screenshot:
        plotter.show(screenshot=args.screenshot)
        print(f"Saved screenshot: {args.screenshot}")
    else:
        plotter.show()


if __name__ == "__main__":
    main()
