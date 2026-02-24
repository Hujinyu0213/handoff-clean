"""
Export heatmap nasal_tip predictions as XYZ files for VTK visualisation.

Reads the saved Stage-1 and HeatmapS2 models, runs inference on all 10 test
samples, and writes XYZ files to:
    results/predicted_points_nasal_tip_heatmap/<sample>/
        {sample}_coarse.xyz
        {sample}_predicted.xyz          ← soft-argmax refined
        {sample}_predicted_snapped.xyz  ← snap-nearest to raw full point cloud
        {sample}_ground_truth.xyz

Files match the naming convention expected by view_vtk_nasal_tip.py.

Usage:
    python scripts/testing/export_heatmap_xyz.py
    python scripts/testing/export_heatmap_xyz.py --samples F001_NE00WH_F3D_THIBAULT
"""
import argparse, json, os, sys, zlib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
OUT_ROOT    = os.path.join(ROOT_DIR, "results", "predicted_points_nasal_tip_heatmap")
for p in [ROOT_DIR, MODELS_DIR]:
    if p not in sys.path: sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

# Import heatmap model from training script
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts", "training"))
from train_heatmap_nasal_tip import PointNet2HeatmapS2, extract_patch

# ── Config (must match train_heatmap_nasal_tip.py) ────────────────────────────
LM_TAG        = "nasal_tip"
LM_INDEX      = 3
STAGE2_RADIUS = 0.50
PATCH_POINTS  = 512
MAX_POINTS    = 8192
RANDOM_SEED   = 42
SA1_RADII_S1  = [0.1, 0.2, 0.4]
SA2_RADII_S1  = [0.2, 0.4, 0.8]
DROPOUT_S1    = 0.4
SA1_RADII_S2  = [0.05, 0.1, 0.2]
DROPOUT_S2    = 0.3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


# ── Utils ─────────────────────────────────────────────────────────────────────
def fps(pts, n, seed=None):
    if device.type == "cuda" and pts.shape[0] >= n:
        try:
            t = torch.from_numpy(pts).float().unsqueeze(0).to(device)
            idx = furthest_point_sample(t, n)
            return pts[idx[0].cpu().numpy()]
        except Exception:
            pass
    rng = np.random.RandomState(seed if seed is not None else 0)
    idx = rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]


def stable_seed(name: str, base_seed: int = RANDOM_SEED) -> int:
    return (zlib.adler32(name.encode("utf-8")) + int(base_seed)) & 0xFFFFFFFF


def save_xyz(path, point, label="point"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {label}\n")
        f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")


def predict_s1(model, x_np):
    """x_np: (1, 3, N) or (3, N). Returns (3,) coarse pred in normalised space."""
    if x_np.ndim == 2:
        x_np = x_np[None]
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x_np).float().to(device)).cpu().numpy().reshape(3)


# ── Load models ───────────────────────────────────────────────────────────────
def load_models():
    s1_path = os.path.join(MODELS_DIR, f"pointnet2_{LM_TAG}_stage1_final.pth")
    s2_path = os.path.join(MODELS_DIR, f"pointnet2_{LM_TAG}_heatmap_stage2_best.pth")
    model_s1 = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                                sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
    model_s1.load_state_dict(torch.load(s1_path, map_location=device, weights_only=False))
    model_s1.eval()
    model_s2 = PointNet2HeatmapS2(dropout=DROPOUT_S2, sa1_radii=SA1_RADII_S2).to(device)
    model_s2.load_state_dict(torch.load(s2_path, map_location=device, weights_only=False))
    model_s2.eval()
    print(f"[OK] Stage1: {s1_path}")
    print(f"[OK] HeatmapS2: {s2_path}")
    return model_s1, model_s2


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="*", default=None,
                    help="Sample names to export (default: all 10 test samples)")
    args = ap.parse_args()

    # Load test split
    split_path = os.path.join(ROOT_DIR, "results", "training_histories",
                               f"{LM_TAG}_test_split.json")
    with open(split_path) as f:
        split = json.load(f)
    test_names = args.samples if args.samples else split["test_names"]
    print(f"Exporting {len(test_names)} samples: {test_names}\n")

    model_s1, model_s2 = load_models()
    os.makedirs(OUT_ROOT, exist_ok=True)

    results_summary = []

    for name in test_names:
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        if not (os.path.exists(pc_path) and os.path.exists(lm_path)):
            print(f"  [SKIP] {name} — data not found"); continue

        pc_raw = np.load(pc_path).astype(np.float32)
        lm     = np.load(lm_path).astype(np.float32)
        if lm.ndim == 1: lm = lm.reshape(-1, 3)
        if lm.shape[0] < 9: print(f"  [SKIP] {name} — <9 landmarks"); continue

        gt_raw = lm[-9:][LM_INDEX]   # (3,) in original mm space

        # Normalise (same as training)
        centroid = pc_raw.mean(0)
        pc_c     = pc_raw - centroid
        scale    = float(np.std(pc_c)); scale = scale if scale > 1e-6 else 1.0
        pc_c    /= scale
        gt_c     = (gt_raw - centroid) / scale
        pc_fps   = fps(pc_c, MAX_POINTS, seed=stable_seed(name, RANDOM_SEED))

        # Stage-1 coarse prediction (normalised)
        coarse_c = predict_s1(model_s1, pc_fps.T)

        # Stage-2 heatmap prediction
        patch_np, patch_pts_c = extract_patch(pc_fps, coarse_c, STAGE2_RADIUS)
        with torch.no_grad():
            pred_r, scores_t, _ = model_s2(
                torch.from_numpy(patch_np[None]).float().to(device))
        pred_res  = pred_r.cpu().numpy().reshape(3)
        refined_c = coarse_c + pred_res

        # Snap-nearest: closest point in raw full cloud (normalised space)
        snap_idx       = np.argmin(np.linalg.norm(pc_c - refined_c, axis=1))
        snapped_c      = pc_c[snap_idx]

        # De-normalise back to mm
        coarse_mm  = coarse_c  * scale + centroid
        refined_mm = refined_c * scale + centroid
        snapped_mm = snapped_c * scale + centroid
        gt_mm      = gt_raw

        # Errors
        e_c = float(np.linalg.norm(coarse_mm  - gt_mm))
        e_r = float(np.linalg.norm(refined_mm - gt_mm))
        e_s = float(np.linalg.norm(snapped_mm - gt_mm))

        print(f"  {name}  coarse={e_c:.2f}  heatmap={e_r:.2f}  snap={e_s:.2f}  mm")

        # Save XYZ files
        sample_dir = os.path.join(OUT_ROOT, name)
        save_xyz(os.path.join(sample_dir, f"{name}_coarse.xyz"),           coarse_mm,  "coarse")
        save_xyz(os.path.join(sample_dir, f"{name}_predicted.xyz"),        refined_mm, "heatmap_soft_argmax")
        save_xyz(os.path.join(sample_dir, f"{name}_predicted_snapped.xyz"),snapped_mm, "snap_nearest")
        save_xyz(os.path.join(sample_dir, f"{name}_ground_truth.xyz"),     gt_mm,      "gt")

        # Meta file for VTK legend
        with open(os.path.join(sample_dir, f"{name}_meta.txt"), "w") as f:
            f.write(f"coarse error:  {e_c:.3f} mm\n")
            f.write(f"refined (heatmap soft-argmax): {e_r:.3f} mm\n")
            f.write(f"Snapped (snap-nearest): {e_s:.3f} mm\n")

        results_summary.append({
            "name": name, "coarse_mm": round(e_c,3),
            "heatmap_mm": round(e_r,3), "snap_mm": round(e_s,3)
        })

    print(f"\n{'─'*55}")
    print(f"  {'Sample':<32}  coarse  heatmap  snap")
    print(f"  {'─'*50}")
    for r in results_summary:
        print(f"  {r['name']:<32}  {r['coarse_mm']:6.2f}  {r['heatmap_mm']:7.2f}  {r['snap_mm']:5.2f}")
    means = {k: round(float(np.mean([r[k] for r in results_summary])), 3)
             for k in ("coarse_mm", "heatmap_mm", "snap_mm")}
    print(f"  {'MEAN':32s}  {means['coarse_mm']:6.2f}  {means['heatmap_mm']:7.2f}  {means['snap_mm']:5.2f}")
    print(f"{'─'*55}")
    print(f"\n[OUTPUT] XYZ files → {OUT_ROOT}")
    print(f"\nTo visualise (nose close-up, front view):")
    first = results_summary[0]["name"] if results_summary else "F001_NE00WH_F3D_THIBAULT"
    print(f"  python scripts/visualization/view_vtk_nasal_tip.py \\")
    print(f"    --sample {first} \\")
    print(f"    --pred-dir {OUT_ROOT}/{first} \\")
    print(f"    --view nose_front --project-root .")


if __name__ == "__main__":
    main()
