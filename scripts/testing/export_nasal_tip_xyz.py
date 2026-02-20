"""
Export nasal tip predictions to .xyz files for visualization.
Outputs per test sample:
  - *_predicted.xyz     : Stage2 refined (in original mm coords)
  - *_predicted_snapped.xyz : snap-to-surface (nearest point in full cloud)
  - *_ground_truth.xyz  : GT landmark
  - *_coarse.xyz        : Stage1 coarse
  - *_meta.txt          : error summary

Uses models from rerun_baseline:
  Stage1: models/pointnet2_nasal_tip_stage1_final.pth
  Stage2: models/pointnet2_nasal_tip_stage2_refiner_best.pth
"""
import os, sys, json
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
OUT_DIR = os.path.join(ROOT_DIR, "results", "predicted_points_nasal_tip")
for p in (ROOT_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

# ── Config ────────────────────────────────────────────────────────────────────
MAX_POINTS        = 8192
PATCH_POINTS      = 512
NASAL_TIP_INDEX   = 3
PATCH_RADIUS      = 0.4133   # from rerun_baseline training log
RANDOM_SEED       = 12345

DROPOUT_S1  = 0.4;  SA1_S1 = [0.1,0.2,0.4];  SA2_S1 = [0.2,0.4,0.8]
DROPOUT_S2  = 0.3;  SA1_S2 = [0.05,0.1,0.2]; SA2_S2 = [0.1,0.2,0.4]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")

# ── Helpers ───────────────────────────────────────────────────────────────────
def fps(pts, n, seed=None):
    if device.type == "cuda" and pts.shape[0] >= n:
        try:
            t = torch.from_numpy(pts).float().unsqueeze(0).to(device)
            idx = furthest_point_sample(t, n)
            return pts[idx[0].cpu().numpy()]
        except Exception:
            pass
    # fallback: use fixed seed so results are reproducible
    _rng = np.random.RandomState(seed if seed is not None else 0)
    idx = _rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]

def crop_patch(pc, center, radius, n, rng):
    d = np.linalg.norm(pc - center, axis=1)
    inside = np.where(d < radius)[0]
    if inside.size == 0:
        inside = np.argsort(d)[:n]
    if inside.size < n:
        inside = np.concatenate([inside, rng.choice(inside, n - inside.size, replace=True)])
    else:
        inside = rng.choice(inside, n, replace=False)
    return pc[inside] - center

def snap(pred, pc_full):
    return pc_full[np.argmin(np.linalg.norm(pc_full - pred, axis=1))]

def save_xyz(path, points, header="X Y Z"):
    """Save Nx3 array as .xyz (header + rows)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pts = np.atleast_2d(points)
    with open(path, "w") as f:
        f.write(f"{pts.shape[0]}\n")
        for p in pts:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

# ── Load models ───────────────────────────────────────────────────────────────
m1 = PointNet2RegMSG(output_dim=3, normal_channel=False,
                     dropout=DROPOUT_S1, sa1_radii=SA1_S1, sa2_radii=SA2_S1).to(device)
m1.load_state_dict(torch.load(os.path.join(MODELS_DIR,"pointnet2_nasal_tip_stage1_final.pth"),
                               map_location=device, weights_only=False))
m1.eval()
print("[MODEL] Stage1: pointnet2_nasal_tip_stage1_final.pth")

m2 = PointNet2RegMSG(output_dim=3, normal_channel=False,
                     dropout=DROPOUT_S2, sa1_radii=SA1_S2, sa2_radii=SA2_S2).to(device)
m2.load_state_dict(torch.load(os.path.join(MODELS_DIR,"pointnet2_nasal_tip_stage2_refiner_best.pth"),
                               map_location=device, weights_only=False))
m2.eval()
print("[MODEL] Stage2: pointnet2_nasal_tip_stage2_refiner_best.pth")

# ── Load test split ───────────────────────────────────────────────────────────
split_path = os.path.join(ROOT_DIR, "results", "training_histories",
                          "nasal_tip_coarse_to_fine_test_split.json")
with open(split_path) as f:
    test_names = json.load(f)["test_names"]
print(f"[DATA] {len(test_names)} test samples")

# ── Run inference ─────────────────────────────────────────────────────────────
rng = np.random.RandomState(RANDOM_SEED)
os.makedirs(OUT_DIR, exist_ok=True)
summary = []

for name in test_names:
    pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
    lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
    if not os.path.exists(pc_path) or not os.path.exists(lm_path):
        print(f"[WARN] skip {name}"); continue

    # load raw data
    pc_raw  = np.load(pc_path).astype(np.float32)           # full dense cloud (original coords)
    lm_raw  = np.load(lm_path).astype(np.float32)
    if lm_raw.ndim == 1: lm_raw = lm_raw.reshape(-1, 3)
    gt_raw  = lm_raw[-9 + NASAL_TIP_INDEX]                  # original coords

    # normalize
    centroid = np.mean(pc_raw, axis=0)
    pc_c     = pc_raw - centroid
    scale    = np.std(pc_c); scale = scale if scale > 1e-6 else 1.0
    pc_norm  = pc_c / scale
    gt_norm  = (gt_raw - centroid) / scale

    # FPS sample for model input
    pc_s = fps(pc_norm, MAX_POINTS, seed=42)  # fixed seed for reproducibility
    pc_t = torch.from_numpy(pc_s.T[np.newaxis]).float().to(device)

    # Stage1
    with torch.no_grad():
        coarse_norm = m1(pc_t).cpu().numpy().reshape(3)

    # Stage2
    patch = crop_patch(pc_s, coarse_norm, PATCH_RADIUS, PATCH_POINTS, rng)
    pt    = torch.from_numpy(patch.T[np.newaxis]).float().to(device)
    with torch.no_grad():
        residual = m2(pt).cpu().numpy().reshape(3)
    refined_norm = coarse_norm + residual

    # Snap to full dense cloud
    snapped_norm = snap(refined_norm, pc_norm)

    # Back to original coords (mm)
    def to_orig(p_norm): return p_norm * scale + centroid

    coarse_orig  = to_orig(coarse_norm)
    refined_orig = to_orig(refined_norm)
    snapped_orig = to_orig(snapped_norm)
    gt_orig      = gt_raw

    # Errors
    e_coarse  = float(np.linalg.norm(coarse_orig  - gt_orig))
    e_refined = float(np.linalg.norm(refined_orig - gt_orig))
    e_snapped = float(np.linalg.norm(snapped_orig - gt_orig))
    snap_d    = float(np.linalg.norm(snapped_orig - refined_orig))

    # Save .xyz files (single point each)
    base = os.path.join(OUT_DIR, name)
    save_xyz(f"{base}_predicted.xyz",         refined_orig)
    save_xyz(f"{base}_predicted_snapped.xyz", snapped_orig)
    save_xyz(f"{base}_ground_truth.xyz",      gt_orig)
    save_xyz(f"{base}_coarse.xyz",            coarse_orig)

    # Meta
    with open(f"{base}_meta.txt", "w") as f:
        f.write(f"Sample:        {name}\n")
        f.write(f"Stage1 coarse: {e_coarse:.3f} mm\n")
        f.write(f"Stage2 refined:{e_refined:.3f} mm\n")
        f.write(f"Snapped:       {e_snapped:.3f} mm\n")
        f.write(f"Snap delta:    {snap_d:.3f} mm\n")
        f.write(f"Snap better:   {e_snapped < e_refined}\n")

    print(f"  {name[:32]:<32}  coarse={e_coarse:6.2f}  "
          f"refined={e_refined:6.2f}  snapped={e_snapped:6.2f}  "
          f"{'↑' if e_snapped < e_refined else '↓'}")
    summary.append(dict(name=name, coarse_mm=round(e_coarse,4),
                        refined_mm=round(e_refined,4), snapped_mm=round(e_snapped,4)))

print(f"\n[DONE] .xyz files saved to: {OUT_DIR}")
print(f"\nVisualize a sample with:")
print(f'  python scripts/visualization/view_predicted_points.py '
      f'--sample <NAME> --project-root . '
      f'--pred-dir results/predicted_points_nasal_tip')
