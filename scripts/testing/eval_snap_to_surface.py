"""
Snap-to-Surface Post-hoc Evaluation
=====================================
使用模型：
  Stage1: models/pointnet2_nasal_tip_stage1_final.pth
  Stage2: models/pointnet2_nasal_tip_stage2_refiner_best.pth
  (来自 rerun_baseline 训练，test refined_mean_mm=4.07mm)

流程：
  prediction = Stage2 refined_pt  (normalized space)
  snap_pt = argmin_i ||pc_full_i - prediction||  (最近邻)
  coarse_err   = ||stage1_pred - GT|| * scale_mm
  refined_err  = ||stage2_pred - GT|| * scale_mm
  snapped_err  = ||snap_pt     - GT|| * scale_mm
"""
import os
import sys
import json
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
for p in (ROOT_DIR, os.path.join(ROOT_DIR, "scripts", "utils"), MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

# ── Config (must match training script) ───────────────────────────────────────
MAX_POINTS       = 8192
PATCH_POINTS     = 512
NASAL_TIP_INDEX  = 3
RANDOM_SEED      = 42

# Stage1 hyperparams
DROPOUT_STAGE1   = 0.4
SA1_RADII_STAGE1 = [0.1, 0.2, 0.4]
SA2_RADII_STAGE1 = [0.2, 0.4, 0.8]

# Stage2 hyperparams
DROPOUT_STAGE2   = 0.3
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]

# Patch radius used during rerun_baseline Stage2 training
# (logged: "radius set to 0.4133 (normalized units)")
PATCH_RADIUS_STAGE2 = 0.4133

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


# ── Helpers ───────────────────────────────────────────────────────────────────
def fps(points_np, n_samples, seed=None):
    if device.type == "cuda" and points_np.shape[0] >= n_samples:
        pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
        try:
            idx = furthest_point_sample(pts, n_samples)
            return points_np[idx[0].cpu().numpy()]
        except Exception:
            pass
    # fallback: use fixed seed so results are reproducible
    _rng = np.random.RandomState(seed if seed is not None else 0)
    idx = _rng.choice(points_np.shape[0], n_samples, replace=points_np.shape[0] < n_samples)
    return points_np[idx]


def crop_patch(pc_np, center, radius, n_points, rng=None):
    dists = np.linalg.norm(pc_np - center, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0:
        inside = np.argsort(dists)[:n_points]
    if inside.size < n_points:
        extra = (rng or np.random).choice(inside, n_points - inside.size, replace=True)
        inside = np.concatenate([inside, extra])
    else:
        inside = (rng or np.random).choice(inside, n_points, replace=False)
    return pc_np[inside] - center


def snap_to_surface(pred_norm, pc_full_norm):
    """Return nearest point in pc_full_norm to pred_norm."""
    dists = np.linalg.norm(pc_full_norm - pred_norm, axis=1)
    return pc_full_norm[np.argmin(dists)]


# ── Load models ───────────────────────────────────────────────────────────────
stage1_path = os.path.join(MODELS_DIR, "pointnet2_nasal_tip_stage1_final.pth")
stage2_path = os.path.join(MODELS_DIR, "pointnet2_nasal_tip_stage2_refiner_best.pth")

print(f"[MODEL] Stage1: {stage1_path}")
print(f"[MODEL] Stage2: {stage2_path}")

model_s1 = PointNet2RegMSG(
    output_dim=3, normal_channel=False,
    dropout=DROPOUT_STAGE1,
    sa1_radii=SA1_RADII_STAGE1,
    sa2_radii=SA2_RADII_STAGE1,
).to(device)
model_s1.load_state_dict(torch.load(stage1_path, map_location=device, weights_only=False))
model_s1.eval()

model_s2 = PointNet2RegMSG(
    output_dim=3, normal_channel=False,
    dropout=DROPOUT_STAGE2,
    sa1_radii=SA1_RADII_STAGE2,
    sa2_radii=SA2_RADII_STAGE2,
).to(device)
model_s2.load_state_dict(torch.load(stage2_path, map_location=device, weights_only=False))
model_s2.eval()

# ── Load test split ───────────────────────────────────────────────────────────
split_path = os.path.join(ROOT_DIR, "results", "training_histories", "nasal_tip_coarse_to_fine_test_split.json")
with open(split_path, "r") as f:
    split_info = json.load(f)

test_names = split_info.get("test_names", [])
print(f"[DATA] Test samples ({len(test_names)}): {test_names}")

# ── Evaluate sample by sample ─────────────────────────────────────────────────
rng = np.random.RandomState(12345)

coarse_errors_mm  = []
refined_errors_mm = []
snapped_errors_mm = []
per_sample        = []

for name in test_names:
    pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
    lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")

    if not os.path.exists(pc_path) or not os.path.exists(lm_path):
        print(f"[WARN] Missing files for {name}, skipping.")
        continue

    # ── Original dense point cloud (used for snap) ─────────────────────────
    pc_full_raw = np.load(pc_path).astype(np.float32)
    all_landmarks = np.load(lm_path).astype(np.float32)
    if all_landmarks.ndim == 1:
        all_landmarks = all_landmarks.reshape(-1, 3)
    nasal_tip_raw = all_landmarks[-9 + NASAL_TIP_INDEX]

    # ── Normalize (same as training) ──────────────────────────────────────
    centroid = np.mean(pc_full_raw, axis=0)
    pc_centered = pc_full_raw - centroid
    gt_centered = nasal_tip_raw - centroid

    scale = np.std(pc_centered)
    if scale < 1e-6:
        scale = 1.0
    pc_norm      = pc_centered / scale   # full dense normalized cloud
    gt_norm      = gt_centered / scale

    # FPS-sampled cloud for model input
    pc_sampled   = fps(pc_norm, MAX_POINTS, seed=42)  # fixed seed for reproducibility
    pc_in        = torch.from_numpy(pc_sampled.T[np.newaxis]).float().to(device)

    # ── Stage1 ──────────────────────────────────────────────────────────────
    with torch.no_grad():
        coarse_norm = model_s1(pc_in).cpu().numpy().reshape(3)

    # ── Stage2 ──────────────────────────────────────────────────────────────
    patch = crop_patch(pc_sampled, coarse_norm, PATCH_RADIUS_STAGE2, PATCH_POINTS, rng=rng)
    patch_in = torch.from_numpy(patch.T[np.newaxis]).float().to(device)
    with torch.no_grad():
        residual = model_s2(patch_in).cpu().numpy().reshape(3)
    refined_norm = coarse_norm + residual

    # ── Snap to nearest point in FULL dense cloud ──────────────────────────
    snapped_norm = snap_to_surface(refined_norm, pc_norm)

    # ── Errors in mm ────────────────────────────────────────────────────────
    e_coarse  = float(np.linalg.norm(coarse_norm  - gt_norm) * scale)
    e_refined = float(np.linalg.norm(refined_norm - gt_norm) * scale)
    e_snapped = float(np.linalg.norm(snapped_norm - gt_norm) * scale)

    snap_delta_mm = float(np.linalg.norm(snapped_norm - refined_norm) * scale)

    coarse_errors_mm.append(e_coarse)
    refined_errors_mm.append(e_refined)
    snapped_errors_mm.append(e_snapped)

    per_sample.append({
        "name":             name,
        "coarse_mm":        round(e_coarse, 4),
        "refined_mm":       round(e_refined, 4),
        "snapped_mm":       round(e_snapped, 4),
        "snap_delta_mm":    round(snap_delta_mm, 4),
        "snap_improved":    e_snapped < e_refined,
    })

    print(f"  {name[:30]:<30}  coarse={e_coarse:6.2f}  refined={e_refined:6.2f}  "
          f"snapped={e_snapped:6.2f}  snap_delta={snap_delta_mm:.2f}  "
          f"{'↑better' if e_snapped < e_refined else '↓worse'}")

# ── Summary ───────────────────────────────────────────────────────────────────
n_improved = sum(1 for s in per_sample if s["snap_improved"])
print("\n" + "="*70)
print(f"{'Metric':<25} {'Mean':>8} {'Median':>8} {'Min':>8} {'Max':>8}")
print("-"*70)
for label, errs in [("Coarse (Stage1)", coarse_errors_mm),
                     ("Refined (Stage2)", refined_errors_mm),
                     ("Snapped to surface", snapped_errors_mm)]:
    a = np.array(errs)
    print(f"{label:<25} {np.mean(a):8.3f} {np.median(a):8.3f} {np.min(a):8.3f} {np.max(a):8.3f}")
print("-"*70)
print(f"Snap improved vs refined: {n_improved}/{len(per_sample)} samples")
imp_pct = (np.mean(coarse_errors_mm) - np.mean(snapped_errors_mm)) / (np.mean(coarse_errors_mm) + 1e-8) * 100
print(f"Snap total improvement vs coarse: {imp_pct:.1f}%")

# ── Save results ──────────────────────────────────────────────────────────────
result = {
    "models": {
        "stage1": stage1_path,
        "stage2": stage2_path,
    },
    "summary": {
        "coarse_mean_mm":  round(float(np.mean(coarse_errors_mm)), 4),
        "refined_mean_mm": round(float(np.mean(refined_errors_mm)), 4),
        "snapped_mean_mm": round(float(np.mean(snapped_errors_mm)), 4),
        "samples_snap_improved": n_improved,
        "total_samples": len(per_sample),
    },
    "per_sample": per_sample,
}

out_path = os.path.join(ROOT_DIR, "results", "nasal_tip_snap_to_surface_eval.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)
print(f"\n[SAVED] {out_path}")
