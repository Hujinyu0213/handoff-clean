"""
Evaluate 9-landmark coarse-to-fine pipeline on the held-out test set + snap-to-surface.

Models:
  Stage1: models/pointnet2_stage1_final.pth        (output_dim=27)
  Stage2: models/pointnet2_stage2_refiner_best.pth (output_dim=3, shared refiner)

Pipeline per sample:
  1. FPS-sample full cloud to 8192 pts (seed=42 fallback)
  2. Stage1 → coarse_norm  (9 × 3)
  3. Per-landmark patch crop (no jitter) → Stage2 → residual → refined_norm  (9 × 3)
  4. Snap each refined point to nearest point in FULL dense cloud
  5. Back-project all to mm

Outputs:
  results/9landmarks_snap_eval.json            per-sample per-landmark errors
  results/predicted_points_9landmarks/<name>/  .xyz files for each landmark
  results/viz_nasal_tip_9lm/<name>_<view>.png  VTK screenshots (optional --render)
"""
import os, sys, json, argparse
import numpy as np
import torch
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR  = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_ROOT  = os.path.join(ROOT_DIR, "data", "pointcloud")
OUT_JSON   = os.path.join(ROOT_DIR, "results", "9landmarks_snap_eval.json")
OUT_XYZ    = os.path.join(ROOT_DIR, "results", "predicted_points_9landmarks")

for p in (ROOT_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

# ── Config (must match training script) ───────────────────────────────────────
NUM_LM       = 9
OUTPUT_DIM   = NUM_LM * 3      # 27
MAX_POINTS   = 8192
PATCH_POINTS = 512
RANDOM_SEED  = 42
PATCH_RADIUS_BASE = 0.25       # PATCH_RADIUS in training script

# Hybrid radii (Adaptive p95 + grid-search insight, best result 4.95mm on 2026-02-17)
# Order: Glabella, Nasion, Rhinion, Nasal Tip, Subnasale, Alare R, Alare L, Zygion R, Zygion L
HYBRID_RADIUS = np.array([0.37, 0.33, 0.35, 0.55, 0.38, 0.37, 0.36, 0.57, 0.51])

DROPOUT_S1   = 0.4
SA1_S1       = [0.1, 0.2, 0.4]
SA2_S1       = [0.2, 0.4, 0.8]

DROPOUT_S2   = 0.3
SA1_S2       = [0.05, 0.1, 0.2]
SA2_S2       = [0.1,  0.2, 0.4]

LANDMARK_NAMES = [
    "Glabella", "Nasion", "Rhinion",
    "Nasal Tip", "Subnasale",
    "Alare R", "Alare L",
    "Zygion R", "Zygion L",
]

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
    _rng = np.random.RandomState(seed if seed is not None else 0)
    idx = _rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]


def crop_patch(pc_np, center, radius, n_points, rng=None):
    dists = np.linalg.norm(pc_np - center, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0:
        inside = np.argsort(dists)[:n_points]
    if inside.size < n_points:
        ri = (rng or np.random).choice(inside, n_points - inside.size, replace=True)
        inside = np.concatenate([inside, ri])
    else:
        inside = (rng or np.random).choice(inside, n_points, replace=False)
    return (pc_np[inside] - center).T.astype(np.float32)   # (3, n_points)


def snap(pred, pc_full):
    return pc_full[np.argmin(np.linalg.norm(pc_full - pred, axis=1))]


def save_xyz(path, pts):
    pts = np.atleast_2d(pts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{len(pts)}\n")
        for p in pts:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def load_sample_raw(name):
    pc  = np.load(os.path.join(DATA_ROOT, name, "pointcloud_full.npy")).astype(np.float32)
    lm  = np.load(os.path.join(DATA_ROOT, name, "nose_landmarks.npy")).astype(np.float32)
    if lm.ndim == 1:
        lm = lm.reshape(-1, 3)
    gt  = lm[-NUM_LM:]           # last 9 landmarks (same as training)
    return pc, gt


def normalize(pc, gt=None):
    centroid = pc.mean(axis=0)
    pc_c     = pc - centroid
    scale    = float(np.std(pc_c)); scale = scale if scale > 1e-6 else 1.0
    pc_n     = pc_c / scale
    if gt is not None:
        gt_n = (gt - centroid) / scale
        return pc_n, gt_n, centroid, scale
    return pc_n, centroid, scale


# ── Load models ───────────────────────────────────────────────────────────────
print("[MODEL] Loading Stage1 …")
m1 = PointNet2RegMSG(output_dim=OUTPUT_DIM, normal_channel=False,
                     dropout=DROPOUT_S1, sa1_radii=SA1_S1, sa2_radii=SA2_S1).to(device)
m1.load_state_dict(torch.load(os.path.join(MODELS_DIR, "pointnet2_stage1_final.pth"),
                               map_location=device, weights_only=False))
m1.eval()

print("[MODEL] Loading Stage2 …")
m2 = PointNet2RegMSG(output_dim=3, normal_channel=False,
                     dropout=DROPOUT_S2, sa1_radii=SA1_S2, sa2_radii=SA2_S2).to(device)
m2.load_state_dict(torch.load(os.path.join(MODELS_DIR, "pointnet2_stage2_refiner_best.pth"),
                               map_location=device, weights_only=False))
m2.eval()

# ── Compute per-landmark patch radius from Stage1 errors on training set ──────
# (mirrors train_stage2 auto-tuning: radius = max(0.25, p95_norm * 1.2))
print("[RADIUS] Computing per-landmark patch radius from training data …")
all_names = sorted([d for d in os.listdir(DATA_ROOT)
                    if os.path.isdir(os.path.join(DATA_ROOT, d))
                    and os.path.exists(os.path.join(DATA_ROOT, d, "pointcloud_full.npy"))
                    and os.path.exists(os.path.join(DATA_ROOT, d, "nose_landmarks.npy"))])
n_total = len(all_names)
n_test  = max(1, int(n_total * 0.1))
rng_split = np.random.RandomState(RANDOM_SEED)
test_idx  = rng_split.choice(n_total, size=n_test, replace=False)
train_idx = np.setdiff1d(np.arange(n_total), test_idx)
TEST_NAMES  = [all_names[i] for i in sorted(test_idx)]
TRAIN_NAMES = [all_names[i] for i in train_idx]

parser = argparse.ArgumentParser()
parser.add_argument("--radius-mode", choices=["hybrid", "adaptive"], default="hybrid",
                    help="hybrid=fixed best radii (default); adaptive=compute from training p95")
args = parser.parse_args()

if args.radius_mode == "hybrid":
    radius_use = HYBRID_RADIUS.copy()
    print(f"[RADIUS] Using HYBRID radii: {np.round(radius_use, 3).tolist()}")
else:
    # Run Stage1 on training samples to mimic adaptive auto-tuning
    train_coarse_errs = []
    for name in tqdm(TRAIN_NAMES, desc="Stage1 on train (adaptive)"):
        pc_raw, gt_raw = load_sample_raw(name)
        pc_n, gt_n, _, _ = normalize(pc_raw, gt_raw)
        pc_s = fps(pc_n, MAX_POINTS, seed=int(abs(hash(name)) % 10000))
        with torch.no_grad():
            coarse_n = m1(torch.from_numpy(pc_s.T[np.newaxis]).float().to(device)
                          ).cpu().numpy().reshape(NUM_LM, 3)
        train_coarse_errs.append(np.linalg.norm(coarse_n - gt_n, axis=1))

    train_errs_np = np.stack(train_coarse_errs, axis=0)
    p95_per_lm    = np.percentile(train_errs_np, 95, axis=0)
    radius_use    = np.maximum(PATCH_RADIUS_BASE, p95_per_lm * 1.2)
    print(f"[RADIUS] Adaptive p95 per-landmark: {np.round(p95_per_lm, 3).tolist()}")
    print(f"[RADIUS] radius per-landmark:       {np.round(radius_use, 3).tolist()}")

# ── Evaluate test set ─────────────────────────────────────────────────────────
print(f"\n[EVAL] Test set ({len(TEST_NAMES)} samples) …")
rng_patch = np.random.RandomState(12345)

per_sample_results = []
all_coarse_mm  = []
all_refined_mm = []
all_snapped_mm = []

for name in TEST_NAMES:
    pc_raw, gt_raw = load_sample_raw(name)
    pc_n, gt_n, centroid, scale = normalize(pc_raw, gt_raw)

    # FPS sample (deterministic seed per sample)
    pc_s = fps(pc_n, MAX_POINTS, seed=42)
    pc_t = torch.from_numpy(pc_s.T[np.newaxis]).float().to(device)

    # Stage1
    with torch.no_grad():
        coarse_n = m1(pc_t).cpu().numpy().reshape(NUM_LM, 3)

    # Stage2 — per-landmark patch
    refined_n = np.zeros_like(coarse_n)
    for j in range(NUM_LM):
        patch = crop_patch(pc_s, coarse_n[j], radius_use[j], PATCH_POINTS, rng=rng_patch)
        with torch.no_grad():
            res = m2(torch.from_numpy(patch[np.newaxis]).float().to(device)
                     ).cpu().numpy().reshape(3)
        refined_n[j] = coarse_n[j] + res

    # Snap to FULL dense cloud
    snapped_n = np.array([snap(refined_n[j], pc_n) for j in range(NUM_LM)])

    # Back to mm
    def to_mm(p_n): return p_n * scale + centroid
    coarse_mm  = to_mm(coarse_n)
    refined_mm = to_mm(refined_n)
    snapped_mm = to_mm(snapped_n)
    gt_mm      = gt_raw

    # Errors
    e_c = np.linalg.norm(coarse_mm  - gt_mm, axis=1)
    e_r = np.linalg.norm(refined_mm - gt_mm, axis=1)
    e_s = np.linalg.norm(snapped_mm - gt_mm, axis=1)

    all_coarse_mm.append(e_c)
    all_refined_mm.append(e_r)
    all_snapped_mm.append(e_s)

    # Print per-sample summary
    print(f"\n  {name}")
    print(f"  {'Landmark':<12}  {'Coarse':>7}  {'Refined':>7}  {'Snapped':>7}  {'Δsnap':>7}")
    for j, lm_name in enumerate(LANDMARK_NAMES):
        snap_delta = e_r[j] - e_s[j]
        arrow = "↑" if e_s[j] < e_r[j] else "↓"
        print(f"  {lm_name:<12}  {e_c[j]:7.2f}  {e_r[j]:7.2f}  {e_s[j]:7.2f}  "
              f"{snap_delta:+6.2f} {arrow}")
    print(f"  {'MEAN':<12}  {e_c.mean():7.2f}  {e_r.mean():7.2f}  {e_s.mean():7.2f}")

    # Save XYZ files
    sample_dir = os.path.join(OUT_XYZ, name)
    for j, lm_name in enumerate(LANDMARK_NAMES):
        tag = lm_name.replace(" ", "_")
        save_xyz(os.path.join(sample_dir, f"lm{j:02d}_{tag}_coarse.xyz"),   coarse_mm[j])
        save_xyz(os.path.join(sample_dir, f"lm{j:02d}_{tag}_refined.xyz"),  refined_mm[j])
        save_xyz(os.path.join(sample_dir, f"lm{j:02d}_{tag}_snapped.xyz"),  snapped_mm[j])
        save_xyz(os.path.join(sample_dir, f"lm{j:02d}_{tag}_gt.xyz"),       gt_mm[j])

    per_sample_results.append({
        "name":       name,
        "coarse_mm":  {LANDMARK_NAMES[j]: round(float(e_c[j]), 4) for j in range(NUM_LM)},
        "refined_mm": {LANDMARK_NAMES[j]: round(float(e_r[j]), 4) for j in range(NUM_LM)},
        "snapped_mm": {LANDMARK_NAMES[j]: round(float(e_s[j]), 4) for j in range(NUM_LM)},
        "mean_coarse_mm":  round(float(e_c.mean()), 4),
        "mean_refined_mm": round(float(e_r.mean()), 4),
        "mean_snapped_mm": round(float(e_s.mean()), 4),
    })

# ── Summary ───────────────────────────────────────────────────────────────────
all_c = np.stack(all_coarse_mm)   # (10, 9)
all_r = np.stack(all_refined_mm)
all_s = np.stack(all_snapped_mm)

print("\n" + "="*72)
print(f"{'':12}  {'Coarse':>8}  {'Refined':>8}  {'Snapped':>8}")
print("-"*72)
for j, lm in enumerate(LANDMARK_NAMES):
    print(f"  {lm:<12}  {all_c[:,j].mean():8.2f}  {all_r[:,j].mean():8.2f}  {all_s[:,j].mean():8.2f}")
print("-"*72)
print(f"  {'MEAN (all)':12}  {all_c.mean():8.2f}  {all_r.mean():8.2f}  {all_s.mean():8.2f}")
snap_better = int((all_s < all_r).sum())
total_lm_evals = all_r.size
print(f"\nSnap improved: {snap_better}/{total_lm_evals} landmark-sample pairs")

# ── Save JSON ─────────────────────────────────────────────────────────────────
output = {
    "summary": {
        "coarse_mean_mm":  round(float(all_c.mean()), 4),
        "refined_mean_mm": round(float(all_r.mean()), 4),
        "snapped_mean_mm": round(float(all_s.mean()), 4),
        "per_landmark_coarse":  {LANDMARK_NAMES[j]: round(float(all_c[:,j].mean()), 4) for j in range(NUM_LM)},
        "per_landmark_refined": {LANDMARK_NAMES[j]: round(float(all_r[:,j].mean()), 4) for j in range(NUM_LM)},
        "per_landmark_snapped": {LANDMARK_NAMES[j]: round(float(all_s[:,j].mean()), 4) for j in range(NUM_LM)},
        "snap_improved_pairs": snap_better,
        "total_pairs": total_lm_evals,
        "radius_per_landmark": {LANDMARK_NAMES[j]: round(float(radius_use[j]), 4) for j in range(NUM_LM)},
    },
    "per_sample": per_sample_results,
}
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2)
print(f"\n[SAVED] {OUT_JSON}")
print(f"[SAVED] XYZ files → {OUT_XYZ}")
