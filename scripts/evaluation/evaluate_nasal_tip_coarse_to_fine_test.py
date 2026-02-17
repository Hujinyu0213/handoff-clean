"""
Evaluate nasal tip coarse-to-fine models on test split and print per-sample errors (mm).
Recomputes Stage2 radius using the same logic as training (from Stage1 errors on train split).
"""
import os
import sys
import json
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
UTILS_DIR = os.path.join(ROOT_DIR, "scripts", "utils")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
for p in (ROOT_DIR, UTILS_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
STAGE1_PATH = os.path.join(ROOT_DIR, "models", "pointnet2_nasal_tip_stage1_final.pth")
STAGE2_PATH = os.path.join(ROOT_DIR, "models", "pointnet2_nasal_tip_stage2_refiner_best.pth")

NUM_TARGET_POINTS = 1
OUTPUT_DIM = 3
MAX_POINTS = 8192
PATCH_POINTS = 512
RANDOM_SEED = 42

PATCH_RADIUS = 0.25
CENTER_JITTER = 0.05

NASAL_TIP_INDEX = 3  # 0-based in last-9

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def farthest_point_sampling(points_np, n_samples):
    if device.type == "cuda":
        pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
        if points_np.shape[0] < n_samples:
            idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
            return points_np[idx]
        idx = furthest_point_sample(pts, n_samples)
        return points_np[idx[0].cpu().numpy()]
    if points_np.shape[0] < n_samples:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
        return points_np[idx]
    # Deterministic fallback: take first n_samples after sorting by distance to centroid
    centroid = np.mean(points_np, axis=0)
    dists = np.linalg.norm(points_np - centroid, axis=1)
    idx = np.argsort(dists)[:n_samples]
    return points_np[idx]


def load_data():
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    feats, labels, scales, names = [], [], [], []

    for name in project_names:
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        if not os.path.exists(pc_path) or not os.path.exists(lm_path):
            continue

        pc = np.load(pc_path).astype(np.float32)
        if pc.shape[0] == 0:
            continue

        lms = np.load(lm_path).astype(np.float32).reshape(-1, 3)
        if lms.shape[0] < 9:
            continue

        last9 = lms[-9:]
        nasal_tip = last9[NASAL_TIP_INDEX]

        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        label_centered = nasal_tip - pc_centroid

        scale_val = np.std(pc_centered)
        scale_val = 1.0 if scale_val < 1e-6 else scale_val
        pc_centered /= scale_val
        label_centered /= scale_val

        pc_sampled = farthest_point_sampling(pc_centered, MAX_POINTS)
        feats.append(pc_sampled.T)
        labels.append(label_centered.reshape(1, 3).flatten())
        scales.append(scale_val)
        names.append(name)

    X = np.stack(feats, axis=0)
    Y = np.stack(labels, axis=0)
    S = np.array(scales, dtype=np.float32)
    return X, Y, S, names


def predict_coarse(model_stage1, X_np, batch_size=12):
    model_stage1.eval()
    preds = []
    loader = torch.utils.data.DataLoader(torch.from_numpy(X_np).float(), batch_size=batch_size)
    with torch.no_grad():
        for pc in loader:
            coarse = model_stage1(pc.to(device)).cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
            preds.append(coarse)
    return np.concatenate(preds, axis=0)


def compute_error_stats(coarse, gt, scales):
    tgt = gt.reshape(-1, NUM_TARGET_POINTS, 3)
    err_norm = np.linalg.norm(coarse - tgt, axis=2)
    err_mm = err_norm * scales[:, None]
    pct = [50, 80, 90, 95]
    stats_norm = {f"p{p}": float(np.percentile(err_norm, p)) for p in pct}
    stats_mm = {f"p{p}": float(np.percentile(err_mm, p)) for p in pct}
    return stats_norm, stats_mm


def crop_patch(pc_np, center, radius, n_points=PATCH_POINTS):
    dists = np.linalg.norm(pc_np - center, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0:
        inside = np.argsort(dists)[:n_points]
    if inside.size < n_points:
        repeat_idx = np.random.choice(inside, n_points - inside.size, replace=True)
        inside = np.concatenate([inside, repeat_idx])
    else:
        # Deterministic: choose closest points within radius
        inside = inside[np.argsort(dists[inside])[:n_points]]
    patch = pc_np[inside] - center
    return patch.T


def refine_batch(model_stage1, model_stage2, X_batch_np, radius):
    model_stage1.eval()
    model_stage2.eval()
    with torch.no_grad():
        pc_t = torch.from_numpy(X_batch_np).float().to(device)
        coarse = model_stage1(pc_t).cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
    refined = []
    for i in range(X_batch_np.shape[0]):
        pc_np = X_batch_np[i].T
        coarse_i = coarse[i][0]
        patch = crop_patch(pc_np, coarse_i, radius=radius)
        patches_t = torch.from_numpy(patch[None, ...]).float().to(device)
        with torch.no_grad():
            res = model_stage2(patches_t).cpu().numpy().reshape(-1, 3)[0]
        refined_pt = coarse_i + res
        refined.append(refined_pt)
    return np.stack(refined, axis=0), coarse


def main():
    print(f"Device: {device}")
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(RANDOM_SEED)
    X, Y, S, names = load_data()

    n_samples = len(X)
    split_path = os.path.join(ROOT_DIR, "results", "training_histories", "nasal_tip_coarse_to_fine_test_split.json")
    if os.path.exists(split_path):
        with open(split_path, "r", encoding="utf-8") as f:
            split = json.load(f)
        test_idx = np.array(split["test_indices"], dtype=np.int64)
    else:
        n_test = max(1, int(n_samples * 0.1))
        rng = np.random.RandomState(RANDOM_SEED)
        test_idx = rng.choice(n_samples, size=n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n_samples), test_idx)

    X_train_full, Y_train_full, S_train_full = X[train_idx], Y[train_idx], S[train_idx]
    X_test, Y_test, S_test = X[test_idx], Y[test_idx], S[test_idx]
    names_test = [names[i] for i in test_idx]

    # Load models
    model_stage1 = PointNet2RegMSG(output_dim=OUTPUT_DIM, normal_channel=False).to(device)
    model_stage1.load_state_dict(torch.load(STAGE1_PATH, map_location=device))

    model_stage2 = PointNet2RegMSG(output_dim=3, normal_channel=False).to(device)
    model_stage2.load_state_dict(torch.load(STAGE2_PATH, map_location=device))

    # Recompute radius from Stage1 errors (train split)
    coarse_tr = predict_coarse(model_stage1, X_train_full)
    stats_norm, stats_mm = compute_error_stats(coarse_tr, Y_train_full, S_train_full)
    radius_use = max(PATCH_RADIUS, stats_norm["p95"] * 1.2)

    # Evaluate on test set
    refined, coarse = refine_batch(model_stage1, model_stage2, X_test, radius=radius_use)
    tgt = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    coarse_mm = np.linalg.norm(coarse.reshape(-1, 1, 3) - tgt, axis=2).flatten() * S_test
    refined_mm = np.linalg.norm(refined.reshape(-1, 1, 3) - tgt, axis=2).flatten() * S_test

    print("\nTest samples (nasal tip, mm):")
    for name, c, r in zip(names_test, coarse_mm, refined_mm):
        print(f"- {name}: coarse {c:.3f} mm, refined {r:.3f} mm")

    print(f"\nCoarse mean: {coarse_mm.mean():.4f} mm")
    print(f"Refined mean: {refined_mm.mean():.4f} mm")


if __name__ == "__main__":
    main()
