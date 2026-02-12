"""
Evaluate hparam best PointNet++ model on test split and report per-landmark errors in mm.
Uses same data loading and split logic as hparam_search_pointnet2.py (RANDOM_SEED=42).
"""
import os
import sys
import numpy as np
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
UTILS_DIR = os.path.join(ROOT_DIR, "scripts", "utils")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
for p in (ROOT_DIR, UTILS_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample
from sklearn.model_selection import train_test_split

EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "pointnet2_regression_hparam_best.pth")

NUM_TARGET_POINTS = 9
OUTPUT_DIM = NUM_TARGET_POINTS * 3
MAX_POINTS = 8192
RANDOM_SEED = 42

LANDMARK_NAMES = [
    "Glabella", "Nasion", "Rhinion", "Nasal Tip",
    "Subnasale", "Alare (R)", "Alare (L)",
    "Zygion (R)", "Zygion (L)",
]


def farthest_point_sampling(points_np, n_samples, device):
    if device.type == 'cuda':
        points_t = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
        idx = furthest_point_sample(points_t, n_samples)
        return points_np[idx[0].cpu().numpy()]
    if points_np.shape[0] <= n_samples:
        return points_np
    choice = np.random.choice(points_np.shape[0], size=n_samples, replace=False)
    return points_np[choice]


def load_data(device):
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    feats, labels, scales = [], [], []

    for name in project_names:
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        if not os.path.exists(pc_path) or not os.path.exists(lm_path):
            continue

        pc = np.load(pc_path).astype(np.float32)
        if pc.shape[0] == 0:
            continue

        lms = np.load(lm_path).astype(np.float32).reshape(-1, 3)
        if lms.shape[0] < NUM_TARGET_POINTS:
            continue

        last9 = lms[-NUM_TARGET_POINTS:]

        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        label_centered = last9 - pc_centroid

        scale = np.std(pc_centered)
        if scale > 1e-6:
            pc_centered /= scale
            label_centered /= scale

        pc_sampled = farthest_point_sampling(pc_centered, MAX_POINTS, device)
        feats.append(pc_sampled.T)
        labels.append(label_centered.flatten())
        scales.append(scale)

    X = np.stack(feats, axis=0)
    Y = np.stack(labels, axis=0)
    S = np.array(scales, dtype=np.float32)
    return X, Y, S


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    X, Y, S = load_data(device)
    n_samples = len(X)
    n_test = max(1, int(n_samples * 0.1))
    X_temp, X_test, Y_temp, Y_test, S_temp, S_test = train_test_split(
        X, Y, S, test_size=n_test, random_state=RANDOM_SEED, shuffle=True
    )

    # Load model
    model = PointNet2RegMSG(output_dim=OUTPUT_DIM, normal_channel=False).to(device)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        X_t = torch.from_numpy(X_test).float().to(device).contiguous()
        Y_t = torch.from_numpy(Y_test).float().to(device)
        pred = model(X_t)

    pred_np = pred.cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
    tgt_np = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    l2_norm = np.linalg.norm(pred_np - tgt_np, axis=2)  # normalized

    # Convert to mm per sample using stored scales
    l2_mm = l2_norm * S_test.reshape(-1, 1)

    per_landmark_mm = l2_mm.mean(axis=0)
    print("\nPer-landmark mean error (mm) on test split:")
    for name, val in zip(LANDMARK_NAMES, per_landmark_mm):
        print(f"- {name}: {val:.4f} mm")

    print(f"\nOverall mean: {l2_mm.mean():.4f} mm")
    print(f"Overall median: {np.median(l2_mm):.4f} mm")


if __name__ == "__main__":
    main()
