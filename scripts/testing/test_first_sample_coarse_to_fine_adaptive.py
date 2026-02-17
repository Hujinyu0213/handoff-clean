import os
import sys
import argparse
import numpy as np
import torch


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(ROOT_DIR, "models")

# Keep import behavior consistent with training scripts
for p in (ROOT_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG

try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample
    HAS_FPS = True
except Exception:
    HAS_FPS = False


NUM_TARGET_POINTS = 9
MAX_POINTS = 8192
PATCH_POINTS = 512

# From 2026-02-17 adaptive run log (normalized radii)
DEFAULT_RADIUS = np.array([0.373, 0.328, 0.322, 0.413, 0.376, 0.373, 0.362, 0.567, 0.509], dtype=np.float32)
LANDMARK_NAMES = [
    "Glabella", "Nasion", "Rhinion", "Nasal Tip", "Subnasale",
    "Alare (R)", "Alare (L)", "Zygion (R)", "Zygion (L)"
]


def farthest_point_sampling(points_np, n_samples, device):
    if points_np.shape[0] <= n_samples:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
        return points_np[idx]

    if HAS_FPS and device.type == "cuda":
        pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
        try:
            idx = furthest_point_sample(pts, n_samples)
            return points_np[idx[0].cpu().numpy()]
        except Exception:
            pass

    idx = np.random.choice(points_np.shape[0], n_samples, replace=False)
    return points_np[idx]


def crop_patch(pc_np, center, radius, n_points=PATCH_POINTS):
    dists = np.linalg.norm(pc_np - center, axis=1)
    inside = np.where(dists < radius)[0]

    if inside.size == 0:
        inside = np.argsort(dists)[:n_points]

    if inside.size < n_points:
        extra = np.random.choice(inside, n_points - inside.size, replace=True)
        inside = np.concatenate([inside, extra])
    else:
        inside = np.random.choice(inside, n_points, replace=False)

    patch = pc_np[inside] - center
    return patch.T.astype(np.float32)


def load_first_valid_sample(data_root):
    sample_names = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])

    for name in sample_names:
        pc_path = os.path.join(data_root, name, "pointcloud_full.npy")
        lm_path = os.path.join(data_root, name, "nose_landmarks.npy")
        if not (os.path.exists(pc_path) and os.path.exists(lm_path)):
            continue

        pc = np.load(pc_path).astype(np.float32)
        if pc.shape[0] == 0:
            continue

        all_landmarks = np.load(lm_path).astype(np.float32)
        if all_landmarks.ndim == 1:
            all_landmarks = all_landmarks.reshape(-1, 3)

        label = all_landmarks[-NUM_TARGET_POINTS:, :]
        return name, pc, label

    raise RuntimeError(f"No valid sample found in: {data_root}")


def build_stage1_model(device, ckpt_path):
    model = PointNet2RegMSG(
        output_dim=NUM_TARGET_POINTS * 3,
        normal_channel=False,
        dropout=0.4,
        sa1_radii=[0.1, 0.2, 0.4],
        sa2_radii=[0.2, 0.4, 0.8],
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def build_stage2_model(device, ckpt_path):
    model = PointNet2RegMSG(
        output_dim=3,
        normal_channel=False,
        dropout=0.3,
        sa1_radii=[0.05, 0.1, 0.2],
        sa2_radii=[0.1, 0.2, 0.4],
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Test first sample with Coarse-to-Fine adaptive patch model")
    parser.add_argument("--data_root", type=str, default=os.path.join(ROOT_DIR, "data", "pointcloud"))
    parser.add_argument("--stage1", type=str, default=os.path.join(MODELS_DIR, "pointnet2_stage1_final.pth"))
    parser.add_argument("--stage2", type=str, default=os.path.join(MODELS_DIR, "pointnet2_stage2_refiner_best.pth"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.stage1):
        raise FileNotFoundError(f"Stage1 model not found: {args.stage1}")
    if not os.path.exists(args.stage2):
        raise FileNotFoundError(f"Stage2 model not found: {args.stage2}")

    sample_name, pc, gt_landmarks = load_first_valid_sample(args.data_root)

    # Same normalization as adaptive training script
    pc_centroid = np.mean(pc, axis=0)
    pc_centered = pc - pc_centroid
    gt_centered = gt_landmarks - pc_centroid
    scale_val = np.std(pc_centered)
    scale_val = 1.0 if scale_val < 1e-6 else scale_val
    pc_centered /= scale_val
    gt_centered /= scale_val

    pc_sampled = farthest_point_sampling(pc_centered, MAX_POINTS, device)
    x_np = pc_sampled.T[None, ...]  # (1,3,N)

    stage1 = build_stage1_model(device, args.stage1)
    stage2 = build_stage2_model(device, args.stage2)

    with torch.no_grad():
        coarse = stage1(torch.from_numpy(x_np).float().to(device)).cpu().numpy().reshape(NUM_TARGET_POINTS, 3)

    # Stage2 refinement
    patches = []
    pc_for_patch = x_np[0].T  # (N,3)
    for lm_idx in range(NUM_TARGET_POINTS):
        r = float(DEFAULT_RADIUS[lm_idx])
        patch = crop_patch(pc_for_patch, coarse[lm_idx], radius=r, n_points=PATCH_POINTS)
        patches.append(patch)

    patches_t = torch.from_numpy(np.stack(patches, axis=0)).float().to(device)
    with torch.no_grad():
        residual = stage2(patches_t).cpu().numpy().reshape(NUM_TARGET_POINTS, 3)
    refined = coarse + residual

    coarse_mm = np.linalg.norm(coarse - gt_centered, axis=1) * scale_val
    refined_mm = np.linalg.norm(refined - gt_centered, axis=1) * scale_val

    print("=" * 72)
    print("Coarse-to-Fine Adaptive Patch | First Valid Sample Test")
    print("=" * 72)
    print(f"Sample: {sample_name}")
    print(f"Data root: {args.data_root}")
    print(f"Scale (std): {scale_val:.6f}")
    print("-")

    header = f"{'Idx':<4} {'Landmark':<12} {'Coarse(mm)':>12} {'Refined(mm)':>13} {'Delta(%)':>10}"
    print(header)
    print("-" * len(header))

    for i in range(NUM_TARGET_POINTS):
        c = float(coarse_mm[i])
        r = float(refined_mm[i])
        delta = (1.0 - r / c) * 100.0 if c > 1e-8 else 0.0
        print(f"{i:<4} {LANDMARK_NAMES[i]:<12} {c:>12.4f} {r:>13.4f} {delta:>9.2f}%")

    mean_c = float(np.mean(coarse_mm))
    mean_r = float(np.mean(refined_mm))
    imp = (1.0 - mean_r / mean_c) * 100.0 if mean_c > 1e-8 else 0.0

    print("-" * len(header))
    print(f"{'MEAN':<17} {mean_c:>12.4f} {mean_r:>13.4f} {imp:>9.2f}%")
    print("=" * 72)


if __name__ == "__main__":
    main()
