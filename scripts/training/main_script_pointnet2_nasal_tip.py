"""
PointNet++ MSG nasal tip regression (single landmark)
- Uses data/real_pointcloud
- Uses nose_landmarks.npy
- Takes last 9 landmarks and selects nasal tip (index 3, 0-based)
"""
import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_CODE_DIR = os.path.join(ROOT_DIR, "models")
if MODELS_CODE_DIR not in sys.path:
    sys.path.insert(0, MODELS_CODE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

DATA_ROOT = os.path.join(ROOT_DIR, "data", "real_pointcloud")

# Landmark selection
LAST9_START = -9
NASAL_TIP_INDEX = 3  # 0-based in the last-9 list: 4th item

# Training config
BATCH_SIZE = 8
NUM_EPOCHS = 200
LR = 0.001
LR_STEP = 80
LR_GAMMA = 0.7
DROPOUT = 0.4
WEIGHT_DECAY = 0.0
POINTS_PER_SAMPLE = 8192
TRAIN_RATIO = 0.8

MODEL_BEST = os.path.join(ROOT_DIR, "models", "pointnet2_nasal_tip_best.pth")
HIST_PATH = os.path.join(ROOT_DIR, "results", "training_history_pointnet2_nasal_tip.json")

SA1_RADII = [0.1, 0.2, 0.4]
SA2_RADII = [0.2, 0.4, 0.8]


def farthest_point_sampling(points_np, n_samples):
    if device.type == "cuda":
        pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
        if points_np.shape[0] < n_samples:
            idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
            return points_np[idx]
        try:
            idx = furthest_point_sample(pts, n_samples)
            return points_np[idx[0].cpu().numpy()]
        except Exception as e:
            print(f"FPS CUDA Warning: {e}. Fallback to random.")
    if points_np.shape[0] < n_samples:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
        return points_np[idx]
    idx = np.random.choice(points_np.shape[0], n_samples, replace=False)
    return points_np[idx]


def load_data():
    projects = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
    feats, labels, scales = [], [], []

    for name in tqdm(projects, desc="load"):
        pc_path = os.path.join(DATA_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(DATA_ROOT, name, "nose_landmarks.npy")
        if not os.path.exists(pc_path) or not os.path.exists(lm_path):
            continue
        pc = np.load(pc_path).astype(np.float32)
        if pc.shape[0] == 0:
            continue
        lms = np.load(lm_path).astype(np.float32).reshape(-1, 3)
        if lms.shape[0] < 9:
            continue
        last9 = lms[LAST9_START:]
        nasal_tip = last9[NASAL_TIP_INDEX]

        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        label_centered = nasal_tip - pc_centroid

        scale_val = np.std(pc_centered)
        scale_val = 1.0 if scale_val < 1e-6 else scale_val
        pc_centered /= scale_val
        label_centered /= scale_val

        pc_sampled = farthest_point_sampling(pc_centered, POINTS_PER_SAMPLE)
        feats.append(pc_sampled.T)
        labels.append(label_centered)
        scales.append(scale_val)

    X = np.stack(feats, axis=0)
    Y = np.stack(labels, axis=0)
    Scales = np.array(scales, dtype=np.float32)
    return X, Y, Scales


def split_train_val(X, Y, Scales):
    n = len(X)
    n_train = max(1, int(n * TRAIN_RATIO))
    idx = np.random.permutation(n)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]
    return X[train_idx], Y[train_idx], Scales[train_idx], X[val_idx], Y[val_idx], Scales[val_idx]


def main():
    X, Y, Scales = load_data()
    X_tr, Y_tr, S_tr, X_val, Y_val, S_val = split_train_val(X, Y, Scales)

    model = PointNet2RegMSG(
        output_dim=3,
        normal_channel=False,
        dropout=DROPOUT,
        sa1_radii=SA1_RADII,
        sa2_radii=SA2_RADII,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_STEP, gamma=LR_GAMMA)

    train_ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(Y_tr).float())
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    X_val_t = torch.from_numpy(X_val).float().to(device)
    Y_val_t = torch.from_numpy(Y_val).float().to(device)

    best_l2 = float("inf")
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        loss_accum = 0.0
        for pc, lbl in train_loader:
            pc = pc.to(device)
            lbl = lbl.to(device)
            opt.zero_grad()
            pred = model(pc)
            loss = torch.nn.functional.smooth_l1_loss(pred, lbl)
            loss.backward()
            opt.step()
            loss_accum += loss.item()
        sched.step()

        if epoch % 20 == 0 or epoch == NUM_EPOCHS:
            model.eval()
            with torch.no_grad():
                pred = model(X_val_t).cpu().numpy()
            l2_norm = np.linalg.norm(pred - Y_val, axis=1)
            l2_mm = l2_norm * S_val
            val_l2 = float(np.mean(l2_mm))
            if val_l2 < best_l2:
                best_l2 = val_l2
                torch.save(model.state_dict(), MODEL_BEST)
            history.append({"epoch": epoch, "train_loss": loss_accum/len(train_loader), "val_l2_mm": val_l2, "best_l2_mm": best_l2})
            print(f"Epoch {epoch}: train {loss_accum/len(train_loader):.6f} val_l2_mm {val_l2:.4f} best {best_l2:.4f}")

    os.makedirs(os.path.dirname(HIST_PATH), exist_ok=True)
    with open(HIST_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"saved best model: {MODEL_BEST}")
    print(f"saved history: {HIST_PATH}")


if __name__ == "__main__":
    main()
