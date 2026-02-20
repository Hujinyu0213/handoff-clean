"""
Coarse-to-Fine PointNet++ Training (Single Nasal Tip, Surface-Constrained Stage2)

Stage 1:
- Global PointNet++ predicts nasal tip on full point cloud.

Stage 2 modes:
  Default: pred = p_surface + tanh(raw_offset) * delta_max * normal
    p_surface = softmax-weighted sum of patch points (on surface)
    normal_offset = scalar offset along weighted normal
    Loss: SmoothL1 + lambda_offset*|δ| + lambda_entropy*H(α)

  --pure-softmax: pred = softmax-weighted sum only (convex combination of patch pts)
    Guaranteed on-surface by construction. No normals needed for prediction.
    Loss: SmoothL1 + lambda_entropy*H(α)

Checkpoint selection: best model saved by validation mm error (not val loss).
delta_max warmup: linearly increases from 0 → DELTA_MAX over warmup_epochs.
"""
import os
import sys
import copy
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, Dataset
from sklearn.model_selection import KFold
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
UTILS_DIR = os.path.join(ROOT_DIR, "scripts", "utils")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
for p in (ROOT_DIR, UTILS_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample
try:
    from pointnet2_ops.pointnet2_modules import (
        PointnetSAModuleMSG as PointNetSetAbstractionMsg,
        PointnetSAModule as PointNetSetAbstraction,
    )
except ImportError:
    from pointnet2_utils import PointNetSetAbstractionMsg, PointNetSetAbstraction

EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")

NUM_TARGET_POINTS = 1
OUTPUT_DIM = 3
MAX_POINTS = 8192
PATCH_POINTS = 512
K_FOLDS = 5
RANDOM_SEED = 42

NASAL_TIP_INDEX = 3  # index in last-9 landmarks

# Stage 1 (global)
BATCH_SIZE_STAGE1 = 8
NUM_EPOCHS_STAGE1 = 200
LR_STAGE1 = 0.001
LR_DECAY_STEP_STAGE1 = 80
LR_DECAY_GAMMA_STAGE1 = 0.7
DROPOUT_STAGE1 = 0.4
SA1_RADII_STAGE1 = [0.1, 0.2, 0.4]
SA2_RADII_STAGE1 = [0.2, 0.4, 0.8]

# Stage 2 (surface-constrained local refiner)
BATCH_SIZE_STAGE2 = 32
NUM_EPOCHS_STAGE2 = 140
NUM_EPOCHS_STAGE2_FROZEN = 20
LR_STAGE2 = 0.001
LR_DECAY_STEP_STAGE2 = 60
LR_DECAY_GAMMA_STAGE2 = 0.7
DROPOUT_STAGE2 = 0.3
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]
PATCH_RADIUS = 0.25
CENTER_JITTER = 0.05

# Hybrid radius option (aligned with 9-landmark pipeline, nasal tip = L3)
USE_HYBRID_RADIUS = True
HYBRID_RADIUS_TIP = 0.55

# Surface constraint
DELTA_MAX = 0.05
LAMBDA_OFFSET = 0.05
LAMBDA_ENTROPY = 0.0002
PURE_SOFTMAX = False   # if True: pred = softmax-weighted sum only (no offset_head, no normal)

LOSS_TYPE = "smoothl1"
WEIGHT_DECAY = 0.0
ENABLE_DEDUPLICATION = False
DEDUP_EPSILON = 35.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


def clean_point_cloud(points, epsilon=1.0):
    if points.shape[0] == 0:
        return points
    quant = np.floor(points / epsilon).astype(np.int64)
    uniq, inv = np.unique(quant, axis=0, return_inverse=True)
    sums = np.zeros((uniq.shape[0], 3), dtype=np.float32)
    np.add.at(sums, inv, points)
    counts = np.bincount(inv).astype(np.float32)
    means = sums / counts[:, None]
    return means


def farthest_point_sampling(points_np, n_samples):
    if device.type == "cuda":
        pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
        if points_np.shape[0] < n_samples:
            idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
            return points_np[idx]
        try:
            idx = furthest_point_sample(pts, n_samples)
            return points_np[idx[0].cpu().numpy()]
        except Exception:
            pass
    if points_np.shape[0] < n_samples:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
        return points_np[idx]
    idx = np.random.choice(points_np.shape[0], n_samples, replace=False)
    return points_np[idx]


def augment_batch(batch_pc, batch_lbl):
    bsz, _, npts = batch_pc.shape

    theta = torch.rand(bsz, 1, 1, device=batch_pc.device) * (2 * np.pi / 12) - (np.pi / 12)
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    rot = torch.zeros(bsz, 3, 3, device=batch_pc.device)
    rot[:, 0, 0] = cos_t.flatten()
    rot[:, 0, 1] = -sin_t.flatten()
    rot[:, 1, 0] = sin_t.flatten()
    rot[:, 1, 1] = cos_t.flatten()
    rot[:, 2, 2] = 1.0

    pc_t = batch_pc.transpose(1, 2)
    pc_rot = torch.bmm(pc_t, rot)

    lbl = batch_lbl.view(bsz, NUM_TARGET_POINTS, 3)
    lbl_rot = torch.bmm(lbl, rot)

    scale = torch.rand(bsz, 1, 1, device=batch_pc.device) * 0.1 + 0.95
    pc_rot = pc_rot * scale
    lbl_rot = lbl_rot * scale

    shift = (torch.rand(bsz, 1, 3, device=batch_pc.device) * 0.04) - 0.02
    pc_rot = pc_rot + shift
    lbl_rot = lbl_rot + shift

    jitter = torch.randn(bsz, npts, 3, device=batch_pc.device) * 0.005
    pc_rot = pc_rot + jitter

    pc_out = pc_rot.transpose(1, 2)
    lbl_out = lbl_rot.view(bsz, -1)
    return pc_out, lbl_out


def compute_loss(pred, target):
    pred_pts = pred.view(-1, NUM_TARGET_POINTS, 3)
    tgt_pts = target.view(-1, NUM_TARGET_POINTS, 3)
    if LOSS_TYPE == "smoothl1":
        return F.smooth_l1_loss(pred_pts, tgt_pts)
    return F.mse_loss(pred_pts, tgt_pts)


def load_data():
    project_names = sorted([
        d for d in os.listdir(EXPORT_ROOT)
        if os.path.isdir(os.path.join(EXPORT_ROOT, d))
    ])

    feats, labels, scales, names, normals_list = [], [], [], [], []
    for name in tqdm(project_names, desc="[DATA] Loading"):
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        normals_path = os.path.join(EXPORT_ROOT, name, "pointcloud_normals.npy")

        if not os.path.exists(pc_path) or not os.path.exists(lm_path):
            continue

        pc = np.load(pc_path).astype(np.float32)
        if pc.shape[0] == 0:
            continue

        if ENABLE_DEDUPLICATION:
            pc = clean_point_cloud(pc, epsilon=DEDUP_EPSILON)

        all_landmarks = np.load(lm_path).astype(np.float32)
        if all_landmarks.ndim == 1:
            all_landmarks = all_landmarks.reshape(-1, 3)
        if all_landmarks.shape[0] < 9:
            continue

        last9 = all_landmarks[-9:, :]
        nasal_tip = last9[NASAL_TIP_INDEX]

        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        label_centered = nasal_tip - pc_centroid

        scale_val = np.std(pc_centered)
        scale_val = 1.0 if scale_val < 1e-6 else scale_val
        pc_centered /= scale_val
        label_centered /= scale_val

        pc_sampled = farthest_point_sampling(pc_centered, MAX_POINTS)

        normals_norm = None
        if os.path.exists(normals_path):
            normals_full = np.load(normals_path).astype(np.float32)
            if normals_full.shape[0] == pc.shape[0]:
                dists = np.sum((pc_centered[:, np.newaxis, :] - pc_sampled[np.newaxis, :, :]) ** 2, axis=2)
                nearest_idx = np.argmin(dists, axis=0)
                normals_norm = normals_full[nearest_idx]

        feats.append(pc_sampled.T)
        labels.append(label_centered.reshape(1, 3).flatten())
        scales.append(scale_val)
        names.append(name)
        normals_list.append(normals_norm)

    x_data = np.stack(feats, axis=0)
    y_data = np.stack(labels, axis=0)
    scales_data = np.array(scales, dtype=np.float32)
    n_normals = sum(1 for n in normals_list if n is not None)
    print(f"[DATA] Loaded {len(x_data)} samples, normals available: {n_normals}")
    return x_data, y_data, scales_data, names, normals_list


def predict_coarse(model_stage1, x_np, batch_size=12):
    model_stage1.eval()
    preds = []
    loader = DataLoader(torch.from_numpy(x_np).float(), batch_size=batch_size)
    with torch.no_grad():
        for pc in loader:
            coarse = model_stage1(pc.to(device)).cpu().numpy().reshape(-1, 1, 3)
            preds.append(coarse)
    return np.concatenate(preds, axis=0)


def compute_error_stats(coarse, gt, scales):
    tgt = gt.reshape(-1, 1, 3)
    err_norm = np.linalg.norm(coarse - tgt, axis=2)
    err_mm = err_norm * scales[:, None]
    pct = [50, 80, 90, 95]
    stats_norm = {f"p{p}": float(np.percentile(err_norm, p)) for p in pct}
    stats_mm = {f"p{p}": float(np.percentile(err_mm, p)) for p in pct}
    return stats_norm, stats_mm


def softmax_np(x):
    x_shift = x - np.max(x)
    ex = np.exp(x_shift)
    return ex / (np.sum(ex) + 1e-8)


def sample_patch_indices(distances, radius, n_points, rng=None):
    inside = np.where(distances < radius)[0]
    if inside.size == 0:
        inside = np.argsort(distances)[:n_points]
    if inside.size < n_points:
        if rng is None:
            repeat_idx = np.random.choice(inside, n_points - inside.size, replace=True)
        else:
            repeat_idx = rng.choice(inside, n_points - inside.size, replace=True)
        inside = np.concatenate([inside, repeat_idx])
    else:
        if rng is None:
            inside = np.random.choice(inside, n_points, replace=False)
        else:
            inside = rng.choice(inside, n_points, replace=False)
    return inside


class Stage2PatchDatasetSurfaceTip(Dataset):
    def __init__(
        self,
        x_data,
        y_data,
        coarse_preds,
        patch_normals,
        mode="train",
        radius=PATCH_RADIUS,
        jitter_std=CENTER_JITTER,
        n_points=PATCH_POINTS,
        mix_prob=0.5,
    ):
        self.x_data = x_data
        self.y_data = y_data
        self.coarse = coarse_preds
        self.patch_normals = patch_normals
        self.mode = mode
        self.radius = radius
        self.jitter_std = jitter_std
        self.n_points = n_points
        self.mix_prob = mix_prob

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        pc = self.x_data[idx].T
        gt = self.y_data[idx].reshape(1, 3)[0]
        coarse = self.coarse[idx, 0]

        use_gt = False
        if self.mode == "train":
            use_gt = np.random.rand() < self.mix_prob
        center_base = gt if use_gt else coarse
        jitter = np.random.normal(scale=self.jitter_std, size=3) if (self.mode == "train" and self.jitter_std > 0) else 0.0
        center = center_base + jitter

        dists = np.linalg.norm(pc - center, axis=1)
        inside = sample_patch_indices(dists, self.radius, self.n_points)

        patch = pc[inside] - center

        normals_all = self.patch_normals[idx]
        if normals_all is not None:
            patch_normals = normals_all[inside]
        else:
            patch_normals = patch.copy()
            norm = np.linalg.norm(patch_normals, axis=1, keepdims=True) + 1e-8
            patch_normals = patch_normals / norm

        residual = gt - center

        return (
            patch.T.astype(np.float32),
            patch_normals.astype(np.float32),
            residual.astype(np.float32),
        )


class PointNet2SurfaceRefiner(nn.Module):
    def __init__(
        self,
        patch_points=PATCH_POINTS,
        dropout=DROPOUT_STAGE2,
        sa1_radii=None,
        sa2_radii=None,
        pure_softmax=False,
    ):
        super().__init__()
        self.patch_points = patch_points
        self.pure_softmax = pure_softmax

        sa1_radii = sa1_radii or SA1_RADII_STAGE2
        sa2_radii = sa2_radii or SA2_RADII_STAGE2
        sa1_nsamples = [16, 32, 128]
        sa2_nsamples = [32, 64, 128]

        self.sa1 = PointNetSetAbstractionMsg(
            npoint=512,
            radii=sa1_radii,
            nsamples=sa1_nsamples,
            mlps=[[0, 32, 32, 64], [0, 64, 64, 128], [0, 64, 96, 128]],
            use_xyz=True,
        )
        self.sa2 = PointNetSetAbstractionMsg(
            npoint=128,
            radii=sa2_radii,
            nsamples=sa2_nsamples,
            mlps=[[320, 64, 64, 128], [320, 128, 128, 256], [320, 128, 128, 256]],
            use_xyz=True,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            mlp=[640, 256, 512, 1024],
            use_xyz=True,
        )

        self.fc_shared1 = nn.Linear(1024, 512)
        self.bn_shared1 = nn.BatchNorm1d(512)
        self.drop_shared1 = nn.Dropout(dropout)
        self.fc_shared2 = nn.Linear(512, 256)
        self.bn_shared2 = nn.BatchNorm1d(256)
        self.drop_shared2 = nn.Dropout(dropout)

        self.weight_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, patch_points),
        )
        if not pure_softmax:
            self.offset_head = nn.Sequential(
                nn.Linear(256, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 1),
            )

    def forward(self, xyz):
        bsz, _, _ = xyz.shape
        xyz = xyz.contiguous()

        l1_xyz, l1_points = self.sa1(xyz.transpose(1, 2).contiguous(), None)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        _, l3_points = self.sa3(l2_xyz, l2_points)

        x_feat = l3_points.view(bsz, 1024)
        x_feat = self.drop_shared1(F.relu(self.bn_shared1(self.fc_shared1(x_feat))))
        x_feat = self.drop_shared2(F.relu(self.bn_shared2(self.fc_shared2(x_feat))))

        weights = self.weight_head(x_feat)
        if self.pure_softmax:
            return weights, None
        delta_n = self.offset_head(x_feat)
        return weights, delta_n


def compute_surface_constrained_loss(
    patch_pts,
    patch_normals,
    weights,
    delta_n_raw,          # None when pure_softmax=True
    gt_residual,
    lambda_offset=LAMBDA_OFFSET,
    lambda_entropy=LAMBDA_ENTROPY,
    delta_max=DELTA_MAX,
    pure_softmax=False,
):
    alpha = F.softmax(weights, dim=1)
    # surf_pts: convex combination of patch points -> guaranteed on-surface
    surf_pts = torch.einsum("bk,bik->bi", alpha, patch_pts)

    if pure_softmax or delta_n_raw is None:
        pred_pts = surf_pts
        loss_coord = F.smooth_l1_loss(pred_pts, gt_residual)
        loss_offset = torch.tensor(0.0, device=pred_pts.device)
    else:
        weighted_normals = torch.einsum("bk,bki->bi", alpha, patch_normals)
        normals = F.normalize(weighted_normals, p=2, dim=1)
        delta_n = delta_max * torch.tanh(delta_n_raw)
        pred_pts = surf_pts + delta_n * normals
        loss_coord = F.smooth_l1_loss(pred_pts, gt_residual)
        loss_offset = torch.abs(delta_n).mean()

    entropy = -torch.sum(alpha * torch.log(alpha + 1e-8), dim=1).mean()
    loss_total = loss_coord + lambda_offset * loss_offset + lambda_entropy * entropy

    return loss_total, {
        "loss_coord": float(loss_coord.item()),
        "loss_offset": float(loss_offset.item()),
        "loss_entropy": float(entropy.item()),
    }


def train_stage1_kfold(x_data, y_data, scales):
    n_samples = len(x_data)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n_samples), test_idx)
    x_train_full, y_train_full, scales_train_full = x_data[train_idx], y_data[train_idx], scales[train_idx]
    x_test, y_test, scales_test = x_data[test_idx], y_data[test_idx], scales[test_idx]

    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    best_overall_l2 = float("inf")
    best_state = None

    for fold, (tr_idx, val_idx) in enumerate(kf.split(x_train_full), start=1):
        print(f"[STAGE1] Fold {fold}/{K_FOLDS}")
        x_tr, x_val = x_train_full[tr_idx], x_train_full[val_idx]
        y_tr, y_val = y_train_full[tr_idx], y_train_full[val_idx]
        scales_val = scales_train_full[val_idx]

        model = PointNet2RegMSG(
            output_dim=OUTPUT_DIM,
            normal_channel=False,
            dropout=DROPOUT_STAGE1,
            sa1_radii=SA1_RADII_STAGE1,
            sa2_radii=SA2_RADII_STAGE1,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR_STAGE1, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_DECAY_STEP_STAGE1, gamma=LR_DECAY_GAMMA_STAGE1)

        tr_ds = TensorDataset(torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).float())
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE_STAGE1, shuffle=True)
        x_val_t = torch.from_numpy(x_val).float().to(device)
        y_val_t = torch.from_numpy(y_val).float().to(device)

        best_fold_l2 = float("inf")
        best_fold_state = None

        for epoch in range(1, NUM_EPOCHS_STAGE1 + 1):
            model.train()
            loss_accum = 0.0
            for pc, lbl in tr_loader:
                pc_aug, lbl_aug = augment_batch(pc, lbl)
                pc_aug = pc_aug.to(device)
                lbl_aug = lbl_aug.to(device)
                opt.zero_grad()
                pred = model(pc_aug)
                loss = compute_loss(pred, lbl_aug)
                loss.backward()
                opt.step()
                loss_accum += loss.item()
            sched.step()

            if epoch % 20 == 0 or epoch == NUM_EPOCHS_STAGE1:
                model.eval()
                with torch.no_grad():
                    val_pred = model(x_val_t)
                    val_loss = compute_loss(val_pred, y_val_t).item()
                    val_np = val_pred.cpu().numpy().reshape(-1, 1, 3)
                    y_val_np = y_val_t.cpu().numpy().reshape(-1, 1, 3)
                    l2_norm = np.linalg.norm(val_np - y_val_np, axis=2)
                    l2_mm = l2_norm * scales_val[:, None]
                    val_l2 = np.mean(l2_mm)
                print(f"  Epoch {epoch:3d}: train={loss_accum/len(tr_loader):.6f} val={val_loss:.6f} l2_mm={val_l2:.4f} best={best_fold_l2:.4f}")
                if val_l2 < best_fold_l2:
                    best_fold_l2 = val_l2
                    best_fold_state = copy.deepcopy(model.state_dict())

        torch.save(best_fold_state, os.path.join(MODELS_DIR, f"pointnet2_nasal_tip_surface_stage1_fold{fold}_best.pth"))
        if best_fold_l2 < best_overall_l2:
            best_overall_l2 = best_fold_l2
            best_state = copy.deepcopy(best_fold_state)

    model_final = PointNet2RegMSG(
        output_dim=OUTPUT_DIM,
        normal_channel=False,
        dropout=DROPOUT_STAGE1,
        sa1_radii=SA1_RADII_STAGE1,
        sa2_radii=SA2_RADII_STAGE1,
    ).to(device)
    if best_state is not None:
        model_final.load_state_dict(best_state)

    opt = torch.optim.Adam(model_final.parameters(), lr=LR_STAGE1, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_DECAY_STEP_STAGE1, gamma=LR_DECAY_GAMMA_STAGE1)
    tr_full_ds = TensorDataset(torch.from_numpy(x_train_full).float(), torch.from_numpy(y_train_full).float())
    tr_full_loader = DataLoader(tr_full_ds, batch_size=BATCH_SIZE_STAGE1, shuffle=True)

    print(f"[STAGE1] Retraining on full set ({len(x_train_full)} samples)")
    for epoch in range(1, NUM_EPOCHS_STAGE1 + 1):
        model_final.train()
        loss_accum = 0.0
        for pc, lbl in tr_full_loader:
            pc_aug, lbl_aug = augment_batch(pc, lbl)
            pc_aug = pc_aug.to(device)
            lbl_aug = lbl_aug.to(device)
            opt.zero_grad()
            pred = model_final(pc_aug)
            loss = compute_loss(pred, lbl_aug)
            loss.backward()
            opt.step()
            loss_accum += loss.item()
        sched.step()
        if epoch % 30 == 0 or epoch == NUM_EPOCHS_STAGE1:
            print(f"  Epoch {epoch:3d}: loss={loss_accum/len(tr_full_loader):.6f}")

    stage1_path = os.path.join(MODELS_DIR, "pointnet2_nasal_tip_surface_stage1_final.pth")
    torch.save(model_final.state_dict(), stage1_path)
    print(f"[STAGE1] Saved: {stage1_path}")

    return model_final, (x_train_full, y_train_full, scales_train_full), (x_test, y_test, scales_test), test_idx


def build_fixed_split(x_data, y_data, scales, names, normals_list):
    n_samples = len(x_data)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n_samples), test_idx)

    x_train_full = x_data[train_idx]
    y_train_full = y_data[train_idx]
    scales_train_full = scales[train_idx]

    x_test = x_data[test_idx]
    y_test = y_data[test_idx]
    scales_test = scales[test_idx]

    test_names = [names[i] for i in test_idx]
    normals_train = [normals_list[i] for i in train_idx]
    normals_test = [normals_list[i] for i in test_idx]

    return (
        (x_train_full, y_train_full, scales_train_full),
        (x_test, y_test, scales_test),
        test_names,
        normals_train,
        normals_test,
    )


def load_stage1_model(stage1_path):
    model_stage1 = PointNet2RegMSG(
        output_dim=OUTPUT_DIM,
        normal_channel=False,
        dropout=DROPOUT_STAGE1,
        sa1_radii=SA1_RADII_STAGE1,
        sa2_radii=SA2_RADII_STAGE1,
    ).to(device)
    model_stage1.load_state_dict(torch.load(stage1_path, map_location=device))
    model_stage1.eval()
    return model_stage1


def train_stage2_surface(model_stage1, x_train_full, y_train_full, scales_train_full, normals_train, run_cfg):
    cfg = {
        "num_epochs_stage2": NUM_EPOCHS_STAGE2,
        "num_epochs_stage2_frozen": NUM_EPOCHS_STAGE2_FROZEN,  # repurposed as warmup_epochs
        "lambda_offset": LAMBDA_OFFSET,
        "lambda_entropy": LAMBDA_ENTROPY,
        "jitter_mode": "p80",
        "jitter_cap": None,
        "use_hybrid_radius": USE_HYBRID_RADIUS,
        "radius_override": None,
        "pure_softmax": PURE_SOFTMAX,
        "stage2_model_path": os.path.join(MODELS_DIR, "pointnet2_nasal_tip_surface_stage2_best.pth"),
    }
    cfg.update(run_cfg)

    n_samples = len(x_train_full)
    n_val = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    val_idx = rng.choice(n_samples, size=n_val, replace=False)
    train_idx = np.setdiff1d(np.arange(n_samples), val_idx)

    x_tr, y_tr, scales_tr = x_train_full[train_idx], y_train_full[train_idx], scales_train_full[train_idx]
    x_val, y_val, scales_val = x_train_full[val_idx], y_train_full[val_idx], scales_train_full[val_idx]
    normals_tr = [normals_train[i] for i in train_idx]
    normals_val = [normals_train[i] for i in val_idx]

    coarse_tr = predict_coarse(model_stage1, x_tr)
    coarse_val = predict_coarse(model_stage1, x_val)

    stats_norm, stats_mm = compute_error_stats(coarse_tr, y_tr, scales_tr)
    jitter_source = stats_norm["p50"] if cfg["jitter_mode"] == "p50" else stats_norm["p80"]
    jitter_std = max(CENTER_JITTER, jitter_source)
    if cfg["jitter_cap"] is not None:
        jitter_std = min(jitter_std, float(cfg["jitter_cap"]))

    radius_adaptive = max(PATCH_RADIUS, stats_norm["p95"] * 1.2)
    if cfg["use_hybrid_radius"]:
        radius_use = HYBRID_RADIUS_TIP
        print(f"[STAGE2] Radius mode: HYBRID (fixed)")
        print(f"[STAGE2] Adaptive radius reference (norm): {radius_adaptive:.4f}")
    else:
        radius_use = radius_adaptive
        print(f"[STAGE2] Radius mode: ADAPTIVE (p95*1.2)")

    if cfg["radius_override"] is not None:
        radius_use = float(cfg["radius_override"])
        print(f"[STAGE2] Radius override applied: {radius_use:.4f}")

    print(f"[STAGE2] Stage1 error stats norm: {stats_norm}")
    print(f"[STAGE2] Stage1 error stats mm: {stats_mm}")
    print(f"[STAGE2] jitter_std={jitter_std:.4f}, radius={radius_use:.4f}")
    print(f"[STAGE2] lambda_offset={cfg['lambda_offset']}, lambda_entropy={cfg['lambda_entropy']}")
    print(f"[STAGE2] pure_softmax={cfg.get('pure_softmax', False)}")

    tr_ds = Stage2PatchDatasetSurfaceTip(
        x_tr,
        y_tr,
        coarse_preds=coarse_tr,
        patch_normals=normals_tr,
        mode="train",
        radius=radius_use,
        jitter_std=jitter_std,
        n_points=PATCH_POINTS,
        mix_prob=0.5,
    )
    val_ds = Stage2PatchDatasetSurfaceTip(
        x_val,
        y_val,
        coarse_preds=coarse_val,
        patch_normals=normals_val,
        mode="val",
        radius=radius_use,
        jitter_std=jitter_std,
        n_points=PATCH_POINTS,
        mix_prob=0.0,
    )
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE_STAGE2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE_STAGE2, shuffle=False)

    model_refiner = PointNet2SurfaceRefiner(
        patch_points=PATCH_POINTS,
        dropout=DROPOUT_STAGE2,
        sa1_radii=SA1_RADII_STAGE2,
        sa2_radii=SA2_RADII_STAGE2,
        pure_softmax=cfg.get("pure_softmax", False),
    ).to(device)

    opt = torch.optim.Adam(model_refiner.parameters(), lr=LR_STAGE2, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_DECAY_STEP_STAGE2, gamma=LR_DECAY_GAMMA_STAGE2)

    best_val_mm = float("inf")
    best_state = None
    use_pure_softmax = cfg.get("pure_softmax", False)
    warmup_epochs = cfg["num_epochs_stage2_frozen"]  # repurposed as warmup length
    if use_pure_softmax:
        warmup_epochs = 0  # no warmup needed in pure-softmax mode
    print(f"[STAGE2] delta_max warmup over {warmup_epochs} epochs -> {DELTA_MAX}")

    # --- Quick val-mm helper (no model_stage1 needed: uses coarse_val as center) ---
    def _quick_val_mm(model):
        model.eval()
        errs_mm = []
        rng_val = np.random.RandomState(12345)
        with torch.no_grad():
            for i in range(len(x_val)):
                pc_norm = x_val[i].T
                coarse_pt = coarse_val[i, 0]
                dists_v = np.linalg.norm(pc_norm - coarse_pt, axis=1)
                inside_v = sample_patch_indices(dists_v, radius_use, PATCH_POINTS, rng=rng_val)
                patch_v = pc_norm[inside_v] - coarse_pt
                patch_t = torch.from_numpy(patch_v.T[np.newaxis].astype(np.float32)).to(device)

                normals_all_v = normals_val[i]
                if normals_all_v is not None:
                    pn_v = normals_all_v[inside_v]
                else:
                    pn_v = patch_v / (np.linalg.norm(patch_v, axis=1, keepdims=True) + 1e-8)

                w_t, dn_t = model(patch_t)
                w_np = w_t[0].cpu().numpy()
                alpha_v = softmax_np(w_np)
                surf_v = (alpha_v[:, None] * patch_v).sum(axis=0)

                if use_pure_softmax or dn_t is None:
                    refined_res = surf_v
                else:
                    dn_raw = float(dn_t[0, 0].cpu().numpy())
                    nm_v = (alpha_v[:, None] * pn_v).sum(axis=0)
                    nm_v = nm_v / (np.linalg.norm(nm_v) + 1e-8)
                    refined_res = surf_v + np.tanh(dn_raw) * DELTA_MAX * nm_v

                refined_pt = coarse_pt + refined_res
                gt_pt = y_val[i].reshape(1, 3)[0]
                errs_mm.append(float(np.linalg.norm(refined_pt - gt_pt) * scales_val[i]))
        return float(np.mean(errs_mm))

    for epoch in range(1, cfg["num_epochs_stage2"] + 1):
        # delta_max linear warmup: 0 -> DELTA_MAX over warmup_epochs
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            delta_max_epoch = DELTA_MAX * (epoch / warmup_epochs)
            phase = f"Warmup(δ={delta_max_epoch:.4f})"
        else:
            delta_max_epoch = DELTA_MAX
            phase = "Free"

        model_refiner.train()
        loss_accum = 0.0
        n_batches = 0
        coord_acc, offset_acc, ent_acc = 0.0, 0.0, 0.0

        for patch, patch_normals, gt_residual in tr_loader:
            patch = patch.to(device)
            patch_normals = patch_normals.to(device)
            gt_residual = gt_residual.to(device)

            opt.zero_grad()
            weights, delta_n_raw = model_refiner(patch)
            loss, loss_dict = compute_surface_constrained_loss(
                patch,
                patch_normals,
                weights,
                delta_n_raw,
                gt_residual,
                lambda_offset=cfg["lambda_offset"],
                lambda_entropy=cfg["lambda_entropy"],
                delta_max=delta_max_epoch,
                pure_softmax=use_pure_softmax,
            )
            loss.backward()
            opt.step()

            loss_accum += loss.item()
            coord_acc += loss_dict["loss_coord"]
            offset_acc += loss_dict["loss_offset"]
            ent_acc += loss_dict["loss_entropy"]
            n_batches += 1

        sched.step()

        if epoch % 10 == 0 or epoch == cfg["num_epochs_stage2"]:
            model_refiner.eval()
            val_loss_accum = 0.0
            n_val_batches = 0
            with torch.no_grad():
                for patch, patch_normals, gt_residual in val_loader:
                    patch = patch.to(device)
                    patch_normals = patch_normals.to(device)
                    gt_residual = gt_residual.to(device)

                    weights, delta_n_raw = model_refiner(patch)
                    val_loss, _ = compute_surface_constrained_loss(
                        patch,
                        patch_normals,
                        weights,
                        delta_n_raw,
                        gt_residual,
                        lambda_offset=cfg["lambda_offset"],
                        lambda_entropy=cfg["lambda_entropy"],
                        delta_max=delta_max_epoch,
                        pure_softmax=use_pure_softmax,
                    )
                    val_loss_accum += val_loss.item()
                    n_val_batches += 1

            tr_loss = loss_accum / max(n_batches, 1)
            tr_coord = coord_acc / max(n_batches, 1)
            tr_offset = offset_acc / max(n_batches, 1)
            tr_ent = ent_acc / max(n_batches, 1)
            val_loss_avg = val_loss_accum / max(n_val_batches, 1)

            # Checkpoint by val mm error (not val loss)
            val_mm = _quick_val_mm(model_refiner)
            model_refiner.train()

            print(
                f"[{phase}] Epoch {epoch:3d}: train={tr_loss:.6f} val_loss={val_loss_avg:.6f} "
                f"val_mm={val_mm:.4f} best_mm={best_val_mm:.4f} "
                f"(coord={tr_coord:.6f} offset={tr_offset:.6f} entropy={tr_ent:.6f})"
            )

            if val_mm < best_val_mm:
                best_val_mm = val_mm
                best_state = copy.deepcopy(model_refiner.state_dict())
                print(f"  -> New best val mm: {best_val_mm:.4f}")

    if best_state is not None:
        model_refiner.load_state_dict(best_state)

    torch.save(model_refiner.state_dict(), cfg["stage2_model_path"])
    print(f"[STAGE2] Saved: {cfg['stage2_model_path']}")
    return model_refiner, radius_use


def evaluate_pipeline_surface(model_stage1, model_stage2, x_data, y_data, scales, radius, normals_list, eval_seed=12345):
    model_stage1.eval()
    model_stage2.eval()
    use_pure_softmax = getattr(model_stage2, "pure_softmax", False)

    coarse = predict_coarse(model_stage1, x_data, batch_size=8)
    target = y_data.reshape(-1, 1, 3)

    refined = np.zeros_like(coarse)
    rng = np.random.RandomState(eval_seed)

    with torch.no_grad():
        for sample_idx in range(len(x_data)):
            pc_norm = x_data[sample_idx].T
            coarse_pt = coarse[sample_idx, 0]
            dists = np.linalg.norm(pc_norm - coarse_pt, axis=1)
            inside = sample_patch_indices(dists, radius, PATCH_POINTS, rng=rng)

            patch = pc_norm[inside] - coarse_pt
            patch_t = torch.from_numpy(patch.T[np.newaxis, :, :].astype(np.float32)).to(device)

            normals_all = normals_list[sample_idx]
            if normals_all is not None:
                patch_normals = normals_all[inside]
            else:
                patch_normals = patch.copy()
                patch_normals = patch_normals / (np.linalg.norm(patch_normals, axis=1, keepdims=True) + 1e-8)

            weights_t, delta_n_raw_t = model_stage2(patch_t)
            weights = weights_t[0].cpu().numpy()

            alpha = softmax_np(weights)
            surface_pt = (alpha[:, None] * patch).sum(axis=0)

            if use_pure_softmax or delta_n_raw_t is None:
                refined_residual = surface_pt
            else:
                delta_n_raw = float(delta_n_raw_t[0, 0].cpu().numpy())
                normal_mean = (alpha[:, None] * patch_normals).sum(axis=0)
                normal_mean = normal_mean / (np.linalg.norm(normal_mean) + 1e-8)
                offset = np.tanh(delta_n_raw) * DELTA_MAX
                refined_residual = surface_pt + offset * normal_mean
            refined[sample_idx, 0] = coarse_pt + refined_residual

    coarse_err_mm = np.linalg.norm(coarse - target, axis=2) * scales[:, None]
    refined_err_mm = np.linalg.norm(refined - target, axis=2) * scales[:, None]

    return {
        "coarse_mean_mm": float(np.mean(coarse_err_mm)),
        "refined_mean_mm": float(np.mean(refined_err_mm)),
        "improvement_mm": float(np.mean(coarse_err_mm) - np.mean(refined_err_mm)),
        "improvement_pct": float((np.mean(coarse_err_mm) - np.mean(refined_err_mm)) / (np.mean(coarse_err_mm) + 1e-8) * 100.0),
    }


def main():
    parser = argparse.ArgumentParser(description="Nasal tip coarse-to-fine with surface-constrained Stage2")
    parser.add_argument("--stage2-only", action="store_true", help="Skip Stage1 and reuse saved Stage1 model")
    parser.add_argument("--run-name", type=str, default="", help="Suffix for model/result names")
    parser.add_argument("--stage2-epochs", type=int, default=NUM_EPOCHS_STAGE2)
    parser.add_argument("--stage2-frozen-epochs", type=int, default=NUM_EPOCHS_STAGE2_FROZEN,
                        help="Number of delta_max warmup epochs (0=no warmup)")
    parser.add_argument("--lambda-entropy", type=float, default=LAMBDA_ENTROPY)
    parser.add_argument("--lambda-offset", type=float, default=LAMBDA_OFFSET)
    parser.add_argument("--jitter-mode", type=str, choices=["p50", "p80"], default="p80")
    parser.add_argument("--jitter-cap", type=float, default=-1.0, help="<0 to disable")
    parser.add_argument("--radius-mode", type=str, choices=["hybrid", "adaptive"], default="hybrid")
    parser.add_argument("--radius-override", type=float, default=-1.0, help="<0 to disable")
    parser.add_argument("--pure-softmax", action="store_true",
                        help="Stage2: predict as softmax-weighted sum of patch pts (no normal offset, always on surface)")
    args = parser.parse_args()

    run_suffix = f"_{args.run_name}" if args.run_name else ""

    stage1_path = os.path.join(MODELS_DIR, "pointnet2_nasal_tip_surface_stage1_final.pth")
    stage2_path = os.path.join(MODELS_DIR, f"pointnet2_nasal_tip_surface_stage2_best{run_suffix}.pth")
    results_path = os.path.join(ROOT_DIR, "results", f"nasal_tip_surface_constrained_eval{run_suffix}.json")

    x_data, y_data, scales, names, normals_list = load_data()

    stage2_cfg = {
        "num_epochs_stage2": args.stage2_epochs,
        "num_epochs_stage2_frozen": args.stage2_frozen_epochs,
        "lambda_offset": args.lambda_offset,
        "lambda_entropy": args.lambda_entropy,
        "jitter_mode": args.jitter_mode,
        "jitter_cap": None if args.jitter_cap < 0 else args.jitter_cap,
        "use_hybrid_radius": args.radius_mode == "hybrid",
        "radius_override": None if args.radius_override < 0 else args.radius_override,
        "pure_softmax": args.pure_softmax,
        "stage2_model_path": stage2_path,
    }

    if args.stage2_only:
        if not os.path.exists(stage1_path):
            raise FileNotFoundError(f"Stage1 model not found: {stage1_path}")
        model_stage1 = load_stage1_model(stage1_path)
        train_split, test_split, test_names, normals_train, normals_test = build_fixed_split(x_data, y_data, scales, names, normals_list)
        x_train_full, y_train_full, scales_train_full = train_split
        x_test, y_test, scales_test = test_split
    else:
        model_stage1, train_split, test_split, test_idx = train_stage1_kfold(x_data, y_data, scales)
        x_train_full, y_train_full, scales_train_full = train_split
        x_test, y_test, scales_test = test_split
        test_names = [names[i] for i in test_idx]
        normals_train = [normals_list[i] for i in np.setdiff1d(np.arange(len(x_data)), test_idx)]
        normals_test = [normals_list[i] for i in test_idx]

        split_path = os.path.join(ROOT_DIR, "results", "training_histories", "nasal_tip_surface_constrained_test_split.json")
        os.makedirs(os.path.dirname(split_path), exist_ok=True)
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump({"test_names": test_names}, f, indent=2)

    model_stage2, radius_use = train_stage2_surface(
        model_stage1,
        x_train_full,
        y_train_full,
        scales_train_full,
        normals_train,
        run_cfg=stage2_cfg,
    )

    metrics = evaluate_pipeline_surface(
        model_stage1,
        model_stage2,
        x_test,
        y_test,
        scales_test,
        radius=radius_use,
        normals_list=normals_test,
        eval_seed=12345,
    )

    metrics["radius_use_norm"] = float(radius_use)
    metrics["test_samples"] = test_names

    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n[FINAL] Nasal tip surface-constrained two-stage metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"[FINAL] Stage1 model: {stage1_path}")
    print(f"[FINAL] Stage2 model: {stage2_path}")
    print(f"[FINAL] Results: {results_path}")


if __name__ == "__main__":
    main()
