"""
Coarse-to-Fine PointNet++ Training with Surface-Constrained Stage2
=========================================================================
Stage 1: Global coarse localization (unchanged from original)
Stage 2: Local refinement with geometric surface constraint
  
  Output parametrization: (surface_point, normal_offset)
  - surface_point: weighted average of patch points via softmax weights
  - normal_offset: scalar value along surface normal, clamped by tanh
  - final point: p_surface + tanh(raw_offset) * delta_max * normal
  
Losses:
  L_total = L_coord(p_final, p_gt) + λ_offset*L_offset(|δ|) + λ_entropy*L_entropy(σ)
  
Two-stage training strategy:
  - Phase 1 (epochs 1-50): delta_max=0 (fully constrain to surface)
  - Phase 2 (epochs 51-140): delta_max=0.05 (allow small offset)
"""
import os
import sys
import copy
import json
import csv
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, Dataset
from sklearn.model_selection import KFold
from tqdm import tqdm
from datetime import datetime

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

# ========== Hyperparameters ==========
NUM_TARGET_POINTS = 9
OUTPUT_DIM = NUM_TARGET_POINTS * 3
MAX_POINTS = 8192
PATCH_POINTS = 512
K_FOLDS = 5
RANDOM_SEED = 42

# Stage 1
BATCH_SIZE_STAGE1 = 8
NUM_EPOCHS_STAGE1 = 200
LR_STAGE1 = 0.001
LR_DECAY_STEP_STAGE1 = 80
LR_DECAY_GAMMA_STAGE1 = 0.7
DROPOUT_STAGE1 = 0.4
SA1_RADII_STAGE1 = [0.1, 0.2, 0.4]
SA2_RADII_STAGE1 = [0.2, 0.4, 0.8]

# Stage 2
BATCH_SIZE_STAGE2 = 32
NUM_EPOCHS_STAGE2 = 140
NUM_EPOCHS_STAGE2_FROZEN = 50  # Phase 1: delta_max=0
LR_STAGE2 = 0.001
LR_DECAY_STEP_STAGE2 = 60
LR_DECAY_GAMMA_STAGE2 = 0.7
DROPOUT_STAGE2 = 0.3
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]
PATCH_RADIUS = 0.25
CENTER_JITTER = 0.05

# Hybrid radius option (from 2026-02-17 best run)
# L0..L8: Glabella, Nasion, Rhinion, Nasal Tip, Subnasale, AlareR, AlareL, ZygionR, ZygionL
USE_HYBRID_RADIUS = True
HYBRID_RADIUS = np.array([0.37, 0.33, 0.35, 0.55, 0.38, 0.37, 0.36, 0.57, 0.51], dtype=np.float32)

# Surface constraint
DELTA_MAX = 0.05  # Max offset in normalized coords (~0.05-0.1mm)
DELTA_MAX_PHASE1 = 0.0  # Phase 1: fully surface-constrained
LAMBDA_OFFSET = 0.05  # Offset penalty weight
LAMBDA_ENTROPY = 0.001  # Entropy regularization weight

LOSS_TYPE = "smoothl1"
WEIGHT_DECAY = 0.0
ENABLE_DEDUPLICATION = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


def parse_radius_overrides(text):
    """Parse override text like '2:0.40,3:0.50' into dict[int, float]."""
    if not text:
        return {}
    out = {}
    parts = [p.strip() for p in text.split(',') if p.strip()]
    for part in parts:
        if ':' not in part:
            continue
        key_str, value_str = part.split(':', 1)
        key = int(key_str.strip())
        value = float(value_str.strip())
        if 0 <= key < NUM_TARGET_POINTS:
            out[key] = value
    return out


# ========== Data Loading ==========
def clean_point_cloud(points, epsilon=1.0):
    """Remove duplicate points via quantization"""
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
    """FPS with fallback to random sampling"""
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
    """Data augmentation: rotation, scale, shift, jitter"""
    B, _, N = batch_pc.shape
    
    # Rotation z-axis
    theta = torch.rand(B, 1, 1, device=batch_pc.device) * (2 * np.pi / 12) - (np.pi / 12)
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    rot = torch.zeros(B, 3, 3, device=batch_pc.device)
    rot[:, 0, 0] = cos_t.flatten()
    rot[:, 0, 1] = -sin_t.flatten()
    rot[:, 1, 0] = sin_t.flatten()
    rot[:, 1, 1] = cos_t.flatten()
    rot[:, 2, 2] = 1.0

    pc_t = batch_pc.transpose(1, 2)
    pc_rot = torch.bmm(pc_t, rot)

    lbl = batch_lbl.view(B, NUM_TARGET_POINTS, 3)
    lbl_rot = torch.bmm(lbl, rot)

    # Random scale
    scale = torch.rand(B, 1, 1, device=batch_pc.device) * 0.1 + 0.95
    pc_rot = pc_rot * scale
    lbl_rot = lbl_rot * scale

    # Random shift
    shift = (torch.rand(B, 1, 3, device=batch_pc.device) * 0.04) - 0.02
    pc_rot = pc_rot + shift
    lbl_rot = lbl_rot + shift

    # Jitter
    jitter = torch.randn(B, N, 3, device=batch_pc.device) * 0.005
    pc_rot = pc_rot + jitter

    pc_out = pc_rot.transpose(1, 2)
    lbl_out = lbl_rot.view(B, -1)
    return pc_out, lbl_out


def compute_loss(pred, target):
    """Coordinate regression loss"""
    pred_pts = pred.view(-1, NUM_TARGET_POINTS, 3)
    tgt_pts = target.view(-1, NUM_TARGET_POINTS, 3)
    if LOSS_TYPE == "smoothl1":
        return F.smooth_l1_loss(pred_pts, tgt_pts)
    return F.mse_loss(pred_pts, tgt_pts)


def load_data():
    """Load point clouds and landmarks, with optional normals"""
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) 
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    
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
            pc = clean_point_cloud(pc, epsilon=1.0)
        
        all_landmarks = np.load(lm_path).astype(np.float32)
        if all_landmarks.ndim == 1:
            all_landmarks = all_landmarks.reshape(-1, 3)
        label = all_landmarks[-NUM_TARGET_POINTS:, :]
        
        # Normalization
        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        label_centered = label - pc_centroid
        scale_val = np.std(pc_centered)
        scale_val = 1.0 if scale_val < 1e-6 else scale_val
        pc_centered /= scale_val
        label_centered /= scale_val
        
        pc_sampled = farthest_point_sampling(pc_centered, MAX_POINTS)
        
        # Load normals if available
        normals_norm = None
        if os.path.exists(normals_path):
            normals_full = np.load(normals_path).astype(np.float32)
            if normals_full.shape[0] == pc.shape[0]:
                # Find nearest original point for each sampled point
                # pc_centered: (N, 3), pc_sampled: (M, 3)
                # Distance matrix: (N, M) - distance from each original point to each sampled point
                dists = np.sum((pc_centered[:, np.newaxis, :] - pc_sampled[np.newaxis, :, :]) ** 2, axis=2)  # (N, M)
                nearest_idx = np.argmin(dists, axis=0)  # (M,) - for each sampled point, find nearest original
                normals_norm = normals_full[nearest_idx]  # (M, 3)
        
        feats.append(pc_sampled.T)
        labels.append(label_centered.flatten())
        scales.append(scale_val)
        names.append(name)
        normals_list.append(normals_norm)
    
    X = np.stack(feats, axis=0)
    Y = np.stack(labels, axis=0)
    Scales = np.array(scales, dtype=np.float32)
    
    print(f"[DATA] Loaded {len(X)} samples, normals available: {sum(1 for n in normals_list if n is not None)}")
    return X, Y, Scales, names, normals_list


def predict_coarse(model_stage1, X_np, batch_size=12):
    """Generate coarse predictions for all samples"""
    model_stage1.eval()
    preds = []
    loader = DataLoader(torch.from_numpy(X_np).float(), batch_size=batch_size)
    with torch.no_grad():
        for pc in loader:
            coarse = model_stage1(pc.to(device)).cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
            preds.append(coarse)
    return np.concatenate(preds, axis=0)


def compute_error_stats_per_landmark(coarse, gt, scales):
    """Per-landmark error percentiles"""
    tgt = gt.reshape(-1, NUM_TARGET_POINTS, 3)
    err_norm = np.linalg.norm(coarse - tgt, axis=2)
    err_mm = err_norm * scales[:, None]
    pct = [50, 80, 90, 95]
    stats_norm = {f"p{p}": np.percentile(err_norm, p, axis=0).astype(np.float32) for p in pct}
    stats_mm = {f"p{p}": np.percentile(err_mm, p, axis=0).astype(np.float32) for p in pct}
    return stats_norm, stats_mm


# ========== Dataset ==========
class Stage2PatchDatasetSurface(Dataset):
    """Per-landmark patch dataset with surface normals"""
    
    def __init__(self, X, Y, coarse_preds, patch_normals, mode="train", 
                 radius=PATCH_RADIUS, jitter_std=CENTER_JITTER, 
                 n_points=PATCH_POINTS, mix_prob=0.5):
        self.X = X
        self.Y = Y
        self.coarse = coarse_preds
        self.patch_normals = patch_normals
        self.mode = mode
        self.radius = radius
        self.jitter_std = jitter_std
        self.n_points = n_points
        self.mix_prob = mix_prob
        self.total = len(X) * NUM_TARGET_POINTS

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        sample_idx = idx // NUM_TARGET_POINTS
        lm_idx = idx % NUM_TARGET_POINTS
        
        pc = self.X[sample_idx].T  # (N, 3)
        gt = self.Y[sample_idx].reshape(NUM_TARGET_POINTS, 3)[lm_idx]
        coarse = self.coarse[sample_idx, lm_idx]
        
        # Mix GT and coarse as center
        use_gt = False
        if self.mode == "train":
            use_gt = np.random.rand() < self.mix_prob
        
        radius = self.radius[lm_idx] if isinstance(self.radius, (list, tuple, np.ndarray)) else self.radius
        jitter_std = self.jitter_std[lm_idx] if isinstance(self.jitter_std, (list, tuple, np.ndarray)) else self.jitter_std
        
        center_base = gt if use_gt else coarse
        jitter = np.random.normal(scale=jitter_std, size=3) if (self.mode == "train" and jitter_std > 0) else 0.0
        center = center_base + jitter
        
        # Extract patch
        dists = np.linalg.norm(pc - center, axis=1)
        inside = np.where(dists < radius)[0]
        if inside.size == 0:
            inside = np.argsort(dists)[:self.n_points]
        if inside.size < self.n_points:
            repeat_idx = np.random.choice(inside, self.n_points - inside.size, replace=True)
            inside = np.concatenate([inside, repeat_idx])
        else:
            inside = np.random.choice(inside, self.n_points, replace=False)
        
        patch = pc[inside] - center  # (n_points, 3), center-relative
        
        # Get patch normals
        patch_normal = None
        if self.patch_normals[sample_idx] is not None:
            patch_normals_all = self.patch_normals[sample_idx]  # (N, 3)
            patch_normal = patch_normals_all[inside]  # (n_points, 3)
        
        # GT residual
        residual = gt - center
        
        return patch.T.astype(np.float32), patch_normal.astype(np.float32) if patch_normal is not None else None, residual.astype(np.float32)


# ========== Surface-Constrained Network ==========
class PointNet2SurfaceRefiner(nn.Module):
    """PointNet++ surface-constrained refinement network"""
    
    def __init__(
        self,
        patch_points=PATCH_POINTS,
        delta_max=DELTA_MAX,
        normal_channel=False,
        dropout=DROPOUT_STAGE2,
        sa1_radii=None,
        sa2_radii=None,
    ):
        super().__init__()
        in_channel = 3 if normal_channel else 0
        self.normal_channel = normal_channel
        self.patch_points = patch_points
        self.delta_max = delta_max
        
        sa1_radii = sa1_radii or SA1_RADII_STAGE2
        sa2_radii = sa2_radii or SA2_RADII_STAGE2
        sa1_nsamples = [16, 32, 128]
        sa2_nsamples = [32, 64, 128]
        
        # Set Abstraction layers
        self.sa1 = PointNetSetAbstractionMsg(
            npoint=512,
            radii=sa1_radii,
            nsamples=sa1_nsamples,
            mlps=[
                [in_channel, 32, 32, 64],
                [in_channel, 64, 64, 128],
                [in_channel, 64, 96, 128],
            ],
            use_xyz=True,
        )
        self.sa2 = PointNetSetAbstractionMsg(
            npoint=128,
            radii=sa2_radii,
            nsamples=sa2_nsamples,
            mlps=[
                [320, 64, 64, 128],
                [320, 128, 128, 256],
                [320, 128, 128, 256],
            ],
            use_xyz=True,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            mlp=[640, 256, 512, 1024],
            use_xyz=True,
        )
        
        # Shared FC
        self.fc_shared1 = nn.Linear(1024, 512)
        self.bn_shared1 = nn.BatchNorm1d(512)
        self.drop_shared1 = nn.Dropout(dropout)
        self.fc_shared2 = nn.Linear(512, 256)
        self.bn_shared2 = nn.BatchNorm1d(256)
        self.drop_shared2 = nn.Dropout(dropout)
        
        # Weights head (softmax weights for patch points)
        self.weight_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, patch_points),
        )
        
        # Offset head (scalar offset along normal)
        self.offset_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
    
    def forward(self, xyz):
        """
        Args:
            xyz: (B, 3, N) or (B, 6, N) with normals
        Returns:
            weights: (B, patch_points) unnormalized
            delta_n_raw: (B, 1) raw offset value
        """
        B, _, _ = xyz.shape
        xyz = xyz.contiguous()
        
        if self.normal_channel and xyz.shape[1] >= 6:
            norm = xyz[:, 3:, :].contiguous()
            xyz = xyz[:, :3, :].contiguous()
        else:
            norm = None
        
        # SA layers
        l1_xyz, l1_points = self.sa1(
            xyz.transpose(1, 2).contiguous(),
            norm.transpose(1, 2).contiguous() if norm is not None else None,
        )
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        
        # FC layers
        x = l3_points.view(B, 1024)
        x = self.drop_shared1(F.relu(self.bn_shared1(self.fc_shared1(x))))
        x = self.drop_shared2(F.relu(self.bn_shared2(self.fc_shared2(x))))
        
        # Dual heads
        weights = self.weight_head(x)      # (B, patch_points)
        delta_n = self.offset_head(x)      # (B, 1)
        
        return weights, delta_n


def compute_surface_constrained_loss(
    patch_pts, patch_normals, weights, delta_n_raw, gt_residual,
    lambda_offset=LAMBDA_OFFSET, lambda_entropy=LAMBDA_ENTROPY, delta_max=DELTA_MAX,
):
    """
    Surface-constrained loss
    Args:
        patch_pts: (B, 3, K) center-relative patch
        patch_normals: (B, K, 3) patch surface normals
        weights: (B, K) unnormalized
        delta_n_raw: (B, 1) raw offset value
        gt_residual: (B, 3) GT residual coordinates
    Returns:
        loss_total: scalar loss
        loss_dict: dict with component loss values
    """
    B = patch_pts.shape[0]
    K = patch_pts.shape[2]
    
    # Compute surface point (weighted average)
    alpha = F.softmax(weights, dim=1)  # (B, K)
    surf_pts = torch.einsum('bk,bik->bi', alpha, patch_pts)  # (B, 3)
    
    # Compute normal (weighted average + normalize)
    weighted_normals = torch.einsum('bk,bki->bi', alpha, patch_normals)  # (B, 3)
    normals = F.normalize(weighted_normals, p=2, dim=1)  # (B, 3)
    
    # Clamp offset
    delta_n = delta_max * torch.tanh(delta_n_raw)  # (B, 1)
    
    # Final prediction
    pred_pts = surf_pts + delta_n * normals  # (B, 3)
    
    # Losses
    loss_coord = F.smooth_l1_loss(pred_pts, gt_residual)
    loss_offset = torch.abs(delta_n).mean()
    entropy = -torch.sum(alpha * torch.log(alpha + 1e-8), dim=1).mean()
    loss_entropy = entropy if lambda_entropy > 0 else torch.tensor(0.0, device=patch_pts.device)
    
    loss_total = loss_coord + lambda_offset * loss_offset + lambda_entropy * loss_entropy
    
    return loss_total, {
        'loss_coord': float(loss_coord.item()),
        'loss_offset': float(loss_offset.item()),
        'loss_entropy': float(loss_entropy.item()) if isinstance(loss_entropy, torch.Tensor) else 0.0,
    }


# ========== Training ==========
def train_stage1_kfold(X, Y, Scales):
    """Stage 1: Global coarse localization using K-Fold CV"""
    n_samples = len(X)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n_samples), test_idx)
    X_train_full, Y_train_full, Scales_train_full = X[train_idx], Y[train_idx], Scales[train_idx]
    X_test, Y_test, Scales_test = X[test_idx], Y[test_idx], Scales[test_idx]

    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    best_overall_l2 = float("inf")
    best_state = None
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train_full), start=1):
        print(f"\n[STAGE1] Fold {fold}/{K_FOLDS}")
        X_tr, X_val = X_train_full[tr_idx], X_train_full[val_idx]
        Y_tr, Y_val = Y_train_full[tr_idx], Y_train_full[val_idx]
        Scales_val = Scales_train_full[val_idx]

        model = PointNet2RegMSG(
            output_dim=OUTPUT_DIM,
            normal_channel=False,
            dropout=DROPOUT_STAGE1,
            sa1_radii=SA1_RADII_STAGE1,
            sa2_radii=SA2_RADII_STAGE1,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR_STAGE1, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_DECAY_STEP_STAGE1, gamma=LR_DECAY_GAMMA_STAGE1)

        tr_ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(Y_tr).float())
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE_STAGE1, shuffle=True)
        X_val_t = torch.from_numpy(X_val).float().to(device)
        Y_val_t = torch.from_numpy(Y_val).float().to(device)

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
                    val_pred = model(X_val_t)
                    val_loss = compute_loss(val_pred, Y_val_t).item()
                    val_np = val_pred.cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
                    Y_val_np = Y_val_t.cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
                    l2_norm = np.linalg.norm(val_np - Y_val_np, axis=2)
                    l2_mm = l2_norm * Scales_val[:, None]
                    val_l2 = np.mean(l2_mm)
                print(f"  Epoch {epoch:3d}: train_loss={loss_accum/len(tr_loader):.6f} val_loss={val_loss:.6f} val_l2_mm={val_l2:.4f} best={best_fold_l2:.4f}")
                
                if val_l2 < best_fold_l2:
                    best_fold_l2 = val_l2
                    best_fold_state = copy.deepcopy(model.state_dict())
        
        torch.save(best_fold_state, os.path.join(MODELS_DIR, f"pointnet2_stage1_surface_fold{fold}_best.pth"))
        
        if best_fold_l2 < best_overall_l2:
            best_overall_l2 = best_fold_l2
            best_state = copy.deepcopy(best_fold_state)

    # Retrain on full training set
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
    tr_full_ds = TensorDataset(torch.from_numpy(X_train_full).float(), torch.from_numpy(Y_train_full).float())
    tr_full_loader = DataLoader(tr_full_ds, batch_size=BATCH_SIZE_STAGE1, shuffle=True)
    
    print(f"\n[STAGE1] Retraining on full set ({len(X_train_full)} samples)")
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
    
    stage1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
    torch.save(model_final.state_dict(), stage1_path)
    print(f"[STAGE1] Saved: {stage1_path}")
    
    return model_final, (X_train_full, Y_train_full, Scales_train_full), (X_test, Y_test, Scales_test), test_idx


def build_fixed_split(X, Y, Scales, names, normals_list):
    """Build fixed train/test split using RANDOM_SEED (same as Stage1 pipeline)."""
    n_samples = len(X)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n_samples), test_idx)

    X_train_full = X[train_idx]
    Y_train_full = Y[train_idx]
    Scales_train_full = Scales[train_idx]

    X_test = X[test_idx]
    Y_test = Y[test_idx]
    Scales_test = Scales[test_idx]
    test_names = [names[i] for i in test_idx]
    normals_train = [normals_list[i] for i in train_idx]
    normals_test = [normals_list[i] for i in test_idx]

    return (
        (X_train_full, Y_train_full, Scales_train_full),
        (X_test, Y_test, Scales_test),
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


def train_stage2_surface(model_stage1, X_train_full, Y_train_full, Scales_train_full, normals_train, run_cfg=None):
    """Stage 2: Local refinement with surface constraint"""
    cfg = {
        "num_epochs_stage2": NUM_EPOCHS_STAGE2,
        "num_epochs_stage2_frozen": NUM_EPOCHS_STAGE2_FROZEN,
        "lambda_offset": LAMBDA_OFFSET,
        "lambda_entropy": LAMBDA_ENTROPY,
        "jitter_mode": "p80",
        "jitter_cap": None,
        "jitter_special_cap": None,
        "special_cap_indices": [3, 7, 8],
        "use_hybrid_radius": USE_HYBRID_RADIUS,
        "radius_overrides": {},
        "stage2_model_path": os.path.join(MODELS_DIR, "pointnet2_stage2_surface_best.pth"),
    }
    if run_cfg is not None:
        cfg.update(run_cfg)

    n_samples = len(X_train_full)
    n_val = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    val_idx = rng.choice(n_samples, size=n_val, replace=False)
    train_idx = np.setdiff1d(np.arange(n_samples), val_idx)

    X_tr, Y_tr, Scales_tr = X_train_full[train_idx], Y_train_full[train_idx], Scales_train_full[train_idx]
    X_val, Y_val, Scales_val = X_train_full[val_idx], Y_train_full[val_idx], Scales_train_full[val_idx]
    normals_tr = [normals_train[i] for i in train_idx]
    normals_val = [normals_train[i] for i in val_idx]

    coarse_tr = predict_coarse(model_stage1, X_tr)
    coarse_val = predict_coarse(model_stage1, X_val)
    
    stats_norm_lm, stats_mm_lm = compute_error_stats_per_landmark(coarse_tr, Y_tr, Scales_tr)
    
    if cfg["jitter_mode"] == "p50":
        jitter_source = stats_norm_lm["p50"]
    else:
        jitter_source = stats_norm_lm["p80"]

    jitter_std = np.maximum(CENTER_JITTER, jitter_source)
    if cfg["jitter_cap"] is not None:
        jitter_std = np.minimum(jitter_std, float(cfg["jitter_cap"]))
    if cfg["jitter_special_cap"] is not None:
        for idx in cfg["special_cap_indices"]:
            if 0 <= idx < NUM_TARGET_POINTS:
                jitter_std[idx] = min(jitter_std[idx], float(cfg["jitter_special_cap"]))

    radius_adaptive = np.maximum(PATCH_RADIUS, stats_norm_lm["p95"] * 1.2)
    if cfg["use_hybrid_radius"]:
        radius_use = HYBRID_RADIUS.copy()
        print(f"[STAGE2] Radius mode: HYBRID (fixed)")
        print(f"[STAGE2] Per-landmark adaptive radius (norm): {radius_adaptive.tolist()}")
    else:
        radius_use = radius_adaptive
        print(f"[STAGE2] Radius mode: ADAPTIVE (p95*1.2)")

    for idx, value in cfg["radius_overrides"].items():
        if 0 <= idx < NUM_TARGET_POINTS:
            radius_use[idx] = float(value)
    if cfg["radius_overrides"]:
        print(f"[STAGE2] Radius overrides applied: {cfg['radius_overrides']}")
    
    print(f"\n[STAGE2] Per-landmark jitter_std (norm): {jitter_std.tolist()}")
    print(f"[STAGE2] Per-landmark radius used (norm): {radius_use.tolist()}")
    print(f"[STAGE2] Surface constraint params: lambda_offset={cfg['lambda_offset']}, lambda_entropy={cfg['lambda_entropy']}")
    print(f"[STAGE2] Jitter mode: {cfg['jitter_mode']} (cap={cfg['jitter_cap']}, special_cap={cfg['jitter_special_cap']})")
    print(f"[STAGE2] Training strategy: Phase 1 (frozen, {cfg['num_epochs_stage2_frozen']} epochs) + Phase 2 (free, {cfg['num_epochs_stage2'] - cfg['num_epochs_stage2_frozen']} epochs)")

    tr_ds = Stage2PatchDatasetSurface(
        X_tr, Y_tr, coarse_preds=coarse_tr, patch_normals=normals_tr,
        mode="train", radius=radius_use, jitter_std=jitter_std, n_points=PATCH_POINTS
    )
    val_ds = Stage2PatchDatasetSurface(
        X_val, Y_val, coarse_preds=coarse_val, patch_normals=normals_val,
        mode="val", radius=radius_use, jitter_std=jitter_std, n_points=PATCH_POINTS
    )
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE_STAGE2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE_STAGE2, shuffle=False)

    # Build refiner network
    model_refiner = PointNet2SurfaceRefiner(
        patch_points=PATCH_POINTS,
        delta_max=DELTA_MAX,
        normal_channel=False,
        dropout=DROPOUT_STAGE2,
        sa1_radii=SA1_RADII_STAGE2,
        sa2_radii=SA2_RADII_STAGE2,
    ).to(device)
    
    opt = torch.optim.Adam(model_refiner.parameters(), lr=LR_STAGE2, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_DECAY_STEP_STAGE2, gamma=LR_DECAY_GAMMA_STAGE2)

    best_val_l2 = float("inf")
    best_state = None

    print(f"\n[STAGE2] Starting training...")
    for epoch in range(1, cfg['num_epochs_stage2'] + 1):
        # Determine phase and delta_max
        if epoch <= cfg['num_epochs_stage2_frozen']:
            phase = "Phase1 (frozen)"
            delta_max_epoch = DELTA_MAX_PHASE1
        else:
            phase = "Phase2 (free)"
            delta_max_epoch = DELTA_MAX
        
        model_refiner.train()
        loss_accum = 0.0
        loss_coord_accum = 0.0
        loss_offset_accum = 0.0
        loss_entropy_accum = 0.0
        n_batches = 0
        
        for batch in tr_loader:
            patch, patch_normals, gt_residual = batch
            patch = patch.to(device)
            patch_normals = patch_normals.to(device) if patch_normals is not None else None
            gt_residual = gt_residual.to(device)
            
            if patch_normals is None:
                continue  # Skip if no normals
            
            opt.zero_grad()
            
            weights, delta_n_raw = model_refiner(patch)
            loss, loss_dict = compute_surface_constrained_loss(
                patch, patch_normals, weights, delta_n_raw, gt_residual,
                lambda_offset=cfg['lambda_offset'], lambda_entropy=cfg['lambda_entropy'], delta_max=delta_max_epoch
            )
            
            loss.backward()
            opt.step()
            
            loss_accum += loss.item()
            loss_coord_accum += loss_dict['loss_coord']
            loss_offset_accum += loss_dict['loss_offset']
            loss_entropy_accum += loss_dict['loss_entropy']
            n_batches += 1
        
        sched.step()
        
        if epoch % 10 == 0 or epoch == NUM_EPOCHS_STAGE2:
            avg_loss = loss_accum / max(n_batches, 1)
            avg_coord = loss_coord_accum / max(n_batches, 1)
            avg_offset = loss_offset_accum / max(n_batches, 1)
            avg_entropy = loss_entropy_accum / max(n_batches, 1)
            
            # Validation
            model_refiner.eval()
            val_loss_accum = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    patch, patch_normals, gt_residual = batch
                    patch = patch.to(device)
                    patch_normals = patch_normals.to(device) if patch_normals is not None else None
                    gt_residual = gt_residual.to(device)
                    
                    if patch_normals is None:
                        continue
                    
                    weights, delta_n_raw = model_refiner(patch)
                    loss, _ = compute_surface_constrained_loss(
                        patch, patch_normals, weights, delta_n_raw, gt_residual,
                        lambda_offset=cfg['lambda_offset'], lambda_entropy=cfg['lambda_entropy'], delta_max=delta_max_epoch
                    )
                    val_loss_accum += loss.item()
            
            val_loss_avg = val_loss_accum / max(len(val_loader), 1)
            print(f"[{phase}] Epoch {epoch:3d}: train_loss={avg_loss:.6f} val_loss={val_loss_avg:.6f} " +
                  f"(coord={avg_coord:.6f} offset={avg_offset:.6f} entropy={avg_entropy:.6f})")
            
            if val_loss_avg < best_val_l2:
                best_val_l2 = val_loss_avg
                best_state = copy.deepcopy(model_refiner.state_dict())
    
    if best_state is not None:
        model_refiner.load_state_dict(best_state)
    
    stage2_path = cfg["stage2_model_path"]
    torch.save(model_refiner.state_dict(), stage2_path)
    print(f"[STAGE2] Saved: {stage2_path}")
    
    return model_refiner, radius_use


def evaluate_stage2_test(model_stage1, model_stage2, X_test, Y_test, Scales_test, test_names, radius_use, normals_test, run_cfg=None):
    """Evaluate Stage1+Stage2 pipeline on test set"""
    cfg = {
        "results_path": os.path.join(ROOT_DIR, "results", "surface_constrained_stage2_test.json"),
        "csv_path": os.path.join(ROOT_DIR, "results", "surface_constrained_stage2_test_per_sample.csv"),
        "evaluation_method": "Real PointNet2SurfaceRefiner Neural Network",
    }
    if run_cfg is not None:
        cfg.update(run_cfg)

    print(f"\n{'='*60}")
    print(f"[EVAL] Stage 2 Test Set Evaluation")
    print(f"[EVAL] Test samples: {len(X_test)}")
    print(f"{'='*60}\n")
    
    model_stage1.eval()
    model_stage2.eval()
    
    # Stage 1: Coarse predictions
    coarse_test = predict_coarse(model_stage1, X_test, batch_size=8)
    Y_test_reshape = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    coarse_err = np.linalg.norm(coarse_test - Y_test_reshape, axis=2)  # (n_test, 9)
    coarse_err_mm = coarse_err * Scales_test[:, None]
    
    print(f"[EVAL] Stage 1 (Coarse) - Mean: {coarse_err_mm.mean():.4f} mm, P50: {np.percentile(coarse_err_mm.flatten(), 50):.4f}, P90: {np.percentile(coarse_err_mm.flatten(), 90):.4f}")
    
    # Stage 2: Refined predictions
    refined_test = np.zeros_like(coarse_test)  # (n_test, 9, 3)
    
    with torch.no_grad():
        for sample_idx in range(len(X_test)):
            pc_norm = X_test[sample_idx].T  # (8192, 3)
            pc_center = pc_norm * Scales_test[sample_idx]
            gt_landmarks = Y_test_reshape[sample_idx]  # (9, 3)
            coarse_landmarks = coarse_test[sample_idx]  # (9, 3)
            
            for lm_idx in range(NUM_TARGET_POINTS):
                gt = gt_landmarks[lm_idx]  # normalized coords
                coarse = coarse_landmarks[lm_idx]
                
                # Extract patch around coarse prediction
                center = coarse
                dists = np.linalg.norm(pc_norm - center, axis=1)
                # Get radius for this specific landmark
                radius_lm = radius_use[lm_idx] if isinstance(radius_use, (list, tuple, np.ndarray)) else radius_use
                inside = np.where(dists < radius_lm)[0]
                
                if inside.size == 0:
                    inside = np.argsort(dists)[:PATCH_POINTS]
                if inside.size < PATCH_POINTS:
                    repeat_idx = np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)
                    inside = np.concatenate([inside, repeat_idx])
                else:
                    inside = np.random.choice(inside, PATCH_POINTS, replace=False)
                
                patch = pc_norm[inside] - center  # (PATCH_POINTS, 3), center-relative
                patch_t = torch.from_numpy(patch.T[np.newaxis, :, :].astype(np.float32)).to(device)  # (1, 3, PATCH_POINTS)
                
                # Get patch normals
                patch_normal = None
                if normals_test[sample_idx] is not None:
                    patch_normals_all = normals_test[sample_idx]
                    patch_normal = patch_normals_all[inside]  # (PATCH_POINTS, 3)
                    patch_normal_t = torch.from_numpy(patch_normal[np.newaxis, :, :].astype(np.float32)).to(device)
                else:
                    patch_normal_t = None
                
                # Run Stage2 refiner
                weights, delta_n_raw = model_stage2(patch_t)
                weights = weights[0].cpu().numpy()  # (PATCH_POINTS,)
                delta_n = delta_n_raw[0, 0].cpu().numpy()  # scalar
                
                # Compute refined residual: surface point + offset along normal
                if patch_normal is not None:
                    # Alpha softmax
                    alpha = np.exp(weights) / (np.exp(weights).sum() + 1e-8)
                    surface_pt = (alpha[:, None] * patch).sum(axis=0)  # (3,) weighted average
                    normal_mean = (alpha[:, None] * patch_normal).sum(axis=0)  # (3,) mean normal
                    normal_mean_norm = normal_mean / (np.linalg.norm(normal_mean) + 1e-8)
                    
                    # Clamp offset by tanh
                    offset_clamped = np.tanh(delta_n) * DELTA_MAX
                    refined_residual = surface_pt + offset_clamped * normal_mean_norm
                else:
                    # Fallback: zero residual
                    refined_residual = np.zeros(3, dtype=np.float32)
                
                # Convert residual back to absolute landmark coordinates
                refined_test[sample_idx, lm_idx] = center + refined_residual
    
    # Compute Stage2 errors
    refined_err = np.linalg.norm(refined_test - Y_test_reshape, axis=2)  # (n_test, 9)
    refined_err_mm = refined_err * Scales_test[:, None]
    
    print(f"[EVAL] Stage 2 (Refined) - Mean: {refined_err_mm.mean():.4f} mm, P50: {np.percentile(refined_err_mm.flatten(), 50):.4f}, P90: {np.percentile(refined_err_mm.flatten(), 90):.4f}")
    
    improvement = coarse_err_mm.mean() - refined_err_mm.mean()
    improvement_pct = (improvement / coarse_err_mm.mean() * 100) if coarse_err_mm.mean() > 0 else 0
    
    print(f"[EVAL] Improvement: {improvement:.4f} mm ({improvement_pct:.1f}%)")
    
    # Per-landmark breakdown
    landmark_names = [
        "L0-Glabella", "L1-Nasion", "L2-Rhinion", "L3-Nasal_Tip", "L4-Subnasale",
        "L5-Alare_R", "L6-Alare_L", "L7-Zygion_R", "L8-Zygion_L"
    ]
    
    print(f"\n[EVAL] Per-Landmark Results:")
    print(f"{'Landmark':<20} {'Stage1 (mm)':<15} {'Stage2 (mm)':<15} {'Improvement':<15}")
    print(f"{'-'*65}")
    per_landmark_data = {}
    for lm_idx in range(NUM_TARGET_POINTS):
        s1_err = coarse_err_mm[:, lm_idx].mean()
        s2_err = refined_err_mm[:, lm_idx].mean()
        imp = s1_err - s2_err
        imp_pct = (imp / s1_err * 100) if s1_err > 0 else 0
        print(f"{landmark_names[lm_idx]:<20} {s1_err:<15.4f} {s2_err:<15.4f} {imp:+.2f} ({imp_pct:+.1f}%)")
        per_landmark_data[landmark_names[lm_idx]] = {
            "stage1_mm": float(s1_err),
            "stage2_mm": float(s2_err),
            "improvement_mm": float(imp),
            "improvement_pct": float(imp_pct)
        }

    # Per-test-sample breakdown
    sample_stage1_mean = coarse_err_mm.mean(axis=1)
    sample_stage2_mean = refined_err_mm.mean(axis=1)
    sample_improvement = sample_stage1_mean - sample_stage2_mean
    sample_improvement_pct = np.where(
        sample_stage1_mean > 0,
        sample_improvement / sample_stage1_mean * 100.0,
        0.0,
    )

    print(f"\n[EVAL] Per-Test-Sample Results:")
    print(f"{'Sample':<16} {'Stage1Mean(mm)':<16} {'Stage2Mean(mm)':<16} {'Improvement':<16}")
    print(f"{'-'*70}")

    per_sample_data = []
    for sample_idx, sample_name in enumerate(test_names):
        s1_mean = float(sample_stage1_mean[sample_idx])
        s2_mean = float(sample_stage2_mean[sample_idx])
        imp = float(sample_improvement[sample_idx])
        imp_pct = float(sample_improvement_pct[sample_idx])

        print(f"{sample_name:<16} {s1_mean:<16.4f} {s2_mean:<16.4f} {imp:+.2f} ({imp_pct:+.1f}%)")

        per_sample_data.append({
            "sample": sample_name,
            "stage1_mean_mm": s1_mean,
            "stage2_mean_mm": s2_mean,
            "improvement_mm": imp,
            "improvement_pct": imp_pct,
            "stage1_per_landmark_mm": [float(v) for v in coarse_err_mm[sample_idx].tolist()],
            "stage2_per_landmark_mm": [float(v) for v in refined_err_mm[sample_idx].tolist()]
        })
    
    # Save results
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_method": cfg["evaluation_method"],
        "test_samples": test_names,
        "stage1": {
            "mean_mm": float(coarse_err_mm.mean()),
            "p50_mm": float(np.percentile(coarse_err_mm.flatten(), 50)),
            "p90_mm": float(np.percentile(coarse_err_mm.flatten(), 90))
        },
        "stage2": {
            "mean_mm": float(refined_err_mm.mean()),
            "p50_mm": float(np.percentile(refined_err_mm.flatten(), 50)),
            "p90_mm": float(np.percentile(refined_err_mm.flatten(), 90))
        },
        "improvement": {
            "mm": float(improvement),
            "pct": float(improvement_pct)
        },
        "per_landmark": per_landmark_data,
        "per_sample": per_sample_data
    }
    
    results_path = cfg["results_path"]
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Save per-sample CSV
    csv_path = cfg["csv_path"]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample",
            "stage1_mean_mm",
            "stage2_mean_mm",
            "improvement_mm",
            "improvement_pct"
        ] + [f"stage1_lm{i}_mm" for i in range(NUM_TARGET_POINTS)] + [f"stage2_lm{i}_mm" for i in range(NUM_TARGET_POINTS)])

        for row in per_sample_data:
            writer.writerow([
                row["sample"],
                row["stage1_mean_mm"],
                row["stage2_mean_mm"],
                row["improvement_mm"],
                row["improvement_pct"],
                *row["stage1_per_landmark_mm"],
                *row["stage2_per_landmark_mm"],
            ])
    
    print(f"\n[EVAL] Results saved to: {results_path}")
    print(f"[EVAL] Per-sample CSV saved to: {csv_path}")
    
    return results


def main():
    """Main training pipeline"""
    parser = argparse.ArgumentParser(description="Surface-constrained coarse-to-fine training")
    parser.add_argument("--stage2-only", action="store_true", help="Skip Stage1 training and reuse saved Stage1 model")
    parser.add_argument("--run-name", type=str, default="", help="Run name suffix for model/results files")
    parser.add_argument("--stage2-epochs", type=int, default=NUM_EPOCHS_STAGE2)
    parser.add_argument("--stage2-frozen-epochs", type=int, default=NUM_EPOCHS_STAGE2_FROZEN)
    parser.add_argument("--lambda-entropy", type=float, default=LAMBDA_ENTROPY)
    parser.add_argument("--jitter-mode", type=str, choices=["p50", "p80"], default="p80")
    parser.add_argument("--jitter-cap", type=float, default=-1.0, help="Global cap for jitter std; <0 to disable")
    parser.add_argument("--jitter-special-cap", type=float, default=-1.0, help="Special cap for L3/L7/L8; <0 to disable")
    parser.add_argument("--radius-overrides", type=str, default="", help="Comma-separated overrides, e.g. '2:0.40,3:0.50'")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*60}")
    print(f"[MAIN] Surface-Constrained Coarse-to-Fine Training")
    print(f"[MAIN] Started: {ts}")
    print(f"[MAIN] Device: {device}")
    print(f"{'='*60}\n")

    run_suffix = f"_{args.run_name}" if args.run_name else ""
    stage2_model_path = os.path.join(MODELS_DIR, f"pointnet2_stage2_surface_best{run_suffix}.pth")
    results_path = os.path.join(ROOT_DIR, "results", f"surface_constrained_stage2_test{run_suffix}.json")
    csv_path = os.path.join(ROOT_DIR, "results", f"surface_constrained_stage2_test_per_sample{run_suffix}.csv")

    stage2_cfg = {
        "num_epochs_stage2": args.stage2_epochs,
        "num_epochs_stage2_frozen": args.stage2_frozen_epochs,
        "lambda_offset": LAMBDA_OFFSET,
        "lambda_entropy": args.lambda_entropy,
        "jitter_mode": args.jitter_mode,
        "jitter_cap": None if args.jitter_cap < 0 else args.jitter_cap,
        "jitter_special_cap": None if args.jitter_special_cap < 0 else args.jitter_special_cap,
        "special_cap_indices": [3, 7, 8],
        "use_hybrid_radius": USE_HYBRID_RADIUS,
        "radius_overrides": parse_radius_overrides(args.radius_overrides),
        "stage2_model_path": stage2_model_path,
    }

    eval_cfg = {
        "results_path": results_path,
        "csv_path": csv_path,
        "evaluation_method": "Real PointNet2SurfaceRefiner Neural Network",
    }
    
    X, Y, Scales, names, normals_list = load_data()

    if args.stage2_only:
        print(f"\n[MAIN] Stage2-only mode: reuse saved Stage1 model and fixed split")
        stage1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
        if not os.path.exists(stage1_path):
            raise FileNotFoundError(f"Stage1 model not found: {stage1_path}")
        model_stage1 = load_stage1_model(stage1_path)
        train_split, test_split, test_names, normals_train, normals_test = build_fixed_split(X, Y, Scales, names, normals_list)
        X_train_full, Y_train_full, Scales_train_full = train_split
        X_test, Y_test, Scales_test = test_split
    else:
        print(f"\n[MAIN] Stage 1: Global Coarse Localization")
        model_stage1, train_split, test_split, test_idx = train_stage1_kfold(X, Y, Scales)
        X_train_full, Y_train_full, Scales_train_full = train_split
        X_test, Y_test, Scales_test = test_split
        test_names = [names[i] for i in test_idx]
        normals_train = [normals_list[i] for i in np.setdiff1d(np.arange(len(X)), test_idx)]
        normals_test = [normals_list[i] for i in test_idx]
    
    print(f"\n[MAIN] Stage 2: Surface-Constrained Local Refinement")
    model_stage2, radius_use = train_stage2_surface(model_stage1, X_train_full, Y_train_full, Scales_train_full, normals_train, run_cfg=stage2_cfg)
    
    print(f"\n[MAIN] Stage 2: Test Set Evaluation")
    eval_results = evaluate_stage2_test(model_stage1, model_stage2, X_test, Y_test, Scales_test, test_names, radius_use, normals_test, run_cfg=eval_cfg)
    
    ts_end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*60}")
    print(f"[MAIN] Training and evaluation completed successfully!")
    print(f"[MAIN] Ended: {ts_end}")
    print(f"[MAIN] Models saved in: {MODELS_DIR}")
    print(f"[MAIN] Stage2 model: {stage2_model_path}")
    print(f"[MAIN] Evaluation results: {results_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
