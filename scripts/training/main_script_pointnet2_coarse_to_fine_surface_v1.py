"""
Coarse-to-Fine PointNet++ Training with Surface-Constrained Stage2
Stage 1: 全局粗定位（保持原样）
Stage 2: 局部精化，改为"表面点 + 法向偏移"参数化
  - 输出权重 (patch_points 个)：用于加权求和得表面点
  - 输出偏移 (1个标量)：沿法向的偏移，限制在 [-delta_max, delta_max]
"""
import os
import sys
import copy
import json
import numpy as np
import pandas as pd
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

NUM_TARGET_POINTS = 9
OUTPUT_DIM = NUM_TARGET_POINTS * 3
MAX_POINTS = 8192
PATCH_POINTS = 512
K_FOLDS = 5
RANDOM_SEED = 42

# Stage 1 (global)
BATCH_SIZE_STAGE1 = 8
NUM_EPOCHS_STAGE1 = 200
LR_STAGE1 = 0.001
LR_DECAY_STEP_STAGE1 = 80
LR_DECAY_GAMMA_STAGE1 = 0.7
DROPOUT_STAGE1 = 0.4
SA1_RADII_STAGE1 = [0.1, 0.2, 0.4]
SA2_RADII_STAGE1 = [0.2, 0.4, 0.8]

# Stage 2 (local refiner with surface constraint)
BATCH_SIZE_STAGE2 = 32
NUM_EPOCHS_STAGE2 = 140
LR_STAGE2 = 0.001
LR_DECAY_STEP_STAGE2 = 60
LR_DECAY_GAMMA_STAGE2 = 0.7
DROPOUT_STAGE2 = 0.3
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]
PATCH_RADIUS = 0.25
CENTER_JITTER = 0.05

# Surface constraint parameters
DELTA_MAX = 0.05  # 最大偏移量（归一化坐标），约 0.05-0.1mm
LAMBDA_OFFSET = 0.05  # 偏移惩罚权重
LAMBDA_ENTROPY = 0.001  # 熵正则权重（可选，鼓励权重集中）

SAVE_TEST_PATCHES = True
SAVE_TEST_RESULTS = True
PATCH_SAVE_DIR = os.path.join(ROOT_DIR, "results", "patches_test_surface")
TEST_RESULTS_JSON = os.path.join(ROOT_DIR, "results", "coarse_to_fine_surface_test_results.json")
TEST_RESULTS_CSV = os.path.join(ROOT_DIR, "results", "coarse_to_fine_surface_test_results.csv")

LOSS_TYPE = "smoothl1"
WEIGHT_DECAY = 0.0
ENABLE_DEDUPLICATION = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")


# ========== Data Loading ==========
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
    B, _, N = batch_pc.shape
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

    scale = torch.rand(B, 1, 1, device=batch_pc.device) * 0.1 + 0.95
    pc_rot = pc_rot * scale
    lbl_rot = lbl_rot * scale

    shift = (torch.rand(B, 1, 3, device=batch_pc.device) * 0.04) - 0.02
    pc_rot = pc_rot + shift
    lbl_rot = lbl_rot + shift

    jitter = torch.randn(B, N, 3, device=batch_pc.device) * 0.005
    pc_rot = pc_rot + jitter

    pc_out = pc_rot.transpose(1, 2)
    lbl_out = lbl_rot.view(B, -1)
    return pc_out, lbl_out


def compute_loss(pred, target):
    pred_pts = pred.view(-1, NUM_TARGET_POINTS, 3)
    tgt_pts = target.view(-1, NUM_TARGET_POINTS, 3)
    if LOSS_TYPE == "smoothl1":
        return F.smooth_l1_loss(pred_pts, tgt_pts)
    return F.mse_loss(pred_pts, tgt_pts)


def load_data():
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) 
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    
    feats, labels, scales, names, normals_list = [], [], [], [], []
    for name in tqdm(project_names, desc="load"):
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
        
        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        label_centered = label - pc_centroid
        scale_val = np.std(pc_centered)
        scale_val = 1.0 if scale_val < 1e-6 else scale_val
        pc_centered /= scale_val
        label_centered /= scale_val
        
        pc_sampled = farthest_point_sampling(pc_centered, MAX_POINTS)
        
        # 加载法向（如果存在）
        normals_norm = None
        if os.path.exists(normals_path):
            normals_full = np.load(normals_path).astype(np.float32)
            if normals_full.shape[0] == pc.shape[0]:
                # 同时对法向做 FPS 采样
                pc_sampled_idx = np.arange(pc_sampled.shape[0])
                # 简单做法：对完整法向也做 FPS，再按采样点取
                dists = np.sum((pc_centered[..., np.newaxis] - pc_sampled[np.newaxis, ...]) ** 2, axis=1)
                nearest_idx = np.argmin(dists, axis=0)
                normals_norm = normals_full[nearest_idx]
        
        feats.append(pc_sampled.T)
        labels.append(label_centered.flatten())
        scales.append(scale_val)
        names.append(name)
        normals_list.append(normals_norm)
    
    X = np.stack(feats, axis=0)
    Y = np.stack(labels, axis=0)
    Scales = np.array(scales, dtype=np.float32)
    
    return X, Y, Scales, names, normals_list


def predict_coarse(model_stage1, X_np, batch_size=12):
    model_stage1.eval()
    preds = []
    loader = DataLoader(torch.from_numpy(X_np).float(), batch_size=batch_size)
    with torch.no_grad():
        for pc in loader:
            coarse = model_stage1(pc.to(device)).cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
            preds.append(coarse)
    return np.concatenate(preds, axis=0)


def compute_error_stats_per_landmark(coarse, gt, scales):
    tgt = gt.reshape(-1, NUM_TARGET_POINTS, 3)
    err_norm = np.linalg.norm(coarse - tgt, axis=2)
    err_mm = err_norm * scales[:, None]
    pct = [50, 80, 90, 95]
    stats_norm = {f"p{p}": np.percentile(err_norm, p, axis=0).astype(np.float32) for p in pct}
    stats_mm = {f"p{p}": np.percentile(err_mm, p, axis=0).astype(np.float32) for p in pct}
    return stats_norm, stats_mm


class Stage2PatchDatasetSurface(Dataset):
    """Surface-constrained patch dataset"""
    
    def __init__(self, X, Y, coarse_preds, patch_normals, mode="train", radius=PATCH_RADIUS, 
                 jitter_std=CENTER_JITTER, n_points=PATCH_POINTS, mix_prob=0.5):
        self.X = X
        self.Y = Y
        self.coarse = coarse_preds
        self.patch_normals = patch_normals  # 每个样本的 patch 法向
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
        
        use_gt = False
        if self.mode == "train":
            use_gt = np.random.rand() < self.mix_prob
        
        radius = self.radius[lm_idx] if isinstance(self.radius, (list, tuple, np.ndarray)) else self.radius
        jitter_std = self.jitter_std[lm_idx] if isinstance(self.jitter_std, (list, tuple, np.ndarray)) else self.jitter_std
        
        center_base = gt if use_gt else coarse
        jitter = np.random.normal(scale=jitter_std, size=3) if (self.mode == "train" and jitter_std > 0) else 0.0
        center = center_base + jitter
        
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
        
        # 获取 patch 对应的法向
        patch_normal = None
        if self.patch_normals[sample_idx] is not None:
            patch_normals_all = self.patch_normals[sample_idx]  # (N, 3)
            patch_normal = patch_normals_all[inside]  # (n_points, 3)
        
        # GT 目标（相对于中心）
        residual = gt - center
        
        # 如果没有法向，就用传统的 residual 回归作为监督信号（fallback）
        if patch_normal is None:
            return patch.T.astype(np.float32), residual.astype(np.float32), None
        
        return patch.T.astype(np.float32), patch_normal.astype(np.float32), residual.astype(np.float32)


# ========== Surface-Constrained Stage2 Model ==========
class PointNet2SurfaceRefiner(nn.Module):
    """PointNet++ 表面约束精化网络，用于 Stage 2"""
    
    def __init__(
        self,
        patch_points=PATCH_POINTS,
        delta_max=DELTA_MAX,
        normal_channel=False,
        dropout=DROPOUT_STAGE2,
        sa1_radii=None,
        sa2_radii=None,
        sa1_nsamples=None,
        sa2_nsamples=None,
    ):
        super().__init__()
        in_channel = 3 if normal_channel else 0
        self.normal_channel = normal_channel
        self.patch_points = patch_points
        self.delta_max = delta_max
        
        sa1_radii = sa1_radii or SA1_RADII_STAGE2
        sa2_radii = sa2_radii or SA2_RADII_STAGE2
        sa1_nsamples = sa1_nsamples or [16, 32, 128]
        sa2_nsamples = sa2_nsamples or [32, 64, 128]
        
        # SA 层（从 PointNet2RegMSG 复制）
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
        
        # 共享 FC 层
        self.fc_shared1 = nn.Linear(1024, 512)
        self.bn_shared1 = nn.BatchNorm1d(512)
        self.drop_shared1 = nn.Dropout(dropout)
        self.fc_shared2 = nn.Linear(512, 256)
        self.bn_shared2 = nn.BatchNorm1d(256)
        self.drop_shared2 = nn.Dropout(dropout)
        
        # 权重头
        self.weight_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, patch_points),
        )
        
        # 偏移头
        self.offset_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
    
    def forward(self, xyz):
        """
        Args:
            xyz: (B, 3, N) or (B, 6, N) if normal included
        Returns:
            weights: (B, patch_points) 未归一化
            delta_n: (B, 1) 原始偏移值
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
        weights = self.weight_head(x)  # (B, patch_points)
        delta_n = self.offset_head(x)  # (B, 1)
        
        return weights, delta_n


def compute_surface_point(patch_pts, weights):
    """
    计算加权表面点
    Args:
        patch_pts: (B, 3, K) patch 点云（已 center-relative）
        weights: (B, K) 未归一化权重
    Returns:
        surf_pts: (B, 3) 加权表面点
        alpha: (B, K) softmax 权重
    """
    alpha = F.softmax(weights, dim=1)  # (B, K)
    
    # 加权求和：∑_i alpha_i * patch_pts_i
    if patch_pts.dim() == 3:
        surf_pts = torch.einsum('bk,bik->bi', alpha, patch_pts)  # (B, 3)
    else:
        # 如果 patch_pts 是 (B*K, 3)，则需要先 reshape
        # 这里暂时假设输入是 (B, 3, K) 形式
        raise NotImplementedError("patch_pts 应为 (B, 3, K) 格式")
    
    return surf_pts, alpha


def compute_normals_from_weights(patch_normals, weights):
    """
    从加权法向计算平均法向
    Args:
        patch_normals: (B, K, 3) patch 对应的法向
        weights: (B, K) 未归一化权重
    Returns:
        normals: (B, 3) 加权法向，已归一化
    """
    alpha = F.softmax(weights, dim=1)  # (B, K)
    
    # 加权求和
    weighted_normals = torch.einsum('bk,bki->bi', alpha, patch_normals)  # (B, 3)
    
    # 归一化
    normals = F.normalize(weighted_normals, p=2, dim=1)  # (B, 3)
    
    return normals


def compute_surface_constrained_loss(
    patch_pts, patch_normals, weights, delta_n_raw, gt_residual,
    lambda_offset=LAMBDA_OFFSET, lambda_entropy=LAMBDA_ENTROPY, delta_max=DELTA_MAX,
):
    """
    Surface-constrained loss
    
    Args:
        patch_pts: (B, 3, K) center-relative patch
        patch_normals: (B, K, 3) patch 法向
        weights: (B, K) 未归一化权重
        delta_n_raw: (B, 1) 原始偏移值
        gt_residual: (B, 3) GT 残差
    
    Returns:
        loss_total, loss_dict
    """
    B = patch_pts.shape[0]
    K = patch_pts.shape[2]
    
    # Step 1: 计算表面点
    surf_pts, alpha = compute_surface_point(patch_pts, weights)  # (B, 3), (B, K)
    
    # Step 2: 计算法向
    normals = compute_normals_from_weights(patch_normals, weights)  # (B, 3)
    
    # Step 3: 约束偏移
    delta_n = delta_max * torch.tanh(delta_n_raw)  # (B, 1) → in [-delta_max, delta_max]
    
    # Step 4: 最终预测点
    pred_pts = surf_pts + delta_n * normals  # (B, 3)
    
    # 坐标损失（主任务）
    loss_coord = F.smooth_l1_loss(pred_pts, gt_residual)
    
    # 偏移惩罚（鼓励留在表面）
    loss_offset = torch.abs(delta_n).mean()
    
    # 熵正则（可选，鼓励权重集中）
    entropy = -torch.sum(alpha * torch.log(alpha + 1e-8), dim=1).mean()
    loss_entropy = entropy if lambda_entropy > 0 else torch.tensor(0.0, device=patch_pts.device)
    
    # 总损失
    loss_total = loss_coord + lambda_offset * loss_offset + lambda_entropy * loss_entropy
    
    return loss_total, {
        'loss_coord': float(loss_coord.item()),
        'loss_offset': float(loss_offset.item()),
        'loss_entropy': float(loss_entropy.item()) if isinstance(loss_entropy, torch.Tensor) else 0.0,
    }


# ========== Training ==========
def train_stage1_kfold(X, Y, Scales):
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
        print(f"Fold {fold}/{K_FOLDS}")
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
                print(f"Epoch {epoch} fold {fold}: train {loss_accum/len(tr_loader):.6f} val {val_loss:.6f} l2_mm {val_l2:.4f} best {best_fold_l2:.4f}")
                
                if val_l2 < best_fold_l2:
                    best_fold_l2 = val_l2
                    best_fold_state = copy.deepcopy(model.state_dict())
        
        torch.save(best_fold_state, os.path.join(MODELS_DIR, f"pointnet2_stage1_surface_fold{fold}_best.pth"))
        
        if best_fold_l2 < best_overall_l2:
            best_overall_l2 = best_fold_l2
            best_state = copy.deepcopy(best_fold_state)

    # Retrain on full train set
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
            print(f"Stage1 final epoch {epoch}: loss {loss_accum/len(tr_full_loader):.6f}")
    
    stage1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
    torch.save(model_final.state_dict(), stage1_path)
    print(f"saved Stage1: {stage1_path}")
    
    return model_final, (X_train_full, Y_train_full, Scales_train_full), (X_test, Y_test, Scales_test), test_idx


def train_stage2_surface(model_stage1, X_train_full, Y_train_full, Scales_train_full, normals_train):
    """Training Stage2 with surface constraint"""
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
    stats_norm_lm, stats_mm_lm = compute_error_stats_per_landmark(coarse_tr, Y_tr, Scales_tr)
    
    jitter_std = np.maximum(CENTER_JITTER, stats_norm_lm["p80"])
    radius_use = np.maximum(PATCH_RADIUS, stats_norm_lm["p95"] * 1.2)
    
    print(f"Stage2 per-landmark jitter_std (normed): {jitter_std.tolist()}")
    print(f"Stage2 per-landmark radius (normed): {radius_use.tolist()}")
    print(f"Surface constraint lambda_offset={LAMBDA_OFFSET}, delta_max={DELTA_MAX}")

    tr_ds = Stage2PatchDatasetSurface(
        X_tr, Y_tr, coarse_preds=coarse_tr, patch_normals=normals_tr,
        mode="train", radius=radius_use, jitter_std=jitter_std, n_points=PATCH_POINTS
    )
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE_STAGE2, shuffle=True)

    # 构建 Stage2 表面约束精化模型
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

    best_refined_mm = float("inf")
    best_state = None

    for epoch in range(1, NUM_EPOCHS_STAGE2 + 1):
        model_refiner.train()
        loss_accum = 0.0
        loss_coord_accum = 0.0
        loss_offset_accum = 0.0
        loss_entropy_accum = 0.0
        n_batches = 0
        
        for batch in tr_loader:
            if len(batch) == 3:
                patch, patch_normals, gt_residual = batch
                patch = patch.to(device)
                patch_normals = patch_normals.to(device) if patch_normals is not None else None
                gt_residual = gt_residual.to(device)
            else:
                # Fallback: 没有法向，用传统残差回归
                patch, gt_residual = batch[0].to(device), batch[1].to(device)
                patch_normals = None
            
            opt.zero_grad()
            
            # Forward through PointNet2SurfaceRefiner
            weights, delta_n_raw = model_refiner(patch)  # weights: (B, K), delta_n_raw: (B, 1)
            
            if patch_normals is None:
                # Fallback: 传统坐标回归，直接用前 3 个权重作为坐标
                pred_pts = weights[:, :3]  # 简化做法
                loss = F.smooth_l1_loss(pred_pts, gt_residual)
            else:
                loss, loss_dict = compute_surface_constrained_loss(
                    patch, patch_normals, weights, delta_n_raw, gt_residual,
                    lambda_offset=LAMBDA_OFFSET, lambda_entropy=LAMBDA_ENTROPY, delta_max=DELTA_MAX
                )
                loss_coord_accum += loss_dict['loss_coord']
                loss_offset_accum += loss_dict['loss_offset']
                loss_entropy_accum += loss_dict['loss_entropy']
            
            loss.backward()
            opt.step()
            loss_accum += loss.item()
            n_batches += 1
        
        sched.step()
        
        if epoch % 10 == 0 or epoch == NUM_EPOCHS_STAGE2:
            avg_loss = loss_accum / max(n_batches, 1)
            avg_coord = loss_coord_accum / max(n_batches, 1)
            avg_offset = loss_offset_accum / max(n_batches, 1)
            avg_entropy = loss_entropy_accum / max(n_batches, 1)
            print(f"Stage2 epoch {epoch}: loss {avg_loss:.6f} " +
                  f"(coord {avg_coord:.6f} offset {avg_offset:.6f} entropy {avg_entropy:.6f})")
    
    stage2_path = os.path.join(MODELS_DIR, "pointnet2_stage2_surface_best.pth")
    torch.save(model_refiner.state_dict(), stage2_path)
    print(f"saved Stage2: {stage2_path}")
    
    return model_refiner, radius_use


def main():
    X, Y, Scales, names, normals_list = load_data()
    
    print(f"加载样本数: {len(X)}")
    print(f"法向可用数: {sum(1 for n in normals_list if n is not None)}")
    
    model_stage1, train_split, test_split, test_idx = train_stage1_kfold(X, Y, Scales)
    X_train_full, Y_train_full, Scales_train_full = train_split
    X_test, Y_test, Scales_test = test_split
    normals_train = [normals_list[i] for i in np.setdiff1d(np.arange(len(X)), test_idx)]
    
    # Train Stage2 with surface constraint
    model_stage2, radius_use = train_stage2_surface(model_stage1, X_train_full, Y_train_full, Scales_train_full, normals_train)
    
    print("训练完成！")


if __name__ == "__main__":
    main()
