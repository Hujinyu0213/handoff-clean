"""
仅测试评估 - 使用已保存的 Stage1+Stage2 模型
从训练脚本复制评估逻辑
"""
import os
import sys
import json
import numpy as np
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
UTILS_DIR = os.path.join(ROOT_DIR, "scripts", "utils")
POINTNET2_OPS_LIB = os.path.join(ROOT_DIR, "pointnet2_ops_lib")

for p in (ROOT_DIR, UTILS_DIR, MODELS_DIR, POINTNET2_OPS_LIB):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_modules import (
    PointnetSAModuleMSG as PointNetSetAbstractionMsg,
    PointnetSAModule as PointNetSetAbstraction,
)

# Hyperparameters (must match training)
NUM_TARGET_POINTS = 9
OUTPUT_DIM = NUM_TARGET_POINTS * 3
MAX_POINTS = 8192
PATCH_POINTS = 512
RANDOM_SEED = 42

DROPOUT_STAGE2 = 0.3
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]
DELTA_MAX = 0.05

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {device}\n")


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
        
        self.offset_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
    
    def forward(self, xyz):
        B, _, _ = xyz.shape
        xyz = xyz.contiguous()
        
        l1_xyz, l1_points = self.sa1(xyz.transpose(1, 2).contiguous(), None)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        
        x = l3_points.view(B, 1024)
        x = self.drop_shared1(F.relu(self.bn_shared1(self.fc_shared1(x))))
        x = self.drop_shared2(F.relu(self.bn_shared2(self.fc_shared2(x))))
        
        weights = self.weight_head(x)
        delta_n = self.offset_head(x)
        
        return weights, delta_n


def load_data():
    """Load test data"""
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) 
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    
    n_samples = len(project_names)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)
    
    # Load all data first to get normals for training set
    all_data = []
    for idx in range(n_samples):
        project_name = project_names[idx]
        pc_path = os.path.join(EXPORT_ROOT, project_name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, project_name, "nose_landmarks.npy")
        normals_path = os.path.join(EXPORT_ROOT, project_name, "pointcloud_normals.npy")
        
        pc = np.load(pc_path).astype(np.float32)
        if pc.ndim == 1:
            pc = pc.reshape(-1, 3)
        
        all_landmarks = np.load(lm_path).astype(np.float32)
        if all_landmarks.ndim == 1:
            all_landmarks = all_landmarks.reshape(-1, 3)
        landmarks = all_landmarks[-NUM_TARGET_POINTS:, :]
        
        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        landmarks_centered = landmarks - pc_centroid
        scale = np.std(pc_centered)
        scale = 1.0 if scale < 1e-6 else scale
        pc_centered /= scale
        landmarks_centered /= scale
        
        if pc_centered.shape[0] > MAX_POINTS:
            idx_sample = np.random.choice(pc_centered.shape[0], MAX_POINTS, replace=False)
            pc_sampled = pc_centered[idx_sample]
        else:
            if pc_centered.shape[0] < MAX_POINTS:
                repeats = np.random.choice(pc_centered.shape[0], MAX_POINTS - pc_centered.shape[0], replace=True)
                pc_sampled = np.concatenate([pc_centered, pc_centered[repeats]])
            else:
                pc_sampled = pc_centered
        
        normals_norm = None
        if os.path.exists(normals_path):
            try:
                normals_full = np.load(normals_path).astype(np.float32)
                if normals_full.shape[0] == pc.shape[0]:
                    normals_norm = normals_full
            except:
                pass
        
        all_data.append({
            'pc': pc_sampled.T,
            'lm': landmarks_centered.flatten(),
            'scale': scale,
            'name': project_name,
            'normals': normals_norm
        })
    
    # Split into train and test
    train_idx = np.setdiff1d(np.arange(n_samples), test_idx)
    
    X_test = np.stack([all_data[i]['pc'] for i in test_idx], axis=0)
    Y_test = np.stack([all_data[i]['lm'] for i in test_idx], axis=0)
    Scales_test = np.array([all_data[i]['scale'] for i in test_idx], dtype=np.float32)
    test_names = [all_data[i]['name'] for i in test_idx]
    normals_test = [all_data[i]['normals'] for i in test_idx]
    
    # Load training data for radius calculation
    X_train = np.stack([all_data[i]['pc'] for i in train_idx], axis=0)
    Y_train = np.stack([all_data[i]['lm'] for i in train_idx], axis=0)
    Scales_train = np.array([all_data[i]['scale'] for i in train_idx], dtype=np.float32)
    
    return X_test, Y_test, Scales_test, test_names, normals_test, X_train, Y_train, Scales_train


def predict_coarse(model, X_np, batch_size=12):
    model.eval()
    preds = []
    loader = DataLoader(torch.from_numpy(X_np).float(), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for pc in loader:
            coarse = model(pc.to(device)).cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
            preds.append(coarse)
    return np.concatenate(preds, axis=0)


def compute_radius(model_stage1, X_train, Y_train, Scales_train):
    """Compute per-landmark patch radius from training errors"""
    coarse_train = predict_coarse(model_stage1, X_train)
    Y_train_reshape = Y_train.reshape(-1, NUM_TARGET_POINTS, 3)
    coarse_err = np.linalg.norm(coarse_train - Y_train_reshape, axis=2)
    
    # Per-landmark p95 errors
    p95_errors = np.percentile(coarse_err, 95, axis=0)
    radius_use = np.maximum(0.25, p95_errors * 1.2)
    
    return radius_use


def evaluate_stage2_test(model_stage1, model_stage2, X_test, Y_test, Scales_test, test_names, radius_use, normals_test):
    """从训练脚本复制的评估逻辑"""
    print(f"\n{'='*60}")
    print(f"[EVAL] Stage 2 Test Set Evaluation")
    print(f"[EVAL] Test samples: {len(X_test)}")
    print(f"{'='*60}\n")
    
    model_stage1.eval()
    model_stage2.eval()
    
    # Stage 1
    coarse_test = predict_coarse(model_stage1, X_test, batch_size=8)
    Y_test_reshape = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    coarse_err = np.linalg.norm(coarse_test - Y_test_reshape, axis=2)
    coarse_err_mm = coarse_err * Scales_test[:, None]
    
    print(f"[EVAL] Stage 1 (Coarse) - Mean: {coarse_err_mm.mean():.4f} mm, P50: {np.percentile(coarse_err_mm.flatten(), 50):.4f}, P90: {np.percentile(coarse_err_mm.flatten(), 90):.4f}")
    
    # Stage 2
    refined_test = np.zeros_like(coarse_test)
    
    with torch.no_grad():
        for sample_idx in range(len(X_test)):
            pc_norm = X_test[sample_idx].T  # (8192, 3)
            coarse_landmarks = coarse_test[sample_idx]  # (9, 3)
            
            for lm_idx in range(NUM_TARGET_POINTS):
                coarse = coarse_landmarks[lm_idx]
                
                # Extract patch
                dists = np.linalg.norm(pc_norm - coarse, axis=1)
                radius_lm = radius_use[lm_idx] if isinstance(radius_use, (list, tuple, np.ndarray)) else radius_use
                inside = np.where(dists < radius_lm)[0]
                
                if inside.size == 0:
                    inside = np.argsort(dists)[:PATCH_POINTS]
                if inside.size < PATCH_POINTS:
                    repeat_idx = np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)
                    inside = np.concatenate([inside, repeat_idx])
                else:
                    inside = np.random.choice(inside, PATCH_POINTS, replace=False)
                
                patch = pc_norm[inside] - coarse
                patch_t = torch.from_numpy(patch.T[np.newaxis, :, :].astype(np.float32)).to(device)
                
                # Stage2 network inference
                weights, delta_n_raw = model_stage2(patch_t)
                weights_np = weights[0].cpu().numpy()
                delta_n = delta_n_raw[0, 0].cpu().numpy()
                
                # Compute refined residual
                alpha = np.exp(weights_np) / (np.exp(weights_np).sum() + 1e-8)
                surface_pt = (alpha[:, None] * patch).sum(axis=0)
                
                # Get normal
                patch_normal = None
                if normals_test[sample_idx] is not None and inside.max() < normals_test[sample_idx].shape[0]:
                    try:
                        patch_normals = normals_test[sample_idx][inside]
                        normal_mean = (alpha[:, None] * patch_normals).sum(axis=0)
                        normal_mean = normal_mean / (np.linalg.norm(normal_mean) + 1e-8)
                        patch_normal = normal_mean
                    except:
                        pass
                
                if patch_normal is None:
                    patch_normal = np.array([0, 0, 1], dtype=np.float32)
                
                offset_clamped = np.tanh(delta_n) * DELTA_MAX
                refined_residual = surface_pt + offset_clamped * patch_normal
                
                # Convert residual back to absolute landmark coordinates
                refined_test[sample_idx, lm_idx] = coarse + refined_residual
    
    # Compute errors
    refined_err = np.linalg.norm(refined_test - Y_test_reshape, axis=2)
    refined_err_mm = refined_err * Scales_test[:, None]
    
    print(f"[EVAL] Stage 2 (Refined) - Mean: {refined_err_mm.mean():.4f} mm, P50: {np.percentile(refined_err_mm.flatten(), 50):.4f}, P90: {np.percentile(refined_err_mm.flatten(), 90):.4f}")
    
    improvement = coarse_err_mm.mean() - refined_err_mm.mean()
    improvement_pct = (improvement / coarse_err_mm.mean() * 100) if coarse_err_mm.mean() > 0 else 0
    print(f"[EVAL] Improvement: {improvement:+.4f} mm ({improvement_pct:+.1f}%)")
    
    # Per-landmark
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
    
    # Save
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_method": "Real PointNet2SurfaceRefiner (trained model)",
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
        "per_landmark": per_landmark_data
    }
    
    results_path = os.path.join(ROOT_DIR, "results", "surface_constrained_stage2_test_FINAL.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n[EVAL] Results saved to: {results_path}")
    
    return results


def main():
    print(f"\n{'='*70}")
    print(f"[MAIN] Surface-Constrained Stage2 - Test Evaluation Only")
    print(f"{'='*70}\n")
    
    # Load data
    print(f"[MAIN] Loading data...")
    X_test, Y_test, Scales_test, test_names, normals_test, X_train, Y_train, Scales_train = load_data()
    print(f"[MAIN] Test samples: {len(test_names)}\n")
    
    # Load models
    print(f"[MAIN] Loading Stage1 model...")
    stage1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
    model_stage1 = PointNet2RegMSG(
        output_dim=OUTPUT_DIM,
        normal_channel=False,
        dropout=0.4,
        sa1_radii=[0.1, 0.2, 0.4],
        sa2_radii=[0.2, 0.4, 0.8],
    ).to(device)
    model_stage1.load_state_dict(torch.load(stage1_path, map_location=device))
    print(f"[MAIN] Stage1 loaded\n")
    
    print(f"[MAIN] Loading Stage2 model...")
    stage2_path = os.path.join(MODELS_DIR, "pointnet2_stage2_surface_best.pth")
    model_stage2 = PointNet2SurfaceRefiner().to(device)
    model_stage2.load_state_dict(torch.load(stage2_path, map_location=device))
    print(f"[MAIN] Stage2 loaded\n")
    
    # Compute radius from training data
    print(f"[MAIN] Computing per-landmark patch radius from training errors...")
    radius_use = compute_radius(model_stage1, X_train, Y_train, Scales_train)
    print(f"[MAIN] Radius values: {radius_use}\n")
    
    # Evaluate
    results = evaluate_stage2_test(model_stage1, model_stage2, X_test, Y_test, Scales_test, test_names, radius_use, normals_test)
    
    print(f"\n{'='*70}")
    print(f"[MAIN] Evaluation completed!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
