"""
真实 Stage2 推理评估 - 使用完整的 PointNet2SurfaceRefiner 架构
从训练脚本复制架构，加载已保存的模型权重进行推理
"""
import os
import sys
import json
import numpy as np
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F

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

# Hyperparameters
NUM_TARGET_POINTS = 9
OUTPUT_DIM = NUM_TARGET_POINTS * 3
MAX_POINTS = 8192
PATCH_POINTS = 512
RANDOM_SEED = 42
BATCH_SIZE = 12

DROPOUT_STAGE2 = 0.3
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]
DELTA_MAX = 0.05
LAMBDA_OFFSET = 0.05
LAMBDA_ENTROPY = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {device}\n")


class PointNet2SurfaceRefiner(nn.Module):
    """PointNet++ surface-constrained refinement network (exact copy from training script)"""
    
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
        
        # Weights head
        self.weight_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, patch_points),
        )
        
        # Offset head
        self.offset_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
    
    def forward(self, xyz):
        """
        Args:
            xyz: (B, 3, N) point cloud with N points
        Returns:
            weights: (B, patch_points) unnormalized
            delta_n_raw: (B, 1) raw offset value
        """
        B, _, _ = xyz.shape
        xyz = xyz.contiguous()
        
        # SA layers
        l1_xyz, l1_points = self.sa1(
            xyz.transpose(1, 2).contiguous(),
            None,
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


def load_data():
    """Load test data with training-consistent split"""
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) 
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    
    # Use same random split as training
    n_samples = len(project_names)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)
    test_names = [project_names[i] for i in sorted(test_idx)]
    
    print(f"[DATA] Loading {len(test_names)} test samples")
    print(f"[DATA] Test indices: {sorted(test_idx)}")
    
    X_test = []
    Y_test = []
    Scales_test = []
    normals_test = []
    
    for idx in sorted(test_idx):
        project_name = project_names[idx]
        pc_path = os.path.join(EXPORT_ROOT, project_name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, project_name, "nose_landmarks.npy")
        normals_path = os.path.join(EXPORT_ROOT, project_name, "pointcloud_normals.npy")
        
        # Load point cloud
        pc = np.load(pc_path).astype(np.float32)
        if pc.ndim == 1:
            pc = pc.reshape(-1, 3)
        
        # Load landmarks
        all_landmarks = np.load(lm_path).astype(np.float32)
        if all_landmarks.ndim == 1:
            all_landmarks = all_landmarks.reshape(-1, 3)
        landmarks = all_landmarks[-NUM_TARGET_POINTS:, :]
        
        # Normalize
        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        landmarks_centered = landmarks - pc_centroid
        scale = np.std(pc_centered)
        scale = 1.0 if scale < 1e-6 else scale
        pc_centered /= scale
        landmarks_centered /= scale
        
        # Sample points
        if pc_centered.shape[0] > MAX_POINTS:
            idx_sample = np.random.choice(pc_centered.shape[0], MAX_POINTS, replace=False)
            pc_sampled = pc_centered[idx_sample]
        else:
            if pc_centered.shape[0] < MAX_POINTS:
                repeats = np.random.choice(pc_centered.shape[0], MAX_POINTS - pc_centered.shape[0], replace=True)
                pc_sampled = np.concatenate([pc_centered, pc_centered[repeats]])
            else:
                pc_sampled = pc_centered
        
        # Load normals
        normals_norm = None
        if os.path.exists(normals_path):
            try:
                normals_full = np.load(normals_path).astype(np.float32)
                if normals_full.shape[0] == pc.shape[0]:
                    normals_norm = normals_full
            except:
                pass
        
        X_test.append(pc_sampled.T)
        Y_test.append(landmarks_centered.flatten())
        Scales_test.append(scale)
        normals_test.append(normals_norm)
    
    X_test = np.stack(X_test, axis=0)
    Y_test = np.stack(Y_test, axis=0)
    Scales_test = np.array(Scales_test, dtype=np.float32)
    
    return X_test, Y_test, Scales_test, test_names, normals_test


def predict_coarse(model_stage1, X_np, batch_size=12):
    """Generate coarse predictions"""
    model_stage1.eval()
    preds = []
    loader = torch.utils.data.DataLoader(
        torch.from_numpy(X_np).float(), 
        batch_size=batch_size,
        shuffle=False
    )
    with torch.no_grad():
        for pc in loader:
            coarse = model_stage1(pc.to(device)).cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
            preds.append(coarse)
    return np.concatenate(preds, axis=0)


def evaluate_stage2(model_stage1, model_stage2, X_test, Y_test, Scales_test, test_names, radius_use=0.3, normals_test=None):
    """Evaluate Stage1+Stage2 pipeline using real PointNet2SurfaceRefiner"""
    print(f"\n{'='*70}")
    print(f"[EVAL] Real PointNet2SurfaceRefiner Stage2 Inference")
    print(f"[EVAL] Test samples: {len(test_names)}")
    print(f"{'='*70}\n")
    
    model_stage1.eval()
    model_stage2.eval()
    
    # Stage 1
    print(f"[EVAL] Running Stage1 coarse localization...")
    coarse_test = predict_coarse(model_stage1, X_test, batch_size=BATCH_SIZE)
    Y_test_reshape = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    coarse_err = np.linalg.norm(coarse_test - Y_test_reshape, axis=2)
    coarse_err_mm = coarse_err * Scales_test[:, None]
    
    stage1_mean = coarse_err_mm.mean()
    stage1_p50 = np.percentile(coarse_err_mm.flatten(), 50)
    stage1_p90 = np.percentile(coarse_err_mm.flatten(), 90)
    print(f"[EVAL] Stage1 Results - Mean: {stage1_mean:.4f} mm, P50: {stage1_p50:.4f}, P90: {stage1_p90:.4f}")
    
    # Stage 2
    print(f"[EVAL] Running Stage2 refinement with PointNet2SurfaceRefiner...")
    refined_test = np.zeros_like(coarse_test)
    
    with torch.no_grad():
        for sample_idx in range(len(X_test)):
            pc_norm = X_test[sample_idx].T  # (MAX_POINTS, 3)
            gt_landmarks = Y_test_reshape[sample_idx]  # (9, 3)
            coarse_landmarks = coarse_test[sample_idx]  # (9, 3)
            
            for lm_idx in range(NUM_TARGET_POINTS):
                coarse = coarse_landmarks[lm_idx]
                
                # Extract patch
                dists = np.linalg.norm(pc_norm - coarse, axis=1)
                inside = np.where(dists < radius_use)[0]
                
                if inside.size == 0:
                    inside = np.argsort(dists)[:PATCH_POINTS]
                if inside.size < PATCH_POINTS:
                    repeat_idx = np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)
                    inside = np.concatenate([inside, repeat_idx])
                else:
                    inside = np.random.choice(inside, PATCH_POINTS, replace=False)
                
                patch = pc_norm[inside] - coarse  # Center-relative
                
                # Prepare input: (1, 3, PATCH_POINTS)
                patch_t = torch.from_numpy(patch.T[np.newaxis, :, :].astype(np.float32)).to(device)
                
                # Stage2 inference with real PointNet2SurfaceRefiner
                weights, delta_n_raw = model_stage2(patch_t)
                weights_np = weights[0].cpu().numpy()
                delta_n = delta_n_raw[0, 0].cpu().item()
                
                # Compute refined residual
                alpha = np.exp(weights_np) / (np.exp(weights_np).sum() + 1e-8)
                surface_pt = (alpha[:, None] * patch).sum(axis=0)
                
                # Get normal direction
                normal_mean = None
                if normals_test[sample_idx] is not None:
                    try:
                        patch_normals = normals_test[sample_idx][inside]
                        normal_mean = (alpha[:, None] * patch_normals).sum(axis=0)
                        normal_mean = normal_mean / (np.linalg.norm(normal_mean) + 1e-8)
                    except (IndexError, KeyError):
                        normal_mean = None
                
                if normal_mean is None:
                    normal_mean = np.array([0, 0, 1], dtype=np.float32)
                
                # Apply offset constraint
                offset_clamped = np.tanh(delta_n) * DELTA_MAX
                refined_residual = surface_pt + offset_clamped * normal_mean
                
                # Convert residual back to absolute landmark coordinates
                refined_test[sample_idx, lm_idx] = coarse + refined_residual
    
    # Compute Stage2 errors
    refined_err = np.linalg.norm(refined_test - Y_test_reshape, axis=2)
    refined_err_mm = refined_err * Scales_test[:, None]
    
    stage2_mean = refined_err_mm.mean()
    stage2_p50 = np.percentile(refined_err_mm.flatten(), 50)
    stage2_p90 = np.percentile(refined_err_mm.flatten(), 90)
    print(f"[EVAL] Stage2 Results - Mean: {stage2_mean:.4f} mm, P50: {stage2_p50:.4f}, P90: {stage2_p90:.4f}")
    
    improvement = stage1_mean - stage2_mean
    improvement_pct = (improvement / stage1_mean * 100) if stage1_mean > 0 else 0
    print(f"[EVAL] Improvement: {improvement:+.4f} mm ({improvement_pct:+.1f}%)")
    
    # Per-landmark
    landmark_names = [
        "L0-Glabella", "L1-Nasion", "L2-Rhinion", "L3-Nasal_Tip", "L4-Subnasale",
        "L5-Alare_R", "L6-Alare_L", "L7-Zygion_R", "L8-Zygion_L"
    ]
    
    print(f"\n[EVAL] Per-Landmark Results (mm):")
    print(f"{'Landmark':<20} {'Stage1':<12} {'Stage2':<12} {'Improvement':<15}")
    print(f"{'-'*60}")
    per_landmark_data = {}
    for lm_idx in range(NUM_TARGET_POINTS):
        s1_err = coarse_err_mm[:, lm_idx].mean()
        s2_err = refined_err_mm[:, lm_idx].mean()
        imp = s1_err - s2_err
        imp_pct = (imp / s1_err * 100) if s1_err > 0 else 0
        print(f"{landmark_names[lm_idx]:<20} {s1_err:>8.4f}    {s2_err:>8.4f}    {imp:+7.3f} ({imp_pct:+5.1f}%)")
        per_landmark_data[landmark_names[lm_idx]] = {
            "stage1_mean_mm": float(s1_err),
            "stage2_mean_mm": float(s2_err),
            "improvement_mm": float(imp),
            "improvement_pct": float(imp_pct)
        }
    
    # Save results
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_method": "Real PointNet2SurfaceRefiner Neural Network Inference",
        "note": "Using trained Stage1+Stage2 models from pointnet2_coarse_to_fine_surface_constrained.py",
        "test_samples": test_names,
        "test_sample_count": len(test_names),
        "stage1": {
            "mean_mm": float(stage1_mean),
            "p50_mm": float(stage1_p50),
            "p90_mm": float(stage1_p90)
        },
        "stage2": {
            "mean_mm": float(stage2_mean),
            "p50_mm": float(stage2_p50),
            "p90_mm": float(stage2_p90)
        },
        "improvement": {
            "mm": float(improvement),
            "pct": float(improvement_pct)
        },
        "per_landmark": per_landmark_data
    }
    
    results_path = os.path.join(ROOT_DIR, "results", "surface_constrained_stage2_real_network.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n[EVAL] Results saved: {results_path}\n")
    
    return results


def main():
    print(f"{'='*70}")
    print(f"[MAIN] PointNet2SurfaceRefiner Real Network Evaluation")
    print(f"{'='*70}\n")
    
    # Load data
    print(f"[MAIN] Loading test data...")
    X_test, Y_test, Scales_test, test_names, normals_test = load_data()
    print()
    
    # Load Stage1 model
    print(f"[MAIN] Loading Stage1 model...")
    stage1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
    model_stage1 = PointNet2RegMSG(
        output_dim=OUTPUT_DIM,
        normal_channel=False,
        dropout=0.4,
        sa1_radii=[0.1, 0.2, 0.4],
        sa2_radii=[0.2, 0.4, 0.8],
    ).to(device)
    
    try:
        model_stage1.load_state_dict(torch.load(stage1_path, map_location=device))
        print(f"[MAIN] [OK] Stage1 loaded\n")
    except Exception as e:
        print(f"[ERROR] Failed to load Stage1: {e}")
        return
    
    # Load Stage2 model
    print(f"[MAIN] Loading Stage2 model...")
    stage2_path = os.path.join(MODELS_DIR, "pointnet2_stage2_surface_best.pth")
    model_stage2 = PointNet2SurfaceRefiner().to(device)
    
    try:
        model_stage2.load_state_dict(torch.load(stage2_path, map_location=device))
        print(f"[MAIN] [OK] Stage2 loaded\n")
    except Exception as e:
        print(f"[ERROR] Failed to load Stage2: {e}")
        return
    
    # Evaluate
    radius_use = 0.3
    results = evaluate_stage2(model_stage1, model_stage2, X_test, Y_test, Scales_test, test_names, radius_use, normals_test)
    
    print(f"{'='*70}")
    print(f"[MAIN] Evaluation completed successfully!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
