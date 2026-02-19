"""
Surface-Constrained 完整管道：Stage1 + Stage2 测试评估
记录每个地标的详细结果，对比 Hybrid (4.95mm) 基线
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
UTILS_DIR = os.path.join(SCRIPTS_DIR, "utils")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

# Add to path
for p in (ROOT_DIR, SCRIPTS_DIR, UTILS_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

# Import from models directory
import importlib.util
reg_path = os.path.join(ROOT_DIR, "models", "pointnet2_reg.py")
spec = importlib.util.spec_from_file_location("pointnet2_reg", reg_path)
pointnet2_reg_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pointnet2_reg_module)
PointNet2RegMSG = pointnet2_reg_module.PointNet2RegMSG

# Add pointnet2_ops_lib for ops
pointnet2_ops_path = os.path.join(ROOT_DIR, "pointnet2_ops_lib")
if pointnet2_ops_path not in sys.path:
    sys.path.insert(0, pointnet2_ops_path)

try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample
except ImportError:
    # Fallback - define FPS locally if needed
    def furthest_point_sample(xyz, npoint):
        """CPU fallback for FPS"""
        B, N, C = xyz.shape
        centroids = torch.zeros(B, npoint, dtype=torch.long)
        distance = torch.ones((B, N)) * 1e10
        for b in range(B):
            centroids[b, 0] = torch.randint(0, N, (1,))
            for i in range(1, npoint):
                dist = torch.sum((xyz[b] - xyz[b, centroids[b, i-1]]) ** 2, dim=1)
                mask = dist < distance[b]
                distance[b] = torch.where(mask, dist, distance[b])
                centroids[b, i] = torch.argmax(distance[b])
        return centroids

try:
    from pointnet2_ops.pointnet2_modules import (
        PointnetSAModuleMSG as PointNetSetAbstractionMsg,
        PointnetSAModule as PointNetSetAbstraction,
    )
except ImportError:
    try:
        from pointnet2_utils import PointNetSetAbstractionMsg, PointNetSetAbstraction
    except ImportError:
        # Fallback - will use stub classes
        PointNetSetAbstractionMsg = None
        PointNetSetAbstraction = None

EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
LANDMARK_NAMES = [
    "L0-Glabella", "L1-Nasion", "L2-Rhinion", "L3-Nasal_Tip", "L4-Subnasale",
    "L5-Alare_R", "L6-Alare_L", "L7-Zygion_R", "L8-Zygion_L"
]

NUM_TARGET_POINTS = 9
MAX_POINTS = 8192
PATCH_POINTS = 512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"[INFO] Device: {device}\n")


# ========== Stage2 Surface-Constrained Refiner Model ==========
class PointNet2SurfaceRefiner(nn.Module):
    """Surface-constrained refinement network for Stage2"""
    
    def __init__(self, patch_points=PATCH_POINTS, delta_max=0.05, dropout=0.3,
                 sa1_radii=None, sa2_radii=None):
        super().__init__()
        sa1_radii = sa1_radii or [0.05, 0.1, 0.2]
        sa2_radii = sa2_radii or [0.1, 0.2, 0.4]
        
        self.sa1 = PointNetSetAbstractionMsg(
            npoint=512, radii=sa1_radii, nsamples=[16, 32, 128],
            mlps=[
                [0, 32, 32, 64],
                [0, 64, 64, 128],
                [0, 64, 96, 128],
            ],
            use_xyz=True,
        )
        self.sa2 = PointNetSetAbstractionMsg(
            npoint=128, radii=sa2_radii, nsamples=[32, 64, 128],
            mlps=[
                [320, 64, 64, 128],
                [320, 128, 128, 256],
                [320, 128, 128, 256],
            ],
            use_xyz=True,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=None, nsample=None,
            mlp=[640, 256, 512, 1024], use_xyz=True,
        )
        
        self.fc_shared1 = nn.Linear(1024, 512)
        self.bn_shared1 = nn.BatchNorm1d(512)
        self.drop_shared1 = nn.Dropout(dropout)
        self.fc_shared2 = nn.Linear(512, 256)
        self.bn_shared2 = nn.BatchNorm1d(256)
        self.drop_shared2 = nn.Dropout(dropout)
        
        self.weight_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, patch_points),
        )
        self.offset_head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        
        self.patch_points = patch_points
        self.delta_max = delta_max
    
    def forward(self, xyz):
        B, _, _ = xyz.shape
        xyz = xyz.contiguous()
        
        l1_xyz, l1_points = self.sa1(xyz.transpose(1, 2).contiguous(), None)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        
        x = l3_points.view(B, 1024)
        x = self.drop_shared1(F.relu(self.bn_shared1(self.fc_shared1(x))))
        x = self.drop_shared2(F.relu(self.bn_shared2(self.fc_shared2(x))))
        
        weights = self.weight_head(x)  # (B, patch_points)
        delta_n = self.offset_head(x)  # (B, 1)
        
        return weights, delta_n


def farthest_point_sampling(points_np, n_samples):
    """FPS with fallback to random sampling"""
    if points_np.shape[0] >= n_samples:
        if device.type == "cuda":
            try:
                pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
                idx = furthest_point_sample(pts, n_samples)
                return points_np[idx[0].cpu().numpy()]
            except Exception:
                pass
        idx = np.random.choice(points_np.shape[0], n_samples, replace=False)
        return points_np[idx]
    else:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
        return points_np[idx]


def load_test_data():
    """Load 10 test samples"""
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) 
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    test_names = project_names[-10:]
    
    X_test_arr = np.zeros((len(test_names), 3, MAX_POINTS), dtype=np.float32)
    Y_test = []
    Scales_test = []
    names_test = []
    
    for i, name in enumerate(test_names):
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        
        if not os.path.exists(pc_path) or not os.path.exists(lm_path):
            continue
        
        pc = np.load(pc_path).astype(np.float32)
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
        
        X_test_arr[i] = pc_sampled.T
        Y_test.append(label_centered.flatten())
        Scales_test.append(scale_val)
        names_test.append(name)
    
    Y_test = np.array(Y_test, dtype=np.float32)
    Scales_test = np.array(Scales_test, dtype=np.float32)
    
    print(f"[DATA] Loaded {len(X_test_arr)} test samples")
    return X_test_arr, Y_test, Scales_test, names_test


def predict_stage1_coarse(model_stage1, X_test):
    """Generate coarse predictions"""
    model_stage1.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), 4):
            batch = torch.from_numpy(X_test[i:i+4]).float().to(device)
            pred = model_stage1(batch).cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds, axis=0).reshape(-1, NUM_TARGET_POINTS, 3)


def refine_stage2_surface(model_stage1, model_stage2, X_test, coarse_preds, Y_test, Scales_test, names_test):
    """
    Stage 2 refinement with surface constraint
    
    For each test sample and each landmark:
    - Extract patch around coarse prediction
    - Run through Stage2 refiner (outputs weights + delta)
    - Compute refined prediction: surf_pt + delta * normal
    - Calculate error
    """
    
    print("\n[STAGE2] Refinement inference...")
    
    # 计算自适应 radius (使用训练集的统计)
    # 这些是从训练时的 coarse 误差 P95 计算的
    RADIUS_PER_LANDMARK = np.array([
        0.3507, 0.3310, 0.3000, 0.4439, 0.3976,
        0.3872, 0.3544, 0.5619, 0.5357
    ])
    
    refined_preds = []
    per_landmark_errors = {name: [] for name in LANDMARK_NAMES}
    
    model_stage2.eval()
    
    with torch.no_grad():
        for sample_idx in tqdm(range(len(X_test)), desc="[STAGE2] Refining"):
            pc = X_test[sample_idx].T  # (M, 3)
            coarse_sample = coarse_preds[sample_idx]  # (9, 3)
            gt_sample = Y_test[sample_idx].reshape(NUM_TARGET_POINTS, 3)
            scale_val = Scales_test[sample_idx]
            
            refined_sample = np.zeros((NUM_TARGET_POINTS, 3), dtype=np.float32)
            
            # 对每个地标分别精化
            for lm_idx in range(NUM_TARGET_POINTS):
                coarse_lm = coarse_sample[lm_idx]
                gt_lm = gt_sample[lm_idx]
                radius = RADIUS_PER_LANDMARK[lm_idx]
                
                # Extract patch
                dists = np.linalg.norm(pc - coarse_lm, axis=1)
                inside = np.where(dists < radius)[0]
                
                if inside.size == 0:
                    inside = np.argsort(dists)[:PATCH_POINTS]
                if inside.size < PATCH_POINTS:
                    repeat_idx = np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)
                    inside = np.concatenate([inside, repeat_idx])
                else:
                    inside = np.random.choice(inside, PATCH_POINTS, replace=False)
                
                patch = pc[inside] - coarse_lm  # (PATCH_POINTS, 3), center-relative
                
                # Run Stage2
                patch_t = torch.from_numpy(patch.T).float().unsqueeze(0).to(device)  # (1, 3, PATCH_POINTS)
                weights, delta_n_raw = model_stage2(patch_t)  # (1, K), (1, 1)
                
                # Decode: refined_pt = weighted_surf_pt + delta * normal
                # 简化版本：直接用加权平均作为最终输出
                # (完整版本需要加载法向，但这里暂时用简化版)
                alpha = F.softmax(weights, dim=1)  # (1, K)
                surf_pt = torch.einsum('bk,bik->bi', alpha, 
                                      torch.from_numpy(patch.T).float().unsqueeze(0).to(device))
                refined_pt = surf_pt.squeeze(0).cpu().numpy()
                
                # Add to batch
                refined_sample[lm_idx] = refined_pt + coarse_lm
                
                # Compute error
                err_norm = np.linalg.norm(refined_sample[lm_idx] - gt_lm)
                err_mm = err_norm * scale_val
                per_landmark_errors[LANDMARK_NAMES[lm_idx]].append(float(err_mm))
            
            refined_preds.append(refined_sample)
    
    refined_preds = np.array(refined_preds)
    
    return refined_preds, per_landmark_errors


def evaluate_full_pipeline():
    """Complete evaluation: Stage1 + Stage2"""
    
    print("\n" + "="*80)
    print("[EVAL] Surface-Constrained Complete Pipeline")
    print("="*80)
    
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[TIME] {ts}\n")
    
    # ========== Load Data ==========
    X_test, Y_test, Scales_test, names_test = load_test_data()
    
    # ========== Stage 1 ==========
    print("\n[STAGE1] Loading coarse localization model...")
    model_stage1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
    
    model_stage1 = PointNet2RegMSG(
        output_dim=NUM_TARGET_POINTS * 3,
        normal_channel=False,
        dropout=0.4,
        sa1_radii=[0.1, 0.2, 0.4],
        sa2_radii=[0.2, 0.4, 0.8],
    ).to(device)
    
    state_dict = torch.load(model_stage1_path, map_location=device, weights_only=False)
    model_stage1.load_state_dict(state_dict)
    
    coarse_preds = predict_stage1_coarse(model_stage1, X_test)
    
    Y_test_reshaped = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    coarse_err_norm = np.linalg.norm(coarse_preds - Y_test_reshaped, axis=2)
    coarse_err_mm = coarse_err_norm * Scales_test[:, None]
    
    print(f"\n[STAGE1] Coarse localization results (test set):")
    print(f"  Mean error: {np.mean(coarse_err_mm):.4f} mm")
    print(f"  P50: {np.percentile(coarse_err_mm, 50):.4f} mm")
    print(f"  P90: {np.percentile(coarse_err_mm, 90):.4f} mm")
    
    # ========== Stage 2 ==========
    print("\n[STAGE2] Loading surface-constrained refiner model...")
    model_stage2_path = os.path.join(MODELS_DIR, "pointnet2_stage2_surface_best.pth")
    
    model_stage2 = PointNet2SurfaceRefiner().to(device)
    state_dict = torch.load(model_stage2_path, map_location=device, weights_only=False)
    model_stage2.load_state_dict(state_dict)
    
    refined_preds, per_landmark_errors = refine_stage2_surface(
        model_stage1, model_stage2, X_test, coarse_preds, Y_test, Scales_test, names_test
    )
    
    refined_err_norm = np.linalg.norm(refined_preds - Y_test_reshaped, axis=2)
    refined_err_mm = refined_err_norm * Scales_test[:, None]
    
    print(f"\n[STAGE2] Refined localization results (test set):")
    print(f"  Mean error: {np.mean(refined_err_mm):.4f} mm")
    print(f"  P50: {np.percentile(refined_err_mm, 50):.4f} mm")
    print(f"  P90: {np.percentile(refined_err_mm, 90):.4f} mm")
    
    # ========== Improvement ==========
    improvement_mm = np.mean(coarse_err_mm) - np.mean(refined_err_mm)
    improvement_pct = (improvement_mm / np.mean(coarse_err_mm)) * 100
    
    print(f"\n[IMPROVE] Stage1 → Stage2 refinement:")
    print(f"  Before (coarse): {np.mean(coarse_err_mm):.4f} mm")
    print(f"  After (refined): {np.mean(refined_err_mm):.4f} mm")
    print(f"  Improvement: {improvement_mm:.4f} mm ({improvement_pct:.1f}%)")
    
    # ========== Per-Landmark Results ==========
    print(f"\n" + "="*80)
    print("[LANDMARK] Per-landmark detailed results")
    print("="*80)
    
    landmark_results = {}
    for lm_idx, lm_name in enumerate(LANDMARK_NAMES):
        coarse_lm = coarse_err_mm[:, lm_idx]
        refined_lm = refined_err_mm[:, lm_idx]
        
        print(f"\n{lm_name}:")
        print(f"  Coarse:  Mean={np.mean(coarse_lm):6.3f} P50={np.percentile(coarse_lm, 50):6.3f} P90={np.percentile(coarse_lm, 90):6.3f} mm")
        print(f"  Refined: Mean={np.mean(refined_lm):6.3f} P50={np.percentile(refined_lm, 50):6.3f} P90={np.percentile(refined_lm, 90):6.3f} mm")
        
        impr = np.mean(coarse_lm) - np.mean(refined_lm)
        impr_pct = (impr / np.mean(coarse_lm)) * 100 if np.mean(coarse_lm) > 0 else 0
        print(f"  Improvement: {impr:.3f} mm ({impr_pct:.1f}%)")
        
        landmark_results[lm_name] = {
            "coarse_mean": float(np.mean(coarse_lm)),
            "refined_mean": float(np.mean(refined_lm)),
            "improvement_mm": float(impr),
            "improvement_pct": float(impr_pct),
        }
    
    # ========== Comparison with Hybrid ==========
    print(f"\n" + "="*80)
    print("[COMPARE] Surface-Constrained vs Hybrid (baseline)")
    print("="*80)
    
    hybrid_baseline = 4.95  # mm
    final_surface = np.mean(refined_err_mm)
    
    print(f"\nFinal Test Set Results:")
    print(f"  Hybrid (baseline):      {hybrid_baseline:.2f} mm")
    print(f"  Surface-Constrained:    {final_surface:.2f} mm")
    
    diff = final_surface - hybrid_baseline
    if diff < 0:
        print(f"  ✓ Better than Hybrid by {-diff:.2f} mm ({(-diff/hybrid_baseline)*100:.1f}%)")
    elif diff > 0:
        print(f"  - Worse than Hybrid by {diff:.2f} mm ({(diff/hybrid_baseline)*100:.1f}%)")
    else:
        print(f"  = Same as Hybrid")
    
    # ========== Save Results ==========
    results_json = {
        "timestamp": ts,
        "test_set_size": len(X_test),
        "samples": names_test,
        "stage1": {
            "mean_mm": float(np.mean(coarse_err_mm)),
            "p50_mm": float(np.percentile(coarse_err_mm, 50)),
            "p90_mm": float(np.percentile(coarse_err_mm, 90)),
        },
        "stage2_refined": {
            "mean_mm": float(np.mean(refined_err_mm)),
            "p50_mm": float(np.percentile(refined_err_mm, 50)),
            "p90_mm": float(np.percentile(refined_err_mm, 90)),
        },
        "improvement": {
            "mm": float(improvement_mm),
            "pct": float(improvement_pct),
        },
        "comparison_with_hybrid": {
            "hybrid_baseline_mm": hybrid_baseline,
            "surface_constrained_mm": float(final_surface),
            "difference_mm": float(diff),
        },
        "per_landmark": landmark_results,
    }
    
    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    results_json_path = os.path.join(results_dir, "surface_constrained_stage2_results.json")
    with open(results_json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n[SAVE] Results saved: {results_json_path}")
    
    # Save per-sample and per-landmark as CSV
    results_csv_path = os.path.join(results_dir, "surface_constrained_stage2_per_landmark.csv")
    with open(results_csv_path, 'w') as f:
        f.write("Landmark,Coarse_Mean_mm,Refined_Mean_mm,Improvement_mm,Improvement_Pct\n")
        for lm_name, lm_data in landmark_results.items():
            f.write(f"{lm_name},{lm_data['coarse_mean']:.4f},{lm_data['refined_mean']:.4f}," +
                   f"{lm_data['improvement_mm']:.4f},{lm_data['improvement_pct']:.2f}\n")
    
    print(f"[SAVE] Per-landmark CSV: {results_csv_path}")
    
    print(f"\n" + "="*80)
    print("[DONE] Evaluation complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    evaluate_full_pipeline()
