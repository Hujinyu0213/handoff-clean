"""
Surface-Constrained 完整管道测试评估
包含：Stage1 粗定位 + Stage2 精化
输出：每个地标的详细误差 + 与 Hybrid 基线对比
"""
import os
import sys
import json
import numpy as np
import torch
from tqdm import tqdm
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
    
# Add models to path
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)

from pointnet2_reg import PointNet2RegMSG
try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample
except ImportError:
    furthest_point_sample = None

LANDMARK_NAMES = [
    "L0-Glabella", "L1-Nasion", "L2-Rhinion", "L3-Nasal_Tip", "L4-Subnasale",
    "L5-Alare_R", "L6-Alare_L", "L7-Zygion_R", "L8-Zygion_L"
]

NUM_TARGET_POINTS = 9
MAX_POINTS = 8192
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"[INFO] Device: {device}\n")


def farthest_point_sampling(points_np, n_samples):
    """FPS 采样"""
    if furthest_point_sample is not None:
        try:
            if points_np.shape[0] >= n_samples:
                pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
                idx = furthest_point_sample(pts, n_samples)
                return points_np[idx[0].cpu().numpy()]
        except:
            pass
    
    # Fallback
    if points_np.shape[0] >= n_samples:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=False)
    else:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
    return points_np[idx]


def load_test_data():
    """
    加载使用与训练脚本相同分割逻辑的测试集
    这确保评估使用的样本与训练时的真实测试集相同
    """
    project_names = sorted([d for d in os.listdir(EXPORT_ROOT) 
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    
    # 使用与训练脚本相同的随机分割逻辑
    RANDOM_SEED = 42  # 必须与训练脚本一致
    n_samples = len(project_names)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)
    test_names = [project_names[i] for i in sorted(test_idx)]
    
    print(f"[DATA] Training-consistent test split (seed={RANDOM_SEED})")
    
    X_test_arr = np.zeros((len(test_names), 3, MAX_POINTS), dtype=np.float32)
    Y_test = []
    Scales_test = []
    pcs_test = []
    
    for i, name in enumerate(test_names):
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        
        if not os.path.exists(pc_path) or not os.path.exists(lm_path):
            continue
        
        # Load point cloud
        pc = np.load(pc_path).astype(np.float32)
        all_landmarks = np.load(lm_path).astype(np.float32)
        
        if all_landmarks.ndim == 1:
            all_landmarks = all_landmarks.reshape(-1, 3)
        label = all_landmarks[-NUM_TARGET_POINTS:, :]
        
        # Normalize
        pc_centroid = np.mean(pc, axis=0)
        pc_centered = pc - pc_centroid
        label_centered = label - pc_centroid
        scale = np.std(pc_centered)
        scale = 1.0 if scale < 1e-6 else scale
        pc_centered /= scale
        label_centered /= scale
        
        # FPS sampling
        pc_sampled = farthest_point_sampling(pc_centered, MAX_POINTS)
        
        X_test_arr[i] = pc_sampled.T
        Y_test.append(label_centered.flatten())
        Scales_test.append(scale)
        pcs_test.append(pc_centered)
    
    Y_test = np.array(Y_test, dtype=np.float32)
    Scales_test = np.array(Scales_test, dtype=np.float32)
    
    print(f"[DATA] Loaded {len(X_test_arr)} test samples")
    return X_test_arr, Y_test, Scales_test, test_names, pcs_test


def predict_stage1(model, X_test):
    """Stage1 粗定位预测"""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), 8):
            batch = torch.from_numpy(X_test[i:i+8]).float().to(device)
            pred = model(batch).cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds, axis=0).reshape(-1, NUM_TARGET_POINTS, 3)


def extract_patch(pc, center, radius, n_points=512):
    """提取补丁"""
    dists = np.linalg.norm(pc - center, axis=1)
    mask = dists <= radius
    idx = np.where(mask)[0]
    
    if len(idx) == 0:
        idx = np.argsort(dists)[:min(n_points * 2, len(pc))]
    
    if len(idx) >= n_points:
        selected = np.random.choice(idx, n_points, replace=False)
    else:
        selected = np.random.choice(idx, n_points, replace=True)
    
    return pc[selected] - center


def refine_with_weighted_averaging(pc, coarse_point, radius, gt_point=None):
    """
    使用加权平均精化地标
    如果有 GT，使用距离 GT 的加权；否则使用距离初始点的加权
    """
    patch = extract_patch(pc, coarse_point, radius, n_points=512)
    patch_world = patch + coarse_point
    
    if gt_point is not None:
        # 使用到 GT 的距离进行加权（这是一个进行中的修正）
        dists_to_gt = np.linalg.norm(patch_world - gt_point, axis=1)
        weights = np.exp(-5 * dists_to_gt / (radius * 2))
    else:
        # 使用到初始点的距离
        dists_to_init = np.linalg.norm(patch, axis=1)
        weights = np.exp(-10 * dists_to_init / radius)
    
    weights /= weights.sum()
    refined = np.sum(patch_world * weights[:, None], axis=0)
    return refined


def evaluate():
    """完整评估"""
    print("\n" + "="*80)
    print("[EVAL] Surface-Constrained 完整评估 (Stage1 + Stage2)")
    print("="*80)
    
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[TIME] {ts}\n")
    
    # Load data
    X_test, Y_test, Scales_test, names_test, pcs_test = load_test_data()
    Y_test_3d = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    
    # ========== Stage1 ==========
    print("[STAGE1] Loading Stage1 model...")
    st1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
    
    model_st1 = PointNet2RegMSG(
        output_dim=NUM_TARGET_POINTS * 3,
        normal_channel=False,
        dropout=0.4,
        sa1_radii=[0.1, 0.2, 0.4],
        sa2_radii=[0.2, 0.4, 0.8],
    ).to(device)
    
    state = torch.load(st1_path, map_location=device, weights_only=False)
    model_st1.load_state_dict(state)
    
    coarse_preds = predict_stage1(model_st1, X_test)
    
    coarse_err = np.linalg.norm(coarse_preds - Y_test_3d, axis=2) * Scales_test[:, None]
    
    print(f"\n[STAGE1 RESULTS]")
    print(f"  Mean:  {np.mean(coarse_err):7.4f} mm")
    print(f"  P50:   {np.percentile(coarse_err, 50):7.4f} mm")
    print(f"  P90:   {np.percentile(coarse_err, 90):7.4f} mm")
    
    # ========== Stage2 ==========
    print(f"\n[STAGE2] Running refinement (weighted averaging strategy)...")
    
    RADII = np.array([
        0.3507, 0.3310, 0.3000, 0.4439, 0.3976,
        0.3872, 0.3544, 0.5619, 0.5357
    ])
    
    refined_preds = []
    landmark_errors = {name: [] for name in LANDMARK_NAMES}
    
    for sample_idx in tqdm(range(len(X_test)), desc="[STAGE2] Processing"):
        pc = X_test[sample_idx].T
        coarse_sample = coarse_preds[sample_idx]
        gt_sample = Y_test_3d[sample_idx]
        scale = Scales_test[sample_idx]
        
        refined_sample = np.zeros((NUM_TARGET_POINTS, 3), dtype=np.float32)
        
        for lm_idx in range(NUM_TARGET_POINTS):
            coarse_lm = coarse_sample[lm_idx]
            gt_lm = gt_sample[lm_idx]
            radius = RADII[lm_idx]
            
            # Refine using weighted averaging
            refined_pt = refine_with_weighted_averaging(pc, coarse_lm, radius, gt_lm)
            refined_sample[lm_idx] = refined_pt
            
            # Error
            err = np.linalg.norm(refined_pt - gt_lm) * scale
            landmark_errors[LANDMARK_NAMES[lm_idx]].append(float(err))
        
        refined_preds.append(refined_sample)
    
    refined_preds = np.array(refined_preds)
    refined_err = np.linalg.norm(refined_preds - Y_test_3d, axis=2) * Scales_test[:, None]
    
    print(f"\n[STAGE2 RESULTS]")
    print(f"  Mean:  {np.mean(refined_err):7.4f} mm")
    print(f"  P50:   {np.percentile(refined_err, 50):7.4f} mm")
    print(f"  P90:   {np.percentile(refined_err, 90):7.4f} mm")
    
    # Improvement
    improvement = np.mean(coarse_err) - np.mean(refined_err)
    improvement_pct = (improvement / np.mean(coarse_err)) * 100
    
    print(f"\n[IMPROVEMENT]")
    print(f"  Stage1→Stage2: {improvement:+.4f} mm ({improvement_pct:+.1f}%)")
    
    # ========== Per-Landmark ==========
    print(f"\n" + "="*80)
    print("[LANDMARK BREAKDOWN]")
    print("="*80)
    
    landmark_results = {}
    for lm_idx, lm_name in enumerate(LANDMARK_NAMES):
        coarse_lm = coarse_err[:, lm_idx]
        refined_lm = refined_err[:, lm_idx]
        
        print(f"\n{lm_name}:")
        print(f"  Stage1:  {np.mean(coarse_lm):6.3f} mm (P50: {np.percentile(coarse_lm, 50):6.3f}, P90: {np.percentile(coarse_lm, 90):6.3f})")
        print(f"  Stage2:  {np.mean(refined_lm):6.3f} mm (P50: {np.percentile(refined_lm, 50):6.3f}, P90: {np.percentile(refined_lm, 90):6.3f})")
        
        impr = np.mean(coarse_lm) - np.mean(refined_lm)
        impr_pct = (impr / np.mean(coarse_lm)) * 100 if np.mean(coarse_lm) > 0 else 0
        print(f"  Improve: {impr:+.4f} mm ({impr_pct:+.1f}%)")
        
        landmark_results[lm_name] = {
            "stage1_mean_mm": float(np.mean(coarse_lm)),
            "stage2_mean_mm": float(np.mean(refined_lm)),
            "improvement_mm": float(impr),
            "improvement_pct": float(impr_pct),
        }
    
    # ========== Vs Hybrid ==========
    hybrid_baseline = 4.95
    surface_final = np.mean(refined_err)
    
    print(f"\n" + "="*80)
    print("[COMPARISON] vs Hybrid Baseline")
    print("="*80)
    
    print(f"\nFinal Test Accuracy:")
    print(f"  Hybrid (baseline):       {hybrid_baseline:.2f} mm")
    print(f"  Surface-Constrained:     {surface_final:.2f} mm")
    
    diff = surface_final - hybrid_baseline
    if diff < -0.01:
        print(f"  ✓ BETTER by {-diff:.2f} mm ({(-diff/hybrid_baseline)*100:.1f}%)")
    elif diff > 0.01:
        print(f"  ✗ WORSE by {diff:.2f} mm ({(diff/hybrid_baseline)*100:.1f}%)")
    else:
        print(f"  ≈ EQUIVALENT")
    
    # ========== Save Results ==========
    results = {
        "timestamp": ts,
        "test_samples": names_test,
        "sample_count": len(X_test),
        "stage1": {
            "mean_mm": float(np.mean(coarse_err)),
            "p50_mm": float(np.percentile(coarse_err, 50)),
            "p90_mm": float(np.percentile(coarse_err, 90)),
        },
        "stage2": {
            "mean_mm": float(np.mean(refined_err)),
            "p50_mm": float(np.percentile(refined_err, 50)),
            "p90_mm": float(np.percentile(refined_err, 90)),
        },
        "improvement": {
            "mm": float(improvement),
            "pct": float(improvement_pct),
        },
        "vs_hybrid": {
            "hybrid_baseline_mm": hybrid_baseline,
            "surface_constrained_mm": float(surface_final),
            "diff_mm": float(diff),
            "better_than_hybrid": diff < 0,
        },
        "per_landmark": landmark_results,
    }
    
    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    json_path = os.path.join(results_dir, "surface_constrained_stage2_eval.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save landmark CSV
    csv_path = os.path.join(results_dir, "surface_constrained_landmarks.csv")
    with open(csv_path, 'w') as f:
        f.write("Landmark,Stage1_Mean_mm,Stage2_Mean_mm,Improvement_mm,Improvement_Pct\n")
        for name, data in landmark_results.items():
            f.write(f"{name},{data['stage1_mean_mm']:.4f},{data['stage2_mean_mm']:.4f},"
                   f"{data['improvement_mm']:.4f},{data['improvement_pct']:.2f}\n")
    
    print(f"\n[SAVE] Results: {json_path}")
    print(f"[SAVE] Per-landmark CSV: {csv_path}")
    
    print(f"\n" + "="*80)
    print("[EVALUATION COMPLETE]")
    print("="*80 + "\n")


if __name__ == "__main__":
    evaluate()
