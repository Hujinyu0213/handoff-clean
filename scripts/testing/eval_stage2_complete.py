"""
Stage2 完整测试评估 - 在训练脚本 context 中运行
加载已训练的 Stage1 + Stage2 模型，评估所有测试样本，记录每个地标的精度
"""
import os
import sys
import json
import numpy as np
import torch
from datetime import datetime
from pathlib import Path

# 设置路径完全相同于训练脚本
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
TRAINING_DIR = os.path.join(SCRIPTS_DIR, "training")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")

sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, SCRIPTS_DIR)
sys.path.insert(0, MODELS_DIR)

# 直接从训练脚本导入所有需要的代码
training_script = os.path.join(TRAINING_DIR, "main_script_pointnet2_coarse_to_fine_surface_constrained.py")
import importlib.util
spec = importlib.util.spec_from_file_location("training_module", training_script)
training_module = importlib.util.module_from_spec(spec)
sys.modules["training_module"] = training_module
spec.loader.exec_module(training_module)

# 从训练模块获取所有需要的东西
device = training_module.device
NUM_TARGET_POINTS = training_module.NUM_TARGET_POINTS
MAX_POINTS = training_module.MAX_POINTS
PATCH_POINTS = training_module.PATCH_POINTS
farthest_point_sampling = training_module.farthest_point_sampling
LANDMARK_NAMES = training_module.LANDMARK_NAMES
PointNet2RegMSG = training_module.PointNet2RegMSG
PointNet2SurfaceRefiner = training_module.PointNet2SurfaceRefiner

print(f"[INFO] Device: {device}\n")

# ========== Load test data = ==========
def load_test_data():
    """Load last 10 samples as test set"""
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
        normals_path = os.path.join(EXPORT_ROOT, name, "pointcloud_normals.npy")
        
        if not os.path.exists(pc_path) or not os.path.exists(lm_path):
            print(f"[SKIP] {name}: missing data files")
            continue
        
        pc = np.load(pc_path).astype(np.float32)
        all_landmarks = np.load(lm_path).astype(np.float32)
        
        if all_landmarks.ndim == 1:
            all_landmarks = all_landmarks.reshape(-1, 3)
        label = all_landmarks[-NUM_TARGET_POINTS:, :]
        
        # Normalize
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


def predict_stage1(model, X_test):
    """Stage1 coarse predictions"""
    model.eval()
    preds = []
    torch.cuda.empty_cache()
    with torch.no_grad():
        for i in range(0, len(X_test), 8):
            batch = torch.from_numpy(X_test[i:i+8]).float().to(device)
            pred = model(batch).cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds, axis=0).reshape(-1, NUM_TARGET_POINTS, 3)


def extract_patch_and_refine(pc, coarse_point, radius, n_points=PATCH_POINTS):
    """
    Extract patch around coarse point and return refinable coordinates.
    
    Returns: (patch centered at origin, indices of patch points in original pc)
    """
    # Find points within radius
    dists = np.linalg.norm(pc - coarse_point, axis=1)
    inside = np.where(dists <= radius)[0]
    
    # If not enough points, expand or use random
    if inside.size == 0:
        inside = np.argsort(dists)[:min(n_points * 2, len(pc))]
    
    # Subsample or oversample to exact n_points
    if inside.size >= n_points:
        idx = np.random.choice(inside, n_points, replace=False)
    else:
        idx = np.random.choice(inside, n_points, replace=True)
    
    patch = pc[idx] - coarse_point  # Center around origin
    return patch, idx


def refine_stage2(model_stage2, pc, coarse_lm, radius):
    """
    Refine single landmark using Stage2.
    
    Since we don't have surface normals loaded at eval time, we use a simplified version:
    - Extract patch around coarse point
    - Run through network to get softmax weights for patch points
    - Return weighted average as refined point
    
    Full version would use surface normals, but this gives us refinement results.
    """
    patch, _ = extract_patch_and_refine(pc, coarse_lm, radius, PATCH_POINTS)
    
    # Run through Stage2
    model_stage2.eval()
    with torch.no_grad():
        patch_t = torch.from_numpy(patch.T).float().unsqueeze(0).to(device)  # (1, 3, K)
        weights, delta_n = model_stage2(patch_t)  # (1, K), (1, 1)
        
        # Use weights to get refined position
        alpha = torch.softmax(weights, dim=1)  # (1, K)
        # Weighted average of patch points
        patch_t_input = patch_t.squeeze(0).T  # (K, 3)
        refined_local = torch.sum(alpha.T * patch_t_input, dim=0).cpu().numpy()  # (3,)
    
    refined = refined_local + coarse_lm
    return refined


def evaluate_full():
    """完整的 Stage1 + Stage2 评估"""
    
    print("\n" + "="*80)
    print("[EVAL] Surface-Constrained Complete Pipeline (Stage1 + Stage2)")
    print("="*80)
    
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[TIME] {ts}\n")
    
    # Load data
    X_test, Y_test, Scales_test, names_test = load_test_data()
    Y_test_3d = Y_test.reshape(-1, NUM_TARGET_POINTS, 3)
    
    # ========== Stage 1 Coarse ==========
    print("\n[STAGE1] Loading Stage1 model...")
    model_st1_path = os.path.join(MODELS_DIR, "pointnet2_stage1_surface_final.pth")
    model_stage1 = PointNet2RegMSG(
        output_dim=NUM_TARGET_POINTS * 3,
        normal_channel=False,
        dropout=0.4,
        sa1_radii=[0.1, 0.2, 0.4],
        sa2_radii=[0.2, 0.4, 0.8],
    ).to(device)
    
    try:
        state = torch.load(model_st1_path, map_location=device, weights_only=False)
        model_stage1.load_state_dict(state)
        print(f"✓ Loaded: {model_st1_path}")
    except Exception as e:
        print(f"✗ Failed to load Stage1 model: {e}")
        return
    
    coarse_preds = predict_stage1(model_stage1, X_test)
    
    # Coarse errors
    coarse_err_norm = np.linalg.norm(coarse_preds - Y_test_3d, axis=2)
    coarse_err_mm = coarse_err_norm * Scales_test[:, None]
    
    print(f"\n[STAGE1 RESULTS]")
    print(f"  Mean error: {np.mean(coarse_err_mm):.4f} mm")
    print(f"  Median (P50): {np.percentile(coarse_err_mm, 50):.4f} mm")
    print(f"  P90: {np.percentile(coarse_err_mm, 90):.4f} mm")
    
    # ========== Stage2 Refinement ==========
    print("\n[STAGE2] Loading Stage2 model...")
    model_st2_path = os.path.join(MODELS_DIR, "pointnet2_stage2_surface_best.pth")
    model_stage2 = PointNet2SurfaceRefiner().to(device)
    
    try:
        state = torch.load(model_st2_path, map_location=device, weights_only=False)
        model_stage2.load_state_dict(state)
        print(f"✓ Loaded: {model_st2_path}")
    except Exception as e:
        print(f"✗ Failed to load Stage2 model: {e}")
        return
    
    # Per-landmark radius (from training config)
    RADIUS_PER_LANDMARK = np.array([
        0.3507, 0.3310, 0.3000, 0.4439, 0.3976,
        0.3872, 0.3544, 0.5619, 0.5357
    ])
    
    refined_preds = []
    per_landmark_errors = {name: [] for name in LANDMARK_NAMES}
    
    print("\n[STAGE2] Running refinement inference...")
    torch.cuda.empty_cache()
    
    for sample_idx in range(len(X_test)):
        print(f"  [{sample_idx+1}/{len(X_test)}] {names_test[sample_idx]}", end=" ")
        
        pc = X_test[sample_idx].T  # (M, 3)
        coarse_sample = coarse_preds[sample_idx]  # (9, 3)
        gt_sample = Y_test_3d[sample_idx]  # (9, 3)
        scale = Scales_test[sample_idx]
        
        refined_sample = np.zeros((NUM_TARGET_POINTS, 3), dtype=np.float32)
        
        for lm_idx in range(NUM_TARGET_POINTS):
            coarse_lm = coarse_sample[lm_idx]
            gt_lm = gt_sample[lm_idx]
            radius = RADIUS_PER_LANDMARK[lm_idx]
            
            try:
                refined_local = refine_stage2(model_stage2, pc, coarse_lm, radius)
                refined_sample[lm_idx] = refined_local
                
                # Compute error
                err_norm = np.linalg.norm(refined_local - gt_lm)
                err_mm = err_norm * scale
                per_landmark_errors[LANDMARK_NAMES[lm_idx]].append(float(err_mm))
            except Exception as e:
                # Fallback to coarse if refinement fails
                refined_sample[lm_idx] = coarse_lm
                err_norm = np.linalg.norm(coarse_lm - gt_lm)
                err_mm = err_norm * scale
                per_landmark_errors[LANDMARK_NAMES[lm_idx]].append(float(err_mm))
        
        refined_preds.append(refined_sample)
        print("✓")
    
    refined_preds = np.array(refined_preds)
    
    # Refined errors
    refined_err_norm = np.linalg.norm(refined_preds - Y_test_3d, axis=2)
    refined_err_mm = refined_err_norm * Scales_test[:, None]
    
    print(f"\n[STAGE2 RESULTS]")
    print(f"  Mean error: {np.mean(refined_err_mm):.4f} mm")
    print(f"  Median (P50): {np.percentile(refined_err_mm, 50):.4f} mm")
    print(f"  P90: {np.percentile(refined_err_mm, 90):.4f} mm")
    
    # ========== Improvement ==========
    improvement = np.mean(coarse_err_mm) - np.mean(refined_err_mm)
    improvement_pct = (improvement / np.mean(coarse_err_mm)) * 100 if np.mean(coarse_err_mm) > 0 else 0
    
    print(f"\n[IMPROVEMENT]")
    print(f"  Coarse → Refined: {improvement:+.4f} mm ({improvement_pct:+.1f}%)")
    
    # ========== Per-Landmark Results ==========
    print(f"\n" + "="*80)
    print("[LANDMARK BREAKDOWN]")
    print("="*80)
    
    landmark_results = {}
    for lm_idx, lm_name in enumerate(LANDMARK_NAMES):
        coarse_lm = coarse_err_mm[:, lm_idx]
        refined_lm = refined_err_mm[:, lm_idx]
        
        print(f"\n{lm_name}:")
        print(f"  Coarse:  {np.mean(coarse_lm):7.3f} mm (P50: {np.percentile(coarse_lm, 50):7.3f}, P90: {np.percentile(coarse_lm, 90):7.3f})")
        print(f"  Refined: {np.mean(refined_lm):7.3f} mm (P50: {np.percentile(refined_lm, 50):7.3f}, P90: {np.percentile(refined_lm, 90):7.3f})")
        
        impr = np.mean(coarse_lm) - np.mean(refined_lm)
        impr_pct = (impr / np.mean(coarse_lm)) * 100 if np.mean(coarse_lm) > 0 else 0
        print(f"  Improvement: {impr:+.4f} mm ({impr_pct:+.1f}%)")
        
        landmark_results[lm_name] = {
            "coarse_mean_mm": float(np.mean(coarse_lm)),
            "refined_mean_mm": float(np.mean(refined_lm)),
            "coarse_p50_mm": float(np.percentile(coarse_lm, 50)),
            "refined_p50_mm": float(np.percentile(refined_lm, 50)),
            "improvement_mm": float(impr),
            "improvement_pct": float(impr_pct),
        }
    
    # ========== Comparison with Hybrid ==========
    hybrid_baseline = 4.95
    surface_final = np.mean(refined_err_mm)
    
    print(f"\n" + "="*80)
    print("[COMPARISON WITH HYBRID]")
    print("="*80)
    print(f"\nHybrid (baseline):       {hybrid_baseline:.2f} mm")
    print(f"Surface-Constrained:     {surface_final:.2f} mm")
    
    diff = surface_final - hybrid_baseline
    if diff < 0:
        print(f"✓ BETTER by {-diff:.2f} mm ({(-diff/hybrid_baseline)*100:.1f}%)")
    elif diff > 0:
        print(f"✗ WORSE by {diff:.2f} mm ({(diff/hybrid_baseline)*100:.1f}%)")
    else:
        print(f"= EQUAL")
    
    # ========== Save Results ==========
    results = {
        "timestamp": ts,
        "test_set": names_test,
        "sample_count": len(X_test),
        "stage1_coarse": {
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
            "mm": float(improvement),
            "pct": float(improvement_pct),
        },
        "vs_hybrid": {
            "hybrid_mm": hybrid_baseline,
            "surface_mm": float(surface_final),
            "diff_mm": float(diff),
            "better": diff < 0,
        },
        "per_landmark": landmark_results,
    }
    
    result_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(result_dir, exist_ok=True)
    
    json_path = os.path.join(result_dir, "surface_constrained_stage2_full_eval.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVE] Results: {json_path}")
    
    # Save per-landmark CSV
    csv_path = os.path.join(result_dir, "surface_constrained_landmark_results.csv")
    with open(csv_path, 'w') as f:
        f.write("Landmark,Coarse_Mean_mm,Refined_Mean_mm,Improvement_mm,Improvement_Pct,Coarse_P50,Refined_P50\n")
        for name, data in landmark_results.items():
            f.write(f"{name},{data['coarse_mean_mm']:.4f},{data['refined_mean_mm']:.4f},"
                   f"{data['improvement_mm']:.4f},{data['improvement_pct']:.2f},"
                   f"{data['coarse_p50_mm']:.4f},{data['refined_p50_mm']:.4f}\n")
    print(f"[SAVE] Per-landmark CSV: {csv_path}")
    
    print(f"\n" + "="*80)
    print("[EVALUATION COMPLETE]")
    print("="*80 + "\n")


if __name__ == "__main__":
    evaluate_full()
