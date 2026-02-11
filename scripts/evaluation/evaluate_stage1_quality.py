"""
Evaluate Stage 1 Model Quality
Analyzes prediction accuracy, stability, and per-landmark performance
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from models.pointnet2_reg import PointNet2RegMSG

# ============================================================================
# Configuration
# ============================================================================
EXPORT_ROOT = r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\data\pointcloud'
MODEL_PATH = r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\models\pointnet2_stage1_final.pth'

NUM_POINTS = 8192
NUM_TARGET_POINTS = 9
OUTPUT_DIM = NUM_TARGET_POINTS * 3
RANDOM_SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Landmark names (last 9 of 21)
LANDMARK_NAMES = [
    'Glabella', 'Nasion', 'Rhinion', 'Nasal Tip',
    'Subnasale', 'Alare (R)', 'Alare (L)', 
    'Zygion (R)', 'Zygion (L)'
]

# ============================================================================
# Dataset
# ============================================================================
class PointCloudDataset(Dataset):
    def __init__(self, root_dir, num_points=8192, use_fps=True):
        self.root_dir = root_dir
        self.num_points = num_points
        self.use_fps = use_fps
        self.samples = []
        
        # Load all samples
        for name in os.listdir(root_dir):
            path = os.path.join(root_dir, name)
            if os.path.isdir(path):
                pc_file = os.path.join(path, 'pointcloud_full.npy')
                lm_file = os.path.join(path, 'nose_landmarks.npy')
                if os.path.exists(pc_file) and os.path.exists(lm_file):
                    self.samples.append({
                        'name': name,
                        'pc_path': pc_file,
                        'lm_path': lm_file
                    })
        
        print(f"Loaded {len(self.samples)} samples from {root_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load data
        pc = np.load(sample['pc_path']).astype(np.float32)
        lms = np.load(sample['lm_path']).astype(np.float32)
        
        # Take last 9 landmarks
        last9 = lms[-9:]
        
        # FPS or random sampling
        if self.use_fps and pc.shape[0] > self.num_points:
            pc = self.farthest_point_sample(pc, self.num_points)
        else:
            if pc.shape[0] > self.num_points:
                indices = np.random.choice(pc.shape[0], self.num_points, replace=False)
                pc = pc[indices]
            elif pc.shape[0] < self.num_points:
                indices = np.random.choice(pc.shape[0], self.num_points, replace=True)
                pc = pc[indices]
        
        # Normalize point cloud
        pc_center = np.mean(pc, axis=0)
        pc_centered = pc - pc_center
        pc_std = np.std(pc_centered)
        if pc_std < 1e-6:
            pc_std = 1.0
        pc_normalized = pc_centered / pc_std
        
        # Normalize landmarks with same parameters
        lms_centered = last9 - pc_center
        lms_normalized = lms_centered / pc_std
        
        return {
            'pc': torch.from_numpy(pc_normalized.T),  # (3, N)
            'landmarks': torch.from_numpy(lms_normalized.flatten()),  # (27,)
            'pc_center': torch.from_numpy(pc_center),
            'pc_std': torch.tensor(pc_std),
            'name': sample['name']
        }
    
    @staticmethod
    def farthest_point_sample(points, num_samples):
        N, D = points.shape
        centroids = np.zeros(num_samples, dtype=np.int32)
        distances = np.ones(N) * 1e10
        farthest = np.random.randint(0, N)
        
        for i in range(num_samples):
            centroids[i] = farthest
            centroid = points[farthest, :]
            dist = np.sum((points - centroid) ** 2, axis=1)
            mask = dist < distances
            distances[mask] = dist[mask]
            farthest = np.argmax(distances)
        
        return points[centroids]

# ============================================================================
# Evaluation Functions
# ============================================================================
def evaluate_model(model, dataloader, device):
    """Evaluate model and return detailed metrics"""
    model.eval()
    
    all_errors = []
    per_landmark_errors = [[] for _ in range(NUM_TARGET_POINTS)]
    all_predictions = []
    all_targets = []
    sample_names = []
    
    with torch.no_grad():
        for batch in dataloader:
            pc = batch['pc'].to(device)
            targets = batch['landmarks'].to(device)
            pc_std = batch['pc_std'].to(device)
            
            # Forward pass
            preds = model(pc)
            
            # Reshape
            preds = preds.view(-1, NUM_TARGET_POINTS, 3)
            targets = targets.view(-1, NUM_TARGET_POINTS, 3)
            
            # Compute L2 error in mm
            errors = torch.sqrt(torch.sum((preds - targets) ** 2, dim=2))  # (B, 9)
            errors_mm = errors * pc_std.view(-1, 1)
            
            all_errors.append(errors_mm.cpu().numpy())
            all_predictions.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            sample_names.extend(batch['name'])
            
            # Per-landmark errors
            for i in range(NUM_TARGET_POINTS):
                per_landmark_errors[i].append(errors_mm[:, i].cpu().numpy())
    
    # Concatenate all batches
    all_errors = np.concatenate(all_errors, axis=0)  # (N, 9)
    all_predictions = np.concatenate(all_predictions, axis=0)  # (N, 9, 3)
    all_targets = np.concatenate(all_targets, axis=0)  # (N, 9, 3)
    
    per_landmark_errors = [np.concatenate(err) for err in per_landmark_errors]
    
    return {
        'errors': all_errors,
        'per_landmark_errors': per_landmark_errors,
        'predictions': all_predictions,
        'targets': all_targets,
        'sample_names': sample_names
    }

def print_evaluation_results(results):
    """Print comprehensive evaluation results"""
    errors = results['errors']
    per_landmark_errors = results['per_landmark_errors']
    
    print("\n" + "="*80)
    print("STAGE 1 MODEL QUALITY EVALUATION")
    print("="*80)
    
    # Overall statistics
    print("\n--- Overall Performance (mm) ---")
    print(f"Mean Error:     {np.mean(errors):.4f}")
    print(f"Std Dev:        {np.std(errors):.4f}")
    print(f"Median (p50):   {np.percentile(errors, 50):.4f}")
    print(f"p80:            {np.percentile(errors, 80):.4f}")
    print(f"p90:            {np.percentile(errors, 90):.4f}")
    print(f"p95:            {np.percentile(errors, 95):.4f}")
    print(f"Max Error:      {np.max(errors):.4f}")
    print(f"Min Error:      {np.min(errors):.4f}")
    
    # Per-landmark statistics
    print("\n--- Per-Landmark Performance (mm) ---")
    print(f"{'Landmark':<15} {'Mean':<8} {'Std':<8} {'Median':<8} {'p90':<8} {'Max':<8}")
    print("-" * 80)
    
    for i, name in enumerate(LANDMARK_NAMES):
        lm_errors = per_landmark_errors[i]
        print(f"{name:<15} {np.mean(lm_errors):<8.3f} {np.std(lm_errors):<8.3f} "
              f"{np.median(lm_errors):<8.3f} {np.percentile(lm_errors, 90):<8.3f} "
              f"{np.max(lm_errors):<8.3f}")
    
    # Error distribution for Stage 2 tuning
    print("\n--- Error Distribution (for Stage 2 tuning) ---")
    all_errors_flat = errors.flatten()
    print(f"p50: {np.percentile(all_errors_flat, 50):.4f} mm")
    print(f"p80: {np.percentile(all_errors_flat, 80):.4f} mm")
    print(f"p90: {np.percentile(all_errors_flat, 90):.4f} mm")
    print(f"p95: {np.percentile(all_errors_flat, 95):.4f} mm")
    
    # Stability analysis (samples with high variance across landmarks)
    print("\n--- Prediction Stability ---")
    per_sample_std = np.std(errors, axis=1)
    print(f"Mean per-sample std:   {np.mean(per_sample_std):.4f} mm")
    print(f"Median per-sample std: {np.median(per_sample_std):.4f} mm")
    
    # Find worst samples
    print("\n--- Top 5 Worst Samples (by mean error) ---")
    sample_mean_errors = np.mean(errors, axis=1)
    worst_indices = np.argsort(sample_mean_errors)[-5:][::-1]
    
    for rank, idx in enumerate(worst_indices, 1):
        print(f"{rank}. {results['sample_names'][idx]}: {sample_mean_errors[idx]:.3f} mm "
              f"(std: {per_sample_std[idx]:.3f} mm)")
    
    # Quality assessment
    print("\n--- Quality Assessment ---")
    good_predictions = np.sum(errors < 5.0) / errors.size * 100
    acceptable_predictions = np.sum(errors < 10.0) / errors.size * 100
    
    print(f"Predictions < 5mm:  {good_predictions:.1f}%")
    print(f"Predictions < 10mm: {acceptable_predictions:.1f}%")
    
    # Outlier filtering analysis
    print("\n--- Performance Excluding Extreme Outliers ---")
    all_errors_flat = errors.flatten()
    
    # Method 1: IQR-based outlier detection (standard statistical method)
    q1 = np.percentile(all_errors_flat, 25)
    q3 = np.percentile(all_errors_flat, 75)
    iqr = q3 - q1
    outlier_threshold_iqr = q3 + 1.5 * iqr
    non_outliers_iqr = all_errors_flat[all_errors_flat <= outlier_threshold_iqr]
    num_outliers_iqr = len(all_errors_flat) - len(non_outliers_iqr)
    
    print(f"\nMethod 1: IQR Method (threshold: {outlier_threshold_iqr:.2f} mm)")
    print(f"  Outliers excluded: {num_outliers_iqr} / {len(all_errors_flat)} ({num_outliers_iqr/len(all_errors_flat)*100:.1f}%)")
    print(f"  Mean (filtered):   {np.mean(non_outliers_iqr):.4f} mm")
    print(f"  Median (filtered): {np.median(non_outliers_iqr):.4f} mm")
    print(f"  Std (filtered):    {np.std(non_outliers_iqr):.4f} mm")
    print(f"  Max (filtered):    {np.max(non_outliers_iqr):.4f} mm")
    
    # Method 2: 3-sigma rule (exclude >3 std devs from mean)
    mean_err = np.mean(all_errors_flat)
    std_err = np.std(all_errors_flat)
    outlier_threshold_3sigma = mean_err + 3 * std_err
    non_outliers_3sigma = all_errors_flat[all_errors_flat <= outlier_threshold_3sigma]
    num_outliers_3sigma = len(all_errors_flat) - len(non_outliers_3sigma)
    
    print(f"\nMethod 2: 3-Sigma Rule (threshold: {outlier_threshold_3sigma:.2f} mm)")
    print(f"  Outliers excluded: {num_outliers_3sigma} / {len(all_errors_flat)} ({num_outliers_3sigma/len(all_errors_flat)*100:.1f}%)")
    print(f"  Mean (filtered):   {np.mean(non_outliers_3sigma):.4f} mm")
    print(f"  Median (filtered): {np.median(non_outliers_3sigma):.4f} mm")
    print(f"  Std (filtered):    {np.std(non_outliers_3sigma):.4f} mm")
    print(f"  Max (filtered):    {np.max(non_outliers_3sigma):.4f} mm")
    
    # Method 3: Fixed threshold (> 20mm considered extreme outlier)
    outlier_threshold_fixed = 20.0
    non_outliers_fixed = all_errors_flat[all_errors_flat <= outlier_threshold_fixed]
    num_outliers_fixed = len(all_errors_flat) - len(non_outliers_fixed)
    
    print(f"\nMethod 3: Fixed Threshold (threshold: {outlier_threshold_fixed:.2f} mm)")
    print(f"  Outliers excluded: {num_outliers_fixed} / {len(all_errors_flat)} ({num_outliers_fixed/len(all_errors_flat)*100:.1f}%)")
    print(f"  Mean (filtered):   {np.mean(non_outliers_fixed):.4f} mm")
    print(f"  Median (filtered): {np.median(non_outliers_fixed):.4f} mm")
    print(f"  Std (filtered):    {np.std(non_outliers_fixed):.4f} mm")
    print(f"  Max (filtered):    {np.max(non_outliers_fixed):.4f} mm")
    
    # Per-sample outlier analysis
    sample_mean_errors = np.mean(errors, axis=1)
    outlier_samples_indices = np.where(sample_mean_errors > outlier_threshold_fixed)[0]
    if len(outlier_samples_indices) > 0:
        print(f"\n  Outlier samples (mean > {outlier_threshold_fixed}mm):")
        for idx in outlier_samples_indices:
            print(f"    - {results['sample_names'][idx]}: {sample_mean_errors[idx]:.2f} mm")
    
    if np.median(all_errors_flat) < 5.0:
        print("\n✓ GOOD: Stage 1 quality is good (median < 5mm)")
        print("  → Stage 2 should be able to refine effectively")
    elif np.median(all_errors_flat) < 8.0:
        print("\n⚠ ACCEPTABLE: Stage 1 quality is acceptable (median < 8mm)")
        print("  → Stage 2 may help but consider improving Stage 1")
    else:
        print("\n✗ POOR: Stage 1 quality is poor (median > 8mm)")
        print("  → Stage 2 unlikely to help, improve Stage 1 first")
    
    print("\n" + "="*80 + "\n")

# ============================================================================
# Main
# ============================================================================
def main():
    print(f"Using device: {DEVICE}")
    print(f"Model path: {MODEL_PATH}")
    
    # Check model exists
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        return
    
    # Set random seed
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    
    # Load dataset (evaluate on all available data)
    dataset = PointCloudDataset(
        root_dir=EXPORT_ROOT,
        num_points=NUM_POINTS,
        use_fps=True
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )
    
    # Load model
    print("\nLoading model...")
    model = PointNet2RegMSG(
        output_dim=OUTPUT_DIM,
        normal_channel=False
    ).to(DEVICE)
    
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
    
    # Evaluate
    print("\nEvaluating model...")
    results = evaluate_model(model, dataloader, DEVICE)
    
    # Print results
    print_evaluation_results(results)
    
    # Save results
    output_dir = os.path.dirname(MODEL_PATH)
    np.savez(
        os.path.join(output_dir, 'stage1_evaluation_results.npz'),
        errors=results['errors'],
        predictions=results['predictions'],
        targets=results['targets'],
        sample_names=results['sample_names']
    )
    print(f"Results saved to: {os.path.join(output_dir, 'stage1_evaluation_results.npz')}")

if __name__ == '__main__':
    main()
