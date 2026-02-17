"""
Evaluate Nasal Tip Models on Test Set
Compare PointNet vs PointNet++ on single landmark prediction
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Add parent directory to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UTILS_DIR = os.path.join(ROOT_DIR, "scripts", "utils")
for p in (ROOT_DIR, UTILS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet_utils import PointNetEncoder
from models.pointnet2_reg import PointNet2RegMSG

# ============================================================================
# Configuration
# ============================================================================
EXPORT_ROOT = r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\data\pointcloud'
POINTNET_MODEL_PATH = r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\models\pointnet_nasal_tip_best.pth'
POINTNET2_MODEL_PATH = r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\models\pointnet2_nasal_tip_best.pth'

NUM_POINTS = 8192
NASAL_TIP_INDEX = 3  # 0-based index in last-9 landmarks
RANDOM_SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# Dataset
# ============================================================================
class NasalTipDataset(Dataset):
    def __init__(self, root_dir, num_points=8192, use_fps=True):
        self.root_dir = root_dir
        self.num_points = num_points
        self.use_fps = use_fps
        self.samples = []
        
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
        
        print(f"Loaded {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        pc = np.load(sample['pc_path']).astype(np.float32)
        lms = np.load(sample['lm_path']).astype(np.float32)
        
        # Get nasal tip from last 9 landmarks
        last9 = lms[-9:]
        nasal_tip = last9[NASAL_TIP_INDEX]
        
        # Sampling
        if self.use_fps and pc.shape[0] > self.num_points:
            pc = self.farthest_point_sample(pc, self.num_points)
        else:
            if pc.shape[0] > self.num_points:
                indices = np.random.choice(pc.shape[0], self.num_points, replace=False)
                pc = pc[indices]
            elif pc.shape[0] < self.num_points:
                indices = np.random.choice(pc.shape[0], self.num_points, replace=True)
                pc = pc[indices]
        
        # Normalization
        pc_center = np.mean(pc, axis=0)
        pc_centered = pc - pc_center
        pc_std = np.std(pc_centered)
        if pc_std < 1e-6:
            pc_std = 1.0
        pc_normalized = pc_centered / pc_std
        
        # Normalize nasal tip with same parameters
        nasal_tip_centered = nasal_tip - pc_center
        nasal_tip_normalized = nasal_tip_centered / pc_std
        
        return {
            'pc': torch.from_numpy(pc_normalized.T),  # (3, N)
            'nasal_tip': torch.from_numpy(nasal_tip_normalized),  # (3,)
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
# Models (must match training script architecture EXACTLY)
# ============================================================================
class PointNetNasalTip(nn.Module):
    def __init__(self, output_dim=3, dropout_rate=0.3):
        super().__init__()
        self.feat = PointNetEncoder(global_feat=True, feature_transform=True, channel=3)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, output_dim)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _, trans_feat = self.feat(x)
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.dropout(self.fc2(x))))
        x = self.fc3(x)
        return x

# ============================================================================
# Evaluation
# ============================================================================
def evaluate_model(model, dataloader, model_name, device):
    model.eval()
    errors = []
    sample_names = []
    mse_losses = []
    smoothl1_losses = []
    
    with torch.no_grad():
        for batch in dataloader:
            pc = batch['pc'].to(device)
            targets = batch['nasal_tip'].to(device)
            pc_std = batch['pc_std'].to(device)
            
            preds = model(pc)

            # Losses on normalized coordinates
            mse = F.mse_loss(preds, targets, reduction="mean")
            smoothl1 = F.smooth_l1_loss(preds, targets, reduction="mean")
            mse_losses.append(mse.item())
            smoothl1_losses.append(smoothl1.item())

            # L2 distance in mm
            error = torch.sqrt(torch.sum((preds - targets) ** 2, dim=1))
            error_mm = error * pc_std
            
            errors.append(error_mm.cpu().numpy())
            sample_names.extend(batch['name'])
    
    errors = np.concatenate(errors)
    
    print(f"\n{'='*60}")
    print(f"{model_name} - Nasal Tip Prediction")
    print(f"{'='*60}")
    print(f"Samples evaluated: {len(errors)}")
    print(f"Mean Error:   {np.mean(errors):.4f} mm")
    print(f"Median Error: {np.median(errors):.4f} mm")
    print(f"Std Dev:      {np.std(errors):.4f} mm")
    print(f"Min Error:    {np.min(errors):.4f} mm")
    print(f"Max Error:    {np.max(errors):.4f} mm")
    print(f"p90:          {np.percentile(errors, 90):.4f} mm")
    print(f"Test MSE (normed):       {np.mean(mse_losses):.6f}")
    print(f"Test SmoothL1 (normed):  {np.mean(smoothl1_losses):.6f}")
    
    # Show worst 5 samples
    worst_indices = np.argsort(errors)[-5:][::-1]
    print(f"\nWorst 5 samples:")
    for rank, idx in enumerate(worst_indices, 1):
        print(f"  {rank}. {sample_names[idx]}: {errors[idx]:.3f} mm")

    # Show all test samples (per-sample error)
    print("\nAll test samples:")
    for name, err in zip(sample_names, errors):
        print(f"  {name}: {err:.3f} mm")
    
    return errors

def main():
    print(f"Device: {DEVICE}")
    
    # Set seed
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    
    # Load all data (we'll use 90/10 split to match training)
    dataset = NasalTipDataset(EXPORT_ROOT, num_points=NUM_POINTS, use_fps=False)
    
    # Split: 90 train/val, 10 test (same as training scripts)
    total_samples = len(dataset)
    test_size = int(0.1 * total_samples)
    train_size = total_samples - test_size
    
    # Use same random seed for reproducibility
    torch.manual_seed(RANDOM_SEED)
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size]
    )
    
    print(f"\nDataset split: {train_size} train/val, {test_size} test")
    
    # Create test dataloader
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # ========================================================================
    # Evaluate PointNet
    # ========================================================================
    print("\n" + "="*60)
    print("Loading PointNet model...")
    print("="*60)
    
    pointnet_model = PointNetNasalTip().to(DEVICE)
    checkpoint = torch.load(POINTNET_MODEL_PATH, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        pointnet_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        pointnet_model.load_state_dict(checkpoint)
    
    pointnet_errors = evaluate_model(pointnet_model, test_loader, "PointNet", DEVICE)
    
    # ========================================================================
    # Evaluate PointNet++
    # ========================================================================
    print("\n" + "="*60)
    print("Loading PointNet++ model...")
    print("="*60)
    
    # Create test dataloader with FPS sampling for PointNet++
    test_dataset_fps = NasalTipDataset(EXPORT_ROOT, num_points=NUM_POINTS, use_fps=True)
    torch.manual_seed(RANDOM_SEED)
    _, test_dataset_fps = torch.utils.data.random_split(
        test_dataset_fps, [train_size, test_size]
    )
    test_loader_fps = DataLoader(test_dataset_fps, batch_size=8, shuffle=False, num_workers=0)
    
    pointnet2_model = PointNet2RegMSG(output_dim=3, normal_channel=False).to(DEVICE)
    checkpoint = torch.load(POINTNET2_MODEL_PATH, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        pointnet2_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        pointnet2_model.load_state_dict(checkpoint)
    
    pointnet2_errors = evaluate_model(pointnet2_model, test_loader_fps, "PointNet++", DEVICE)
    
    # ========================================================================
    # Comparison
    # ========================================================================
    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print(f"PointNet   mean: {np.mean(pointnet_errors):.4f} mm")
    print(f"PointNet++ mean: {np.mean(pointnet2_errors):.4f} mm")
    print(f"Improvement:     {(np.mean(pointnet_errors) - np.mean(pointnet2_errors)):.4f} mm "
          f"({(1 - np.mean(pointnet2_errors)/np.mean(pointnet_errors))*100:.1f}%)")
    
    if np.mean(pointnet2_errors) < np.mean(pointnet_errors):
        print("\n✓ PointNet++ is better for single nasal tip prediction")
    else:
        print("\n✓ PointNet is better for single nasal tip prediction")
    
    print("\n" + "="*60 + "\n")

if __name__ == '__main__':
    main()
