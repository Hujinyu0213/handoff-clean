import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, torch, numpy as np, re
sys.path.insert(0, 'pointnet2_ops_lib')
sys.path.insert(0, 'scripts/training')
sys.path.insert(0, 'scripts')

import train_heatmap_joint_flip_v3 as base
from train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold import (
    UnifiedCoarseFineNet, RADIUS_MIN_BY_LM, RADIUS_MIN_DEFAULT, LANDMARK_NAMES,
    predict_unified
)
from eval_v1_inner_ensemble import remap_impl_keys

device = base.device
init_radii = [float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]

# Load checkpoint
ckpt = torch.load('models/joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth', map_location='cpu', weights_only=False)
sd = ckpt['model']

# Apply remap
sd_remapped = remap_impl_keys(sd)
print('Remapped keys count:', len(sd_remapped))

# Build model
model = UnifiedCoarseFineNet(radii=init_radii, sigma=0.04, patch_points=512,
    s2_dropout=base.DROPOUT_S2, cond_dim=128, cond_dropout=0.1, use_conditioning=True).to('cpu')

# Load  
model.load_state_dict(sd_remapped)
print('Model loaded OK')

# Verify: compare specific weights
w_loaded = model.stage2.sa1.mlps[0][0].weight  # MLP group 0, layer 0 (Conv)
w_ckpt = sd['stage2.sa1._impl.conv_blocks.0.0.weight']
print(f'\nWeights equal: {torch.allclose(w_loaded.cpu(), w_ckpt)}')
print(f'Loaded weight [0,0,0,0]: {w_loaded[0,0,0,0].item():.6f}')
print(f'Ckpt weight   [0,0,0,0]: {w_ckpt[0,0,0,0].item():.6f}')

# Also verify BN
bn_loaded = model.stage2.sa1.mlps[0][1].weight  # BN
bn_ckpt = sd['stage2.sa1._impl.bn_blocks.0.0.weight']
print(f'\nBN weights equal: {torch.allclose(bn_loaded.cpu(), bn_ckpt)}')

# Run inference on one test sample to check result
print('\n--- Running inference on holdout set ---')
X, Y, scales, names, full_clouds, triangles = base.load_data()
rng = np.random.RandomState(42)
n_total = len(X)
n_test = max(1, int(n_total * 0.20))
test_idx = rng.choice(n_total, n_test, replace=False)
Xte = X[test_idx]; Yte = Y[test_idx]; Ste = scales[test_idx]

model = model.to(device)
coarse, refined = predict_unified(model, Xte[:3], batch_size=3)
errs = np.linalg.norm(refined - Yte[:3], axis=2) * Ste[:3, None]
print(f'First 3 samples soft-argmax errors: {errs.mean(axis=1)}')
print(f'Expected (from JSON): glabella first sample ~7.62mm coarse, ~2.xmm refined')

