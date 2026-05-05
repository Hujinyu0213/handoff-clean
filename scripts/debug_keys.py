import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch, sys, pathlib
sys.path.insert(0, 'scripts/training'); sys.path.insert(0, 'scripts')
import train_heatmap_joint_flip_v3 as base
from train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold import UnifiedCoarseFineNet, RADIUS_MIN_BY_LM, RADIUS_MIN_DEFAULT, LANDMARK_NAMES

SIGMA=0.04; PATCH_PTS=256; COND_DIM=128; COND_DROP=0.1
init_radii=[float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
model = UnifiedCoarseFineNet(radii=init_radii, sigma=SIGMA, patch_points=PATCH_PTS,
    s2_dropout=base.DROPOUT_S2, cond_dim=COND_DIM, cond_dropout=COND_DROP, use_conditioning=True)

model_keys = [(k, v.shape) for k, v in model.state_dict().items() if 'stage2.sa1' in k][:12]
print('MODEL keys (sa1):')
for k, sh in model_keys:
    print(f'  {k}: {sh}')

ckpt = torch.load('models/joint_hybrid_pt_patch_floor_seed42_sigma0.04_inner1.pth', map_location='cpu', weights_only=False)
sd = ckpt.get('model_state_dict', ckpt)
sd_actual = ckpt['model']
ckpt2 = torch.load('models/joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth', map_location='cpu', weights_only=False)
sd2 = ckpt2['model']

print('\ninner1 config:', ckpt.get('config'))
print('inner1 selected epoch:', ckpt.get('selected_epoch', ckpt.get('best_epoch', '?')))

print('\nfinal config:', ckpt2.get('config'))  
print('final selected_epochs:', ckpt2.get('selected_epochs_from_inner_cv'))
print('final seed:', ckpt2.get('seed'))

# Check if final model sa1 first conv weight == inner1 sa1 first conv weight
w_final = sd2['stage2.sa1._impl.conv_blocks.0.0.weight']
w_inner1 = sd_actual['stage2.sa1._impl.conv_blocks.0.0.weight']
print(f'\nfinal vs inner1 sa1 first conv weight equal: {torch.allclose(w_final, w_inner1)}')
print(f'final sa1[0,0,0,:5]: {w_final[0,0,0,:5]}')
print(f'inner1 sa1[0,0,0,:5]: {w_inner1[0,0,0,:5]}')

# Also check results_paper V1 if it exists
import os, pathlib
v1_dir = pathlib.Path('results/paper/V1')
if v1_dir.exists():
    print('\nV1 results dir found:', list(v1_dir.iterdir()))
else:
    print('\nNo results/paper/V1 dir found')
    
# Check summary json
for p in pathlib.Path('results').rglob('*hybrid_pt*holdout*seed42*.json'):
    print('Found:', p)

