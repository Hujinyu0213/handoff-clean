import json, numpy as np, sys, os

# Load eval JSON
json_path = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'joint_eval_seed42_sigma0.05.json')
with open(json_path, encoding='utf-8') as f:
    data = json.load(f)

lms = ['glabella','nasion','rhinion','nasal_tip','subnasale','alare_r','alare_l','zygion_r','zygion_l']

print('\n=== flip_v3  seed=42  sigma=0.05  N=20测试样本  snap-mesh误差(mm) ===\n')
print(f'  {"地标":<12}  {"mean":>6}  {"median":>7}  {"P75":>6}  {"P90":>6}  {"P95":>6}')
print('  ' + '-'*52)

all_means = []
for lm in lms:
    s = data['per_landmark'][lm]['snap_mesh']
    print(f'  {lm:<12}  {s["mean"]:6.3f}  {s["median"]:7.3f}  {s["p75"]:6.3f}  {s["p90"]:6.3f}  {s["p95"]:6.3f}')
    all_means.append(s["mean"])

o = data['overall']['snap_mesh']
print('  ' + '-'*52)
print(f'  {"OVERALL":<12}  {o["mean"]:6.3f}  {o["median"]:7.3f}  {o["p75"]:6.3f}  {o["p90"]:6.3f}  {o["p95"]:6.3f}')

print(f'\n  各地标mean的 std  = {np.std(all_means):.3f} mm')
print(f'  各地标mean范围    = {min(all_means):.3f} ~ {max(all_means):.3f} mm')
print(f'  最差地标          = {lms[int(np.argmax(all_means))]}  ({max(all_means):.3f} mm)')
print(f'  最好地标          = {lms[int(np.argmin(all_means))]}  ({min(all_means):.3f} mm)')

# soft-argmax for comparison
print('\n=== 对比: soft-argmax ===\n')
sm_means = []
for lm in lms:
    s = data['per_landmark'][lm]['soft_argmax']
    sm_means.append(s["mean"])
    print(f'  {lm:<12}  mean={s["mean"]:.3f}  median={s["median"]:.3f}  p75={s["p75"]:.3f}  p90={s["p90"]:.3f}')
so = data['overall']['soft_argmax']
print(f'  {"OVERALL":<12}  mean={so["mean"]:.3f}  median={so["median"]:.3f}  p75={so["p75"]:.3f}  p90={so["p90"]:.3f}')
print(f'  各地标mean的 std  = {np.std(sm_means):.3f} mm')
