import json, numpy as np

seeds = [17, 42, 123]
lms = ['glabella','nasion','rhinion','nasal_tip','subnasale','alare_r','alare_l','zygion_r','zygion_l']

seed_data = {}
for s in seeds:
    path = f'results/paper/C01/C01_pt_patchfloor_no_conditioning_seed{s}/final_eval.json'
    seed_data[s] = json.load(open(path))

# ── Overall per-seed ─────────────────────────────────────────────────────────
print('=== OVERALL ===')
print(f'  {"seed":>6}  {"soft-argmax":>12}  {"snap-pt":>8}  {"snap-mesh":>10}')
print('  ' + '-'*42)
rows = []
for s in seeds:
    d = seed_data[s]['overall']
    sa = d['soft_argmax']['mean']
    sp = d['snap_nearest']['mean']
    sm = d['snap_mesh']['mean']
    rows.append((sa, sp, sm))
    print(f'  {s:>6}  {sa:>12.3f}  {sp:>8.3f}  {sm:>10.3f}')
rows = np.array(rows)
mu   = rows.mean(axis=0)
sig  = rows.std(axis=0)
print(f'  {"mean":>6}  {mu[0]:>12.3f}  {mu[1]:>8.3f}  {mu[2]:>10.3f}')
print(f'  {"std":>6}  {sig[0]:>12.3f}  {sig[1]:>8.3f}  {sig[2]:>10.3f}')

# ── Per-landmark (3-seed mean ± std) ────────────────────────────────────────
print()
print('=== PER-LANDMARK (3-seed mean) ===')
print(f'  {"landmark":12}  {"soft-argmax":>12}  {"snap-pt":>8}  {"snap-mesh":>10}')
print('  ' + '-'*50)
for lm in lms:
    sa_vals = [seed_data[s]['per_landmark'][lm]['soft_argmax']['mean'] for s in seeds]
    sp_vals = [seed_data[s]['per_landmark'][lm]['snap_nearest']['mean'] for s in seeds]
    sm_vals = [seed_data[s]['per_landmark'][lm]['snap_mesh']['mean'] for s in seeds]
    print(f'  {lm:12}  {np.mean(sa_vals):>12.3f}  {np.mean(sp_vals):>8.3f}  {np.mean(sm_vals):>10.3f}')
print(f'  {"OVERALL":12}  {mu[0]:>12.3f}  {mu[1]:>8.3f}  {mu[2]:>10.3f}')
