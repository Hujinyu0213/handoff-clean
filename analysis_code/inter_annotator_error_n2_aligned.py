"""
Inter-annotator error with L/R alignment + cross-pair confusion correction:
- Ann1 is treated as ground truth reference for L/R orientation
- Stage 1: For each bilateral pair (Alare, Zygion) independently:
    if Ann2's pair direction disagrees with Ann1's, swap that pair.
    This handles partial swaps (e.g., only Alare reversed, Zygion ok).
- Stage 2: For each cross-pair confusion (e.g. Subnasale↔Alare_L):
    if swapping the two points in Ann2 reduces total error for those two landmarks,
    apply the swap. This catches labeling confusions between adjacent landmarks.
"""
import numpy as np
import pathlib

DATA_DIR = pathlib.Path('data/pointcloud_NE_dup')
NOSE_OFFSET = 12  # nodes 13-21 (0-indexed 12-20) = 9 nose landmarks
LM_NAMES = ['Glabella','Nasion','Rhinion','Nasal_Tip','Subnasale',
            'Alare_R','Alare_L','Zygion_R','Zygion_L']
# Indices of bilateral pairs (R_idx, L_idx, pair_name)
BILATERAL_PAIRS = [(5, 6, 'Alare'), (7, 8, 'Zygion')]
# Cross-pair confusion candidates: (idx_a, idx_b, name)
CROSS_PAIR_CONFUSIONS = [(4, 6, 'Subnasale-Alare_L')]
# Samples to exclude from analysis (e.g. irredeemably bad GT annotation)
# F017: Ann1 Alare_L anatomically incorrect (X=-32.51, wrong side)
# F024: Ann2 Alare_R and Alare_L are identical coords (duplicate annotation error)
EXCLUDE_SAMPLES = {'F017_NE00WH_F3D_THIBAULT', 'F024_NE00WH_F3D_THIBAULT'}
# Minimum combined-error improvement (mm) required to accept a cross-pair swap.
# This prevents marginal swaps (like F017, improvement=0.76mm) from firing while
# keeping genuine labeling confusions (like F033, improvement>>2mm).
CROSS_PAIR_MIN_IMPROVEMENT_MM = 2.0

def parse_inp(fp):
    pts = []
    in_node = False
    for line in pathlib.Path(fp).read_text().splitlines():
        l = line.strip()
        if l.upper().startswith('*NODE'):
            in_node = True; continue
        if in_node:
            if l.startswith('*'): break
            parts = l.split(',')
            if len(parts) >= 4:
                pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(pts)

def align_lr_per_pair(nose2, nose1):
    """
    Per-pair alignment: for each bilateral pair independently,
    check if swapping Ann2's pair reduces error. If Ann2's R/L direction
    disagrees with Ann1's direction AND swapping helps, swap that pair.
    Returns (corrected_nose2, swapped_pairs_list).
    """
    corrected = nose2.copy()
    swapped_pairs = []
    for r_idx, l_idx, pname in BILATERAL_PAIRS:
        ann1_sign = np.sign(nose1[r_idx][0] - nose1[l_idx][0])
        ann2_sign = np.sign(nose2[r_idx][0] - nose2[l_idx][0])
        # Only swap if both have definite signs and they disagree
        if ann1_sign != 0 and ann2_sign != 0 and ann1_sign != ann2_sign:
            corrected[r_idx] = nose2[l_idx].copy()
            corrected[l_idx] = nose2[r_idx].copy()
            swapped_pairs.append(pname)
    return corrected, swapped_pairs

def fix_cross_pair_confusions(nose2, nose1):
    """
    Stage 2: check each cross-pair confusion candidate.
    If swapping the two Ann2 points reduces the combined error for those two
    landmarks, apply the swap.
    Returns (corrected_nose2, fixed_pairs_list).
    """
    corrected = nose2.copy()
    fixed_pairs = []
    for idx_a, idx_b, pname in CROSS_PAIR_CONFUSIONS:
        err_before = (np.linalg.norm(nose1[idx_a] - corrected[idx_a]) +
                      np.linalg.norm(nose1[idx_b] - corrected[idx_b]))
        err_after  = (np.linalg.norm(nose1[idx_a] - corrected[idx_b]) +
                      np.linalg.norm(nose1[idx_b] - corrected[idx_a]))
        if err_after < err_before - CROSS_PAIR_MIN_IMPROVEMENT_MM:
            corrected[idx_a], corrected[idx_b] = corrected[idx_b].copy(), corrected[idx_a].copy()
            fixed_pairs.append(pname)
    return corrected, fixed_pairs

# Collect all samples with n2
samples_n2 = []
for folder in sorted(DATA_DIR.iterdir()):
    if not folder.is_dir(): continue
    n2_path = folder / 'pointcloudn2.inp'
    n1_path = folder / 'pointcloud_n.inp'
    if n2_path.exists() and n1_path.exists() and folder.name not in EXCLUDE_SAMPLES:
        samples_n2.append(folder.name)

print(f"Samples with n2: {len(samples_n2)}  (excluded: {sorted(EXCLUDE_SAMPLES)})\n")

# Per-sample results
all_dists = []  # (sample, lm_name, dist_raw, dist_aligned, swapped)
sample_results = []

print(f"{'Sample':<30} {'Corrections':>22}  {'Mean_raw':>9}  {'Mean_aligned':>12}  {'Improvement':>11}")
print('-'*97)

for sname in samples_n2:
    folder = DATA_DIR / sname
    n1 = parse_inp(folder / 'pointcloud_n.inp')[NOSE_OFFSET:NOSE_OFFSET+9]
    n2_raw = parse_inp(folder / 'pointcloudn2.inp')[NOSE_OFFSET:NOSE_OFFSET+9]
    # Stage 1: bilateral L/R alignment
    n2_stage1, swapped_pairs = align_lr_per_pair(n2_raw, n1)
    # Stage 2: cross-pair confusion correction (e.g. Subnasale↔Alare_L)
    n2_aligned, fixed_pairs = fix_cross_pair_confusions(n2_stage1, n1)
    all_corrections = swapped_pairs + fixed_pairs

    dists_raw     = np.linalg.norm(n1 - n2_raw,     axis=1)
    dists_aligned = np.linalg.norm(n1 - n2_aligned, axis=1)

    mean_raw     = float(np.mean(dists_raw))
    mean_aligned = float(np.mean(dists_aligned))
    improvement  = mean_raw - mean_aligned

    sample_results.append((sname, swapped_pairs, fixed_pairs, mean_raw, mean_aligned, dists_raw, dists_aligned))
    all_dists.append(dists_aligned)

    corr_str = '+'.join(all_corrections) if all_corrections else 'none'
    print(f"{sname[:30]:<30} {corr_str:>22}  {mean_raw:>9.2f}  {mean_aligned:>12.2f}  {improvement:>+11.2f}")

all_dists = np.array(all_dists)  # (N_samples, 9)

print('\n' + '='*97)
print('PER-LANDMARK STATS (after L/R + cross-pair alignment)')
print(f"{'LM':<14}  {'mean':>7}  {'std':>7}  {'max':>7}  {'worst_sample':<30}")
print('-'*97)
for i, lm in enumerate(LM_NAMES):
    col = all_dists[:, i]
    worst_idx = int(np.argmax(col))
    print(f"{lm:<14}  {col.mean():>7.2f}  {col.std():>7.2f}  {col.max():>7.2f}  {samples_n2[worst_idx][:30]}")

overall_mean_aligned = float(all_dists.mean())

# Compare with raw (no alignment)
all_dists_raw = []
for sname, swapped_pairs, fixed_pairs, mean_raw, mean_aligned, dists_raw, dists_aligned in sample_results:
    all_dists_raw.append(dists_raw)
all_dists_raw = np.array(all_dists_raw)

print(f"\nOverall mean (NO alignment):        {all_dists_raw.mean():.3f} mm")
print(f"Overall mean (WITH alignment):      {overall_mean_aligned:.3f} mm")
n_with_any    = sum(1 for _, sp, fp, *_ in sample_results if sp or fp)
alare_swapped = sum(1 for _, sp, fp, *_ in sample_results if 'Alare' in sp)
zyg_swapped   = sum(1 for _, sp, fp, *_ in sample_results if 'Zygion' in sp)
cross_fixed   = sum(1 for _, sp, fp, *_ in sample_results if fp)
print(f"Samples with any correction:        {n_with_any}/{len(samples_n2)}")
print(f"  Alare L/R swapped:                {alare_swapped}")
print(f"  Zygion L/R swapped:               {zyg_swapped}")
print(f"  Subnasale-Alare_L confusion fixed: {cross_fixed}")

print('\n' + '='*97)
print('TOP 5 WORST SAMPLES (after all corrections)')
sorted_res = sorted(sample_results, key=lambda x: x[4], reverse=True)
for sname, sp, fp, mr, ma, dr, da in sorted_res[:5]:
    all_corr = '+'.join(sp + fp) if (sp or fp) else 'none'
    print(f"  {sname[:35]:<35}  corrections={all_corr:<25}  raw={mr:.1f}mm  aligned={ma:.1f}mm")

print('\nTOP 5 BEST SAMPLES (after all corrections)')
for sname, sp, fp, mr, ma, dr, da in sorted_res[-5:]:
    print(f"  {sname[:35]:<35}  aligned={ma:.1f}mm")

# ─────────────────────────────────────────────────────────────────────────────
# ALARE_L PER-SAMPLE DEEP DIVE
# Index 6 = Alare_L,  Index 5 = Alare_R
# ─────────────────────────────────────────────────────────────────────────────
ALR_IDX = 6   # Alare_L
ALR_IDX_R = 5  # Alare_R (for reference)

print('\n' + '='*110)
print('ALARE_L  PER-SAMPLE ANALYSIS  (sorted by aligned error, descending)')
print(f"{'Sample':<32} {'err_mm':>7}  {'Ann1_Alare_L (X,Y,Z)':>30}  {'Ann2_Alare_L (X,Y,Z)':>30}  {'dX':>6}  {'corrections'}")
print('-'*110)

# rebuild aligned n2 coordinates per sample
alare_l_rows = []
for sname, swapped_pairs, fixed_pairs, mean_raw, mean_aligned, dists_raw, dists_aligned in sample_results:
    folder = DATA_DIR / sname
    n1     = parse_inp(folder / 'pointcloud_n.inp')[NOSE_OFFSET:NOSE_OFFSET+9]
    n2_raw = parse_inp(folder / 'pointcloudn2.inp')[NOSE_OFFSET:NOSE_OFFSET+9]
    n2_s1, _ = align_lr_per_pair(n2_raw, n1)
    n2_al, _ = fix_cross_pair_confusions(n2_s1, n1)

    err = dists_aligned[ALR_IDX]
    a1  = n1[ALR_IDX]
    a2  = n2_al[ALR_IDX]
    dx  = float(a2[0] - a1[0])
    all_corr = '+'.join(swapped_pairs + fixed_pairs) if (swapped_pairs or fixed_pairs) else '-'
    alare_l_rows.append((sname, err, a1, a2, dx, all_corr))

alare_l_rows.sort(key=lambda x: x[1], reverse=True)
for sname, err, a1, a2, dx, corrections in alare_l_rows:
    a1_str = f"({a1[0]:+7.2f},{a1[1]:+7.2f},{a1[2]:+7.2f})"
    a2_str = f"({a2[0]:+7.2f},{a2[1]:+7.2f},{a2[2]:+7.2f})"
    flag = '  *** LARGE dX ***' if abs(dx) > 10 else ''
    print(f"{sname[:32]:<32} {err:>7.2f}  {a1_str:>30}  {a2_str:>30}  {dx:>+6.1f}  {corrections}{flag}")

# Summary: distribution of Alare_L error
alare_l_errs = np.array([r[1] for r in alare_l_rows])
print(f"\nAlare_L summary: n={len(alare_l_errs)}  mean={alare_l_errs.mean():.2f}  "
      f"median={np.median(alare_l_errs):.2f}  std={alare_l_errs.std():.2f}  "
      f"max={alare_l_errs.max():.2f} mm")
n_large = int((alare_l_errs > 10).sum())
print(f"  Samples with Alare_L error > 10 mm : {n_large}")
n_mild  = int(((alare_l_errs > 3) & (alare_l_errs <= 10)).sum())
print(f"  Samples with Alare_L error  3-10 mm: {n_mild}")
n_good  = int((alare_l_errs <= 3).sum())
print(f"  Samples with Alare_L error <=  3 mm: {n_good}")

# ─────────────────────────────────────────────────────────────────────────────
# ZYGION PER-SAMPLE DEEP DIVE  (indices 7=Zygion_R, 8=Zygion_L)
# ─────────────────────────────────────────────────────────────────────────────
ZR_IDX, ZL_IDX = 7, 8

print('\n' + '='*120)
print('ZYGION  PER-SAMPLE ANALYSIS  (sorted by Zygion_R error, descending)')
hdr = f"{'Sample':<32} {'err_R':>6}  {'err_L':>6}  {'ann1_ZR_X':>10}  {'ann2_ZR_X':>10}  {'dX_R':>6}  {'ann1_ZL_X':>10}  {'ann2_ZL_X':>10}  {'dX_L':>6}  {'dY_R':>6}  {'dZ_R':>6}"
print(hdr)
print('-'*120)

zyg_rows = []
for sname, swapped_pairs, fixed_pairs, mean_raw, mean_aligned, dists_raw, dists_aligned in sample_results:
    folder = DATA_DIR / sname
    n1     = parse_inp(folder / 'pointcloud_n.inp')[NOSE_OFFSET:NOSE_OFFSET+9]
    n2_raw = parse_inp(folder / 'pointcloudn2.inp')[NOSE_OFFSET:NOSE_OFFSET+9]
    n2_s1, _ = align_lr_per_pair(n2_raw, n1)
    n2_al, _ = fix_cross_pair_confusions(n2_s1, n1)

    err_r = dists_aligned[ZR_IDX]
    err_l = dists_aligned[ZL_IDX]
    zr1, zr2 = n1[ZR_IDX], n2_al[ZR_IDX]
    zl1, zl2 = n1[ZL_IDX], n2_al[ZL_IDX]
    dx_r = float(zr2[0] - zr1[0])
    dy_r = float(zr2[1] - zr1[1])
    dz_r = float(zr2[2] - zr1[2])
    dx_l = float(zl2[0] - zl1[0])
    zyg_rows.append((sname, err_r, err_l, zr1, zr2, dx_r, dy_r, dz_r, zl1, zl2, dx_l))

zyg_rows.sort(key=lambda x: x[1], reverse=True)
for row in zyg_rows:
    sname, err_r, err_l, zr1, zr2, dx_r, dy_r, dz_r, zl1, zl2, dx_l = row
    print(f"{sname[:32]:<32} {err_r:>6.1f}  {err_l:>6.1f}  "
          f"{zr1[0]:>10.2f}  {zr2[0]:>10.2f}  {dx_r:>+6.1f}  "
          f"{zl1[0]:>10.2f}  {zl2[0]:>10.2f}  {dx_l:>+6.1f}  "
          f"{dy_r:>+6.1f}  {dz_r:>+6.1f}")

zyg_r_errs = np.array([r[1] for r in zyg_rows])
zyg_l_errs = np.array([r[2] for r in zyg_rows])
print(f"\nZygion_R summary: mean={zyg_r_errs.mean():.2f}  median={np.median(zyg_r_errs):.2f}  std={zyg_r_errs.std():.2f}  max={zyg_r_errs.max():.2f} mm")
print(f"Zygion_L summary: mean={zyg_l_errs.mean():.2f}  median={np.median(zyg_l_errs):.2f}  std={zyg_l_errs.std():.2f}  max={zyg_l_errs.max():.2f} mm")
print(f"\nZygion_R axis error decomposition (dX=left-right, dY=ant-post, dZ=inf-sup):")
all_dx_r = np.array([r[5] for r in zyg_rows])
all_dy_r = np.array([r[6] for r in zyg_rows])
all_dz_r = np.array([r[7] for r in zyg_rows])
print(f"  |dX| mean={np.abs(all_dx_r).mean():.2f} std={np.abs(all_dx_r).std():.2f}")
print(f"  |dY| mean={np.abs(all_dy_r).mean():.2f} std={np.abs(all_dy_r).std():.2f}")
print(f"  |dZ| mean={np.abs(all_dz_r).mean():.2f} std={np.abs(all_dz_r).std():.2f}")
