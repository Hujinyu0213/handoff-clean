"""
eval_per_sample.py — 重新计算 flip_v3 seed=42 的每个测试样本误差和 std
只用原始100个样本（非HA），复现训练时的数据划分
"""
import os, sys, numpy as np, torch
sys.path.insert(0, r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject')
sys.path.insert(0, r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\models')
sys.path.insert(0, r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\scripts\utils')
os.chdir(r'C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject')

# ──────────────────────────────────────────────────────────────────────────────
# Import the training script as a module (reuse its functions)
# ──────────────────────────────────────────────────────────────────────────────
import importlib.util, types

spec = importlib.util.spec_from_file_location(
    "flip_v3",
    r"C:\Users\mkale\Desktop\Pointnet_Pointnet2_pytorch-master\PointFeatureProject\scripts\training\train_heatmap_joint_flip_v3.py"
)

# Patch sys.argv so argparse doesn't complain
import sys; sys.argv = ["train_heatmap_joint_flip_v3.py"]
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)   # loads everything but doesn't call main()

# Override EXPORT_ROOT to use only original (non-HA) samples
import tqdm as _tqdm
EXPORT_ROOT = mod.EXPORT_ROOT
device = mod.device

# Load only original (non-HA) samples
print("[INFO] 加载原始100个样本（过滤掉_HA）...")
sample_names = sorted([d for d in os.listdir(EXPORT_ROOT)
                       if os.path.isdir(os.path.join(EXPORT_ROOT, d))
                       and not d.endswith('_HA')])
print(f"  原始样本数: {len(sample_names)}")

X_list, Y_list, S_list, valid, clouds, tris = [], [], [], [], [], []
for name in sample_names:
    pc_p  = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
    lm_p  = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
    tri_p = os.path.join(EXPORT_ROOT, name, "triangles.npy")
    if not (os.path.exists(pc_p) and os.path.exists(lm_p)): continue
    pc = np.load(pc_p).astype(np.float32)
    if pc.shape[0] == 0: continue
    lm = np.load(lm_p).astype(np.float32)
    if lm.ndim == 1: lm = lm.reshape(-1, 3)
    if lm.shape[0] < 9: continue
    lm9 = lm[-9:]
    centroid = pc.mean(0)
    pc_c = pc - centroid
    scale = float(np.std(pc_c))
    scale = scale if scale > 1e-6 else 1.0
    pc_c /= scale
    lm9_c = (lm9 - centroid) / scale
    samp_seed = abs(hash(name)) % 10000
    if os.path.exists(tri_p):
        _tri_tmp = np.load(tri_p)
        pc_fps = mod.sample_mesh_uniform(pc_c, _tri_tmp, mod.MAX_POINTS, seed=samp_seed)
    else:
        pc_fps = mod.fps(pc_c, mod.MAX_POINTS, seed=samp_seed)
    X_list.append(pc_fps.T.astype(np.float32))
    Y_list.append(lm9_c.astype(np.float32))
    S_list.append(np.float32(scale))
    valid.append(name)
    clouds.append(pc_c.astype(np.float32))
    if os.path.exists(tri_p):
        tris.append(np.load(tri_p))
    else:
        tris.append(None)

X = np.stack(X_list)
Y = np.stack(Y_list)
S = np.array(S_list, dtype=np.float32)
print(f"  已加载 {len(X)} 个样本")

# ── 复现 seed=42 的 80/20 拆分 ────────────────────────────────────────────────
seed = 42
rng = np.random.RandomState(seed)
N = len(X)
n_test = max(1, int(N * 0.20))
test_idx  = rng.choice(N, n_test, replace=False)
train_idx = np.setdiff1d(np.arange(N), test_idx)
Xte, Yte, Ste = X[test_idx], Y[test_idx], S[test_idx]
full_clouds_te = [clouds[i] for i in test_idx]
triangles_te   = [tris[i]   for i in test_idx]
test_names     = [valid[i]  for i in test_idx]
print(f"  测试集: {len(test_names)} 个样本")

# ── 加载已训练模型 ─────────────────────────────────────────────────────────────
tag = "seed42_sigma0.05"
MODELS_DIR = mod.MODELS_DIR
s1_path = os.path.join(MODELS_DIR, f"joint_stage1_{tag}.pth")
s2_path = os.path.join(MODELS_DIR, f"joint_heatmap_s2_{tag}.pth")

model_s1 = mod.build_s1_model().to(device)
model_s1.load_state_dict(torch.load(s1_path, map_location=device, weights_only=False))
model_s1.eval()

model_s2 = mod.JointHeatmapS2(n_landmarks=mod.N_LANDMARKS, dropout=mod.DROPOUT_S2,
                                sa1_radii=mod.SA1_RADII_S2).to(device)
model_s2.load_state_dict(torch.load(s2_path, map_location=device, weights_only=False))
model_s2.eval()
print("  模型加载完毕")

# ── 逐样本推理 ─────────────────────────────────────────────────────────────────
LANDMARK_NAMES = mod.LANDMARK_NAMES
N_LM = mod.N_LANDMARKS
RADII = mod.RADII
PATCH_POINTS = mod.PATCH_POINTS

rng2 = np.random.RandomState(42)

per_sample_snap_mesh = []   # (n_test, 9)  per-sample per-landmark snap-mesh误差
per_sample_mean = []        # (n_test,)     per-sample 9地标均值

print("\n逐样本推理中...")
for i in range(len(Xte)):
    pc_fps  = Xte[i].T
    pc_full = full_clouds_te[i]
    tri     = triangles_te[i]
    gt_all  = Yte[i]
    sc      = Ste[i]
    ctr_all = mod.predict_stage1(model_s1, Xte[i:i+1])[0]

    sample_patches = []
    for k in range(N_LM):
        r = RADII[k]; ctr = ctr_all[k]
        dists = np.linalg.norm(pc_fps - ctr, axis=1)
        inside = np.where(dists < r)[0]
        if inside.size == 0: inside = np.argsort(dists)[:PATCH_POINTS]
        if inside.size < PATCH_POINTS:
            inside = np.concatenate([inside, rng2.choice(inside, PATCH_POINTS-inside.size, replace=True)])
        else:
            inside = rng2.choice(inside, PATCH_POINTS, replace=False)
        patch = (pc_fps[inside] - ctr).T.astype(np.float32)
        sample_patches.append(torch.from_numpy(patch[None]).float().to(device))

    with torch.no_grad():
        preds_i, _, _ = model_s2(sample_patches)

    errs_lm = []
    for k in range(N_LM):
        gt      = gt_all[k]
        ctr     = ctr_all[k]
        pred_r  = preds_i[k].cpu().numpy().reshape(3)
        refined = ctr + pred_r
        snap_sf = mod.snap_to_mesh(refined, pc_full, tri)
        errs_lm.append(float(np.linalg.norm(snap_sf - gt) * sc))

    per_sample_snap_mesh.append(errs_lm)
    per_sample_mean.append(float(np.mean(errs_lm)))

per_sample_snap_mesh = np.array(per_sample_snap_mesh)  # (20, 9)
per_sample_mean = np.array(per_sample_mean)             # (20,)

# ── 打印结果 ─────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print(f"  flip_v3 | seed=42 | sigma=0.05 | snap-mesh | N=20测试样本")
print("="*80)

# 每个测试样本的误差
print(f"\n{'#':>3}  {'样本名':<36}  {'9地标均值':>9}  (mm)")
print("-"*65)
for i in range(len(test_names)):
    nm = test_names[i][:35]
    print(f"{i+1:>3}  {nm:<36}  {per_sample_mean[i]:>9.3f}")
print("-"*65)
print(f"{'均值':>40}  {per_sample_mean.mean():>9.3f}")
print(f"{'std':>40}  {per_sample_mean.std():>9.3f}")
print(f"{'min':>40}  {per_sample_mean.min():>9.3f}")
print(f"{'max':>40}  {per_sample_mean.max():>9.3f}")

# 每个地标的 mean ± std（跨20测试样本）
print("\n" + "-"*60)
print(f"  每个地标 mean ± std（20测试样本间的变化）")
print("-"*60)
print(f"  {'地标':<12}  {'mean':>6}  {'std':>6}  {'min':>6}  {'max':>6}  (mm)")
print("  " + "-"*45)
for k, lm in enumerate(LANDMARK_NAMES):
    col = per_sample_snap_mesh[:, k]
    print(f"  {lm:<12}  {col.mean():6.3f}  {col.std():6.3f}  {col.min():6.3f}  {col.max():6.3f}")
all_flat = per_sample_snap_mesh.flatten()
print("  " + "-"*45)
print(f"  {'OVERALL':<12}  {all_flat.mean():6.3f}  {all_flat.std():6.3f}  {all_flat.min():6.3f}  {all_flat.max():6.3f}")
print()
