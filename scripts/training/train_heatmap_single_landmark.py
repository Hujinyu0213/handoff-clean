"""
Heatmap Soft-Argmax Stage-2 Training — 任意单个地标
=====================================================
策略:
  Stage 1 : 直接加载已有模型（不重训）
  Stage 2 : PointNet2HeatmapS2
            - per-point 打分 MLP → softmax → soft-argmax = 预测坐标
            - Loss = SmoothL1(pred, gt) + λ_h * KL(gaussian_heatmap || softmax_scores)

用法:
  python scripts/training/train_heatmap_single_landmark.py --landmark nasal_tip
  python scripts/training/train_heatmap_single_landmark.py --landmark glabella
  python scripts/training/train_heatmap_single_landmark.py --landmark zygion_r --eval-only
"""
import argparse, copy, json, os, sys, zlib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import KFold
from tqdm import tqdm

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
for p in [ROOT_DIR, MODELS_DIR]:
    if p not in sys.path: sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample
try:
    from pointnet2_ops.pointnet2_modules import PointnetSAModuleMSG as PointNetSetAbstractionMsg
except ImportError:
    from pointnet2_utils import PointNetSetAbstractionMsg

# ── 地标注册表 ────────────────────────────────────────────────────────────────
# radius = 如果没有 grid_search_cv eval 结果时使用的默认半径
LANDMARK_REGISTRY = {
    "glabella":  {"index": 0, "default_radius": 0.50},
    "nasion":    {"index": 1, "default_radius": 0.35},
    "rhinion":   {"index": 2, "default_radius": 0.25},
    "nasal_tip": {"index": 3, "default_radius": 0.50},
    "subnasale": {"index": 4, "default_radius": 0.20},
    "alare_r":   {"index": 5, "default_radius": 0.45},
    "alare_l":   {"index": 6, "default_radius": 0.45},
    "zygion_r":  {"index": 7, "default_radius": 0.25},
    "zygion_l":  {"index": 8, "default_radius": 0.60},
}

# ── 超参数 ────────────────────────────────────────────────────────────────────
MAX_POINTS    = 8192
PATCH_POINTS  = 512
RANDOM_SEED   = 42
K_FOLDS       = 5

SIGMA_HEATMAP = 0.04   # 高斯 sigma，归一化单位 ≈ 2mm
LAMBDA_H      = 0.5    # KL 损失权重

BATCH_SIZE_S2    = 32
NUM_EPOCHS_S2    = 200
LR_S2            = 0.001
LR_DECAY_STEP_S2 = 70
LR_DECAY_GAMMA_S2= 0.6
DROPOUT_S2       = 0.3
SA1_RADII_S2     = [0.05, 0.1, 0.2]
SA2_RADII_S2_H   = [0.1,  0.2, 0.4]
CENTER_JITTER    = 0.05

SA1_RADII_S1 = [0.1, 0.2, 0.4]
SA2_RADII_S1 = [0.2, 0.4, 0.8]
DROPOUT_S1   = 0.4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


# ── HeatmapS2 模型 ────────────────────────────────────────────────────────────
class PointNet2HeatmapS2(nn.Module):
    def __init__(self, dropout=0.3, sa1_radii=None):
        super().__init__()
        sa1_radii    = sa1_radii or [0.05, 0.1, 0.2]
        sa1_nsamples = [16, 32, 64]
        self.sa1 = PointNetSetAbstractionMsg(
            npoint=512, radii=sa1_radii, nsamples=sa1_nsamples,
            mlps=[[0,32,32,64],[0,64,64,128],[0,64,96,128]], use_xyz=True)
        self.sa2 = PointNetSetAbstractionMsg(
            npoint=128, radii=SA2_RADII_S2_H, nsamples=[32,64,128],
            mlps=[[320,64,64,128],[320,128,128,256],[320,128,128,256]], use_xyz=True)
        self.global_mlp = nn.Sequential(
            nn.Conv1d(640,256,1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256,128,1), nn.BatchNorm1d(128), nn.ReLU())
        self.score_mlp = nn.Sequential(
            nn.Conv1d(320+128,128,1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(128,64,1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64,1,1))

    def forward(self, xyz):
        B = xyz.shape[0]
        xyz_t = xyz.transpose(1,2).contiguous()
        l1_xyz, l1_f = self.sa1(xyz_t, None)
        l2_xyz, l2_f = self.sa2(l1_xyz, l1_f)
        g = self.global_mlp(l2_f).max(dim=2)[0]
        g_e = g.unsqueeze(2).expand(-1,-1,PATCH_POINTS)
        scores  = self.score_mlp(torch.cat([l1_f, g_e], dim=1)).squeeze(1)
        weights = torch.softmax(scores, dim=1)
        pred    = (weights.unsqueeze(-1) * l1_xyz).sum(dim=1)
        return pred, scores, l1_xyz


# ── 损失 ──────────────────────────────────────────────────────────────────────
def coord_loss(pred, target):
    return F.smooth_l1_loss(pred, target)

def gaussian_heatmap_kl(scores, l1_xyz, gt_residual, sigma=SIGMA_HEATMAP):
    gt   = gt_residual.unsqueeze(1).float()
    dist = torch.norm(l1_xyz.float() - gt, dim=2)
    tgt  = torch.exp(-dist**2 / (2*sigma**2))
    tgt  = tgt / (tgt.sum(dim=1, keepdim=True) + 1e-8)
    lp   = F.log_softmax(scores.float(), dim=1)
    return (tgt * (torch.log(tgt+1e-8) - lp)).sum(dim=1).mean()


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def fps(pts, n, seed=None):
    if device.type == "cuda" and pts.shape[0] >= n:
        try:
            t = torch.from_numpy(pts).float().unsqueeze(0).to(device)
            idx = furthest_point_sample(t, n)
            return pts[idx[0].cpu().numpy()]
        except Exception: pass
    rng = np.random.RandomState(seed or 0)
    idx = rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]


def stable_seed(name: str, base_seed: int = RANDOM_SEED) -> int:
    return (zlib.adler32(name.encode("utf-8")) + int(base_seed)) & 0xFFFFFFFF

def load_data(lm_index):
    names = sorted([d for d in os.listdir(EXPORT_ROOT)
                    if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    feats, labels, scales, valid, full_clouds = [], [], [], [], []
    for name in tqdm(names, desc="加载数据"):
        pc_p = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_p = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        if not (os.path.exists(pc_p) and os.path.exists(lm_p)): continue
        pc = np.load(pc_p).astype(np.float32)
        if pc.shape[0] == 0: continue
        lm = np.load(lm_p).astype(np.float32)
        if lm.ndim == 1: lm = lm.reshape(-1,3)
        if lm.shape[0] < 9: continue
        target   = lm[-9:][lm_index]
        centroid = pc.mean(0);  pc_c = pc - centroid
        scale    = float(np.std(pc_c)); scale = scale if scale > 1e-6 else 1.0
        pc_c /= scale;  target_c = (target - centroid) / scale
        pc_s = fps(pc_c, MAX_POINTS, seed=stable_seed(name, RANDOM_SEED))
        feats.append(pc_s.T.astype(np.float32))
        labels.append(target_c.astype(np.float32))
        scales.append(np.float32(scale));  valid.append(name)
        full_clouds.append(pc_c.astype(np.float32))
    return np.stack(feats), np.stack(labels), np.array(scales, np.float32), valid, full_clouds

def predict_stage1(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            out.append(model(torch.from_numpy(X[i:i+16]).float().to(device)).cpu().numpy())
    return np.concatenate(out).reshape(-1,3)

def augment_batch(pc, lbl, dev):
    pc = pc.to(dev); lbl = lbl.to(dev)
    B, _, N = pc.shape
    th = torch.rand(B,1,1,device=dev)*(2*np.pi/12) - np.pi/12
    c, s = torch.cos(th), torch.sin(th)
    rot = torch.zeros(B,3,3,device=dev)
    rot[:,0,0]=c.flatten(); rot[:,0,1]=-s.flatten()
    rot[:,1,0]=s.flatten(); rot[:,1,1]= c.flatten(); rot[:,2,2]=1.0
    pc_r  = torch.bmm(pc.transpose(1,2), rot)
    lbl_r = torch.bmm(lbl.view(B,1,3), rot).view(B,3)
    sc  = torch.rand(B,1,1,device=dev)*0.1+0.95
    pc_r = pc_r*sc; lbl_r = lbl_r*sc.squeeze(-1)
    sh = torch.rand(B,1,3,device=dev)*0.04-0.02
    pc_r = pc_r+sh; lbl_r = lbl_r+sh.squeeze(1)
    pc_r = pc_r + torch.randn(B,N,3,device=dev)*0.005
    return pc_r.transpose(1,2), lbl_r

def extract_patch(pc_full, center, radius, rng=None):
    dists = np.linalg.norm(pc_full - center, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0: inside = np.argsort(dists)[:PATCH_POINTS]
    rng = np.random if rng is None else rng
    if inside.size < PATCH_POINTS:
        inside = np.concatenate([inside,
            rng.choice(inside, PATCH_POINTS-inside.size, replace=True)])
    else:
        inside = rng.choice(inside, PATCH_POINTS, replace=False)
    return (pc_full[inside]-center).T.astype(np.float32), pc_full[inside]


# ── Patch Dataset ─────────────────────────────────────────────────────────────
class PatchDataset(Dataset):
    def __init__(self, X, Y, coarse, radius, jitter_std, mode="train", mix_prob=0.5):
        self.X, self.Y, self.coarse = X, Y, coarse
        self.radius, self.jitter_std, self.mode = radius, jitter_std, mode
        self.mix_prob = mix_prob
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        pc = self.X[i].T;  gt = self.Y[i];  ctr = self.coarse[i]
        use_gt = (self.mode=="train") and (np.random.rand() < self.mix_prob)
        center = gt if use_gt else ctr
        if self.mode=="train" and self.jitter_std > 0:
            center = center + np.random.normal(0, self.jitter_std, 3).astype(np.float32)
        dists = np.linalg.norm(pc-center, axis=1)
        inside = np.where(dists < self.radius)[0]
        if inside.size == 0: inside = np.argsort(dists)[:PATCH_POINTS]
        if inside.size < PATCH_POINTS:
            inside = np.concatenate([inside,
                np.random.choice(inside, PATCH_POINTS-inside.size, replace=True)])
        else:
            inside = np.random.choice(inside, PATCH_POINTS, replace=False)
        patch    = (pc[inside]-center).T.astype(np.float32)
        residual = (gt-center).astype(np.float32)
        return patch, residual


# ── Stage2 Heatmap 训练（含 K 折寻最优 epoch） ────────────────────────────────
def train_stage2_heatmap(model_s1, Xtr, Ytr, Str, lm_tag, radius):
    ctr_all = predict_stage1(model_s1, Xtr)
    err_all = np.linalg.norm(ctr_all-Ytr, axis=1)
    jitter  = max(CENTER_JITTER, float(np.percentile(err_all, 80)))
    print(f"\n[Heatmap-S2] 地标={lm_tag}  radius={radius:.3f}  jitter={jitter:.4f}")
    print(f"[Heatmap-S2] sigma={SIGMA_HEATMAP}  lambda_h={LAMBDA_H}  "
          f"epochs={NUM_EPOCHS_S2}  K={K_FOLDS}")

    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_best_eps = []

    for fold, (tr_i, val_i) in enumerate(kf.split(Xtr), 1):
        print(f"\n── Heatmap Stage2 折 {fold}/{K_FOLDS} ──")
        Xf, Yf = Xtr[tr_i], Ytr[tr_i]
        Xv, Yv, Sv = Xtr[val_i], Ytr[val_i], Str[val_i]
        ctr_f = predict_stage1(model_s1, Xf)
        ds    = PatchDataset(Xf, Yf, ctr_f, radius, jitter, mode="train")
        loader= DataLoader(ds, batch_size=BATCH_SIZE_S2, shuffle=True)
        model = PointNet2HeatmapS2(dropout=DROPOUT_S2, sa1_radii=SA1_RADII_S2).to(device)
        opt   = torch.optim.Adam(model.parameters(), lr=LR_S2)
        sched = torch.optim.lr_scheduler.StepLR(opt, LR_DECAY_STEP_S2, LR_DECAY_GAMMA_S2)
        ctr_v = predict_stage1(model_s1, Xv)
        best_val, best_ep = float("inf"), NUM_EPOCHS_S2
        for ep in range(1, NUM_EPOCHS_S2+1):
            model.train()
            for patch, res in loader:
                patch, res = patch.to(device), res.to(device)
                patch_a, res_a = augment_batch(patch, res, device)
                opt.zero_grad()
                pred, scores, l1_xyz = model(patch_a)
                loss = coord_loss(pred, res_a) + LAMBDA_H*gaussian_heatmap_kl(scores, l1_xyz, res_a)
                loss.backward(); opt.step()
            sched.step()
            if ep % 20 == 0 or ep == NUM_EPOCHS_S2:
                model.eval()
                errs = []
                for i in range(len(Xv)):
                    pc = Xv[i].T;  ctr = ctr_v[i]
                    p_np, _ = extract_patch(pc, ctr, radius)
                    with torch.no_grad():
                        pr, _, _ = model(torch.from_numpy(p_np[None]).float().to(device))
                    refined = ctr + pr.cpu().numpy().reshape(3)
                    errs.append(np.linalg.norm(refined-Yv[i])*Sv[i])
                val_mm = float(np.mean(errs))
                marker = " <-- 最优" if val_mm < best_val else ""
                print(f"  ep {ep:3d}  val={val_mm:.3f}mm  best={best_val:.3f}mm{marker}")
                if val_mm < best_val:
                    best_val, best_ep = val_mm, ep
        fold_best_eps.append(best_ep)
        print(f"  折{fold} 最优 epoch={best_ep}  val={best_val:.3f}mm")

    best_epoch = int(np.median(fold_best_eps))
    print(f"\n[Heatmap-S2] 中位最优 epoch = {best_epoch}  (折结果: {fold_best_eps})")

    # ── 全量重训 ──────────────────────────────────────────────────────────────
    print(f"\n── 全量重训 {best_epoch} 个 epoch ──")
    ctr_all = predict_stage1(model_s1, Xtr)
    ds_full = PatchDataset(Xtr, Ytr, ctr_all, radius, jitter, mode="train")
    loader  = DataLoader(ds_full, batch_size=BATCH_SIZE_S2, shuffle=True)
    model_f = PointNet2HeatmapS2(dropout=DROPOUT_S2, sa1_radii=SA1_RADII_S2).to(device)
    opt     = torch.optim.Adam(model_f.parameters(), lr=LR_S2)
    sched   = torch.optim.lr_scheduler.StepLR(opt, LR_DECAY_STEP_S2, LR_DECAY_GAMMA_S2)
    best_state = None
    for ep in range(1, best_epoch+1):
        model_f.train()
        acc = 0.0
        for patch, res in loader:
            patch, res = patch.to(device), res.to(device)
            pa, ra = augment_batch(patch, res, device)
            opt.zero_grad()
            pred, scores, l1_xyz = model_f(pa)
            loss = coord_loss(pred, ra) + LAMBDA_H*gaussian_heatmap_kl(scores, l1_xyz, ra)
            loss.backward(); opt.step()
            acc += loss.item()
        sched.step()
        if ep % 20 == 0 or ep == best_epoch:
            print(f"  ep {ep:3d}  loss={acc/max(1,len(loader)):.5f}")
        best_state = copy.deepcopy(model_f.state_dict())
    model_f.load_state_dict(best_state)
    path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_heatmap_stage2_best.pth")
    torch.save(best_state, path)
    print(f"[保存] Heatmap Stage2 → {path}")
    return model_f, best_epoch


# ── 测试集评估 ────────────────────────────────────────────────────────────────
def evaluate(model_s1, model_s2, Xte, Yte, Ste, full_clouds_te, radius, lm_tag, eval_seed=RANDOM_SEED):
    model_s1.eval(); model_s2.eval()
    coarse_mm, refined_mm, snapped_mm = [], [], []
    for i in range(len(Xte)):
        pc_fps = Xte[i].T
        pc_full = full_clouds_te[i]
        ctr_n = predict_stage1(model_s1, Xte[i:i+1])[0]
        rng_i = np.random.RandomState(int(eval_seed) + i)
        p_np, patch_pts = extract_patch(pc_fps, ctr_n, radius, rng=rng_i)
        with torch.no_grad():
            pred_r, scores_t, _ = model_s2(
                torch.from_numpy(p_np[None]).float().to(device))
        pred_r    = pred_r.cpu().numpy().reshape(3)
        refined   = ctr_n + pred_r
        # snap to full raw point cloud (normalised space)
        snap_idx  = np.argmin(np.linalg.norm(pc_full - refined, axis=1))
        snapped   = pc_full[snap_idx]
        sc = Ste[i]
        e_c = np.linalg.norm(ctr_n   - Yte[i]) * sc
        e_r = np.linalg.norm(refined - Yte[i]) * sc
        e_s = np.linalg.norm(snapped - Yte[i]) * sc
        coarse_mm.append(e_c); refined_mm.append(e_r); snapped_mm.append(e_s)
        print(f"  样本{i:2d}  粗定位={e_c:.2f}  soft-argmax={e_r:.2f}  snap-nearest={e_s:.2f}  mm")
    res = {
        "coarse_mean_mm":          round(float(np.mean(coarse_mm)), 4),
        "refined_mean_mm":         round(float(np.mean(refined_mm)), 4),
        "snapped_nearest_mean_mm": round(float(np.mean(snapped_mm)), 4),
    }
    print(f"\n  [{lm_tag}] 均值  粗定位={res['coarse_mean_mm']:.3f}  "
          f"soft-argmax={res['refined_mean_mm']:.3f}  "
          f"snap-nearest={res['snapped_nearest_mean_mm']:.3f}  mm")
    return res


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmark", required=True,
                    choices=list(LANDMARK_REGISTRY.keys()),
                    help="要训练的地标，例如 nasal_tip / glabella / zygion_r ...")
    ap.add_argument("--eval-only", action="store_true",
                    help="跳过训练，直接加载已保存模型进行评估")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED,
                    help="固定随机种子（用于数据拆分与评估采样），默认42")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg      = LANDMARK_REGISTRY[args.landmark]
    lm_index = cfg["index"]
    lm_tag   = args.landmark

    # 从已有 grid_search_cv eval 自动读取最优半径
    cv_eval_path = os.path.join(ROOT_DIR, "results", f"{lm_tag}_grid_search_cv_eval.json")
    if os.path.exists(cv_eval_path):
        with open(cv_eval_path) as f:
            radius = json.load(f)["radius_used"]
        print(f"[半径] 从 CV eval 读取: {radius}")
    else:
        radius = cfg["default_radius"]
        print(f"[半径] 使用默认值: {radius}")

    print(f"\n{'='*65}")
    print(f"  Heatmap Stage-2 训练  |  地标: {lm_tag}  (index {lm_index})")
    print(f"  radius={radius}  sigma={SIGMA_HEATMAP}  lambda_h={LAMBDA_H}")
    print(f"{'='*65}\n")

    X, Y, Scales, names, full_clouds = load_data(lm_index)
    print(f"共加载 {len(X)} 个样本")

    n = len(X);  n_test = max(1, int(n*0.1))
    rng = np.random.RandomState(args.seed)
    test_idx  = rng.choice(n, n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    Xtr, Ytr, Str = X[train_idx], Y[train_idx], Scales[train_idx]
    Xte, Yte, Ste = X[test_idx],  Y[test_idx],  Scales[test_idx]
    full_clouds_te = [full_clouds[i] for i in test_idx]
    print(f"训练: {len(Xtr)}  测试: {len(Xte)}")

    s1_path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_stage1_final.pth")
    if not os.path.exists(s1_path):
        sys.exit(f"[错误] Stage1 模型不存在: {s1_path}\n"
                 f"  请先运行: python scripts/training/train_single_landmark.py --landmark {lm_tag}")

    print(f"\n加载 Stage1: {s1_path}")
    model_s1 = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                                sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
    model_s1.load_state_dict(torch.load(s1_path, map_location=device, weights_only=False))
    model_s1.eval()
    print("  Stage1 加载完成")

    if args.eval_only:
        s2_path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_heatmap_stage2_best.pth")
        if not os.path.exists(s2_path):
            sys.exit(f"[错误] Heatmap Stage2 模型不存在: {s2_path}")
        model_s2 = PointNet2HeatmapS2(dropout=DROPOUT_S2, sa1_radii=SA1_RADII_S2).to(device)
        model_s2.load_state_dict(torch.load(s2_path, map_location=device, weights_only=False))
        model_s2.eval()
        print(f"  HeatmapS2 加载完成: {s2_path}")
        best_epoch = None
    else:
        ctr_te = predict_stage1(model_s1, Xte)
        s1_errs = np.linalg.norm(ctr_te-Yte, axis=1) * Ste
        print(f"\nStage1 测试误差: mean={s1_errs.mean():.3f}  median={np.median(s1_errs):.3f}  mm")
        model_s2, best_epoch = train_stage2_heatmap(model_s1, Xtr, Ytr, Str, lm_tag, radius)

    # 评估
    print(f"\n── 测试集评估 ({lm_tag}, {len(Xte)} 个样本) ──")
    results = evaluate(model_s1, model_s2, Xte, Yte, Ste, full_clouds_te, radius, lm_tag, eval_seed=args.seed)

    # 与基线对比
    baseline_path = os.path.join(ROOT_DIR, "results", f"{lm_tag}_grid_search_cv_eval.json")
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline = json.load(f)
        print(f"\n{'─'*52}")
        print(f"  对比: {lm_tag}")
        print(f"{'─'*52}")
        print(f"  {'方法':<28}  soft-argmax  snap-nearest")
        print(f"  {'─'*48}")
        print(f"  {'基线（直接回归 + CV）':28s}  "
              f"{baseline['refined_mean_mm']:.3f}mm      {baseline['snapped_mean_mm']:.3f}mm")
        print(f"  {'Heatmap Soft-Argmax':28s}  "
              f"{results['refined_mean_mm']:.3f}mm      {results['snapped_nearest_mean_mm']:.3f}mm")
        dr = results['refined_mean_mm'] - baseline['refined_mean_mm']
        ds = results['snapped_nearest_mean_mm'] - baseline['snapped_mean_mm']
        print(f"  {'变化':28s}  {'+' if dr>0 else ''}{dr:.3f}mm      {'+' if ds>0 else ''}{ds:.3f}mm")
        print(f"{'─'*52}")
        results["baseline_refined_mm"] = baseline["refined_mean_mm"]
        results["baseline_snapped_mm"] = baseline["snapped_mean_mm"]
        results["delta_refined_mm"]    = round(dr, 4)
        results["delta_snapped_mm"]    = round(ds, 4)

    results.update({
        "landmark": lm_tag, "n_test": len(Xte), "radius": radius,
        "sigma": SIGMA_HEATMAP, "lambda_h": LAMBDA_H,
        "best_epoch": best_epoch, "method": "heatmap_softargmax",
    })
    out = os.path.join(ROOT_DIR, "results", f"{lm_tag}_heatmap_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] {out}")


if __name__ == "__main__":
    main()
