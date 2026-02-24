"""
Heatmap Stage-2 Training for nasal_tip
=======================================
Strategy
--------
Stage 1  : loaded from the existing model  (no re-training)
Stage 2  : NEW  PointNet2HeatmapS2
           - sa1 with npoint=512 keeps ALL 512 patch points
           - per-point scoring MLP  →  softmax  →  soft-argmax  = predicted residual
           - Loss = SmoothL1(pred, gt) + λ * KL(predicted_distribution, target_Gaussian)

Run:
    python scripts/training/train_heatmap_nasal_tip.py
"""
import copy, json, os, sys, zlib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.model_selection import KFold
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT= os.path.join(ROOT_DIR, "data", "pointcloud")
for p in [ROOT_DIR, MODELS_DIR]:
    if p not in sys.path: sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

try:
    from pointnet2_ops.pointnet2_modules import (
        PointnetSAModuleMSG as PointNetSetAbstractionMsg,
    )
except ImportError:
    from pointnet2_utils import PointNetSetAbstractionMsg

# ── Config ────────────────────────────────────────────────────────────────────
LM_TAG        = "nasal_tip"
LM_INDEX      = 3           # position in last-9 array
STAGE2_RADIUS = 0.50        # best from grid_search_cv
SIGMA_HEATMAP = 0.04        # Gaussian sigma in normalised units (~2-3mm)
LAMBDA_H      = 0.5         # weight of KL heatmap loss

MAX_POINTS    = 8192
PATCH_POINTS  = 512
RANDOM_SEED   = 42
K_FOLDS       = 5

BATCH_SIZE_S2    = 32
NUM_EPOCHS_S2    = 200       # longer than baseline (140) to benefit from richer loss signal
LR_S2            = 0.001
LR_DECAY_STEP_S2 = 70
LR_DECAY_GAMMA_S2= 0.6
DROPOUT_S2       = 0.3
SA1_RADII_S2     = [0.05, 0.1, 0.2]
# For the heatmap model we also need SA2 but only for global features used in scoring MLP
SA2_RADII_S2_H   = [0.1, 0.2, 0.4]
CENTER_JITTER    = 0.05

# Stage1 hyper-params (needed to construct the model for loading)
SA1_RADII_S1 = [0.1, 0.2, 0.4]
SA2_RADII_S1 = [0.2, 0.4, 0.8]
DROPOUT_S1   = 0.4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


# ── Heatmap Model ─────────────────────────────────────────────────────────────
class PointNet2HeatmapS2(nn.Module):
    """
    Per-point softmax scoring over a 512-pt patch.
    Returns  (pred_residual (B,3),  raw_scores (B,512),  l1_xyz (B,512,3))
    The predicted residual is the soft-argmax: sum_i(w_i * p_i)
    """
    def __init__(self, dropout=0.3, sa1_radii=None):
        super().__init__()
        sa1_radii    = sa1_radii or [0.05, 0.1, 0.2]
        sa1_nsamples = [16, 32, 64]
        in_channel   = 0   # no normals
        # SA1: keeps 512 points (npoint == input size), aggregates local neighbourhoods
        self.sa1 = PointNetSetAbstractionMsg(
            npoint=512,
            radii=sa1_radii,
            nsamples=sa1_nsamples,
            mlps=[
                [in_channel, 32, 32, 64],
                [in_channel, 64, 64, 128],
                [in_channel, 64, 96, 128],
            ],
            use_xyz=True,
        )
        # After sa1: feat_dim = 64+128+128 = 320
        # Global context branch (SA2 → SA3) to generate a global descriptor
        # that conditions the per-point scoring (broadcast)
        self.sa2 = PointNetSetAbstractionMsg(
            npoint=128,
            radii=SA2_RADII_S2_H,
            nsamples=[32, 64, 128],
            mlps=[
                [320, 64, 64, 128],
                [320, 128, 128, 256],
                [320, 128, 128, 256],
            ],
            use_xyz=True,
        )
        # Global pooling
        self.global_mlp = nn.Sequential(
            nn.Conv1d(640, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        # Per-point scoring (local feats 320 + global ctx 128 = 448 → 64 → 1)
        self.score_mlp = nn.Sequential(
            nn.Conv1d(320 + 128, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(128, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 1, 1),
        )

    def forward(self, xyz):
        # xyz: (B, 3, 512)
        B = xyz.shape[0]
        xyz_t = xyz.transpose(1, 2).contiguous()           # (B, 512, 3)

        l1_xyz, l1_feats = self.sa1(xyz_t, None)           # (B,512,3), (B,320,512)
        l2_xyz, l2_feats = self.sa2(l1_xyz, l1_feats)     # (B,128,3), (B,640,128)

        # Global descriptor: max-pool over 128 points
        g = self.global_mlp(l2_feats)                      # (B,128,128)
        g = g.max(dim=2)[0]                                # (B,128)
        g_expand = g.unsqueeze(2).expand(-1, -1, PATCH_POINTS)  # (B,128,512)

        # Combine local + global → per-point score
        combined = torch.cat([l1_feats, g_expand], dim=1)  # (B,448,512)
        scores   = self.score_mlp(combined).squeeze(1)     # (B,512)

        weights  = torch.softmax(scores, dim=1)             # (B,512)
        pred     = (weights.unsqueeze(-1) * l1_xyz).sum(dim=1)  # (B,3)
        return pred, scores, l1_xyz


# ── Losses ────────────────────────────────────────────────────────────────────
def coord_loss(pred, target):
    return F.smooth_l1_loss(pred, target)


def gaussian_heatmap_kl(scores, l1_xyz, gt_residual, sigma=SIGMA_HEATMAP):
    """
    KL(target_gaussian || softmax(scores))
    gt_residual: (B, 3) — GT position in local patch coords
    l1_xyz:      (B, 512, 3)
    scores:      (B, 512)
    """
    gt  = gt_residual.unsqueeze(1).float()                # (B, 1, 3)
    dists = torch.norm(l1_xyz.float() - gt, dim=2)        # (B, 512)
    target = torch.exp(-dists**2 / (2 * sigma ** 2))
    target = target / (target.sum(dim=1, keepdim=True) + 1e-8)  # normalise

    log_pred = F.log_softmax(scores.float(), dim=1)
    kl = (target * (torch.log(target + 1e-8) - log_pred)).sum(dim=1).mean()
    return kl


# ── Utilities (copy from train_single_landmark) ───────────────────────────────
def fps(pts, n, seed=None):
    if device.type == "cuda" and pts.shape[0] >= n:
        try:
            t = torch.from_numpy(pts).float().unsqueeze(0).to(device)
            idx = furthest_point_sample(t, n)
            return pts[idx[0].cpu().numpy()]
        except Exception:
            pass
    rng = np.random.RandomState(seed if seed is not None else 0)
    idx = rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]


def stable_seed(name: str, base_seed: int = RANDOM_SEED) -> int:
    return (zlib.adler32(name.encode("utf-8")) + int(base_seed)) & 0xFFFFFFFF


def load_data():
    names = sorted([d for d in os.listdir(EXPORT_ROOT)
                    if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    feats, labels, scales, valid_names, full_clouds = [], [], [], [], []
    for name in tqdm(names, desc="Loading data"):
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        if not (os.path.exists(pc_path) and os.path.exists(lm_path)):
            continue
        pc = np.load(pc_path).astype(np.float32)
        if pc.shape[0] == 0: continue
        lm = np.load(lm_path).astype(np.float32)
        if lm.ndim == 1: lm = lm.reshape(-1, 3)
        if lm.shape[0] < 9: continue

        target   = lm[-9:][LM_INDEX]
        centroid = pc.mean(0)
        pc_c     = pc - centroid
        scale    = float(np.std(pc_c)); scale = scale if scale > 1e-6 else 1.0
        pc_c    /= scale
        target_c = (target - centroid) / scale
        pc_s     = fps(pc_c, MAX_POINTS, seed=stable_seed(name, RANDOM_SEED))
        feats.append(pc_s.T.astype(np.float32))
        labels.append(target_c.astype(np.float32))
        scales.append(np.float32(scale))
        valid_names.append(name)
        full_clouds.append(pc_c.astype(np.float32))
    return (np.stack(feats), np.stack(labels),
            np.array(scales, dtype=np.float32), valid_names, full_clouds)


def predict_stage1(model, X):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            batch = torch.from_numpy(X[i:i+16]).float().to(device)
            preds.append(model(batch).cpu().numpy())
    return np.concatenate(preds, 0).reshape(-1, 3)


def augment_batch(pc, lbl, device_):
    pc  = pc.to(device_)
    lbl = lbl.to(device_)
    B, _, N = pc.shape
    theta = (torch.rand(B, 1, 1, device=device_) * (2 * np.pi / 12) - np.pi / 12)
    c, s = torch.cos(theta), torch.sin(theta)
    rot  = torch.zeros(B, 3, 3, device=device_)
    rot[:, 0, 0] = c.flatten(); rot[:, 0, 1] = -s.flatten()
    rot[:, 1, 0] = s.flatten(); rot[:, 1, 1] =  c.flatten()
    rot[:, 2, 2] = 1.0
    pc_rot  = torch.bmm(pc.transpose(1, 2), rot)
    lbl_rot = torch.bmm(lbl.view(B, 1, 3), rot).view(B, 3)
    scale   = torch.rand(B, 1, 1, device=device_) * 0.1 + 0.95
    pc_rot  = pc_rot * scale; lbl_rot = lbl_rot * scale.squeeze(-1)
    shift   = (torch.rand(B, 1, 3, device=device_) * 0.04 - 0.02)
    pc_rot  = pc_rot + shift; lbl_rot = lbl_rot + shift.squeeze(1)
    pc_rot  = pc_rot + torch.randn(B, N, 3, device=device_) * 0.005
    return pc_rot.transpose(1, 2), lbl_rot


# ── Patch Dataset ─────────────────────────────────────────────────────────────
class PatchDataset(Dataset):
    def __init__(self, X, Y, coarse, radius, jitter_std, mode="train", mix_prob=0.5):
        self.X, self.Y, self.coarse = X, Y, coarse
        self.radius, self.jitter_std, self.mode = radius, jitter_std, mode
        self.mix_prob = mix_prob

    def __len__(self): return len(self.X)

    def __getitem__(self, i):
        pc  = self.X[i].T                    # (N, 3)
        gt  = self.Y[i]                      # (3,)
        ctr = self.coarse[i]                 # (3,)
        use_gt = (self.mode == "train") and (np.random.rand() < self.mix_prob)
        center = gt if use_gt else ctr
        if self.mode == "train" and self.jitter_std > 0:
            center = center + np.random.normal(0, self.jitter_std, 3).astype(np.float32)
        dists  = np.linalg.norm(pc - center, axis=1)
        inside = np.where(dists < self.radius)[0]
        if inside.size == 0:
            inside = np.argsort(dists)[:PATCH_POINTS]
        if inside.size < PATCH_POINTS:
            inside = np.concatenate([inside,
                np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)])
        else:
            inside = np.random.choice(inside, PATCH_POINTS, replace=False)
        patch    = (pc[inside] - center).T.astype(np.float32)   # (3, 512)
        residual = (gt - center).astype(np.float32)              # (3,)
        return patch, residual


# ── Extract patch for inference ───────────────────────────────────────────────
def extract_patch(pc_full, center, radius):
    """pc_full: (N,3) np array.  Returns (3,512) patch centered on `center`."""
    dists  = np.linalg.norm(pc_full - center, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0:
        inside = np.argsort(dists)[:PATCH_POINTS]
    if inside.size < PATCH_POINTS:
        inside = np.concatenate([inside,
            np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)])
    else:
        inside = np.random.choice(inside, PATCH_POINTS, replace=False)
    return (pc_full[inside] - center).T.astype(np.float32), pc_full[inside]


# ── K-fold CV on heatmap stage2 to pick the best checkpoint ──────────────────
def train_stage2_heatmap(model_s1, Xtr, Ytr, Str, radius):
    ctr_all   = predict_stage1(model_s1, Xtr)
    err_all   = np.linalg.norm(ctr_all - Ytr, axis=1)
    jitter    = max(CENTER_JITTER, float(np.percentile(err_all, 80)))
    print(f"[Stage2-Heatmap] radius={radius:.3f}  jitter={jitter:.4f}")

    # ── K-fold to find best epoch ────────────────────────────────────────────
    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_best_eps = []

    for fold, (tr_i, val_i) in enumerate(kf.split(Xtr), 1):
        print(f"\n── Heatmap Stage2 Fold {fold}/{K_FOLDS} ──")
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

        for ep in range(1, NUM_EPOCHS_S2 + 1):
            model.train()
            for patch, res in loader:
                patch, res = patch.to(device), res.to(device)
                patch_a, res_a = augment_batch(patch, res, device)
                opt.zero_grad()
                pred, scores, l1_xyz = model(patch_a)
                loss = (coord_loss(pred, res_a)
                        + LAMBDA_H * gaussian_heatmap_kl(scores, l1_xyz, res_a))
                loss.backward()
                opt.step()
            sched.step()

            if ep % 20 == 0 or ep == NUM_EPOCHS_S2:
                model.eval()
                errs = []
                for i in range(len(Xv)):
                    pc  = Xv[i].T
                    ctr = ctr_v[i]
                    p_np, _ = extract_patch(pc, ctr, radius)
                    with torch.no_grad():
                        pred_r, _, _ = model(
                            torch.from_numpy(p_np[None]).float().to(device))
                    refined = ctr + pred_r.cpu().numpy().reshape(3)
                    errs.append(np.linalg.norm(refined - Yv[i]) * Sv[i])
                val_mm = float(np.mean(errs))
                print(f"  ep {ep:3d}  val={val_mm:.3f}mm  best={best_val:.3f}mm")
                if val_mm < best_val:
                    best_val, best_ep = val_mm, ep
        fold_best_eps.append(best_ep)
        print(f"  Fold {fold}: best epoch = {best_ep}  (val={best_val:.3f}mm)")

    best_epoch = int(np.median(fold_best_eps))
    print(f"\n[Stage2-Heatmap] Median best epoch across folds: {best_epoch}")

    # ── Full retrain on ALL train data up to best_epoch ──────────────────────
    print(f"\n── Heatmap Stage2 Full Retrain ({best_epoch} epochs) ──")
    ctr_all = predict_stage1(model_s1, Xtr)
    ds_full = PatchDataset(Xtr, Ytr, ctr_all, radius, jitter, mode="train")
    loader  = DataLoader(ds_full, batch_size=BATCH_SIZE_S2, shuffle=True)

    model_f = PointNet2HeatmapS2(dropout=DROPOUT_S2, sa1_radii=SA1_RADII_S2).to(device)
    opt     = torch.optim.Adam(model_f.parameters(), lr=LR_S2)
    sched   = torch.optim.lr_scheduler.StepLR(opt, LR_DECAY_STEP_S2, LR_DECAY_GAMMA_S2)

    best_val2, best_state2 = float("inf"), None

    for ep in range(1, best_epoch + 1):
        model_f.train()
        acc = 0.0
        for patch, res in loader:
            patch, res = patch.to(device), res.to(device)
            patch_a, res_a = augment_batch(patch, res, device)
            opt.zero_grad()
            pred, scores, l1_xyz = model_f(patch_a)
            loss = (coord_loss(pred, res_a)
                    + LAMBDA_H * gaussian_heatmap_kl(scores, l1_xyz, res_a))
            loss.backward(); opt.step()
            acc += loss.item()
        sched.step()
        # quick train-set loss tracking (no validation, just watch convergence)
        if ep % 20 == 0 or ep == best_epoch:
            print(f"  ep {ep:3d}  loss={acc/max(1,len(loader)):.5f}")
        best_val2 = acc   # track last loss
        best_state2 = copy.deepcopy(model_f.state_dict())

    model_f.load_state_dict(best_state2)
    path = os.path.join(MODELS_DIR, f"pointnet2_{LM_TAG}_heatmap_stage2_best.pth")
    torch.save(best_state2, path)
    print(f"[SAVED] Heatmap Stage2 → {path}")
    return model_f, best_epoch


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(model_s1, model_s2, Xte, Yte, Ste, full_clouds_te, radius):
    model_s1.eval(); model_s2.eval()
    coarse_mm, refined_mm, snapped_mm = [], [], []

    for i in range(len(Xte)):
        pc_fps = Xte[i].T                       # (N, 3)
        pc_full = full_clouds_te[i]
        ctr_n = predict_stage1(model_s1, Xte[i:i+1])[0]

        p_np, patch_pts = extract_patch(pc_fps, ctr_n, radius)
        with torch.no_grad():
            pred_r, scores_t, l1_xyz_t = model_s2(
                torch.from_numpy(p_np[None]).float().to(device))
        pred_r = pred_r.cpu().numpy().reshape(3)
        refined = ctr_n + pred_r

        # Snap 1: nearest point on raw full cloud (normalised space)
        snap_idx     = np.argmin(np.linalg.norm(pc_full - refined, axis=1))
        snapped      = pc_full[snap_idx]

        # Snap 2: argmax of heatmap scores (hard peak)
        scores_np   = scores_t.cpu().numpy()[0]
        snap_hm_idx = int(np.argmax(scores_np))
        snapped_hm  = ctr_n + p_np.T[snap_hm_idx]

        sc = Ste[i]
        e_c  = np.linalg.norm(ctr_n      - Yte[i]) * sc
        e_r  = np.linalg.norm(refined    - Yte[i]) * sc
        e_s  = np.linalg.norm(snapped    - Yte[i]) * sc
        e_sh = np.linalg.norm(snapped_hm - Yte[i]) * sc
        coarse_mm.append(e_c); refined_mm.append(e_r); snapped_mm.append(e_s)
        print(f"  sample {i:2d}  coarse={e_c:.2f}  soft-argmax={e_r:.2f}  "
              f"snap-nearest={e_s:.2f}  snap-hm={e_sh:.2f}  mm")

    res = {
        "coarse_mean_mm":          round(float(np.mean(coarse_mm)), 4),
        "refined_mean_mm":         round(float(np.mean(refined_mm)), 4),
        "snapped_nearest_mean_mm": round(float(np.mean(snapped_mm)), 4),
    }
    print(f"\n  MEAN  coarse={res['coarse_mean_mm']:.3f}  "
          f"soft-argmax={res['refined_mean_mm']:.3f}  "
          f"snap-nearest={res['snapped_nearest_mean_mm']:.3f}  mm")
    return res


# ── Main ──────────────────────────────────────────────────────────────────────
def load_models_for_eval():
    """Load both Stage1 and Heatmap Stage2 from saved weights."""
    s1_path = os.path.join(MODELS_DIR, f"pointnet2_{LM_TAG}_stage1_final.pth")
    s2_path = os.path.join(MODELS_DIR, f"pointnet2_{LM_TAG}_heatmap_stage2_best.pth")
    model_s1 = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                                sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
    model_s1.load_state_dict(torch.load(s1_path, map_location=device, weights_only=False))
    model_s1.eval()
    model_s2 = PointNet2HeatmapS2(dropout=DROPOUT_S2, sa1_radii=SA1_RADII_S2).to(device)
    model_s2.load_state_dict(torch.load(s2_path, map_location=device, weights_only=False))
    model_s2.eval()
    print(f"  Stage1 loaded: {s1_path}")
    print(f"  HeatmapS2 loaded: {s2_path}")
    return model_s1, model_s2


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true",
                    help="Skip training; load saved model and evaluate")
    args = ap.parse_args()

    print(f"\n{'='*65}")
    print(f"  Heatmap Stage-2 Training  |  landmark: {LM_TAG}")
    print(f"  radius={STAGE2_RADIUS}  sigma={SIGMA_HEATMAP}  lambda_h={LAMBDA_H}")
    print(f"{'='*65}\n")

    # Load data
    X, Y, Scales, names, full_clouds = load_data()
    print(f"Loaded {len(X)} samples.")

    # Fixed train/test split (same as existing pipelines: seed=42, 10% test)
    n = len(X)
    n_test = max(1, int(n * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx  = rng.choice(n, n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    Xtr, Ytr, Str = X[train_idx], Y[train_idx], Scales[train_idx]
    Xte, Yte, Ste = X[test_idx],  Y[test_idx],  Scales[test_idx]
    full_clouds_te = [full_clouds[i] for i in test_idx]
    print(f"Train: {len(Xtr)}  Test: {len(Xte)}")

    if args.eval_only:
        print("\n[EVAL-ONLY] Loading saved models...")
        model_s1, model_s2 = load_models_for_eval()
        best_epoch = None
    else:
        # Load existing Stage1 model
        s1_path = os.path.join(MODELS_DIR, f"pointnet2_{LM_TAG}_stage1_final.pth")
        print(f"\nLoading Stage1 from: {s1_path}")
        model_s1 = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                                    sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
        model_s1.load_state_dict(torch.load(s1_path, map_location=device, weights_only=False))
        model_s1.eval()
        print("  Stage1 loaded OK.\n")

        # Quick Stage1 coarse error on test set
        ctr_te = predict_stage1(model_s1, Xte)
        s1_errs_mm = np.linalg.norm(ctr_te - Yte, axis=1) * Ste
        print(f"Stage1 test error: mean={s1_errs_mm.mean():.3f}  "
              f"median={np.median(s1_errs_mm):.3f}  mm\n")

        # Train Heatmap Stage2
        model_s2, best_epoch = train_stage2_heatmap(model_s1, Xtr, Ytr, Str, STAGE2_RADIUS)

    # Evaluate
    print(f"\n── Final Evaluation on {len(Xte)} test samples ──")
    results = evaluate(model_s1, model_s2, Xte, Yte, Ste, full_clouds_te, STAGE2_RADIUS)

    # Compare with baseline
    baseline_path = os.path.join(ROOT_DIR, "results", f"{LM_TAG}_grid_search_cv_eval.json")
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline = json.load(f)
        print(f"\n{'─'*50}")
        print(f"  Comparison  {LM_TAG}")
        print(f"{'─'*50}")
        print(f"  {'Method':<28}  soft-argmax  snap-nearest")
        print(f"  {'─'*52}")
        print(f"  {'Baseline (direct regression)':28s}  "
              f"{baseline['refined_mean_mm']:.3f}mm      {baseline['snapped_mean_mm']:.3f}mm")
        print(f"  {'Heatmap (soft-argmax + KL)':28s}  "
              f"{results['refined_mean_mm']:.3f}mm      {results['snapped_nearest_mean_mm']:.3f}mm")
        delta_r = results['refined_mean_mm'] - baseline['refined_mean_mm']
        delta_s = results['snapped_nearest_mean_mm'] - baseline['snapped_mean_mm']
        sign_r  = '+' if delta_r > 0 else ''
        sign_s  = '+' if delta_s > 0 else ''
        print(f"  {'Delta':28s}  {sign_r}{delta_r:.3f}mm   {sign_s}{delta_s:.3f}mm")
        print(f"{'─'*50}")
        results["baseline_refined_mm"] = baseline["refined_mean_mm"]
        results["baseline_snapped_mm"] = baseline["snapped_mean_mm"]
        results["delta_refined_mm"]    = round(delta_r, 4)
        results["delta_snapped_mm"]    = round(delta_s, 4)

    results.update({
        "landmark":     LM_TAG,
        "n_test":       len(Xte),
        "radius":       STAGE2_RADIUS,
        "sigma":        SIGMA_HEATMAP,
        "lambda_h":     LAMBDA_H,
        "best_epoch":   best_epoch,
        "method":       "heatmap_softargmax",
    })

    out = os.path.join(ROOT_DIR, "results", f"{LM_TAG}_heatmap_eval.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
