"""
Coarse-to-Fine PointNet++ — Single Landmark Training
Supports:  alare_r (L5)  or  alare_l (L6)  from the last-9 landmark array.

Usage:
  python scripts/training/train_single_landmark.py --landmark alare_r
  python scripts/training/train_single_landmark.py --landmark alare_l

Saved models:
  models/pointnet2_alare_r_stage1_final.pth
  models/pointnet2_alare_r_stage2_best.pth
  models/pointnet2_alare_l_stage1_final.pth
  models/pointnet2_alare_l_stage2_best.pth
"""
import argparse, copy, json, os, sys

# Force UTF-8 output so Unicode box-drawing chars work on Windows cp1252 terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, Dataset
from sklearn.model_selection import KFold
from tqdm import tqdm

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR  = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
for p in (ROOT_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample

# ── Landmark registry ─────────────────────────────────────────────────────────
# index = position inside the LAST-9 landmarks array
LANDMARK_REGISTRY = {
    "glabella":  {"index": 0, "hybrid_radius": 0.37},
    "nasion":    {"index": 1, "hybrid_radius": 0.33},
    "rhinion":   {"index": 2, "hybrid_radius": 0.35},
    "nasal_tip": {"index": 3, "hybrid_radius": 0.55},
    "subnasale": {"index": 4, "hybrid_radius": 0.38},
    "alare_r":   {"index": 5, "hybrid_radius": 0.37},
    "alare_l":   {"index": 6, "hybrid_radius": 0.36},
    "zygion_r":  {"index": 7, "hybrid_radius": 0.57},
    "zygion_l":  {"index": 8, "hybrid_radius": 0.51},
}

# ── Hyper-parameters (match 9-landmark pipeline) ──────────────────────────────
MAX_POINTS   = 8192
PATCH_POINTS = 512
K_FOLDS      = 5
RANDOM_SEED  = 42

# Stage 1
BATCH_SIZE_S1    = 8
NUM_EPOCHS_S1    = 200
LR_S1            = 0.001
LR_DECAY_STEP_S1 = 80
LR_DECAY_GAMMA_S1= 0.7
DROPOUT_S1       = 0.4
SA1_RADII_S1     = [0.1, 0.2, 0.4]
SA2_RADII_S1     = [0.2, 0.4, 0.8]

# Stage 2
BATCH_SIZE_S2    = 32
NUM_EPOCHS_S2    = 140
LR_S2            = 0.001
LR_DECAY_STEP_S2 = 60
LR_DECAY_GAMMA_S2= 0.7
DROPOUT_S2       = 0.3
SA1_RADII_S2     = [0.05, 0.1, 0.2]
SA2_RADII_S2     = [0.1,  0.2, 0.4]
PATCH_RADIUS_BASE= 0.25
CENTER_JITTER    = 0.05
LOSS_TYPE        = "smoothl1"

# Grid search candidates (normalized units)
RADIUS_CANDIDATES = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
# Faster Stage2 epochs used during CV search (ranking only, not final training)
NUM_EPOCHS_S2_SEARCH = 60

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


# ── Utils ─────────────────────────────────────────────────────────────────────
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


def augment_batch(pc, lbl, device_):
    pc  = pc.to(device_)
    lbl = lbl.to(device_)
    B, _, N = pc.shape
    theta = (torch.rand(B, 1, 1, device=device_) * (2 * np.pi / 12) - np.pi / 12)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.zeros(B, 3, 3, device=device_)
    rot[:, 0, 0] = c.flatten(); rot[:, 0, 1] = -s.flatten()
    rot[:, 1, 0] = s.flatten(); rot[:, 1, 1] =  c.flatten()
    rot[:, 2, 2] = 1.0

    pc_rot  = torch.bmm(pc.transpose(1, 2), rot)
    lbl_rot = torch.bmm(lbl.view(B, 1, 3), rot).view(B, 3)
    scale   = torch.rand(B, 1, 1, device=device_) * 0.1 + 0.95
    pc_rot  = pc_rot * scale
    lbl_rot = lbl_rot * scale.squeeze(-1)
    shift   = (torch.rand(B, 1, 3, device=device_) * 0.04 - 0.02)
    pc_rot  = pc_rot + shift
    lbl_rot = lbl_rot + shift.squeeze(1)
    pc_rot  = pc_rot + torch.randn(B, N, 3, device=device_) * 0.005
    return pc_rot.transpose(1, 2), lbl_rot


def loss_fn(pred, tgt):
    if LOSS_TYPE == "smoothl1":
        return F.smooth_l1_loss(pred.view(-1, 3), tgt.view(-1, 3))
    return F.mse_loss(pred.view(-1, 3), tgt.view(-1, 3))


# ── Data ──────────────────────────────────────────────────────────────────────
def load_data(lm_index):
    names = sorted([d for d in os.listdir(EXPORT_ROOT)
                    if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    feats, labels, scales, valid_names = [], [], [], []
    for name in tqdm(names, desc="Loading data"):
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        if not (os.path.exists(pc_path) and os.path.exists(lm_path)):
            continue
        pc = np.load(pc_path).astype(np.float32)
        if pc.shape[0] == 0:
            continue
        lm = np.load(lm_path).astype(np.float32)
        if lm.ndim == 1:
            lm = lm.reshape(-1, 3)
        if lm.shape[0] < 9:
            continue

        target = lm[-9:][lm_index]       # (3,)
        centroid = pc.mean(0)
        pc_c = pc - centroid
        scale = float(np.std(pc_c))
        scale = scale if scale > 1e-6 else 1.0
        pc_c /= scale
        target_c = (target - centroid) / scale

        pc_s = fps(pc_c, MAX_POINTS, seed=abs(hash(name)) % 10000)
        feats.append(pc_s.T.astype(np.float32))
        labels.append(target_c.astype(np.float32))
        scales.append(np.float32(scale))
        valid_names.append(name)

    return (np.stack(feats), np.stack(labels),
            np.array(scales, dtype=np.float32), valid_names)


class PatchDataset(Dataset):
    def __init__(self, X, Y, coarse, radius, jitter_std, mode="train", mix_prob=0.5):
        self.X, self.Y, self.coarse = X, Y, coarse
        self.radius, self.jitter_std, self.mode = radius, jitter_std, mode
        self.mix_prob = mix_prob

    def __len__(self): return len(self.X)

    def __getitem__(self, i):
        pc  = self.X[i].T                               # (N, 3)
        gt  = self.Y[i]                                 # (3,)
        ctr = self.coarse[i]                            # (3,)
        use_gt  = (self.mode == "train") and (np.random.rand() < self.mix_prob)
        center  = gt if use_gt else ctr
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

        patch    = (pc[inside] - center).T.astype(np.float32)  # (3, 512)
        residual = (gt - center).astype(np.float32)             # (3,)
        return patch, residual


# ── Stage 1 ───────────────────────────────────────────────────────────────────
def predict_stage1(model, X):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            batch = torch.from_numpy(X[i:i+16]).float().to(device)
            preds.append(model(batch).cpu().numpy())
    return np.concatenate(preds, 0).reshape(-1, 3)


def train_stage1(X, Y, Scales, lm_tag):
    n = len(X)
    n_test = max(1, int(n * 0.1))
    rng = np.random.RandomState(RANDOM_SEED)
    test_idx = rng.choice(n, n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    Xtr, Ytr, Str = X[train_idx], Y[train_idx], Scales[train_idx]
    Xte, Yte, Ste = X[test_idx],  Y[test_idx],  Scales[test_idx]

    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    best_overall, best_state = float("inf"), None

    for fold, (tr_i, val_i) in enumerate(kf.split(Xtr), 1):
        print(f"\n── Stage1 Fold {fold}/{K_FOLDS} ──")
        Xf, Xv = Xtr[tr_i], Xtr[val_i]
        Yf, Yv = Ytr[tr_i], Ytr[val_i]
        Sv      = Str[val_i]

        model = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                                sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
        opt   = torch.optim.Adam(model.parameters(), lr=LR_S1)
        sched = torch.optim.lr_scheduler.StepLR(opt, LR_DECAY_STEP_S1, LR_DECAY_GAMMA_S1)
        loader = DataLoader(TensorDataset(torch.from_numpy(Xf).float(),
                                          torch.from_numpy(Yf).float()),
                            batch_size=BATCH_SIZE_S1, shuffle=True)
        Xv_t = torch.from_numpy(Xv).float().to(device)

        best_fold, fold_state = float("inf"), None
        for ep in range(1, NUM_EPOCHS_S1 + 1):
            model.train()
            acc = 0.0
            for pc, lbl in loader:
                pc_a, lbl_a = augment_batch(pc, lbl, device)
                opt.zero_grad()
                loss_fn(model(pc_a), lbl_a).backward()
                opt.step()
                acc += loss_fn(model(pc_a), lbl_a).item()
            sched.step()
            if ep % 20 == 0 or ep == NUM_EPOCHS_S1:
                model.eval()
                with torch.no_grad():
                    vp = model(Xv_t).cpu().numpy().reshape(-1, 3)
                err_mm = np.linalg.norm(vp - Yv, axis=1) * Sv
                l2 = float(err_mm.mean())
                print(f"  ep {ep:3d}  l2_mm {l2:.3f}  best {best_fold:.3f}")
                if l2 < best_fold:
                    best_fold, fold_state = l2, copy.deepcopy(model.state_dict())
        torch.save(fold_state,
            os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_stage1_fold{fold}_best.pth"))
        print(f"  Fold {fold} best: {best_fold:.3f} mm")
        if best_fold < best_overall:
            best_overall, best_state = best_fold, fold_state

    # Full retrain on all train+val data
    print(f"\n── Stage1 Full retrain ──")
    model_f = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                              sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
    if best_state: model_f.load_state_dict(best_state)
    opt   = torch.optim.Adam(model_f.parameters(), lr=LR_S1)
    sched = torch.optim.lr_scheduler.StepLR(opt, LR_DECAY_STEP_S1, LR_DECAY_GAMMA_S1)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr).float(),
                                      torch.from_numpy(Ytr).float()),
                        batch_size=BATCH_SIZE_S1, shuffle=True)
    for ep in range(1, NUM_EPOCHS_S1 + 1):
        model_f.train()
        acc = 0.0
        for pc, lbl in loader:
            pc_a, lbl_a = augment_batch(pc, lbl, device)
            opt.zero_grad()
            loss_fn(model_f(pc_a), lbl_a).backward()
            opt.step()
            acc += loss_fn(model_f(pc_a), lbl_a).item()
        sched.step()
        if ep % 30 == 0 or ep == NUM_EPOCHS_S1:
            print(f"  ep {ep}: loss {acc/len(loader):.6f}")

    path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_stage1_final.pth")
    torch.save(model_f.state_dict(), path)
    print(f"[SAVED] Stage1 → {path}")
    return model_f, (Xtr, Ytr, Str), (Xte, Yte, Ste), test_idx


# ── Grid Search CV ───────────────────────────────────────────────────────────
def _eval_radius_one_fold(model_s1, Xf, Yf, Xv, Yv, Sv, radius, jitter_std):
    """Train a quick Stage2 on one fold and return val refined_mm."""
    ctr_f = predict_stage1(model_s1, Xf)
    tr_ds = PatchDataset(Xf, Yf, ctr_f, radius, jitter_std, mode="train")
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE_S2, shuffle=True)

    model = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S2,
                            sa1_radii=SA1_RADII_S2, sa2_radii=SA2_RADII_S2).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=LR_S2)
    sched = torch.optim.lr_scheduler.StepLR(opt, LR_DECAY_STEP_S2, LR_DECAY_GAMMA_S2)

    for ep in range(1, NUM_EPOCHS_S2_SEARCH + 1):
        model.train()
        for patch, res in tr_loader:
            patch, res = patch.to(device), res.to(device)
            opt.zero_grad()
            pred = model(patch)
            loss = F.smooth_l1_loss(pred, res) if LOSS_TYPE == "smoothl1" else F.mse_loss(pred, res)
            loss.backward(); opt.step()
        sched.step()

    # Evaluate on validation fold
    ctr_v = predict_stage1(model_s1, Xv)
    model.eval()
    errs = []
    for i in range(len(Xv)):
        pc = Xv[i].T
        ctr = ctr_v[i]
        dists = np.linalg.norm(pc - ctr, axis=1)
        inside = np.where(dists < radius)[0]
        if inside.size == 0: inside = np.argsort(dists)[:PATCH_POINTS]
        if inside.size < PATCH_POINTS:
            inside = np.concatenate([inside,
                np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)])
        else:
            inside = np.random.choice(inside, PATCH_POINTS, replace=False)
        patch_np = (pc[inside] - ctr).T.astype(np.float32)
        with torch.no_grad():
            res = model(torch.from_numpy(patch_np[None]).float().to(device)
                       ).cpu().numpy().reshape(3)
        refined = ctr + res
        errs.append(np.linalg.norm(refined - Yv[i]) * Sv[i])
    return float(np.mean(errs))


def grid_search_cv_radius(model_s1, Xtr, Ytr, Str, candidates=None, k=5):
    """
    K-fold CV grid search for best Stage2 patch radius.
    For each candidate radius, run K-fold CV with fast Stage2 training
    and report mean val error across folds.
    Returns best_radius, cv_results dict.
    """
    if candidates is None:
        candidates = RADIUS_CANDIDATES

    # Compute jitter from Stage1 errors on full training set
    ctr_all = predict_stage1(model_s1, Xtr)
    err_n   = np.linalg.norm(ctr_all - Ytr, axis=1)
    jitter_std = max(CENTER_JITTER, float(np.percentile(err_n, 80)))
    print(f"[GRID CV] jitter_std={jitter_std:.4f}  candidates={candidates}")

    kf = KFold(n_splits=k, shuffle=True, random_state=RANDOM_SEED)
    cv_results = {}   # radius → list of fold errors

    for r in candidates:
        fold_errs = []
        print(f"  radius={r:.2f}  ", end="", flush=True)
        for fold, (tr_i, val_i) in enumerate(kf.split(Xtr), 1):
            Xf, Yf = Xtr[tr_i], Ytr[tr_i]
            Xv, Yv, Sv = Xtr[val_i], Ytr[val_i], Str[val_i]
            err = _eval_radius_one_fold(model_s1, Xf, Yf, Xv, Yv, Sv, r, jitter_std)
            fold_errs.append(err)
            print(f"fold{fold}={err:.3f} ", end="", flush=True)
        mean_err = float(np.mean(fold_errs))
        cv_results[r] = {"fold_errors": fold_errs, "mean_mm": round(mean_err, 4)}
        print(f"→ mean={mean_err:.3f} mm")

    best_radius = min(cv_results, key=lambda r: cv_results[r]["mean_mm"])
    print(f"\n[GRID CV] Best radius: {best_radius:.2f}  "
          f"(CV mean={cv_results[best_radius]['mean_mm']:.3f} mm)")
    print("[GRID CV] Full results:")
    for r, v in sorted(cv_results.items()):
        marker = " ← BEST" if r == best_radius else ""
        print(f"  radius={r:.2f}  cv_mean={v['mean_mm']:.3f} mm{marker}")
    return float(best_radius), cv_results


# ── Stage 2 ───────────────────────────────────────────────────────────────────
def train_stage2(model_s1, Xtr, Ytr, Str, lm_tag, hybrid_radius, radius_mode="hybrid"):
    # ── Compute Stage1 error stats on full train set (used by all modes) ────────
    ctr_all = predict_stage1(model_s1, Xtr)
    err_n_all = np.linalg.norm(ctr_all - Ytr, axis=1)
    p80_n = float(np.percentile(err_n_all, 80))
    p95_n = float(np.percentile(err_n_all, 95))
    adaptive_r = max(PATCH_RADIUS_BASE, p95_n * 1.2)
    jitter_use = max(CENTER_JITTER, p80_n)

    print(f"  Stage1 p80_norm={p80_n:.4f}  p95_norm={p95_n:.4f}")
    print(f"  adaptive_radius={adaptive_r:.4f}  hybrid_radius={hybrid_radius:.4f}")

    if radius_mode == "hybrid":
        radius_use = hybrid_radius
        cv_results = None
        print(f"  → [HYBRID] using radius={radius_use:.4f}")
    elif radius_mode == "adaptive":
        radius_use = adaptive_r
        cv_results = None
        print(f"  → [ADAPTIVE] using radius={radius_use:.4f}")
    else:  # grid_search_cv
        print(f"\n  → [GRID SEARCH CV] searching best radius via {K_FOLDS}-fold CV ...")
        radius_use, cv_results = grid_search_cv_radius(
            model_s1, Xtr, Ytr, Str, candidates=RADIUS_CANDIDATES, k=K_FOLDS)
        print(f"  → [GRID SEARCH CV] best radius={radius_use:.4f}")

    print(f"  jitter_std={jitter_use:.4f}")

    # Split a small val set for Stage2 early stopping (not used by CV search)
    n_val = max(1, int(len(Xtr) * 0.1))
    rng   = np.random.RandomState(RANDOM_SEED)
    val_i = rng.choice(len(Xtr), n_val, replace=False)
    tr_i  = np.setdiff1d(np.arange(len(Xtr)), val_i)
    Xf, Yf, Sf = Xtr[tr_i], Ytr[tr_i], Str[tr_i]
    Xv, Yv, Sv = Xtr[val_i], Ytr[val_i], Str[val_i]

    ctr_v = predict_stage1(model_s1, Xv)
    ctr_f = predict_stage1(model_s1, Xf)
    tr_ds = PatchDataset(Xf, Yf, ctr_f, radius_use, jitter_use, mode="train")
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE_S2, shuffle=True)

    model = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S2,
                            sa1_radii=SA1_RADII_S2, sa2_radii=SA2_RADII_S2).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=LR_S2)
    sched = torch.optim.lr_scheduler.StepLR(opt, LR_DECAY_STEP_S2, LR_DECAY_GAMMA_S2)

    best_mm, best_state = float("inf"), None
    for ep in range(1, NUM_EPOCHS_S2 + 1):
        model.train()
        acc = 0.0
        for patch, res in tr_loader:
            patch, res = patch.to(device), res.to(device)
            opt.zero_grad()
            pred = model(patch)
            loss = F.smooth_l1_loss(pred, res) if LOSS_TYPE == "smoothl1" else F.mse_loss(pred, res)
            loss.backward(); opt.step()
            acc += loss.item()
        sched.step()

        if ep % 10 == 0 or ep == NUM_EPOCHS_S2:
            # Eval on validation set
            model.eval(); model_s1.eval()
            refined_mm_list = []
            for i in range(len(Xv)):
                pc = Xv[i].T
                ctr = ctr_v[i]
                dists = np.linalg.norm(pc - ctr, axis=1)
                inside = np.where(dists < radius_use)[0]
                if inside.size == 0: inside = np.argsort(dists)[:PATCH_POINTS]
                if inside.size < PATCH_POINTS:
                    inside = np.concatenate([inside,
                        np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)])
                else:
                    inside = np.random.choice(inside, PATCH_POINTS, replace=False)
                patch_np = (pc[inside] - ctr).T.astype(np.float32)
                with torch.no_grad():
                    res = model(torch.from_numpy(patch_np[None]).float().to(device)
                               ).cpu().numpy().reshape(3)
                refined = ctr + res
                refined_mm_list.append(np.linalg.norm(refined - Yv[i]) * Sv[i])
            val_mm = float(np.mean(refined_mm_list))
            print(f"  ep {ep:3d}  train_loss {acc/len(tr_loader):.6f}  val_refined_mm {val_mm:.3f}  best {best_mm:.3f}")
            if val_mm < best_mm:
                best_mm, best_state = val_mm, copy.deepcopy(model.state_dict())

    if best_state: model.load_state_dict(best_state)
    path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_stage2_best.pth")
    torch.save(model.state_dict(), path)
    print(f"[SAVED] Stage2 → {path}  (val refined_mm={best_mm:.3f})")
    return model, radius_use, cv_results


# ── Test evaluation ───────────────────────────────────────────────────────────
def evaluate_test(model_s1, model_s2, Xte, Yte, Ste, radius, lm_tag, pc_full_paths=None):
    model_s1.eval(); model_s2.eval()
    coarse_mm_list, refined_mm_list, snapped_mm_list = [], [], []

    for i in range(len(Xte)):
        pc_fps = Xte[i].T   # (8192, 3) — normalised FPS cloud

        with torch.no_grad():
            ctr = model_s1(torch.from_numpy(Xte[i][None]).float().to(device)
                           ).cpu().numpy().reshape(3)

        dists = np.linalg.norm(pc_fps - ctr, axis=1)
        inside = np.where(dists < radius)[0]
        if inside.size == 0: inside = np.argsort(dists)[:PATCH_POINTS]
        if inside.size < PATCH_POINTS:
            inside = np.concatenate([inside,
                np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)])
        else:
            inside = np.random.choice(inside, PATCH_POINTS, replace=False)
        patch_np = (pc_fps[inside] - ctr).T.astype(np.float32)
        with torch.no_grad():
            res = model_s2(torch.from_numpy(patch_np[None]).float().to(device)
                           ).cpu().numpy().reshape(3)
        refined = ctr + res

        # Snap (to FPS cloud — full dense cloud not stored in X, use FPS as proxy)
        snap_idx = np.argmin(np.linalg.norm(pc_fps - refined, axis=1))
        snapped  = pc_fps[snap_idx]

        sc = Ste[i]
        e_c = np.linalg.norm(ctr     - Yte[i]) * sc
        e_r = np.linalg.norm(refined - Yte[i]) * sc
        e_s = np.linalg.norm(snapped - Yte[i]) * sc
        coarse_mm_list.append(e_c)
        refined_mm_list.append(e_r)
        snapped_mm_list.append(e_s)
        print(f"  sample {i:2d}  coarse={e_c:.2f}  refined={e_r:.2f}  snapped={e_s:.2f}")

    res_dict = {
        "landmark": lm_tag,
        "n_test":   len(Xte),
        "coarse_mean_mm":  round(float(np.mean(coarse_mm_list)),  4),
        "refined_mean_mm": round(float(np.mean(refined_mm_list)), 4),
        "snapped_mean_mm": round(float(np.mean(snapped_mm_list)), 4),
        "radius_used":     round(float(radius), 4),
    }
    print(f"\n  [{lm_tag}] coarse={res_dict['coarse_mean_mm']:.3f}  "
          f"refined={res_dict['refined_mean_mm']:.3f}  "
          f"snapped={res_dict['snapped_mean_mm']:.3f}  mm")
    return res_dict


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmark", required=True,
                    choices=list(LANDMARK_REGISTRY.keys()),
                    help="Which landmark to train (e.g. alare_r, alare_l)")
    ap.add_argument("--radius-mode", default="hybrid",
                    choices=["hybrid", "adaptive", "grid_search_cv"],
                    help="hybrid=fixed best radius (default); "
                         "adaptive=p95×1.2 from Stage1 errors; "
                         "grid_search_cv=K-fold CV search (most reliable, slowest)")
    args = ap.parse_args()

    cfg          = LANDMARK_REGISTRY[args.landmark]
    lm_index     = cfg["index"]
    hybrid_radius= cfg["hybrid_radius"]
    lm_tag       = args.landmark     # used in model file names
    radius_mode  = args.radius_mode

    print(f"\n{'='*60}")
    print(f"Training landmark: {lm_tag}  (index {lm_index} in last-9)")
    print(f"Radius mode:       {radius_mode}")
    print(f"Hybrid radius:     {hybrid_radius}")
    print(f"{'='*60}\n")

    # Load data
    X, Y, Scales, names = load_data(lm_index)
    print(f"Loaded {len(X)} samples.")

    # Stage 1
    model_s1, (Xtr, Ytr, Str), (Xte, Yte, Ste), test_idx = train_stage1(X, Y, Scales, lm_tag)

    # Save test split
    split_dir = os.path.join(ROOT_DIR, "results", "training_histories")
    os.makedirs(split_dir, exist_ok=True)
    with open(os.path.join(split_dir, f"{lm_tag}_test_split.json"), "w") as f:
        json.dump({"test_indices": test_idx.tolist(),
                   "test_names":   [names[i] for i in test_idx]}, f, indent=2)

    # Stage 2
    model_s2, radius_use, cv_results = train_stage2(
        model_s1, Xtr, Ytr, Str, lm_tag, hybrid_radius, radius_mode=radius_mode)

    # Test evaluation
    print(f"\n── Test evaluation ({lm_tag}) ──")
    results = evaluate_test(model_s1, model_s2, Xte, Yte, Ste, radius_use, lm_tag)
    results["radius_mode"] = radius_mode
    if cv_results is not None:
        results["grid_search_cv"] = {
            str(r): v for r, v in cv_results.items()}
    print(json.dumps(results, indent=2))

    # Save result JSON
    out_path = os.path.join(ROOT_DIR, "results", f"{lm_tag}_{radius_mode}_eval.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
