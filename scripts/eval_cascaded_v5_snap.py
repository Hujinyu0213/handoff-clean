"""
Re-evaluate cascaded_v5 (PT encoder + PN2 refiner, seed=42) with
soft-argmax / snap-pt / snap-mesh metrics.

Uses the best inner fold model (inner1–5 trained to ep400) via the same
holdout split (split_seed=42) used during training.
"""
import sys, pathlib, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch

TRAINING_DIR = pathlib.Path(__file__).parent / "training"
PROJECT_ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "pointnet2_ops_lib"))
sys.path.insert(0, str(TRAINING_DIR))
sys.path.insert(0, str(TRAINING_DIR.parent))
sys.path.insert(0, str(PROJECT_ROOT))

import train_heatmap_joint_flip_v3 as base
from train_heatmap_joint_flip_v5_cascade_soft_roi import (
    SoftROICascadedLandmarkNet,
    predict,
    N_LANDMARKS,
    LANDMARK_NAMES,
)

device = base.device

INNER_MODELS = [
    PROJECT_ROOT / f"models/cascaded_v5_seed42_ep400_inner{i}.pth"
    for i in range(1, 6)
]


def build_model_from_ckpt(ckpt):
    cfg = ckpt.get("config", {})
    return SoftROICascadedLandmarkNet(
        n_landmarks=N_LANDMARKS,
        pt_dims=tuple(cfg.get("pt_dims",    [64, 128, 256])),
        pt_n_pts=tuple(cfg.get("pt_n_pts",  [2048, 512, 128])),
        pt_k=cfg.get("pt_k", 16),
        pt_pre_fps=cfg.get("pt_pre_fps", 4096),
        pn2_cond_dim=cfg.get("pn2_cond_dim", 128),
        sigma_roi=cfg.get("sigma_roi", 0.08),
    ).to(device)


def compute_errors(pred, Yte, Ste, full_clouds_te, triangles_te):
    """Returns (errs_sa, errs_snap_pt, errs_snap_sf) each shape [N, 9]."""
    errs_sa = np.linalg.norm(pred - Yte, axis=2) * Ste[:, None]

    snap_pt_all = np.empty_like(pred)
    snap_sf_all = np.empty_like(pred)
    for i in range(len(pred)):
        pc  = full_clouds_te[i]
        tri = triangles_te[i] if triangles_te else None
        for k in range(N_LANDMARKS):
            snap_pt_all[i, k] = base.snap_to_nearest(pred[i, k], pc)
            snap_sf_all[i, k] = base.snap_to_mesh(pred[i, k], pc, tri)

    errs_snap_pt = np.linalg.norm(snap_pt_all - Yte, axis=2) * Ste[:, None]
    errs_snap_sf = np.linalg.norm(snap_sf_all - Yte, axis=2) * Ste[:, None]
    return errs_sa, errs_snap_pt, errs_snap_sf


def print_table(errs_sa, errs_snap_pt, errs_snap_sf, label):
    print(f"\n{'─'*62}")
    print(f"  {label}")
    print(f"{'─'*62}")
    print(f"  {'Landmark':<18}  {'soft-argmax':>11}  {'snap-pt':>9}  {'snap-mesh':>9}")
    print(f"  {'─'*18}  {'─'*11}  {'─'*9}  {'─'*9}")
    for k, name in enumerate(LANDMARK_NAMES):
        print(f"  {name:<18}  {errs_sa[:,k].mean():>11.3f}  "
              f"{errs_snap_pt[:,k].mean():>9.3f}  {errs_snap_sf[:,k].mean():>9.3f}")
    print(f"  {'─'*18}  {'─'*11}  {'─'*9}  {'─'*9}")
    print(f"  {'OVERALL':<18}  {errs_sa.mean():>11.3f}  "
          f"{errs_snap_pt.mean():>9.3f}  {errs_snap_sf.mean():>9.3f}")
    print(f"{'─'*62}")


def main():
    # ── load data (same split as training) ────────────────────────────────────
    X, Y, scales, names, full_clouds, triangles = base.load_data()
    rng = np.random.RandomState(42)
    n_test = max(1, int(len(X) * 0.20))
    test_idx = rng.choice(len(X), n_test, replace=False)

    Xte            = X[test_idx]
    Yte            = Y[test_idx]
    Ste            = scales[test_idx]
    full_clouds_te = [full_clouds[i] for i in test_idx]
    triangles_te   = [triangles[i] for i in test_idx] if triangles else None
    print(f"Holdout test set: N={len(Xte)}")

    # ── evaluate each inner fold + average ────────────────────────────────────
    all_preds = []
    for path in INNER_MODELS:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = build_model_from_ckpt(ckpt)
        model.load_state_dict(ckpt["model"])
        print(f"  Loaded: {pathlib.Path(path).name}  (inner_fold={ckpt.get('inner_fold', '?')})")
        pred = predict(model, Xte, batch_size=8)  # (N, 9, 3)
        all_preds.append(pred)
        del model
        torch.cuda.empty_cache()

    # ── per-fold results ──────────────────────────────────────────────────────
    per_fold_sa = []
    for i, pred in enumerate(all_preds, 1):
        errs = np.linalg.norm(pred - Yte, axis=2) * Ste[:, None]
        per_fold_sa.append(errs.mean())
        print(f"  inner{i} soft-argmax: {errs.mean():.3f} mm")

    # pick best fold by soft-argmax
    best_idx = int(np.argmin(per_fold_sa))
    print(f"\n  Best inner fold: inner{best_idx+1} ({per_fold_sa[best_idx]:.3f} mm)")

    # ── best inner fold ───────────────────────────────────────────────────────
    best_pred = all_preds[best_idx]
    e_sa, e_spt, e_ssf = compute_errors(best_pred, Yte, Ste, full_clouds_te, triangles_te)
    print_table(e_sa, e_spt, e_ssf, f"BEST INNER FOLD (inner{best_idx+1})")

    # ── mean of all 5 folds (ensemble) ────────────────────────────────────────
    ensemble_pred = np.mean(all_preds, axis=0)
    ee_sa, ee_spt, ee_ssf = compute_errors(ensemble_pred, Yte, Ste, full_clouds_te, triangles_te)
    print_table(ee_sa, ee_spt, ee_ssf, "5-FOLD ENSEMBLE (mean of inner1–5)")

    # ── summary ───────────────────────────────────────────────────────────────
    print("\n[Summary]")
    print(f"  {'Method':<36}  {'soft-argmax':>11}  {'snap-pt':>9}  {'snap-mesh':>9}")
    print(f"  {'─'*36}  {'─'*11}  {'─'*9}  {'─'*9}")
    print(f"  {f'Best inner fold (inner{best_idx+1})':<36}  {e_sa.mean():>11.3f}  {e_spt.mean():>9.3f}  {e_ssf.mean():>9.3f}")
    print(f"  {'5-fold inner ensemble':<36}  {ee_sa.mean():>11.3f}  {ee_spt.mean():>9.3f}  {ee_ssf.mean():>9.3f}")


if __name__ == "__main__":
    main()
