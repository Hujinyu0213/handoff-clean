"""
Evaluate V1 (UnifiedCoarseFineNet, PT backbone) 5 inner-fold ensemble
with soft-argmax / snap-pt / snap-mesh metrics.

Models expected: models/joint_unified_v1_inner{1..5}_seed42_sigma0.05.pth
These are trained by run_v1_inner_kfold.ps1 (one per inner fold).

Uses the same holdout test set (seed=42, 20%) as V1 training.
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
from train_heatmap_joint_unified_flip_v1_kfold import (
    UnifiedCoarseFineNet,
    predict_unified,
    RADIUS_MIN_BY_LM,
    RADIUS_MIN_DEFAULT,
)
from train_heatmap_joint_flip_v3 import LANDMARK_NAMES

device = base.device

SEED      = 42
SIGMA     = 0.05
N_FOLDS   = 5
INNER_MODELS = [
    PROJECT_ROOT / f"models/joint_unified_v1_inner{i}_seed{SEED}_sigma{SIGMA}.pth"
    for i in range(1, N_FOLDS + 1)
]


# ── model builder ─────────────────────────────────────────────────────────────

def build_model(ckpt):
    cfg = ckpt.get("config", {})
    # stage2_patch_params.radii are the actual per-landmark radii computed during training
    s2_params = ckpt.get("stage2_patch_params", {})
    init_radii = [float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
    radii = s2_params.get("radii", init_radii)
    dropout_s2 = getattr(base, "DROPOUT_S2", 0.3)
    model = UnifiedCoarseFineNet(
        radii=radii,
        sigma=cfg.get("sigma", SIGMA),
        patch_points=cfg.get("patch_points", 512),
        s2_dropout=dropout_s2,
        cond_dim=cfg.get("cond_dim", 64),
        cond_dropout=cfg.get("cond_dropout", 0.1),
        use_conditioning=(not cfg.get("disable_conditioning", False)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    return model


# ── snap helpers ──────────────────────────────────────────────────────────────

def compute_errors(pred, Yte, Ste, full_clouds_te, triangles_te):
    """pred shape (N, 9, 3) normalised coords."""
    from tqdm import tqdm
    errs_sa = np.linalg.norm(pred - Yte, axis=2) * Ste[:, None]

    snap_pt_all = np.empty_like(pred)
    snap_sf_all = np.empty_like(pred)
    for i in tqdm(range(len(pred)), desc="snap", leave=False):
        pc  = full_clouds_te[i]
        tri = triangles_te[i] if triangles_te else None
        for k in range(9):
            snap_pt_all[i, k] = base.snap_to_nearest(pred[i, k], pc)
            snap_sf_all[i, k] = base.snap_to_mesh(pred[i, k], pc, tri)

    errs_snap_pt = np.linalg.norm(snap_pt_all - Yte, axis=2) * Ste[:, None]
    errs_snap_sf = np.linalg.norm(snap_sf_all - Yte, axis=2) * Ste[:, None]
    return errs_sa, errs_snap_pt, errs_snap_sf


def print_table(errs_sa, errs_snap_pt, errs_snap_sf, label):
    print(f"\n{'─'*64}")
    print(f"  {label}")
    print(f"{'─'*64}")
    print(f"  {'Landmark':<18}  {'soft-argmax':>11}  {'snap-pt':>9}  {'snap-mesh':>9}")
    print(f"  {'─'*18}  {'─'*11}  {'─'*9}  {'─'*9}")
    for k, name in enumerate(LANDMARK_NAMES):
        print(f"  {name:<18}  {errs_sa[:,k].mean():>11.3f}  "
              f"{errs_snap_pt[:,k].mean():>9.3f}  {errs_snap_sf[:,k].mean():>9.3f}")
    print(f"  {'─'*18}  {'─'*11}  {'─'*9}  {'─'*9}")
    print(f"  {'OVERALL':<18}  {errs_sa.mean():>11.3f}  "
          f"{errs_snap_pt.mean():>9.3f}  {errs_snap_sf.mean():>9.3f}")
    print(f"{'─'*64}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading data …")
    X, Y, scales, names, full_clouds, triangles = base.load_data()

    # same 20% holdout as V1 training
    rng = np.random.RandomState(SEED)
    n_test = max(1, int(len(X) * 0.20))
    test_idx = rng.choice(len(X), n_test, replace=False)

    Xte            = X[test_idx]
    Yte            = Y[test_idx]
    Ste            = scales[test_idx]
    full_clouds_te = [full_clouds[i] for i in test_idx]
    triangles_te   = [triangles[i] for i in test_idx] if triangles else None
    print(f"Holdout test set: N={len(Xte)}")

    # check which models exist
    available = [p for p in INNER_MODELS if p.exists()]
    missing   = [p for p in INNER_MODELS if not p.exists()]
    if missing:
        print(f"\n[WARNING] Missing inner fold models:")
        for p in missing:
            print(f"   {p.name}")
        if not available:
            print("\nNo models found. Run run_v1_inner_kfold.ps1 first.")
            return

    # ── evaluate each inner fold ──────────────────────────────────────────────
    all_preds  = []
    fold_names = []
    for path in available:
        ckpt  = torch.load(path, map_location=device, weights_only=False)
        model = build_model(ckpt)
        model.eval()
        _, refined = predict_unified(model, Xte, batch_size=8)  # (N, 9, 3)
        all_preds.append(refined)
        fold_names.append(path.name)
        errs = np.linalg.norm(refined - Yte, axis=2) * Ste[:, None]
        print(f"  {path.name}  soft-argmax: {errs.mean():.3f} mm")
        del model
        torch.cuda.empty_cache()

    # best fold
    sa_means = [np.linalg.norm(p - Yte, axis=2).mean(axis=(0, 1)) * Ste.mean()
                for p in all_preds]
    sa_means_full = [float((np.linalg.norm(p - Yte, axis=2) * Ste[:, None]).mean())
                     for p in all_preds]
    best_idx  = int(np.argmin(sa_means_full))
    print(f"\n  Best inner fold: {fold_names[best_idx]}  ({sa_means_full[best_idx]:.3f} mm)")

    best_pred = all_preds[best_idx]
    e_sa, e_spt, e_ssf = compute_errors(best_pred, Yte, Ste, full_clouds_te, triangles_te)
    print_table(e_sa, e_spt, e_ssf, f"BEST INNER FOLD ({fold_names[best_idx]})")

    # ensemble
    ensemble_pred = np.mean(all_preds, axis=0)
    ee_sa, ee_spt, ee_ssf = compute_errors(ensemble_pred, Yte, Ste, full_clouds_te, triangles_te)
    print_table(ee_sa, ee_spt, ee_ssf, f"{len(available)}-FOLD INNER ENSEMBLE (mean)")

    # summary
    print("\n[Summary]")
    print(f"  {'Method':<40}  {'soft-argmax':>11}  {'snap-pt':>9}  {'snap-mesh':>9}")
    print(f"  {'─'*40}  {'─'*11}  {'─'*9}  {'─'*9}")
    print(f"  {f'Best inner fold ({fold_names[best_idx]})':<40}  "
          f"{e_sa.mean():>11.3f}  {e_spt.mean():>9.3f}  {e_ssf.mean():>9.3f}")
    print(f"  {f'{len(available)}-fold inner ensemble':<40}  "
          f"{ee_sa.mean():>11.3f}  {ee_spt.mean():>9.3f}  {ee_ssf.mean():>9.3f}")

    # save json
    import json
    out = {
        "best_inner_fold": {
            "name": fold_names[best_idx],
            "soft_argmax": float(e_sa.mean()),
            "snap_pt": float(e_spt.mean()),
            "snap_mesh": float(e_ssf.mean()),
            "per_landmark": {LANDMARK_NAMES[k]: {
                "soft_argmax": float(e_sa[:,k].mean()),
                "snap_pt": float(e_spt[:,k].mean()),
                "snap_mesh": float(e_ssf[:,k].mean()),
            } for k in range(9)},
        },
        "ensemble": {
            "n_folds": len(available),
            "soft_argmax": float(ee_sa.mean()),
            "snap_pt": float(ee_spt.mean()),
            "snap_mesh": float(ee_ssf.mean()),
            "per_landmark": {LANDMARK_NAMES[k]: {
                "soft_argmax": float(ee_sa[:,k].mean()),
                "snap_pt": float(ee_spt[:,k].mean()),
                "snap_mesh": float(ee_ssf[:,k].mean()),
            } for k in range(9)},
        },
    }
    out_path = PROJECT_ROOT / "results" / f"v1_inner_ensemble_seed{SEED}_sigma{SIGMA}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
