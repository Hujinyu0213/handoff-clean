"""
Re-evaluate PN2+PN2 coarse-to-fine (pointnet2_stage1_final + pointnet2_stage2_refiner_best)
with soft-argmax / snap-pt / snap-mesh metrics.

Uses the same OLD test split (10% random, seed=42) that the original training used,
so soft-argmax should match the previously reported 5.294 mm.
"""
import sys, pathlib, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

TRAINING_DIR = pathlib.Path(__file__).parent / "training"
PROJECT_ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "pointnet2_ops_lib"))
sys.path.insert(0, str(TRAINING_DIR))
sys.path.insert(0, str(TRAINING_DIR.parent))
sys.path.insert(0, str(PROJECT_ROOT))

import train_heatmap_joint_flip_v3 as base
from pointnet2_reg import PointNet2RegMSG

device = base.device

MODELS_DIR = PROJECT_ROOT / "models"

STAGE1_PATH = MODELS_DIR / "pointnet2_stage1_final.pth"
STAGE2_PATH = MODELS_DIR / "pointnet2_stage2_refiner_best.pth"

NUM_TARGET_POINTS = 9
PATCH_POINTS = 512
PATCH_RADIUS  = 0.25  # default used in original script

LANDMARK_NAMES = [
    "glabella", "nasion", "rhinion", "nasal_tip",
    "subnasale", "alare_r", "alare_l", "zygion_r", "zygion_l",
]

SA1_RADII_STAGE1 = [0.1, 0.2, 0.4]
SA2_RADII_STAGE1 = [0.2, 0.4, 0.8]
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]
OUTPUT_DIM = NUM_TARGET_POINTS * 3


# ---------- helpers ----------

def predict_coarse(model, X_np, batch_size=12):
    model.eval()
    preds = []
    loader = DataLoader(torch.from_numpy(X_np).float(), batch_size=batch_size)
    with torch.no_grad():
        for pc in loader:
            out = model(pc.to(device)).cpu().numpy().reshape(-1, NUM_TARGET_POINTS, 3)
            preds.append(out)
    return np.concatenate(preds, axis=0)


def crop_patch(pc_np, center, radius=PATCH_RADIUS, n_points=PATCH_POINTS):
    dists = np.linalg.norm(pc_np - center, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0:
        inside = np.argsort(dists)[:n_points]
    if inside.size < n_points:
        repeat_idx = np.random.choice(inside, n_points - inside.size, replace=True)
        inside = np.concatenate([inside, repeat_idx])
    else:
        inside = np.random.choice(inside, n_points, replace=False)
    return pc_np[inside] - center


def refine_batch(model_s1, model_s2, X_np: np.ndarray, radius=PATCH_RADIUS):
    """Returns refined (N, 9, 3) and coarse (N, 9, 3) in normalised space."""
    model_s1.eval()
    model_s2.eval()
    coarse = predict_coarse(model_s1, X_np)          # (N, 9, 3)
    refined_list = []
    for i in range(X_np.shape[0]):
        pc_np = X_np[i].T                            # (P, 3)
        coarse_i = coarse[i]
        patches = []
        for j in range(NUM_TARGET_POINTS):
            r_j = radius[j] if isinstance(radius, (list, tuple, np.ndarray)) else radius
            patch = crop_patch(pc_np, coarse_i[j], radius=r_j)  # (P2, 3)
            patches.append(patch.T)                               # (3, P2)
        patches_t = torch.from_numpy(np.stack(patches)).float().to(device)  # (9, 3, P2)
        with torch.no_grad():
            res = model_s2(patches_t).cpu().numpy().reshape(-1, 3)          # (9, 3)
        refined_list.append(coarse_i + res)
    return np.stack(refined_list, axis=0), coarse


def compute_errors(pred, Yte, Ste, full_clouds_te, triangles_te):
    errs_sa = np.linalg.norm(pred - Yte, axis=2) * Ste[:, None]

    snap_pt_all = np.empty_like(pred)
    snap_sf_all = np.empty_like(pred)
    for i in tqdm(range(len(pred)), desc="snap", leave=False):
        pc  = full_clouds_te[i]
        tri = triangles_te[i] if triangles_te else None
        for k in range(NUM_TARGET_POINTS):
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
    # ── load data ─────────────────────────────────────────────────────────────
    # 1. Load c2f data (8192-pt FPS, model-compatible X) using c2f's load_data()
    # 2. Load base data (16384-pt mesh, has full_clouds + triangles) for snap-mesh
    print("Loading c2f data (8192-pt FPS) …")
    # Import c2f load_data by loading module functions directly
    import importlib.util, types
    c2f_path = str(TRAINING_DIR / "main_script_pointnet2_coarse_to_fine.py")
    spec = importlib.util.spec_from_file_location("c2f_module", c2f_path)
    c2f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c2f)

    X_c2f, Y_c2f, Scales_c2f, names_c2f = c2f.load_data()
    print(f"c2f data loaded: {len(X_c2f)} samples, X shape: {X_c2f.shape}")

    # Reproduce OLD test split: 10% random, seed=42 (same as c2f training)
    n_samples = len(X_c2f)
    n_test = max(1, int(n_samples * 0.1))
    rng = np.random.RandomState(42)
    test_idx = rng.choice(n_samples, size=n_test, replace=False)

    Xte  = X_c2f[test_idx]                                    # (N_te, 3, 8192)
    Yte  = Y_c2f[test_idx].reshape(-1, NUM_TARGET_POINTS, 3)  # (N_te, 9, 3)
    Ste  = Scales_c2f[test_idx]                               # (N_te,)
    names_te = [names_c2f[i] for i in test_idx]

    print(f"Test set size: N={len(Xte)}")
    print(f"Test names: {names_te}")

    # 2. For snap-pt: use 8192-pt clouds from Xte (X.T → (8192,3))
    # For snap-mesh: load base data and extract triangles matched by name
    print("\nLoading base data (16384-pt mesh, for snap triangles) …")
    X_base, Y_base, scales_base, names_base, full_clouds_base, triangles_base = base.load_data()
    name_to_idx_base = {n: i for i, n in enumerate(names_base)}

    snap_clouds_te = []
    snap_triangles_te = []
    missing = 0
    for name in names_te:
        if name in name_to_idx_base:
            bi = name_to_idx_base[name]
            snap_clouds_te.append(full_clouds_base[bi])
            snap_triangles_te.append(triangles_base[bi] if triangles_base else None)
        else:
            # fallback to 8192-pt cloud (no triangles)
            missing += 1
            idx_local = names_c2f.index(name)
            snap_clouds_te.append(X_c2f[idx_local].T)  # (8192, 3)
            snap_triangles_te.append(None)
    if missing:
        print(f"  WARNING: {missing} samples not found in base data, using 8192-pt cloud (no triangles)")
    else:
        print(f"  All {len(names_te)} test samples matched to base data.")

    # ── load models ───────────────────────────────────────────────────────────
    model_s1 = PointNet2RegMSG(
        output_dim=OUTPUT_DIM, normal_channel=False, dropout=0.0,
        sa1_radii=SA1_RADII_STAGE1, sa2_radii=SA2_RADII_STAGE1,
    ).to(device)
    model_s1.load_state_dict(torch.load(STAGE1_PATH, map_location=device, weights_only=False))
    print(f"Loaded stage1: {STAGE1_PATH.name}")

    model_s2 = PointNet2RegMSG(
        output_dim=3, normal_channel=False, dropout=0.0,
        sa1_radii=SA1_RADII_STAGE2, sa2_radii=SA2_RADII_STAGE2,
    ).to(device)
    model_s2.load_state_dict(torch.load(STAGE2_PATH, map_location=device, weights_only=False))
    print(f"Loaded stage2: {STAGE2_PATH.name}")

    # ── recompute adaptive radius_use (same as train_stage2 logic) ────────────
    # train split is the 90% complement of test_idx
    train_idx_c2f = np.setdiff1d(np.arange(n_samples), test_idx)
    X_tr = X_c2f[train_idx_c2f]
    Y_tr = Y_c2f[train_idx_c2f]
    Scales_tr = Scales_c2f[train_idx_c2f]
    print("Computing adaptive radius from stage1 errors on training set …")
    coarse_tr = predict_coarse(model_s1, X_tr)
    tgt_tr = Y_tr.reshape(-1, NUM_TARGET_POINTS, 3)
    err_norm = np.linalg.norm(coarse_tr - tgt_tr, axis=2)  # (N_tr, 9)
    CENTER_JITTER = 0.05
    jitter_std = np.maximum(CENTER_JITTER, np.percentile(err_norm, 80, axis=0))
    radius_use = np.maximum(PATCH_RADIUS, np.percentile(err_norm, 95, axis=0) * 1.2)
    print(f"  radius_use: {radius_use.tolist()}")
    print(f"  jitter_std: {jitter_std.tolist()}")

    # ── inference ─────────────────────────────────────────────────────────────
    print("Running inference …")
    refined, coarse = refine_batch(model_s1, model_s2, Xte, radius=radius_use)  # (N_te, 9, 3)

    # sanity check against previously reported coarse / refined numbers
    coarse_errs = np.linalg.norm(coarse - Yte, axis=2) * Ste[:, None]
    refined_errs_sa = np.linalg.norm(refined - Yte, axis=2) * Ste[:, None]
    print(f"\nSanity check  coarse_mean_mm: {coarse_errs.mean():.3f}  (expected ~7.969)")
    print(f"Sanity check refined_mean_mm: {refined_errs_sa.mean():.3f}  (expected ~5.294)")

    # ── compute snap metrics ───────────────────────────────────────────────────
    print("\nComputing snap metrics …")
    errs_sa, errs_spt, errs_ssf = compute_errors(refined, Yte, Ste, snap_clouds_te, snap_triangles_te)

    print_table(errs_sa, errs_spt, errs_ssf, "PN2+PN2 Coarse-to-Fine (old 10% split)")

    # per-landmark per-metric summary dict
    results = {}
    for k, name in enumerate(LANDMARK_NAMES):
        results[name] = {
            "soft_argmax": float(errs_sa[:,k].mean()),
            "snap_pt":     float(errs_spt[:,k].mean()),
            "snap_mesh":   float(errs_ssf[:,k].mean()),
        }
    results["OVERALL"] = {
        "soft_argmax": float(errs_sa.mean()),
        "snap_pt":     float(errs_spt.mean()),
        "snap_mesh":   float(errs_ssf.mean()),
    }
    import json
    out_path = PROJECT_ROOT / "results" / "coarse_to_fine" / "coarse_to_fine_snap_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
