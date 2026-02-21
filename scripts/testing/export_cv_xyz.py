"""
Export XYZ prediction files from the grid_search_cv trained models.

Writes results/predicted_points_9landmarks_cv/<sample>/lm{j:02d}_{name}_{tag}.xyz
so that view_vtk_9landmarks.py can visualize them via --pred-dir.

Usage:
  python scripts/testing/export_cv_xyz.py
  python scripts/testing/export_cv_xyz.py --samples F001_NE00WH_F3D_THIBAULT F011_NE00WH_F3D_THIBAULT
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import torch

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_DIR   = os.path.join(ROOT_DIR, "data", "pointcloud")
OUT_DIR    = os.path.join(ROOT_DIR, "results", "predicted_points_9landmarks_cv")

for p in [ROOT_DIR, MODELS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG                        # noqa: E402
from pointnet2_ops.pointnet2_utils import furthest_point_sample  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── constants (must match train_single_landmark.py) ───────────────────────────
MAX_POINTS   = 8192
PATCH_POINTS = 512
RANDOM_SEED  = 42

SA1_RADII_S1 = [0.1, 0.2, 0.4]
SA2_RADII_S1 = [0.2, 0.4, 0.8]
SA1_RADII_S2 = [0.05, 0.1, 0.2]
SA2_RADII_S2 = [0.1, 0.2, 0.4]
DROPOUT_S1   = 0.4
DROPOUT_S2   = 0.3

LANDMARK_NAMES = [
    "Glabella", "Nasion", "Rhinion",
    "Nasal_Tip", "Subnasale",
    "Alare_R", "Alare_L",
    "Zygion_R", "Zygion_L",
]

LANDMARK_TAGS = [
    "glabella", "nasion", "rhinion",
    "nasal_tip", "subnasale",
    "alare_r", "alare_l",
    "zygion_r", "zygion_l",
]


# ── helpers ───────────────────────────────────────────────────────────────────
def fps(pts, n, seed=0):
    pts_t = torch.from_numpy(pts).float().unsqueeze(0).to(device)
    with torch.no_grad():
        idx = furthest_point_sample(pts_t, n).cpu().numpy()[0]
    return pts[idx]


def load_model_s1(lm_tag):
    m = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                        sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
    path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_stage1_final.pth")
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m


def load_model_s2(lm_tag):
    m = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S2,
                        sa1_radii=SA1_RADII_S2, sa2_radii=SA2_RADII_S2).to(device)
    path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_stage2_best.pth")
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m


def load_radius(lm_tag):
    """Read best radius from saved eval JSON."""
    path = os.path.join(ROOT_DIR, "results", f"{lm_tag}_grid_search_cv_eval.json")
    with open(path) as f:
        d = json.load(f)
    return float(d["radius_used"])


def predict(model_s1, model_s2, pc_fps_norm, radius):
    """
    pc_fps_norm : (8192, 3) normalised FPS cloud
    Returns coarse, refined, snapped  -- all in normalised coords
    """
    x = torch.from_numpy(pc_fps_norm.T[None]).float().to(device)  # (1,3,N)
    with torch.no_grad():
        coarse = model_s1(x).cpu().numpy().reshape(3)

    dists  = np.linalg.norm(pc_fps_norm - coarse, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0:
        inside = np.argsort(dists)[:PATCH_POINTS]
    if inside.size < PATCH_POINTS:
        inside = np.concatenate([inside,
            np.random.choice(inside, PATCH_POINTS - inside.size, replace=True)])
    else:
        np.random.seed(RANDOM_SEED)
        inside = np.random.choice(inside, PATCH_POINTS, replace=False)

    patch = (pc_fps_norm[inside] - coarse).T.astype(np.float32)
    with torch.no_grad():
        res = model_s2(torch.from_numpy(patch[None]).float().to(device)
                       ).cpu().numpy().reshape(3)
    refined = coarse + res

    # snap to FPS cloud
    snap_idx = np.argmin(np.linalg.norm(pc_fps_norm - refined, axis=1))
    snapped  = pc_fps_norm[snap_idx]
    return coarse, refined, snapped


def write_xyz(path, pt, label):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {label}\n")
        f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n")


def to_mm(pt_norm, centroid, scale):
    return pt_norm * scale + centroid


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="*", default=None,
                    help="List of sample names. Default: all test samples from glabella split.")
    args = ap.parse_args()

    # Determine sample list
    if args.samples:
        sample_names = args.samples
    else:
        split_path = os.path.join(ROOT_DIR, "results", "training_histories",
                                  "glabella_test_split.json")
        with open(split_path) as f:
            sample_names = json.load(f)["test_names"]
    print(f"Exporting {len(sample_names)} samples: {sample_names}")

    # Load all 9 model pairs + radii
    print("\nLoading models...")
    models_s1 = {}
    models_s2 = {}
    radii     = {}
    for tag in LANDMARK_TAGS:
        print(f"  {tag} ...", end=" ", flush=True)
        models_s1[tag] = load_model_s1(tag)
        models_s2[tag] = load_model_s2(tag)
        radii[tag]     = load_radius(tag)
        print(f"radius={radii[tag]:.2f}")

    # Export per sample
    print(f"\nExporting XYZ files -> {OUT_DIR}")
    for sample in sample_names:
        pc_path = os.path.join(DATA_DIR, sample, "pointcloud_full.npy")
        lm_path = os.path.join(DATA_DIR, sample, "nose_landmarks.npy")
        if not os.path.exists(pc_path):
            print(f"  [SKIP] {sample} — no pointcloud"); continue

        pc_raw = np.load(pc_path).astype(np.float32)
        lm_all = np.load(lm_path).astype(np.float32)
        if lm_all.ndim == 1: lm_all = lm_all.reshape(-1, 3)
        lm9 = lm_all[-9:]   # last-9 landmarks in mm (original coords)

        # Normalise
        centroid = pc_raw.mean(0)
        scale_   = float(np.std(pc_raw - centroid))
        if scale_ < 1e-6: scale_ = 1.0
        pc_norm  = (pc_raw - centroid) / scale_

        pc_fps_norm = fps(pc_norm, MAX_POINTS, seed=abs(hash(sample)) % 10000)
        out_sample  = os.path.join(OUT_DIR, sample)

        print(f"  {sample}")
        for j, (tag, name) in enumerate(zip(LANDMARK_TAGS, LANDMARK_NAMES)):
            coarse_n, refined_n, snapped_n = predict(
                models_s1[tag], models_s2[tag], pc_fps_norm, radii[tag])

            # Denormalise to mm
            coarse_mm  = to_mm(coarse_n,  centroid, scale_)
            refined_mm = to_mm(refined_n, centroid, scale_)
            snapped_mm = to_mm(snapped_n, centroid, scale_)
            gt_mm      = lm9[j]

            # Error
            e_s = float(np.linalg.norm(snapped_mm - gt_mm))
            e_r = float(np.linalg.norm(refined_mm - gt_mm))
            print(f"    L{j} {name:<12} refined={e_r:.2f}mm  snapped={e_s:.2f}mm")

            # Write XYZ files
            base = os.path.join(out_sample, f"lm{j:02d}_{name}")
            write_xyz(base + "_coarse.xyz",  coarse_mm,  f"coarse {name}")
            write_xyz(base + "_refined.xyz", refined_mm, f"refined {name}")
            write_xyz(base + "_snapped.xyz", snapped_mm, f"snapped {name}")
            write_xyz(base + "_gt.xyz",      gt_mm,      f"gt {name}")

    print(f"\n[DONE] XYZ files saved to {OUT_DIR}")
    print("\nVisualize with:")
    print(f"  python scripts/visualization/view_vtk_9landmarks.py \\")
    print(f"      --sample <SAMPLE_NAME> \\")
    print(f"      --pred-dir results/predicted_points_9landmarks_cv/<SAMPLE_NAME> \\")
    print(f"      --view front")


if __name__ == "__main__":
    main()
