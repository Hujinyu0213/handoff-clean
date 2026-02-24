"""
Export heatmap predictions for ALL 9 landmarks as XYZ files for VTK visualisation.

Output structure:
    results/predicted_points_all_landmarks_heatmap/<sample>/
        {sample}_{lm_tag}_predicted.xyz       <- soft-argmax (heatmap)
        {sample}_{lm_tag}_ground_truth.xyz
        {sample}_{lm_tag}_coarse.xyz
        {sample}_{lm_tag}_predicted_snapped.xyz
        {sample}_all_meta.txt                 <- error table for all landmarks

Usage:
    python scripts/testing/export_heatmap_xyz_all.py
    python scripts/testing/export_heatmap_xyz_all.py --samples F001_NE00WH_F3D_THIBAULT
"""
import argparse, json, os, sys, zlib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
OUT_ROOT    = os.path.join(ROOT_DIR, "results", "predicted_points_all_landmarks_heatmap")
for p in [ROOT_DIR, MODELS_DIR]:
    if p not in sys.path: sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from pointnet2_ops.pointnet2_utils import furthest_point_sample
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts", "training"))
from train_heatmap_single_landmark import PointNet2HeatmapS2, extract_patch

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

MAX_POINTS  = 8192
RANDOM_SEED = 42
SA1_RADII_S1 = [0.1, 0.2, 0.4]
SA2_RADII_S1 = [0.2, 0.4, 0.8]
SA1_RADII_S2 = [0.05, 0.1, 0.2]
DROPOUT_S1   = 0.4
DROPOUT_S2   = 0.3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


def fps(pts, n, seed=None):
    if device.type == "cuda" and pts.shape[0] >= n:
        try:
            t = torch.from_numpy(pts).float().unsqueeze(0).to(device)
            idx = furthest_point_sample(t, n)
            return pts[idx[0].cpu().numpy()]
        except Exception: pass
    rng = np.random.RandomState(seed if seed is not None else 0)
    idx = rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]


def stable_seed(name: str, base_seed: int = RANDOM_SEED) -> int:
    return (zlib.adler32(name.encode("utf-8")) + int(base_seed)) & 0xFFFFFFFF


def save_xyz(path, point, label=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {label}\n")
        f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")


def load_models(lm_tag):
    s1_path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_stage1_final.pth")
    s2_path = os.path.join(MODELS_DIR, f"pointnet2_{lm_tag}_heatmap_stage2_best.pth")
    if not os.path.exists(s1_path):
        raise FileNotFoundError(f"Stage1 model not found: {s1_path}")
    if not os.path.exists(s2_path):
        raise FileNotFoundError(f"HeatmapS2 model not found: {s2_path}")
    m1 = PointNet2RegMSG(3, normal_channel=False, dropout=DROPOUT_S1,
                         sa1_radii=SA1_RADII_S1, sa2_radii=SA2_RADII_S1).to(device)
    m1.load_state_dict(torch.load(s1_path, map_location=device, weights_only=False))
    m1.eval()
    m2 = PointNet2HeatmapS2(dropout=DROPOUT_S2, sa1_radii=SA1_RADII_S2).to(device)
    m2.load_state_dict(torch.load(s2_path, map_location=device, weights_only=False))
    m2.eval()
    return m1, m2


def get_radius(lm_tag):
    cv_path = os.path.join(ROOT_DIR, "results", f"{lm_tag}_grid_search_cv_eval.json")
    if os.path.exists(cv_path):
        with open(cv_path) as f:
            return float(json.load(f)["radius_used"])
    return LANDMARK_REGISTRY[lm_tag]["default_radius"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--landmarks", nargs="*", default=list(LANDMARK_REGISTRY.keys()))
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Get test sample names from any eval json
    if args.samples:
        test_names = args.samples
    else:
        split_path = os.path.join(ROOT_DIR, "results", "training_histories",
                                  "nasal_tip_test_split.json")
        with open(split_path) as f:
            test_names = json.load(f)["test_names"]
    print(f"Samples ({len(test_names)}): {test_names}\n")

    # Pre-load all point clouds and landmarks
    print("Loading point clouds...")
    pc_data = {}
    for name in test_names:
        pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_path = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        if not (os.path.exists(pc_path) and os.path.exists(lm_path)):
            print(f"  [SKIP] {name}"); continue
        pc_raw = np.load(pc_path).astype(np.float32)
        lm     = np.load(lm_path).astype(np.float32)
        if lm.ndim == 1: lm = lm.reshape(-1, 3)
        if lm.shape[0] < 9: print(f"  [SKIP] {name} <9 lm"); continue
        centroid = pc_raw.mean(0)
        pc_c     = pc_raw - centroid
        scale    = float(np.std(pc_c)); scale = max(scale, 1e-6)
        pc_c    /= scale
        pc_fps   = fps(pc_c, MAX_POINTS, seed=stable_seed(name, args.seed))
        pc_data[name] = {
            "pc_raw": pc_raw, "pc_fps": pc_fps, "pc_full_norm": pc_c,
            "centroid": centroid, "scale": scale,
            "lm_raw": lm[-9:]
        }
    print(f"  {len(pc_data)} samples loaded\n")

    # Per-landmark inference
    all_results = {name: {} for name in pc_data}

    for lm_tag in args.landmarks:
        cfg      = LANDMARK_REGISTRY[lm_tag]
        lm_index = cfg["index"]
        radius   = get_radius(lm_tag)
        print(f"[{lm_tag}]  index={lm_index}  radius={radius}")

        try:
            m1, m2 = load_models(lm_tag)
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}"); continue

        for name, d in pc_data.items():
            pc_fps   = d["pc_fps"]
            pc_full_norm = d["pc_full_norm"]
            centroid = d["centroid"]
            scale    = d["scale"]
            gt_raw   = d["lm_raw"][lm_index]

            # Stage-1 coarse
            with torch.no_grad():
                coarse_c = m1(torch.from_numpy(pc_fps.T[None]).float().to(device)
                              ).cpu().numpy().reshape(3)

            # Stage-2 heatmap
            patch_rng = np.random.RandomState(stable_seed(f"{name}:{lm_tag}", args.seed))
            patch_np, patch_pts_c = extract_patch(pc_fps, coarse_c, radius, rng=patch_rng)
            with torch.no_grad():
                pred_r, _, _ = m2(torch.from_numpy(patch_np[None]).float().to(device))
            pred_res  = pred_r.cpu().numpy().reshape(3)
            refined_c = coarse_c + pred_res

            # Snap-nearest to raw full cloud (normalised space, not FPS)
            snap_idx  = np.argmin(np.linalg.norm(pc_full_norm - refined_c, axis=1))
            snapped_c = pc_full_norm[snap_idx]

            # De-normalise
            coarse_mm  = coarse_c  * scale + centroid
            refined_mm = refined_c * scale + centroid
            snapped_mm = snapped_c * scale + centroid
            gt_mm      = gt_raw

            e_c = float(np.linalg.norm(coarse_mm  - gt_mm))
            e_r = float(np.linalg.norm(refined_mm - gt_mm))
            e_s = float(np.linalg.norm(snapped_mm - gt_mm))

            all_results[name][lm_tag] = {
                "coarse_mm":  coarse_mm,
                "refined_mm": refined_mm,
                "snapped_mm": snapped_mm,
                "gt_mm":      gt_mm,
                "e_c": e_c, "e_r": e_r, "e_s": e_s,
                "radius": radius
            }
            print(f"  {name:<35} coarse={e_c:.2f}  heatmap={e_r:.2f}  snap={e_s:.2f} mm")

        print()

    # Save XYZ files
    print("Saving XYZ files...")
    for name, lm_dict in all_results.items():
        sample_dir = os.path.join(OUT_ROOT, name)
        os.makedirs(sample_dir, exist_ok=True)

        for lm_tag, r in lm_dict.items():
            save_xyz(os.path.join(sample_dir, f"{name}_{lm_tag}_predicted.xyz"),
                     r["refined_mm"], f"heatmap_soft_argmax_{lm_tag}")
            save_xyz(os.path.join(sample_dir, f"{name}_{lm_tag}_ground_truth.xyz"),
                     r["gt_mm"], f"gt_{lm_tag}")
            save_xyz(os.path.join(sample_dir, f"{name}_{lm_tag}_coarse.xyz"),
                     r["coarse_mm"], f"coarse_{lm_tag}")
            save_xyz(os.path.join(sample_dir, f"{name}_{lm_tag}_predicted_snapped.xyz"),
                     r["snapped_mm"], f"snap_nearest_{lm_tag}")

        # Meta text for VTK legend
        meta_path = os.path.join(sample_dir, f"{name}_all_meta.txt")
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write(f"Sample: {name}\n")
            f.write(f"{'Landmark':<14}  coarse   heatmap  snap\n")
            f.write(f"{'─'*46}\n")
            for lm_tag, r in lm_dict.items():
                f.write(f"{lm_tag:<14}  {r['e_c']:6.2f}   {r['e_r']:6.2f}   {r['e_s']:6.2f}\n")
            means_c = np.mean([r["e_c"] for r in lm_dict.values()])
            means_r = np.mean([r["e_r"] for r in lm_dict.values()])
            means_s = np.mean([r["e_s"] for r in lm_dict.values()])
            f.write(f"{'─'*46}\n")
            f.write(f"{'MEAN':<14}  {means_c:6.2f}   {means_r:6.2f}   {means_s:6.2f}\n")

    print(f"\n[OUTPUT] {OUT_ROOT}")
    first = next(iter(all_results))
    print(f"\nTo visualise all 9 landmarks:")
    print(f"  python scripts/visualization/view_vtk_all_landmarks.py \\")
    print(f"    --sample {first} \\")
    print(f"    --pred-dir {OUT_ROOT}/{first} \\")
    print(f"    --view front --project-root .")


if __name__ == "__main__":
    main()
