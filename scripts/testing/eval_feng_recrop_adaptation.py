"""
No-retrain adaptation for uncropped STL inference.

Idea:
1. First-pass on uncropped STL using the current bbox crop.
2. Use the predicted landmark cluster to define a tighter recrop box.
3. Re-normalize and re-run the same trained model.

This tests whether the current model can be adapted to uncropped inputs
via test-time preprocessing only, without retraining.
"""

import json
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts", "testing"))

import eval_feng_crop_vs_uncrop as base

OUT_DIR = os.path.join(ROOT_DIR, "results", "feng_recrop_adaptation")


def compute_training_pad_stats():
    """
    Estimate how much the face cloud extends beyond the 9-landmark bbox.

    Returns:
        pad_lo, pad_hi: (3,) median padding in mm
    """
    pads_lo = []
    pads_hi = []
    for d in sorted(os.listdir(base.PC_ROOT)):
        folder = os.path.join(base.PC_ROOT, d)
        if not os.path.isdir(folder):
            continue
        pc_p = os.path.join(folder, "pointcloud_full.npy")
        lm_p = os.path.join(folder, "nose_landmarks.npy")
        if not (os.path.exists(pc_p) and os.path.exists(lm_p)):
            continue
        pc = np.load(pc_p).astype(np.float32)
        lm = np.load(lm_p).astype(np.float32).reshape(-1, 3)[-9:]
        pc_min, pc_max = pc.min(0), pc.max(0)
        lm_min, lm_max = lm.min(0), lm.max(0)
        pads_lo.append(lm_min - pc_min)
        pads_hi.append(pc_max - lm_max)
    pad_lo = np.median(np.stack(pads_lo), axis=0)
    pad_hi = np.median(np.stack(pads_hi), axis=0)
    return pad_lo.astype(np.float32), pad_hi.astype(np.float32)


def recrop_from_predicted_landmarks(full_stl_pts, pred_lm_mm, pad_lo, pad_hi, extra_margin=10.0):
    """Build a tighter recrop box around predicted landmarks."""
    lm_min = pred_lm_mm.min(0)
    lm_max = pred_lm_mm.max(0)
    lo = lm_min - pad_lo - extra_margin
    hi = lm_max + pad_hi + extra_margin
    mask = np.all((full_stl_pts >= lo) & (full_stl_pts <= hi), axis=1)
    pts = full_stl_pts[mask]
    return pts, lo, hi


def eval_subject_with_recrop(feng_id, short_id, in_test, model, pad_lo, pad_hi, margin_mm=20.0):
    """Return dict with A/B/C errors."""
    # First compute baseline A/B using existing code pieces
    stl_path = os.path.join(base.FENG_DIR, f"{feng_id}_NE00WH_RAW___3Q_object.stl")
    train_folder = base.find_training_folder(short_id)
    if not train_folder or not os.path.exists(stl_path):
        return None

    pc_npy  = np.load(os.path.join(train_folder, "pointcloud_full.npy")).astype(np.float32)
    lm_all  = np.load(os.path.join(train_folder, "nose_landmarks.npy")).astype(np.float32)
    gt_lm   = lm_all[-9:]
    tri_path = os.path.join(train_folder, "triangles.npy")
    tris_npy = np.load(tri_path) if os.path.exists(tri_path) else None
    seed = abs(hash(short_id)) % 10000

    # A: cropped NPY baseline
    pc_norm_A, cA, sA = base.normalise(pc_npy)
    x_A = base.make_input(pc_norm_A, tris_npy, seed=seed)
    _, refined_A = base.infer(model, x_A)
    snap_A = base.snap(refined_A, pc_norm_A)
    snap_mm_A = snap_A * sA + cA
    err_A = np.linalg.norm(snap_mm_A - gt_lm, axis=1)

    # B: current uncropped STL pipeline
    pts_stl = base.read_stl(stl_path)
    lo0 = pc_npy.min(0) - margin_mm
    hi0 = pc_npy.max(0) + margin_mm
    pts_crop_B = pts_stl[np.all((pts_stl >= lo0) & (pts_stl <= hi0), axis=1)]
    if len(pts_crop_B) < 100:
        pts_crop_B = pts_stl
    pc_norm_B, cB, sB = base.normalise(pts_crop_B)
    x_B = base.make_input(pc_norm_B, None, seed=seed)
    _, refined_B = base.infer(model, x_B)
    snap_B = base.snap(refined_B, pc_norm_B)
    snap_mm_B = snap_B * sB + cB
    err_B = np.linalg.norm(snap_mm_B - gt_lm, axis=1)

    # C: recrop around first-pass predicted landmarks from B
    pts_crop_C, loC, hiC = recrop_from_predicted_landmarks(pts_stl, snap_mm_B, pad_lo, pad_hi, extra_margin=10.0)
    if len(pts_crop_C) < 100:
        pts_crop_C = pts_crop_B
    pc_norm_C, cC, sC = base.normalise(pts_crop_C)
    x_C = base.make_input(pc_norm_C, None, seed=seed)
    _, refined_C = base.infer(model, x_C)
    snap_C = base.snap(refined_C, pc_norm_C)
    snap_mm_C = snap_C * sC + cC
    err_C = np.linalg.norm(snap_mm_C - gt_lm, axis=1)

    return {
        "feng_id": feng_id,
        "short_id": short_id,
        "split_label": "TEST" if in_test else "train",
        "in_test_split": in_test,
        "err_A": err_A.tolist(),
        "err_B": err_B.tolist(),
        "err_C": err_C.tolist(),
        "mean_A": float(err_A.mean()),
        "mean_B": float(err_B.mean()),
        "mean_C": float(err_C.mean()),
        "stl_vertices": int(len(pts_stl)),
        "crop_B_vertices": int(len(pts_crop_B)),
        "crop_C_vertices": int(len(pts_crop_C)),
    }


def print_summary(results):
    print("\n" + "=" * 88)
    print("  PER-SUBJECT MEAN ERROR (mm): A=cropped NPY, B=current STL crop, C=recrop adapt")
    print("=" * 88)
    print(f"  {'Subject':<10} {'Split':<6} {'A':>8} {'B':>8} {'C':>8} {'B-A':>8} {'C-B':>8} {'C-A':>8}")
    print("  " + "-" * 76)
    for r in results:
        print(f"  {r['feng_id']:<10} {r['split_label']:<6} {r['mean_A']:>8.3f} {r['mean_B']:>8.3f} {r['mean_C']:>8.3f} "
              f"{r['mean_B']-r['mean_A']:>8.3f} {r['mean_C']-r['mean_B']:>8.3f} {r['mean_C']-r['mean_A']:>8.3f}")
    mean_A = np.mean([r['mean_A'] for r in results])
    mean_B = np.mean([r['mean_B'] for r in results])
    mean_C = np.mean([r['mean_C'] for r in results])
    print("  " + "-" * 76)
    print(f"  {'MEAN(10)':<10} {'':<6} {mean_A:>8.3f} {mean_B:>8.3f} {mean_C:>8.3f} {mean_B-mean_A:>8.3f} {mean_C-mean_B:>8.3f} {mean_C-mean_A:>8.3f}")

    test_res = [r for r in results if r['in_test_split']]
    if test_res:
        tA = np.mean([r['mean_A'] for r in test_res])
        tB = np.mean([r['mean_B'] for r in test_res])
        tC = np.mean([r['mean_C'] for r in test_res])
        print(f"  {'MEAN(TEST)':<10} {'':<6} {tA:>8.3f} {tB:>8.3f} {tC:>8.3f} {tB-tA:>8.3f} {tC-tB:>8.3f} {tC-tA:>8.3f}")

    print("\nPer-landmark mean error (10 subjects, snap-to-surface):")
    print(f"  {'Landmark':<12} {'A':>8} {'B':>8} {'C':>8}")
    print("  " + "-" * 42)
    for i, lm in enumerate(base.LANDMARK_NAMES):
        a = np.mean([r['err_A'][i] for r in results])
        b = np.mean([r['err_B'][i] for r in results])
        c = np.mean([r['err_C'][i] for r in results])
        print(f"  {lm:<12} {a:>8.3f} {b:>8.3f} {c:>8.3f}")


def main():
    print("=" * 88)
    print("  NO-RETRAIN ADAPTATION TEST: landmark-guided recrop on uncropped STL")
    print("=" * 88)
    subjects = base.select_subjects()
    print("Selected subjects:")
    for fid, sid, test in subjects:
        print(f"  [{'TEST' if test else 'train'}] {fid} ({sid})")

    print("\nEstimating training pad statistics...")
    pad_lo, pad_hi = compute_training_pad_stats()
    print(f"  median pad_lo (mm): {pad_lo}")
    print(f"  median pad_hi (mm): {pad_hi}")

    model_path = os.path.join(base.MODELS_DIR, "joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth")
    print("\nLoading model...")
    model = base.load_model(model_path)

    results = []
    print("\nRunning evaluation...")
    for fid, sid, in_test in subjects:
        r = eval_subject_with_recrop(fid, sid, in_test, model, pad_lo, pad_hi)
        if r is not None:
            print(f"  {fid}: A={r['mean_A']:.3f}  B={r['mean_B']:.3f}  C={r['mean_C']:.3f}")
            results.append(r)

    print_summary(results)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "recrop_adaptation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
