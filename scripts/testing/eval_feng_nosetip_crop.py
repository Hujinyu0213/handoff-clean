"""
Evaluate two additional uncropped-STL inference modes on the same 10 FENG subjects:

D) No bbox crop at all: full STL -> normalize -> infer
E) Nose-tip heuristic crop: estimate a nasal tip candidate from STL geometry,
   crop using a training-derived canonical box around that point, then infer.

This is a no-retrain test-time preprocessing experiment.
"""

import json
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts", "testing"))

import eval_feng_crop_vs_uncrop as base

OUT_DIR = os.path.join(ROOT_DIR, "results", "feng_nosetip_crop")


def compute_nosetip_box_stats():
    """Compute median bbox offsets from nasal tip to the cropped face cloud bbox."""
    lo_pads = []
    hi_pads = []
    for d in sorted(os.listdir(base.PC_ROOT)):
        folder = os.path.join(base.PC_ROOT, d)
        if not os.path.isdir(folder):
            continue
        pc_p = os.path.join(folder, "pointcloud_full.npy")
        lm_p = os.path.join(folder, "nose_landmarks.npy")
        if not (os.path.exists(pc_p) and os.path.exists(lm_p)):
            continue
        pc = np.load(pc_p).astype(np.float32)
        lm = np.load(lm_p).astype(np.float32).reshape(-1, 3)
        if lm.shape[0] < 9 or len(pc) == 0:
            continue
        nt = lm[-9:][3]  # nasal_tip in last 9
        lo_pads.append(nt - pc.min(0))
        hi_pads.append(pc.max(0) - nt)
    lo = np.median(np.stack(lo_pads), axis=0)
    hi = np.median(np.stack(hi_pads), axis=0)
    return lo.astype(np.float32), hi.astype(np.float32)


def estimate_nose_tip_from_axes(pts):
    """
    Heuristic nasal tip estimation from STL geometry.

    Assumptions learned from training set:
    - nasal tip is near the center in X
    - slightly lower than center in Y
    - strongly protruding in +Z

    Procedure:
    - take top 5% most frontal points by Z
    - among them score points by centrality in X/Y and frontal protrusion in Z
    - pick the best score
    """
    mins = pts.min(0)
    maxs = pts.max(0)
    center = pts.mean(0)
    rng = np.maximum(maxs - mins, 1e-6)

    z_thresh = np.percentile(pts[:, 2], 95.0)
    cand = pts[pts[:, 2] >= z_thresh]
    if len(cand) == 0:
        cand = pts

    # training prior: X near center, Y slightly below center, Z as large as possible
    x_score = np.abs((cand[:, 0] - center[0]) / rng[0])
    y_target = center[1] - 0.06 * rng[1]
    y_score = np.abs((cand[:, 1] - y_target) / rng[1])
    z_score = -((cand[:, 2] - center[2]) / rng[2])

    score = 1.0 * x_score + 0.7 * y_score + 1.8 * z_score
    return cand[np.argmin(score)]


def crop_from_nosetip(pts, nose_tip, lo_pad, hi_pad, extra_margin=10.0):
    lo = nose_tip - lo_pad - extra_margin
    hi = nose_tip + hi_pad + extra_margin
    mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    return pts[mask], lo, hi


def eval_subject(fid, sid, in_test, model, lo_pad, hi_pad):
    stl_path = os.path.join(base.FENG_DIR, f"{fid}_NE00WH_RAW___3Q_object.stl")
    train_folder = base.find_training_folder(sid)
    if not train_folder or not os.path.exists(stl_path):
        return None

    pc_npy = np.load(os.path.join(train_folder, "pointcloud_full.npy")).astype(np.float32)
    gt_lm = np.load(os.path.join(train_folder, "nose_landmarks.npy")).astype(np.float32).reshape(-1, 3)[-9:]
    tri_path = os.path.join(train_folder, "triangles.npy")
    tris = np.load(tri_path) if os.path.exists(tri_path) else None
    seed = abs(hash(sid)) % 10000

    # A baseline on cropped npy
    pc_norm_A, cA, sA = base.normalise(pc_npy)
    x_A = base.make_input(pc_norm_A, tris, seed=seed)
    _, refined_A = base.infer(model, x_A)
    snap_A = base.snap(refined_A, pc_norm_A)
    snap_mm_A = snap_A * sA + cA
    err_A = np.linalg.norm(snap_mm_A - gt_lm, axis=1)

    pts_stl = base.read_stl(stl_path)

    # D: full STL, no crop at all
    pc_norm_D, cD, sD = base.normalise(pts_stl)
    x_D = base.make_input(pc_norm_D, None, seed=seed)
    _, refined_D = base.infer(model, x_D)
    snap_D = base.snap(refined_D, pc_norm_D)
    snap_mm_D = snap_D * sD + cD
    err_D = np.linalg.norm(snap_mm_D - gt_lm, axis=1)

    # E: nose-tip axis heuristic crop
    nt_est = estimate_nose_tip_from_axes(pts_stl)
    pts_crop_E, loE, hiE = crop_from_nosetip(pts_stl, nt_est, lo_pad, hi_pad, extra_margin=10.0)
    if len(pts_crop_E) < 100:
        pts_crop_E = pts_stl
    pc_norm_E, cE, sE = base.normalise(pts_crop_E)
    x_E = base.make_input(pc_norm_E, None, seed=seed)
    _, refined_E = base.infer(model, x_E)
    snap_E = base.snap(refined_E, pc_norm_E)
    snap_mm_E = snap_E * sE + cE
    err_E = np.linalg.norm(snap_mm_E - gt_lm, axis=1)

    return {
        "feng_id": fid,
        "short_id": sid,
        "split_label": "TEST" if in_test else "train",
        "in_test_split": in_test,
        "mean_A": float(err_A.mean()),
        "mean_D": float(err_D.mean()),
        "mean_E": float(err_E.mean()),
        "err_A": err_A.tolist(),
        "err_D": err_D.tolist(),
        "err_E": err_E.tolist(),
        "stl_vertices": int(len(pts_stl)),
        "crop_E_vertices": int(len(pts_crop_E)),
        "nose_tip_est_mm": nt_est.tolist(),
    }


def print_summary(results):
    print("\n" + "=" * 86)
    print("  PER-SUBJECT MEAN ERROR (mm): A=cropped, D=full STL no bbox, E=nose-tip crop")
    print("=" * 86)
    print(f"  {'Subject':<10} {'Split':<6} {'A':>8} {'D':>8} {'E':>8} {'D-A':>8} {'E-A':>8} {'E-D':>8}")
    print("  " + "-" * 74)
    for r in results:
        print(f"  {r['feng_id']:<10} {r['split_label']:<6} {r['mean_A']:>8.3f} {r['mean_D']:>8.3f} {r['mean_E']:>8.3f} "
              f"{r['mean_D']-r['mean_A']:>8.3f} {r['mean_E']-r['mean_A']:>8.3f} {r['mean_E']-r['mean_D']:>8.3f}")
    mA = np.mean([r['mean_A'] for r in results])
    mD = np.mean([r['mean_D'] for r in results])
    mE = np.mean([r['mean_E'] for r in results])
    print("  " + "-" * 74)
    print(f"  {'MEAN(10)':<10} {'':<6} {mA:>8.3f} {mD:>8.3f} {mE:>8.3f} {mD-mA:>8.3f} {mE-mA:>8.3f} {mE-mD:>8.3f}")
    t = [r for r in results if r['in_test_split']]
    if t:
        tA = np.mean([r['mean_A'] for r in t])
        tD = np.mean([r['mean_D'] for r in t])
        tE = np.mean([r['mean_E'] for r in t])
        print(f"  {'MEAN(TEST)':<10} {'':<6} {tA:>8.3f} {tD:>8.3f} {tE:>8.3f} {tD-tA:>8.3f} {tE-tA:>8.3f} {tE-tD:>8.3f}")

    print("\nPer-landmark mean error (10 subjects):")
    print(f"  {'Landmark':<12} {'A':>8} {'D':>8} {'E':>8}")
    print("  " + "-" * 42)
    for i, lm in enumerate(base.LANDMARK_NAMES):
        a = np.mean([r['err_A'][i] for r in results])
        d = np.mean([r['err_D'][i] for r in results])
        e = np.mean([r['err_E'][i] for r in results])
        print(f"  {lm:<12} {a:>8.3f} {d:>8.3f} {e:>8.3f}")


def main():
    print("=" * 86)
    print("  NO-BBOX and NOSE-TIP-AXIS CROP EVALUATION")
    print("=" * 86)
    subjects = base.select_subjects()
    print("Selected subjects:")
    for fid, sid, it in subjects:
        print(f"  [{'TEST' if it else 'train'}] {fid} ({sid})")

    lo_pad, hi_pad = compute_nosetip_box_stats()
    print(f"\nMedian nasal-tip box pads (mm): lo={lo_pad}, hi={hi_pad}")

    model_path = os.path.join(base.MODELS_DIR, 'joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth')
    model = base.load_model(model_path)

    results = []
    print("\nRunning evaluation...")
    for fid, sid, it in subjects:
        r = eval_subject(fid, sid, it, model, lo_pad, hi_pad)
        if r is not None:
            print(f"  {fid}: A={r['mean_A']:.3f} D={r['mean_D']:.3f} E={r['mean_E']:.3f} cropE={r['crop_E_vertices']}")
            results.append(r)

    print_summary(results)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'nosetip_crop_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out}")


if __name__ == '__main__':
    main()
