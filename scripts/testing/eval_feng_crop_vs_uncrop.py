"""
Evaluation: Cropped-NPY vs Uncropped-STL inference on INTERRATER_FENG subjects.

Selects 10 subjects from the 20 INTERRATER_FENG patients:
  - Priority: subjects that fall in the seed=42 test split (unseen during training)
  - If fewer than 10, fill with random FENG subjects from the train split

For each subject, runs the best PT+Patch Floor model on:
  (A) Cropped NPY  — the exact same training pointcloud (data/pointcloud/<ID>/)
  (B) Uncropped STL → bbox-crop → normalise (the realistic new-patient pipeline)

Compares both against GT landmarks (nose_landmarks.npy, last 9 of 21 nodes).
Reports per-landmark and overall errors for A vs B.
"""

import argparse, json, os, struct, sys
import numpy as np
import torch

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(os.path.dirname(BASE_DIR))
FENG_DIR   = os.path.join(ROOT_DIR, "data", "INTERRATER_FENG")
PC_ROOT    = os.path.join(ROOT_DIR, "data", "pointcloud")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
OUT_DIR    = os.path.join(ROOT_DIR, "results", "feng_crop_vs_uncrop")

for p in [ROOT_DIR, MODELS_DIR,
          os.path.join(ROOT_DIR, "scripts", "utils"),
          os.path.join(ROOT_DIR, "scripts", "training")]:
    if p not in sys.path:
        sys.path.insert(0, p)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ── Constants (must match training) ──────────────────────────────────────────
MAX_POINTS = 16384
LANDMARK_NAMES = [
    "glabella", "nasion", "rhinion", "nasal_tip", "subnasale",
    "alare_r", "alare_l", "zygion_r", "zygion_l",
]
N_LM = 9

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── STL reader ────────────────────────────────────────────────────────────────
def _is_binary_stl(path):
    with open(path, "rb") as f:
        return not f.read(80).lstrip().startswith(b"solid")

def read_stl(path):
    if _is_binary_stl(path):
        verts = []
        with open(path, "rb") as f:
            f.read(80)
            n = struct.unpack("<I", f.read(4))[0]
            for _ in range(n):
                f.read(12)
                for _ in range(3):
                    verts.append(struct.unpack("<fff", f.read(12)))
                f.read(2)
        return np.unique(np.array(verts, dtype=np.float32), axis=0)
    verts = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            t = line.strip().split()
            if len(t) == 4 and t[0] == "vertex":
                verts.append((float(t[1]), float(t[2]), float(t[3])))
    return np.unique(np.array(verts, dtype=np.float32), axis=0)

# ── ID helpers ────────────────────────────────────────────────────────────────
def feng_to_short(fid):
    return fid[0] + str(int(fid[1:])).zfill(3)   # F0001 -> F001

def find_training_folder(short_id, prefer_no_ha=True):
    candidates = [d for d in os.listdir(PC_ROOT) if d.startswith(short_id + "_")]
    if not candidates:
        return None
    no_ha = [d for d in candidates if "_HA" not in d]
    return os.path.join(PC_ROOT, (no_ha or candidates)[0])

# ── Sampling helpers ──────────────────────────────────────────────────────────
def fps_numpy(pts, n, seed=0):
    rng = np.random.RandomState(seed)
    N = len(pts)
    if N <= n:
        extra = rng.choice(N, n - N, replace=True)
        return np.concatenate([pts, pts[extra]], axis=0)
    selected = [rng.randint(N)]
    dist = np.full(N, np.inf)
    for _ in range(n - 1):
        d = np.sum((pts - pts[selected[-1]]) ** 2, axis=1)
        dist = np.minimum(dist, d)
        selected.append(int(np.argmax(dist)))
    return pts[np.array(selected)]

def sample_mesh_uniform(pts, tris, n, seed=0):
    rng = np.random.RandomState(seed)
    v0 = pts[tris[:, 0]]; v1 = pts[tris[:, 1]]; v2 = pts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = areas.sum()
    if total == 0:
        return fps_numpy(pts, n, seed)
    probs = areas / total
    tidx  = rng.choice(len(tris), size=n, p=probs)
    r1 = rng.rand(n, 1); r2 = rng.rand(n, 1)
    sq = np.sqrt(r1)
    return (((1 - sq) * v0[tidx]) + (sq * (1 - r2) * v1[tidx]) + (sq * r2 * v2[tidx])).astype(np.float32)

# ── Normalisation (identical to load_data) ────────────────────────────────────
def normalise(pts):
    """centroid + std normalisation. Returns (pts_norm, centroid, scale)."""
    centroid = pts.mean(0)
    pc_c     = pts - centroid
    scale    = float(np.std(pc_c))
    if scale < 1e-6:
        scale = 1.0
    return (pc_c / scale).astype(np.float32), centroid, scale

# ── Prepare input tensor from a normalised cloud ──────────────────────────────
def make_input(pc_norm, tris=None, seed=0):
    """Sample MAX_POINTS, return (3, MAX_POINTS) float32 ready for the model."""
    samp_seed = seed
    if tris is not None and len(tris) > 0:
        pc_fps = sample_mesh_uniform(pc_norm, tris, MAX_POINTS, seed=samp_seed)
    else:
        pc_fps = fps_numpy(pc_norm, MAX_POINTS, seed=samp_seed)
    return pc_fps.T.astype(np.float32)   # (3, MAX_POINTS)

# ── Model loading ─────────────────────────────────────────────────────────────
def _force_legacy_imports():
    OPS_KEY = "pointnet2_ops.pointnet2_modules"
    CACHED  = ["train_heatmap_joint_flip_v3",
                "train_heatmap_joint_flip_v5_cascade_soft_roi",
                "train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold"]
    saved = {k: sys.modules.pop(k) for k in [OPS_KEY] + CACHED if k in sys.modules}

    class _Blocked:
        def __getattr__(self, name):
            raise ImportError("blocked")
    sys.modules[OPS_KEY] = _Blocked()  # type: ignore

    def restore():
        sys.modules.pop(OPS_KEY, None)
        sys.modules.update(saved)
    return restore

def load_model(model_path):
    restore = _force_legacy_imports()
    try:
        import train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold as trainer
        import train_heatmap_joint_flip_v3 as base

        init_radii = [float(trainer.RADIUS_MIN_BY_LM.get(lm, trainer.RADIUS_MIN_DEFAULT))
                      for lm in trainer.LANDMARK_NAMES]
        model = trainer.UnifiedCoarseFineNet(
            radii=init_radii,
            sigma=0.04,
            patch_points=trainer.PATCH_POINTS_DEFAULT,
            s2_dropout=base.DROPOUT_S2,
            cond_dim=trainer.COND_DIM,
            cond_dropout=trainer.COND_DROPOUT,
            use_conditioning=True,
        ).to(device)

        ckpt   = torch.load(model_path, map_location=device, weights_only=False)
        miss, unex = model.load_state_dict(ckpt["model"], strict=False)
        status = "all keys matched" if not miss and not unex else f"missing={len(miss)} unexpected={len(unex)}"
        print(f"  [model] {status}  ({os.path.basename(model_path)})")
        model.eval()
        _ref = model
    finally:
        restore()
    return _ref

# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer(model, x_3N):
    """x_3N: (3, MAX_POINTS) float32 → coarse (9,3), refined (9,3) in norm space."""
    x = torch.from_numpy(x_3N[np.newaxis]).float().to(device)
    out = model(x, gt_centers=None, mix_prob=0.0, jitter_std=0.0,
                detach_coarse_for_crop=False, detach_stage1_feat_for_s2=False)
    coarse  = out["coarse"].squeeze(0).cpu().numpy().reshape(N_LM, 3)
    refined = out["refined"].squeeze(0).cpu().numpy().reshape(N_LM, 3)
    return coarse, refined

def snap(pred_norm, full_norm):
    snapped = np.empty_like(pred_norm)
    for i, p in enumerate(pred_norm):
        dists = np.sum((full_norm - p) ** 2, axis=1)
        snapped[i] = full_norm[np.argmin(dists)]
    return snapped

# ── Subject selection ─────────────────────────────────────────────────────────
def select_subjects():
    """Return list of (feng_id, short_id, in_test_split) for 10 subjects."""
    # Reproduce seed=42 test split
    all_names = sorted([d for d in os.listdir(PC_ROOT)
                        if os.path.isdir(os.path.join(PC_ROOT, d))])
    n_total = len(all_names)
    rng42   = np.random.RandomState(42)
    n_test  = max(1, int(n_total * 0.20))
    test_idx = rng42.choice(n_total, n_test, replace=False)
    test_short_ids = set(all_names[i].split("_")[0] for i in test_idx)

    # Map FENG IDs
    all_feng = sorted(
        f.replace("_NE00WH_RAW___3Q_object.stl", "")
        for f in os.listdir(FENG_DIR)
        if f.endswith("_NE00WH_RAW___3Q_object.stl")
    )

    test_feng  = [(f, feng_to_short(f), True)  for f in all_feng if feng_to_short(f) in test_short_ids]
    train_feng = [(f, feng_to_short(f), False) for f in all_feng if feng_to_short(f) not in test_short_ids]

    print(f"  FENG subjects in test split : {[f for f,_,_ in test_feng]}")
    print(f"  FENG subjects in train split: {[f for f,_,_ in train_feng]}")

    selected = list(test_feng)
    n_fill   = 10 - len(selected)
    if n_fill > 0:
        rng_fill = np.random.RandomState(7)
        fill_idx = rng_fill.choice(len(train_feng), min(n_fill, len(train_feng)), replace=False)
        selected += [train_feng[i] for i in sorted(fill_idx)]

    return selected[:10]

# ── Per-subject evaluation ────────────────────────────────────────────────────
def eval_subject(feng_id, short_id, in_test, model, margin_mm=20.0):
    stl_path    = os.path.join(FENG_DIR, f"{feng_id}_NE00WH_RAW___3Q_object.stl")
    train_folder = find_training_folder(short_id)

    if not train_folder:
        print(f"  [skip] no training folder for {short_id}"); return None
    if not os.path.exists(stl_path):
        print(f"  [skip] STL not found for {feng_id}");       return None

    pc_npy  = np.load(os.path.join(train_folder, "pointcloud_full.npy")).astype(np.float32)
    lm_all  = np.load(os.path.join(train_folder, "nose_landmarks.npy")).astype(np.float32)
    gt_lm   = lm_all[-9:]                    # GT in original mm coords
    tri_path = os.path.join(train_folder, "triangles.npy")
    tris_npy = np.load(tri_path) if os.path.exists(tri_path) else None
    seed     = abs(hash(short_id)) % 10000

    # ── (A) Cropped NPY — identical to training pipeline ──────────────────────
    pc_norm_A, cA, sA = normalise(pc_npy)
    x_A  = make_input(pc_norm_A, tris_npy, seed=seed)
    coarse_A, refined_A = infer(model, x_A)
    snap_A = snap(refined_A, pc_norm_A)
    # denorm
    snap_mm_A  = snap_A  * sA + cA
    coarse_mm_A = coarse_A * sA + cA

    # ── (B) Uncropped STL → bbox crop → normalise ─────────────────────────────
    pts_stl = read_stl(stl_path)
    lo = pc_npy.min(0) - margin_mm
    hi = pc_npy.max(0) + margin_mm
    pts_crop = pts_stl[np.all((pts_stl >= lo) & (pts_stl <= hi), axis=1)]
    if len(pts_crop) < 100:
        print(f"  [warn] STL crop too sparse ({len(pts_crop)} pts) for {feng_id} — skipping B")
        pts_crop = pts_stl   # use full as fallback

    pc_norm_B, cB, sB = normalise(pts_crop)
    x_B  = make_input(pc_norm_B, tris=None, seed=seed)
    coarse_B, refined_B = infer(model, x_B)
    snap_B = snap(refined_B, pc_norm_B)
    snap_mm_B  = snap_B  * sB + cB
    coarse_mm_B = coarse_B * sB + cB

    # ── Errors ────────────────────────────────────────────────────────────────
    err_coarse_A  = np.linalg.norm(coarse_mm_A  - gt_lm, axis=1)  # (9,)
    err_snap_A    = np.linalg.norm(snap_mm_A    - gt_lm, axis=1)
    err_coarse_B  = np.linalg.norm(coarse_mm_B  - gt_lm, axis=1)
    err_snap_B    = np.linalg.norm(snap_mm_B    - gt_lm, axis=1)

    split_label = "TEST" if in_test else "train"
    print(f"  {feng_id} ({split_label})  "
          f"snap_A={err_snap_A.mean():.2f}mm  snap_B={err_snap_B.mean():.2f}mm  "
          f"STL_pts={len(pts_stl):,}  crop_pts={len(pts_crop):,}")

    return {
        "feng_id":      feng_id,
        "short_id":     short_id,
        "in_test_split": in_test,
        "split_label":  split_label,
        "stl_vertices": int(len(pts_stl)),
        "crop_vertices": int(len(pts_crop)),
        "per_landmark": {
            lm: {
                "gt_mm":          gt_lm[i].tolist(),
                "snap_A_mm":      snap_mm_A[i].tolist(),
                "snap_B_mm":      snap_mm_B[i].tolist(),
                "coarse_A_mm":    coarse_mm_A[i].tolist(),
                "coarse_B_mm":    coarse_mm_B[i].tolist(),
                "err_coarse_A":   float(err_coarse_A[i]),
                "err_snap_A":     float(err_snap_A[i]),
                "err_coarse_B":   float(err_coarse_B[i]),
                "err_snap_B":     float(err_snap_B[i]),
            }
            for i, lm in enumerate(LANDMARK_NAMES)
        },
        "mean_err_coarse_A": float(err_coarse_A.mean()),
        "mean_err_snap_A":   float(err_snap_A.mean()),
        "mean_err_coarse_B": float(err_coarse_B.mean()),
        "mean_err_snap_B":   float(err_snap_B.mean()),
    }

# ── Print summary tables ──────────────────────────────────────────────────────
def print_results(results):
    SEP = "=" * 78

    # ── Per-subject table ──
    print("\n" + SEP)
    print("  PER-SUBJECT MEAN ERROR (mm)  |  snap-to-surface")
    print(SEP)
    print(f"  {'Subject':<10}  {'Split':<6}  {'A:CroppedNPY':>14}  {'B:UncropSTL':>13}  {'Delta(B-A)':>11}")
    print("  " + "-" * 60)
    for r in results:
        delta = r["mean_err_snap_B"] - r["mean_err_snap_A"]
        sign  = "+" if delta >= 0 else ""
        print(f"  {r['feng_id']:<10}  {r['split_label']:<6}  "
              f"{r['mean_err_snap_A']:>14.3f}  {r['mean_err_snap_B']:>13.3f}  "
              f"{sign}{delta:>10.3f}")

    # Averages
    avgA = np.mean([r["mean_err_snap_A"] for r in results])
    avgB = np.mean([r["mean_err_snap_B"] for r in results])
    print("  " + "-" * 60)
    print(f"  {'MEAN (10 subj)':<10}  {'':6}  {avgA:>14.3f}  {avgB:>13.3f}  "
          f"{avgB-avgA:>+11.3f}")
    # Test-split only
    test_res = [r for r in results if r["in_test_split"]]
    if test_res:
        tA = np.mean([r["mean_err_snap_A"] for r in test_res])
        tB = np.mean([r["mean_err_snap_B"] for r in test_res])
        print(f"  {'MEAN (TEST)':<10}  {'':6}  {tA:>14.3f}  {tB:>13.3f}  "
              f"{tB-tA:>+11.3f}")

    # ── Per-landmark table ──
    print("\n" + SEP)
    print("  PER-LANDMARK MEAN ERROR (mm) — averaged over all 10 subjects")
    print(SEP)
    print(f"  {'Landmark':<12}  {'A:CroppedNPY':>14}  {'B:UncropSTL':>13}  {'Delta(B-A)':>11}")
    print("  " + "-" * 55)
    for li, lm in enumerate(LANDMARK_NAMES):
        errs_A = [r["per_landmark"][lm]["err_snap_A"] for r in results]
        errs_B = [r["per_landmark"][lm]["err_snap_B"] for r in results]
        mA = np.mean(errs_A); mB = np.mean(errs_B)
        sign = "+" if mB >= mA else ""
        print(f"  {lm:<12}  {mA:>14.3f}  {mB:>13.3f}  {sign}{mB-mA:>10.3f}")
    print("  " + "-" * 55)
    print(f"  {'OVERALL':<12}  {avgA:>14.3f}  {avgB:>13.3f}  {avgB-avgA:>+11.3f}")

    # ── Coarse vs snap comparison ──
    print("\n" + SEP)
    print("  COARSE vs SNAP-TO-SURFACE ERROR (mm) — all 10 subjects")
    print(SEP)
    print(f"  {'':12}  {'coarse_A':>10}  {'snap_A':>8}  {'coarse_B':>10}  {'snap_B':>8}")
    print("  " + "-" * 55)
    for li, lm in enumerate(LANDMARK_NAMES):
        cA_ = np.mean([r["per_landmark"][lm]["err_coarse_A"] for r in results])
        sA_ = np.mean([r["per_landmark"][lm]["err_snap_A"]   for r in results])
        cB_ = np.mean([r["per_landmark"][lm]["err_coarse_B"] for r in results])
        sB_ = np.mean([r["per_landmark"][lm]["err_snap_B"]   for r in results])
        print(f"  {lm:<12}  {cA_:>10.3f}  {sA_:>8.3f}  {cB_:>10.3f}  {sB_:>8.3f}")
    print("  " + "-" * 55)
    all_cA = np.mean([r["mean_err_coarse_A"] for r in results])
    all_cB = np.mean([r["mean_err_coarse_B"] for r in results])
    print(f"  {'OVERALL':<12}  {all_cA:>10.3f}  {avgA:>8.3f}  {all_cB:>10.3f}  {avgB:>8.3f}")
    print(SEP + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",
                    default=os.path.join(MODELS_DIR,
                        "joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth"))
    ap.add_argument("--margin-mm", type=float, default=20.0,
                    help="BBox margin around training cloud used for STL crop.")
    args = ap.parse_args()

    print("=" * 78)
    print("  CROP vs UNCROP EVALUATION — INTERRATER_FENG  (device=%s)" % device)
    print("=" * 78)

    subjects = select_subjects()
    print(f"\nSelected 10 subjects:")
    for fid, sid, in_test in subjects:
        flag = "[TEST]" if in_test else "[train]"
        print(f"  {flag}  {fid} ({sid})")

    if not os.path.exists(args.model):
        print(f"\n[ERROR] model not found: {args.model}"); sys.exit(1)

    print(f"\nLoading model...")
    model = load_model(args.model)

    print(f"\nRunning inference (margin={args.margin_mm} mm)...")
    results = []
    for fid, sid, in_test in subjects:
        r = eval_subject(fid, sid, in_test, model, margin_mm=args.margin_mm)
        if r:
            results.append(r)

    if not results:
        print("[ERROR] No results."); sys.exit(1)

    print_results(results)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "crop_vs_uncrop_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
