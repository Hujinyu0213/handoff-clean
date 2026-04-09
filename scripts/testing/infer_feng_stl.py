"""
Inference on data/INTERRATER_FENG  STL files using the best PT+Patch Floor model.

CONTEXT
-------
- Training data:   data/pointcloud/<ID>_NE00WH_F3D_THIBAULT/pointcloud_full.npy
                   These are *cropped* face scans, stored in raw mm coordinates.
- INTERRATER_FENG: data/INTERRATER_FENG/<ID4>_NE00WH_RAW___3Q_object.stl
                   These are *uncropped full-head* scans in STL format.
                   ID mapping: F0001 → F001, M0003 → M003, etc. (same subjects).

PROBLEMS
--------
1. Format:    STL → need to extract vertex point cloud.
2. Uncropped: Full head; model was trained on face-only crops.
             Applying centroid+std normalisation to a full head puts the face
             in the wrong part of normalised space → terrible predictions.
3. Naming:    4-digit (F0001) vs 3-digit (F001) IDs.
4. No GT landmarks in INTERRATER_FENG → inference only (no error metric).
5. All 20 STL subjects already appear in training → these are *seen* patients.

SOLUTION
--------
Since every INTERRATER_FENG subject has a matching training pointcloud, we use
the training .npy bounding box (± margin_mm) to clip the STL vertices to the
face region.  The resulting crop is then normalised identically to training
(centroid subtraction + std-scale) before running the model.

If --no-match is set, a purely geometric heuristic is used instead (keeps
the front `crop_depth_mm` mm of the cloud along the dominant Z-front axis).

OUTPUT
------
results/feng_inference/<subject>/predicted_landmarks.csv  (x,y,z in mm)
results/feng_inference/summary.json
"""

import argparse, json, os, struct, sys, warnings
import numpy as np
import torch

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR  = os.path.dirname(os.path.dirname(BASE_DIR))
FENG_DIR  = os.path.join(ROOT_DIR, "data", "INTERRATER_FENG")
PC_ROOT   = os.path.join(ROOT_DIR, "data", "pointcloud")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
OUT_DIR   = os.path.join(ROOT_DIR, "results", "feng_inference")

for p in [ROOT_DIR, MODELS_DIR,
          os.path.join(ROOT_DIR, "scripts", "utils"),
          os.path.join(ROOT_DIR, "scripts", "training")]:
    if p not in sys.path:
        sys.path.insert(0, p)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Training constants (must match train_heatmap_joint_flip_v3.py) ────────────
MAX_POINTS = 16384
LANDMARK_NAMES = [
    "Glabella", "Nasion", "Rhinion",
    "Nasal Tip", "Subnasale",
    "Alare R", "Alare L",
    "Zygion R", "Zygion L",
]
N_LM = 9

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Helpers: STL reading ──────────────────────────────────────────────────────
def _is_binary_stl(path):
    """Heuristic: if file starts with 'solid' it is ASCII, else binary."""
    with open(path, "rb") as f:
        header = f.read(80)
    return not header.lstrip().startswith(b"solid")


def read_stl(path):
    """Return unique vertex array (N, 3) float32 from ASCII or binary STL."""
    if _is_binary_stl(path):
        return _read_stl_binary(path)
    return _read_stl_ascii(path)


def _read_stl_binary(path):
    verts = []
    with open(path, "rb") as f:
        f.read(80)                           # header
        n_tri = struct.unpack("<I", f.read(4))[0]
        for _ in range(n_tri):
            f.read(12)                       # normal vector
            for _ in range(3):
                x, y, z = struct.unpack("<fff", f.read(12))
                verts.append((x, y, z))
            f.read(2)                        # attribute byte count
    return np.unique(np.array(verts, dtype=np.float32), axis=0)


def _read_stl_ascii(path):
    verts = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            t = line.strip().split()
            if len(t) == 4 and t[0] == "vertex":
                verts.append((float(t[1]), float(t[2]), float(t[3])))
    return np.unique(np.array(verts, dtype=np.float32), axis=0)


# ── Helpers: ID mapping ───────────────────────────────────────────────────────
def feng_id_to_training_id(feng_id: str) -> str:
    """F0001 → F001,  M0003 → M003 (4-digit zero-padded → 3-digit)."""
    letter = feng_id[0]                          # F or M
    number = int(feng_id[1:])                    # 0001 → 1
    return f"{letter}{number:03d}"               # F001


def find_training_folder(short_id: str):
    """Return full folder path like …/F001_NE00WH_F3D_THIBAULT or None."""
    for d in os.listdir(PC_ROOT):
        if d.startswith(short_id + "_"):
            # some subjects have _HA variant; prefer the non-HA one
            if "_HA" not in d:
                return os.path.join(PC_ROOT, d)
    # fallback: return any match (e.g. _HA variant)
    for d in os.listdir(PC_ROOT):
        if d.startswith(short_id + "_"):
            return os.path.join(PC_ROOT, d)
    return None


# ── Helpers: face cropping ────────────────────────────────────────────────────
def crop_by_bbox(pts, ref_pts, margin_mm=15.0):
    """
    Keep only STL points within the bounding box of ref_pts ± margin_mm.
    ref_pts is the training pointcloud (already cropped to face).
    """
    lo = ref_pts.min(0) - margin_mm
    hi = ref_pts.max(0) + margin_mm
    mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    return pts[mask]


def crop_by_z_heuristic(pts, crop_depth_mm=130.0):
    """
    Fallback geometric crop: keep the front `crop_depth_mm` mm of the cloud
    along the axis of maximum Z-range (simple orthographic front-crop).
    Works when no matching training cloud is available.
    """
    # Use PCA to find the front-facing axis
    centroid = pts.mean(0)
    pc_c = pts - centroid
    cov = np.cov(pc_c.T)
    _, vecs = np.linalg.eigh(cov)            # eigenvecs sorted ascending
    front_axis = vecs[:, 0]                  # smallest variance = depth axis
    # Ensure the axis points towards the most protruding direction
    proj = pc_c @ front_axis
    front_axis_sign = 1.0 if proj.max() > abs(proj.min()) else -1.0
    proj_signed = proj * front_axis_sign
    threshold = proj_signed.max() - crop_depth_mm
    return pts[proj_signed >= threshold]


# ── Helpers: FPS (point sampling) ─────────────────────────────────────────────
def fps_numpy(pts, n, seed=0):
    """Pure-numpy farthest-point sampling."""
    rng = np.random.RandomState(seed)
    N = len(pts)
    if N <= n:
        idx = np.concatenate([np.arange(N),
                              rng.choice(N, n - N, replace=True)])
        return pts[idx]
    selected = [rng.randint(N)]
    dist = np.full(N, np.inf)
    for _ in range(n - 1):
        d = np.sum((pts - pts[selected[-1]]) ** 2, axis=1)
        dist = np.minimum(dist, d)
        selected.append(int(np.argmax(dist)))
    return pts[np.array(selected)]


def sample_uniform_from_surface(pts, tris, n, seed=0):
    """Uniformly sample n points from triangle surface (area-weighted)."""
    rng = np.random.RandomState(seed)
    v0 = pts[tris[:, 0]]; v1 = pts[tris[:, 1]]; v2 = pts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total = areas.sum()
    if total == 0:
        return fps_numpy(pts, n, seed=seed)
    probs = areas / total
    tidx = rng.choice(len(tris), size=n, p=probs)
    r1 = rng.rand(n, 1); r2 = rng.rand(n, 1)
    sq = np.sqrt(r1)
    w0 = 1 - sq; w1 = sq * (1 - r2); w2 = sq * r2
    return (w0 * v0[tidx] + w1 * v1[tidx] + w2 * v2[tidx]).astype(np.float32)


# ── Model loading ─────────────────────────────────────────────────────────────
def _force_legacy_imports():
    """
    The checkpoint was saved when pointnet2_ops was NOT available, so the SA
    layers used _LegacySAMsg (Conv1d).  If pointnet2_ops is now installed, the
    current import path uses PointnetSAModuleMSG (Conv2d) → incompatible weights.

    We temporarily hide pointnet2_ops.pointnet2_modules from sys.modules before
    importing the training modules, so the legacy fallback is activated.
    Returns a cleanup function that restores sys.modules.
    """
    OPS_KEY = "pointnet2_ops.pointnet2_modules"
    # modules that may have cached the wrong SA class
    CACHED_KEYS = [
        "train_heatmap_joint_flip_v3",
        "train_heatmap_joint_flip_v5_cascade_soft_roi",
        "train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold",
    ]

    saved = {}
    for k in [OPS_KEY] + CACHED_KEYS:
        if k in sys.modules:
            saved[k] = sys.modules.pop(k)

    # Insert a sentinel that raises ImportError for pointnet2_ops.pointnet2_modules
    class _BlockedModule:
        def __getattr__(self, name):
            raise ImportError("blocked for legacy SA path")

    sys.modules[OPS_KEY] = _BlockedModule()  # type: ignore

    def _restore():
        sys.modules.pop(OPS_KEY, None)
        for k, v in saved.items():
            sys.modules[k] = v

    return _restore


def load_model(model_path):
    """Load the UnifiedCoarseFineNet checkpoint and return model in eval mode."""
    restore = _force_legacy_imports()
    try:
        import train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold as trainer
        import train_heatmap_joint_flip_v3 as base

        RADIUS_MIN_BY_LM = trainer.RADIUS_MIN_BY_LM
        RADIUS_MIN_DEFAULT = trainer.RADIUS_MIN_DEFAULT
        init_radii = [float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT))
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

        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            print(f"  [warn] missing keys ({len(missing)}): {missing[:3]} …")
        if unexpected:
            print(f"  [warn] unexpected keys ({len(unexpected)}): {unexpected[:3]} …")
        if not missing and not unexpected:
            print(f"  [model] all keys matched — loaded {os.path.basename(model_path)}")
        else:
            print(f"  [model] partial load of {os.path.basename(model_path)} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")
        model.eval()

        # Keep a reference so the legacy-compiled modules stay alive after restore
        _model_ref = model
    finally:
        restore()

    return _model_ref


@torch.no_grad()
def run_inference(model, pc_norm):
    """
    pc_norm : (N, 3) float32  — normalised face cloud
    Returns  : coarse (9,3) and refined (9,3) in normalised coords
    """
    x = torch.from_numpy(pc_norm.T[np.newaxis]).float().to(device)  # (1, 3, N)
    out = model(x, gt_centers=None, mix_prob=0.0, jitter_std=0.0,
                detach_coarse_for_crop=False,
                detach_stage1_feat_for_s2=False)
    coarse  = out["coarse"].squeeze(0).cpu().numpy().reshape(N_LM, 3)
    refined = out["refined"].squeeze(0).cpu().numpy().reshape(N_LM, 3)
    return coarse, refined


def snap_to_surface(pred_norm, full_norm):
    """Snap each predicted point to nearest point in full_norm."""
    snapped = np.empty_like(pred_norm)
    for i, p in enumerate(pred_norm):
        dists = np.sum((full_norm - p) ** 2, axis=1)
        snapped[i] = full_norm[np.argmin(dists)]
    return snapped


# ── Main processing ───────────────────────────────────────────────────────────
def process_subject(feng_id, args, model):
    """
    Returns dict of results or None on failure.
    """
    short_id = feng_id_to_training_id(feng_id)
    stl_path = os.path.join(FENG_DIR, f"{feng_id}_NE00WH_RAW___3Q_object.stl")
    train_folder = find_training_folder(short_id)

    print(f"\n[{feng_id} → {short_id}]")
    if not os.path.exists(stl_path):
        print(f"  STL not found: {stl_path}"); return None

    # 1. Load STL vertices
    pts_full = read_stl(stl_path)
    print(f"  STL vertices: {len(pts_full):,}  "
          f"X=[{pts_full[:,0].min():.1f},{pts_full[:,0].max():.1f}]  "
          f"Z=[{pts_full[:,2].min():.1f},{pts_full[:,2].max():.1f}]")

    # 2. Face crop
    if train_folder and not args.no_match:
        pc_npy_path = os.path.join(train_folder, "pointcloud_full.npy")
        ref_pts = np.load(pc_npy_path).astype(np.float32)
        pts_crop = crop_by_bbox(pts_full, ref_pts, margin_mm=args.margin_mm)
        crop_method = "bbox_from_training_npy"
    else:
        pts_crop = crop_by_z_heuristic(pts_full, crop_depth_mm=args.crop_depth_mm)
        crop_method = "z_heuristic"

    if len(pts_crop) < 100:
        print(f"  WARNING: crop left only {len(pts_crop)} points — skipping")
        return None
    print(f"  After crop ({crop_method}): {len(pts_crop):,} points")

    # 3. Normalise (centroid + std) — identical to load_data() in training
    centroid = pts_crop.mean(0)
    pc_c     = pts_crop - centroid
    scale    = float(np.std(pc_c))
    if scale < 1e-6: scale = 1.0
    pc_norm  = (pc_c / scale).astype(np.float32)

    # 4. Sample MAX_POINTS from normalized cloud (uniform FPS)
    samp_seed = abs(hash(feng_id)) % 10000
    # use triangle mesh from the STL if available (we already have faces from STL)
    # For binary STLs we can reconstruct triangle indices
    # But for simplicity, fall back to point-only FPS from the crop
    if len(pc_norm) >= MAX_POINTS:
        pc_fps = fps_numpy(pc_norm, MAX_POINTS, seed=samp_seed)
    else:
        # upsample by repeating
        rng = np.random.RandomState(samp_seed)
        extra = rng.choice(len(pc_norm), MAX_POINTS - len(pc_norm), replace=True)
        pc_fps = np.concatenate([pc_norm, pc_norm[extra]], axis=0)
    pc_fps = pc_fps.astype(np.float32)

    # 5. Inference
    coarse_norm, refined_norm = run_inference(model, pc_fps)

    # 6. Snap refined to nearest point in the FULL normalised crop cloud
    snapped_norm = snap_to_surface(refined_norm, pc_norm)

    # 7. Denormalise → mm
    def denorm(pts_n): return pts_n * scale + centroid

    coarse_mm  = denorm(coarse_norm)
    refined_mm = denorm(refined_norm)
    snapped_mm = denorm(snapped_norm)

    # 8. Save per-subject CSV
    subj_out = os.path.join(OUT_DIR, feng_id)
    os.makedirs(subj_out, exist_ok=True)
    rows = ["landmark,coarse_x,coarse_y,coarse_z,refined_x,refined_y,refined_z,"
            "snap_x,snap_y,snap_z"]
    for i, name in enumerate(LANDMARK_NAMES):
        c = coarse_mm[i];  r = refined_mm[i];  s = snapped_mm[i]
        rows.append(f"{name},{c[0]:.3f},{c[1]:.3f},{c[2]:.3f},"
                    f"{r[0]:.3f},{r[1]:.3f},{r[2]:.3f},"
                    f"{s[0]:.3f},{s[1]:.3f},{s[2]:.3f}")
    csv_path = os.path.join(subj_out, "predicted_landmarks.csv")
    with open(csv_path, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"  Saved: {csv_path}")

    return {
        "feng_id": feng_id,
        "training_id": short_id,
        "stl_vertices": int(len(pts_full)),
        "crop_vertices": int(len(pts_crop)),
        "crop_method": crop_method,
        "scale_mm": float(scale),
        "centroid_mm": centroid.tolist(),
        "landmarks_mm": {
            name: {
                "coarse":  coarse_mm[i].tolist(),
                "refined": refined_mm[i].tolist(),
                "snap":    snapped_mm[i].tolist(),
            }
            for i, name in enumerate(LANDMARK_NAMES)
        }
    }


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Run PT+Patch Floor inference on INTERRATER_FENG STL files."
    )
    ap.add_argument(
        "--model",
        default=os.path.join(MODELS_DIR,
                             "joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth"),
        help="Path to model checkpoint (.pth).",
    )
    ap.add_argument(
        "--no-match",
        action="store_true",
        help="Ignore matching training pointcloud; use Z-heuristic crop instead.",
    )
    ap.add_argument(
        "--margin-mm",
        type=float, default=20.0,
        help="Bounding-box margin (mm) added around training crop when matching. "
             "Default 20 mm.",
    )
    ap.add_argument(
        "--crop-depth-mm",
        type=float, default=130.0,
        help="Face depth (mm) kept by Z-heuristic (--no-match mode). Default 130 mm.",
    )
    ap.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Process only these FENG IDs (e.g. F0001 M0003). Default: all.",
    )
    args = ap.parse_args()

    # ── Collect FENG subjects
    all_feng = sorted(
        f.replace("_NE00WH_RAW___3Q_object.stl", "")
        for f in os.listdir(FENG_DIR)
        if f.endswith("_NE00WH_RAW___3Q_object.stl")
    )
    if args.subjects:
        all_feng = [s for s in all_feng if s in args.subjects]

    print("=" * 60)
    print(f"  INTERRATER_FENG Inference  (device={device})")
    print(f"  Model : {os.path.basename(args.model)}")
    print(f"  Crop  : {'z_heuristic' if args.no_match else 'bbox_from_training_npy'}")
    print(f"  N subs: {len(all_feng)}  {all_feng}")
    print("=" * 60)

    # ── Caveats
    print("""
IMPORTANT CAVEATS:
  1. All 20 INTERRATER_FENG subjects match training data → these patients
     were SEEN during training.  Results are not a fair out-of-sample test.
  2. STL files are UNCROPPED full-head scans; face cropping is applied here
     automatically (see --no-match / --margin-mm flags for alternatives).
  3. No ground-truth landmarks are available → only landmark positions are
     reported; no error metric is computed.
""")

    # ── Load model
    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)
    model = load_model(args.model)

    # ── Process
    os.makedirs(OUT_DIR, exist_ok=True)
    all_results = []
    failed = []
    for fid in all_feng:
        try:
            res = process_subject(fid, args, model)
            if res:
                all_results.append(res)
            else:
                failed.append(fid)
        except Exception as e:
            print(f"  ERROR: {fid}: {e}")
            import traceback; traceback.print_exc()
            failed.append(fid)

    # ── Summary JSON
    summary = {
        "model": os.path.basename(args.model),
        "crop_mode": "z_heuristic" if args.no_match else "bbox_from_training_npy",
        "n_processed": len(all_results),
        "n_failed": len(failed),
        "failed": failed,
        "subjects": all_results,
    }
    summary_path = os.path.join(OUT_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ── Print table
    print(f"\n{'='*60}")
    print(f"  Results saved to: {OUT_DIR}")
    print(f"  Processed: {len(all_results)} / {len(all_feng)}")
    if failed:
        print(f"  Failed:    {failed}")
    print(f"{'='*60}\n")
    print(f"  {'ID':<10}  {'Glabella(snap)':<20}  {'Nasal Tip(snap)'}")
    print("  " + "-" * 55)
    for r in all_results:
        g = r["landmarks_mm"]["Glabella"]["snap"]
        nt = r["landmarks_mm"]["Nasal Tip"]["snap"]
        print(f"  {r['feng_id']:<10}  ({g[0]:6.1f},{g[1]:6.1f},{g[2]:6.1f})"
              f"   ({nt[0]:6.1f},{nt[1]:6.1f},{nt[2]:6.1f})")
    print(f"\n  Full results: {summary_path}\n")


if __name__ == "__main__":
    main()
