"""
Phase-1 DiffusionNet improvement search.

Goal:
    Apply low-risk, high-reward improvements first, without editing the original
    DiffusionNet training script.

Search focus in this phase:
    1) DiffusionNet input features: xyz vs hks
    2) Spectral bandwidth: k_eig

Protocol:
    - Keep a fixed 80/20 holdout split
    - Run K-fold only on the 80% train split
    - Select the best candidate by mean validation soft-argmax error
    - Retrain on the full 80% train split
    - Evaluate once on the untouched 20% test split
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import KFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import train_heatmap_joint_flip_v3 as base
import train_heatmap_joint_hybrid_diffnet_floor_v1_kfold as diff_floor


device = diff_floor.device


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_int_list(text: str) -> List[int]:
    vals = [v.strip() for v in str(text).split(",") if v.strip()]
    if not vals:
        raise ValueError("empty int list")
    return [int(v) for v in vals]


def _parse_str_list(text: str) -> List[str]:
    vals = [v.strip() for v in str(text).split(",") if v.strip()]
    if not vals:
        raise ValueError("empty str list")
    return vals


def init_radii() -> List[float]:
    return [
        float(diff_floor.RADIUS_MIN_BY_LM.get(lm, diff_floor.RADIUS_MIN_DEFAULT))
        for lm in diff_floor.LANDMARK_NAMES
    ]


def build_candidates(args) -> List[Dict]:
    features_list = _parse_str_list(args.search_input_features)
    k_eig_list = _parse_int_list(args.search_k_eig)

    candidates = []
    for input_features in features_list:
        if input_features not in {"xyz", "hks"}:
            raise ValueError(f"unsupported input feature: {input_features}")
        for k_eig in k_eig_list:
            candidates.append(
                {
                    "input_features": str(input_features),
                    "k_eig": int(k_eig),
                }
            )

    if len(candidates) > int(args.max_candidates):
        raise RuntimeError(
            f"candidate count {len(candidates)} exceeds --max-candidates={args.max_candidates}"
        )
    return candidates


def candidate_name(candidate: Dict) -> str:
    return f"feat{candidate['input_features']}_keig{candidate['k_eig']}"


def make_holdout_split(X, Y, scales, names, full_clouds, triangles, seed: int, test_ratio: float = 0.20):
    rng = np.random.RandomState(int(seed))
    n_total = len(X)
    n_test = max(1, int(round(n_total * float(test_ratio))))
    test_idx = np.sort(rng.choice(n_total, n_test, replace=False))
    train_idx = np.setdiff1d(np.arange(n_total), test_idx)
    return {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "names_tr": [names[i] for i in train_idx],
        "names_te": [names[i] for i in test_idx],
        "full_clouds_te": [full_clouds[i] for i in test_idx],
        "triangles_te": [triangles[i] for i in test_idx] if triangles else None,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
    }


def get_candidate_data(candidate: Dict, cache: Dict[Tuple[str, int], Dict], op_cache_dir: str):
    key = (candidate["input_features"], int(candidate["k_eig"]))
    if key in cache:
        return cache[key]

    X, Y, scales, names, full_clouds, triangles, diffnet_data = diff_floor.load_data_with_diffnet_ops(
        k_eig=int(candidate["k_eig"]),
        input_features=str(candidate["input_features"]),
        op_cache_dir=op_cache_dir,
    )
    cache[key] = {
        "X": X,
        "Y": Y,
        "scales": scales,
        "names": names,
        "full_clouds": full_clouds,
        "triangles": triangles,
        "diffnet_data": diffnet_data,
    }
    return cache[key]


def build_model(candidate: Dict, args, diffnet_runtime_device):
    c_in = 3 if candidate["input_features"] == "xyz" else 16
    model = diff_floor.UnifiedCoarseFineNet(
        radii=init_radii(),
        sigma=args.sigma,
        c_in=c_in,
        c_width=args.diffnet_c_width,
        n_block=args.diffnet_n_block,
        global_dim=args.diffnet_global_dim,
        patch_points=args.patch_points,
        s2_dropout=base.DROPOUT_S2,
        cond_dim=args.cond_dim,
        cond_dropout=args.cond_dropout,
        use_conditioning=(not args.disable_conditioning),
    ).to(device)
    model.stage1_runtime_device = diffnet_runtime_device
    model.stage1.to(diffnet_runtime_device)
    model.stage2.to(device)
    with torch.no_grad():
        model.radii.copy_(torch.tensor(init_radii(), dtype=model.radii.dtype, device=model.radii.device))
    return model


def select_epoch_from_info(info: Dict):
    if info is None:
        return None
    if info.get("best_epoch_by_val_softargmax") is not None:
        return int(info["best_epoch_by_val_softargmax"])
    if info.get("best_epoch_by_train_total") is not None:
        return int(info["best_epoch_by_train_total"])
    return None


def run_kfold_candidate(candidate: Dict, args, data: Dict, split: Dict, diffnet_runtime_device):
    print("\n" + "=" * 80)
    print(f"[Phase1 Search] {candidate_name(candidate)}")
    print("=" * 80)

    X = data["X"]
    Y = data["Y"]
    scales = data["scales"]
    diffnet_data = data["diffnet_data"]
    train_idx = split["train_idx"]

    kf = KFold(
        n_splits=int(args.kfold_splits),
        shuffle=True,
        random_state=int(args.kfold_random_state),
    )

    fold_records = []
    for fold, (tr_i, val_i) in enumerate(kf.split(train_idx), 1):
        tr_abs = train_idx[tr_i]
        val_abs = train_idx[val_i]
        set_seed(int(args.seed) + fold)
        model = build_model(candidate, args, diffnet_runtime_device)

        train_info = diff_floor.train_single_phase_curriculum(
            model,
            tr_abs,
            X,
            Y,
            diffnet_data,
            epochs=int(args.epochs_total),
            lr=float(args.lr),
            sigma=float(args.sigma),
            batch_size=int(args.batch_size),
            mix_prob_start=args.mix_prob_start,
            mix_prob_end=args.mix_prob_end,
            radius_scale_start=args.radius_scale_start,
            radius_scale_end=args.radius_scale_end,
            w_coarse_start=args.w_coarse_start,
            w_coarse_end=args.w_coarse,
            w_stage2_start=args.w_stage2_start,
            w_stage2_end=args.w_stage2,
            w_refined_start=args.w_refined_start,
            w_refined_end=args.w_refined,
            jitter_start=args.jitter_start,
            jitter_end=args.jitter_end,
            Xval=X,
            Yval=Y,
            Sval=scales,
            val_indices=val_abs,
            val_batch_size=8,
            val_every=args.val_every,
            log_every_epochs=args.log_every_epochs,
            log_every_batches=args.log_every_batches,
            log_first_batch=args.log_first_batch,
        )
        best_epoch = select_epoch_from_info(train_info)
        val_mm = float(diff_floor.val_softargmax_mm(model, X, Y, scales, val_abs, diffnet_data, batch_size=8))
        fold_records.append(
            {
                "fold": int(fold),
                "best_epoch": int(best_epoch) if best_epoch is not None else None,
                "val_softargmax_mean_mm": float(val_mm),
                "train_curriculum": train_info,
            }
        )
        print(f"  [Fold {fold}] best_epoch={best_epoch} val={val_mm:.3f}mm")

    val_vals = [r["val_softargmax_mean_mm"] for r in fold_records]
    epoch_vals = [r["best_epoch"] for r in fold_records if r["best_epoch"] is not None]
    selected_epochs = int(np.median(epoch_vals)) if epoch_vals else int(args.epochs_total)
    summary = {
        "candidate": candidate,
        "selected_epochs": int(selected_epochs),
        "kfold": {
            "val_softargmax_mean_mm": {
                "mean": float(np.mean(val_vals)),
                "std": float(np.std(val_vals)),
            }
        },
        "folds": fold_records,
    }
    print(
        f"[Candidate Result] mean_val={summary['kfold']['val_softargmax_mean_mm']['mean']:.3f}mm "
        f"std={summary['kfold']['val_softargmax_mean_mm']['std']:.3f}mm "
        f"selected_epochs={selected_epochs}"
    )
    return summary


def choose_best_candidate(results: List[Dict]) -> Dict:
    ranked = sorted(
        results,
        key=lambda r: (
            r["kfold"]["val_softargmax_mean_mm"]["mean"],
            r["kfold"]["val_softargmax_mean_mm"]["std"],
            r["selected_epochs"],
        ),
    )
    return ranked[0]


@torch.no_grad()
def compute_train_fit(model, X, Y, scales, train_idx, diffnet_data):
    _, refined = diff_floor.predict_unified(model, X, train_idx, diffnet_data, batch_size=8)
    errs = np.linalg.norm(refined - Y[train_idx], axis=2) * scales[train_idx, None]
    return base.percentile_stats(errs.reshape(-1).tolist())


def retrain_best_candidate(best_result: Dict, args, data: Dict, split: Dict, diffnet_runtime_device):
    candidate = dict(best_result["candidate"])
    selected_epochs = int(best_result["selected_epochs"])
    X = data["X"]
    Y = data["Y"]
    scales = data["scales"]
    diffnet_data = data["diffnet_data"]
    train_idx = split["train_idx"]
    test_idx = split["test_idx"]

    print("\n" + "#" * 80)
    print("[Phase1 Retrain] selected candidate")
    print(json.dumps({"candidate": candidate, "selected_epochs": selected_epochs}, indent=2))
    print("#" * 80)

    set_seed(int(args.seed))
    model = build_model(candidate, args, diffnet_runtime_device)
    train_info = diff_floor.train_single_phase_curriculum(
        model,
        train_idx,
        X,
        Y,
        diffnet_data,
        epochs=selected_epochs,
        lr=float(args.lr),
        sigma=float(args.sigma),
        batch_size=int(args.batch_size),
        mix_prob_start=args.mix_prob_start,
        mix_prob_end=args.mix_prob_end,
        radius_scale_start=args.radius_scale_start,
        radius_scale_end=args.radius_scale_end,
        w_coarse_start=args.w_coarse_start,
        w_coarse_end=args.w_coarse,
        w_stage2_start=args.w_stage2_start,
        w_stage2_end=args.w_stage2,
        w_refined_start=args.w_refined_start,
        w_refined_end=args.w_refined,
        jitter_start=args.jitter_start,
        jitter_end=args.jitter_end,
        val_every=args.val_every,
        log_every_epochs=args.log_every_epochs,
        log_every_batches=args.log_every_batches,
        log_first_batch=args.log_first_batch,
    )

    train_fit = compute_train_fit(model, X, Y, scales, train_idx, diffnet_data)
    test_results = diff_floor.evaluate_unified(
        model=model,
        Xte=X,
        Yte=Y,
        Ste=scales,
        full_clouds_te=split["full_clouds_te"],
        triangles_te=split["triangles_te"],
        test_indices=test_idx,
        diffnet_data=diffnet_data,
        tag=f"phase1_seed{args.seed}_{candidate_name(candidate)}",
    )
    return model, train_info, train_fit, test_results


def main():
    ap = argparse.ArgumentParser(description="Phase-1 DiffusionNet improvement search")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=diff_floor.BATCH_SIZE)
    ap.add_argument("--epochs-total", type=int, default=diff_floor.EPOCHS_TOTAL)
    ap.add_argument("--kfold-splits", type=int, default=5)
    ap.add_argument("--kfold-random-state", type=int, default=42)
    ap.add_argument("--max-candidates", type=int, default=12)
    ap.add_argument("--patch-points", type=int, default=diff_floor.PATCH_POINTS_DEFAULT)
    ap.add_argument("--sigma", type=float, default=base.SIGMA_DEFAULT)
    ap.add_argument("--lr", type=float, default=diff_floor.LR_TOTAL)

    ap.add_argument("--search-input-features", default="xyz,hks")
    ap.add_argument("--search-k-eig", default="64,80,96")

    ap.add_argument("--diffnet-c-width", type=int, default=diff_floor.DIFFNET_C_WIDTH)
    ap.add_argument("--diffnet-n-block", type=int, default=diff_floor.DIFFNET_N_BLOCK)
    ap.add_argument("--diffnet-global-dim", type=int, default=256)
    ap.add_argument("--diffnet-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    ap.add_argument("--mix-prob-start", type=float, default=0.7)
    ap.add_argument("--mix-prob-end", type=float, default=0.2)
    ap.add_argument("--radius-scale-start", type=float, default=1.2)
    ap.add_argument("--radius-scale-end", type=float, default=1.0)
    ap.add_argument("--jitter-start", type=float, default=0.08)
    ap.add_argument("--jitter-end", type=float, default=base.CENTER_JITTER)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--log-every-epochs", type=int, default=20)
    ap.add_argument("--log-every-batches", type=int, default=0)
    ap.add_argument("--log-first-batch", action="store_true")

    ap.add_argument("--w-coarse", type=float, default=diff_floor.W_COARSE)
    ap.add_argument("--w-stage2", type=float, default=diff_floor.W_STAGE2)
    ap.add_argument("--w-refined", type=float, default=diff_floor.W_REFINED)
    ap.add_argument("--w-coarse-start", type=float, default=1.0)
    ap.add_argument("--w-stage2-start", type=float, default=0.5)
    ap.add_argument("--w-refined-start", type=float, default=0.2)
    ap.add_argument("--cond-dim", type=int, default=diff_floor.COND_DIM)
    ap.add_argument("--cond-dropout", type=float, default=diff_floor.COND_DROPOUT)
    ap.add_argument("--disable-conditioning", action="store_true")

    args = ap.parse_args()

    diffnet_runtime_device = diff_floor.resolve_diffnet_device(args.diffnet_device)
    print(f"[Config] phase1 low-risk search, stage1={diffnet_runtime_device}, stage2={device}")

    candidates = build_candidates(args)
    print(f"[Config] candidates = {len(candidates)}")
    for i, cand in enumerate(candidates, 1):
        print(f"  [{i:02d}] {candidate_name(cand)}")

    base_X, base_Y, base_scales, base_names, base_full_clouds, base_triangles = base.load_data()
    split = make_holdout_split(
        base_X, base_Y, base_scales, base_names, base_full_clouds, base_triangles,
        seed=args.seed, test_ratio=0.20,
    )
    print(f"[Split] holdout 80/20 -> train={split['train_size']} test={split['test_size']} (seed={args.seed})")

    data_cache = {}
    search_results = []
    for idx, candidate in enumerate(candidates, 1):
        print(f"\n[Candidate {idx}/{len(candidates)}]")
        data = get_candidate_data(candidate, data_cache, diff_floor.OP_CACHE_DIR)
        search_results.append(run_kfold_candidate(candidate, args, data, split, diffnet_runtime_device))

    best_result = choose_best_candidate(search_results)
    print("\n" + "=" * 80)
    print("[Best Phase1 Candidate]")
    print(json.dumps(best_result["candidate"], indent=2))
    print(f"selected_epochs = {best_result['selected_epochs']}")
    print(
        f"mean_val = {best_result['kfold']['val_softargmax_mean_mm']['mean']:.3f}mm "
        f"± {best_result['kfold']['val_softargmax_mean_mm']['std']:.3f}"
    )
    print("=" * 80)

    best_data = get_candidate_data(best_result["candidate"], data_cache, diff_floor.OP_CACHE_DIR)
    final_model, final_train_info, train_fit, test_results = retrain_best_candidate(
        best_result, args, best_data, split, diffnet_runtime_device
    )

    os.makedirs(base.RESULTS_DIR, exist_ok=True)
    os.makedirs(base.MODELS_DIR, exist_ok=True)

    summary_path = os.path.join(
        base.RESULTS_DIR,
        f"joint_hybrid_diffnet_floor_phase1_search_seed{args.seed}.json",
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": int(args.seed),
                "holdout": {
                    "train_size": int(split["train_size"]),
                    "test_size": int(split["test_size"]),
                    "test_ratio": 0.20,
                },
                "phase": "low_risk_high_reward",
                "search_results": search_results,
                "best_candidate": best_result,
                "train_split_fit": train_fit,
                "holdout_test": test_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[save] phase1 summary -> {summary_path}")

    model_path = os.path.join(
        base.MODELS_DIR,
        f"joint_hybrid_diffnet_floor_phase1_seed{args.seed}.pth",
    )
    torch.save(
        {
            "model": final_model.state_dict(),
            "seed": int(args.seed),
            "phase": "low_risk_high_reward",
            "best_candidate": best_result["candidate"],
            "selected_epochs": int(best_result["selected_epochs"]),
            "train_curriculum": final_train_info,
            "summary_path": summary_path,
            "config": vars(args),
        },
        model_path,
    )
    print(f"[save] phase1 model -> {model_path}")


if __name__ == "__main__":
    main()