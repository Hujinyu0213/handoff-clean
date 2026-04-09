"""
K-fold strategy search + 80/20 holdout retraining for Hybrid PT+Patch landmark detection.

Step 1:
    First create a fixed 80/20 holdout split.
    Then use K-fold cross validation on the 80% training split to select the best training strategy.
    The search space can include:
        - learning rate
        - batch size
        - sigma
        - final loss weights
    For each candidate strategy, K-fold returns:
        - mean/std of best validation soft-argmax error across folds
        - selected epochs (median of per-fold best epochs)

Step 2:
    Retrain one final model on the full 80% training split using the selected strategy,
    then evaluate once on the untouched 20% test split.

This script intentionally does NOT edit or replace the original script:
    train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold.py
It reuses its model/training utilities by importing them.
"""
import argparse
import itertools
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch
from sklearn.model_selection import KFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import train_heatmap_joint_flip_v3 as base
import train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold as pt_floor

device = pt_floor.device


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_float_list(text: str) -> List[float]:
    vals = [v.strip() for v in str(text).split(",") if v.strip()]
    if not vals:
        raise ValueError("empty float list")
    return [float(v) for v in vals]


def _parse_int_list(text: str) -> List[int]:
    vals = [v.strip() for v in str(text).split(",") if v.strip()]
    if not vals:
        raise ValueError("empty int list")
    return [int(v) for v in vals]


def init_radii() -> List[float]:
    return [
        float(pt_floor.RADIUS_MIN_BY_LM.get(lm, pt_floor.RADIUS_MIN_DEFAULT))
        for lm in pt_floor.LANDMARK_NAMES
    ]


def build_candidates(args) -> List[Dict[str, float]]:
    lr_list = _parse_float_list(args.search_lr)
    bs_list = _parse_int_list(args.search_batch_size)
    sigma_list = _parse_float_list(args.search_sigma)
    wc_list = _parse_float_list(args.search_w_coarse)
    ws2_list = _parse_float_list(args.search_w_stage2)
    wr_list = _parse_float_list(args.search_w_refined)

    candidates = []
    for lr, batch_size, sigma, w_coarse, w_stage2, w_refined in itertools.product(
        lr_list, bs_list, sigma_list, wc_list, ws2_list, wr_list
    ):
        candidates.append(
            {
                "lr": float(lr),
                "batch_size": int(batch_size),
                "sigma": float(sigma),
                "w_coarse": float(w_coarse),
                "w_stage2": float(w_stage2),
                "w_refined": float(w_refined),
            }
        )

    if len(candidates) > int(args.max_candidates):
        raise RuntimeError(
            f"candidate count {len(candidates)} exceeds --max-candidates={args.max_candidates}"
        )
    return candidates


def candidate_name(candidate: Dict[str, float]) -> str:
    return (
        f"lr{candidate['lr']}_bs{candidate['batch_size']}_"
        f"sig{candidate['sigma']}_wc{candidate['w_coarse']}_"
        f"ws2{candidate['w_stage2']}_wr{candidate['w_refined']}"
    )


def select_epoch_from_info(info: Dict) -> int:
    if info is None:
        return None
    if info.get("best_epoch_by_val_softargmax") is not None:
        return int(info["best_epoch_by_val_softargmax"])
    if info.get("best_epoch_by_train_total") is not None:
        return int(info["best_epoch_by_train_total"])
    return None


def select_score_from_info(info: Dict, model, Xv, Yv, Sv) -> float:
    if info is not None and info.get("best_val_softargmax_mm") is not None:
        val = float(info["best_val_softargmax_mm"])
        if np.isfinite(val):
            return val
    return float(pt_floor.val_softargmax_mm(model, Xv, Yv, Sv, batch_size=8))


def build_model(candidate: Dict[str, float], args):
    model = pt_floor.UnifiedCoarseFineNet(
        radii=init_radii(),
        sigma=candidate["sigma"],
        patch_points=args.patch_points,
        s2_dropout=base.DROPOUT_S2,
        cond_dim=args.cond_dim,
        cond_dropout=args.cond_dropout,
        use_conditioning=(not args.disable_conditioning),
    ).to(device)
    with torch.no_grad():
        model.radii.copy_(
            torch.tensor(init_radii(), dtype=model.radii.dtype, device=model.radii.device)
        )
    return model


def run_kfold_strategy_search(candidate: Dict[str, float], args, X, Y, scales):
    print("\n" + "=" * 80)
    print(f"[Strategy Search] {candidate_name(candidate)}")
    print("=" * 80)

    kf = KFold(
        n_splits=int(args.kfold_splits),
        shuffle=True,
        random_state=int(args.kfold_random_state),
    )

    fold_records = []
    for fold, (tr_i, val_i) in enumerate(kf.split(X), 1):
        Xtr, Ytr = X[tr_i], Y[tr_i]
        Xva, Yva, Sva = X[val_i], Y[val_i], scales[val_i]

        set_seed(int(args.seed) + fold)
        model = build_model(candidate, args)
        loader = pt_floor.make_loader(
            Xtr,
            Ytr,
            batch_size=int(candidate["batch_size"]),
            shuffle=True,
        )

        train_info = pt_floor.train_single_phase_curriculum(
            model,
            loader,
            epochs=int(args.epochs_total),
            lr=float(candidate["lr"]),
            sigma=float(candidate["sigma"]),
            mix_prob_start=args.mix_prob_start,
            mix_prob_end=args.mix_prob_end,
            radius_scale_start=args.radius_scale_start,
            radius_scale_end=args.radius_scale_end,
            w_coarse_start=args.w_coarse_start,
            w_coarse_end=float(candidate["w_coarse"]),
            w_stage2_start=args.w_stage2_start,
            w_stage2_end=float(candidate["w_stage2"]),
            w_refined_start=args.w_refined_start,
            w_refined_end=float(candidate["w_refined"]),
            jitter_start=args.jitter_start,
            jitter_end=args.jitter_end,
            Xval=Xva,
            Yval=Yva,
            Sval=Sva,
            val_batch_size=8,
            val_every=1,
        )

        best_epoch = select_epoch_from_info(train_info)
        best_val_mm = select_score_from_info(train_info, model, Xva, Yva, Sva)
        final_val_mm = float(pt_floor.val_softargmax_mm(model, Xva, Yva, Sva, batch_size=8))
        fold_records.append(
            {
                "fold": int(fold),
                "best_epoch": int(best_epoch) if best_epoch is not None else None,
                "best_val_softargmax_mm": float(best_val_mm),
                "final_val_softargmax_mm": float(final_val_mm),
                "train_curriculum": train_info,
            }
        )
        print(
            f"  [Fold {fold}] best_epoch={best_epoch} "
            f"best_val={best_val_mm:.3f}mm final_val={final_val_mm:.3f}mm"
        )

    best_vals = [r["best_val_softargmax_mm"] for r in fold_records]
    final_vals = [r["final_val_softargmax_mm"] for r in fold_records]
    epoch_vals = [r["best_epoch"] for r in fold_records if r["best_epoch"] is not None]
    selected_epochs = int(np.median(epoch_vals)) if epoch_vals else int(args.epochs_total)

    summary = {
        "candidate": candidate,
        "selected_epochs": int(selected_epochs),
        "kfold": {
            "best_val_softargmax_mm": {
                "mean": float(np.mean(best_vals)),
                "std": float(np.std(best_vals)),
            },
            "final_val_softargmax_mm": {
                "mean": float(np.mean(final_vals)),
                "std": float(np.std(final_vals)),
            },
        },
        "folds": fold_records,
    }

    print(
        f"[Strategy Result] mean_best_val={summary['kfold']['best_val_softargmax_mm']['mean']:.3f}mm "
        f"std={summary['kfold']['best_val_softargmax_mm']['std']:.3f}mm "
        f"selected_epochs={selected_epochs}"
    )
    return summary


def choose_best_strategy(search_results: List[Dict]) -> Dict:
    ranked = sorted(
        search_results,
        key=lambda r: (
            r["kfold"]["best_val_softargmax_mm"]["mean"],
            r["kfold"]["best_val_softargmax_mm"]["std"],
            r["kfold"]["final_val_softargmax_mm"]["mean"],
            r["selected_epochs"],
        ),
    )
    return ranked[0]


@torch.no_grad()
def compute_full_data_fit(model, X, Y, scales):
    coarse, refined = pt_floor.predict_unified(model, X, batch_size=8)
    coarse_err = (np.linalg.norm(coarse - Y, axis=2) * scales[:, None]).reshape(-1)
    refined_err = (np.linalg.norm(refined - Y, axis=2) * scales[:, None]).reshape(-1)
    return {
        "coarse_mm": base.percentile_stats(coarse_err.tolist()),
        "soft_argmax_mm": base.percentile_stats(refined_err.tolist()),
    }


def retrain_on_train_split(best_strategy: Dict, args, X, Y, scales):
    candidate = dict(best_strategy["candidate"])
    selected_epochs = int(best_strategy["selected_epochs"])

    print("\n" + "#" * 80)
    print("[Train-Split Retrain] selected strategy")
    print(json.dumps({"candidate": candidate, "selected_epochs": selected_epochs}, indent=2))
    print("#" * 80)

    set_seed(int(args.seed))
    model = build_model(candidate, args)
    train_loader = pt_floor.make_loader(
        X,
        Y,
        batch_size=int(candidate["batch_size"]),
        shuffle=True,
    )

    train_info = pt_floor.train_single_phase_curriculum(
        model,
        train_loader,
        epochs=selected_epochs,
        lr=float(candidate["lr"]),
        sigma=float(candidate["sigma"]),
        mix_prob_start=args.mix_prob_start,
        mix_prob_end=args.mix_prob_end,
        radius_scale_start=args.radius_scale_start,
        radius_scale_end=args.radius_scale_end,
        w_coarse_start=args.w_coarse_start,
        w_coarse_end=float(candidate["w_coarse"]),
        w_stage2_start=args.w_stage2_start,
        w_stage2_end=float(candidate["w_stage2"]),
        w_refined_start=args.w_refined_start,
        w_refined_end=float(candidate["w_refined"]),
        jitter_start=args.jitter_start,
        jitter_end=args.jitter_end,
    )

    fit_metrics = compute_full_data_fit(model, X, Y, scales)
    return model, train_info, fit_metrics


def make_holdout_split(X, Y, scales, names, full_clouds, triangles, seed: int, test_ratio: float = 0.20):
    rng = np.random.RandomState(int(seed))
    n_total = len(X)
    n_test = max(1, int(round(n_total * float(test_ratio))))
    test_idx = np.sort(rng.choice(n_total, n_test, replace=False))
    train_idx = np.setdiff1d(np.arange(n_total), test_idx)

    split = {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "Xtr": X[train_idx],
        "Ytr": Y[train_idx],
        "Str": scales[train_idx],
        "Xte": X[test_idx],
        "Yte": Y[test_idx],
        "Ste": scales[test_idx],
        "names_tr": [names[i] for i in train_idx],
        "names_te": [names[i] for i in test_idx],
        "full_clouds_te": [full_clouds[i] for i in test_idx],
        "triangles_te": [triangles[i] for i in test_idx] if triangles else None,
    }
    return split


def main():
    ap = argparse.ArgumentParser(
        description="K-fold strategy search on train split + holdout test evaluation for PT+Patch hybrid landmark detection"
    )
    ap.add_argument("--backbone", default="pn2", choices=["pn2", "pt"], help="Stage1 backbone")
    ap.add_argument("--seed", type=int, default=42, help="training random seed")
    ap.add_argument("--patch-points", type=int, default=pt_floor.PATCH_POINTS_DEFAULT)
    ap.add_argument("--epochs-total", type=int, default=pt_floor.EPOCHS_TOTAL)
    ap.add_argument("--kfold-splits", type=int, default=5)
    ap.add_argument("--kfold-random-state", type=int, default=42)
    ap.add_argument("--max-candidates", type=int, default=48)

    ap.add_argument("--mix-prob-start", type=float, default=0.7)
    ap.add_argument("--mix-prob-end", type=float, default=0.2)
    ap.add_argument("--radius-scale-start", type=float, default=1.2)
    ap.add_argument("--radius-scale-end", type=float, default=1.0)
    ap.add_argument("--jitter-start", type=float, default=0.08)
    ap.add_argument("--jitter-end", type=float, default=base.CENTER_JITTER)

    ap.add_argument("--w-coarse-start", type=float, default=1.0)
    ap.add_argument("--w-stage2-start", type=float, default=0.5)
    ap.add_argument("--w-refined-start", type=float, default=0.2)
    ap.add_argument("--cond-dim", type=int, default=pt_floor.COND_DIM)
    ap.add_argument("--cond-dropout", type=float, default=pt_floor.COND_DROPOUT)
    ap.add_argument("--disable-conditioning", action="store_true")

    ap.add_argument("--search-lr", default=str(pt_floor.LR_TOTAL))
    ap.add_argument("--search-batch-size", default=str(pt_floor.BATCH_SIZE))
    ap.add_argument("--search-sigma", default=str(base.SIGMA_DEFAULT))
    ap.add_argument("--search-w-coarse", default=str(pt_floor.W_COARSE))
    ap.add_argument("--search-w-stage2", default=str(pt_floor.W_STAGE2))
    ap.add_argument("--search-w-refined", default=str(pt_floor.W_REFINED))

    args = ap.parse_args()

    base._S1_BACKBONE = args.backbone
    print(f"[Config] Stage1 backbone = {base._S1_BACKBONE}")
    print(
        f"[Config] conditioning = {not args.disable_conditioning} "
        f"(cond_dim={args.cond_dim}, cond_dropout={args.cond_dropout})"
    )

    candidates = build_candidates(args)
    print(f"[Config] strategy candidates = {len(candidates)}")
    for i, cand in enumerate(candidates, 1):
        print(f"  [{i:02d}] {candidate_name(cand)}")

    X, Y, scales, names, full_clouds, triangles = base.load_data()
    split = make_holdout_split(X, Y, scales, names, full_clouds, triangles, seed=args.seed, test_ratio=0.20)
    print(
        f"[Split] holdout 80/20 -> train={len(split['Xtr'])} test={len(split['Xte'])} "
        f"(seed={args.seed})"
    )

    search_results = []
    for idx, candidate in enumerate(candidates, 1):
        print(f"\n[Candidate {idx}/{len(candidates)}]")
        search_results.append(
            run_kfold_strategy_search(candidate, args, split["Xtr"], split["Ytr"], split["Str"])
        )

    best_strategy = choose_best_strategy(search_results)
    print("\n" + "=" * 80)
    print("[Best Strategy]")
    print(json.dumps(best_strategy["candidate"], indent=2))
    print(f"selected_epochs = {best_strategy['selected_epochs']}")
    print(
        f"mean_best_val = {best_strategy['kfold']['best_val_softargmax_mm']['mean']:.3f}mm "
        f"± {best_strategy['kfold']['best_val_softargmax_mm']['std']:.3f}"
    )
    print("=" * 80)

    os.makedirs(base.RESULTS_DIR, exist_ok=True)
    search_summary_path = os.path.join(
        base.RESULTS_DIR,
        f"joint_hybrid_pt_patch_floor_strategy_search_seed{args.seed}.json",
    )
    with open(search_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": int(args.seed),
                "holdout": {
                    "train_size": int(len(split["Xtr"])),
                    "test_size": int(len(split["Xte"])),
                    "test_ratio": 0.20,
                },
                "kfold_splits": int(args.kfold_splits),
                "search_results": search_results,
                "best_strategy": best_strategy,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[save] strategy search summary -> {search_summary_path}")

    final_model, final_train_info, fit_metrics = retrain_on_train_split(
        best_strategy, args, split["Xtr"], split["Ytr"], split["Str"]
    )

    test_results = pt_floor.evaluate_unified(
        model=final_model,
        Xte=split["Xte"],
        Yte=split["Yte"],
        Ste=split["Ste"],
        full_clouds_te=split["full_clouds_te"],
        triangles_te=split["triangles_te"],
        tag=f"strategy_seed{args.seed}_holdout_test",
    )

    model_path = os.path.join(
        base.MODELS_DIR,
        f"joint_hybrid_pt_patch_floor_strategy_seed{args.seed}.pth",
    )
    os.makedirs(base.MODELS_DIR, exist_ok=True)
    torch.save(
        {
            "model": final_model.state_dict(),
            "seed": int(args.seed),
            "selected_strategy": best_strategy["candidate"],
            "selected_epochs": int(best_strategy["selected_epochs"]),
            "train_curriculum": final_train_info,
            "search_summary_path": search_summary_path,
            "config": vars(args),
            "stage2_patch_params": {
                "radii": init_radii(),
                "radius_floor": {
                    lm: float(pt_floor.RADIUS_MIN_BY_LM.get(lm, pt_floor.RADIUS_MIN_DEFAULT))
                    for lm in pt_floor.LANDMARK_NAMES
                },
            },
        },
        model_path,
    )
    print(f"[save] final train-split model -> {model_path}")

    retrain_summary_path = os.path.join(
        base.RESULTS_DIR,
        f"joint_hybrid_pt_patch_floor_strategy_retrain_seed{args.seed}.json",
    )
    with open(retrain_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": int(args.seed),
                "selected_strategy": best_strategy["candidate"],
                "selected_epochs": int(best_strategy["selected_epochs"]),
                "train_curriculum": final_train_info,
                "train_split_fit": fit_metrics,
                "holdout_test": test_results,
                "model_path": model_path,
                "search_summary_path": search_summary_path,
                "n_train_samples": int(len(split["Xtr"])),
                "n_test_samples": int(len(split["Xte"])),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[save] retrain summary -> {retrain_summary_path}")


if __name__ == "__main__":
    main()