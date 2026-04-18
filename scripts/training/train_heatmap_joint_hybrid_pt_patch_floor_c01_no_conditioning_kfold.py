"""
C01 ablation: PT coarse-to-fine WITHOUT Stage1 conditioning.

Based on:
  scripts/training/train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold.py

Key protocol adjustments for paper ablation:
- patient-based 80/20 holdout
- patient-level 5-fold inner CV on train pool
- 3-seed default run: [17, 42, 123]
- Stage2 conditioning DISABLED (remove global Stage1 conditioning)
- outputs written under results/paper/C01/
"""

import argparse
import copy
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
for p in (BASE_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_heatmap_joint_flip_v3 as base
import train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold as ref

N_LANDMARKS = base.N_LANDMARKS
LANDMARK_NAMES = base.LANDMARK_NAMES
PATCH_POINTS_DEFAULT = base.PATCH_POINTS
device = base.device

EXP_ID = "C01"
EXP_NAME = "C01_pt_patchfloor_no_conditioning"
DEFAULT_TRAIN_SEEDS = (17, 42, 123)
DEFAULT_SPLIT_SEED = 42
DEFAULT_CV_SEED = 42
TEST_FRACTION = 0.20


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)



def patient_id_from_name(folder_name: str) -> str:
    return folder_name.split("_")[0]



def patient_based_split(names, test_fraction=0.20, seed=42):
    patient_to_idx = defaultdict(list)
    for i, name in enumerate(names):
        patient_to_idx[patient_id_from_name(name)].append(i)

    patients = sorted(patient_to_idx.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(patients)

    n_test_patients = max(1, int(len(patients) * test_fraction))
    test_patients = set(patients[:n_test_patients])

    train_idx, test_idx = [], []
    for pid in patients:
        if pid in test_patients:
            test_idx.extend(patient_to_idx[pid])
        else:
            train_idx.extend(patient_to_idx[pid])

    return np.array(sorted(train_idx)), np.array(sorted(test_idx))



def patient_kfold(names_subset, indices_subset, k=5, seed=42):
    patient_to_local = defaultdict(list)
    for local_i, global_i in enumerate(indices_subset):
        pid = patient_id_from_name(names_subset[global_i])
        patient_to_local[pid].append(local_i)

    patients = sorted(patient_to_local.keys())
    kf = ref.KFold(n_splits=k, shuffle=True, random_state=seed)

    for tr_pats, val_pats in kf.split(patients):
        tr_local, val_local = [], []
        for p_i in tr_pats:
            tr_local.extend(patient_to_local[patients[p_i]])
        for p_i in val_pats:
            val_local.extend(patient_to_local[patients[p_i]])
        yield np.array(tr_local), np.array(val_local)



def make_run_dir(args, train_seed: int):
    run_name = f"{args.exp_name}_seed{train_seed}"
    run_dir = os.path.join(ROOT_DIR, "results", "paper", args.exp_id, run_name)
    os.makedirs(run_dir, exist_ok=True)
    return run_name, run_dir



def build_model(args):
    init_radii = [float(ref.RADIUS_MIN_BY_LM.get(lm, ref.RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
    model = ref.UnifiedCoarseFineNet(
        radii=init_radii,
        sigma=args.sigma,
        patch_points=args.patch_points,
        s2_dropout=base.DROPOUT_S2,
        cond_dim=ref.COND_DIM,
        cond_dropout=ref.COND_DROPOUT,
        use_conditioning=False,
    ).to(device)
    return model



def run_one_seed(train_seed, args, X, Y, scales, names, full_clouds, triangles):
    set_global_seed(int(train_seed))
    run_name, run_dir = make_run_dir(args, train_seed)
    holdout_summary_path = os.path.join(run_dir, "holdout_summary.json")

    if args.resume and os.path.exists(holdout_summary_path) and not args.eval_only:
        print(f"[resume-skip] seed {train_seed} already completed -> {holdout_summary_path}")
        with open(holdout_summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "#" * 72)
    print(
        f"  {args.exp_id} | train_seed={train_seed} | split_seed={args.split_seed} | "
        f"cv_seed={args.cv_seed} | sigma={args.sigma} | no Stage1 conditioning"
    )
    print("#" * 72)

    train_idx, test_idx = patient_based_split(names, test_fraction=args.test_fraction, seed=args.split_seed)
    train_patients = set(patient_id_from_name(names[i]) for i in train_idx)
    test_patients = set(patient_id_from_name(names[i]) for i in test_idx)
    assert train_patients.isdisjoint(test_patients), "DATA LEAKAGE: patient in both splits"

    print(f"  patient split: train_scans={len(train_idx)} test_scans={len(test_idx)}")
    print(f"  patients: train={len(train_patients)} test={len(test_patients)}")

    Xtr, Ytr, Str = X[train_idx], Y[train_idx], scales[train_idx]
    Xte, Yte, Ste = X[test_idx], Y[test_idx], scales[test_idx]
    names_arr = np.array(names)
    full_clouds_te = [full_clouds[i] for i in test_idx]
    triangles_te = [triangles[i] for i in test_idx] if triangles is not None else None

    n_inner = int(max(2, min(args.kfold_splits, len(train_patients))))
    inner_folds = list(patient_kfold(names_arr, train_idx, k=n_inner, seed=args.cv_seed))
    if args.train_fold is not None:
        fold_id = int(args.train_fold)
        if fold_id < 1 or fold_id > len(inner_folds):
            print(f"[skip] invalid --train-fold={fold_id}, valid range: 1..{len(inner_folds)}")
            return None
        inner_folds = [inner_folds[fold_id - 1]]
        fold_offset = fold_id - 1
    else:
        fold_offset = 0

    inner_cv_records = []
    for i, (tr_loc, val_loc) in enumerate(inner_folds, start=1):
        inner_no = i + fold_offset
        inner_tag = f"{run_name}_inner{inner_no}"
        Xtr_sub, Ytr_sub = Xtr[tr_loc], Ytr[tr_loc]
        Xva, Yva, Sva = Xtr[val_loc], Ytr[val_loc], Str[val_loc]
        model_path = os.path.join(run_dir, f"{inner_tag}.pth")

        print(f"\n  [Inner {inner_no}/{n_inner}] train={len(Xtr_sub)} val={len(Xva)}")
        model = build_model(args)
        train_curriculum_info = None
        radii_s2 = [float(ref.RADIUS_MIN_BY_LM.get(lm, ref.RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
        jitter_s2 = [float(args.jitter_end)] * N_LANDMARKS

        if args.eval_only or (args.resume and os.path.exists(model_path)):
            if not os.path.exists(model_path):
                print(f"[skip] model not found: {model_path}")
                continue
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            train_curriculum_info = ckpt.get("train_curriculum", None)
            if args.resume and not args.eval_only:
                print(f"[resume] loaded existing inner model -> {model_path}")
        else:
            train_loader = ref.make_loader(Xtr_sub, Ytr_sub, batch_size=args.batch_size, shuffle=True)
            with torch.no_grad():
                model.radii.copy_(torch.tensor(radii_s2, dtype=model.radii.dtype, device=model.radii.device))

            coarse_tr, _ = ref.predict_unified(model, Xtr_sub, batch_size=args.eval_batch_size)
            base.print_coverage(Xtr_sub, Ytr_sub, coarse_tr, radii_s2, tag=f"train {inner_tag}")

            train_curriculum_info = ref.train_single_phase_curriculum(
                model,
                train_loader,
                epochs=args.epochs_total,
                lr=args.lr,
                sigma=args.sigma,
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
                Xval=Xva,
                Yval=Yva,
                Sval=Sva,
                val_batch_size=args.eval_batch_size,
                val_every=1,
            )

            torch.save(
                {
                    "model": model.state_dict(),
                    "config": vars(args),
                    "experiment_id": args.exp_id,
                    "experiment_name": args.exp_name,
                    "train_seed": int(train_seed),
                    "split_seed": int(args.split_seed),
                    "cv_seed": int(args.cv_seed),
                    "sigma": float(args.sigma),
                    "inner_fold": int(inner_no),
                    "use_conditioning": False,
                    "train_curriculum": train_curriculum_info,
                    "stage2_patch_params": {
                        "radii": [float(x) for x in radii_s2],
                        "jitter": [float(x) for x in jitter_s2],
                    },
                },
                model_path,
            )
            coarse_tr_post, _ = ref.predict_unified(model, Xtr_sub, batch_size=args.eval_batch_size)
            base.print_coverage(Xtr_sub, Ytr_sub, coarse_tr_post, radii_s2, tag=f"train {inner_tag} (post)")
            print(f"[save] inner model -> {model_path}")

        val_mm = None
        if train_curriculum_info is not None and train_curriculum_info.get("best_val_softargmax_mm") is not None:
            val_mm = float(train_curriculum_info["best_val_softargmax_mm"])
        else:
            val_mm = ref.val_softargmax_mm(model, Xva, Yva, Sva, batch_size=args.eval_batch_size)
        print(f"  [Inner {inner_no}] val_softargmax_mean={val_mm:.3f} mm")
        inner_cv_records.append(
            {
                "inner_fold": int(inner_no),
                "val_softargmax_mean_mm": float(val_mm),
                "best_epoch_by_val_softargmax": (
                    int(train_curriculum_info["best_epoch_by_val_softargmax"])
                    if train_curriculum_info is not None
                    and train_curriculum_info.get("best_epoch_by_val_softargmax") is not None
                    else None
                ),
                "model_path": model_path,
                "train_curriculum": train_curriculum_info,
            }
        )

    if not inner_cv_records:
        return None

    val_vals = [r["val_softargmax_mean_mm"] for r in inner_cv_records]
    train_epoch_candidates = [
        int(r["train_curriculum"]["best_epoch_by_val_softargmax"])
        for r in inner_cv_records
        if r.get("train_curriculum") is not None
        and r["train_curriculum"].get("best_epoch_by_val_softargmax") is not None
    ]
    if not train_epoch_candidates:
        train_epoch_candidates = [
            int(r["train_curriculum"]["best_epoch_by_train_total"])
            for r in inner_cv_records
            if r.get("train_curriculum") is not None
            and "best_epoch_by_train_total" in r["train_curriculum"]
        ]
    selected_epochs = int(np.median(train_epoch_candidates)) if train_epoch_candidates else int(args.epochs_total)

    inner_cv_summary = {
        "experiment_id": args.exp_id,
        "experiment_name": args.exp_name,
        "train_seed": int(train_seed),
        "split_seed": int(args.split_seed),
        "cv_seed": int(args.cv_seed),
        "sigma": float(args.sigma),
        "split": "patient-based 80/20",
        "train_patients": len(train_patients),
        "test_patients": len(test_patients),
        "train_kfolds": int(len(inner_cv_records)),
        "use_conditioning": False,
        "inner_cv": {
            "val_softargmax_mean_mm": {
                "mean": float(np.mean(val_vals)),
                "std": float(np.std(val_vals)),
            },
            "selected_epochs": int(selected_epochs),
        },
        "inner_folds": inner_cv_records,
    }
    inner_summary_path = os.path.join(run_dir, "innercv_summary.json")
    with open(inner_summary_path, "w", encoding="utf-8") as f:
        json.dump(inner_cv_summary, f, indent=2, ensure_ascii=False)
    print(f"[save] inner-cv summary -> {inner_summary_path}")

    final_model = build_model(args)
    final_model_path = os.path.join(run_dir, f"{run_name}_final.pth")
    final_eval_path = os.path.join(run_dir, "final_eval.json")
    final_curriculum_info = None
    radii_s2 = [float(ref.RADIUS_MIN_BY_LM.get(lm, ref.RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
    jitter_s2 = [float(args.jitter_end)] * N_LANDMARKS

    if args.eval_only or (args.resume and os.path.exists(final_model_path)):
        if not os.path.exists(final_model_path):
            print(f"[skip] final model not found: {final_model_path}")
            return None
        ckpt = torch.load(final_model_path, map_location=device, weights_only=False)
        final_model.load_state_dict(ckpt["model"])
        final_curriculum_info = ckpt.get("train_curriculum", None)
        if args.resume and not args.eval_only:
            print(f"[resume] loaded existing final model -> {final_model_path}")
    else:
        train_loader_full = ref.make_loader(Xtr, Ytr, batch_size=args.batch_size, shuffle=True)
        with torch.no_grad():
            final_model.radii.copy_(torch.tensor(radii_s2, dtype=final_model.radii.dtype, device=final_model.radii.device))

        coarse_full_pre, _ = ref.predict_unified(final_model, Xtr, batch_size=args.eval_batch_size)
        base.print_coverage(Xtr, Ytr, coarse_full_pre, radii_s2, tag=f"full-train {run_name}")

        final_curriculum_info = ref.train_single_phase_curriculum(
            final_model,
            train_loader_full,
            epochs=selected_epochs,
            lr=args.lr,
            sigma=args.sigma,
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
        )

        torch.save(
            {
                "model": final_model.state_dict(),
                "config": vars(args),
                "experiment_id": args.exp_id,
                "experiment_name": args.exp_name,
                    "train_seed": int(train_seed),
                    "split_seed": int(args.split_seed),
                    "cv_seed": int(args.cv_seed),
                "sigma": float(args.sigma),
                "use_conditioning": False,
                "selected_epochs_from_inner_cv": int(selected_epochs),
                "train_curriculum": final_curriculum_info,
                "stage2_patch_params": {
                    "radii": [float(x) for x in radii_s2],
                    "jitter": [float(x) for x in jitter_s2],
                },
            },
            final_model_path,
        )
        coarse_full_post, _ = ref.predict_unified(final_model, Xtr, batch_size=args.eval_batch_size)
        base.print_coverage(Xtr, Ytr, coarse_full_post, radii_s2, tag=f"full-train {run_name} (post)")
        print(f"[save] final model -> {final_model_path}")

    final_results = ref.evaluate_unified(
        model=final_model,
        Xte=Xte,
        Yte=Yte,
        Ste=Ste,
        full_clouds_te=full_clouds_te,
        triangles_te=triangles_te,
        tag=run_name,
    )
    final_results["experiment_id"] = args.exp_id
    final_results["experiment_name"] = args.exp_name
    final_results["train_seed"] = int(train_seed)
    final_results["split_seed"] = int(args.split_seed)
    final_results["cv_seed"] = int(args.cv_seed)
    final_results["sigma"] = float(args.sigma)
    final_results["split"] = "patient-based 80/20"
    final_results["selected_epochs_from_inner_cv"] = int(selected_epochs)
    final_results["inner_cv_summary_path"] = inner_summary_path
    final_results["use_conditioning"] = False
    if final_curriculum_info is not None:
        final_results["train_curriculum"] = final_curriculum_info

    with open(final_eval_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)
    print(f"[save] final eval -> {final_eval_path}")

    holdout_summary = {
        "experiment_id": args.exp_id,
        "experiment_name": args.exp_name,
        "run_name": run_name,
        "train_seed": int(train_seed),
        "split_seed": int(args.split_seed),
        "cv_seed": int(args.cv_seed),
        "sigma": float(args.sigma),
        "split": "patient-based 80/20",
        "train_patients": len(train_patients),
        "test_patients": len(test_patients),
        "train_scans": int(len(Xtr)),
        "test_scans": int(len(Xte)),
        "train_kfolds": int(len(inner_cv_records)),
        "selected_epochs": int(selected_epochs),
        "use_conditioning": False,
        "innercv_summary_path": inner_summary_path,
        "final_model_path": final_model_path,
        "final_eval_path": final_eval_path,
        "overall": final_results.get("overall", {}),
    }
    with open(holdout_summary_path, "w", encoding="utf-8") as f:
        json.dump(holdout_summary, f, indent=2, ensure_ascii=False)
    print(f"[save] holdout summary -> {holdout_summary_path}")
    return holdout_summary



def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--seed", type=int, default=None, help="single training seed; default runs 17/42/123")
    ap.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--cv-seed", type=int, default=DEFAULT_CV_SEED)
    ap.add_argument("--sigma", type=float, default=base.SIGMA_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=ref.BATCH_SIZE)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--patch-points", type=int, default=PATCH_POINTS_DEFAULT)
    ap.add_argument("--kfold-splits", type=int, default=5)
    ap.add_argument("--epochs-total", type=int, default=ref.EPOCHS_TOTAL)
    ap.add_argument("--lr", type=float, default=ref.LR_TOTAL)
    ap.add_argument("--mix-prob-start", type=float, default=0.7)
    ap.add_argument("--mix-prob-end", type=float, default=0.2)
    ap.add_argument("--radius-scale-start", type=float, default=1.2)
    ap.add_argument("--radius-scale-end", type=float, default=1.0)
    ap.add_argument("--jitter-start", type=float, default=0.08)
    ap.add_argument("--jitter-end", type=float, default=base.CENTER_JITTER)
    ap.add_argument("--w-coarse", type=float, default=ref.W_COARSE)
    ap.add_argument("--w-stage2", type=float, default=ref.W_STAGE2)
    ap.add_argument("--w-refined", type=float, default=ref.W_REFINED)
    ap.add_argument("--w-coarse-start", type=float, default=1.0)
    ap.add_argument("--w-stage2-start", type=float, default=0.5)
    ap.add_argument("--w-refined-start", type=float, default=0.2)
    ap.add_argument("--train-fold", type=int, default=None, help="run only one inner fold (1-based)")
    ap.add_argument("--exp-id", type=str, default=EXP_ID)
    ap.add_argument("--exp-name", type=str, default=EXP_NAME)
    ap.add_argument("--test-fraction", type=float, default=TEST_FRACTION)
    return ap



def main():
    args = build_argparser().parse_args()
    print(f"[Config] exp_id={args.exp_id} exp_name={args.exp_name}")
    print("[Config] Stage1 backbone = PT")
    print("[Config] Stage2 conditioning = DISABLED (C01 ablation)")
    print(f"[Config] split_seed={args.split_seed} cv_seed={args.cv_seed}")
    print(
        f"[Config] curriculum epochs={args.epochs_total} lr={args.lr} "
        f"mix={args.mix_prob_start}->{args.mix_prob_end} "
        f"radius_scale={args.radius_scale_start}->{args.radius_scale_end}"
    )

    X, Y, scales, names, full_clouds, triangles = base.load_data()
    seed_list = [int(args.seed)] if args.seed is not None else list(DEFAULT_TRAIN_SEEDS)

    all_results = []
    for train_seed in seed_list:
        res = run_one_seed(train_seed, args, X, Y, scales, names, full_clouds, triangles)
        if res is not None:
            all_results.append(res)

    if len(all_results) > 1:
        print("\n" + "=" * 72)
        print(f"  Multi-seed summary ({len(all_results)} train seeds; fixed split/cv seeds)")
        print("=" * 72)
        for metric in ["soft_argmax", "snap_nearest", "snap_mesh"]:
            vals = [r["overall"][metric]["mean"] for r in all_results]
            print(f"  {metric:<15} mean={np.mean(vals):.3f} std={np.std(vals):.3f} mm")


if __name__ == "__main__":
    main()
