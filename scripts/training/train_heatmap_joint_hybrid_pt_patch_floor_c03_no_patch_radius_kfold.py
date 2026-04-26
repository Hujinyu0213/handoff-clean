"""
C03 ablation: PT coarse-to-fine WITH Stage1 conditioning, but WITHOUT patch radius constraint.

Based on:
  scripts/training/train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold.py

Key protocol adjustments for paper ablation:
- patient-based 80/20 holdout
- patient-level 5-fold inner CV on train pool
- 3-seed default run: [17, 42, 123]
- Stage2 conditioning ENABLED
- keep patch refinement
- remove patch radius constraint completely:
    patches are always selected by pure top-K nearest neighbors around the center
- keep single-phase curriculum-style joint training (same broad strategy as mainline)
- outputs written under results/paper/C03/
"""

import argparse
import gc
import json
import os
import random
import sys
from collections import defaultdict
from typing import Optional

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

EXP_ID = "C03"
EXP_NAME = "C03_pt_patchfloor_no_patch_radius"
DEFAULT_TRAIN_SEEDS = (42, 17, 123)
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


def state_dict_to_cpu(model: torch.nn.Module):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def recursive_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: recursive_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [recursive_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(recursive_to_cpu(v) for v in obj)
    return obj


def optimizer_to_device(optimizer: torch.optim.Optimizer, target_device: torch.device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(target_device)


def save_torch_checkpoint_atomic(payload: dict, path: str):
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def remove_file_if_exists(path: Optional[str]):
    if path and os.path.exists(path):
        os.remove(path)


def cleanup_cuda_objects(*objs):
    for obj in objs:
        if obj is not None:
            del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_safe_mode_defaults(args):
    if not getattr(args, "safe_mode", False):
        return args
    args.batch_size = min(int(args.batch_size), 2)
    args.eval_batch_size = min(int(args.eval_batch_size), 2)
    args.patch_points = min(int(args.patch_points), 512)
    args.val_every = max(int(args.val_every), 5)
    args.detach_until_epoch = max(int(args.detach_until_epoch), 40)
    return args


def is_complete_holdout_summary(summary_path: str) -> bool:
    if not os.path.exists(summary_path):
        return False
    try:
        summary = load_json(summary_path)
    except Exception as e:
        print(f"[resume-check] failed to read holdout summary: {summary_path} ({e})")
        return False

    final_model_path = summary.get("final_model_path")
    final_eval_path = summary.get("final_eval_path")
    if not final_model_path or not os.path.exists(final_model_path):
        print(f"[resume-check] final model missing; will rerun seed -> {final_model_path}")
        return False
    if not final_eval_path or not os.path.exists(final_eval_path):
        print(f"[resume-check] final eval missing; will rerun seed -> {final_eval_path}")
        return False
    return True


def inner_checkpoint_has_val_selection(ckpt: dict) -> bool:
    train_info = ckpt.get("train_knn_curriculum")
    return bool(
        train_info is not None
        and train_info.get("best_epoch_by_val_softargmax") is not None
        and train_info.get("best_val_softargmax_mm") is not None
    )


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


def patient_kfold(all_names, indices_subset, k=5, seed=42):
    patient_to_local = defaultdict(list)
    for local_i, global_i in enumerate(indices_subset):
        pid = patient_id_from_name(all_names[global_i])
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


class UnifiedCoarseFineNetNoRadius(ref.UnifiedCoarseFineNet):
    """
    Same coarse-to-fine architecture as the mainline, but patch sampling ignores
    radius completely and always uses pure top-K nearest neighbors.
    """

    def _sample_patch_indices(self, dists: torch.Tensor, radius: float) -> torch.Tensor:
        if dists.numel() == 0:
            raise RuntimeError("Encountered empty point cloud while sampling KNN patch indices.")
        k = min(self.patch_points, int(dists.shape[0]))
        idx = torch.topk(dists, k=k, largest=False).indices
        if idx.numel() < self.patch_points:
            deficit = self.patch_points - idx.numel()
            rep = idx[-1:].repeat(deficit)
            idx = torch.cat([idx, rep], dim=0)
        return idx


def build_model(args):
    init_radii = [float(ref.RADIUS_MIN_BY_LM.get(lm, ref.RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
    model = UnifiedCoarseFineNetNoRadius(
        radii=init_radii,
        sigma=args.sigma,
        patch_points=args.patch_points,
        s2_dropout=base.DROPOUT_S2,
        cond_dim=ref.COND_DIM,
        cond_dropout=ref.COND_DROPOUT,
        use_conditioning=True,
    ).to(device)
    return model


def train_single_phase_knn_curriculum(
    model,
    loader,
    epochs,
    lr,
    sigma,
    mix_prob_start,
    mix_prob_end,
    w_coarse_start,
    w_coarse_end,
    w_stage2_start,
    w_stage2_end,
    w_refined_start,
    w_refined_end,
    jitter_start,
    jitter_end,
    detach_until_epoch=0,
    emergency_ckpt_path=None,
    emergency_every=1,
    resume_training_state=None,
    Xval=None,
    Yval=None,
    Sval=None,
    val_batch_size=8,
    val_every=1,
):
    print(f"\n[SinglePhase-KNNPatch] epochs={epochs}, lr={lr}, sigma={sigma}")
    ref.set_requires_grad(model.stage1, True)
    ref.set_requires_grad(model.stage2, True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)

    best_total = float("inf")
    best_epoch = 0
    best_val_mm = float("inf")
    best_epoch_val = 0
    best_state_by_val = None
    start_epoch = 1

    if resume_training_state is not None:
        model.load_state_dict(resume_training_state["model"])
        opt.load_state_dict(resume_training_state["optimizer"])
        optimizer_to_device(opt, device)
        sched.load_state_dict(resume_training_state["scheduler"])
        best_total = float(resume_training_state.get("best_train_total", best_total))
        best_epoch = int(resume_training_state.get("best_epoch_by_train_total", best_epoch))
        if resume_training_state.get("best_val_softargmax_mm") is not None:
            best_val_mm = float(resume_training_state["best_val_softargmax_mm"])
        if resume_training_state.get("best_epoch_by_val_softargmax") is not None:
            best_epoch_val = int(resume_training_state["best_epoch_by_val_softargmax"])
        best_state_by_val = resume_training_state.get("best_state_by_val_cpu")
        start_epoch = int(resume_training_state.get("epoch", 0)) + 1
        print(f"[resume-emergency] resume epoch {start_epoch}/{epochs}")

    for ep in range(start_epoch, epochs + 1):
        t = 0.0 if epochs <= 1 else (ep - 1) / float(epochs - 1)
        mix_prob = float(mix_prob_start + (mix_prob_end - mix_prob_start) * t)
        w_coarse = float(w_coarse_start + (w_coarse_end - w_coarse_start) * t)
        w_stage2 = float(w_stage2_start + (w_stage2_end - w_stage2_start) * t)
        w_refined = float(w_refined_start + (w_refined_end - w_refined_start) * t)
        jitter_std = float(jitter_start + (jitter_end - jitter_start) * t)

        model.train()
        acc_total, acc_c, acc_s2, acc_r = 0.0, 0.0, 0.0, 0.0

        for pc, gt in loader:
            pc_a, gt_a = base.augment_batch(pc, gt, device)
            opt.zero_grad()

            detach_stage1 = int(ep) <= int(detach_until_epoch)

            out = model(
                pc_a,
                gt_centers=gt_a,
                mix_prob=mix_prob,
                jitter_std=jitter_std,
                detach_coarse_for_crop=detach_stage1,
                detach_stage1_feat_for_s2=detach_stage1,
            )
            c_loss, s2_loss, r_loss = ref.compute_losses(out, gt_a, sigma=sigma)
            total = w_coarse * c_loss + w_stage2 * s2_loss + w_refined * r_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            acc_total += total.item()
            acc_c += c_loss.item()
            acc_s2 += s2_loss.item()
            acc_r += r_loss.item()

        sched.step()

        denom = max(1, len(loader))
        tr_total = acc_total / denom
        if tr_total < best_total:
            best_total = tr_total
            best_epoch = ep

        cur_val_mm = None
        if Xval is not None and Yval is not None and Sval is not None and (ep % max(1, int(val_every)) == 0):
            cur_val_mm = ref.val_softargmax_mm(model, Xval, Yval, Sval, batch_size=val_batch_size)
            if cur_val_mm < best_val_mm:
                best_val_mm = cur_val_mm
                best_epoch_val = ep
                best_state_by_val = state_dict_to_cpu(model)

        if ep % 20 == 0 or ep == epochs:
            val_part = f" val={cur_val_mm:.3f}" if cur_val_mm is not None else ""
            print(
                f"  ep{ep:3d} lr={opt.param_groups[0]['lr']:.6f} total={tr_total:.5f} "
                f"coarse={acc_c/denom:.5f} s2={acc_s2/denom:.5f} refined={acc_r/denom:.5f} "
                f"mix={mix_prob:.3f} jitter={jitter_std:.4f} "
                f"w=({w_coarse:.2f},{w_stage2:.2f},{w_refined:.2f}) detach={int(detach_stage1)}{val_part}"
            )

        if emergency_ckpt_path is not None and (ep % max(1, int(emergency_every)) == 0 or ep == epochs):
            save_torch_checkpoint_atomic(
                {
                    "epoch": int(ep),
                    "model": state_dict_to_cpu(model),
                    "optimizer": recursive_to_cpu(opt.state_dict()),
                    "scheduler": sched.state_dict(),
                    "best_epoch_by_train_total": int(best_epoch),
                    "best_train_total": float(best_total),
                    "best_epoch_by_val_softargmax": int(best_epoch_val) if best_epoch_val > 0 else None,
                    "best_val_softargmax_mm": float(best_val_mm) if best_epoch_val > 0 else None,
                    "best_state_by_val_cpu": recursive_to_cpu(best_state_by_val),
                    "epochs": int(epochs),
                    "lr": float(lr),
                    "detach_until_epoch": int(detach_until_epoch),
                    "val_every": int(val_every),
                },
                emergency_ckpt_path,
            )

    if best_state_by_val is not None:
        model.load_state_dict(best_state_by_val)

    return {
        "training_scheme": "single_phase_curriculum_knn_patch",
        "patch_selection": "knn_topk_no_radius",
        "best_epoch_by_train_total": int(best_epoch),
        "best_train_total": float(best_total),
        "best_epoch_by_val_softargmax": int(best_epoch_val) if best_epoch_val > 0 else None,
        "best_val_softargmax_mm": float(best_val_mm) if best_epoch_val > 0 else None,
        "restored_best_val_weights": bool(best_state_by_val is not None),
        "epochs": int(epochs),
        "lr": float(lr),
        "detach_until_epoch": int(detach_until_epoch),
        "val_every": int(val_every),
        "resumed_from_emergency": bool(resume_training_state is not None),
    }


def run_one_seed(train_seed, args, X, Y, scales, names, full_clouds, triangles):
    set_global_seed(int(train_seed))
    run_name, run_dir = make_run_dir(args, train_seed)
    holdout_summary_path = os.path.join(run_dir, "holdout_summary.json")

    if args.resume and not args.eval_only and is_complete_holdout_summary(holdout_summary_path):
        print(f"[resume-skip] seed {train_seed} already completed -> {holdout_summary_path}")
        return load_json(holdout_summary_path)

    print("\n" + "#" * 72)
    print(
        f"  {args.exp_id} | train_seed={train_seed} | split_seed={args.split_seed} | "
        f"cv_seed={args.cv_seed} | sigma={args.sigma} | conditioning=ENABLED | no patch radius"
    )
    print("#" * 72)

    train_idx, test_idx = patient_based_split(names, test_fraction=args.test_fraction, seed=args.split_seed)
    train_patients = set(patient_id_from_name(names[i]) for i in train_idx)
    test_patients = set(patient_id_from_name(names[i]) for i in test_idx)
    assert train_patients.isdisjoint(test_patients), "DATA LEAKAGE: patient in both splits"

    Xtr, Ytr, Str = X[train_idx], Y[train_idx], scales[train_idx]
    Xte, Yte, Ste = X[test_idx], Y[test_idx], scales[test_idx]
    assert len(train_patients) == 80, f"Expected 80 train patients, got {len(train_patients)}"
    assert len(test_patients) == 20, f"Expected 20 test patients, got {len(test_patients)}"
    assert len(Xtr) == 160, f"Expected 160 train scans, got {len(Xtr)}"
    assert len(Xte) == 40, f"Expected 40 test scans, got {len(Xte)}"

    print(f"  patient split: train_scans={len(Xtr)} test_scans={len(Xte)}")
    print(f"  patients: train={len(train_patients)} test={len(test_patients)}")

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
        inner_emergency_path = os.path.join(run_dir, f"{inner_tag}_emergency.pth")

        print(f"\n  [Inner {inner_no}/{n_inner}] train={len(Xtr_sub)} val={len(Xva)}")
        model = build_model(args)
        train_info = None
        train_loader = None
        resume_training_state = None

        if args.eval_only or (args.resume and os.path.exists(model_path)):
            if not os.path.exists(model_path):
                print(f"[skip] model not found: {model_path}")
                model = None
                cleanup_cuda_objects()
                continue
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            if args.eval_only or inner_checkpoint_has_val_selection(ckpt):
                model.load_state_dict(ckpt["model"])
                train_info = ckpt.get("train_knn_curriculum", None)
                if args.resume and not args.eval_only:
                    print(f"[resume] loaded existing inner model -> {model_path}")
            else:
                print(
                    f"[resume-check] inner checkpoint missing val-based selection metadata; retraining -> {model_path}"
                )
            ckpt = None
        else:
            if args.resume and os.path.exists(inner_emergency_path):
                resume_training_state = torch.load(inner_emergency_path, map_location="cpu", weights_only=False)
                print(f"[resume-emergency] loaded inner state -> {inner_emergency_path}")
            train_loader = ref.make_loader(Xtr_sub, Ytr_sub, batch_size=args.batch_size, shuffle=True)
            print("\n[Patch policy] pure top-K nearest neighbors (no radius constraint)")
            print(f"  patch_points={args.patch_points}")

            train_info = train_single_phase_knn_curriculum(
                model,
                train_loader,
                epochs=args.epochs_total,
                lr=args.lr,
                sigma=args.sigma,
                mix_prob_start=args.mix_prob_start,
                mix_prob_end=args.mix_prob_end,
                w_coarse_start=args.w_coarse_start,
                w_coarse_end=args.w_coarse,
                w_stage2_start=args.w_stage2_start,
                w_stage2_end=args.w_stage2,
                w_refined_start=args.w_refined_start,
                w_refined_end=args.w_refined,
                jitter_start=args.jitter_start,
                jitter_end=args.jitter_end,
                detach_until_epoch=args.detach_until_epoch,
                emergency_ckpt_path=inner_emergency_path,
                emergency_every=args.emergency_every,
                resume_training_state=resume_training_state,
                Xval=Xva,
                Yval=Yva,
                Sval=Sva,
                val_batch_size=args.eval_batch_size,
                val_every=args.val_every,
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
                    "use_conditioning": True,
                    "patch_selection": "knn_topk_no_radius",
                    "train_knn_curriculum": train_info,
                },
                model_path,
            )
            print(f"[save] inner model -> {model_path}")
            remove_file_if_exists(inner_emergency_path)

        if train_info is None and not args.eval_only:
            if resume_training_state is None and args.resume and os.path.exists(inner_emergency_path):
                resume_training_state = torch.load(inner_emergency_path, map_location="cpu", weights_only=False)
                print(f"[resume-emergency] loaded inner state -> {inner_emergency_path}")
            train_loader = ref.make_loader(Xtr_sub, Ytr_sub, batch_size=args.batch_size, shuffle=True)
            print("\n[Patch policy] pure top-K nearest neighbors (no radius constraint)")
            print(f"  patch_points={args.patch_points}")

            train_info = train_single_phase_knn_curriculum(
                model,
                train_loader,
                epochs=args.epochs_total,
                lr=args.lr,
                sigma=args.sigma,
                mix_prob_start=args.mix_prob_start,
                mix_prob_end=args.mix_prob_end,
                w_coarse_start=args.w_coarse_start,
                w_coarse_end=args.w_coarse,
                w_stage2_start=args.w_stage2_start,
                w_stage2_end=args.w_stage2,
                w_refined_start=args.w_refined_start,
                w_refined_end=args.w_refined,
                jitter_start=args.jitter_start,
                jitter_end=args.jitter_end,
                detach_until_epoch=args.detach_until_epoch,
                emergency_ckpt_path=inner_emergency_path,
                emergency_every=args.emergency_every,
                resume_training_state=resume_training_state,
                Xval=Xva,
                Yval=Yva,
                Sval=Sva,
                val_batch_size=args.eval_batch_size,
                val_every=args.val_every,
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
                    "use_conditioning": True,
                    "patch_selection": "knn_topk_no_radius",
                    "train_knn_curriculum": train_info,
                },
                model_path,
            )
            print(f"[save] inner model -> {model_path}")
            remove_file_if_exists(inner_emergency_path)

        val_mm = None
        if train_info is not None and train_info.get("best_val_softargmax_mm") is not None:
            val_mm = float(train_info["best_val_softargmax_mm"])
        else:
            val_mm = ref.val_softargmax_mm(model, Xva, Yva, Sva, batch_size=args.eval_batch_size)
        print(f"  [Inner {inner_no}] val_softargmax_mean={val_mm:.3f} mm")
        inner_cv_records.append(
            {
                "inner_fold": int(inner_no),
                "val_softargmax_mean_mm": float(val_mm),
                "best_epoch_by_val_softargmax": (
                    int(train_info["best_epoch_by_val_softargmax"])
                    if train_info is not None and train_info.get("best_epoch_by_val_softargmax") is not None
                    else None
                ),
                "model_path": model_path,
                "train_knn_curriculum": train_info,
            }
        )
        train_loader = None
        model = None
        cleanup_cuda_objects()

    if not inner_cv_records:
        return None

    val_vals = [r["val_softargmax_mean_mm"] for r in inner_cv_records]
    train_epoch_candidates = [
        int(r["best_epoch_by_val_softargmax"])
        for r in inner_cv_records
        if r["best_epoch_by_val_softargmax"] is not None
    ]
    assert len(train_epoch_candidates) == len(inner_cv_records), (
        "Missing val-based epoch selection in one or more inner folds. "
        "C03 final protocol must select epochs by validation soft-argmax only."
    )
    selected_epochs = int(np.median(train_epoch_candidates))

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
        "use_conditioning": True,
        "patch_selection": "knn_topk_no_radius",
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
    final_emergency_path = os.path.join(run_dir, f"{run_name}_final_emergency.pth")
    final_train_info = None
    train_loader_full = None
    final_resume_state = None

    if args.eval_only or (args.resume and os.path.exists(final_model_path)):
        if not os.path.exists(final_model_path):
            print(f"[skip] final model not found: {final_model_path}")
            return None
        ckpt = torch.load(final_model_path, map_location=device, weights_only=False)
        final_model.load_state_dict(ckpt["model"])
        final_train_info = ckpt.get("train_knn_curriculum", None)
        if args.resume and not args.eval_only:
            print(f"[resume] loaded existing final model -> {final_model_path}")
    else:
        if args.resume and os.path.exists(final_emergency_path):
            final_resume_state = torch.load(final_emergency_path, map_location="cpu", weights_only=False)
            print(f"[resume-emergency] loaded final state -> {final_emergency_path}")
        train_loader_full = ref.make_loader(Xtr, Ytr, batch_size=args.batch_size, shuffle=True)
        print("\n[Patch policy] full-train uses pure top-K nearest neighbors (no radius constraint)")
        print(f"  patch_points={args.patch_points}")

        final_train_info = train_single_phase_knn_curriculum(
            final_model,
            train_loader_full,
            epochs=selected_epochs,
            lr=args.lr,
            sigma=args.sigma,
            mix_prob_start=args.mix_prob_start,
            mix_prob_end=args.mix_prob_end,
            w_coarse_start=args.w_coarse_start,
            w_coarse_end=args.w_coarse,
            w_stage2_start=args.w_stage2_start,
            w_stage2_end=args.w_stage2,
            w_refined_start=args.w_refined_start,
            w_refined_end=args.w_refined,
            jitter_start=args.jitter_start,
            jitter_end=args.jitter_end,
            detach_until_epoch=args.detach_until_epoch,
            emergency_ckpt_path=final_emergency_path,
            emergency_every=args.emergency_every,
            resume_training_state=final_resume_state,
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
                "use_conditioning": True,
                "patch_selection": "knn_topk_no_radius",
                "selected_epochs_from_inner_cv": int(selected_epochs),
                "train_knn_curriculum": final_train_info,
            },
            final_model_path,
        )
        print(f"[save] final model -> {final_model_path}")
        remove_file_if_exists(final_emergency_path)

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
    final_results["use_conditioning"] = True
    final_results["patch_selection"] = "knn_topk_no_radius"
    if final_train_info is not None:
        final_results["train_knn_curriculum"] = final_train_info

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
        "use_conditioning": True,
        "patch_selection": "knn_topk_no_radius",
        "innercv_summary_path": inner_summary_path,
        "final_model_path": final_model_path,
        "final_eval_path": final_eval_path,
        "overall": final_results.get("overall", {}),
    }
    with open(holdout_summary_path, "w", encoding="utf-8") as f:
        json.dump(holdout_summary, f, indent=2, ensure_ascii=False)
    print(f"[save] holdout summary -> {holdout_summary_path}")
    train_loader_full = None
    final_model = None
    cleanup_cuda_objects()
    return holdout_summary


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--safe-mode", action="store_true", help="use conservative low-load settings for unstable machines")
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
    ap.add_argument("--jitter-start", type=float, default=0.08)
    ap.add_argument("--jitter-end", type=float, default=base.CENTER_JITTER)
    ap.add_argument("--val-every", type=int, default=1, help="validation frequency in epochs during inner-fold training")
    ap.add_argument("--emergency-every", type=int, default=1, help="save emergency training checkpoint every N epochs")
    ap.add_argument(
        "--detach-until-epoch",
        type=int,
        default=0,
        help="for the first N epochs, detach Stage1 outputs before Stage2 to reduce memory/load",
    )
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
    args = apply_safe_mode_defaults(args)
    print(f"[Config] exp_id={args.exp_id} exp_name={args.exp_name}")
    print("[Config] Stage1 backbone = PT")
    print("[Config] Stage2 conditioning = ENABLED")
    print("[Config] Patch selection = pure top-K nearest neighbors (no radius constraint)")
    print(f"[Config] split_seed={args.split_seed} cv_seed={args.cv_seed}")
    print(
        f"[Config] curriculum epochs={args.epochs_total} lr={args.lr} "
        f"mix={args.mix_prob_start}->{args.mix_prob_end}"
    )
    print(
        f"[Config] val_every={args.val_every} emergency_every={args.emergency_every} "
        f"detach_until_epoch={args.detach_until_epoch}"
    )
    print(
        f"[Config] batch_size={args.batch_size} eval_batch_size={args.eval_batch_size} "
        f"patch_points={args.patch_points} safe_mode={args.safe_mode}"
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