"""
C02 ablation: PT coarse-to-fine WITH Stage1 conditioning + serial staged training.

Based on:
  scripts/training/train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold.py

Key protocol adjustments for paper ablation:
- patient-based 80/20 holdout
- patient-level 5-fold inner CV on train pool
- 3-seed default run: [17, 42, 123]
- Stage2 conditioning ENABLED
- replace single-phase curriculum with traditional serial staged training:
    Phase1: Stage1 warmup
    Phase2: Stage2 only
    Phase3: joint finetune
- outputs written under results/paper/C02/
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
import torch.nn.functional as F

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

EXP_ID = "C02"
EXP_NAME = "C02_pt_patchfloor_conditioning_serial"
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
        use_conditioning=True,
    ).to(device)
    return model


def get_phase2_parameter_groups(model):
    """
    Phase2 should update all Stage2 parameters, including conditioning-related layers.

    For the current reference architecture, conditioning projection lives inside
    `model.stage2` as `cond_proj`. This helper verifies that assumption explicitly
    so the paper protocol cannot silently skip conditioning parameters.
    """
    if not getattr(model.stage2, "use_conditioning", False):
        raise RuntimeError("C02 requires conditioning-enabled Stage2, but model.stage2.use_conditioning is False.")

    if not hasattr(model.stage2, "cond_proj"):
        raise RuntimeError("C02 Phase2 expected conditioning projection inside model.stage2, but `cond_proj` was not found.")

    all_named = list(model.named_parameters())
    cond_named = [(n, p) for n, p in all_named if "cond" in n.lower()]
    if not cond_named:
        raise RuntimeError("C02 Phase2 found no conditioning-related trainable parameters in the model.")

    missing = [n for n, _p in cond_named if not n.startswith("stage2.")]
    if missing:
        raise RuntimeError(
            "C02 Phase2 found conditioning-related parameters outside `model.stage2`: "
            + ", ".join(missing)
        )

    stage2_named = dict(model.stage2.named_parameters())
    if "cond_proj.0.weight" not in stage2_named and "cond_proj.weight" not in stage2_named:
        raise RuntimeError("C02 Phase2 could not confirm conditioning projection weights under model.stage2.")

    return model.stage2.parameters()


def phase_budget_from_total(total_epochs: int, args):
    total_epochs = int(max(0, min(total_epochs, args.epochs_warmup + args.epochs_stage2 + args.epochs_joint)))
    warmup = min(total_epochs, int(args.epochs_warmup))
    rem = max(0, total_epochs - warmup)
    stage2 = min(rem, int(args.epochs_stage2))
    rem = max(0, rem - stage2)
    joint = min(rem, int(args.epochs_joint))
    return {
        "warmup": int(warmup),
        "stage2": int(stage2),
        "joint": int(joint),
        "total": int(warmup + stage2 + joint),
    }


def train_serial_staged_with_val(
    model,
    loader,
    epochs_warmup,
    epochs_stage2,
    epochs_joint,
    lr_warmup,
    lr_stage2,
    lr_joint,
    sigma,
    jitter_stage2,
    jitter_joint,
    mix_prob_stage2,
    mix_prob_joint,
    w_coarse,
    w_stage2,
    w_refined,
    Xval=None,
    Yval=None,
    Sval=None,
    val_batch_size=8,
    val_every=1,
):
    print(
        f"\n[Serial-Staged] warmup={epochs_warmup}, stage2={epochs_stage2}, joint={epochs_joint}, "
        f"lr=({lr_warmup},{lr_stage2},{lr_joint}), sigma={sigma}"
    )

    best_train_total = float("inf")
    best_epoch_train = 0
    best_val_mm = float("inf")
    best_epoch_val = 0
    best_phase = None
    best_phase_epoch = None
    best_state_by_val = None
    global_epoch = 0

    def maybe_eval_and_track(phase_name, phase_epoch, train_total=None):
        nonlocal best_train_total, best_epoch_train
        nonlocal best_val_mm, best_epoch_val, best_phase, best_phase_epoch, best_state_by_val

        cur_val_mm = None
        if train_total is not None and train_total < best_train_total:
            best_train_total = float(train_total)
            best_epoch_train = int(global_epoch)

        if Xval is not None and Yval is not None and Sval is not None and (phase_epoch % max(1, int(val_every)) == 0):
            cur_val_mm = ref.val_softargmax_mm(model, Xval, Yval, Sval, batch_size=val_batch_size)
            if cur_val_mm < best_val_mm:
                best_val_mm = float(cur_val_mm)
                best_epoch_val = int(global_epoch)
                best_phase = str(phase_name)
                best_phase_epoch = int(phase_epoch)
                best_state_by_val = copy.deepcopy(model.state_dict())
        return cur_val_mm

    if int(epochs_warmup) > 0:
        print(f"\n[Phase1] Stage1 warmup, epochs={epochs_warmup}, lr={lr_warmup}")
        ref.set_requires_grad(model.stage1, True)
        ref.set_requires_grad(model.stage2, False)
        opt = torch.optim.Adam(model.stage1.parameters(), lr=lr_warmup)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_warmup, eta_min=5e-6)

        for ep in range(1, int(epochs_warmup) + 1):
            global_epoch += 1
            model.stage1.train()
            model.stage2.eval()
            acc = 0.0

            for pc, gt in loader:
                pc_a, gt_a = base.augment_batch(pc, gt, device)
                opt.zero_grad()
                coarse_flat, _ = model.stage1(pc_a)
                coarse = coarse_flat.view(-1, N_LANDMARKS, 3)
                loss = F.smooth_l1_loss(coarse, gt_a)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.stage1.parameters(), 1.0)
                opt.step()
                acc += loss.item()

            sched.step()
            train_loss = acc / max(1, len(loader))
            cur_val_mm = maybe_eval_and_track("warmup", ep, train_total=train_loss)
            if ep % 20 == 0 or ep == int(epochs_warmup):
                val_part = f" val={cur_val_mm:.3f}" if cur_val_mm is not None else ""
                print(f"  ep{ep:3d}  coarse_loss={train_loss:.5f}{val_part}")

    if int(epochs_stage2) > 0:
        jitter_mean = float(jitter_stage2) if np.isscalar(jitter_stage2) else float(np.mean(np.asarray(jitter_stage2, dtype=np.float32)))
        print(
            f"\n[Phase2] Stage2 only, epochs={epochs_stage2}, lr={lr_stage2}, "
            f"jitter(mean)={jitter_mean:.4f}, mix_prob={mix_prob_stage2:.2f}"
        )
        ref.set_requires_grad(model.stage1, False)
        ref.set_requires_grad(model.stage2, True)
        opt = torch.optim.Adam(get_phase2_parameter_groups(model), lr=lr_stage2)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=80, gamma=0.5)

        for ep in range(1, int(epochs_stage2) + 1):
            global_epoch += 1
            model.stage1.eval()
            model.stage2.train()
            acc = 0.0

            for pc, gt in loader:
                pc_a, gt_a = base.augment_batch(pc, gt, device)
                opt.zero_grad()
                out = model(
                    pc_a,
                    gt_centers=gt_a,
                    mix_prob=mix_prob_stage2,
                    jitter_std=jitter_stage2,
                    detach_coarse_for_crop=True,
                    detach_stage1_feat_for_s2=True,
                )
                s2_loss = base.joint_loss(
                    out["preds_list"],
                    out["scores_list"],
                    out["l1_xyz_list"],
                    out["residual_targets"],
                    sigma=sigma,
                )
                s2_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.stage2.parameters(), 1.0)
                opt.step()
                acc += s2_loss.item()

            sched.step()
            train_loss = acc / max(1, len(loader))
            cur_val_mm = maybe_eval_and_track("stage2", ep, train_total=train_loss)
            if ep % 20 == 0 or ep == int(epochs_stage2):
                val_part = f" val={cur_val_mm:.3f}" if cur_val_mm is not None else ""
                print(f"  ep{ep:3d}  stage2_loss={train_loss:.5f}{val_part}")

    if int(epochs_joint) > 0:
        jitter_mean = float(jitter_joint) if np.isscalar(jitter_joint) else float(np.mean(np.asarray(jitter_joint, dtype=np.float32)))
        print(
            f"\n[Phase3] Joint finetune, epochs={epochs_joint}, lr={lr_joint}, "
            f"weights=({w_coarse:.2f},{w_stage2:.2f},{w_refined:.2f}), jitter(mean)={jitter_mean:.4f}, "
            f"mix_prob={mix_prob_joint:.2f}"
        )
        ref.set_requires_grad(model.stage1, True)
        ref.set_requires_grad(model.stage2, True)
        opt = torch.optim.Adam(model.parameters(), lr=lr_joint)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_joint, eta_min=2e-6)

        for ep in range(1, int(epochs_joint) + 1):
            global_epoch += 1
            model.train()
            acc_total, acc_c, acc_s2, acc_r = 0.0, 0.0, 0.0, 0.0

            for pc, gt in loader:
                pc_a, gt_a = base.augment_batch(pc, gt, device)
                opt.zero_grad()
                out = model(
                    pc_a,
                    gt_centers=gt_a,
                    mix_prob=mix_prob_joint,
                    jitter_std=jitter_joint,
                    detach_coarse_for_crop=False,
                    detach_stage1_feat_for_s2=False,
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
            train_total = acc_total / max(1, len(loader))
            cur_val_mm = maybe_eval_and_track("joint", ep, train_total=train_total)
            if ep % 20 == 0 or ep == int(epochs_joint):
                denom = max(1, len(loader))
                val_part = f" val={cur_val_mm:.3f}" if cur_val_mm is not None else ""
                print(
                    f"  ep{ep:3d}  total={train_total:.5f}  coarse={acc_c/denom:.5f}  "
                    f"s2={acc_s2/denom:.5f}  refined={acc_r/denom:.5f}{val_part}"
                )

    if best_state_by_val is not None:
        model.load_state_dict(best_state_by_val)

    return {
        "training_scheme": "serial_staged",
        "phase_epochs": {
            "warmup": int(epochs_warmup),
            "stage2": int(epochs_stage2),
            "joint": int(epochs_joint),
            "total": int(global_epoch),
        },
        "lr": {
            "warmup": float(lr_warmup),
            "stage2": float(lr_stage2),
            "joint": float(lr_joint),
        },
        "mix_prob": {
            "stage2": float(mix_prob_stage2),
            "joint": float(mix_prob_joint),
        },
        "jitter": {
            "stage2": float(jitter_stage2) if np.isscalar(jitter_stage2) else [float(x) for x in jitter_stage2],
            "joint": float(jitter_joint) if np.isscalar(jitter_joint) else [float(x) for x in jitter_joint],
        },
        "best_epoch_by_train_total": int(best_epoch_train) if best_epoch_train > 0 else None,
        "best_train_total": float(best_train_total) if best_epoch_train > 0 else None,
        "best_epoch_by_val_softargmax": int(best_epoch_val) if best_epoch_val > 0 else None,
        "best_val_softargmax_mm": float(best_val_mm) if best_epoch_val > 0 else None,
        "best_phase_by_val_softargmax": best_phase,
        "best_phase_epoch_by_val_softargmax": int(best_phase_epoch) if best_phase_epoch is not None else None,
        "restored_best_val_weights": bool(best_state_by_val is not None),
    }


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
        f"cv_seed={args.cv_seed} | sigma={args.sigma} | conditioning=ENABLED | serial staged"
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
    assert len(train_patients) == 80, f"Expected 80 train patients under fixed paper protocol, got {len(train_patients)}"
    assert len(test_patients) == 20, f"Expected 20 test patients under fixed paper protocol, got {len(test_patients)}"
    assert len(Xtr) == 160, f"Expected 160 train scans under fixed paper protocol, got {len(Xtr)}"
    assert len(Xte) == 40, f"Expected 40 test scans under fixed paper protocol, got {len(Xte)}"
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
    max_total_epochs = int(args.epochs_warmup + args.epochs_stage2 + args.epochs_joint)
    for i, (tr_loc, val_loc) in enumerate(inner_folds, start=1):
        inner_no = i + fold_offset
        inner_tag = f"{run_name}_inner{inner_no}"
        Xtr_sub, Ytr_sub = Xtr[tr_loc], Ytr[tr_loc]
        Xva, Yva, Sva = Xtr[val_loc], Ytr[val_loc], Str[val_loc]
        model_path = os.path.join(run_dir, f"{inner_tag}.pth")

        print(f"\n  [Inner {inner_no}/{n_inner}] train={len(Xtr_sub)} val={len(Xva)}")
        model = build_model(args)
        train_serial_info = None
        radii_s2 = [float(ref.RADIUS_MIN_BY_LM.get(lm, ref.RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
        jitter_s2 = [float(args.jitter_stage2)] * N_LANDMARKS

        if args.eval_only or (args.resume and os.path.exists(model_path)):
            if not os.path.exists(model_path):
                print(f"[skip] model not found: {model_path}")
                continue
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            train_serial_info = ckpt.get("train_serial", None)
            if args.resume and not args.eval_only:
                print(f"[resume] loaded existing inner model -> {model_path}")
        else:
            train_loader = ref.make_loader(Xtr_sub, Ytr_sub, batch_size=args.batch_size, shuffle=True)
            print("\n[Stage2 patch params] fixed floor radii (same policy as C01)")
            print(f"  {'landmark':<12} {'jitter':>9} {'radius':>9}")
            print("  " + "-" * 36)
            for k, lm in enumerate(LANDMARK_NAMES):
                print(f"  {lm:<12} {jitter_s2[k]:>9.4f} {radii_s2[k]:>9.4f}")
            with torch.no_grad():
                model.radii.copy_(torch.tensor(radii_s2, dtype=model.radii.dtype, device=model.radii.device))

            coarse_tr, _ = ref.predict_unified(model, Xtr_sub, batch_size=args.eval_batch_size)
            base.print_coverage(Xtr_sub, Ytr_sub, coarse_tr, radii_s2, tag=f"train {inner_tag}")

            train_serial_info = train_serial_staged_with_val(
                model,
                train_loader,
                epochs_warmup=args.epochs_warmup,
                epochs_stage2=args.epochs_stage2,
                epochs_joint=args.epochs_joint,
                lr_warmup=args.lr_warmup,
                lr_stage2=args.lr_stage2,
                lr_joint=args.lr_joint,
                sigma=args.sigma,
                jitter_stage2=args.jitter_stage2,
                jitter_joint=args.jitter_joint,
                mix_prob_stage2=args.mix_prob_stage2,
                mix_prob_joint=args.mix_prob_joint,
                w_coarse=args.w_coarse,
                w_stage2=args.w_stage2,
                w_refined=args.w_refined,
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
                    "use_conditioning": True,
                    "training_scheme": "serial_staged",
                    "train_serial": train_serial_info,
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
        if train_serial_info is not None and train_serial_info.get("best_val_softargmax_mm") is not None:
            val_mm = float(train_serial_info["best_val_softargmax_mm"])
        else:
            val_mm = ref.val_softargmax_mm(model, Xva, Yva, Sva, batch_size=args.eval_batch_size)
        print(f"  [Inner {inner_no}] val_softargmax_mean={val_mm:.3f} mm")
        inner_cv_records.append(
            {
                "inner_fold": int(inner_no),
                "val_softargmax_mean_mm": float(val_mm),
                "best_epoch_by_val_softargmax": (
                    int(train_serial_info["best_epoch_by_val_softargmax"])
                    if train_serial_info is not None
                    and train_serial_info.get("best_epoch_by_val_softargmax") is not None
                    else None
                ),
                "best_phase_by_val_softargmax": (
                    train_serial_info.get("best_phase_by_val_softargmax")
                    if train_serial_info is not None
                    else None
                ),
                "model_path": model_path,
                "train_serial": train_serial_info,
            }
        )

    if not inner_cv_records:
        return None

    val_vals = [r["val_softargmax_mean_mm"] for r in inner_cv_records]
    train_epoch_candidates = [
        int(r["train_serial"]["best_epoch_by_val_softargmax"])
        for r in inner_cv_records
        if r.get("train_serial") is not None
        and r["train_serial"].get("best_epoch_by_val_softargmax") is not None
    ]
    assert len(train_epoch_candidates) == len(inner_cv_records), (
        "Missing val-based epoch selection in one or more inner folds. "
        "C02 final protocol must select epochs by validation soft-argmax only."
    )
    selected_epochs = int(np.median(train_epoch_candidates)) if train_epoch_candidates else max_total_epochs
    selected_phase_epochs = phase_budget_from_total(selected_epochs, args)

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
        "training_scheme": "serial_staged",
        "inner_cv": {
            "val_softargmax_mean_mm": {
                "mean": float(np.mean(val_vals)),
                "std": float(np.std(val_vals)),
            },
            "selected_epochs": int(selected_epochs),
            "selected_phase_epochs": selected_phase_epochs,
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
    final_serial_info = None
    radii_s2 = [float(ref.RADIUS_MIN_BY_LM.get(lm, ref.RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
    jitter_s2 = [float(args.jitter_stage2)] * N_LANDMARKS

    if args.eval_only or (args.resume and os.path.exists(final_model_path)):
        if not os.path.exists(final_model_path):
            print(f"[skip] final model not found: {final_model_path}")
            return None
        ckpt = torch.load(final_model_path, map_location=device, weights_only=False)
        final_model.load_state_dict(ckpt["model"])
        final_serial_info = ckpt.get("train_serial", None)
        if args.resume and not args.eval_only:
            print(f"[resume] loaded existing final model -> {final_model_path}")
    else:
        train_loader_full = ref.make_loader(Xtr, Ytr, batch_size=args.batch_size, shuffle=True)
        with torch.no_grad():
            final_model.radii.copy_(torch.tensor(radii_s2, dtype=final_model.radii.dtype, device=final_model.radii.device))

        coarse_full_pre, _ = ref.predict_unified(final_model, Xtr, batch_size=args.eval_batch_size)
        base.print_coverage(Xtr, Ytr, coarse_full_pre, radii_s2, tag=f"full-train {run_name}")

        final_serial_info = train_serial_staged_with_val(
            final_model,
            train_loader_full,
            epochs_warmup=selected_phase_epochs["warmup"],
            epochs_stage2=selected_phase_epochs["stage2"],
            epochs_joint=selected_phase_epochs["joint"],
            lr_warmup=args.lr_warmup,
            lr_stage2=args.lr_stage2,
            lr_joint=args.lr_joint,
            sigma=args.sigma,
            jitter_stage2=args.jitter_stage2,
            jitter_joint=args.jitter_joint,
            mix_prob_stage2=args.mix_prob_stage2,
            mix_prob_joint=args.mix_prob_joint,
            w_coarse=args.w_coarse,
            w_stage2=args.w_stage2,
            w_refined=args.w_refined,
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
                "training_scheme": "serial_staged",
                "selected_epochs_from_inner_cv": int(selected_epochs),
                "selected_phase_epochs_from_inner_cv": selected_phase_epochs,
                "train_serial": final_serial_info,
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
    final_results["selected_phase_epochs_from_inner_cv"] = selected_phase_epochs
    final_results["inner_cv_summary_path"] = inner_summary_path
    final_results["use_conditioning"] = True
    final_results["training_scheme"] = "serial_staged"
    if final_serial_info is not None:
        final_results["train_serial"] = final_serial_info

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
        "selected_phase_epochs": selected_phase_epochs,
        "use_conditioning": True,
        "training_scheme": "serial_staged",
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
    ap.add_argument("--epochs-warmup", type=int, default=120)
    ap.add_argument("--epochs-stage2", type=int, default=120)
    ap.add_argument("--epochs-joint", type=int, default=80)
    ap.add_argument("--lr-warmup", type=float, default=3e-4)
    ap.add_argument("--lr-stage2", type=float, default=1e-3)
    ap.add_argument("--lr-joint", type=float, default=1e-4)
    ap.add_argument("--mix-prob-stage2", type=float, default=0.5)
    ap.add_argument("--mix-prob-joint", type=float, default=0.2)
    ap.add_argument("--jitter-stage2", type=float, default=base.CENTER_JITTER)
    ap.add_argument("--jitter-joint", type=float, default=base.CENTER_JITTER)
    ap.add_argument("--w-coarse", type=float, default=ref.W_COARSE)
    ap.add_argument("--w-stage2", type=float, default=ref.W_STAGE2)
    ap.add_argument("--w-refined", type=float, default=ref.W_REFINED)
    ap.add_argument("--train-fold", type=int, default=None, help="run only one inner fold (1-based)")
    ap.add_argument("--exp-id", type=str, default=EXP_ID)
    ap.add_argument("--exp-name", type=str, default=EXP_NAME)
    ap.add_argument("--test-fraction", type=float, default=TEST_FRACTION)
    return ap


def main():
    args = build_argparser().parse_args()
    print(f"[Config] exp_id={args.exp_id} exp_name={args.exp_name}")
    print("[Config] Stage1 backbone = PT")
    print("[Config] Stage2 conditioning = ENABLED (C02 ablation)")
    print("[Config] training = serial staged (warmup -> stage2 -> joint)")
    print(f"[Config] split_seed={args.split_seed} cv_seed={args.cv_seed}")
    print(
        f"[Config] phase epochs warmup/stage2/joint={args.epochs_warmup}/{args.epochs_stage2}/{args.epochs_joint} "
        f"lr={args.lr_warmup}/{args.lr_stage2}/{args.lr_joint}"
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