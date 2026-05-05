"""
V1 Inner-Fold 训练脚本（独立封装，不修改原始脚本）

用法：
    python scripts/training/train_v1_inner_fold.py --inner-fold 1
    python scripts/training/train_v1_inner_fold.py --inner-fold 2
    ...

原理：
  - 直接复用原始 train_heatmap_joint_unified_flip_v1_kfold.py 的所有模型/训练逻辑
  - 在调用 run_one_seed 之前，对 train_idx 做内层 K 折切分（排除第 K 折作为 val）
  - 模型保存为  models/joint_unified_v1_inner{K}_seed{seed}_sigma{sigma}.pth
"""

import sys
import os
import argparse
import numpy as np

# ── 路径设置 ──────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(os.path.dirname(_HERE))

sys.path.insert(0, os.path.join(_PROJECT, "pointnet2_ops_lib"))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _PROJECT)

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ── 导入原始脚本（不改动其源码）──────────────────────────────────────────────
import train_heatmap_joint_unified_flip_v1_kfold as v1_orig
from train_heatmap_joint_unified_flip_v1_kfold import COND_DIM, COND_DROPOUT

from sklearn.model_selection import KFold


def run_inner_fold(inner_fold: int, inner_splits: int, base_args):
    """
    在原始 run_one_seed 的基础上，对 train_idx 做内层 K 折切分，
    只训练第 inner_fold 个子集，保存为独立 .pth 文件。
    """
    seed = base_args.seed
    sigma = base_args.sigma

    # 复用原始脚本的数据加载
    import train_heatmap_joint_flip_v3 as base_data
    X, Y, scales, names, full_clouds, triangles = base_data.load_data()

    # ── 外层 holdout（与原始完全相同）──────────────────────────────────────────
    rng = np.random.RandomState(seed)
    n_total = len(X)
    n_test = max(1, int(n_total * 0.20))
    test_idx = rng.choice(n_total, n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(n_total), test_idx)

    # ── 内层 K 折切分 ──────────────────────────────────────────────────────────
    kf = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    inner_folds = list(kf.split(train_idx))

    if inner_fold < 1 or inner_fold > len(inner_folds):
        raise ValueError(f"--inner-fold 必须为 1..{len(inner_folds)}，当前值: {inner_fold}")

    inner_tr_local, inner_val_local = inner_folds[inner_fold - 1]
    train_idx_inner = train_idx[inner_tr_local]

    print(f"\n{'#'*70}")
    print(f"  V1 INNER FOLD TRAINING")
    print(f"  SEED={seed}  SIGMA={sigma}  INNER_FOLD={inner_fold}/{inner_splits}")
    print(f"  Inner train: {len(train_idx_inner)}  Inner val: {len(inner_val_local)}")
    print(f"  Holdout test: {len(test_idx)}")
    print(f"{'#'*70}\n")

    # ── 修改 tag 和 model_path，其余全部走原始逻辑 ────────────────────────────
    # 临时 patch：替换 run_one_seed 里对 train_idx 的赋值
    # 方式：直接对原始脚本里的 X/Y/scales 做子集，然后调用训练函数
    Xtr = X[train_idx_inner]
    Ytr = Y[train_idx_inner]
    Str = scales[train_idx_inner]
    Xte = X[test_idx]
    Yte = Y[test_idx]
    Ste = scales[test_idx]
    full_clouds_te = [full_clouds[i] for i in test_idx]
    triangles_te = [triangles[i] for i in test_idx] if triangles else None

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    # 从原始脚本引入所有需要的类和函数
    from train_heatmap_joint_unified_flip_v1_kfold import (
        UnifiedCoarseFineNet,
        predict_unified,
        train_phase_warmup,
        train_stage1_kfold_select_epoch,
        retrain_stage1_full,
        train_phase_stage2,
        train_stage2_kfold_select_epoch,
        train_phase_joint,
        evaluate_unified,
        estimate_stage2_patch_params,
        RADIUS_MIN_BY_LM,
        RADIUS_MIN_DEFAULT,
        LANDMARK_NAMES,
        EPOCHS_WARMUP,
        EPOCHS_STAGE2,
        EPOCHS_JOINT,
        LR_WARMUP,
        LR_STAGE2,
        LR_JOINT,
        W_COARSE,
        W_STAGE2,
        W_REFINED,
        BATCH_SIZE,
        COND_DIM,
        COND_DROPOUT,
        make_loader,
    )
    import train_heatmap_joint_flip_v3 as base

    tag = f"v1_inner{inner_fold}_seed{seed}_sigma{sigma}"
    model_path = os.path.join(base.MODELS_DIR, f"joint_unified_{tag}.pth")

    init_radii = [float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
    model = UnifiedCoarseFineNet(
        radii=init_radii,
        sigma=sigma,
        patch_points=base_args.patch_points,
        s2_dropout=base.DROPOUT_S2,
        cond_dim=base_args.cond_dim,
        cond_dropout=base_args.cond_dropout,
        use_conditioning=not base_args.disable_conditioning,
    ).to(base.device)

    mix_prob_s2    = base_args.mix_prob_s2
    mix_prob_joint = base_args.mix_prob_joint
    jitter_min     = base_args.jitter_min

    # ── Phase 1: Warmup ──────────────────────────────────────────────────────
    loader_tr = make_loader(Xtr, Ytr, BATCH_SIZE, shuffle=True)
    train_phase_warmup(model, loader_tr, EPOCHS_WARMUP, LR_WARMUP)

    # ── Phase 2: Stage1 K-fold epoch selection ───────────────────────────────
    best_ep_s1 = train_stage1_kfold_select_epoch(
        Xtr, Ytr, Str,
        k_splits=base_args.kfold_splits,
        epochs=base_args.kfold_epochs,
        lr=LR_WARMUP,
        random_state=seed,
    )
    retrain_stage1_full(model, Xtr, Ytr, best_ep_s1, LR_WARMUP, BATCH_SIZE)

    # ── Phase 3: Estimate Stage2 patch params ────────────────────────────────
    coarse_tr, _ = predict_unified(model, Xtr)
    jitter_std, radii = estimate_stage2_patch_params(coarse_tr, Ytr, tag=tag)
    model.stage2_patch_radii = radii.tolist()
    model.stage2_jitter_std  = jitter_std.tolist()
    jitter_std_use = np.maximum(jitter_min, jitter_std)

    # ── Phase 4: Stage2 K-fold epoch selection ───────────────────────────────
    best_ep_s2 = train_stage2_kfold_select_epoch(
        model, Xtr, Ytr, Str,
        k_splits=base_args.kfold_splits,
        epochs=base_args.s2_kfold_epochs,
        lr=LR_STAGE2,
        sigma=sigma,
        jitter_std=jitter_std_use,
        mix_prob=mix_prob_s2,
        random_state=seed,
    )
    train_phase_stage2(
        model, loader_tr, best_ep_s2, LR_STAGE2,
        sigma=sigma, jitter_std=jitter_std_use, mix_prob=mix_prob_s2,
    )

    # ── Phase 5: Joint fine-tune ──────────────────────────────────────────────
    train_phase_joint(
        model, loader_tr, EPOCHS_JOINT, LR_JOINT,
        sigma=sigma, jitter_std=jitter_std_use, mix_prob=mix_prob_joint,
        w_coarse=W_COARSE, w_stage2=W_STAGE2, w_refined=W_REFINED,
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    torch.save({
        "model": model.state_dict(),
        "config": {
            "seed": seed,
            "sigma": sigma,
            "patch_points": base_args.patch_points,
            "cond_dim": base_args.cond_dim,
            "cond_dropout": base_args.cond_dropout,
            "disable_conditioning": base_args.disable_conditioning,
            "inner_fold": inner_fold,
            "inner_splits": inner_splits,
        },
        "stage2_patch_params": {
            "radii":  radii.tolist(),
            "jitter": jitter_std.tolist(),
        },
        "best_epoch_s1": best_ep_s1,
        "best_epoch_s2": best_ep_s2,
        "tag": tag,
    }, model_path)
    print(f"\n[Saved] {model_path}")

    # ── Evaluate on holdout ───────────────────────────────────────────────────
    evaluate_unified(model, Xte, Yte, Ste, full_clouds_te, triangles_te, tag=tag)


def main():
    ap = argparse.ArgumentParser(
        description="V1 Inner-Fold 训练（独立封装，不修改原始脚本）"
    )
    ap.add_argument("--inner-fold",    type=int,   required=True,
                    help="内层折编号 1..N（被排除的折）")
    ap.add_argument("--inner-splits",  type=int,   default=5,
                    help="内层折总数（默认 5）")
    # ── 与原始脚本一致的超参数 ──────────────────────────────────────────────
    ap.add_argument("--backbone",      type=str,   default="pt")
    ap.add_argument("--seed",          type=int,   default=42)
    ap.add_argument("--sigma",         type=float, default=0.05)
    ap.add_argument("--patch-points",  type=int,   default=512)
    ap.add_argument("--kfold-splits",  type=int,   default=5)
    ap.add_argument("--kfold-epochs",  type=int,   default=300)
    ap.add_argument("--s2-kfold-epochs", type=int, default=300)
    ap.add_argument("--mix-prob-s2",   type=float, default=0.3)
    ap.add_argument("--mix-prob-joint",type=float, default=0.2)
    ap.add_argument("--jitter-min",    type=float, default=0.05)
    ap.add_argument("--cond-dim",      type=int,   default=COND_DIM)
    ap.add_argument("--cond-dropout",  type=float, default=COND_DROPOUT)
    ap.add_argument("--disable-conditioning", action="store_true")

    args = ap.parse_args()

    # 设置 backbone
    import train_heatmap_joint_flip_v3 as base
    base._S1_BACKBONE = args.backbone
    print(f"[Config] backbone = {base._S1_BACKBONE}")
    print(f"[Config] inner_fold = {args.inner_fold}/{args.inner_splits}")
    print(f"[Config] seed={args.seed}  sigma={args.sigma}  patch_points={args.patch_points}")

    run_inner_fold(args.inner_fold, args.inner_splits, args)


if __name__ == "__main__":
    main()
