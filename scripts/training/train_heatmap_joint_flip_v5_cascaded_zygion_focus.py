"""
Zygion-focused variant of train_heatmap_joint_flip_v5_cascaded.py
================================================================

What is changed relative to the base cascaded v5 script:
1. Wider PN++ receptive field (analogue of larger Stage2 patch radius)
2. Higher zygion loss weight (default x2)
3. Stronger lateral/yaw rotation augmentation
4. 100% mirrored exposure via dual-view flip augmentation
5. Dynamic hard-example oversampling driven by zygion EMA loss
6. Warmup + cosine schedule to reduce training oscillation

Notes:
- The original cascaded v5 has no explicit Stage2 local patch extraction, so the
  "patch radius" idea is approximated here by scaling PN++ SA radii.
- Epoch default remains 400 because the base script is already at 400 epochs.
- Base LR is already 3e-4 (< 5e-4), so this variant keeps a low-LR regime and
  adds warmup rather than increasing the LR.
"""

import argparse
import copy
import json
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import train_heatmap_joint_flip_v5_cascaded as base


device = base.device
ZYGION_IDXS = [base.LANDMARK_NAMES.index("zygion_r"), base.LANDMARK_NAMES.index("zygion_l")]
ALARE_SWAP = (5, 6)
ZYGION_SWAP = (7, 8)


class FocusedPointNet2ConditionedBackbone(nn.Module):
    """PN++ backbone with widened SA radii to mimic larger local context."""

    SA1_NSAMPLES = [16, 32, 64]
    SA2_NSAMPLES = [32, 64, 128]

    def __init__(self, pt_feat_dim: int, cond_dim: int = 128, radius_scale: float = 1.6):
        super().__init__()
        self.radius_scale = float(radius_scale)
        self.cond_proj = nn.Sequential(
            nn.Linear(pt_feat_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.ReLU(inplace=True),
        )
        c = cond_dim
        sa1_radii = [0.05 * self.radius_scale, 0.10 * self.radius_scale, 0.20 * self.radius_scale]
        sa2_radii = [0.10 * self.radius_scale, 0.20 * self.radius_scale, 0.40 * self.radius_scale]
        self.sa1 = base._SAMsgWrapper(
            npoint=1024,
            radii=sa1_radii,
            nsamples=self.SA1_NSAMPLES,
            mlps=[[c, 32, 32, 64], [c, 64, 64, 128], [c, 64, 96, 128]],
            use_xyz=True,
        )
        self.sa2 = base._SAMsgWrapper(
            npoint=256,
            radii=sa2_radii,
            nsamples=self.SA2_NSAMPLES,
            mlps=[[320, 64, 64, 128], [320, 128, 128, 256], [320, 128, 128, 256]],
            use_xyz=True,
        )
        self.out_dim = 640

    def forward(self, x: torch.Tensor, pt_global_feat: torch.Tensor):
        bsz, _, n_pts = x.shape
        xyz = x[:, :3, :].transpose(1, 2).contiguous()
        cond = self.cond_proj(pt_global_feat)
        cond_pts = cond.unsqueeze(2).expand(-1, -1, n_pts).contiguous()
        xyz1, feat1 = self.sa1(xyz, cond_pts)
        xyz2, feat2 = self.sa2(xyz1, feat1)
        return xyz1, feat1, feat2.max(dim=2)[0]


class ZygionFocusedCascadedLandmarkNet(base.CascadedLandmarkNet):
    def __init__(
        self,
        n_landmarks: int = 9,
        pt_dims=(64, 128, 256),
        pt_n_pts=(2048, 512, 128),
        pt_k: int = 16,
        pt_pre_fps: int = 4096,
        pn2_cond_dim: int = 128,
        pn2_radius_scale: float = 1.6,
    ):
        super().__init__(
            n_landmarks=n_landmarks,
            pt_dims=pt_dims,
            pt_n_pts=pt_n_pts,
            pt_k=pt_k,
            pt_pre_fps=pt_pre_fps,
            pn2_cond_dim=pn2_cond_dim,
        )
        self.pn2 = FocusedPointNet2ConditionedBackbone(
            pt_feat_dim=self.pt_encoder.out_dim,
            cond_dim=pn2_cond_dim,
            radius_scale=pn2_radius_scale,
        )


class IndexedTensorDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, idx):
        return int(idx), self.x[idx], self.y[idx]


def _build_landmark_weights(zygion_weight: float) -> torch.Tensor:
    w = torch.ones(base.N_LANDMARKS, dtype=torch.float32, device=device)
    for idx in ZYGION_IDXS:
        w[idx] = float(zygion_weight)
    return w / w.mean()


def _flip_lr(pc_xyz: torch.Tensor, lbl: torch.Tensor):
    pc_f = pc_xyz.clone()
    lbl_f = lbl.clone()
    pc_f[:, :, 0] = -pc_f[:, :, 0]
    lbl_f[:, :, 0] = -lbl_f[:, :, 0]
    a, b = ALARE_SWAP
    lbl_f[:, [a, b]] = lbl_f[:, [b, a]]
    a, b = ZYGION_SWAP
    lbl_f[:, [a, b]] = lbl_f[:, [b, a]]
    return pc_f, lbl_f


def augment_batch_focus(pc, lbl, dev, args):
    """Stronger yaw augmentation + optional dual-view flip."""
    pc = pc.to(dev)
    lbl = lbl.to(dev)
    bsz, _, n_pts = pc.shape
    pc_xyz = pc.transpose(1, 2).contiguous()

    yaw = (torch.rand(bsz, 1, 1, device=dev) * 2.0 - 1.0) * np.deg2rad(args.yaw_deg)
    if args.hard_yaw_prob > 0:
        hard_mask = torch.rand(bsz, device=dev) < args.hard_yaw_prob
        if hard_mask.any():
            yaw_hard = (torch.rand(int(hard_mask.sum()), 1, 1, device=dev) * 2.0 - 1.0) * np.deg2rad(args.hard_yaw_deg)
            yaw[hard_mask] = yaw_hard

    c, s = torch.cos(yaw), torch.sin(yaw)
    rot = torch.zeros(bsz, 3, 3, device=dev)
    rot[:, 0, 0] = c.flatten()
    rot[:, 0, 1] = -s.flatten()
    rot[:, 1, 0] = s.flatten()
    rot[:, 1, 1] = c.flatten()
    rot[:, 2, 2] = 1.0

    pc_r = torch.bmm(pc_xyz, rot)
    lbl_r = torch.bmm(
        lbl.reshape(bsz * base.N_LANDMARKS, 1, 3),
        rot.repeat_interleave(base.N_LANDMARKS, dim=0),
    ).reshape(bsz, base.N_LANDMARKS, 3)

    sc = torch.rand(bsz, 1, 1, device=dev) * (2.0 * args.scale_jitter) + (1.0 - args.scale_jitter)
    pc_r = pc_r * sc
    lbl_r = lbl_r * sc.squeeze(-1).unsqueeze(-1)

    sh = torch.rand(bsz, 1, 3, device=dev) * (2.0 * args.translation_jitter) - args.translation_jitter
    pc_r = pc_r + sh
    lbl_r = lbl_r + sh.squeeze(1).unsqueeze(1)

    if args.noise_std > 0:
        pc_r = pc_r + torch.randn(bsz, n_pts, 3, device=dev) * args.noise_std

    if bool(args.dual_view_flip):
        pc_f, lbl_f = _flip_lr(pc_r, lbl_r)
        pc_r = torch.cat([pc_r, pc_f], dim=0)
        lbl_r = torch.cat([lbl_r, lbl_f], dim=0)
    elif args.flip_prob > 0:
        fi = (torch.rand(bsz, device=dev) < args.flip_prob).nonzero(as_tuple=True)[0]
        if len(fi):
            pc_f, lbl_f = _flip_lr(pc_r[fi], lbl_r[fi])
            pc_r[fi] = pc_f
            lbl_r[fi] = lbl_f

    return pc_r.transpose(1, 2).contiguous(), lbl_r


def make_loader(x, y, batch_size, shuffle, sample_weights: Optional[np.ndarray] = None):
    ds = IndexedTensorDataset(x, y)
    if sample_weights is not None:
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(ds),
            replacement=True,
        )
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def _compute_total_loss(output, gt, sigma: float, lambda_h: float, landmark_weights: torch.Tensor):
    coords = output["coords"]
    scores = output["scores"]
    xyz1 = output["xyz1"]

    coord_per_landmark = F.smooth_l1_loss(coords, gt, reduction="none").mean(dim=-1)
    loss_coord = (coord_per_landmark * landmark_weights.unsqueeze(0)).mean()

    heat_losses = []
    if lambda_h > 0.0:
        for k in range(base.N_LANDMARKS):
            heat_losses.append(base.gaussian_heatmap_kl(scores[k], xyz1, gt[:, k, :], sigma))
        heat_vec = torch.stack(heat_losses)
        loss_h = (heat_vec * landmark_weights).mean()
    else:
        loss_h = torch.zeros(1, device=gt.device).squeeze()

    total = loss_coord + lambda_h * loss_h
    return total, loss_coord, loss_h


@torch.no_grad()
def _validate(model, loader, sigma: float, lambda_h: float, landmark_weights: torch.Tensor):
    model.eval()
    acc = 0.0
    acc_coord = 0.0
    acc_h = 0.0
    n = max(1, len(loader))
    for _, pc, gt in loader:
        pc = pc.to(device)
        gt = gt.to(device)
        output = model(pc)
        total, coord, heat = _compute_total_loss(output, gt, sigma, lambda_h, landmark_weights)
        acc += total.item()
        acc_coord += coord.item()
        acc_h += heat.item()
    return {"total": acc / n, "coord": acc_coord / n, "heat": acc_h / n}


def _build_scheduler(opt, epochs: int, warmup_epochs: int, warmup_start_factor: float):
    warmup_epochs = max(0, min(int(warmup_epochs), max(0, epochs - 1)))
    if warmup_epochs <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=base.LR_MIN)
    warm = torch.optim.lr_scheduler.LinearLR(
        opt,
        start_factor=float(warmup_start_factor),
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(1, epochs - warmup_epochs),
        eta_min=base.LR_MIN,
    )
    return torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warm, cos], milestones=[warmup_epochs])


def _init_sample_weights(y: np.ndarray, oversample_alpha: float, max_sample_weight: float) -> np.ndarray:
    zyg = y[:, ZYGION_IDXS, :]
    width = np.linalg.norm(zyg[:, 0, :] - zyg[:, 1, :], axis=1)
    width = width / max(width.mean(), 1e-8)
    weights = 1.0 + oversample_alpha * np.clip(width - 1.0, 0.0, None)
    return np.clip(weights.astype(np.float64), 1.0, max_sample_weight)


def _update_sampler_weights(loader, ema_hardness: np.ndarray, epoch_sum: np.ndarray, epoch_cnt: np.ndarray,
                            oversample_alpha: float, ema_momentum: float, max_sample_weight: float):
    if not isinstance(loader.sampler, WeightedRandomSampler):
        return ema_hardness

    seen = epoch_cnt > 0
    if seen.any():
        obs = np.zeros_like(ema_hardness, dtype=np.float64)
        obs[seen] = epoch_sum[seen] / np.maximum(epoch_cnt[seen], 1.0)
        ema_hardness[seen] = ema_momentum * ema_hardness[seen] + (1.0 - ema_momentum) * obs[seen]

    norm = ema_hardness / max(float(np.mean(ema_hardness)), 1e-8)
    weights = 1.0 + oversample_alpha * np.clip(norm - 1.0, 0.0, None)
    weights = np.clip(weights, 1.0, max_sample_weight)
    loader.sampler.weights = torch.as_tensor(weights, dtype=torch.double)
    return ema_hardness


def train(model, train_loader, epochs: int, lr: float, tag: str, args, sigma: float, lambda_h: float,
          val_loader=None, patience: int = 40, min_delta: float = 1e-4):
    landmark_weights = _build_landmark_weights(args.zygion_weight)
    print(
        f"\n[Train-ZF] epochs={epochs} lr={lr} sigma={sigma} λ_h={lambda_h} "
        f"zygion_w={args.zygion_weight} radius_scale={args.pn2_radius_scale} "
        f"dual_flip={bool(args.dual_view_flip)} hard_mining={bool(args.hard_mining)} tag={tag}"
    )

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = _build_scheduler(opt, epochs, args.warmup_epochs, args.warmup_start_factor)

    best_metric = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0

    ema_hardness = None
    if bool(args.hard_mining) and isinstance(train_loader.sampler, WeightedRandomSampler):
        ema_hardness = np.asarray(train_loader.sampler.weights.cpu().numpy(), dtype=np.float64)

    for ep in range(1, epochs + 1):
        model.train()
        acc = 0.0
        acc_coord = 0.0
        acc_h = 0.0
        epoch_sum = np.zeros(len(train_loader.dataset), dtype=np.float64)
        epoch_cnt = np.zeros(len(train_loader.dataset), dtype=np.float64)

        for sample_idx, pc, gt in train_loader:
            orig_bsz = int(sample_idx.shape[0])
            pc_a, gt_a = augment_batch_focus(pc, gt, device, args)
            opt.zero_grad()
            output = model(pc_a)
            loss, loss_coord, loss_h = _compute_total_loss(output, gt_a, sigma, lambda_h, landmark_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            acc += loss.item()
            acc_coord += loss_coord.item()
            acc_h += loss_h.item()

            if ema_hardness is not None:
                z_coords = output["coords"][:, ZYGION_IDXS, :]
                z_gt = gt_a[:, ZYGION_IDXS, :]
                z_err = torch.linalg.norm(z_coords - z_gt, dim=-1).mean(dim=-1)
                if bool(args.dual_view_flip):
                    z_err = 0.5 * (z_err[:orig_bsz] + z_err[orig_bsz:orig_bsz * 2])
                else:
                    z_err = z_err[:orig_bsz]
                idx_np = sample_idx.cpu().numpy().astype(np.int64)
                epoch_sum[idx_np] += z_err.detach().cpu().numpy()
                epoch_cnt[idx_np] += 1.0

        sched.step()

        if ema_hardness is not None:
            ema_hardness = _update_sampler_weights(
                train_loader,
                ema_hardness,
                epoch_sum,
                epoch_cnt,
                oversample_alpha=args.oversample_alpha,
                ema_momentum=args.hard_ema_momentum,
                max_sample_weight=args.max_sample_weight,
            )

        tr_n = max(1, len(train_loader))
        tr_total = acc / tr_n
        tr_coord = acc_coord / tr_n
        tr_heat = acc_h / tr_n

        if val_loader is not None and len(val_loader) > 0:
            val_stats = _validate(model, val_loader, sigma, lambda_h, landmark_weights)
            monitor = val_stats["total"]
            msg = (
                f"  ep{ep:4d} lr={opt.param_groups[0]['lr']:.6f} tr_total={tr_total:.5f} "
                f"tr_coord={tr_coord:.5f} tr_heat={tr_heat:.5f} val_total={val_stats['total']:.5f}"
            )
        else:
            monitor = tr_total
            msg = (
                f"  ep{ep:4d} lr={opt.param_groups[0]['lr']:.6f} total={tr_total:.5f} "
                f"coord={tr_coord:.5f} heatmap={tr_heat:.5f}"
            )

        improved = monitor < (best_metric - min_delta)
        if improved:
            best_metric = monitor
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if ep % 25 == 0 or ep == 1 or ep == epochs or improved:
            if ema_hardness is not None:
                msg += f" hard_w(mean/max)={np.mean(ema_hardness):.3f}/{np.max(ema_hardness):.3f}"
            print(msg)

        if patience > 0 and bad_epochs >= patience:
            print(
                f"  [EarlyStop] no improvement for {patience} epochs. "
                f"best_epoch={best_epoch} best_metric={best_metric:.5f}"
            )
            break

    model.load_state_dict(best_state)
    print(f"  [Best] epoch={best_epoch} monitor={best_metric:.5f}")
    return model, {
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric),
        "stopped_early": bool(best_epoch < epochs),
        "zygion_weight": float(args.zygion_weight),
        "pn2_radius_scale": float(args.pn2_radius_scale),
        "dual_view_flip": bool(args.dual_view_flip),
        "hard_mining": bool(args.hard_mining),
    }


def run_one_seed(seed, x, y, scales, names, full_clouds, tris, args, eval_only=False):
    tag = f"seed{seed}_ep{args.epochs}"
    print(f"\n{'#' * 68}\n  SEED={seed}\n{'#' * 68}\n")

    rng = np.random.RandomState(seed)
    n_samples = len(x)
    n_test = max(1, int(round(n_samples * 0.20)))
    perm = rng.permutation(n_samples)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    if len(train_idx) == 0:
        return None

    xtr, ytr = x[train_idx], y[train_idx]
    xte, yte, ste = x[test_idx], y[test_idx], scales[test_idx]
    names_te = [names[i] for i in test_idx]
    clouds_te = [full_clouds[i] for i in test_idx]
    tris_te = [tris[i] for i in test_idx] if tris else None

    print(f"  holdout split: train={len(xtr)} test={len(xte)} (80/20)")

    inner_folds = base._make_kfold_indices(len(xtr), args.train_kfolds, seed + 1000)
    if args.train_fold is not None:
        fold_id = int(args.train_fold)
        if fold_id < 1 or fold_id > len(inner_folds):
            print(f"[skip] invalid --train-fold={fold_id}, valid range: 1..{len(inner_folds)}")
            return None
        inner_folds = [inner_folds[fold_id - 1]]
        fold_offset = fold_id - 1
    else:
        fold_offset = 0

    fold_results = []
    for i, (tr_idx_inner, val_idx_inner) in enumerate(inner_folds, start=1):
        inner_no = i + fold_offset
        inner_tag = f"{tag}_inner{inner_no}"
        xtr_sub, ytr_sub = xtr[tr_idx_inner], ytr[tr_idx_inner]
        xva, yva = xtr[val_idx_inner], ytr[val_idx_inner]
        print(f"\n  [Inner {inner_no}/{args.train_kfolds}] train={len(xtr_sub)} val={len(xva)} test={len(xte)}")

        model_path = os.path.join(base.MODELS_DIR, f"cascaded_v5_zygion_focus_{inner_tag}.pth")
        model = ZygionFocusedCascadedLandmarkNet(
            n_landmarks=base.N_LANDMARKS,
            pt_dims=tuple(args.pt_dims),
            pt_n_pts=tuple(args.pt_n_pts),
            pt_k=args.pt_k,
            pt_pre_fps=args.pt_pre_fps,
            pn2_cond_dim=args.pn2_cond_dim,
            pn2_radius_scale=args.pn2_radius_scale,
        ).to(device)

        train_info = None
        if eval_only:
            if not os.path.exists(model_path):
                print(f"[skip] model not found: {model_path}")
                continue
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
        else:
            sample_weights = _init_sample_weights(ytr_sub, args.oversample_alpha, args.max_sample_weight) if bool(args.hard_mining) else None
            train_loader = make_loader(xtr_sub, ytr_sub, batch_size=args.batch_size, shuffle=not bool(args.hard_mining), sample_weights=sample_weights)
            val_loader = make_loader(xva, yva, batch_size=args.batch_size, shuffle=False)
            model, train_info = train(
                model,
                train_loader,
                epochs=args.epochs,
                lr=args.lr,
                tag=inner_tag,
                args=args,
                sigma=args.sigma,
                lambda_h=args.lambda_h,
                val_loader=val_loader,
                patience=args.patience,
                min_delta=args.min_delta,
            )
            os.makedirs(base.MODELS_DIR, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": vars(args),
                    "seed": seed,
                    "split": "80_20_holdout",
                    "inner_fold": inner_no,
                    "train_info": train_info,
                },
                model_path,
            )
            print(f"[save] model -> {model_path}")

        res = base.evaluate(
            model,
            xte,
            yte,
            ste,
            clouds_te,
            tris_te,
            tag=inner_tag,
            sample_names_te=names_te,
            outlier_topk=args.outlier_topk,
        )
        res["seed"] = seed
        res["split"] = "80_20_holdout"
        res["inner_fold"] = inner_no
        if train_info is not None:
            res["train_info"] = train_info

        out_path = os.path.join(base.RESULTS_DIR, f"cascaded_v5_zygion_focus_eval_{inner_tag}.json")
        os.makedirs(base.RESULTS_DIR, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[save] eval -> {out_path}")
        fold_results.append(res)

    if not fold_results:
        return None

    print("\n" + "=" * 68)
    print(f"  Seed {seed} summary (80/20 outer + {len(fold_results)} inner folds)")
    print("=" * 68)
    for m in ["raw", "snap_mesh"]:
        vals = [r["overall"][m]["mean"] for r in fold_results]
        print(f"  {m:<15}  mean={np.mean(vals):.3f}  std={np.std(vals):.3f}  mm")

    per_landmark = {}
    for lm in base.LANDMARK_NAMES:
        raw_vals = [r["per_landmark"][lm]["raw"]["mean"] for r in fold_results]
        snap_vals = [r["per_landmark"][lm]["snap_mesh"]["mean"] for r in fold_results]
        per_landmark[lm] = {
            "raw": {"mean": float(np.mean(raw_vals)), "std": float(np.std(raw_vals))},
            "snap_mesh": {"mean": float(np.mean(snap_vals)), "std": float(np.std(snap_vals))},
        }

    seed_summary = {
        "seed": seed,
        "split": "80_20_holdout",
        "train_kfolds": len(fold_results),
        "overall": {
            "raw": {
                "mean": float(np.mean([r["overall"]["raw"]["mean"] for r in fold_results])),
                "std": float(np.std([r["overall"]["raw"]["mean"] for r in fold_results])),
            },
            "snap_mesh": {
                "mean": float(np.mean([r["overall"]["snap_mesh"]["mean"] for r in fold_results])),
                "std": float(np.std([r["overall"]["snap_mesh"]["mean"] for r in fold_results])),
            },
            "mse": {
                "raw": float(np.mean([r["overall"]["mse"]["raw"] for r in fold_results])),
                "snap_mesh": float(np.mean([r["overall"]["mse"]["snap_mesh"] for r in fold_results])),
            },
            "rmse": {
                "raw": float(np.mean([r["overall"]["rmse"]["raw"] for r in fold_results])),
                "snap_mesh": float(np.mean([r["overall"]["rmse"]["snap_mesh"] for r in fold_results])),
            },
        },
        "per_landmark": per_landmark,
        "inner_folds": [
            {
                "inner_fold": r["inner_fold"],
                "overall": r["overall"],
                "train_info": r.get("train_info", None),
            }
            for r in fold_results
        ],
    }
    out_sum = os.path.join(base.RESULTS_DIR, f"cascaded_v5_zygion_focus_holdout_innerkfold_summary_seed{seed}.json")
    with open(out_sum, "w", encoding="utf-8") as f:
        json.dump(seed_summary, f, indent=2, ensure_ascii=False)
    print(f"[save] seed summary -> {out_sum}")
    return seed_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--train-kfolds", type=int, default=5)
    ap.add_argument("--train-fold", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=base.NUM_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=base.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=base.LR)
    ap.add_argument("--outlier-topk", type=int, default=10)

    ap.add_argument("--pt-dims", type=int, nargs=3, default=[64, 128, 256])
    ap.add_argument("--pt-n-pts", type=int, nargs=3, default=[2048, 512, 128])
    ap.add_argument("--pt-k", type=int, default=16)
    ap.add_argument("--pt-pre-fps", type=int, default=4096)
    ap.add_argument("--pn2-cond-dim", type=int, default=128)
    ap.add_argument("--pn2-radius-scale", type=float, default=1.6,
                    help="Analogue of larger Stage2 local radius; scales PN++ SA radii")

    ap.add_argument("--sigma", type=float, default=base.SIGMA_DEFAULT)
    ap.add_argument("--lambda-h", type=float, default=base.LAMBDA_H)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--min-delta", type=float, default=1e-4)

    ap.add_argument("--zygion-weight", type=float, default=2.0)
    ap.add_argument("--yaw-deg", type=float, default=30.0)
    ap.add_argument("--hard-yaw-deg", type=float, default=40.0)
    ap.add_argument("--hard-yaw-prob", type=float, default=0.35)
    ap.add_argument("--scale-jitter", type=float, default=0.05)
    ap.add_argument("--translation-jitter", type=float, default=0.02)
    ap.add_argument("--noise-std", type=float, default=0.005)
    ap.add_argument("--dual-view-flip", type=int, default=1,
                    help="1: concatenate flipped copy of every sample during training")
    ap.add_argument("--flip-prob", type=float, default=1.0,
                    help="Used only when dual-view-flip=0")

    ap.add_argument("--hard-mining", type=int, default=1,
                    help="1: dynamic zygion hard-example oversampling")
    ap.add_argument("--oversample-alpha", type=float, default=2.0)
    ap.add_argument("--hard-ema-momentum", type=float, default=0.7)
    ap.add_argument("--max-sample-weight", type=float, default=4.0)

    ap.add_argument("--warmup-epochs", type=int, default=20)
    ap.add_argument("--warmup-start-factor", type=float, default=0.2)
    args = ap.parse_args()

    n_params = sum(
        p.numel() for p in ZygionFocusedCascadedLandmarkNet(
            pt_dims=tuple(args.pt_dims),
            pt_n_pts=tuple(args.pt_n_pts),
            pt_k=args.pt_k,
            pt_pre_fps=args.pt_pre_fps,
            pn2_cond_dim=args.pn2_cond_dim,
            pn2_radius_scale=args.pn2_radius_scale,
        ).parameters()
    )
    print(f"[Config] ZygionFocusedCascadedLandmarkNet params={n_params/1e6:.2f}M")
    print(f"         epochs={args.epochs} lr={args.lr} warmup={args.warmup_epochs}")
    print(f"         zygion_weight={args.zygion_weight} radius_scale={args.pn2_radius_scale}")
    print(f"         yaw={args.yaw_deg} hard_yaw={args.hard_yaw_deg} hard_prob={args.hard_yaw_prob}")
    print(f"         dual_view_flip={bool(args.dual_view_flip)} hard_mining={bool(args.hard_mining)}")

    x, y, scales, names, full_clouds, tris = base.load_data()
    seed_list = [args.seed] if args.seed is not None else base.SEEDS

    all_results = []
    for seed in seed_list:
        res = run_one_seed(seed, x, y, scales, names, full_clouds, tris, args, eval_only=args.eval_only)
        if res is not None:
            all_results.append(res)

    if len(all_results) > 1:
        summary = {
            "seeds": [r["seed"] for r in all_results],
            "metrics": {
                "raw": {
                    "mean": float(np.mean([r["overall"]["raw"]["mean"] for r in all_results])),
                    "std": float(np.std([r["overall"]["raw"]["mean"] for r in all_results])),
                },
                "snap_mesh": {
                    "mean": float(np.mean([r["overall"]["snap_mesh"]["mean"] for r in all_results])),
                    "std": float(np.std([r["overall"]["snap_mesh"]["mean"] for r in all_results])),
                },
            },
        }
        out = os.path.join(base.RESULTS_DIR, "cascaded_v5_zygion_focus_multiseed_summary.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[save] multi-seed summary -> {out}")


if __name__ == "__main__":
    main()
