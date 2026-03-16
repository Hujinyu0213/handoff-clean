"""
Joint 9-Landmark Heatmap Soft-Argmax Training — Unified End-to-End (v4)
========================================================================
Stage 1 and Stage 2 are combined into a single UnifiedCoarseFineNet:

  Stage 1 (coarse head)  :  PointNet2RegMSG(output_dim=27)
  Stage 2 (refine heads) :  JointHeatmapS2Conditioned (shared backbone + 9 heads)
                            conditioned on Stage 1 global feature

Both stages live inside one nn.Module and share the same .pth checkpoint.
Training is split into three phases to stabilise learning:

  Phase 1 — Warmup   : Stage1 only (Stage2 frozen)
  Phase 2 — Refine   : Stage2 only (Stage1 frozen, coarse predictions detached)
  Phase 3 — Joint    : End-to-end fine-tune of the whole network

Other features (same as v3_adaptive_floor):
  · 100 samples, 80/20 fixed split (3 seeds: 42/123/2024, report mean±std)
  · Adaptive Stage2 patch radius (p95×1.2 with per-landmark protective floor)
  · Surface snap: nearest-point + triangle-mesh projection
  · σ ablation (0.03/0.04/0.05) on seed=42
  · Detailed evaluation: mean/median/P75/P90/P95, per-sample outlier ranking

Usage:
  python scripts/training/train_heatmap_joint_flip_v4_unified.py
  python scripts/training/train_heatmap_joint_flip_v4_unified.py --eval-only
  python scripts/training/train_heatmap_joint_flip_v4_unified.py --seed 42 --sigma 0.04
  python scripts/training/train_heatmap_joint_flip_v4_unified.py --ablation-sigma
"""
import argparse, copy, json, os, sys
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
UTILS_DIR   = os.path.join(ROOT_DIR, "scripts", "utils")
for p in [ROOT_DIR, MODELS_DIR, UTILS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from pointnet2_reg import PointNet2RegMSG
from point_transformer_reg import PointTransformerReg

try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample as _fps_cuda
    def furthest_point_sample(xyz_tensor, npoint):
        return _fps_cuda(xyz_tensor, npoint)
except ImportError:
    def furthest_point_sample(xyz_tensor, npoint):
        B, N, _ = xyz_tensor.shape
        device = xyz_tensor.device
        idx = torch.zeros(B, npoint, dtype=torch.long, device=device)
        dist = torch.full((B, N), 1e10, device=device)
        farthest = torch.zeros(B, dtype=torch.long, device=device)
        for i in range(npoint):
            idx[:, i] = farthest
            sel = xyz_tensor[torch.arange(B), farthest].unsqueeze(1)
            d = ((xyz_tensor - sel) ** 2).sum(-1)
            dist = torch.min(dist, d)
            farthest = dist.argmax(-1)
        return idx

try:
    from pointnet2_ops.pointnet2_modules import PointnetSAModuleMSG as PointNetSetAbstractionMsg
except ImportError:
    from pointnet2_utils import PointNetSetAbstractionMsg as _LegacySAMsg

    class PointNetSetAbstractionMsg(nn.Module):
        def __init__(self, npoint, radii, nsamples, mlps, use_xyz=True):
            super().__init__()
            in_channel = mlps[0][0]
            mlp_list = [m[1:] for m in mlps]
            self._impl = _LegacySAMsg(npoint, radii, nsamples, in_channel, mlp_list)

        def forward(self, xyz, features):
            xyz_t = xyz.transpose(1, 2).contiguous()
            new_xyz, new_points = self._impl(xyz_t, features)
            new_xyz = new_xyz.transpose(1, 2).contiguous()
            return new_xyz, new_points


# ── Landmark registry ─────────────────────────────────────────────────────────
LANDMARK_NAMES = [
    "glabella", "nasion", "rhinion", "nasal_tip", "subnasale",
    "alare_r", "alare_l", "zygion_r", "zygion_l",
]
N_LANDMARKS = len(LANDMARK_NAMES)

# Adaptive Stage2 radius protective floor (per landmark)
RADIUS_MIN_DEFAULT = 0.25
RADIUS_MIN_BY_LM = {
    "glabella":  0.38,
    "nasion":    0.30,
    "rhinion":   0.35,
    "nasal_tip": 0.55,
    "subnasale": 0.38,
    "alare_r":   0.37,
    "alare_l":   0.36,
    "zygion_r":  0.57,
    "zygion_l":  0.51,
}
RADIUS_MAX = 0.80

# ── Hyper-parameters ──────────────────────────────────────────────────────────
MAX_POINTS    = 16384
PATCH_POINTS  = 512
SEEDS         = [42, 123, 2024]
SIGMA_LIST    = [0.03, 0.04, 0.05]
SIGMA_DEFAULT = 0.04
LAMBDA_H      = 0.5
CENTER_JITTER = 0.05
MIX_PROB      = 0.5
SNAP_KNN      = 10

# Stage 1 SA radii
SA1_RADII_S1 = [0.1, 0.2, 0.4]
SA2_RADII_S1 = [0.2, 0.4, 0.8]
DROPOUT_S1   = 0.4

# Stage 2 SA radii
SA1_RADII_S2 = [0.05, 0.1, 0.2]
SA2_RADII_S2 = [0.1,  0.2, 0.4]
DROPOUT_S2   = 0.3

# Training epochs (three-phase)
BATCH_SIZE     = 4
EPOCHS_WARMUP  = 150   # Phase 1: Stage1 warmup
EPOCHS_STAGE2  = 150   # Phase 2: Stage2-only
EPOCHS_JOINT   = 100   # Phase 3: end-to-end fine-tune

LR_WARMUP  = 3e-4
LR_STAGE2  = 1e-3
LR_JOINT   = 1e-4

# Loss weights for joint phase
W_COARSE   = 0.5
W_STAGE2   = 1.0
W_REFINED  = 0.5

# Stage1 global-feature conditioning
COND_DIM     = 128
COND_DROPOUT = 0.1

# Stage1 backbone: 'pn2' (default) or 'pt'
_S1_BACKBONE = "pn2"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


# ══════════════════════════════════════════════════════════════════════════════
# Builder helpers
# ══════════════════════════════════════════════════════════════════════════════

def build_s1_model():
    if _S1_BACKBONE == "pt":
        return PointTransformerReg(
            output_dim=N_LANDMARKS * 3,
            dropout=DROPOUT_S1,
            dims=(128, 256, 512),
            n_pts=(2048, 512, 128),
            k=16,
        )
    return PointNet2RegMSG(
        output_dim=N_LANDMARKS * 3,
        normal_channel=False,
        dropout=DROPOUT_S1,
        sa1_radii=SA1_RADII_S1,
        sa2_radii=SA2_RADII_S1,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Unified model
# ══════════════════════════════════════════════════════════════════════════════

class _Stage1WithGlobalFeature(nn.Module):
    """Wraps Stage1 and exposes (coarse_flat, global_feat) from a forward hook."""

    def __init__(self, stage1: nn.Module):
        super().__init__()
        self.stage1 = stage1
        self._cached_feat: Optional[torch.Tensor] = None
        if not hasattr(self.stage1, "fc1"):
            raise RuntimeError("Stage1 model has no fc1 layer for feature hook.")
        self._hook = self.stage1.fc1.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self._cached_feat = inputs[0] if inputs else None

    def forward(self, x: torch.Tensor):
        self._cached_feat = None
        pred = self.stage1(x)
        if self._cached_feat is None:
            raise RuntimeError("Failed to capture Stage1 global feature via hook.")
        return pred, self._cached_feat


class _JointHeatmapS2Conditioned(nn.Module):
    """Shared-backbone Stage2 with 9 independent score-heads + Stage1 conditioning."""

    def __init__(
        self,
        n_landmarks: int = 9,
        dropout: float = 0.3,
        sa1_radii=None,
        stage1_feat_dim: int = 1024,
        cond_dim: int = 128,
        cond_dropout: float = 0.1,
        use_conditioning: bool = True,
    ):
        super().__init__()
        sa1_radii = sa1_radii or SA1_RADII_S2
        self.use_conditioning = bool(use_conditioning)
        self.cond_dim = int(cond_dim) if self.use_conditioning else 0

        self.sa1 = PointNetSetAbstractionMsg(
            npoint=512, radii=sa1_radii, nsamples=[16, 32, 64],
            mlps=[[0, 32, 32, 64], [0, 64, 64, 128], [0, 64, 96, 128]], use_xyz=True)
        # after sa1: 64+128+128 = 320
        self.sa2 = PointNetSetAbstractionMsg(
            npoint=128, radii=SA2_RADII_S2, nsamples=[32, 64, 128],
            mlps=[[320, 64, 64, 128], [320, 128, 128, 256], [320, 128, 128, 256]], use_xyz=True)
        # after sa2: 128+256+256 = 640
        self.global_mlp = nn.Sequential(
            nn.Conv1d(640, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 128, 1), nn.BatchNorm1d(128), nn.ReLU())

        if self.use_conditioning:
            self.cond_proj = nn.Sequential(
                nn.Linear(stage1_feat_dim, self.cond_dim),
                nn.LayerNorm(self.cond_dim),
                nn.ReLU(),
                nn.Dropout(cond_dropout))
        else:
            self.cond_proj = nn.Identity()

        head_in = 320 + 128 + self.cond_dim
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(head_in, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(128, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
                nn.Conv1d(64, 1, 1))
            for _ in range(n_landmarks)])
        self.n_landmarks = n_landmarks

    def forward(self, patches_list, stage1_global_feat=None, detach_cond=False):
        if self.use_conditioning and stage1_global_feat is None:
            raise RuntimeError("stage1_global_feat is required when use_conditioning=True.")
        B = patches_list[0].shape[0]
        all_patches = torch.cat(patches_list, dim=0)          # (B*L, 3, P)
        xyz_t = all_patches.transpose(1, 2).contiguous()      # (B*L, P, 3)
        l1_xyz, l1_f = self.sa1(xyz_t, None)
        l2_xyz, l2_f = self.sa2(l1_xyz, l1_f)
        g = self.global_mlp(l2_f).max(dim=2)[0]               # (B*L, 128)

        cond = None
        if self.use_conditioning:
            src = stage1_global_feat.detach() if detach_cond else stage1_global_feat
            cond = self.cond_proj(src)                         # (B, cond_dim)

        preds, scores_list, l1_xyz_list = [], [], []
        for k in range(self.n_landmarks):
            lf_k  = l1_f [k*B:(k+1)*B]   # (B, 320, P)
            g_k   = g    [k*B:(k+1)*B]   # (B, 128)
            xyz_k = l1_xyz[k*B:(k+1)*B]  # (B, P, 3)
            g_e   = g_k.unsqueeze(2).expand(-1, -1, PATCH_POINTS)
            if cond is not None:
                c_e  = cond.unsqueeze(2).expand(-1, -1, PATCH_POINTS)
                feat = torch.cat([lf_k, g_e, c_e], dim=1)
            else:
                feat = torch.cat([lf_k, g_e], dim=1)
            scores  = self.heads[k](feat).squeeze(1)          # (B, P)
            weights = torch.softmax(scores, dim=1)
            pred    = (weights.unsqueeze(-1) * xyz_k).sum(1)  # (B, 3)
            preds.append(pred)
            scores_list.append(scores)
            l1_xyz_list.append(xyz_k)
        return preds, scores_list, l1_xyz_list


class UnifiedCoarseFineNet(nn.Module):
    """
    Single model that encapsulates Stage1 (coarse) + Stage2 (refine).
    forward() returns a dict with all intermediate and final outputs.
    """

    def __init__(
        self,
        radii,
        sigma: float,
        s2_dropout: float = DROPOUT_S2,
        cond_dim: int = COND_DIM,
        cond_dropout: float = COND_DROPOUT,
        use_conditioning: bool = True,
    ):
        super().__init__()
        self.stage1 = _Stage1WithGlobalFeature(build_s1_model())
        stage1_feat_dim = int(self.stage1.stage1.fc1.in_features)
        self.stage2 = _JointHeatmapS2Conditioned(
            n_landmarks=N_LANDMARKS,
            dropout=s2_dropout,
            sa1_radii=SA1_RADII_S2,
            stage1_feat_dim=stage1_feat_dim,
            cond_dim=cond_dim,
            cond_dropout=cond_dropout,
            use_conditioning=use_conditioning,
        )
        self.register_buffer("radii", torch.tensor(radii, dtype=torch.float32))
        self.sigma = float(sigma)
        self.n_landmarks = N_LANDMARKS

    # ── patch extraction utils ────────────────────────────────────────────────
    def _sample_idx(self, dists: torch.Tensor, radius: float) -> torch.Tensor:
        inside = torch.nonzero(dists < radius, as_tuple=False).squeeze(1)
        if inside.numel() == 0:
            return torch.topk(dists, k=PATCH_POINTS, largest=False).indices
        if inside.numel() < PATCH_POINTS:
            deficit = PATCH_POINTS - inside.numel()
            rep = inside[torch.randint(0, inside.numel(), (deficit,), device=dists.device)] \
                  if self.training else inside[:1].repeat(deficit)
            return torch.cat([inside, rep])
        if self.training:
            perm = torch.randperm(inside.numel(), device=dists.device)[:PATCH_POINTS]
            return inside[perm]
        return inside[:PATCH_POINTS]

    def _prepare_centers(
        self,
        coarse: torch.Tensor,
        gt_centers: Optional[torch.Tensor],
        mix_prob: float,
        jitter_std,
    ) -> torch.Tensor:
        centers = coarse
        if gt_centers is not None and mix_prob > 0 and self.training:
            use_gt = (torch.rand(centers.shape[0], centers.shape[1],
                                  device=centers.device) < mix_prob).unsqueeze(-1)
            centers = torch.where(use_gt, gt_centers, centers)
        if self.training:
            if np.isscalar(jitter_std):
                if float(jitter_std) > 0:
                    centers = centers + torch.randn_like(centers) * float(jitter_std)
            else:
                jv = torch.as_tensor(jitter_std, dtype=centers.dtype, device=centers.device)
                jv = jv.view(1, -1, 1)
                centers = centers + torch.randn_like(centers) * jv
        return centers

    def _crop_patches(self, x, centers, gt_centers):
        # x: (B,3,N); centers: (B,L,3)
        pc = x.transpose(1, 2).contiguous()   # (B,N,3)
        B  = pc.shape[0]
        patches_per_lm = [[] for _ in range(self.n_landmarks)]
        res_targets = []
        for b in range(B):
            res_b = []
            pc_b  = pc[b]
            for k in range(self.n_landmarks):
                ctr   = centers[b, k]
                dists = torch.norm(pc_b - ctr.unsqueeze(0), dim=1)
                idx   = self._sample_idx(dists, float(self.radii[k].item()))
                patch = (pc_b[idx] - ctr.unsqueeze(0)).T.contiguous()  # (3,P)
                patches_per_lm[k].append(patch)
                if gt_centers is not None:
                    res_b.append(gt_centers[b, k] - ctr)
            if gt_centers is not None:
                res_targets.append(torch.stack(res_b))        # (L,3)
        patches_list = [torch.stack(patches_per_lm[k]) for k in range(self.n_landmarks)]
        residuals = torch.stack(res_targets) if gt_centers is not None else None
        return patches_list, residuals

    def forward(
        self,
        x: torch.Tensor,
        gt_centers: Optional[torch.Tensor] = None,
        mix_prob: float = 0.0,
        jitter_std=0.0,
        detach_coarse_for_crop: bool = False,
        detach_stage1_feat_for_s2: bool = False,
    ):
        coarse_flat, s1_feat = self.stage1(x)
        coarse = coarse_flat.view(-1, self.n_landmarks, 3)    # (B,L,3)
        coarse_crop = coarse.detach() if detach_coarse_for_crop else coarse
        centers = self._prepare_centers(coarse_crop, gt_centers, mix_prob, jitter_std)
        patches_list, residual_targets = self._crop_patches(x, centers, gt_centers)
        preds_list, scores_list, l1_xyz_list = self.stage2(
            patches_list,
            stage1_global_feat=s1_feat,
            detach_cond=detach_stage1_feat_for_s2,
        )
        pred_residual = torch.stack(preds_list, dim=1)        # (B,L,3)
        refined = centers + pred_residual                      # (B,L,3)  — absolute coords
        return {
            "coarse":           coarse,
            "stage1_global_feat": s1_feat,
            "centers_used":     centers,
            "preds_list":       preds_list,
            "pred_residual":    pred_residual,
            "scores_list":      scores_list,
            "l1_xyz_list":      l1_xyz_list,
            "residual_targets": residual_targets,
            "refined":          refined,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Loss functions
# ══════════════════════════════════════════════════════════════════════════════

def coord_loss(pred, target):
    return F.smooth_l1_loss(pred, target)


def gaussian_heatmap_kl(scores, l1_xyz, gt_residual, sigma):
    gt   = gt_residual.unsqueeze(1).float()
    dist = torch.norm(l1_xyz.float() - gt, dim=2)
    tgt  = torch.exp(-dist**2 / (2*sigma**2))
    tgt  = tgt / (tgt.sum(dim=1, keepdim=True) + 1e-8)
    lp   = F.log_softmax(scores.float(), dim=1)
    return (tgt * (torch.log(tgt + 1e-8) - lp)).sum(dim=1).mean()


def joint_loss(preds_list, scores_list, l1_xyz_list, residuals, sigma):
    total = 0.0
    for k in range(N_LANDMARKS):
        res_k    = residuals[:, k, :]
        total   += coord_loss(preds_list[k], res_k)
        total   += LAMBDA_H * gaussian_heatmap_kl(scores_list[k], l1_xyz_list[k], res_k, sigma)
    return total / N_LANDMARKS


def compute_losses(outputs, gt_centers, sigma):
    c_loss  = F.smooth_l1_loss(outputs["coarse"],   gt_centers)
    r_loss  = F.smooth_l1_loss(outputs["refined"],  gt_centers)
    s2_loss = joint_loss(
        outputs["preds_list"], outputs["scores_list"],
        outputs["l1_xyz_list"], outputs["residual_targets"], sigma)
    return c_loss, s2_loss, r_loss


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _set_requires_grad(module: nn.Module, flag: bool):
    for p in module.parameters():
        p.requires_grad = flag


def fps(pts, n, seed=None):
    if device.type == "cuda" and pts.shape[0] >= n:
        try:
            t   = torch.from_numpy(pts).float().unsqueeze(0).to(device)
            idx = furthest_point_sample(t, n)
            return pts[idx[0].cpu().numpy()]
        except Exception:
            pass
    rng = np.random.RandomState(seed if seed is not None else 0)
    idx = rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]


def sample_mesh_uniform(vertices, triangles, n_points, seed=None):
    rng = np.random.RandomState(seed if seed is not None else 0)
    v0, v1, v2 = vertices[triangles[:,0]], vertices[triangles[:,1]], vertices[triangles[:,2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1-v0, v2-v0), axis=1)
    areas = np.maximum(areas, 1e-12)
    probs = areas / areas.sum()
    chosen = rng.choice(len(triangles), size=n_points, p=probs)
    r1 = rng.rand(n_points, 1).astype(np.float32)
    r2 = rng.rand(n_points, 1).astype(np.float32)
    mask = (r1 + r2) > 1.0
    r1[mask] = 1.0 - r1[mask]; r2[mask] = 1.0 - r2[mask]
    pts = (1-r1-r2)*v0[chosen] + r1*v1[chosen] + r2*v2[chosen]
    return pts.astype(np.float32)


def augment_batch(pc, lbl, dev):
    pc  = pc.to(dev);  lbl = lbl.to(dev)
    B, _, N = pc.shape
    th  = torch.rand(B,1,1,device=dev)*(2*np.pi/12) - np.pi/12
    c, s = torch.cos(th), torch.sin(th)
    rot = torch.zeros(B,3,3,device=dev)
    rot[:,0,0]=c.flatten(); rot[:,0,1]=-s.flatten()
    rot[:,1,0]=s.flatten(); rot[:,1,1]= c.flatten(); rot[:,2,2]=1.0
    pc_r  = torch.bmm(pc.transpose(1,2), rot)
    lbl_r = torch.bmm(lbl.view(B*N_LANDMARKS,1,3),
                      rot.repeat_interleave(N_LANDMARKS,dim=0)).view(B,N_LANDMARKS,3)
    sc  = torch.rand(B,1,1,device=dev)*0.1 + 0.95
    pc_r  = pc_r * sc
    lbl_r = lbl_r * sc.squeeze(-1).unsqueeze(-1)
    sh  = torch.rand(B,1,3,device=dev)*0.04 - 0.02
    pc_r  = pc_r  + sh
    lbl_r = lbl_r + sh.squeeze(1).unsqueeze(1)
    pc_r  = pc_r  + torch.randn(B,N,3,device=dev)*0.005
    # left-right flip (prob 0.2)
    flip_idx = (torch.rand(B,device=dev) < 0.2).nonzero(as_tuple=True)[0]
    if len(flip_idx) > 0:
        pc_r [flip_idx, :, 0] = -pc_r [flip_idx, :, 0]
        lbl_r[flip_idx, :, 0] = -lbl_r[flip_idx, :, 0]
        saved_5 = lbl_r[flip_idx, 5].clone()
        saved_7 = lbl_r[flip_idx, 7].clone()
        lbl_r[flip_idx, 5] = lbl_r[flip_idx, 6]
        lbl_r[flip_idx, 6] = saved_5
        lbl_r[flip_idx, 7] = lbl_r[flip_idx, 8]
        lbl_r[flip_idx, 8] = saved_7
    return pc_r.transpose(1,2), lbl_r


def snap_to_nearest(pred, pc_full):
    idx = np.argmin(np.linalg.norm(pc_full - pred, axis=1))
    return pc_full[idx]


def _closest_on_triangles_batch(p, v0, v1, v2):
    p  = p.astype(np.float64)
    v0 = v0.astype(np.float64); v1 = v1.astype(np.float64); v2 = v2.astype(np.float64)
    ab = v1-v0; ac = v2-v0; ap = p-v0
    d1=(ab*ap).sum(1); d2=(ac*ap).sum(1)
    bp = p-v1; d3=(ab*bp).sum(1); d4=(ac*bp).sum(1)
    cp = p-v2; d5=(ab*cp).sum(1); d6=(ac*cp).sum(1)
    vc=d1*d4-d3*d2; vb=d5*d2-d1*d6; va=d3*d6-d5*d4
    denom=va+vb+vc; T=len(v0)
    result=np.empty((T,3),dtype=np.float64)
    m=(d1<=0)&(d2<=0);                                         result[m]=v0[m]
    m2=(d3>=0)&(d4<=d3)&~m;                                    result[m2]=v1[m2]
    m3=(d6>=0)&(d5<=d6)&~m&~m2;                                result[m3]=v2[m3]
    done=m|m2|m3
    m4=(~done)&(vc<=0)&(d1>=0)&(d3<=0)
    if m4.any():
        sD=d1[m4]-d3[m4]; s=np.where(np.abs(sD)>1e-30,np.clip(d1[m4]/sD,0,1),0.0)
        result[m4]=v0[m4]+s[:,None]*ab[m4]
    done|=m4
    m5=(~done)&(vb<=0)&(d2>=0)&(d6<=0)
    if m5.any():
        wD=d2[m5]-d6[m5]; w=np.where(np.abs(wD)>1e-30,np.clip(d2[m5]/wD,0,1),0.0)
        result[m5]=v0[m5]+w[:,None]*ac[m5]
    done|=m5
    m6=(~done)&(va<=0)&((d4-d3)>=0)&((d5-d6)>=0)
    if m6.any():
        num=d4[m6]-d3[m6]; den=num+(d5[m6]-d6[m6])
        w=np.where(np.abs(den)>1e-30,np.clip(num/den,0,1),0.0)
        result[m6]=v1[m6]+w[:,None]*(v2[m6]-v1[m6])
    done|=m6
    mi=(~done)
    if mi.any():
        d=denom[mi]; safe=np.abs(d)>1e-30
        vc_=np.where(safe,vb[mi]/np.where(safe,d,1.0),1/3.0)
        wc_=np.where(safe,vc[mi]/np.where(safe,d,1.0),1/3.0)
        result[mi]=v0[mi]+vc_[:,None]*ab[mi]+wc_[:,None]*ac[mi]
    return result


def snap_to_mesh(pred, pc_full, triangles):
    if triangles is None or len(triangles) == 0:
        return snap_to_nearest(pred, pc_full)
    v0=pc_full[triangles[:,0]]; v1=pc_full[triangles[:,1]]; v2=pc_full[triangles[:,2]]
    closest = _closest_on_triangles_batch(pred, v0, v1, v2)
    best    = np.argmin(np.linalg.norm(closest - pred.astype(np.float64), axis=1))
    return closest[best].astype(np.float32)


def snap_to_surface(pred, pc_full, k=SNAP_KNN, triangles=None):
    if triangles is not None and len(triangles) > 0:
        return snap_to_mesh(pred, pc_full, triangles)
    dists = np.linalg.norm(pc_full - pred, axis=1)
    knn   = pc_full[np.argsort(dists)[:k]].astype(np.float64)
    c     = knn.mean(0)
    try:
        _, evecs = np.linalg.eigh(np.cov((knn-c).T))
        n  = evecs[:,0]
        snapped = pred.astype(np.float64) - np.dot(pred.astype(np.float64)-c, n)*n
        return snapped.astype(np.float32)
    except Exception:
        return snap_to_nearest(pred, pc_full)


def percentile_stats(errors):
    errs = np.array(errors)
    return {
        "mean":   float(np.mean(errs)),
        "std":    float(np.std(errs)),
        "median": float(np.median(errs)),
        "p75":    float(np.percentile(errs, 75)),
        "p90":    float(np.percentile(errs, 90)),
        "p95":    float(np.percentile(errs, 95)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    sample_names = sorted([d for d in os.listdir(EXPORT_ROOT)
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    X_list, Y_list, S_list, valid, clouds, tris = [], [], [], [], [], []
    n_with_mesh = 0
    for name in tqdm(sample_names, desc="loading data", ascii=True, file=sys.stdout):
        pc_p  = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
        lm_p  = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
        tri_p = os.path.join(EXPORT_ROOT, name, "triangles.npy")
        if not (os.path.exists(pc_p) and os.path.exists(lm_p)): continue
        pc = np.load(pc_p).astype(np.float32)
        if pc.shape[0] == 0: continue
        lm = np.load(lm_p).astype(np.float32)
        if lm.ndim == 1: lm = lm.reshape(-1, 3)
        if lm.shape[0] < 9: continue
        lm9 = lm[-9:]
        centroid = pc.mean(0)
        pc_c = pc - centroid
        scale  = float(np.std(pc_c)) or 1.0
        pc_c  /= scale
        lm9_c  = (lm9 - centroid) / scale
        samp_seed = abs(hash(name)) % 10000
        if os.path.exists(tri_p):
            _tri_tmp = np.load(tri_p)
            pc_fps = sample_mesh_uniform(pc_c, _tri_tmp, MAX_POINTS, seed=samp_seed)
        else:
            pc_fps = fps(pc_c, MAX_POINTS, seed=samp_seed)
        X_list.append(pc_fps.T.astype(np.float32))
        Y_list.append(lm9_c.astype(np.float32))
        S_list.append(np.float32(scale))
        valid.append(name)
        clouds.append(pc_c.astype(np.float32))
        if os.path.exists(tri_p):
            tris.append(np.load(tri_p)); n_with_mesh += 1
        else:
            tris.append(None)
    X = np.stack(X_list); Y = np.stack(Y_list); S = np.array(S_list, dtype=np.float32)
    print(f"[data] {len(X)} samples, {n_with_mesh} with triangle mesh")
    if n_with_mesh == 0:
        print("  [warn] triangles.npy not found; snap will fall back to local plane fit.")
    return X, Y, S, valid, clouds, tris


def print_coverage(X, Y, coarse, radii, tag="train"):
    N = len(X)
    print(f"\n-- GT coverage [{tag}, N={N}] --")
    print(f"  {'landmark':<12} {'radius':>8} {'coverage':>9} {'GT-ctr dist':>12}")
    print("  " + "-"*45)
    for k, lm in enumerate(LANDMARK_NAMES):
        r = radii[k]; covered = 0; dists = []
        for i in range(N):
            d = np.linalg.norm(Y[i,k] - coarse[i,k])
            dists.append(d); covered += int(d < r)
        print(f"  {lm:<12} {r:>8.3f} {covered/N*100:>7.1f}%  {np.mean(dists):>10.4f}")


def estimate_stage2_patch_params(coarse, gt, tag=""):
    err = np.linalg.norm(coarse - gt, axis=2)  # (N,9)
    p80 = np.percentile(err, 80, axis=0)
    p95 = np.percentile(err, 95, axis=0)
    jitter = np.maximum(CENTER_JITTER, p80).astype(np.float32)
    radii  = []
    for k, lm in enumerate(LANDMARK_NAMES):
        base_r  = max(RADIUS_MIN_DEFAULT, float(p95[k]) * 1.2)
        floor_r = RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT)
        radii.append(float(min(max(base_r, floor_r), RADIUS_MAX)))
    print(f"\n[Stage2 adaptive patch params] {tag}".rstrip())
    print(f"  {'landmark':<12} {'p80(err)':>9} {'p95(err)':>9} {'jitter':>9} {'floor':>9} {'radius':>9}")
    print("  " + "-"*64)
    for k, lm in enumerate(LANDMARK_NAMES):
        floor_r = RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT)
        print(f"  {lm:<12} {p80[k]:>9.4f} {p95[k]:>9.4f} {jitter[k]:>9.4f} {floor_r:>9.4f} {radii[k]:>9.4f}")
    return radii, jitter.tolist()


# ══════════════════════════════════════════════════════════════════════════════
# Training  —  three-phase
# ══════════════════════════════════════════════════════════════════════════════

def make_loader(X, Y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(Y).float())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_unified(model: UnifiedCoarseFineNet, X: np.ndarray, batch_size: int = 8):
    """Returns coarse (N,9,3) and refined (N,9,3) in normalised space."""
    model.eval()
    coarse_all, refined_all = [], []
    for i in range(0, len(X), batch_size):
        pc  = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        out = model(pc, gt_centers=None, mix_prob=0.0, jitter_std=0.0)
        coarse_all.append(out["coarse"].cpu().numpy())
        refined_all.append(out["refined"].cpu().numpy())
    return np.concatenate(coarse_all), np.concatenate(refined_all)


def _phase_warmup(model: UnifiedCoarseFineNet, loader, epochs: int, lr: float):
    """Phase 1: Stage1 only."""
    print(f"\n[Phase 1 — Warmup]  epochs={epochs}  lr={lr}")
    _set_requires_grad(model.stage1, True)
    _set_requires_grad(model.stage2, False)
    opt   = torch.optim.Adam(model.stage1.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
    for ep in range(1, epochs+1):
        model.stage1.train(); model.stage2.eval(); acc = 0.0
        for pc, gt in loader:
            pc_a, gt_a = augment_batch(pc, gt, device)
            opt.zero_grad()
            coarse_flat, _ = model.stage1(pc_a)
            loss = F.smooth_l1_loss(coarse_flat.view(-1, N_LANDMARKS, 3), gt_a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.stage1.parameters(), 1.0)
            opt.step(); acc += loss.item()
        sched.step()
        if ep % 25 == 0 or ep == epochs:
            print(f"  ep{ep:3d}  coarse_loss={acc/max(1,len(loader)):.5f}")


def _phase_stage2(model: UnifiedCoarseFineNet, loader, epochs: int, lr: float,
                  sigma: float, jitter_std, mix_prob: float):
    """Phase 2: Stage2-only (Stage1 frozen)."""
    print(f"\n[Phase 2 — Refine]  epochs={epochs}  lr={lr}  sigma={sigma}  mix_prob={mix_prob}")
    _set_requires_grad(model.stage1, False)
    _set_requires_grad(model.stage2, True)
    opt   = torch.optim.Adam(model.stage2.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=80, gamma=0.5)
    for ep in range(1, epochs+1):
        model.stage1.eval(); model.stage2.train(); acc = 0.0
        for pc, gt in loader:
            pc_a, gt_a = augment_batch(pc, gt, device)
            opt.zero_grad()
            out = model(pc_a, gt_centers=gt_a, mix_prob=mix_prob, jitter_std=jitter_std,
                        detach_coarse_for_crop=True, detach_stage1_feat_for_s2=True)
            loss = joint_loss(out["preds_list"], out["scores_list"],
                              out["l1_xyz_list"], out["residual_targets"], sigma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.stage2.parameters(), 1.0)
            opt.step(); acc += loss.item()
        sched.step()
        if ep % 25 == 0 or ep == epochs:
            print(f"  ep{ep:3d}  stage2_loss={acc/max(1,len(loader)):.5f}")


def _phase_joint(model: UnifiedCoarseFineNet, loader, epochs: int, lr: float,
                 sigma: float, jitter_std, mix_prob: float,
                 w_coarse: float, w_s2: float, w_refined: float):
    """Phase 3: end-to-end fine-tune."""
    print(f"\n[Phase 3 — Joint]  epochs={epochs}  lr={lr}  sigma={sigma}  "
          f"weights=({w_coarse:.2f},{w_s2:.2f},{w_refined:.2f})")
    _set_requires_grad(model.stage1, True)
    _set_requires_grad(model.stage2, True)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-6)
    for ep in range(1, epochs+1):
        model.train(); acc_t = acc_c = acc_s2 = acc_r = 0.0
        for pc, gt in loader:
            pc_a, gt_a = augment_batch(pc, gt, device)
            opt.zero_grad()
            out = model(pc_a, gt_centers=gt_a, mix_prob=mix_prob, jitter_std=jitter_std)
            c_loss, s2_loss, r_loss = compute_losses(out, gt_a, sigma)
            total = w_coarse*c_loss + w_s2*s2_loss + w_refined*r_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            acc_t += total.item(); acc_c += c_loss.item()
            acc_s2 += s2_loss.item(); acc_r += r_loss.item()
        sched.step()
        if ep % 25 == 0 or ep == epochs:
            d = max(1, len(loader))
            print(f"  ep{ep:3d}  total={acc_t/d:.5f}  "
                  f"coarse={acc_c/d:.5f}  s2={acc_s2/d:.5f}  refined={acc_r/d:.5f}")


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(model: UnifiedCoarseFineNet, Xte, Yte, Ste, full_clouds_te, triangles_te,
             tag, sample_names_te=None, outlier_topk=10):
    coarse_all, refined_all = predict_unified(model, Xte, batch_size=8)

    per_lm_coarse  = [[] for _ in range(N_LANDMARKS)]
    per_lm_refined = [[] for _ in range(N_LANDMARKS)]
    per_lm_snap_pt = [[] for _ in range(N_LANDMARKS)]
    per_lm_snap_sf = [[] for _ in range(N_LANDMARKS)]
    per_sample_rows = []

    for i in range(len(Xte)):
        pc_full = full_clouds_te[i]
        tri     = triangles_te[i] if triangles_te is not None else None
        sc      = Ste[i]
        errs_c, errs_r, errs_sp, errs_ss = [], [], [], []
        for k in range(N_LANDMARKS):
            gt      = Yte[i, k]
            coarse  = coarse_all[i, k]
            refined = refined_all[i, k]
            snap_pt = snap_to_nearest(refined, pc_full)
            snap_sf = snap_to_mesh(refined, pc_full, tri)
            e_c  = float(np.linalg.norm(coarse  - gt) * sc)
            e_r  = float(np.linalg.norm(refined - gt) * sc)
            e_sp = float(np.linalg.norm(snap_pt - gt) * sc)
            e_ss = float(np.linalg.norm(snap_sf - gt) * sc)
            per_lm_coarse [k].append(e_c)
            per_lm_refined[k].append(e_r)
            per_lm_snap_pt[k].append(e_sp)
            per_lm_snap_sf[k].append(e_ss)
            errs_c.append(e_c); errs_r.append(e_r)
            errs_sp.append(e_sp); errs_ss.append(e_ss)
        sname = sample_names_te[i] if sample_names_te else f"sample_{i:03d}"
        per_sample_rows.append({
            "sample": sname,
            "coarse_mean": float(np.mean(errs_c)),
            "soft_argmax_mean": float(np.mean(errs_r)),
            "snap_nearest_mean": float(np.mean(errs_sp)),
            "snap_mesh_mean": float(np.mean(errs_ss)),
            "per_landmark": {
                lm: {"coarse": errs_c[k], "soft_argmax": errs_r[k],
                     "snap_nearest": errs_sp[k], "snap_mesh": errs_ss[k]}
                for k, lm in enumerate(LANDMARK_NAMES)
            }
        })

    print(f"\n{'='*70}")
    print(f"  Eval results  [{tag}]  test N={len(Xte)}")
    print(f"{'='*70}")
    print(f"  {'landmark':<12} {'coarse':>8} {'soft-argmax':>12} {'snap-pt':>9} {'snap-mesh':>10}  (mean mm)")
    print(f"  {'-'*55}")
    all_refined = []; all_snap_pt = []; all_snap_sf = []
    per_lm_results = {}
    for k, lm in enumerate(LANDMARK_NAMES):
        c_m  = np.mean(per_lm_coarse [k])
        r_m  = np.mean(per_lm_refined[k])
        sp_m = np.mean(per_lm_snap_pt[k])
        ss_m = np.mean(per_lm_snap_sf[k])
        print(f"  {lm:<12} {c_m:>8.3f}  {r_m:>10.3f}  {sp_m:>8.3f}  {ss_m:>9.3f}")
        all_refined  += per_lm_refined[k]
        all_snap_pt  += per_lm_snap_pt[k]
        all_snap_sf  += per_lm_snap_sf[k]
        per_lm_results[lm] = {
            "coarse":       percentile_stats(per_lm_coarse [k]),
            "soft_argmax":  percentile_stats(per_lm_refined[k]),
            "snap_nearest": percentile_stats(per_lm_snap_pt[k]),
            "snap_mesh":    percentile_stats(per_lm_snap_sf[k]),
        }
    print(f"  {'-'*55}")
    r_stats  = percentile_stats(all_refined)
    sp_stats = percentile_stats(all_snap_pt)
    ss_stats = percentile_stats(all_snap_sf)
    print(f"  {'OVERALL':<12} {'':>8}  {r_stats['mean']:>10.3f}  {sp_stats['mean']:>8.3f}  {ss_stats['mean']:>9.3f}  mm (mean)")
    print(f"  {'std':<12} {'':>8}  {r_stats['std']:>10.3f}  {sp_stats['std']:>8.3f}  {ss_stats['std']:>9.3f}  mm")
    print(f"  {'median':<12} {'':>8}  {r_stats['median']:>10.3f}  {sp_stats['median']:>8.3f}  {ss_stats['median']:>9.3f}  mm")
    print(f"  {'P90':<12} {'':>8}  {r_stats['p90']:>10.3f}  {sp_stats['p90']:>8.3f}  {ss_stats['p90']:>9.3f}  mm")
    topk = max(1, min(int(outlier_topk), len(per_sample_rows)))
    worst = sorted(per_sample_rows, key=lambda x: x["snap_mesh_mean"], reverse=True)[:topk]
    print("\n  Top outliers (by sample mean snap-mesh mm):")
    print(f"  {'rank':<5} {'sample':<28} {'snap-mesh':>10} {'soft-argmax':>12} {'coarse':>9}")
    print("  " + "-"*70)
    for rank, row in enumerate(worst, 1):
        print(f"  {rank:<5} {row['sample']:<28} {row['snap_mesh_mean']:>10.3f} "
              f"{row['soft_argmax_mean']:>12.3f} {row['coarse_mean']:>9.3f}")
    print(f"{'='*70}\n")
    return {
        "per_landmark": per_lm_results,
        "overall": {"soft_argmax": r_stats, "snap_nearest": sp_stats, "snap_mesh": ss_stats},
        "per_sample": per_sample_rows,
        "outliers": {"criterion": "sample_mean_snap_mesh_desc",
                     "top_k": topk, "top_samples": worst},
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def run_one_seed(seed, sigma, X, Y, Scales, names, full_clouds, triangles,
                 args, eval_only=False, outlier_topk=10):
    tag = f"seed{seed}_sigma{sigma}"
    print(f"\n{'#'*70}")
    print(f"  SEED={seed}  SIGMA={sigma}")
    print(f"{'#'*70}\n")

    rng      = np.random.RandomState(seed)
    N        = len(X)
    n_test   = max(1, int(N * 0.20))
    test_idx = rng.choice(N, n_test, replace=False)
    train_idx = np.setdiff1d(np.arange(N), test_idx)
    Xtr, Ytr, Str   = X[train_idx], Y[train_idx], Scales[train_idx]
    Xte, Yte, Ste   = X[test_idx],  Y[test_idx],  Scales[test_idx]
    names_te        = [names[i] for i in test_idx]
    full_clouds_te  = [full_clouds[i] for i in test_idx]
    triangles_te    = [triangles[i]   for i in test_idx] if triangles else None
    print(f"  train: {len(Xtr)}  test: {len(Ste)}")

    model_path = os.path.join(MODELS_DIR, f"joint_unified_v4_{tag}.pth")

    # Initialise model with RADIUS_MIN_BY_LM floors as starting radii
    init_radii = [float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT)) for lm in LANDMARK_NAMES]
    model = UnifiedCoarseFineNet(
        radii=init_radii,
        sigma=sigma,
        s2_dropout=DROPOUT_S2,
        cond_dim=args.cond_dim,
        cond_dropout=args.cond_dropout,
        use_conditioning=(not args.disable_conditioning),
    ).to(device)

    if eval_only:
        if not os.path.exists(model_path):
            print(f"[skip] model not found: {model_path}")
            return None
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        coarse_tr, _ = predict_unified(model, Xtr, batch_size=8)
        radii_s2, jitter_s2 = estimate_stage2_patch_params(coarse_tr, Ytr, tag=f"train {tag} [eval-only]")
    else:
        loader = make_loader(Xtr, Ytr, batch_size=args.batch_size, shuffle=True)

        # Phase 1 — warmup coarse head
        _phase_warmup(model, loader, epochs=args.epochs_warmup, lr=args.lr_warmup)

        # Adaptive radius estimation after warmup
        coarse_tr, _ = predict_unified(model, Xtr, batch_size=8)
        radii_s2, jitter_s2 = estimate_stage2_patch_params(coarse_tr, Ytr, tag=f"train {tag}")
        with torch.no_grad():
            model.radii.copy_(torch.tensor(radii_s2, dtype=model.radii.dtype,
                                           device=model.radii.device))
        print_coverage(Xtr, Ytr, coarse_tr, radii_s2, tag=f"train {tag}")

        # Phase 2 — refine heads (Stage1 frozen)
        _phase_stage2(model, loader, epochs=args.epochs_stage2, lr=args.lr_stage2,
                      sigma=sigma, jitter_std=jitter_s2, mix_prob=args.mix_prob_stage2)

        # Phase 3 — joint end-to-end fine-tune
        _phase_joint(model, loader, epochs=args.epochs_joint, lr=args.lr_joint,
                     sigma=sigma, jitter_std=jitter_s2, mix_prob=args.mix_prob_joint,
                     w_coarse=args.w_coarse, w_s2=args.w_stage2, w_refined=args.w_refined)

        os.makedirs(MODELS_DIR, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "config": vars(args),
            "seed": seed,
            "sigma": sigma,
            "stage2_patch_params": {
                "mode": "adaptive_p95x1.2_with_protective_floor",
                "radius_floor": {lm: float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT))
                                 for lm in LANDMARK_NAMES},
                "radius": {lm: float(radii_s2[k]) for k, lm in enumerate(LANDMARK_NAMES)},
                "jitter": {lm: float(jitter_s2[k]) for k, lm in enumerate(LANDMARK_NAMES)},
            },
        }, model_path)
        print(f"[save] Unified model -> {model_path}")

    results = evaluate(model, Xte, Yte, Ste, full_clouds_te, triangles_te,
                       tag=tag, sample_names_te=names_te, outlier_topk=outlier_topk)
    results["seed"]  = seed
    results["sigma"] = sigma
    results["stage2_patch_params"] = {
        "mode": "adaptive_p95x1.2_with_protective_floor",
        "radius_floor": {lm: float(RADIUS_MIN_BY_LM.get(lm, RADIUS_MIN_DEFAULT))
                         for lm in LANDMARK_NAMES},
        "radius": {lm: float(radii_s2[k]) for k, lm in enumerate(LANDMARK_NAMES)},
        "jitter": {lm: float(jitter_s2[k]) for k, lm in enumerate(LANDMARK_NAMES)},
    }
    out_path = os.path.join(RESULTS_DIR, f"joint_unified_v4_eval_{tag}.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[save] eval results -> {out_path}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only",   action="store_true")
    ap.add_argument("--backbone",    default="pn2", choices=["pn2", "pt"])
    ap.add_argument("--seed",        type=int,   default=None,         help="single seed; default runs all")
    ap.add_argument("--sigma",       type=float, default=None,         help="single sigma; default=0.04")
    ap.add_argument("--ablation-sigma", action="store_true",           help="sigma ablation on seed=42")
    ap.add_argument("--outlier-topk", type=int,  default=10)
    ap.add_argument("--batch-size",  type=int,   default=BATCH_SIZE)
    ap.add_argument("--epochs-warmup", type=int, default=EPOCHS_WARMUP)
    ap.add_argument("--epochs-stage2", type=int, default=EPOCHS_STAGE2)
    ap.add_argument("--epochs-joint",  type=int, default=EPOCHS_JOINT)
    ap.add_argument("--lr-warmup",   type=float, default=LR_WARMUP)
    ap.add_argument("--lr-stage2",   type=float, default=LR_STAGE2)
    ap.add_argument("--lr-joint",    type=float, default=LR_JOINT)
    ap.add_argument("--mix-prob-stage2", type=float, default=0.5)
    ap.add_argument("--mix-prob-joint",  type=float, default=0.2)
    ap.add_argument("--w-coarse",    type=float, default=W_COARSE)
    ap.add_argument("--w-stage2",    type=float, default=W_STAGE2)
    ap.add_argument("--w-refined",   type=float, default=W_REFINED)
    ap.add_argument("--cond-dim",    type=int,   default=COND_DIM)
    ap.add_argument("--cond-dropout",type=float, default=COND_DROPOUT)
    ap.add_argument("--disable-conditioning", action="store_true")
    args = ap.parse_args()

    global _S1_BACKBONE
    _S1_BACKBONE = args.backbone
    print(f"[Config] backbone={_S1_BACKBONE}  conditioning={not args.disable_conditioning}"
          f"  cond_dim={args.cond_dim}")

    X, Y, Scales, names, full_clouds, triangles = load_data()

    seed_list  = [args.seed]  if args.seed  is not None else SEEDS
    sigma_val  = args.sigma   if args.sigma is not None else SIGMA_DEFAULT

    # ── σ ablation ─────────────────────────────────────────────────────────────
    if args.ablation_sigma:
        print("\n" + "="*70); print("  sigma ABLATION  (seed=42)"); print("="*70)
        ablation = {}
        for sig in SIGMA_LIST:
            res = run_one_seed(42, sig, X, Y, Scales, names, full_clouds, triangles,
                               args=args, eval_only=args.eval_only,
                               outlier_topk=args.outlier_topk)
            if res:
                ablation[str(sig)] = res["overall"]["soft_argmax"]["mean"]
        print("\n-- sigma ablation summary --")
        for sig, val in ablation.items():
            print(f"  sigma={sig}  soft-argmax mean={val:.3f} mm")
        return

    # ── multi-seed run ─────────────────────────────────────────────────────────
    all_results = []
    for seed in seed_list:
        res = run_one_seed(seed, sigma_val, X, Y, Scales, names, full_clouds, triangles,
                           args=args, eval_only=args.eval_only,
                           outlier_topk=args.outlier_topk)
        if res:
            all_results.append(res)

    if len(all_results) > 1:
        print("\n" + "="*70)
        print(f"  Multi-seed summary  ({len(all_results)} seeds)")
        print("="*70)
        metrics = ["soft_argmax", "snap_nearest", "snap_mesh"]
        for m in metrics:
            vals = [r["overall"][m]["mean"] for r in all_results]
            print(f"  {m:<15}  mean={np.mean(vals):.3f}  std={np.std(vals):.3f}  mm")
        print()
        print(f"  {'landmark':<12} {'soft mean':>10} {'+-std':>6}  {'snap-sf mean':>13} {'+-std':>6}")
        print("  " + "-"*50)
        for lm in LANDMARK_NAMES:
            sm = [r["per_landmark"][lm]["soft_argmax"]["mean"] for r in all_results]
            ss = [r["per_landmark"][lm]["snap_mesh"]["mean"]   for r in all_results]
            print(f"  {lm:<12} {np.mean(sm):>10.3f} {np.std(sm):>6.3f}"
                  f"  {np.mean(ss):>13.3f} {np.std(ss):>6.3f}")
        summary = {
            "seeds": [r["seed"] for r in all_results],
            "sigma": all_results[0]["sigma"],
            "metrics": {
                m: {"mean": float(np.mean([r["overall"][m]["mean"] for r in all_results])),
                    "std":  float(np.std ([r["overall"][m]["mean"] for r in all_results]))}
                for m in metrics
            },
        }
        out = os.path.join(RESULTS_DIR, "joint_unified_v4_multiseed_summary.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n[save] multi-seed summary -> {out}")


if __name__ == "__main__":
    main()
