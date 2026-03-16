"""
Joint 9-Landmark Regression — Cascaded PT→PN++ End-to-End (v5)
===============================================================
Architecture  (single forward pass, no stages, no patches):

  Input Point Cloud  (B, 3, 16384)
          │
   Point Transformer                →  Global Feature  (B, D_pt)
          │
  broadcast → per-point concat
          │
       PointNet++                   →  Hierarchical Geometry Feature  (B, D_pn2)
          │
   Feature Aggregation              cat([PT_global, PN++_hier]) → MLP
          │
        FC Head
          │
  9 Landmark Coordinates  (B, 9, 3)

Key design:
  · Point Transformer:  XYZ embed → 3-stage TransitionDown + PT-attention blocks
                        → global max+mean pool  →  D_pt=512
  · Condition projection: D_pt → 128, broadcast to every point as per-point feature
  · PointNet++ MSG SA1/SA2 on the conditioned point cloud
  · Feature aggregation MLP fuses PT global + PN++ hierarchical features
  · Plain FC head: smooth_l1 coordinate regression

Training:
  · Single end-to-end training phase (Adam + CosineAnnealingLR)
  · 80/20 split, 3 seeds (42/123/2024), report mean±std
  · Augmentation: rotation, scale, translation, noise, left-right flip
  · σ ablation (0.03/0.04/0.05) on seed=42 for heatmap-KL auxiliary loss
  · Surface snap: nearest-point + triangle-mesh projection for evaluation

Usage:
  python scripts/training/train_heatmap_joint_flip_v5_cascaded.py
  python scripts/training/train_heatmap_joint_flip_v5_cascaded.py --eval-only
  python scripts/training/train_heatmap_joint_flip_v5_cascaded.py --seed 42 --epochs 400
  python scripts/training/train_heatmap_joint_flip_v5_cascaded.py --ablation-sigma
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
MODELS_DIR    = os.path.join(ROOT_DIR, "models")
RESULTS_DIR   = os.path.join(ROOT_DIR, "results")
EXPORT_ROOT   = os.path.join(ROOT_DIR, "data", "pointcloud")
UTILS_DIR     = os.path.join(ROOT_DIR, "scripts", "utils")
PN2_OPS_DIR   = os.path.join(ROOT_DIR, "pointnet2_ops_lib")
for p in [ROOT_DIR, MODELS_DIR, UTILS_DIR, PN2_OPS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample as _fps_cuda
    def _fps(xyz: torch.Tensor, n: int) -> torch.Tensor:
        return _fps_cuda(xyz.contiguous(), n).long()
except ImportError:
    def _fps(xyz: torch.Tensor, n: int) -> torch.Tensor:
        B, N, _ = xyz.shape
        device = xyz.device
        idx  = torch.zeros(B, n, dtype=torch.long, device=device)
        dist = torch.full((B, N), 1e10, device=device)
        cur  = torch.zeros(B, dtype=torch.long, device=device)
        for i in range(n):
            idx[:, i] = cur
            cur_xyz = xyz[torch.arange(B), cur].unsqueeze(1)
            d = ((xyz - cur_xyz) ** 2).sum(-1)
            dist = torch.min(dist, d)
            cur = dist.argmax(-1)
        return idx

try:
    from pointnet2_ops.pointnet2_modules import PointnetSAModuleMSG as _SAModuleMSG
    _USE_OPS_SA = True
except ImportError:
    _USE_OPS_SA = False
    try:
        from pointnet2_utils import PointNetSetAbstractionMsg as _LegacySAMsg
    except ImportError:
        _LegacySAMsg = None


# ══════════════════════════════════════════════════════════════════════════════
# Shared geometry utilities
# ══════════════════════════════════════════════════════════════════════════════

def _gather_pts(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """(B,N,C) + idx(B,M) -> (B,M,C)"""
    B, N, C = x.shape
    M = idx.shape[1]
    return x.gather(1, idx.unsqueeze(-1).expand(B, M, C))


def _gather_knn_cross(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """(B,N_src,C) + idx(B,N_qry,k) -> (B,N_qry,k,C)"""
    B, N_src, C = x.shape
    N_qry, k = idx.shape[1], idx.shape[2]
    return x.gather(1, idx.reshape(B, -1).unsqueeze(-1).expand(-1, -1, C)
                    ).reshape(B, N_qry, k, C)


def _gather_knn(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """(B,N,C) + idx(B,N,k) -> (B,N,k,C)"""
    B, N, C = x.shape
    k = idx.shape[-1]
    return x.gather(1, idx.reshape(B, -1).unsqueeze(-1).expand(-1, -1, C)
                    ).reshape(B, N, k, C)


def _knn_self(xyz: torch.Tensor, k: int) -> torch.Tensor:
    """(B,N,3) -> idx(B,N,k)"""
    dist = torch.cdist(xyz, xyz)
    dist[:, torch.arange(dist.shape[1]), torch.arange(dist.shape[1])] = 1e10
    return dist.topk(k, dim=-1, largest=False).indices


# ══════════════════════════════════════════════════════════════════════════════
# Point Transformer blocks  (Zhao et al., ICCV 2021)
# ══════════════════════════════════════════════════════════════════════════════

class _PTLayer(nn.Module):
    """Subtraction-based self-attention with relative position encoding."""

    def __init__(self, dim: int, k: int = 16):
        super().__init__()
        self.k = k
        self.q = nn.Linear(dim, dim, bias=False)
        self.kk = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.pos_enc = nn.Sequential(
            nn.Linear(3, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.attn_mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        B, N, C = feat.shape
        idx    = _knn_self(xyz, self.k)               # (B,N,k)
        q      = self.q(feat)                          # (B,N,C)
        k_feat = _gather_knn(self.kk(feat), idx)       # (B,N,k,C)
        v_feat = _gather_knn(self.v(feat),  idx)       # (B,N,k,C)
        rel_p  = (xyz.unsqueeze(2) - _gather_knn(xyz, idx))  # (B,N,k,3)
        pos_e  = self.pos_enc(rel_p.reshape(-1, 3)).reshape(B, N, self.k, C)
        attn   = torch.softmax(
            self.attn_mlp(q.unsqueeze(2) - k_feat + pos_e), dim=2)  # (B,N,k,C)
        return (attn * (v_feat + pos_e)).sum(2)        # (B,N,C)


class _TransitionDown(nn.Module):
    """FPS + kNN max-pool + MLP channel expansion."""

    def __init__(self, in_dim: int, out_dim: int, n_pts: int, k: int = 16):
        super().__init__()
        self.n_pts = n_pts
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim))

    def forward(self, xyz_old, feat_old):
        fps_idx = _fps(xyz_old, self.n_pts)
        xyz_new  = _gather_pts(xyz_old,  fps_idx)      # (B,M,3)
        knn_idx  = torch.cdist(xyz_new, xyz_old).topk(
            self.k, dim=-1, largest=False).indices      # (B,M,k)
        feat_agg = _gather_knn_cross(feat_old, knn_idx).max(2)[0]  # (B,M,in_dim)
        return xyz_new, self.mlp(feat_agg)


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1 — Point Transformer Encoder
# Processes the full point cloud → global feature vector
# ══════════════════════════════════════════════════════════════════════════════

class PointTransformerEncoder(nn.Module):
    """
    Input : (B, 3, N)
    Output: global_feat (B, d2*2),  finest_xyz (B, m2, 3), finest_feat (B, m2, d2)

    Architecture  (mirrors PointTransformerReg, stops before FC head):
      XYZ embed  →  TD0 (N→pre→m0)  →  PT×2  →  TD1 (m0→m1)  →  PT×2
                 →  TD2 (m1→m2)     →  PT×2  →  global max+mean pool
    """

    def __init__(self, dims=(64, 128, 256), n_pts=(2048, 512, 128),
                 k: int = 16, pre_fps_n: int = 4096):
        super().__init__()
        d0, d1, d2 = dims
        self.pre_fps_n = pre_fps_n
        self.out_dim = d2 * 2    # global feature dimension (max+mean)
        self.fine_dim = d2       # per-point feature dim at finest PT level

        d_init = max(32, d0 // 2)
        self.embed = nn.Sequential(
            nn.Linear(3, d_init), nn.ReLU(inplace=True), nn.Linear(d_init, d_init))

        self.td0 = _TransitionDown(d_init, d0, n_pts=n_pts[0], k=k)
        self.pt0 = nn.ModuleList([_PTLayer(d0, k) for _ in range(2)])
        self.ln0 = nn.ModuleList([nn.LayerNorm(d0) for _ in range(2)])

        self.td1 = _TransitionDown(d0, d1, n_pts=n_pts[1], k=k)
        self.pt1 = nn.ModuleList([_PTLayer(d1, k) for _ in range(2)])
        self.ln1 = nn.ModuleList([nn.LayerNorm(d1) for _ in range(2)])

        self.td2 = _TransitionDown(d1, d2, n_pts=n_pts[2], k=k)
        self.pt2 = nn.ModuleList([_PTLayer(d2, k) for _ in range(2)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(d2) for _ in range(2)])

    def forward(self, x: torch.Tensor):
        """x: (B, 3, N)  →  global_feat (B, d2*2)"""
        xyz  = x[:, :3, :].transpose(1, 2).contiguous()  # (B,N,3)
        feat = self.embed(xyz)                             # (B,N,d_init)

        # pre-FPS: N → pre_fps_n (spatial thinning before TD0)
        pre_n   = min(self.pre_fps_n, xyz.shape[1])
        pre_idx = _fps(xyz, pre_n)
        xyz  = _gather_pts(xyz,  pre_idx)
        feat = _gather_pts(feat, pre_idx)

        # Stage 0
        xyz, feat = self.td0(xyz, feat)
        for pt, ln in zip(self.pt0, self.ln0):
            feat = ln(feat + pt(xyz, feat))

        # Stage 1
        xyz, feat = self.td1(xyz, feat)
        for pt, ln in zip(self.pt1, self.ln1):
            feat = ln(feat + pt(xyz, feat))

        # Stage 2
        xyz, feat = self.td2(xyz, feat)
        for pt, ln in zip(self.pt2, self.ln2):
            feat = ln(feat + pt(xyz, feat))

        # Global feature: max + mean → cat
        global_feat = torch.cat([feat.max(1)[0], feat.mean(1)], dim=1)  # (B, d2*2)
        return global_feat


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 — PointNet++ MSG  (conditioned on PT global feature)
# ══════════════════════════════════════════════════════════════════════════════

class _SAMsgWrapper(nn.Module):
    """Thin wrapper that normalises the PointnetSAModuleMSG / legacy interface."""

    def __init__(self, npoint, radii, nsamples, mlps, use_xyz=True):
        super().__init__()
        if _USE_OPS_SA:
            self._m = _SAModuleMSG(npoint=npoint, radii=radii,
                                   nsamples=nsamples, mlps=mlps, use_xyz=use_xyz)
        else:
            assert _LegacySAMsg is not None, \
                "Neither pointnet2_ops nor pointnet2_utils is available."
            in_channel = mlps[0][0]
            mlp_list   = [m[1:] for m in mlps]
            self._m    = _LegacySAMsg(npoint, radii, nsamples, in_channel, mlp_list)
            self._legacy = True

    def forward(self, xyz, features):
        """
        xyz       : (B, N, 3)
        features  : (B, C, N) or None
        returns     new_xyz (B, M, 3), new_feat (B, C', M)
        """
        if _USE_OPS_SA:
            return self._m(xyz, features)         # already new API
        # legacy API: xyz (B,3,N), features (B,C,N) → new_xyz(B,3,M), new_feat(B,C',M)
        xyz_t = xyz.transpose(1, 2).contiguous()
        new_xyz, new_feat = self._m(xyz_t, features)
        return new_xyz.transpose(1, 2).contiguous(), new_feat


class PointNet2ConditionedBackbone(nn.Module):
    """
    PointNet++ MSG that takes the PT global feature as initial per-point conditioning.

    Pipeline:
      1. Project PT global feat  →  cond (B, cond_dim)
      2. Broadcast cond to every input point → (B, cond_dim, N)
      3. SA1 MSG on (xyz, cond_feat)         → (B, M1, 3), (B, C1, M1)
      4. SA2 MSG hierarchically              → (B, M2, 3), (B, C2, M2)
      5. Global max pool                     → (B, C2)
    """

    # SA radii / nsamples
    SA1_RADII    = [0.05, 0.10, 0.20]
    SA1_NSAMPLES = [16,   32,   64  ]
    SA2_RADII    = [0.10, 0.20, 0.40]
    SA2_NSAMPLES = [32,   64,  128  ]

    def __init__(self, pt_feat_dim: int, cond_dim: int = 128):
        super().__init__()
        self.cond_proj = nn.Sequential(
            nn.Linear(pt_feat_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.ReLU(inplace=True),
        )
        c = cond_dim
        # SA1: initial per-point feature = cond_dim (broadcast)
        # mlps[i] = [in_chan, d1, d2]; in_chan = c (cond) for use_xyz=True the
        # library prepends 3 internally, but with our wrapper in_channel is just c.
        self.sa1 = _SAMsgWrapper(
            npoint=1024,
            radii=self.SA1_RADII, nsamples=self.SA1_NSAMPLES,
            mlps=[[c, 32, 32, 64], [c, 64, 64, 128], [c, 64, 96, 128]],
            use_xyz=True)
        # SA1 out: 64+128+128 = 320
        self.sa2 = _SAMsgWrapper(
            npoint=256,
            radii=self.SA2_RADII, nsamples=self.SA2_NSAMPLES,
            mlps=[[320, 64, 64, 128], [320, 128, 128, 256], [320, 128, 128, 256]],
            use_xyz=True)
        # SA2 out: 128+256+256 = 640
        self.out_dim = 640

    def forward(self, x: torch.Tensor, pt_global_feat: torch.Tensor):
        """
        x             : (B, 3, N)
        pt_global_feat: (B, pt_feat_dim)
        returns       : xyz1 (B, M1, 3), feat1 (B, 320, M1), hier_feat (B, 640)
                        xyz1/feat1 are exposed for the heatmap score heads.
        """
        B, _, N = x.shape
        xyz = x[:, :3, :].transpose(1, 2).contiguous()    # (B,N,3)

        # Project PT global feature and broadcast to all N points
        cond = self.cond_proj(pt_global_feat)              # (B, cond_dim)
        cond_pts = cond.unsqueeze(2).expand(-1, -1, N)     # (B, cond_dim, N)

        # SA1
        xyz1, feat1 = self.sa1(xyz, cond_pts)              # (B,M1,3), (B,320,M1)
        # SA2
        xyz2, feat2 = self.sa2(xyz1, feat1)                # (B,M2,3), (B,640,M2)

        # Global max pool
        return xyz1, feat1, feat2.max(dim=2)[0]            # xyz1, feat1, (B, 640)


# ══════════════════════════════════════════════════════════════════════════════
# Full cascaded network
# ══════════════════════════════════════════════════════════════════════════════

class CascadedLandmarkNet(nn.Module):
    """
    Input Point Cloud  (B, 3, 16384)
      │
    Point Transformer → Global Feature (B, 512)
      │
    PointNet++ conditioned on PT global feat → Hierarchical Feature (B, 640)
      │
        Single Heatmap Head (per landmark) on SA1 points
            │
        soft-argmax on xyz1 → (B, n_landmarks, 3)
    """

    def __init__(
        self,
        n_landmarks: int = 9,
        pt_dims=(64, 128, 256),    # PT channel widths
        pt_n_pts=(2048, 512, 128), # PT downsample targets
        pt_k: int = 16,
        pt_pre_fps: int = 4096,
        pn2_cond_dim: int = 128,
    ):
        super().__init__()
        self.n_landmarks = n_landmarks

        # ── Point Transformer encoder ────────────────────────────────────────
        self.pt_encoder = PointTransformerEncoder(
            dims=pt_dims, n_pts=pt_n_pts, k=pt_k, pre_fps_n=pt_pre_fps)
        pt_global_dim = self.pt_encoder.out_dim      # d2*2, default 512

        # ── PointNet++ with condition ────────────────────────────────────────
        self.pn2 = PointNet2ConditionedBackbone(
            pt_feat_dim=pt_global_dim,
            cond_dim=pn2_cond_dim,
        )

        # ── Per-landmark score heads (heatmap over SA1 points) ───────────────
        # feat1 from SA1 has channel=320; produce 1 score per point per landmark
        sa1_feat_dim = 320
        self.score_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(sa1_feat_dim, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                nn.Conv1d(128, 64, 1),           nn.BatchNorm1d(64),  nn.ReLU(inplace=True),
                nn.Conv1d(64, 1, 1),
            )
            for _ in range(n_landmarks)
        ])

    def forward(self, x: torch.Tensor):
        """
        x : (B, 3, N)
        returns: dict with keys
          'coords'  : (B, n_landmarks, 3)  – soft-argmax over SA1 points
          'scores'  : list of (B, M1) raw logits, one per landmark
          'xyz1'    : (B, M1, 3)           – SA1 point positions
        """
        # 1. Point Transformer → global feature
        pt_feat = self.pt_encoder(x)                       # (B, 512)

        # 2. PointNet++ conditioned on PT global feature → xyz1, feat1, hier_feat
        xyz1, feat1, _ = self.pn2(x, pt_feat)             # (B,M1,3), (B,320,M1), _

        # 3. Heatmap score heads → per-landmark soft-argmax on SA1 points
        scores_list = []
        coord_list = []
        for k, head in enumerate(self.score_heads):
            s = head(feat1).squeeze(1)                     # (B, M1)
            scores_list.append(s)
            w = torch.softmax(s, dim=1)                    # (B, M1)
            # soft-argmax: weighted sum of SA1 point positions
            coord = (w.unsqueeze(-1) * xyz1).sum(1)        # (B, 3)
            coord_list.append(coord)
        coords = torch.stack(coord_list, dim=1)            # (B, L, 3)

        return {
            "coords":  coords,
            "scores":  scores_list,
            "xyz1":    xyz1,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Constants & hyper-parameters
# ══════════════════════════════════════════════════════════════════════════════

LANDMARK_NAMES = [
    "glabella", "nasion", "rhinion", "nasal_tip", "subnasale",
    "alare_r", "alare_l", "zygion_r", "zygion_l",
]
N_LANDMARKS   = len(LANDMARK_NAMES)
MAX_POINTS    = 16384
SEEDS         = [42, 123, 2024]
SIGMA_LIST    = [0.03, 0.04, 0.05]
SIGMA_DEFAULT = 0.04
SNAP_KNN      = 10
LAMBDA_H      = 0.5      # weight for heatmap KL loss

BATCH_SIZE   = 4
NUM_EPOCHS   = 400
LR           = 3e-4
LR_MIN       = 5e-6
DROPOUT      = 0.4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device: {device}")


# ══════════════════════════════════════════════════════════════════════════════
# Data utilities
# ══════════════════════════════════════════════════════════════════════════════

def _fps_np(pts, n, seed=None):
    if device.type == "cuda" and pts.shape[0] >= n:
        try:
            t   = torch.from_numpy(pts).float().unsqueeze(0).to(device)
            idx = _fps(t, n)
            return pts[idx[0].cpu().numpy()]
        except Exception:
            pass
    rng = np.random.RandomState(seed if seed is not None else 0)
    idx = rng.choice(pts.shape[0], n, replace=pts.shape[0] < n)
    return pts[idx]


def sample_mesh_uniform(vertices, triangles, n_points, seed=None):
    rng = np.random.RandomState(seed if seed is not None else 0)
    v0, v1, v2 = vertices[triangles[:,0]], vertices[triangles[:,1]], vertices[triangles[:,2]]
    areas = np.maximum(0.5 * np.linalg.norm(np.cross(v1-v0, v2-v0), axis=1), 1e-12)
    probs = areas / areas.sum()
    chosen = rng.choice(len(triangles), size=n_points, p=probs)
    r1 = rng.rand(n_points, 1).astype(np.float32)
    r2 = rng.rand(n_points, 1).astype(np.float32)
    mask = (r1 + r2) > 1.0; r1[mask] = 1-r1[mask]; r2[mask] = 1-r2[mask]
    return ((1-r1-r2)*v0[chosen] + r1*v1[chosen] + r2*v2[chosen]).astype(np.float32)


def load_data():
    sample_names = sorted([d for d in os.listdir(EXPORT_ROOT)
                           if os.path.isdir(os.path.join(EXPORT_ROOT, d))])
    X_list, Y_list, S_list, valid, clouds, tris = [], [], [], [], [], []
    n_mesh = 0
    for name in tqdm(sample_names, desc="loading", ascii=True, file=sys.stdout):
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
        centroid = pc.mean(0); pc_c = pc - centroid
        scale = float(np.std(pc_c)) or 1.0
        pc_c /= scale; lm9_c = (lm9 - centroid) / scale
        ss = abs(hash(name)) % 10000
        if os.path.exists(tri_p):
            pc_fps = sample_mesh_uniform(pc_c, np.load(tri_p), MAX_POINTS, seed=ss)
        else:
            pc_fps = _fps_np(pc_c, MAX_POINTS, seed=ss)
        X_list.append(pc_fps.T.astype(np.float32))
        Y_list.append(lm9_c.astype(np.float32))
        S_list.append(np.float32(scale))
        valid.append(name)
        clouds.append(pc_c.astype(np.float32))
        if os.path.exists(tri_p):
            tris.append(np.load(tri_p)); n_mesh += 1
        else:
            tris.append(None)
    X = np.stack(X_list); Y = np.stack(Y_list); S = np.array(S_list, dtype=np.float32)
    print(f"[data] {len(X)} samples, {n_mesh} with triangle mesh")
    return X, Y, S, valid, clouds, tris


def augment_batch(pc, lbl, dev):
    """pc:(B,3,N), lbl:(B,9,3)"""
    pc = pc.to(dev); lbl = lbl.to(dev)
    B, _, N = pc.shape
    # random yaw rotation ±15°
    th  = torch.rand(B,1,1,device=dev)*(2*np.pi/12) - np.pi/12
    c, s = torch.cos(th), torch.sin(th)
    rot = torch.zeros(B,3,3,device=dev)
    rot[:,0,0]=c.flatten(); rot[:,0,1]=-s.flatten()
    rot[:,1,0]=s.flatten(); rot[:,1,1]= c.flatten(); rot[:,2,2]=1.0
    pc_r  = torch.bmm(pc.transpose(1,2), rot)
    lbl_r = torch.bmm(lbl.reshape(B*N_LANDMARKS,1,3),
                      rot.repeat_interleave(N_LANDMARKS,0)).reshape(B,N_LANDMARKS,3)
    # scale jitter ±5%
    sc = torch.rand(B,1,1,device=dev)*0.10 + 0.95
    pc_r  = pc_r  * sc
    lbl_r = lbl_r * sc.squeeze(-1).unsqueeze(-1)
    # translation jitter
    sh = torch.rand(B,1,3,device=dev)*0.04 - 0.02
    pc_r  = pc_r  + sh
    lbl_r = lbl_r + sh.squeeze(1).unsqueeze(1)
    # point noise
    pc_r  = pc_r  + torch.randn(B,N,3,device=dev)*0.005
    # L-R flip (prob 0.2); alare_r(5)↔alare_l(6), zygion_r(7)↔zygion_l(8)
    fi = (torch.rand(B,device=dev) < 0.2).nonzero(as_tuple=True)[0]
    if len(fi):
        pc_r [fi, :, 0] = -pc_r [fi, :, 0]
        lbl_r[fi, :, 0] = -lbl_r[fi, :, 0]
        s5 = lbl_r[fi, 5].clone(); s7 = lbl_r[fi, 7].clone()
        lbl_r[fi, 5] = lbl_r[fi, 6]; lbl_r[fi, 6] = s5
        lbl_r[fi, 7] = lbl_r[fi, 8]; lbl_r[fi, 8] = s7
    return pc_r.transpose(1,2), lbl_r


# ══════════════════════════════════════════════════════════════════════════════
# Surface snap utilities
# ══════════════════════════════════════════════════════════════════════════════

def snap_to_nearest(pred, pc_full):
    return pc_full[np.argmin(np.linalg.norm(pc_full - pred, axis=1))]


def _closest_on_tris(p, v0, v1, v2):
    p  = p.astype(np.float64)
    v0 = v0.astype(np.float64); v1 = v1.astype(np.float64); v2 = v2.astype(np.float64)
    ab=v1-v0; ac=v2-v0; ap=p-v0
    d1=(ab*ap).sum(1); d2=(ac*ap).sum(1)
    bp=p-v1; d3=(ab*bp).sum(1); d4=(ac*bp).sum(1)
    cp=p-v2; d5=(ab*cp).sum(1); d6=(ac*cp).sum(1)
    vc=d1*d4-d3*d2; vb=d5*d2-d1*d6; va=d3*d6-d5*d4
    denom=va+vb+vc; T=len(v0)
    result=np.empty((T,3),dtype=np.float64)
    m=(d1<=0)&(d2<=0);                    result[m]=v0[m]
    m2=(d3>=0)&(d4<=d3)&~m;              result[m2]=v1[m2]
    m3=(d6>=0)&(d5<=d6)&~m&~m2;         result[m3]=v2[m3]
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
    mi=~done
    if mi.any():
        d=denom[mi]; safe=np.abs(d)>1e-30
        vc_=np.where(safe,vb[mi]/np.where(safe,d,1.0),1/3.0)
        wc_=np.where(safe,vc[mi]/np.where(safe,d,1.0),1/3.0)
        result[mi]=v0[mi]+vc_[:,None]*ab[mi]+wc_[:,None]*ac[mi]
    return result


def snap_to_mesh(pred, pc_full, tri):
    if tri is None or len(tri) == 0:
        return snap_to_nearest(pred, pc_full)
    v0=pc_full[tri[:,0]]; v1=pc_full[tri[:,1]]; v2=pc_full[tri[:,2]]
    c = _closest_on_tris(pred, v0, v1, v2)
    return c[np.argmin(np.linalg.norm(c - pred.astype(np.float64), axis=1))].astype(np.float32)


def percentile_stats(errors):
    errs = np.array(errors)
    return {"mean": float(np.mean(errs)), "std": float(np.std(errs)),
            "median": float(np.median(errs)), "p75": float(np.percentile(errs, 75)),
            "p90": float(np.percentile(errs, 90)), "p95": float(np.percentile(errs, 95))}


# ══════════════════════════════════════════════════════════════════════════════
# Heatmap loss
# ══════════════════════════════════════════════════════════════════════════════

def gaussian_heatmap_kl(scores: torch.Tensor, xyz1: torch.Tensor,
                        gt: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    KL divergence between predicted score distribution and Gaussian target.

    scores : (B, M1)   – raw logits over SA1 points for one landmark
    xyz1   : (B, M1, 3)– SA1 point positions
    gt     : (B, 3)    – ground-truth landmark coordinate
    sigma  : float     – Gaussian bandwidth (normalised space)
    """
    dist2 = ((xyz1.float() - gt.unsqueeze(1).float()) ** 2).sum(-1)  # (B, M1)
    tgt   = torch.exp(-dist2 / (2.0 * sigma ** 2))                   # (B, M1)
    tgt   = tgt / (tgt.sum(1, keepdim=True) + 1e-8)                  # normalise
    log_p = F.log_softmax(scores.float(), dim=1)                      # (B, M1)
    kl    = (tgt * (torch.log(tgt + 1e-8) - log_p)).sum(1).mean()    # scalar
    return kl


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def make_loader(X, Y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(Y).float())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def _compute_total_loss(output, gt, sigma: float, lambda_h: float):
    coords = output["coords"]
    scores = output["scores"]
    xyz1   = output["xyz1"]

    loss_coord = F.smooth_l1_loss(coords, gt)
    loss_h = torch.zeros(1, device=gt.device)
    if lambda_h > 0.0:
        for k in range(N_LANDMARKS):
            loss_h = loss_h + gaussian_heatmap_kl(scores[k], xyz1, gt[:, k, :], sigma)
        loss_h = loss_h / N_LANDMARKS
    total = loss_coord + lambda_h * loss_h
    return total, loss_coord, loss_h


@torch.no_grad()
def _validate(model: CascadedLandmarkNet, loader, sigma: float, lambda_h: float):
    model.eval()
    acc = 0.0; acc_coord = 0.0; acc_h = 0.0
    n = max(1, len(loader))
    for pc, gt in loader:
        pc = pc.to(device)
        gt = gt.to(device)
        output = model(pc)
        total, coord, heat = _compute_total_loss(output, gt, sigma=sigma, lambda_h=lambda_h)
        acc += total.item(); acc_coord += coord.item(); acc_h += heat.item()
    return {
        "total": acc / n,
        "coord": acc_coord / n,
        "heat": acc_h / n,
    }


@torch.no_grad()
def predict(model: CascadedLandmarkNet, X: np.ndarray, batch_size: int = 4):
    """
    Returns (N, 9, 3) numpy array.
    Uses single heatmap output coordinates.
    """
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        pc = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        output = model(pc)
        coords = output["coords"]
        out.append(coords.cpu().numpy())
    return np.concatenate(out)


def train(model: CascadedLandmarkNet, train_loader, epochs: int, lr: float, tag: str,
          sigma: float = SIGMA_DEFAULT, lambda_h: float = LAMBDA_H,
          val_loader=None, patience: int = 30, min_delta: float = 1e-4):
    print(f"\n[Train]  epochs={epochs}  lr={lr}  sigma={sigma}  λ_h={lambda_h}"
          f"  patience={patience}  tag={tag}")
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR_MIN)
    best_metric = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0

    for ep in range(1, epochs+1):
        model.train(); acc = 0.0; acc_coord = 0.0; acc_h = 0.0
        for pc, gt in train_loader:
            pc_a, gt_a = augment_batch(pc, gt, device)    # (B,3,N), (B,9,3)
            opt.zero_grad()
            output = model(pc_a)
            loss, loss_coord, loss_h = _compute_total_loss(
                output, gt_a, sigma=sigma, lambda_h=lambda_h)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            acc   += loss.item()
            acc_coord += loss_coord.item()
            acc_h += loss_h.item()
        sched.step()

        tr_n = max(1, len(train_loader))
        tr_total = acc / tr_n
        tr_coord = acc_coord / tr_n
        tr_heat  = acc_h / tr_n

        if val_loader is not None and len(val_loader) > 0:
            val_stats = _validate(model, val_loader, sigma=sigma, lambda_h=lambda_h)
            monitor = val_stats["total"]
            msg = (f"  ep{ep:4d}  tr_total={tr_total:.5f} tr_coord={tr_coord:.5f}"
                   f" tr_heat={tr_heat:.5f}  val_total={val_stats['total']:.5f}")
        else:
            monitor = tr_total
            msg = (f"  ep{ep:4d}  total={tr_total:.5f}  coord={tr_coord:.5f}"
                   f"  heatmap={tr_heat:.5f}")

        improved = monitor < (best_metric - min_delta)
        if improved:
            best_metric = monitor
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if ep % 25 == 0 or ep == 1 or ep == epochs or improved:
            print(msg)

        if patience > 0 and bad_epochs >= patience:
            print(f"  [EarlyStop] no improvement for {patience} epochs."
                  f" best_epoch={best_epoch} best_metric={best_metric:.5f}")
            break

    model.load_state_dict(best_state)
    print(f"  [Best] epoch={best_epoch} monitor={best_metric:.5f}")
    return model, {
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric),
        "stopped_early": bool(best_epoch < epochs),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(model, Xte, Yte, Ste, full_clouds_te, tris_te,
             tag, sample_names_te=None, outlier_topk=10):
    preds = predict(model, Xte)                               # (N,9,3)

    per_lm_raw    = [[] for _ in range(N_LANDMARKS)]
    per_lm_snmesh = [[] for _ in range(N_LANDMARKS)]
    rows = []
    error_records = []
    sq_raw_all = []
    sq_snap_all = []

    for i in range(len(Xte)):
        pc_full = full_clouds_te[i]
        tri     = tris_te[i] if tris_te else None
        sc      = Ste[i]
        er, ess = [], []
        for k in range(N_LANDMARKS):
            gt   = Yte[i, k]
            pr   = preds[i, k]
            ss   = snap_to_mesh(pr, pc_full, tri)
            e_r  = float(np.linalg.norm(pr - gt) * sc)
            e_ss = float(np.linalg.norm(ss   - gt) * sc)
            e2_r = float(e_r * e_r)
            e2_ss = float(e_ss * e_ss)
            per_lm_raw   [k].append(e_r)
            per_lm_snmesh[k].append(e_ss)
            er.append(e_r); ess.append(e_ss)
            sq_raw_all.append(e2_r)
            sq_snap_all.append(e2_ss)
            sname = sample_names_te[i] if sample_names_te else f"sample_{i:03d}"
            error_records.append({
                "sample": sname,
                "sample_index": int(i),
                "landmark": LANDMARK_NAMES[k],
                "landmark_index": int(k),
                "raw_error_mm": e_r,
                "raw_squared_error_mm2": e2_r,
                "snap_mesh_error_mm": e_ss,
                "snap_mesh_squared_error_mm2": e2_ss,
            })
        rows.append({"sample": sname,
                     "raw_mean":        float(np.mean(er)),
                     "raw_mse_mm2":     float(np.mean(np.square(er))),
                     "raw_rmse_mm":     float(np.sqrt(np.mean(np.square(er)))),
                     "snap_mesh_mean":  float(np.mean(ess)),
                     "snap_mesh_mse_mm2": float(np.mean(np.square(ess))),
                     "snap_mesh_rmse_mm": float(np.sqrt(np.mean(np.square(ess)))),
                     "per_landmark": {
                         lm: {"raw": er[k], "snap_mesh": ess[k]}
                         for k, lm in enumerate(LANDMARK_NAMES)}})

    print(f"\n{'='*70}")
    print(f"  Eval [{tag}]  N={len(Xte)}")
    print(f"{'='*70}")
    print(f"  {'landmark':<12} {'raw':>9} {'snap-mesh':>11}  (mean mm)")
    print(f"  {'-'*35}")
    all_r = []; all_ss = []
    per_lm_results = {}
    for k, lm in enumerate(LANDMARK_NAMES):
        r_m  = np.mean(per_lm_raw   [k])
        ss_m = np.mean(per_lm_snmesh[k])
        print(f"  {lm:<12} {r_m:>9.3f} {ss_m:>11.3f}")
        all_r  += per_lm_raw   [k]
        all_ss += per_lm_snmesh[k]
        per_lm_results[lm] = {
            "raw":       percentile_stats(per_lm_raw   [k]),
            "snap_mesh": percentile_stats(per_lm_snmesh[k]),
        }
    print(f"  {'-'*35}")
    rs = percentile_stats(all_r); sss = percentile_stats(all_ss)
    mse_raw = float(np.mean(sq_raw_all)) if sq_raw_all else float("nan")
    mse_snap = float(np.mean(sq_snap_all)) if sq_snap_all else float("nan")
    rmse_raw = float(np.sqrt(mse_raw)) if sq_raw_all else float("nan")
    rmse_snap = float(np.sqrt(mse_snap)) if sq_snap_all else float("nan")
    print(f"  {'OVERALL':<12} {rs['mean']:>9.3f} {sss['mean']:>11.3f}  mean")
    print(f"  {'std':<12} {rs['std']:>9.3f} {sss['std']:>11.3f}")
    print(f"  {'median':<12} {rs['median']:>9.3f} {sss['median']:>11.3f}")
    print(f"  {'P90':<12} {rs['p90']:>9.3f} {sss['p90']:>11.3f}")
    print(f"  {'MSE(mm^2)':<12} {mse_raw:>9.3f} {mse_snap:>11.3f}")
    print(f"  {'RMSE(mm)':<12} {rmse_raw:>9.3f} {rmse_snap:>11.3f}")
    topk  = max(1, min(int(outlier_topk), len(rows)))
    worst = sorted(rows, key=lambda x: x["snap_mesh_mean"], reverse=True)[:topk]
    print(f"\n  Top-{topk} outliers (snap-mesh):")
    print(f"  {'rank':<5} {'sample':<28} {'snap-mesh':>10} {'raw':>8}")
    print("  " + "-"*58)
    for rank, row in enumerate(worst, 1):
        print(f"  {rank:<5} {row['sample']:<28} {row['snap_mesh_mean']:>10.3f}"
              f" {row['raw_mean']:>8.3f}")
    print(f"{'='*70}\n")
    return {
        "per_landmark": per_lm_results,
        "overall": {
            "raw": rs,
            "snap_mesh": sss,
            "mse": {"raw": mse_raw, "snap_mesh": mse_snap},
            "rmse": {"raw": rmse_raw, "snap_mesh": rmse_snap},
        },
        "per_sample": rows,
        "error_records": error_records,
        "outliers": {"top_k": topk, "top_samples": worst},
    }


# ══════════════════════════════════════════════════════════════════════════════
# Per-seed pipeline
# ══════════════════════════════════════════════════════════════════════════════

def _make_kfold_indices(n_samples: int, n_splits: int, seed: int):
    n_splits = int(max(2, min(n_splits, n_samples)))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=np.int64)
    fold_sizes[:(n_samples % n_splits)] += 1
    folds, cur = [], 0
    for fs in fold_sizes:
        val_idx = perm[cur:cur + fs]
        train_idx = np.concatenate([perm[:cur], perm[cur + fs:]])
        folds.append((train_idx, val_idx))
        cur += fs
    return folds

def run_one_seed(seed, X, Y, Scales, names, full_clouds, tris, args, eval_only=False):
    tag = f"seed{seed}_ep{args.epochs}"
    print(f"\n{'#'*68}\n  SEED={seed}\n{'#'*68}\n")

    rng = np.random.RandomState(seed)
    n_samples = len(X)
    n_test = max(1, int(round(n_samples * 0.20)))
    perm = rng.permutation(n_samples)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    if len(train_idx) == 0:
        return None

    Xtr, Ytr = X[train_idx], Y[train_idx]
    Xte, Yte, Ste = X[test_idx], Y[test_idx], Scales[test_idx]
    names_te = [names[i] for i in test_idx]
    clouds_te = [full_clouds[i] for i in test_idx]
    tris_te = [tris[i] for i in test_idx] if tris else None

    print(f"  holdout split: train={len(Xtr)} test={len(Xte)} (80/20)")

    inner_folds = _make_kfold_indices(len(Xtr), args.train_kfolds, seed + 1000)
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
        Xtr_sub, Ytr_sub = Xtr[tr_idx_inner], Ytr[tr_idx_inner]
        Xva, Yva = Xtr[val_idx_inner], Ytr[val_idx_inner]
        print(f"\n  [Inner {inner_no}/{args.train_kfolds}] train={len(Xtr_sub)} val={len(Xva)} test={len(Xte)}")

        model_path = os.path.join(MODELS_DIR, f"cascaded_v5_{inner_tag}.pth")
        model = CascadedLandmarkNet(
            n_landmarks=N_LANDMARKS,
            pt_dims=tuple(args.pt_dims),
            pt_n_pts=tuple(args.pt_n_pts),
            pt_k=args.pt_k,
            pt_pre_fps=args.pt_pre_fps,
            pn2_cond_dim=args.pn2_cond_dim,
        ).to(device)

        train_info = None
        if eval_only:
            if not os.path.exists(model_path):
                print(f"[skip] model not found: {model_path}")
                continue
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
        else:
            train_loader = make_loader(Xtr_sub, Ytr_sub, batch_size=args.batch_size, shuffle=True)
            val_loader = make_loader(Xva, Yva, batch_size=args.batch_size, shuffle=False)
            model, train_info = train(model, train_loader, epochs=args.epochs, lr=args.lr, tag=inner_tag,
                                      sigma=args.sigma, lambda_h=args.lambda_h,
                                      val_loader=val_loader,
                                      patience=args.patience,
                                      min_delta=args.min_delta)
            os.makedirs(MODELS_DIR, exist_ok=True)
            torch.save({"model": model.state_dict(), "config": vars(args),
                        "seed": seed, "split": "80_20_holdout",
                        "inner_fold": inner_no, "train_info": train_info}, model_path)
            print(f"[save] model -> {model_path}")

        res = evaluate(model, Xte, Yte, Ste, clouds_te, tris_te,
                       tag=inner_tag, sample_names_te=names_te,
                       outlier_topk=args.outlier_topk)
        res["seed"] = seed
        res["split"] = "80_20_holdout"
        res["inner_fold"] = inner_no
        if train_info is not None:
            res["train_info"] = train_info
        out_path = os.path.join(RESULTS_DIR, f"cascaded_v5_eval_{inner_tag}.json")
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[save] eval -> {out_path}")
        fold_results.append(res)

    if not fold_results:
        return None

    print("\n" + "="*68)
    print(f"  Seed {seed} summary (80/20 outer + {len(fold_results)} inner folds)")
    print("="*68)
    metrics = ["raw", "snap_mesh"]
    for m in metrics:
        vals = [r["overall"][m]["mean"] for r in fold_results]
        print(f"  {m:<15}  mean={np.mean(vals):.3f}  std={np.std(vals):.3f}  mm")
    mse_raw_vals = [r["overall"]["mse"]["raw"] for r in fold_results]
    mse_snap_vals = [r["overall"]["mse"]["snap_mesh"] for r in fold_results]
    rmse_raw_vals = [r["overall"]["rmse"]["raw"] for r in fold_results]
    rmse_snap_vals = [r["overall"]["rmse"]["snap_mesh"] for r in fold_results]
    print(f"  {'mse':<15}  raw={np.mean(mse_raw_vals):.3f}  snap_mesh={np.mean(mse_snap_vals):.3f}  mm^2")
    print(f"  {'rmse':<15}  raw={np.mean(rmse_raw_vals):.3f}  snap_mesh={np.mean(rmse_snap_vals):.3f}  mm")

    per_landmark = {}
    for lm in LANDMARK_NAMES:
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
                "std": float(np.std([r["overall"]["raw"]["mean"] for r in fold_results]))
            },
            "snap_mesh": {
                "mean": float(np.mean([r["overall"]["snap_mesh"]["mean"] for r in fold_results])),
                "std": float(np.std([r["overall"]["snap_mesh"]["mean"] for r in fold_results]))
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
    out_sum = os.path.join(RESULTS_DIR, f"cascaded_v5_holdout_innerkfold_summary_seed{seed}.json")
    with open(out_sum, "w", encoding="utf-8") as f:
        json.dump(seed_summary, f, indent=2, ensure_ascii=False)
    print(f"[save] seed summary -> {out_sum}")
    return seed_summary


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only",    action="store_true")
    ap.add_argument("--seed",         type=int,   default=None)
    ap.add_argument("--train-kfolds", type=int,   default=5,
                    help="Inner K-fold count on training split (outer test fixed by 80/20)")
    ap.add_argument("--train-fold",   type=int,   default=None,
                    help="Run only one inner fold (1-based), default runs all inner folds")
    ap.add_argument("--epochs",       type=int,   default=NUM_EPOCHS)
    ap.add_argument("--batch-size",   type=int,   default=BATCH_SIZE)
    ap.add_argument("--lr",           type=float, default=LR)
    ap.add_argument("--outlier-topk", type=int,   default=10)
    # PT architecture
    ap.add_argument("--pt-dims",    type=int, nargs=3, default=[64, 128, 256],
                    metavar=("D0","D1","D2"), help="PT channel widths")
    ap.add_argument("--pt-n-pts",   type=int, nargs=3, default=[2048, 512, 128],
                    metavar=("M0","M1","M2"), help="PT downsample targets")
    ap.add_argument("--pt-k",       type=int,   default=16,   help="PT kNN neighbours")
    ap.add_argument("--pt-pre-fps", type=int,   default=4096, help="PT pre-FPS size")
    # PN++ architecture
    ap.add_argument("--pn2-cond-dim", type=int,   default=128)
    # Heatmap
    ap.add_argument("--sigma",    type=float, default=SIGMA_DEFAULT,
                    help="Gaussian heatmap bandwidth (normalised space)")
    ap.add_argument("--lambda-h", type=float, default=LAMBDA_H,
                    help="Weight for heatmap KL loss")
    ap.add_argument("--patience",  type=int,   default=30,
                    help="Early stopping patience (epochs without val improvement)")
    ap.add_argument("--min-delta", type=float, default=1e-4,
                    help="Minimum validation improvement to reset patience")
    args = ap.parse_args()

    n_params = sum(p.numel() for p in CascadedLandmarkNet(
        pt_dims=tuple(args.pt_dims), pt_n_pts=tuple(args.pt_n_pts),
        pt_k=args.pt_k, pt_pre_fps=args.pt_pre_fps,
        pn2_cond_dim=args.pn2_cond_dim).parameters())
    print(f"[Config] CascadedLandmarkNet  params={n_params/1e6:.2f}M")
    print(f"         PT dims={args.pt_dims}  n_pts={args.pt_n_pts}  k={args.pt_k}")
    print(f"         PN++ cond_dim={args.pn2_cond_dim}  epochs={args.epochs}  lr={args.lr}")
    print(f"         Split=80/20 holdout (outer), inner_kfolds={args.train_kfolds}"
          f"  single_inner_fold={args.train_fold}")
    print(f"         EarlyStop patience={args.patience}  min_delta={args.min_delta}"
          f"  (monitor=inner-val loss)")

    X, Y, Scales, names, full_clouds, tris = load_data()
    seed_list = [args.seed] if args.seed is not None else SEEDS

    all_results = []
    for seed in seed_list:
        res = run_one_seed(seed, X, Y, Scales, names, full_clouds, tris,
                           args=args, eval_only=args.eval_only)
        if res:
            all_results.append(res)

    if len(all_results) > 1:
        print("\n" + "="*68)
        print(f"  Multi-seed summary  ({len(all_results)} seeds)")
        print("="*68)
        metrics = ["raw", "snap_mesh"]
        for m in metrics:
            vals = [r["overall"][m]["mean"] for r in all_results]
            print(f"  {m:<15}  mean={np.mean(vals):.3f}  std={np.std(vals):.3f}  mm")
        mse_raw_vals = [r["overall"]["mse"]["raw"] for r in all_results]
        mse_snap_vals = [r["overall"]["mse"]["snap_mesh"] for r in all_results]
        rmse_raw_vals = [r["overall"]["rmse"]["raw"] for r in all_results]
        rmse_snap_vals = [r["overall"]["rmse"]["snap_mesh"] for r in all_results]
        print(f"  {'mse':<15}  raw={np.mean(mse_raw_vals):.3f}  snap_mesh={np.mean(mse_snap_vals):.3f}  mm^2")
        print(f"  {'rmse':<15}  raw={np.mean(rmse_raw_vals):.3f}  snap_mesh={np.mean(rmse_snap_vals):.3f}  mm")
        print()
        print(f"  {'landmark':<12} {'raw mean':>10} {'±std':>6}  {'snap-mesh mean':>15} {'±std':>6}")
        print("  " + "-"*55)
        for lm in LANDMARK_NAMES:
            rm = [r["per_landmark"][lm]["raw"]["mean"]       for r in all_results]
            sm = [r["per_landmark"][lm]["snap_mesh"]["mean"] for r in all_results]
            print(f"  {lm:<12} {np.mean(rm):>10.3f} {np.std(rm):>6.3f}"
                  f"  {np.mean(sm):>15.3f} {np.std(sm):>6.3f}")
        summary = {
            "seeds": [r["seed"] for r in all_results],
            "metrics": {
                **{m: {"mean": float(np.mean([r["overall"][m]["mean"] for r in all_results])),
                       "std":  float(np.std ([r["overall"][m]["mean"] for r in all_results]))}
                   for m in metrics},
                "mse": {
                    "raw": float(np.mean([r["overall"]["mse"]["raw"] for r in all_results])),
                    "snap_mesh": float(np.mean([r["overall"]["mse"]["snap_mesh"] for r in all_results])),
                },
                "rmse": {
                    "raw": float(np.mean([r["overall"]["rmse"]["raw"] for r in all_results])),
                    "snap_mesh": float(np.mean([r["overall"]["rmse"]["snap_mesh"] for r in all_results])),
                },
            },
        }
        out = os.path.join(RESULTS_DIR, "cascaded_v5_multiseed_summary.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n[save] multi-seed summary -> {out}")


if __name__ == "__main__":
    main()
