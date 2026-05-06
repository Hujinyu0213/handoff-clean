"""
GUI tool to browse training/test samples and export VTK models.

Run:
  python scripts/visualization/gui_vtk_training_result_browser.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import traceback
import importlib
import zlib
import csv
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from types import SimpleNamespace

import numpy as np


LM_TAG_COLORS = {
    "coarse": (255, 140, 30),
    "pred": (255, 50, 50),
    "predicted": (255, 50, 50),
    "refined": (255, 50, 50),
    "snapped": (30, 220, 255),
    "gt": (50, 255, 70),
}

LAYER_DISPLAY_NAMES = {
    "pred": "soft_argmax",
    "snapped": "snap_mesh",
    "gt": "ground_truth",
}

LANDMARK_ORDER = [
    "glabella", "nasion", "rhinion", "nasal_tip", "subnasale",
    "alare_r", "alare_l", "zygion_r", "zygion_l",
]

APP_COLORS = {
    "bg": "#f3f6fb",
    "card": "#ffffff",
    "card_alt": "#eef4ff",
    "hero": "#1f3a5f",
    "hero_accent": "#5aa0ff",
    "text": "#1f2937",
    "muted": "#667085",
    "border": "#d7e2f0",
    "accent": "#2f6fed",
    "accent_hover": "#2559c9",
    "success": "#1f9d55",
    "danger": "#d14343",
    "input_bg": "#fbfdff",
    "log_bg": "#0f172a",
    "log_fg": "#dbeafe",
    "list_select": "#d9e8ff",
}


def setup_modern_ttk_theme(root: tk.Misc) -> ttk.Style:
    root.configure(bg=APP_COLORS["bg"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(".", background=APP_COLORS["bg"], foreground=APP_COLORS["text"])
    style.configure("App.TFrame", background=APP_COLORS["bg"])
    style.configure("Card.TFrame", background=APP_COLORS["card"])
    style.configure("Hero.TFrame", background=APP_COLORS["hero"])
    style.configure(
        "TLabelframe",
        background=APP_COLORS["card"],
        bordercolor=APP_COLORS["border"],
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "TLabelframe.Label",
        background=APP_COLORS["card"],
        foreground=APP_COLORS["text"],
        font=("Segoe UI", 10, "bold"),
    )
    style.configure("TLabel", background=APP_COLORS["card"], foreground=APP_COLORS["text"], font=("Segoe UI", 10))
    style.configure("HeroTitle.TLabel", background=APP_COLORS["hero"], foreground="#ffffff", font=("Segoe UI Semibold", 18))
    style.configure("HeroSub.TLabel", background=APP_COLORS["hero"], foreground="#d6e6ff", font=("Segoe UI", 10))
    style.configure("SectionTitle.TLabel", background=APP_COLORS["card"], foreground=APP_COLORS["text"], font=("Segoe UI Semibold", 11))
    style.configure("Muted.TLabel", background=APP_COLORS["card"], foreground=APP_COLORS["muted"], font=("Segoe UI", 9))
    style.configure("Value.TLabel", background=APP_COLORS["card_alt"], foreground=APP_COLORS["accent"], font=("Segoe UI Semibold", 10))
    style.configure("Status.TLabel", background=APP_COLORS["card_alt"], foreground=APP_COLORS["text"], font=("Segoe UI", 9))
    style.configure("StatCard.TFrame", background=APP_COLORS["card_alt"])
    style.configure("StatTitle.TLabel", background=APP_COLORS["card_alt"], foreground=APP_COLORS["muted"], font=("Segoe UI", 9))
    style.configure("StatValue.TLabel", background=APP_COLORS["card_alt"], foreground=APP_COLORS["text"], font=("Segoe UI Semibold", 11))
    style.configure("ToolLabel.TLabel", background=APP_COLORS["card"], foreground=APP_COLORS["muted"], font=("Segoe UI", 9))
    style.configure(
        "TEntry",
        fieldbackground=APP_COLORS["input_bg"],
        background=APP_COLORS["input_bg"],
        bordercolor=APP_COLORS["border"],
        lightcolor=APP_COLORS["border"],
        darkcolor=APP_COLORS["border"],
        padding=6,
    )
    style.configure(
        "TButton",
        background=APP_COLORS["card_alt"],
        foreground=APP_COLORS["text"],
        bordercolor=APP_COLORS["border"],
        focusthickness=0,
        padding=(10, 7),
        font=("Segoe UI Semibold", 9),
    )
    style.map("TButton", background=[("active", "#e3edff")])
    style.configure(
        "Accent.TButton",
        background=APP_COLORS["accent"],
        foreground="#ffffff",
        bordercolor=APP_COLORS["accent"],
        padding=(12, 8),
    )
    style.map("Accent.TButton", background=[("active", APP_COLORS["accent_hover"])])
    style.configure(
        "Success.TButton",
        background=APP_COLORS["success"],
        foreground="#ffffff",
        bordercolor=APP_COLORS["success"],
        padding=(12, 8),
    )
    style.map("Success.TButton", background=[("active", "#18884a")])
    style.configure(
        "Danger.TButton",
        background=APP_COLORS["danger"],
        foreground="#ffffff",
        bordercolor=APP_COLORS["danger"],
        padding=(12, 8),
    )
    style.map("Danger.TButton", background=[("active", "#b23636")])
    style.configure(
        "Quiet.TButton",
        background=APP_COLORS["card"],
        foreground=APP_COLORS["text"],
        bordercolor=APP_COLORS["border"],
        padding=(10, 8),
    )
    style.map("Quiet.TButton", background=[("active", "#f6f9ff")])
    style.configure("TCheckbutton", background=APP_COLORS["card"], foreground=APP_COLORS["text"], font=("Segoe UI", 9))
    style.configure("TSeparator", background=APP_COLORS["border"])
    return style


def style_listbox(widget: tk.Listbox) -> None:
    widget.configure(
        bg=APP_COLORS["card"],
        fg=APP_COLORS["text"],
        selectbackground=APP_COLORS["list_select"],
        selectforeground=APP_COLORS["text"],
        highlightthickness=1,
        highlightbackground=APP_COLORS["border"],
        highlightcolor=APP_COLORS["accent"],
        relief=tk.FLAT,
        bd=0,
        activestyle="none",
        font=("Segoe UI", 10),
    )


def style_text_widget(widget: tk.Text) -> None:
    widget.configure(
        bg=APP_COLORS["log_bg"],
        fg=APP_COLORS["log_fg"],
        insertbackground="#ffffff",
        selectbackground="#1d4ed8",
        selectforeground="#ffffff",
        relief=tk.FLAT,
        bd=0,
        highlightthickness=1,
        highlightbackground=APP_COLORS["border"],
        highlightcolor=APP_COLORS["accent"],
        padx=10,
        pady=8,
        font=("Consolas", 10),
    )


def get_vtk_bindings():
    """
    Return (vtk_api, vtk_numpy_support).

    Prefer classic `import vtk`; if that fails (e.g. Windows App Control blocks
    optional VTK submodule loading), fall back to selective `vtkmodules` imports.
    """
    try:
        vtk = importlib.import_module("vtk")
        vtk_np = importlib.import_module("vtk.util.numpy_support")

        return vtk, vtk_np
    except Exception:
        try:
            import vtkmodules.vtkInteractionStyle  # noqa: F401
            import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
            from vtkmodules.util import numpy_support as vtk_np
            from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR, vtkPoints
            from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
            from vtkmodules.vtkFiltersSources import vtkSphereSource
            from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter
            from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
            from vtkmodules.vtkRenderingCore import (
                vtkActor,
                vtkPolyDataMapper,
                vtkRenderWindow,
                vtkRenderWindowInteractor,
                vtkRenderer,
                vtkTextActor,
            )

            vtk_api = SimpleNamespace(
                VTK_UNSIGNED_CHAR=VTK_UNSIGNED_CHAR,
                vtkPoints=vtkPoints,
                vtkCellArray=vtkCellArray,
                vtkPolyData=vtkPolyData,
                vtkSphereSource=vtkSphereSource,
                vtkXMLPolyDataWriter=vtkXMLPolyDataWriter,
                vtkPolyDataMapper=vtkPolyDataMapper,
                vtkActor=vtkActor,
                vtkRenderer=vtkRenderer,
                vtkRenderWindow=vtkRenderWindow,
                vtkRenderWindowInteractor=vtkRenderWindowInteractor,
                vtkInteractorStyleTrackballCamera=vtkInteractorStyleTrackballCamera,
                vtkTextActor=vtkTextActor,
            )
            return vtk_api, vtk_np
        except Exception as e:
            raise RuntimeError(
                "VTK failed to load. This can happen if Windows Smart App Control "
                "blocks some VTK DLLs. Check Windows Security > Protection history."
            ) from e


def get_vtk_tk_interactor_class():
    try:
        mod = importlib.import_module("vtkmodules.tk.vtkTkRenderWindowInteractor")
        return getattr(mod, "vtkTkRenderWindowInteractor")
    except Exception as e:
        raise RuntimeError(
            "Failed to load embedded VTK Tk interactor. "
            "Try reinstalling VTK or check Smart App Control blocks."
        ) from e


def parse_seed(text: str) -> int:
    seed = int(text)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return seed


def pick_default_model_path(models_dir: Path, preferred_name: str, pattern: str) -> str:
    exact = models_dir / preferred_name
    if exact.exists():
        return str(exact)
    cands = sorted(models_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(cands[0]) if cands else str(exact)


def load_flip_v3_radii(project_root: Path) -> list[float] | None:
    results_dir = project_root / "results"
    preferred = results_dir / "joint_eval_seed42_sigma0.05.json"
    candidates = [preferred] if preferred.exists() else sorted(results_dir.glob("joint_eval_seed*_sigma*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in candidates:
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            radius_map = data.get("stage2_patch_params", {}).get("radius", {})
            if isinstance(radius_map, dict) and radius_map:
                vals = []
                for lm in LANDMARK_ORDER:
                    if lm not in radius_map:
                        vals = []
                        break
                    vals.append(float(radius_map[lm]))
                if vals:
                    return vals
        except Exception:
            continue
    return None


def run_flip_v3_single_sample_export(project_root: Path, sample: str, stage1_model_path: Path, stage2_model_path: Path) -> tuple[Path, dict[str, float]]:
    import torch

    training_dir = project_root / "scripts" / "training"
    if str(training_dir) not in sys.path:
        sys.path.insert(0, str(training_dir))
    v3 = importlib.import_module("train_heatmap_joint_flip_v3")

    if not stage1_model_path.exists():
        raise FileNotFoundError(f"Stage1 model not found: {stage1_model_path}")
    if not stage2_model_path.exists():
        raise FileNotFoundError(f"Stage2 model not found: {stage2_model_path}")

    sample_dir = project_root / "data" / "pointcloud" / sample
    pc_path = sample_dir / "pointcloud_full.npy"
    lm_path = sample_dir / "nose_landmarks.npy"
    tri_path = sample_dir / "triangles.npy"
    if not pc_path.exists() or not lm_path.exists():
        raise FileNotFoundError(f"Missing sample files under: {sample_dir}")

    pc_raw = np.load(str(pc_path)).astype(np.float32)
    lm_raw = np.load(str(lm_path)).astype(np.float32)
    if lm_raw.ndim == 1:
        lm_raw = lm_raw.reshape(-1, 3)
    if lm_raw.shape[0] < 9:
        raise ValueError(f"Sample {sample} has <9 landmarks")

    tri = np.load(str(tri_path)).astype(np.int32) if tri_path.exists() else None

    centroid = pc_raw.mean(axis=0)
    pc_norm = pc_raw - centroid
    scale = float(np.std(pc_norm))
    scale = scale if scale > 1e-6 else 1.0
    pc_norm /= scale
    gt9_raw = lm_raw[-9:]
    gt9_norm = (gt9_raw - centroid) / scale

    seed = int(zlib.adler32(sample.encode("utf-8")) & 0xFFFFFFFF)
    if tri is not None and tri.ndim == 2 and tri.shape[1] == 3:
        pc_fps = v3.sample_mesh_uniform(pc_norm, tri, v3.MAX_POINTS, seed=seed)
    else:
        pc_fps = v3.fps(pc_norm, v3.MAX_POINTS, seed=seed)
    X_one = pc_fps.T[None].astype(np.float32)

    s1_state = torch.load(str(stage1_model_path), map_location=v3.device, weights_only=False)
    model_s1 = None
    s1_errs = []
    for backbone in ("pt", "pn2"):
        try:
            v3._S1_BACKBONE = backbone
            cand = v3.build_s1_model().to(v3.device)
            cand.load_state_dict(s1_state, strict=True)
            cand.eval()
            model_s1 = cand
            break
        except Exception as e:
            s1_errs.append(f"{backbone}: {e}")
    if model_s1 is None:
        raise RuntimeError("Failed loading Stage1 checkpoint with both backbones: " + " | ".join(s1_errs))

    # --- Stage2: load with backward-compat key remapping ---
    s2_sd = torch.load(str(stage2_model_path), map_location=v3.device, weights_only=False)

    # Old checkpoints stored sa1_impl.* / sa2_impl.* directly on JointHeatmapS2.
    # Current wrapper stores them under sa1._impl.* / sa2._impl.*.
    # Remap old keys so strict loading works.
    _has_old_keys = any(k.startswith(("sa1_impl.", "sa2_impl.")) for k in s2_sd)
    if _has_old_keys:
        s2_sd = {re.sub(r'^(sa[12])_impl\.', r'\1._impl.', k): v for k, v in s2_sd.items()}
        # Build model forcing the legacy SA wrapper (not pointnet2_ops) so keys match _impl.*
        import torch.nn as _nn
        _training_dir = project_root / "scripts" / "training"
        if str(_training_dir) not in sys.path:
            sys.path.insert(0, str(_training_dir))
        from pointnet2_utils import PointNetSetAbstractionMsg as _LegSA  # type: ignore

        class _WrappedSA(_nn.Module):
            def __init__(self, npoint, radii, nsamples, mlps, use_xyz=True):
                super().__init__()
                self._impl = _LegSA(npoint, radii, nsamples, mlps[0][0], [m[1:] for m in mlps])

            def forward(self, xyz, features):
                nxyz, nf = self._impl(xyz.transpose(1, 2).contiguous(), features)
                return nxyz.transpose(1, 2).contiguous(), nf

        _orig_sa = v3.PointNetSetAbstractionMsg
        v3.PointNetSetAbstractionMsg = _WrappedSA
        model_s2 = v3.JointHeatmapS2(n_landmarks=v3.N_LANDMARKS, dropout=v3.DROPOUT_S2, sa1_radii=v3.SA1_RADII_S2).to(v3.device)
        v3.PointNetSetAbstractionMsg = _orig_sa  # restore
    else:
        model_s2 = v3.JointHeatmapS2(n_landmarks=v3.N_LANDMARKS, dropout=v3.DROPOUT_S2, sa1_radii=v3.SA1_RADII_S2).to(v3.device)

    model_s2.load_state_dict(s2_sd, strict=True)
    model_s2.eval()

    radii = load_flip_v3_radii(project_root)
    if radii is None:
        radii = [float(v3.RADIUS_MIN_BY_LM.get(lm, v3.RADIUS_MIN_DEFAULT)) for lm in v3.LANDMARK_NAMES]

    coarse_all = v3.predict_stage1(model_s1, X_one)
    coarse = coarse_all[0]
    pc_fps_pts = X_one[0].T
    rng = np.random.RandomState(seed + 17)
    sample_patches = []
    for k in range(v3.N_LANDMARKS):
        ctr = coarse[k]
        r = float(radii[k])
        dists = np.linalg.norm(pc_fps_pts - ctr, axis=1)
        inside = np.where(dists < r)[0]
        if inside.size == 0:
            inside = np.argsort(dists)[:v3.PATCH_POINTS]
        if inside.size < v3.PATCH_POINTS:
            inside = np.concatenate([inside, rng.choice(inside, v3.PATCH_POINTS - inside.size, replace=True)])
        else:
            inside = rng.choice(inside, v3.PATCH_POINTS, replace=False)
        patch = (pc_fps_pts[inside] - ctr).T.astype(np.float32)
        sample_patches.append(torch.from_numpy(patch[None]).float().to(v3.device))

    with torch.no_grad():
        preds_i, _, _ = model_s2(sample_patches)

    out_dir = project_root / "results" / "predicted_points_9landmarks" / sample
    out_dir.mkdir(parents=True, exist_ok=True)

    errs = {"refined_mean_mm": 0.0, "snapped_mean_mm": 0.0}
    all_r = []
    all_s = []
    for k, lm in enumerate(v3.LANDMARK_NAMES):
        gt_n = gt9_norm[k]
        coarse_n = coarse[k]
        pred_r = preds_i[k].detach().cpu().numpy().reshape(3)
        refined_n = coarse_n + pred_r
        snapped_n = v3.snap_to_mesh(refined_n, pc_norm, tri)

        gt_mm = gt9_raw[k]
        coarse_mm = coarse_n * scale + centroid
        refined_mm = refined_n * scale + centroid
        snapped_mm = snapped_n * scale + centroid

        e_r = float(np.linalg.norm(refined_mm - gt_mm))
        e_s = float(np.linalg.norm(snapped_mm - gt_mm))
        all_r.append(e_r)
        all_s.append(e_s)

        for tag, pt in (
            ("refined", refined_mm),
            ("snapped", snapped_mm),
            ("gt", gt_mm),
        ):
            p = out_dir / f"lm{k:02d}_{lm}_{tag}.xyz"
            np.savetxt(str(p), np.asarray(pt, dtype=np.float32).reshape(1, 3), fmt="%.6f", header="X Y Z", comments="")

    errs["refined_mean_mm"] = float(np.mean(all_r))
    errs["snapped_mean_mm"] = float(np.mean(all_s))
    return out_dir, errs


def run_hybrid_pt_patch_single_sample_export(project_root: Path, sample: str, model_path: Path) -> tuple[Path, dict[str, float]]:
    """Single-file inference for UnifiedCoarseFineNet (Joint Hybrid PT+Patch Floor)."""
    import torch

    training_dir = project_root / "scripts" / "training"
    if str(training_dir) not in sys.path:
        sys.path.insert(0, str(training_dir))
    hybrid = importlib.import_module("train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold")
    base = hybrid.base  # train_heatmap_joint_flip_v3

    if not model_path.exists():
        raise FileNotFoundError(f"Hybrid model not found: {model_path}")

    sample_dir = project_root / "data" / "pointcloud" / sample
    pc_path = sample_dir / "pointcloud_full.npy"
    lm_path = sample_dir / "nose_landmarks.npy"
    tri_path = sample_dir / "triangles.npy"
    if not pc_path.exists() or not lm_path.exists():
        raise FileNotFoundError(f"Missing sample files under: {sample_dir}")

    pc_raw = np.load(str(pc_path)).astype(np.float32)
    lm_raw = np.load(str(lm_path)).astype(np.float32)
    if lm_raw.ndim == 1:
        lm_raw = lm_raw.reshape(-1, 3)
    if lm_raw.shape[0] < 9:
        raise ValueError(f"Sample {sample} has <9 landmarks")
    tri = np.load(str(tri_path)).astype(np.int32) if tri_path.exists() else None

    centroid = pc_raw.mean(axis=0)
    pc_norm = pc_raw - centroid
    scale = float(np.std(pc_norm))
    scale = scale if scale > 1e-6 else 1.0
    pc_norm /= scale
    gt9_raw = lm_raw[-9:]

    seed = int(zlib.adler32(sample.encode("utf-8")) & 0xFFFFFFFF)
    if tri is not None and tri.ndim == 2 and tri.shape[1] == 3:
        pc_fps = base.sample_mesh_uniform(pc_norm, tri, base.MAX_POINTS, seed=seed)
    else:
        pc_fps = base.fps(pc_norm, base.MAX_POINTS, seed=seed)
    X_one = pc_fps.T[None].astype(np.float32)  # (1, 3, N)

    ckpt = torch.load(str(model_path), map_location=hybrid.device, weights_only=False)
    sigma = float(ckpt.get("sigma", 0.04))
    cfg = ckpt.get("config", {})
    cond_dim = int(cfg.get("cond_dim", hybrid.COND_DIM))
    cond_dropout = float(cfg.get("cond_dropout", hybrid.COND_DROPOUT))
    init_radii = [float(hybrid.RADIUS_MIN_BY_LM.get(lm, hybrid.RADIUS_MIN_DEFAULT)) for lm in hybrid.LANDMARK_NAMES]
    state = ckpt["model"] if "model" in ckpt else ckpt

    # Detect if checkpoint was saved with legacy SA wrapper (keys: stage2.sa1._impl.*)
    # vs pointnet2_ops format (keys: stage2.sa1.mlps.*).
    _has_legacy_sa = any(
        k.startswith("stage2.sa1._impl.") or k.startswith("stage2.sa2._impl.")
        for k in state
    )
    if _has_legacy_sa:
        import torch.nn as _nn
        from pointnet2_utils import PointNetSetAbstractionMsg as _LegSA  # type: ignore

        class _WrappedSA(_nn.Module):
            def __init__(self, npoint, radii, nsamples, mlps, use_xyz=True):
                super().__init__()
                self._impl = _LegSA(npoint, radii, nsamples, mlps[0][0], [m[1:] for m in mlps])

            def forward(self, xyz, features):
                nxyz, nf = self._impl(xyz.transpose(1, 2).contiguous(), features)
                return nxyz.transpose(1, 2).contiguous(), nf

        # JointHeatmapS2Conditioned builds sa1/sa2 via base.PointNetSetAbstractionMsg
        _orig_base_sa = base.PointNetSetAbstractionMsg
        base.PointNetSetAbstractionMsg = _WrappedSA
        try:
            model = hybrid.UnifiedCoarseFineNet(
                radii=init_radii, sigma=sigma,
                s2_dropout=base.DROPOUT_S2, cond_dim=cond_dim, cond_dropout=cond_dropout,
            ).to(hybrid.device)
        finally:
            base.PointNetSetAbstractionMsg = _orig_base_sa
    else:
        model = hybrid.UnifiedCoarseFineNet(
            radii=init_radii, sigma=sigma,
            s2_dropout=base.DROPOUT_S2, cond_dim=cond_dim, cond_dropout=cond_dropout,
        ).to(hybrid.device)

    model.load_state_dict(state, strict=True)
    model.eval()

    coarse_n_arr, refined_n_arr = hybrid.predict_unified(model, X_one, batch_size=1)
    coarse_n = coarse_n_arr[0]   # (L, 3) normalised
    refined_n = refined_n_arr[0]  # (L, 3) normalised

    out_dir = project_root / "results" / "predicted_points_9landmarks" / sample
    out_dir.mkdir(parents=True, exist_ok=True)

    all_r, all_s = [], []
    for k, lm in enumerate(hybrid.LANDMARK_NAMES):
        gt_mm = gt9_raw[k]
        coarse_mm = coarse_n[k] * scale + centroid
        refined_mm = refined_n[k] * scale + centroid
        snapped_mm = base.snap_to_mesh(refined_n[k], pc_norm, tri) * scale + centroid

        all_r.append(float(np.linalg.norm(refined_mm - gt_mm)))
        all_s.append(float(np.linalg.norm(snapped_mm - gt_mm)))

        for tag, pt in (("coarse", coarse_mm), ("refined", refined_mm), ("snapped", snapped_mm), ("gt", gt_mm)):
            p = out_dir / f"lm{k:02d}_{lm}_{tag}.xyz"
            np.savetxt(str(p), np.asarray(pt, dtype=np.float32).reshape(1, 3), fmt="%.6f", header="X Y Z", comments="")

    errs = {"refined_mean_mm": float(np.mean(all_r)), "snapped_mean_mm": float(np.mean(all_s))}
    return out_dir, errs


def load_sample_names(data_root: Path) -> list[str]:
    if not data_root.exists():
        return []
    return sorted([d.name for d in data_root.iterdir() if d.is_dir()])


def split_train_test(names: list[str], seed: int) -> tuple[list[str], list[str]]:
    n_total = len(names)
    if n_total == 0:
        return [], []
    rng = np.random.RandomState(seed)
    n_test = max(1, int(n_total * 0.20))
    test_idx = rng.choice(n_total, n_test, replace=False)
    test_set = {int(i) for i in test_idx.tolist()}
    test_names = [names[i] for i in range(n_total) if i in test_set]
    train_names = [names[i] for i in range(n_total) if i not in test_set]
    return train_names, test_names


def read_xyz_file(path: Path) -> np.ndarray:
    pts = np.loadtxt(str(path), skiprows=1)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    return pts.astype(np.float64)


def _add_pts(dst: dict[str, list[np.ndarray]], tag: str, pts: np.ndarray):
    if pts.size == 0:
        return
    dst.setdefault(tag, []).append(pts.astype(np.float32))


def load_landmarks_from_9lm_dir(pred_dir: Path) -> dict[str, np.ndarray]:
    if not pred_dir.exists():
        return {}
    pattern = re.compile(r"^lm\d+_.+_(coarse|refined|snapped|gt)\.xyz$", re.IGNORECASE)
    bag: dict[str, list[np.ndarray]] = {}
    for f in sorted(pred_dir.glob("*.xyz")):
        m = pattern.match(f.name)
        if not m:
            continue
        raw_tag = m.group(1).lower()
        tag = "pred" if raw_tag == "refined" else raw_tag
        pts = read_xyz_file(f).astype(np.float32)
        _add_pts(bag, tag, pts)
    out = {}
    for k, v in bag.items():
        out[k] = np.concatenate(v, axis=0) if v else np.empty((0, 3), dtype=np.float32)
    return out


def load_landmarks_from_stage2_dir(pred_dir: Path, sample: str) -> dict[str, np.ndarray]:
    if not pred_dir.exists():
        return {}
    mapping = {
        "coarse": pred_dir / f"{sample}_coarse.xyz",
        "pred": pred_dir / f"{sample}_predicted.xyz",
        "snapped": pred_dir / f"{sample}_predicted_snapped.xyz",
        "gt": pred_dir / f"{sample}_ground_truth.xyz",
    }
    out: dict[str, np.ndarray] = {}
    for tag, p in mapping.items():
        if p.exists():
            out[tag] = read_xyz_file(p).astype(np.float32)
    return out


def load_landmarks_from_all_heatmap_dir(pred_dir: Path, sample: str) -> dict[str, np.ndarray]:
    if not pred_dir.exists():
        return {}
    bag: dict[str, list[np.ndarray]] = {}
    suffix_map = {
        "coarse": "_coarse.xyz",
        "pred": "_predicted.xyz",
        "snapped": "_predicted_snapped.xyz",
        "gt": "_ground_truth.xyz",
    }
    for lm in LANDMARK_ORDER:
        base = f"{sample}_{lm}"
        for tag, suffix in suffix_map.items():
            p = pred_dir / f"{base}{suffix}"
            if not p.exists():
                continue
            pts = read_xyz_file(p).astype(np.float32)
            _add_pts(bag, tag, pts)
    out = {}
    for k, v in bag.items():
        out[k] = np.concatenate(v, axis=0) if v else np.empty((0, 3), dtype=np.float32)
    return out


def load_landmarks_for_sample(project_root: Path, sample: str) -> tuple[dict[str, np.ndarray], str]:
    dir_9lm = project_root / "results" / "predicted_points_9landmarks" / sample
    data = load_landmarks_from_9lm_dir(dir_9lm)
    if data:
        return data, str(dir_9lm)

    dir_stage2 = project_root / "results" / "predicted_points_stage2"
    data = load_landmarks_from_stage2_dir(dir_stage2, sample)
    if data:
        return data, str(dir_stage2)

    dir_all = project_root / "results" / "predicted_points_all_landmarks_heatmap"
    data = load_landmarks_from_all_heatmap_dir(dir_all, sample)
    if data:
        return data, str(dir_all)

    return {}, ""


def infer_patient_id(sample: str) -> str:
    return sample.split("_")[0] if "_" in sample else sample


def load_gt_landmark_map(project_root: Path, sample: str) -> dict[str, np.ndarray]:
    lm_path = project_root / "data" / "pointcloud" / sample / "nose_landmarks.npy"
    if not lm_path.exists():
        return {}
    lm = np.load(str(lm_path)).astype(np.float32)
    if lm.ndim == 1:
        lm = lm.reshape(-1, 3)
    if lm.shape[0] < len(LANDMARK_ORDER):
        return {}
    gt9 = lm[-len(LANDMARK_ORDER):]
    return {name: gt9[idx].astype(np.float32) for idx, name in enumerate(LANDMARK_ORDER)}


def _put_named_landmark(dst: dict[str, dict[str, np.ndarray]], tag: str, landmark: str, point: np.ndarray) -> None:
    dst.setdefault(tag, {})[landmark] = np.asarray(point, dtype=np.float32).reshape(3)


def load_named_landmarks_for_sample(project_root: Path, sample: str) -> tuple[dict[str, dict[str, np.ndarray]], str]:
    """Load landmark coordinates by layer/tag and landmark name for CSV export."""
    out: dict[str, dict[str, np.ndarray]] = {}
    sources: list[str] = []

    gt_map = load_gt_landmark_map(project_root, sample)
    if gt_map:
        out["gt"] = gt_map
        sources.append("data/pointcloud/nose_landmarks.npy")

    dir_9lm = project_root / "results" / "predicted_points_9landmarks" / sample
    if dir_9lm.exists():
        pattern = re.compile(r"^lm(\d+)_(.+)_(coarse|refined|snapped|gt)\.xyz$", re.IGNORECASE)
        found = False
        for f in sorted(dir_9lm.glob("*.xyz")):
            m = pattern.match(f.name)
            if not m:
                continue
            idx = int(m.group(1))
            lm_name = m.group(2).lower()
            raw_tag = m.group(3).lower()
            tag = "pred" if raw_tag == "refined" else raw_tag
            if idx < len(LANDMARK_ORDER):
                lm_name = LANDMARK_ORDER[idx]
            _put_named_landmark(out, tag, lm_name, read_xyz_file(f)[0])
            found = True
        if found:
            sources.append(str(dir_9lm))

    dir_stage2 = project_root / "results" / "predicted_points_stage2"
    stage2_files = {
        "coarse": dir_stage2 / f"{sample}_coarse.xyz",
        "pred": dir_stage2 / f"{sample}_predicted.xyz",
        "snapped": dir_stage2 / f"{sample}_predicted_snapped.xyz",
        "gt": dir_stage2 / f"{sample}_ground_truth.xyz",
    }
    found_stage2 = False
    for tag, p in stage2_files.items():
        if not p.exists():
            continue
        pts = read_xyz_file(p).astype(np.float32)
        for idx, point in enumerate(pts[:len(LANDMARK_ORDER)]):
            _put_named_landmark(out, tag, LANDMARK_ORDER[idx], point)
        found_stage2 = True
    if found_stage2:
        sources.append(str(dir_stage2))

    dir_all = project_root / "results" / "predicted_points_all_landmarks_heatmap"
    if dir_all.exists():
        suffix_map = {
            "coarse": "_coarse.xyz",
            "pred": "_predicted.xyz",
            "snapped": "_predicted_snapped.xyz",
            "gt": "_ground_truth.xyz",
        }
        found_all = False
        for lm_name in LANDMARK_ORDER:
            base = f"{sample}_{lm_name}"
            for tag, suffix in suffix_map.items():
                p = dir_all / f"{base}{suffix}"
                if not p.exists():
                    continue
                _put_named_landmark(out, tag, lm_name, read_xyz_file(p)[0])
                found_all = True
        if found_all:
            sources.append(str(dir_all))

    return out, "; ".join(dict.fromkeys(sources))


def collect_landmark_coordinate_records(
    project_root: Path,
    sample: str,
    selected_landmarks: set[str],
    selected_tags: list[str],
) -> tuple[list[dict[str, object]], str]:
    lm_sets, source = load_named_landmarks_for_sample(project_root, sample)
    split_patient = infer_patient_id(sample)
    records: list[dict[str, object]] = []
    for lm_idx, lm_name in enumerate(LANDMARK_ORDER):
        if lm_name not in selected_landmarks:
            continue
        for tag in selected_tags:
            pt = lm_sets.get(tag, {}).get(lm_name)
            if pt is None:
                continue
            layer = LAYER_DISPLAY_NAMES.get(tag, tag)
            records.append({
                "patient_id": split_patient,
                "sample": sample,
                "layer": layer,
                "landmark_index": lm_idx,
                "landmark": lm_name,
                "x": float(pt[0]),
                "y": float(pt[1]),
                "z": float(pt[2]),
                "source": source,
            })
    return records, source


def load_landmark_points(sample_pred_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    if not sample_pred_dir.exists():
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    pattern = re.compile(r"^lm\d+_.+_(coarse|refined|snapped|gt)\.xyz$", re.IGNORECASE)
    pts_list: list[np.ndarray] = []
    colors_list: list[np.ndarray] = []

    for f in sorted(sample_pred_dir.glob("*.xyz")):
        m = pattern.match(f.name)
        if not m:
            continue
        tag = m.group(1).lower()
        color = LM_TAG_COLORS.get(tag, (255, 255, 255))
        xyz = read_xyz_file(f)[0].astype(np.float32)
        pts_list.append(xyz)
        colors_list.append(np.array(color, dtype=np.uint8))

    if not pts_list:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    return np.stack(pts_list, axis=0), np.stack(colors_list, axis=0)


def to_vtk_id_type_array(np_arr, vtk_numpy_support):
    return vtk_numpy_support.numpy_to_vtkIdTypeArray(np_arr.astype(np.int64), deep=True)


def build_polydata_for_sample(project_root: Path, sample: str):
    vtk, vtk_np = get_vtk_bindings()

    sample_dir = project_root / "data" / "pointcloud" / sample
    pc_path = sample_dir / "pointcloud_full.npy"
    tri_path = sample_dir / "triangles.npy"

    if not pc_path.exists():
        raise FileNotFoundError(f"Point cloud not found: {pc_path}")

    pc = np.load(str(pc_path)).astype(np.float32)
    if pc.ndim != 2 or pc.shape[1] != 3:
        raise ValueError(f"Invalid point cloud shape for {sample}: {pc.shape}")

    lm_sets, _src = load_landmarks_for_sample(project_root, sample)
    lm_pts_list: list[np.ndarray] = []
    lm_cols_list: list[np.ndarray] = []
    for tag in ("pred", "snapped", "gt"):
        pts = lm_sets.get(tag)
        if pts is None or pts.size == 0:
            continue
        col = np.array(LM_TAG_COLORS.get(tag, (255, 255, 255)), dtype=np.uint8).reshape(1, 3)
        lm_pts_list.append(pts.astype(np.float32))
        lm_cols_list.append(np.tile(col, (pts.shape[0], 1)))

    if lm_pts_list:
        lm_pts = np.concatenate(lm_pts_list, axis=0)
        lm_colors = np.concatenate(lm_cols_list, axis=0)
    else:
        lm_pts = np.empty((0, 3), dtype=np.float32)
        lm_colors = np.empty((0, 3), dtype=np.uint8)
    n_cloud = pc.shape[0]
    n_lm = lm_pts.shape[0]

    if n_lm > 0:
        points = np.concatenate([pc, lm_pts], axis=0)
        cloud_colors = np.tile(np.array([[80, 80, 90]], dtype=np.uint8), (n_cloud, 1))
        colors = np.concatenate([cloud_colors, lm_colors], axis=0)
    else:
        points = pc
        colors = np.tile(np.array([[80, 80, 90]], dtype=np.uint8), (n_cloud, 1))

    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(vtk_np.numpy_to_vtk(points, deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_points)

    cloud_has_verts = False
    if tri_path.exists():
        tri = np.load(str(tri_path)).astype(np.int64)
        if tri.ndim == 2 and tri.shape[1] == 3 and tri.shape[0] > 0:
            faces = np.empty((tri.shape[0], 4), dtype=np.int64)
            faces[:, 0] = 3
            faces[:, 1:] = tri
            polys = vtk.vtkCellArray()
            polys.ImportLegacyFormat(to_vtk_id_type_array(faces.reshape(-1), vtk_np))
            poly.SetPolys(polys)
    else:
        verts_all = np.empty((n_cloud, 2), dtype=np.int64)
        verts_all[:, 0] = 1
        verts_all[:, 1] = np.arange(n_cloud, dtype=np.int64)
        verts = vtk.vtkCellArray()
        verts.ImportLegacyFormat(to_vtk_id_type_array(verts_all.reshape(-1), vtk_np))
        poly.SetVerts(verts)
        cloud_has_verts = True

    if n_lm > 0:
        lm_idx = np.arange(n_cloud, n_cloud + n_lm, dtype=np.int64)
        lm_verts = np.empty((n_lm, 2), dtype=np.int64)
        lm_verts[:, 0] = 1
        lm_verts[:, 1] = lm_idx
        if cloud_has_verts:
            base_idx = np.arange(n_cloud, dtype=np.int64)
            base_verts = np.empty((n_cloud, 2), dtype=np.int64)
            base_verts[:, 0] = 1
            base_verts[:, 1] = base_idx
            combined_verts = np.concatenate([base_verts, lm_verts], axis=0)
        else:
            combined_verts = lm_verts

        all_verts = vtk.vtkCellArray()
        all_verts.ImportLegacyFormat(to_vtk_id_type_array(combined_verts.reshape(-1), vtk_np))
        poly.SetVerts(all_verts)

    vtk_colors = vtk_np.numpy_to_vtk(colors, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_colors.SetName("Colors")
    vtk_colors.SetNumberOfComponents(3)
    poly.GetPointData().SetScalars(vtk_colors)

    return poly, n_cloud, n_lm


def save_polydata_vtp(poly, out_path: Path) -> None:
    vtk, _ = get_vtk_bindings()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(out_path))
    writer.SetInputData(poly)
    ok = writer.Write()
    if ok != 1:
        raise RuntimeError(f"Failed to write VTP: {out_path}")


def preview_polydata(poly, title: str = "VTK Preview") -> None:
    vtk, _ = get_vtk_bindings()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetColorModeToDirectScalars()
    mapper.ScalarVisibilityOn()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetPointSize(4.0)
    actor.GetProperty().RenderPointsAsSpheresOn()

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.AddActor(actor)
    renderer.ResetCamera()

    window = vtk.vtkRenderWindow()
    window.SetWindowName(title)
    window.AddRenderer(renderer)
    window.SetSize(1200, 800)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    window.Render()
    interactor.Initialize()
    interactor.Start()


def make_pointcloud_actor(vtk, vtk_np, pc: np.ndarray, tri: np.ndarray | None):
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(vtk_np.numpy_to_vtk(pc.astype(np.float32), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_points)

    if tri is not None and tri.ndim == 2 and tri.shape[1] == 3 and tri.shape[0] > 0:
        faces = np.empty((tri.shape[0], 4), dtype=np.int64)
        faces[:, 0] = 3
        faces[:, 1:] = tri.astype(np.int64)
        polys = vtk.vtkCellArray()
        polys.ImportLegacyFormat(to_vtk_id_type_array(faces.reshape(-1), vtk_np))
        poly.SetPolys(polys)
    else:
        verts = np.empty((pc.shape[0], 2), dtype=np.int64)
        verts[:, 0] = 1
        verts[:, 1] = np.arange(pc.shape[0], dtype=np.int64)
        vtk_verts = vtk.vtkCellArray()
        vtk_verts.ImportLegacyFormat(to_vtk_id_type_array(verts.reshape(-1), vtk_np))
        poly.SetVerts(vtk_verts)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.10, 0.10, 0.12)
    actor.GetProperty().SetPointSize(2.5)
    actor.GetProperty().RenderPointsAsSpheresOn()
    actor.GetProperty().SetOpacity(1.0)
    return actor


def make_mesh_surface_and_edge_actors(vtk, vtk_np, pc: np.ndarray, tri: np.ndarray):
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(vtk_np.numpy_to_vtk(pc.astype(np.float32), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_points)

    faces = np.empty((tri.shape[0], 4), dtype=np.int64)
    faces[:, 0] = 3
    faces[:, 1:] = tri.astype(np.int64)
    polys = vtk.vtkCellArray()
    polys.ImportLegacyFormat(to_vtk_id_type_array(faces.reshape(-1), vtk_np))
    poly.SetPolys(polys)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)

    surface = vtk.vtkActor()
    surface.SetMapper(mapper)
    surface.GetProperty().SetColor(0.82, 0.84, 0.88)
    surface.GetProperty().SetOpacity(0.26)
    surface.GetProperty().SetSpecular(0.06)
    surface.GetProperty().SetDiffuse(0.9)
    surface.GetProperty().SetAmbient(0.15)

    edges = vtk.vtkActor()
    edges.SetMapper(mapper)
    edges.GetProperty().SetRepresentationToWireframe()
    edges.GetProperty().SetColor(0.30, 0.33, 0.40)
    edges.GetProperty().SetLineWidth(0.8)
    edges.GetProperty().SetOpacity(0.55)

    return surface, edges


def make_landmark_sphere_actor(vtk, center: np.ndarray, radius: float, color_rgb_u8: tuple[int, int, int], opacity: float = 1.0):
    src = vtk.vtkSphereSource()
    src.SetCenter(float(center[0]), float(center[1]), float(center[2]))
    src.SetRadius(float(radius))
    src.SetPhiResolution(20)
    src.SetThetaResolution(20)
    src.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(src.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(
        float(color_rgb_u8[0]) / 255.0,
        float(color_rgb_u8[1]) / 255.0,
        float(color_rgb_u8[2]) / 255.0,
    )
    actor.GetProperty().SetOpacity(float(opacity))
    return actor


def make_legend_text(vtk, lines: list[str]):
    ta = vtk.vtkTextActor()
    ta.SetInput("\n".join(lines))
    ta.GetTextProperty().SetFontSize(14)
    ta.GetTextProperty().SetColor(0.0, 0.0, 0.0)
    ta.GetTextProperty().SetFontFamilyToArial()
    ta.SetPosition(12, 12)
    return ta


def _bool_to_cli_flag(value: bool) -> str:
    return "1" if value else "0"


def _cli_flag_to_bool(value: str | int | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_landmark_csv(value: str) -> set[str]:
    raw = [x.strip() for x in value.split(",") if x.strip()]
    return {x for x in raw if x in LANDMARK_ORDER}


class PreviewPopupApp:
    def __init__(
        self,
        root: tk.Tk,
        project_root: Path,
        sample: str,
        show_map: dict[str, bool],
        enabled_landmarks: set[str],
    ):
        self.root = root
        self.project_root = project_root
        self.sample = sample
        setup_modern_ttk_theme(self.root)
        self.root.title(f"Preview Controls - {sample}")
        self.root.geometry("760x470")
        self.root.minsize(700, 430)

        self.show_landmarks_var = tk.BooleanVar(value=any(show_map.values()) or bool(enabled_landmarks))
        self.show_pred_var = tk.BooleanVar(value=bool(show_map.get("pred", True)))
        self.show_snapped_var = tk.BooleanVar(value=bool(show_map.get("snapped", True)))
        self.show_gt_var = tk.BooleanVar(value=bool(show_map.get("gt", True)))
        self.landmark_vars = {
            lm: tk.BooleanVar(value=(lm in enabled_landmarks)) for lm in LANDMARK_ORDER
        }

        self.render_process: subprocess.Popen | None = None
        self._rerender_job = None
        self.status_var = tk.StringVar(value="Preparing render window...")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._launch_render)

    def _build_ui(self):
        shell = ttk.Frame(self.root, padding=14, style="App.TFrame")
        shell.pack(fill=tk.BOTH, expand=True)

        hero = ttk.Frame(shell, padding=(16, 14), style="Hero.TFrame")
        hero.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(hero, text=f"Preview Controls · {self.sample}", style="HeroTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(hero, text=f"Project root: {self.project_root}", style="HeroSub.TLabel").pack(anchor=tk.W, pady=(4, 0))

        note = ttk.LabelFrame(shell, text="Notes", padding=12)
        note.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(
            note,
            text="This panel controls the preview. The actual 3D rendering opens in a separate VTK window and refreshes automatically when options change.",
            wraplength=560,
            justify=tk.LEFT,
        ).pack(anchor=tk.W)

        toggles = ttk.LabelFrame(shell, text="Landmark Layers", padding=12)
        toggles.pack(fill=tk.X, pady=(0, 8))
        ttk.Checkbutton(toggles, text="Show Landmarks", variable=self.show_landmarks_var, command=self._schedule_rerender).pack(side=tk.LEFT)
        ttk.Separator(toggles, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=(10, 10))
        ttk.Checkbutton(toggles, text="soft_argmax", variable=self.show_pred_var, command=self._schedule_rerender).pack(side=tk.LEFT)
        ttk.Checkbutton(toggles, text="snap_mesh", variable=self.show_snapped_var, command=self._schedule_rerender).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Checkbutton(toggles, text="ground_truth", variable=self.show_gt_var, command=self._schedule_rerender).pack(side=tk.LEFT, padx=(8, 0))

        landmark_box = ttk.LabelFrame(shell, text="Specific Landmarks", padding=12)
        landmark_box.pack(fill=tk.X, pady=(0, 10))
        ttk.Button(landmark_box, text="All", command=self._select_all, style="Accent.TButton").grid(row=0, column=0, sticky=tk.W)
        ttk.Button(landmark_box, text="None", command=self._clear_all).grid(row=0, column=1, sticky=tk.W, padx=(8, 0))
        for idx, lm in enumerate(LANDMARK_ORDER):
            row = 1 + idx // 3
            col = idx % 3
            ttk.Checkbutton(
                landmark_box,
                text=lm,
                variable=self.landmark_vars[lm],
                command=self._schedule_rerender,
            ).grid(row=row, column=col, sticky=tk.W, padx=(0, 14), pady=(6, 0))

        actions = ttk.Frame(shell, padding=(0, 0, 0, 4), style="App.TFrame")
        actions.pack(fill=tk.X)
        ttk.Button(actions, text="Open / Refresh Render", command=self._launch_render, style="Accent.TButton").pack(side=tk.LEFT)
        ttk.Button(actions, text="Close Render", command=self._stop_render_process, style="Danger.TButton").pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(actions, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT, padx=(12, 0), fill=tk.X, expand=True)

    def _get_enabled_landmarks(self) -> set[str]:
        if not self.show_landmarks_var.get():
            return set()
        return {lm for lm, var in self.landmark_vars.items() if bool(var.get())}

    def _get_show_map(self) -> dict[str, bool]:
        show_landmarks = self.show_landmarks_var.get()
        return {
            "pred": show_landmarks and self.show_pred_var.get(),
            "snapped": show_landmarks and self.show_snapped_var.get(),
            "gt": show_landmarks and self.show_gt_var.get(),
        }

    def _select_all(self):
        for var in self.landmark_vars.values():
            var.set(True)
        self._schedule_rerender()

    def _clear_all(self):
        for var in self.landmark_vars.values():
            var.set(False)
        self._schedule_rerender()

    def _build_render_cmd(self) -> list[str]:
        return [
            sys.executable,
            str(Path(__file__).resolve()),
            "--render-only-sample",
            self.sample,
            "--project-root",
            str(self.project_root),
            "--show-landmarks",
            _bool_to_cli_flag(self.show_landmarks_var.get()),
            "--show-pred",
            _bool_to_cli_flag(self.show_pred_var.get()),
            "--show-snapped",
            _bool_to_cli_flag(self.show_snapped_var.get()),
            "--show-gt",
            _bool_to_cli_flag(self.show_gt_var.get()),
            "--enabled-landmarks",
            ",".join(sorted(self._get_enabled_landmarks())),
        ]

    def _schedule_rerender(self):
        if self._rerender_job is not None:
            self.root.after_cancel(self._rerender_job)
        self._rerender_job = self.root.after(180, self._launch_render)

    def _stop_render_process(self):
        if self._rerender_job is not None:
            self.root.after_cancel(self._rerender_job)
            self._rerender_job = None
        proc = self.render_process
        self.render_process = None
        if proc is None:
            self.status_var.set("Render window closed")
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            self.status_var.set("Render window closed")

    def _launch_render(self):
        self._rerender_job = None
        self._stop_render_process()
        cmd = self._build_render_cmd()
        try:
            self.render_process = subprocess.Popen(cmd, cwd=str(self.project_root))
            self.status_var.set("Render window open · changes refresh automatically")
        except Exception as e:
            self.status_var.set(f"Launch failed: {e}")
            messagebox.showerror("Render failed", str(e))

    def _on_close(self):
        self._stop_render_process()
        self.root.destroy()


def add_sample_scene(
    vtk,
    vtk_np,
    renderer,
    project_root: Path,
    sample: str,
    show_map: dict[str, bool] | None = None,
    enabled_landmarks: set[str] | None = None,
):
    sample_dir = project_root / "data" / "pointcloud" / sample
    pc_path = sample_dir / "pointcloud_full.npy"
    tri_path = sample_dir / "triangles.npy"
    if not pc_path.exists():
        raise FileNotFoundError(f"Point cloud not found: {pc_path}")

    pc = np.load(str(pc_path)).astype(np.float32)
    tri = np.load(str(tri_path)).astype(np.int64) if tri_path.exists() else None
    lm_sets, source_dir = load_landmarks_for_sample(project_root, sample)

    renderer.RemoveAllViewProps()
    renderer.SetBackground(1.0, 1.0, 1.0)

    if tri is not None and tri.ndim == 2 and tri.shape[1] == 3 and tri.shape[0] > 0:
        surf_actor, edge_actor = make_mesh_surface_and_edge_actors(vtk, vtk_np, pc, tri)
        renderer.AddActor(surf_actor)
        renderer.AddActor(edge_actor)
    else:
        renderer.AddActor(make_pointcloud_actor(vtk, vtk_np, pc, tri=None))

    bbox = pc.max(axis=0) - pc.min(axis=0)
    base_radius = max(float(np.max(bbox)) * 0.010, 0.8)
    if show_map is None:
        show_map = {"pred": True, "snapped": True, "gt": True}
    if enabled_landmarks is None:
        enabled_landmarks = set(LANDMARK_ORDER)

    draw_order = [
        ("pred", 0.70, 0.92),
        ("snapped", 0.82, 0.96),
        ("gt", 1.00, 1.00),
    ]

    legend_lines = [f"Sample: {sample}"]
    if source_dir:
        legend_lines.append(f"Landmark source: {Path(source_dir).name}")

    for tag, radius_scale, opacity in draw_order:
        if not show_map.get(tag, True):
            continue
        pts = lm_sets.get(tag)
        if pts is None or pts.size == 0:
            continue
        color = LM_TAG_COLORS.get(tag, (255, 255, 255))
        visible_count = 0
        for idx, p in enumerate(pts):
            lm_name = LANDMARK_ORDER[idx] if idx < len(LANDMARK_ORDER) else f"point_{idx}"
            if lm_name not in enabled_landmarks:
                continue
            renderer.AddActor(
                make_landmark_sphere_actor(
                    vtk,
                    p,
                    radius=base_radius * radius_scale,
                    color_rgb_u8=color,
                    opacity=opacity,
                )
            )
            visible_count += 1
        if visible_count > 0:
            legend_lines.append(f"{LAYER_DISPLAY_NAMES.get(tag, tag)}: {visible_count}")

    enabled_list = [lm for lm in LANDMARK_ORDER if lm in enabled_landmarks]
    if not enabled_list:
        legend_lines.append("landmarks: none")
    elif len(enabled_list) == len(LANDMARK_ORDER):
        legend_lines.append("landmarks: all")
    else:
        legend_lines.append("landmarks: " + ", ".join(enabled_list))

    renderer.AddActor2D(make_legend_text(vtk, legend_lines))
    renderer.ResetCamera()
    return source_dir


class TrainingResultVTKGui:
    def __init__(self, root: tk.Tk):
        self.root = root
        setup_modern_ttk_theme(self.root)
        self.root.title("Training Result VTK Browser")
        self.root.geometry("1360x860")
        self.root.minsize(1220, 760)

        script_path = Path(__file__).resolve()
        default_project_root = script_path.parents[2]
        models_dir = default_project_root / "models"

        self.project_root_var = tk.StringVar(value=str(default_project_root))
        self.seed_var = tk.StringVar(value="42")
        self.debug_var = tk.BooleanVar(value=False)
        self.hybrid_model_var = tk.StringVar(
            value=pick_default_model_path(models_dir, "joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth", "joint_hybrid_pt_patch_floor_*.pth")
        )
        self.model_name_var = tk.StringVar(value=Path(self.hybrid_model_var.get()).name or "(none)")
        self.viewer_mode_var = tk.StringVar(value="Embedded VTK")
        self.landmark_source_var = tk.StringVar(value="No render yet")
        self.show_pred_var = tk.BooleanVar(value=True)
        self.show_snapped_var = tk.BooleanVar(value=True)
        self.show_gt_var = tk.BooleanVar(value=True)
        self.show_landmarks_var = tk.BooleanVar(value=True)
        self.landmark_vars = {
            lm: tk.BooleanVar(value=True) for lm in LANDMARK_ORDER
        }
        self.selected_sample_var = tk.StringVar(value="(none)")
        self.selected_split_var = tk.StringVar(value="-")

        self.sample_to_split: dict[str, str] = {}
        self.sample_names: list[str] = []
        self.train_names: list[str] = []
        self.test_names: list[str] = []
        self.preview_processes: list[subprocess.Popen] = []
        self.vtk_widget = None
        self.vtk_renderer = None
        self.vtk_render_window = None
        self.vtk_interactor = None
        self.last_landmark_source = ""
        self.embedded_vtk_available = False
        self._log_buffer: list[str] = []

        self._build_ui()
        self.refresh_lists()

    def _build_stat_card(self, parent, title: str, text_var: tk.StringVar):
        card = ttk.Frame(parent, padding=(12, 10), style="StatCard.TFrame")
        card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Label(card, text=title, style="StatTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(card, textvariable=text_var, style="StatValue.TLabel").pack(anchor=tk.W, pady=(4, 0))
        return card

    def _build_dataset_panel(self, parent, title: str, listbox_name: str, bind_callback):
        box = ttk.LabelFrame(parent, text=title, padding=10)
        box.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        ttk.Label(box, text="Select a sample, then render, predict, or export.", style="Muted.TLabel").pack(anchor=tk.W, pady=(0, 6))
        list_shell = ttk.Frame(box, style="Card.TFrame")
        list_shell.pack(fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(list_shell, orient=tk.VERTICAL)
        listbox = tk.Listbox(
            list_shell,
            width=38,
            height=16,
            exportselection=False,
            yscrollcommand=scrollbar.set,
        )
        scrollbar.config(command=listbox.yview)
        style_listbox(listbox)
        listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        listbox.bind("<<ListboxSelect>>", bind_callback)
        listbox.bind("<Enter>", lambda _e, lb=listbox: lb.focus_set())
        setattr(self, listbox_name, listbox)
        return listbox

    def _build_ui(self):
        shell = ttk.Frame(self.root, padding=14, style="App.TFrame")
        shell.pack(fill=tk.BOTH, expand=True)

        hero = ttk.Frame(shell, padding=(18, 16), style="Hero.TFrame")
        hero.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(hero, text="Training Result VTK Browser", style="HeroTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(
            hero,
            text="Browse train/test samples, run single-sample inference, and inspect landmark outputs in a polished VTK workspace.",
            style="HeroSub.TLabel",
        ).pack(anchor=tk.W, pady=(4, 0))

        stat_row = ttk.Frame(shell, padding=(0, 0, 0, 8), style="App.TFrame")
        stat_row.pack(fill=tk.X)
        self._build_stat_card(stat_row, "Selected Sample", self.selected_sample_var)
        self._build_stat_card(stat_row, "Viewer Mode", self.viewer_mode_var)
        last_card = self._build_stat_card(stat_row, "Landmark Source", self.landmark_source_var)
        last_card.pack_configure(padx=(0, 0))

        toolbar = ttk.Frame(shell, padding=12, style="Card.TFrame")
        toolbar.pack(fill=tk.X, pady=(0, 12))
        toolbar.columnconfigure(1, weight=1)
        ttk.Label(toolbar, text="Project Root", style="SectionTitle.TLabel").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(toolbar, textvariable=self.project_root_var).grid(row=0, column=1, sticky=tk.EW, padx=(10, 10))
        ttk.Label(toolbar, text="Seed", style="SectionTitle.TLabel").grid(row=0, column=2, sticky=tk.W)
        ttk.Entry(toolbar, textvariable=self.seed_var, width=8).grid(row=0, column=3, sticky=tk.W, padx=(8, 10))
        ttk.Checkbutton(toolbar, text="Debug", variable=self.debug_var).grid(row=0, column=4, sticky=tk.W, padx=(0, 10))
        ttk.Button(toolbar, text="Refresh Split", command=self.refresh_lists, style="Accent.TButton").grid(row=0, column=5, sticky=tk.E)
        ttk.Label(toolbar, text="Model File", style="ToolLabel.TLabel").grid(row=1, column=0, sticky=tk.W, pady=(10, 0))
        ttk.Label(toolbar, textvariable=self.model_name_var, style="Value.TLabel").grid(row=1, column=1, sticky=tk.W, padx=(10, 0), pady=(10, 0))

        body = ttk.Frame(shell, style="App.TFrame")
        body.pack(fill=tk.BOTH, expand=True)

        sidebar = ttk.Frame(body, padding=12, style="Card.TFrame")
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(sidebar, text="Datasets", style="SectionTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(sidebar, text="Quickly switch between train and test samples.", style="Muted.TLabel").pack(anchor=tk.W, pady=(2, 10))
        self._build_dataset_panel(sidebar, "Test Set", "test_list", self.on_select_test)
        self._build_dataset_panel(sidebar, "Train Set", "train_list", self.on_select_train)

        main = ttk.Frame(body, padding=(12, 0, 0, 0), style="App.TFrame")
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        info = ttk.LabelFrame(main, text="Selection", padding=12)
        info.pack(fill=tk.X)
        info.columnconfigure(1, weight=1)
        ttk.Label(info, text="Sample", style="SectionTitle.TLabel").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(info, textvariable=self.selected_sample_var, style="Value.TLabel").grid(row=0, column=1, sticky=tk.W, padx=(10, 0))
        ttk.Label(info, text="Split", style="SectionTitle.TLabel").grid(row=0, column=2, sticky=tk.W, padx=(20, 0))
        ttk.Label(info, textvariable=self.selected_split_var, style="Value.TLabel").grid(row=0, column=3, sticky=tk.W, padx=(10, 0))
        ttk.Label(info, text="Once a sample is selected, you can preview, predict, or export from the action panel below.", style="Muted.TLabel").grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(8, 0))

        action_bar = ttk.LabelFrame(main, text="Quick Actions", padding=12)
        action_bar.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(action_bar, text="Render in GUI", command=self.view_selected, style="Accent.TButton").pack(side=tk.LEFT)
        ttk.Button(action_bar, text="Predict (Hybrid PT+Patch)", command=self.predict_selected_hybrid, style="Success.TButton").pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(action_bar, text="Export VTK (.vtp)", command=self.export_selected, style="Quiet.TButton").pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(action_bar, text="Export Coordinates (.csv)", command=self.export_selected_landmark_coordinates, style="Quiet.TButton").pack(side=tk.LEFT, padx=(8, 0))

        hybrid_box = ttk.LabelFrame(main, text="Model Path · Hybrid PT+Patch Floor", padding=12)
        hybrid_box.pack(fill=tk.X, pady=(10, 0))
        hybrid_box.columnconfigure(1, weight=1)
        ttk.Label(hybrid_box, text="Hybrid model (.pth)", style="SectionTitle.TLabel").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(hybrid_box, textvariable=self.hybrid_model_var).grid(row=0, column=1, sticky=tk.EW, padx=(10, 10))
        ttk.Button(hybrid_box, text="Browse...", command=self.browse_hybrid_model, style="Quiet.TButton").grid(row=0, column=2, sticky=tk.W)
        ttk.Label(
            hybrid_box,
            text="Single unified checkpoint (UnifiedCoarseFineNet). Recommended: joint_hybrid_pt_patch_floor_seed42_sigma0.04.pth",
            style="Muted.TLabel",
        ).grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(8, 0))

        viewer = ttk.LabelFrame(main, text="Embedded VTK View", padding=8)
        viewer.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self._init_embedded_vtk(viewer)

        controls_row = ttk.Frame(main, style="App.TFrame")
        controls_row.pack(fill=tk.X, pady=(10, 0))

        toggles = ttk.LabelFrame(controls_row, text="Landmark Layers", padding=12)
        toggles.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Checkbutton(toggles, text="Show Landmarks", variable=self.show_landmarks_var, command=self.rerender_selected_if_any).pack(side=tk.LEFT)
        ttk.Separator(toggles, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=(10, 10))
        ttk.Checkbutton(toggles, text="soft_argmax", variable=self.show_pred_var, command=self.rerender_selected_if_any).pack(side=tk.LEFT)
        ttk.Checkbutton(toggles, text="snap_mesh", variable=self.show_snapped_var, command=self.rerender_selected_if_any).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Checkbutton(toggles, text="ground_truth", variable=self.show_gt_var, command=self.rerender_selected_if_any).pack(side=tk.LEFT, padx=(8, 0))

        landmark_box = ttk.LabelFrame(controls_row, text="Specific Landmarks", padding=12)
        landmark_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
        ttk.Button(landmark_box, text="All", command=self.select_all_landmarks, style="Accent.TButton").grid(row=0, column=0, sticky=tk.W)
        ttk.Button(landmark_box, text="None", command=self.clear_all_landmarks, style="Quiet.TButton").grid(row=0, column=1, sticky=tk.W, padx=(8, 0))
        for idx, lm in enumerate(LANDMARK_ORDER):
            row = 1 + idx // 3
            col = idx % 3
            ttk.Checkbutton(
                landmark_box,
                text=lm,
                variable=self.landmark_vars[lm],
                command=self.rerender_selected_if_any,
            ).grid(row=row, column=col, sticky=tk.W, padx=(0, 14), pady=(6, 0))

        log_box = ttk.LabelFrame(main, text="Activity Log", padding=8)
        log_box.pack(fill=tk.BOTH, expand=False, pady=(10, 0))
        self.log_text = tk.Text(log_box, height=7, wrap=tk.WORD)
        style_text_widget(self.log_text)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log("Ready.")
        self.log(f"Python: {sys.executable}")

        if self._log_buffer:
            for msg in self._log_buffer:
                self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
            self._log_buffer.clear()

    def log(self, msg: str):
        if hasattr(self, "log_text") and self.log_text is not None:
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
        else:
            self._log_buffer.append(msg)

    def get_project_root(self) -> Path:
        return Path(self.project_root_var.get().strip()).resolve()

    def get_selected_sample(self) -> str | None:
        sample = self.selected_sample_var.get().strip()
        if sample in ("", "(none)"):
            return None
        return sample

    def get_enabled_landmarks(self) -> set[str]:
        if not self.show_landmarks_var.get():
            return set()
        return {lm for lm, var in self.landmark_vars.items() if bool(var.get())}

    def select_all_landmarks(self):
        for var in self.landmark_vars.values():
            var.set(True)
        self.rerender_selected_if_any()

    def clear_all_landmarks(self):
        for var in self.landmark_vars.values():
            var.set(False)
        self.rerender_selected_if_any()

    def browse_hybrid_model(self):
        start_dir = str(self.get_project_root() / "models")
        path = filedialog.askopenfilename(
            title="Select Hybrid PT+Patch model (.pth)",
            initialdir=start_dir,
            filetypes=[("PyTorch Model", "*.pth"), ("All Files", "*.*")],
        )
        if path:
            self.hybrid_model_var.set(path)
            self.model_name_var.set(Path(path).name)

    def predict_selected_hybrid(self):
        sample = self.get_selected_sample()
        if not sample:
            messagebox.showwarning("No sample selected", "Select one sample from Test Set or Train Set first.")
            return
        self.log(f"[predict-hybrid] running Hybrid PT+Patch prediction for {sample} ...")
        worker = threading.Thread(target=self._predict_selected_hybrid_worker, args=(sample,), daemon=True)
        worker.start()

    def _predict_selected_hybrid_worker(self, sample: str):
        project_root = self.get_project_root()
        hybrid_path = Path(self.hybrid_model_var.get().strip())
        try:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--predict-hybrid-sample", sample,
                "--project-root", str(project_root),
                "--hybrid-model", str(hybrid_path),
            ]
            if self.debug_var.get():
                cmd.append("--debug")
            res = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True, check=False)
            if res.returncode != 0:
                detail = (res.stderr or "").strip() or (res.stdout or "").strip() or f"Process exited with code {res.returncode}"
                raise RuntimeError(detail)
            out_text = (res.stdout or "").strip()
            payload = None
            for line in reversed(out_text.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        payload = json.loads(line)
                        break
                    except Exception:
                        continue
            if not payload or not payload.get("ok"):
                raise RuntimeError(out_text or "Prediction subprocess produced no valid output.")
            out_dir = payload.get("out_dir", "")
            errs = payload.get("errs", {})
            def _done():
                refined_mm = float(errs.get("refined_mean_mm", float("nan")))
                snapped_mm = float(errs.get("snapped_mean_mm", float("nan")))
                self.log(
                    f"[predict-hybrid] done for {sample} -> {out_dir} | "
                    f"refined={refined_mm:.3f} snapped={snapped_mm:.3f} mm"
                )
                self._render_in_gui(sample)
            self.root.after(0, _done)
        except Exception as e:
            err_msg = str(e)
            self.root.after(0, lambda msg=err_msg: messagebox.showerror("Predict (Hybrid) failed", msg))

    def refresh_lists(self):
        try:
            seed = parse_seed(self.seed_var.get().strip())
        except Exception as e:
            messagebox.showerror("Invalid seed", str(e))
            return

        project_root = self.get_project_root()
        data_root = project_root / "data" / "pointcloud"
        self.sample_names = load_sample_names(data_root)
        self.train_names, self.test_names = split_train_test(self.sample_names, seed)

        self.sample_to_split = {}
        for n in self.train_names:
            self.sample_to_split[n] = "train"
        for n in self.test_names:
            self.sample_to_split[n] = "test"

        self.test_list.delete(0, tk.END)
        for n in self.test_names:
            self.test_list.insert(tk.END, n)

        self.train_list.delete(0, tk.END)
        for n in self.train_names:
            self.train_list.insert(tk.END, n)

        self.selected_sample_var.set("(none)")
        self.selected_split_var.set("-")
        self.landmark_source_var.set("No render yet")
        self.log(f"Loaded {len(self.sample_names)} samples | train={len(self.train_names)} test={len(self.test_names)} | seed={seed}")

    def on_select_test(self, _event=None):
        sel = self.test_list.curselection()
        if not sel:
            return
        self.train_list.selection_clear(0, tk.END)
        sample = self.test_list.get(sel[0])
        self.selected_sample_var.set(sample)
        self.selected_split_var.set("test")
        self.landmark_source_var.set("Awaiting render")

    def on_select_train(self, _event=None):
        sel = self.train_list.curselection()
        if not sel:
            return
        self.test_list.selection_clear(0, tk.END)
        sample = self.train_list.get(sel[0])
        self.selected_sample_var.set(sample)
        self.selected_split_var.set("train")
        self.landmark_source_var.set("Awaiting render")

    def export_selected(self):
        sample = self.get_selected_sample()
        if not sample:
            messagebox.showwarning("No sample selected", "Select one sample from Test Set or Train Set first.")
            return

        split_name = self.sample_to_split.get(sample, self.selected_split_var.get().strip() or "unknown")
        project_root = self.get_project_root()
        out_path = project_root / "results" / "vtk_models" / split_name / f"{sample}.vtp"

        try:
            poly, n_cloud, n_lm = build_polydata_for_sample(project_root, sample)
            save_polydata_vtp(poly, out_path)
            self.log(f"[export] {sample} -> {out_path} | cloud_pts={n_cloud} lm_pts={n_lm}")
            messagebox.showinfo("Export complete", f"Saved:\n{out_path}")
        except Exception as e:
            self.log(f"[error] export failed for {sample}: {e}")
            messagebox.showerror("Export failed", str(e))

    def export_selected_landmark_coordinates(self):
        sample = self.get_selected_sample()
        if not sample:
            messagebox.showwarning("No sample selected", "Select one sample from Test Set or Train Set first.")
            return

        selected_landmarks = {lm for lm, var in self.landmark_vars.items() if bool(var.get())}
        if not selected_landmarks:
            messagebox.showwarning("No landmarks selected", "Choose at least one landmark, or click All.")
            return

        selected_tags: list[str] = []
        if self.show_pred_var.get():
            selected_tags.append("pred")
        if self.show_snapped_var.get():
            selected_tags.append("snapped")
        if self.show_gt_var.get():
            selected_tags.append("gt")
        if not selected_tags:
            messagebox.showwarning("No coordinate layer selected", "Enable soft_argmax, snap_mesh, or ground_truth before exporting.")
            return

        split_name = self.sample_to_split.get(sample, self.selected_split_var.get().strip() or "unknown")
        project_root = self.get_project_root()
        out_dir = project_root / "results" / "landmark_coordinates" / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        default_path = out_dir / f"{sample}_landmark_coordinates.csv"
        path = filedialog.asksaveasfilename(
            title="Export landmark coordinates as CSV",
            initialdir=str(out_dir),
            initialfile=default_path.name,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All Files", "*.*")],
        )
        if not path:
            return

        try:
            records, source = collect_landmark_coordinate_records(
                project_root=project_root,
                sample=sample,
                selected_landmarks=selected_landmarks,
                selected_tags=selected_tags,
            )
            if not records:
                raise RuntimeError(
                    "No coordinates found for the selected landmark/layer combination. "
                    "Run prediction first if you need Final or Snapped coordinates."
                )
            fieldnames = ["patient_id", "sample", "layer", "landmark_index", "landmark", "x", "y", "z", "source"]
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(records)
            self.log(
                f"[export-coordinates] {sample} -> {path} | rows={len(records)} "
                f"landmarks={len(selected_landmarks)} layers={','.join(LAYER_DISPLAY_NAMES.get(t, t) for t in selected_tags)} source={source or 'none'}"
            )
            messagebox.showinfo("Coordinate export complete", f"Saved {len(records)} coordinate rows:\n{path}")
        except Exception as e:
            self.log(f"[error] coordinate export failed for {sample}: {e}")
            messagebox.showerror("Coordinate export failed", str(e))

    def _init_embedded_vtk(self, parent):
        try:
            vtk, _ = get_vtk_bindings()
            vtk_tk_cls = get_vtk_tk_interactor_class()
            self.vtk_widget = vtk_tk_cls(parent, width=860, height=420)
            self.vtk_widget.pack(fill=tk.BOTH, expand=True)
            self.vtk_render_window = self.vtk_widget.GetRenderWindow()
            self.vtk_renderer = vtk.vtkRenderer()
            self.vtk_renderer.SetBackground(1.0, 1.0, 1.0)
            self.vtk_render_window.AddRenderer(self.vtk_renderer)
            self.vtk_interactor = self.vtk_render_window.GetInteractor()
            self.vtk_interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
            self.vtk_interactor.Initialize()
            self.vtk_render_window.Render()
            self.embedded_vtk_available = True
            self.viewer_mode_var.set("Embedded VTK")
        except Exception as e:
            self.vtk_widget = None
            self.vtk_renderer = None
            self.vtk_render_window = None
            self.vtk_interactor = None
            self.embedded_vtk_available = False
            self.viewer_mode_var.set("Popup Renderer")
            self.log(f"[warn] embedded VTK init failed, fallback to popup renderer: {e}")
            ttk.Label(parent, text="Embedded VTK unavailable on this environment; using popup renderer fallback.").pack(anchor=tk.W)

    def rerender_selected_if_any(self):
        sample = self.get_selected_sample()
        if sample and self.embedded_vtk_available:
            self._render_in_gui(sample, reset_camera=False)

    def view_selected(self):
        sample = self.get_selected_sample()
        if not sample:
            messagebox.showwarning("No sample selected", "Select one sample from Test Set or Train Set first.")
            return

        if self.embedded_vtk_available:
            self._render_in_gui(sample)
        else:
            self._view_popup_fallback(sample)

    def _view_popup_fallback(self, sample: str):
        project_root = self.get_project_root()
        enabled_landmarks = sorted(self.get_enabled_landmarks())
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--preview-sample",
            sample,
            "--project-root",
            str(project_root),
            "--show-landmarks",
            _bool_to_cli_flag(self.show_landmarks_var.get()),
            "--show-pred",
            _bool_to_cli_flag(self.show_pred_var.get()),
            "--show-snapped",
            _bool_to_cli_flag(self.show_snapped_var.get()),
            "--show-gt",
            _bool_to_cli_flag(self.show_gt_var.get()),
            "--enabled-landmarks",
            ",".join(enabled_landmarks),
        ]
        if self.debug_var.get():
            cmd.append("--debug")
        try:
            subprocess.Popen(cmd)
            self.viewer_mode_var.set("Popup Renderer")
            self.landmark_source_var.set("Popup preview opened")
            self.log(
                f"[view] embedded unavailable; launched popup preview for {sample} "
                f"| enabled_landmarks={len(enabled_landmarks)}"
            )
        except Exception as e:
            self.log(f"[error] popup preview failed for {sample}: {e}")
            messagebox.showerror("View failed", str(e))

    def _render_in_gui(self, sample: str, reset_camera: bool = True):
        if not self.embedded_vtk_available or self.vtk_renderer is None or self.vtk_render_window is None:
            self._view_popup_fallback(sample)
            return

        try:
            vtk, vtk_np = get_vtk_bindings()
        except Exception as e:
            msg = (
                f"VTK is not available in current Python environment: {e}\n"
                "Install with: pip install vtk\n"
                "If still failing, check Windows Security Smart App Control blocks."
            )
            self.log(f"[error] {msg}")
            messagebox.showerror("VTK missing", msg)
            return

        project_root = self.get_project_root()
        try:
            _show_lm = self.show_landmarks_var.get()
            source_dir = add_sample_scene(
                vtk=vtk,
                vtk_np=vtk_np,
                renderer=self.vtk_renderer,
                project_root=project_root,
                sample=sample,
                show_map={
                    "pred": _show_lm and self.show_pred_var.get(),
                    "snapped": _show_lm and self.show_snapped_var.get(),
                    "gt": _show_lm and self.show_gt_var.get(),
                },
                enabled_landmarks=self.get_enabled_landmarks(),
            )
            self.last_landmark_source = source_dir
            self.viewer_mode_var.set("Embedded VTK")
            self.landmark_source_var.set(Path(source_dir).name if source_dir else "None")
            if reset_camera:
                self.vtk_renderer.ResetCamera()
            self.vtk_render_window.Render()
            if self.vtk_interactor is not None:
                self.vtk_interactor.Render()
            if not reset_camera:
                pass  # keep legend update quiet
            else:
                self.log(f"[view] rendered in GUI: {sample} | landmark_source={source_dir or 'none'}")
        except Exception as e:
            self.log(f"[error] failed to render {sample}: {e}")
            messagebox.showerror("View failed", str(e))

def run_preview_mode(
    project_root: Path,
    sample: str,
    debug: bool = False,
    show_map: dict[str, bool] | None = None,
    enabled_landmarks: set[str] | None = None,
) -> int:
    if show_map is None:
        show_map = {"pred": True, "snapped": True, "gt": True}
    if enabled_landmarks is None:
        enabled_landmarks = set(LANDMARK_ORDER)

    try:
        root = tk.Tk()
        _app = PreviewPopupApp(
            root=root,
            project_root=project_root,
            sample=sample,
            show_map=show_map,
            enabled_landmarks=enabled_landmarks,
        )
        if debug:
            print(
                f"[debug] preview sample={sample} source=control_popup "
                f"show_map={show_map} enabled_landmarks={sorted(enabled_landmarks)}"
            )
        root.mainloop()
        return 0
    except Exception as e:
        print(f"[error] preview control window failed for {sample}: {e}", file=sys.stderr)
        if debug:
            traceback.print_exc()
        return 1


def run_render_only_mode(
    project_root: Path,
    sample: str,
    debug: bool = False,
    show_map: dict[str, bool] | None = None,
    enabled_landmarks: set[str] | None = None,
) -> int:
    if show_map is None:
        show_map = {"pred": True, "snapped": True, "gt": True}
    if enabled_landmarks is None:
        enabled_landmarks = set(LANDMARK_ORDER)
    try:
        vtk, vtk_np = get_vtk_bindings()
        renderer = vtk.vtkRenderer()
        source_dir = add_sample_scene(
            vtk=vtk,
            vtk_np=vtk_np,
            renderer=renderer,
            project_root=project_root,
            sample=sample,
            show_map=show_map,
            enabled_landmarks=enabled_landmarks,
        )
        if debug:
            print(
                f"[debug] render-only sample={sample} source={source_dir or 'none'} "
                f"show_map={show_map} enabled_landmarks={sorted(enabled_landmarks)}"
            )

        window = vtk.vtkRenderWindow()
        window.SetWindowName(f"VTK Render - {sample}")
        window.AddRenderer(renderer)
        window.SetSize(1200, 800)

        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(window)
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        window.Render()
        interactor.Initialize()
        interactor.Start()
        return 0
    except Exception as e:
        print(f"[error] render-only failed for {sample}: {e}", file=sys.stderr)
        if debug:
            traceback.print_exc()
        return 1


def parse_cli_args(argv: list[str]):
    import argparse

    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--preview-sample", default="")
    ap.add_argument("--render-only-sample", default="")
    ap.add_argument("--predict-flipv3-sample", default="")
    ap.add_argument("--stage1-model", default="")
    ap.add_argument("--stage2-model", default="")
    ap.add_argument("--predict-hybrid-sample", default="")
    ap.add_argument("--hybrid-model", default="")
    ap.add_argument("--project-root", default="")
    ap.add_argument("--show-landmarks", default="1")
    ap.add_argument("--show-pred", default="1")
    ap.add_argument("--show-snapped", default="1")
    ap.add_argument("--show-gt", default="1")
    ap.add_argument("--enabled-landmarks", default=",".join(LANDMARK_ORDER))
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_cli_args(sys.argv[1:] if argv is None else argv)

    if args.preview_sample:
        project_root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[2]
        show_landmarks = _cli_flag_to_bool(args.show_landmarks)
        enabled_landmarks = _parse_landmark_csv(args.enabled_landmarks) if show_landmarks else set()
        show_map = {
            "pred": show_landmarks and _cli_flag_to_bool(args.show_pred),
            "snapped": show_landmarks and _cli_flag_to_bool(args.show_snapped),
            "gt": show_landmarks and _cli_flag_to_bool(args.show_gt),
        }
        raise SystemExit(
            run_preview_mode(
                project_root,
                args.preview_sample,
                debug=args.debug,
                show_map=show_map,
                enabled_landmarks=enabled_landmarks,
            )
        )

    if args.render_only_sample:
        project_root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[2]
        show_landmarks = _cli_flag_to_bool(args.show_landmarks)
        enabled_landmarks = _parse_landmark_csv(args.enabled_landmarks) if show_landmarks else set()
        show_map = {
            "pred": show_landmarks and _cli_flag_to_bool(args.show_pred),
            "snapped": show_landmarks and _cli_flag_to_bool(args.show_snapped),
            "gt": show_landmarks and _cli_flag_to_bool(args.show_gt),
        }
        raise SystemExit(
            run_render_only_mode(
                project_root,
                args.render_only_sample,
                debug=args.debug,
                show_map=show_map,
                enabled_landmarks=enabled_landmarks,
            )
        )

    if args.predict_flipv3_sample:
        project_root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[2]
        if not args.stage1_model or not args.stage2_model:
            print("[error] --stage1-model and --stage2-model are required for --predict-flipv3-sample", file=sys.stderr)
            raise SystemExit(2)
        try:
            out_dir, errs = run_flip_v3_single_sample_export(
                project_root=project_root,
                sample=args.predict_flipv3_sample,
                stage1_model_path=Path(args.stage1_model),
                stage2_model_path=Path(args.stage2_model),
            )
            print(json.dumps({"ok": True, "out_dir": str(out_dir), "errs": errs}, ensure_ascii=False))
            raise SystemExit(0)
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)
            if args.debug:
                traceback.print_exc()
            raise SystemExit(1)

    if args.predict_hybrid_sample:
        project_root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[2]
        if not args.hybrid_model:
            print("[error] --hybrid-model is required for --predict-hybrid-sample", file=sys.stderr)
            raise SystemExit(2)
        try:
            out_dir, errs = run_hybrid_pt_patch_single_sample_export(
                project_root=project_root,
                sample=args.predict_hybrid_sample,
                model_path=Path(args.hybrid_model),
            )
            print(json.dumps({"ok": True, "out_dir": str(out_dir), "errs": errs}, ensure_ascii=False))
            raise SystemExit(0)
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)
            if args.debug:
                traceback.print_exc()
            raise SystemExit(1)

    root = tk.Tk()
    app = TrainingResultVTKGui(root)
    _ = app
    root.mainloop()


if __name__ == "__main__":
    main()
