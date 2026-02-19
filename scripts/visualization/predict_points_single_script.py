"""
单脚本（Stage1 + Stage2）：
1) 使用 pointnet2_stage1_final.pth 先做粗预测
2) 使用 pointnet2_stage2_refiner_best.pth 做残差细化
3) 反归一化回原始坐标轴并导出 XYZ
4) 可选：单样本做 mesh 距离检查并输出贴面点
"""

import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[2]
MODELS_DIR = PROJECT_ROOT / 'models'

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from pointnet2_reg import PointNet2RegMSG  # noqa: E402

try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample  # noqa: E402
except Exception:
    furthest_point_sample = None

try:
    from pointnet2_ops.pointnet2_modules import (
        PointnetSAModuleMSG as PointNetSetAbstractionMsg,
        PointnetSAModule as PointNetSetAbstraction,
    )
except Exception:
    from pointnet2_utils import PointNetSetAbstractionMsg, PointNetSetAbstraction


NUM_TARGET_POINTS = 9
MAX_POINTS = 8192
PATCH_POINTS = 512
PATCH_RADIUS = 0.25
ADAPTIVE_RADIUS = np.array([0.373, 0.328, 0.322, 0.413, 0.376, 0.373, 0.362, 0.567, 0.509], dtype=np.float32)

# 与训练脚本保持一致
DROPOUT_STAGE1 = 0.4
SA1_RADII_STAGE1 = [0.1, 0.2, 0.4]
SA2_RADII_STAGE1 = [0.2, 0.4, 0.8]

DROPOUT_STAGE2 = 0.3
SA1_RADII_STAGE2 = [0.05, 0.1, 0.2]
SA2_RADII_STAGE2 = [0.1, 0.2, 0.4]


class PointNet2RegMSGCompatSH(torch.nn.Module):
    """兼容旧 checkpoint 键名：s.* 和 h.*"""

    def __init__(
        self,
        output_dim=27,
        normal_channel=False,
        dropout=0.35,
        sa1_radii=None,
        sa2_radii=None,
        sa1_nsamples=None,
        sa2_nsamples=None,
    ):
        super().__init__()
        in_channel = 3 if normal_channel else 0
        self.normal_channel = normal_channel
        sa1_radii = sa1_radii or [0.1, 0.2, 0.4]
        sa2_radii = sa2_radii or [0.2, 0.4, 0.8]
        sa1_nsamples = sa1_nsamples or [16, 32, 128]
        sa2_nsamples = sa2_nsamples or [32, 64, 128]

        self.s = torch.nn.ModuleList(
            [
                PointNetSetAbstractionMsg(
                    npoint=512,
                    radii=sa1_radii,
                    nsamples=sa1_nsamples,
                    mlps=[
                        [in_channel, 32, 32, 64],
                        [in_channel, 64, 64, 128],
                        [in_channel, 64, 96, 128],
                    ],
                    use_xyz=True,
                ),
                PointNetSetAbstractionMsg(
                    npoint=128,
                    radii=sa2_radii,
                    nsamples=sa2_nsamples,
                    mlps=[
                        [320, 64, 64, 128],
                        [320, 128, 128, 256],
                        [320, 128, 128, 256],
                    ],
                    use_xyz=True,
                ),
                PointNetSetAbstraction(
                    npoint=None,
                    radius=None,
                    nsample=None,
                    mlp=[640, 256, 512, 1024],
                    use_xyz=True,
                ),
            ]
        )

        self.h = torch.nn.Sequential(
            torch.nn.Linear(1024, 512),
            torch.nn.BatchNorm1d(512),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(512, 256),
            torch.nn.BatchNorm1d(256),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(256, output_dim),
        )

    def forward(self, xyz):
        bsz, _, _ = xyz.shape
        xyz = xyz.contiguous()
        if self.normal_channel and xyz.shape[1] >= 6:
            norm = xyz[:, 3:, :].contiguous()
            xyz = xyz[:, :3, :].contiguous()
        else:
            norm = None

        l1_xyz, l1_points = self.s[0](
            xyz.transpose(1, 2).contiguous(),
            norm.transpose(1, 2).contiguous() if norm is not None else None,
        )
        l2_xyz, l2_points = self.s[1](l1_xyz, l1_points)
        _, l3_points = self.s[2](l2_xyz, l2_points)
        x = l3_points.view(bsz, 1024)
        x = self.h(x)
        return x


def farthest_point_sampling(points_np: np.ndarray, n_samples: int, device: torch.device) -> np.ndarray:
    if points_np.shape[0] == 0:
        raise RuntimeError('点云为空')
    if points_np.shape[0] < n_samples:
        idx = np.random.choice(points_np.shape[0], n_samples, replace=True)
        return points_np[idx]

    if furthest_point_sample is not None and device.type == 'cuda':
        try:
            pts = torch.from_numpy(points_np).float().unsqueeze(0).to(device)
            idx = furthest_point_sample(pts, n_samples)
            return points_np[idx[0].cpu().numpy()]
        except Exception:
            pass

    idx = np.random.choice(points_np.shape[0], n_samples, replace=False)
    return points_np[idx]


def strip_state_dict(state):
    state_dict = state['state_dict'] if isinstance(state, dict) and 'state_dict' in state else state
    cleaned = {}
    for k, v in state_dict.items():
        key = k[len('module.'):] if k.startswith('module.') else k
        cleaned[key] = v
    return cleaned


def torch_load_weights(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def build_stage1_model(device: torch.device):
    model = PointNet2RegMSG(
        output_dim=27,
        normal_channel=False,
        dropout=DROPOUT_STAGE1,
        sa1_radii=SA1_RADII_STAGE1,
        sa2_radii=SA2_RADII_STAGE1,
    ).to(device)
    return model


def build_stage2_model(device: torch.device):
    model = PointNet2RegMSG(
        output_dim=3,
        normal_channel=False,
        dropout=DROPOUT_STAGE2,
        sa1_radii=SA1_RADII_STAGE2,
        sa2_radii=SA2_RADII_STAGE2,
    ).to(device)
    return model


def load_models(stage1_path: Path, stage2_path: Path, device: torch.device):
    if not stage1_path.exists():
        raise FileNotFoundError(f'Stage1 模型不存在: {stage1_path}')
    if not stage2_path.exists():
        raise FileNotFoundError(f'Stage2 模型不存在: {stage2_path}')

    s1 = strip_state_dict(torch_load_weights(stage1_path, device))
    s2 = strip_state_dict(torch_load_weights(stage2_path, device))

    use_compat_stage1 = any(k.startswith('s.') or k.startswith('h.') for k in s1.keys())
    use_compat_stage2 = any(k.startswith('s.') or k.startswith('h.') for k in s2.keys())

    if use_compat_stage1:
        stage1 = PointNet2RegMSGCompatSH(
            output_dim=27,
            normal_channel=False,
            dropout=DROPOUT_STAGE1,
            sa1_radii=SA1_RADII_STAGE1,
            sa2_radii=SA2_RADII_STAGE1,
        ).to(device)
    else:
        stage1 = build_stage1_model(device)

    if use_compat_stage2:
        stage2 = PointNet2RegMSGCompatSH(
            output_dim=3,
            normal_channel=False,
            dropout=DROPOUT_STAGE2,
            sa1_radii=SA1_RADII_STAGE2,
            sa2_radii=SA2_RADII_STAGE2,
        ).to(device)
    else:
        stage2 = build_stage2_model(device)

    stage1.load_state_dict(s1, strict=True)
    stage2.load_state_dict(s2, strict=True)
    stage1.eval()
    stage2.eval()
    return stage1, stage2


def load_samples(pointcloud_root: Path, only_project: str, device: torch.device):
    if not pointcloud_root.exists():
        raise FileNotFoundError(f'点云目录不存在: {pointcloud_root}')

    project_names = sorted([d.name for d in pointcloud_root.iterdir() if d.is_dir()])
    if only_project:
        project_names = [n for n in project_names if n == only_project]

    samples = []
    for name in tqdm(project_names, desc='加载样本'):
        pc_path = pointcloud_root / name / 'pointcloud_full.npy'
        lm_path = pointcloud_root / name / 'nose_landmarks.npy'
        if not pc_path.exists() or not lm_path.exists():
            continue

        try:
            pc = np.load(pc_path).astype(np.float32)
            if pc.ndim != 2 or pc.shape[1] != 3 or pc.shape[0] == 0:
                continue

            all_landmarks = np.load(lm_path).astype(np.float32)
            if all_landmarks.ndim == 1:
                all_landmarks = all_landmarks.reshape(-1, 3)
            label = all_landmarks[-NUM_TARGET_POINTS:, :]

            centroid = np.mean(pc, axis=0)
            pc_centered = pc - centroid
            label_centered = label - centroid

            scale = float(np.std(pc_centered))
            scale = 1.0 if scale < 1e-6 else scale

            pc_norm = pc_centered / scale
            label_norm = label_centered / scale

            pc_sampled = farthest_point_sampling(pc_norm, MAX_POINTS, device=device)

            samples.append({
                'project_name': name,
                'pc_original': pc.astype(np.float32),             # (N_full,3) for surface snapping
                'pc_norm': pc_sampled.astype(np.float32),          # (N,3)
                'pc_tensor': pc_sampled.T.astype(np.float32),      # (3,N)
                'label_norm': label_norm.astype(np.float32),       # (9,3)
                'label_original': label.astype(np.float32),        # (9,3)
                'centroid': centroid.astype(np.float32),
                'scale': scale,
            })
        except Exception:
            continue

    if not samples:
        raise RuntimeError('未加载到有效样本，请检查 data/pointcloud 下是否有 pointcloud_full.npy 和 nose_landmarks.npy')
    return samples


def crop_patch(pc_norm: np.ndarray, center_norm: np.ndarray, radius: float, n_points: int) -> np.ndarray:
    dists = np.linalg.norm(pc_norm - center_norm, axis=1)
    inside = np.where(dists < radius)[0]
    if inside.size == 0:
        inside = np.argsort(dists)[:n_points]
    if inside.size < n_points:
        repeat_idx = np.random.choice(inside, n_points - inside.size, replace=True)
        inside = np.concatenate([inside, repeat_idx])
    else:
        inside = np.random.choice(inside, n_points, replace=False)
    patch = pc_norm[inside] - center_norm
    return patch.T.astype(np.float32)  # (3, PATCH_POINTS)


def infer_one_sample(sample, stage1, stage2, device: torch.device, patch_radius: float, radius_mode: str):
    x = torch.from_numpy(sample['pc_tensor']).unsqueeze(0).to(device)
    with torch.no_grad():
        coarse_norm = stage1(x).cpu().numpy().reshape(NUM_TARGET_POINTS, 3)

    patches = []
    for j in range(NUM_TARGET_POINTS):
        radius_j = float(ADAPTIVE_RADIUS[j]) if radius_mode == 'adaptive' else float(patch_radius)
        patch = crop_patch(sample['pc_norm'], coarse_norm[j], radius=radius_j, n_points=PATCH_POINTS)
        patches.append(patch)

    patches_t = torch.from_numpy(np.stack(patches, axis=0)).float().to(device)
    with torch.no_grad():
        residual = stage2(patches_t).cpu().numpy().reshape(NUM_TARGET_POINTS, 3)

    refined_norm = coarse_norm + residual

    coarse_original = coarse_norm * sample['scale'] + sample['centroid']
    refined_original = refined_norm * sample['scale'] + sample['centroid']

    return coarse_original, refined_original


def snap_points_to_pointcloud(points_xyz: np.ndarray, cloud_xyz: np.ndarray) -> np.ndarray:
    """Project each predicted point to nearest point on point cloud surface."""
    snapped = np.empty_like(points_xyz, dtype=np.float32)
    for i in range(points_xyz.shape[0]):
        d2 = np.sum((cloud_xyz - points_xyz[i]) ** 2, axis=1)
        idx = int(np.argmin(d2))
        snapped[i] = cloud_xyz[idx]
    return snapped


def export_predictions(
    samples,
    stage1,
    stage2,
    device: torch.device,
    output_dir: Path,
    patch_radius: float,
    radius_mode: str,
    snap_surface: str,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    all_refined_err = []
    all_snapped_err = []

    for sample in tqdm(samples, desc='Stage1+Stage2 预测导出'):
        print(f"\n[RUN] sample={sample['project_name']} | stage=forward")
        coarse_xyz, refined_xyz = infer_one_sample(sample, stage1, stage2, device, patch_radius, radius_mode)
        print(f"[RUN] sample={sample['project_name']} | stage=export")
        gt_xyz = sample['label_original']

        snapped_xyz = None
        if snap_surface == 'pointcloud':
            snapped_xyz = snap_points_to_pointcloud(refined_xyz, sample['pc_original'])

        coarse_err = np.linalg.norm(coarse_xyz - gt_xyz, axis=1)
        refined_err = np.linalg.norm(refined_xyz - gt_xyz, axis=1)
        all_refined_err.append(float(np.mean(refined_err)))
        snapped_err = None
        if snapped_xyz is not None:
            snapped_err = np.linalg.norm(snapped_xyz - gt_xyz, axis=1)
            all_snapped_err.append(float(np.mean(snapped_err)))

        base = sample['project_name']
        np.savetxt(output_dir / f'{base}_coarse.xyz', coarse_xyz, fmt='%.6f', header='X Y Z', comments='')
        np.savetxt(output_dir / f'{base}_predicted.xyz', refined_xyz, fmt='%.6f', header='X Y Z', comments='')
        if snapped_xyz is not None:
            np.savetxt(output_dir / f'{base}_predicted_snapped.xyz', snapped_xyz, fmt='%.6f', header='X Y Z', comments='')
        np.savetxt(output_dir / f'{base}_ground_truth.xyz', gt_xyz, fmt='%.6f', header='X Y Z', comments='')

        with open(output_dir / f'{base}_meta.txt', 'w', encoding='utf-8') as f:
            f.write(f'project={base}\n')
            f.write(f'scale={sample["scale"]:.10f}\n')
            f.write(f'centroid_x={sample["centroid"][0]:.10f}\n')
            f.write(f'centroid_y={sample["centroid"][1]:.10f}\n')
            f.write(f'centroid_z={sample["centroid"][2]:.10f}\n')
            f.write(f'patch_radius_norm={patch_radius:.6f}\n')
            f.write(f'radius_mode={radius_mode}\n')
            f.write(f'snap_surface={snap_surface}\n')
            if radius_mode == 'adaptive':
                f.write('adaptive_radius_norm=' + ','.join([f'{float(r):.6f}' for r in ADAPTIVE_RADIUS]) + '\n')
            f.write('denorm_formula=pred_original=pred_norm*scale+centroid\n')
            f.write(f'coarse_mean_err_mm={float(np.mean(coarse_err)):.6f}\n')
            f.write(f'refined_mean_err_mm={float(np.mean(refined_err)):.6f}\n')
            if snapped_err is not None:
                f.write(f'snapped_mean_err_mm={float(np.mean(snapped_err)):.6f}\n')

        print(f"[OK] sample={sample['project_name']} | refined_mean_err_mm={float(np.mean(refined_err)):.4f}")

    with open(output_dir / 'prediction_report.txt', 'w', encoding='utf-8') as f:
        f.write('Stage1+Stage2 prediction finished\n')
        f.write(f'samples={len(samples)}\n')
        f.write(f'refined_mean_error_mm={np.mean(all_refined_err):.6f}\n')
        f.write(f'refined_std_error_mm={np.std(all_refined_err):.6f}\n')
        f.write(f'refined_min_error_mm={np.min(all_refined_err):.6f}\n')
        f.write(f'refined_max_error_mm={np.max(all_refined_err):.6f}\n')
        if len(all_snapped_err) > 0:
            f.write(f'snapped_mean_error_mm={np.mean(all_snapped_err):.6f}\n')
            f.write(f'snapped_std_error_mm={np.std(all_snapped_err):.6f}\n')
            f.write(f'snapped_min_error_mm={np.min(all_snapped_err):.6f}\n')
            f.write(f'snapped_max_error_mm={np.max(all_snapped_err):.6f}\n')


def check_single_sample_on_mesh(mesh_file: Path, predicted_xyz: Path, output_dir: Path):
    try:
        import trimesh
    except Exception as e:
        raise RuntimeError('需要 trimesh 才能检查贴面：pip install trimesh') from e

    mesh = trimesh.load(str(mesh_file))
    points = np.loadtxt(predicted_xyz, skiprows=1).astype(np.float32)
    if points.ndim == 1:
        points = points.reshape(1, 3)

    closest, dist, _ = trimesh.proximity.closest_point(mesh, points)
    summary = output_dir / f'{predicted_xyz.stem}_mesh_distance.txt'
    with open(summary, 'w', encoding='utf-8') as f:
        f.write(f'mesh={mesh_file}\n')
        f.write(f'predicted={predicted_xyz}\n')
        f.write(f'mean_distance={float(np.mean(dist)):.6f}\n')
        f.write(f'std_distance={float(np.std(dist)):.6f}\n')
        f.write(f'min_distance={float(np.min(dist)):.6f}\n')
        f.write(f'max_distance={float(np.max(dist)):.6f}\n')
        f.write('\nindex,distance\n')
        for i, d in enumerate(dist):
            f.write(f'{i},{float(d):.6f}\n')

    snapped_file = output_dir / f'{predicted_xyz.stem}_snapped.xyz'
    np.savetxt(snapped_file, closest, fmt='%.6f', header='X Y Z', comments='')
    return summary, snapped_file


def main():
    parser = argparse.ArgumentParser(description='单脚本 Stage1+Stage2 推理并导出原始坐标预测点')
    parser.add_argument(
        '--stage1-model',
        type=str,
        default=str(PROJECT_ROOT / 'models' / 'pointnet2_stage1_final.pth'),
        help='Stage1 模型路径',
    )
    parser.add_argument(
        '--stage2-model',
        type=str,
        default=str(PROJECT_ROOT / 'models' / 'pointnet2_stage2_refiner_best.pth'),
        help='Stage2 模型路径（默认就是你的 best）',
    )
    parser.add_argument('--pointcloud-root', type=str, default=str(PROJECT_ROOT / 'data' / 'pointcloud'))
    parser.add_argument('--output-dir', type=str, default=str(PROJECT_ROOT / 'results' / 'predicted_points_stage2'))
    parser.add_argument('--only-project', type=str, default='', help='只跑某一个项目名')
    parser.add_argument('--patch-radius', type=float, default=PATCH_RADIUS, help='Stage2 patch 半径（归一化空间）')
    parser.add_argument('--radius-mode', type=str, default='adaptive', choices=['adaptive', 'uniform'], help='adaptive=每个地标独立半径(与测试脚本一致)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子，确保可复现')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'], help='运行设备选择')
    parser.add_argument('--mesh-file', type=str, default='', help='可选：单样本网格路径，用于贴面距离检查')
    parser.add_argument('--snap-surface', type=str, default='none', choices=['none', 'pointcloud'], help='导出前是否贴面: none=原始预测; pointcloud=投影到最近点云表面点')
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == 'cpu':
        device = torch.device('cpu')
    elif args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('你指定了 --device cuda，但当前环境不可用 CUDA')
        device = torch.device('cuda')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}')
    print(f'Stage1: {args.stage1_model}')
    print(f'Stage2: {args.stage2_model}')
    print(f'Radius mode: {args.radius_mode}')
    print(f'Seed: {args.seed}')

    stage1, stage2 = load_models(Path(args.stage1_model), Path(args.stage2_model), device)
    samples = load_samples(Path(args.pointcloud_root), args.only_project, device)

    export_predictions(
        samples,
        stage1,
        stage2,
        device,
        Path(args.output_dir),
        patch_radius=float(args.patch_radius),
        radius_mode=args.radius_mode,
        snap_surface=args.snap_surface,
    )

    print('\n预测完成。')
    print(f'输出目录: {args.output_dir}')
    if args.snap_surface == 'pointcloud':
        print('每个样本输出: *_coarse.xyz, *_predicted.xyz, *_predicted_snapped.xyz, *_ground_truth.xyz, *_meta.txt')
    else:
        print('每个样本输出: *_coarse.xyz, *_predicted.xyz, *_ground_truth.xyz, *_meta.txt')

    if args.mesh_file:
        if len(samples) != 1:
            print('mesh 检查需要单样本。请加 --only-project <项目名>')
            return
        mesh_path = Path(args.mesh_file)
        if not mesh_path.exists():
            raise FileNotFoundError(f'网格文件不存在: {mesh_path}')

        predicted_xyz = Path(args.output_dir) / f"{samples[0]['project_name']}_predicted.xyz"
        summary, snapped = check_single_sample_on_mesh(mesh_path, predicted_xyz, Path(args.output_dir))
        print(f'mesh距离结果: {summary}')
        print(f'贴面点文件: {snapped}')


if __name__ == '__main__':
    main()
