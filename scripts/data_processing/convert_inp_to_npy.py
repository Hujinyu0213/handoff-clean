#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将新的 .inp 格式数据转换为 .npy 格式
Convert .inp format (Abaqus nodes) to .npy format for training
"""

import os
import sys
import numpy as np
import re
from tqdm import tqdm

# 添加项目根目录到路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)


def parse_inp_file(inp_path):
    """
    解析 .inp 文件，仅提取节点坐标（向后兼容接口）
    """
    points, _ = parse_inp_file_with_mesh(inp_path)
    return points


def parse_inp_file_with_mesh(inp_path):
    """
    解析 .inp 文件，同时提取节点坐标和三角面连接信息。

    Returns:
        points    : (N, 3) float32  — XYZ 坐标
        triangles : (T, 3) int32   — 0-indexed 三角面顶点索引
                    若文件无 *ELEMENT 段，返回空数组 shape=(0,3)
    """
    node_id_list = []   # 用于保留 node_id → array_index 映射
    points       = []   # (x, y, z) 按读入顺序
    raw_faces    = []   # (n1_id, n2_id, n3_id) 原始1-indexed

    in_node = in_elem = False
    with open(inp_path, 'r', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('**'):
                continue
            up = line.upper()
            if up.startswith('*NODE'):
                in_node = True; in_elem = False; continue
            if up.startswith('*ELEMENT'):
                in_elem = True; in_node = False; continue
            if line.startswith('*'):
                in_node = False; in_elem = False; continue
            if in_node:
                parts = line.split(',')
                if len(parts) >= 4:
                    try:
                        nid = int(parts[0].strip())
                        x   = float(parts[1].strip())
                        y   = float(parts[2].strip())
                        z   = float(parts[3].strip())
                        node_id_list.append(nid)
                        points.append([x, y, z])
                    except ValueError:
                        continue
            elif in_elem:
                parts = line.split(',')
                # 格式: elem_id, n1, n2, n3  (S3R 三节点三角形)
                if len(parts) >= 4:
                    try:
                        n1 = int(parts[1].strip())
                        n2 = int(parts[2].strip())
                        n3 = int(parts[3].strip())
                        raw_faces.append((n1, n2, n3))
                    except ValueError:
                        continue

    pts_arr = np.array(points, dtype=np.float32)   # (N, 3)

    if not raw_faces:
        return pts_arr, np.zeros((0, 3), dtype=np.int32)

    # 构建 node_id → array_index 映射
    id2idx = {nid: idx for idx, nid in enumerate(node_id_list)}
    faces = []
    for n1, n2, n3 in raw_faces:
        if n1 in id2idx and n2 in id2idx and n3 in id2idx:
            faces.append((id2idx[n1], id2idx[n2], id2idx[n3]))
    tri_arr = np.array(faces, dtype=np.int32)  # (T, 3)
    return pts_arr, tri_arr


def convert_dataset(input_root, output_root):
    """
    转换整个数据集
    
    Args:
        input_root: 输入目录 (包含 .inp 文件)
        output_root: 输出目录 (将保存 .npy 文件)
    """
    # 获取所有项目文件夹
    projects = sorted([d for d in os.listdir(input_root) 
                      if os.path.isdir(os.path.join(input_root, d))])
    
    print(f"找到 {len(projects)} 个样本")
    print(f"输入目录: {input_root}")
    print(f"输出目录: {output_root}")
    print()
    
    stats = {
        'total': len(projects),
        'success': 0,
        'failed': [],
        'pc_points': [],
        'lm_points': []
    }
    
    for project in tqdm(projects, desc="转换数据"):
        input_dir = os.path.join(input_root, project)
        output_dir = os.path.join(output_root, project)
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 转换点云
        pc_inp_path = os.path.join(input_dir, 'pointcloud.inp')
        pc_npy_path = os.path.join(output_dir, 'pointcloud_full.npy')
        
        # 转换地标点
        lm_inp_path = os.path.join(input_dir, 'pointcloud_n.inp')
        lm_npy_path = os.path.join(output_dir, 'nose_landmarks.npy')
        
        try:
            # 解析点云（含三角面网格）
            if os.path.exists(pc_inp_path):
                pc_points, triangles = parse_inp_file_with_mesh(pc_inp_path)
                np.save(pc_npy_path, pc_points)
                tri_npy_path = os.path.join(output_dir, 'triangles.npy')
                np.save(tri_npy_path, triangles)
                stats['pc_points'].append(len(pc_points))
            else:
                raise FileNotFoundError(f"缺少文件: {pc_inp_path}")
            
            # 解析地标点
            if os.path.exists(lm_inp_path):
                lm_points = parse_inp_file(lm_inp_path)
                np.save(lm_npy_path, lm_points)
                stats['lm_points'].append(len(lm_points))
            else:
                raise FileNotFoundError(f"缺少文件: {lm_inp_path}")
            
            stats['success'] += 1
            
        except Exception as e:
            stats['failed'].append((project, str(e)))
            print(f"\n错误 - {project}: {e}")
    
    # 打印统计信息
    print("\n" + "="*80)
    print("转换完成!")
    print("="*80)
    print(f"总样本数: {stats['total']}")
    print(f"成功: {stats['success']}")
    print(f"失败: {len(stats['failed'])}")
    
    if stats['failed']:
        print("\n失败的样本:")
        for project, error in stats['failed']:
            print(f"  - {project}: {error}")
    
    if stats['pc_points']:
        print(f"\n点云统计:")
        print(f"  平均点数: {np.mean(stats['pc_points']):.0f}")
        print(f"  点数范围: {np.min(stats['pc_points'])} ~ {np.max(stats['pc_points'])}")
    
    if stats['lm_points']:
        print(f"\n地标点统计:")
        print(f"  平均点数: {np.mean(stats['lm_points']):.1f}")
        print(f"  点数范围: {np.min(stats['lm_points'])} ~ {np.max(stats['lm_points'])}")
        
        # 检查地标点数量是否一致
        unique_counts = np.unique(stats['lm_points'])
        if len(unique_counts) == 1:
            print(f"  ✓ 所有样本的地标点数量一致: {unique_counts[0]}")
        else:
            print(f"  ⚠ 警告: 地标点数量不一致!")
            for count in unique_counts:
                n_samples = np.sum(np.array(stats['lm_points']) == count)
                print(f"    {count} 个地标点: {n_samples} 个样本")
    
    print("="*80)


def main():
    # 路径配置
    input_root = os.path.join(project_root, 'pointcloud')
    output_root = os.path.join(project_root, 'data', 'pointcloud')
    
    if not os.path.exists(input_root):
        print(f"错误: 输入目录不存在: {input_root}")
        return
    
    convert_dataset(input_root, output_root)
    
    print("\n数据已转换! 现在可以运行训练脚本了.")


if __name__ == '__main__':
    main()
