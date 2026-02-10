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
    解析 .inp 文件，提取节点坐标
    
    Args:
        inp_path: .inp 文件路径
        
    Returns:
        points: numpy array of shape (N, 3) containing XYZ coordinates
    """
    points = []
    
    with open(inp_path, 'r') as f:
        in_node_section = False
        
        for line in f:
            line = line.strip()
            
            # 检测 *NODE 节开始
            if line.startswith('*NODE'):
                in_node_section = True
                continue
            
            # 检测节结束（下一个 * 开头的命令）
            if in_node_section and line.startswith('*'):
                break
            
            # 解析节点坐标
            if in_node_section and line and not line.startswith('**'):
                # 格式: node_id, x, y, z
                # 例: 1, -3.378970000e+01, -1.175380000e+02, -4.689600000e+01
                parts = line.split(',')
                if len(parts) >= 4:
                    try:
                        # 跳过节点ID，只取 x, y, z
                        x = float(parts[1].strip())
                        y = float(parts[2].strip())
                        z = float(parts[3].strip())
                        points.append([x, y, z])
                    except ValueError:
                        continue
    
    return np.array(points, dtype=np.float32)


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
            # 解析点云
            if os.path.exists(pc_inp_path):
                pc_points = parse_inp_file(pc_inp_path)
                np.save(pc_npy_path, pc_points)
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
    output_root = os.path.join(project_root, 'data', 'real_pointcloud')
    
    if not os.path.exists(input_root):
        print(f"错误: 输入目录不存在: {input_root}")
        return
    
    convert_dataset(input_root, output_root)
    
    print("\n数据已转换! 现在可以运行训练脚本了.")


if __name__ == '__main__':
    main()
