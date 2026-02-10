#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查新 .inp 数据的格式和规模
Inspect the new .inp format data before conversion
"""

import os
import sys
import numpy as np

# 添加项目根目录到路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

# 导入转换函数
from scripts.data_processing.convert_inp_to_npy import parse_inp_file


def inspect_sample(project_dir, project_name):
    """检查单个样本"""
    print(f"\n{'='*80}")
    print(f"样本: {project_name}")
    print(f"{'='*80}\n")
    
    # 点云文件
    pc_path = os.path.join(project_dir, 'pointcloud.inp')
    lm_path = os.path.join(project_dir, 'pointcloud_n.inp')
    
    if not os.path.exists(pc_path):
        print(f"错误: 点云文件不存在: {pc_path}")
        return
    
    if not os.path.exists(lm_path):
        print(f"错误: 地标文件不存在: {lm_path}")
        return
    
    # 解析数据
    print("解析点云...")
    pc_points = parse_inp_file(pc_path)
    print(f"  点云点数: {len(pc_points):,}")
    print(f"  点云形状: {pc_points.shape}")
    print(f"  X 范围: {pc_points[:, 0].min():.2f} ~ {pc_points[:, 0].max():.2f}")
    print(f"  Y 范围: {pc_points[:, 1].min():.2f} ~ {pc_points[:, 1].max():.2f}")
    print(f"  Z 范围: {pc_points[:, 2].min():.2f} ~ {pc_points[:, 2].max():.2f}")
    
    pc_bbox = np.array([
        pc_points[:, 0].max() - pc_points[:, 0].min(),
        pc_points[:, 1].max() - pc_points[:, 1].min(),
        pc_points[:, 2].max() - pc_points[:, 2].min()
    ])
    pc_width = np.linalg.norm(pc_bbox)
    print(f"  边界框对角线长度: {pc_width:.2f}")
    
    print("\n解析地标点...")
    lm_points = parse_inp_file(lm_path)
    print(f"  地标点数: {len(lm_points)}")
    print(f"  地标形状: {lm_points.shape}")
    print(f"  X 范围: {lm_points[:, 0].min():.2f} ~ {lm_points[:, 0].max():.2f}")
    print(f"  Y 范围: {lm_points[:, 1].min():.2f} ~ {lm_points[:, 1].max():.2f}")
    print(f"  Z 范围: {lm_points[:, 2].min():.2f} ~ {lm_points[:, 2].max():.2f}")
    
    lm_bbox = np.array([
        lm_points[:, 0].max() - lm_points[:, 0].min(),
        lm_points[:, 1].max() - lm_points[:, 1].min(),
        lm_points[:, 2].max() - lm_points[:, 2].min()
    ])
    lm_width = np.linalg.norm(lm_bbox)
    print(f"  边界框对角线长度: {lm_width:.2f}")
    
    # 尺度比较
    print(f"\n尺度分析:")
    scale_ratio = pc_width / lm_width
    print(f"  点云宽度 / 地标宽度 = {scale_ratio:.2f}")
    
    if scale_ratio > 10:
        print(f"  ⚠ 警告: 点云和地标的尺度差异很大!")
        print(f"  建议: 检查单位是否一致，或在训练前进行尺度归一化")
    elif 0.9 <= scale_ratio <= 1.1:
        print(f"  ✓ 点云和地标的尺度接近，可以直接使用")
    
    # 显示前几个地标点
    print(f"\n前5个地标点坐标:")
    for i in range(min(5, len(lm_points))):
        print(f"  {i+1}: [{lm_points[i, 0]:>10.2f}, {lm_points[i, 1]:>10.2f}, {lm_points[i, 2]:>10.2f}]")
    
    print(f"\n{'='*80}\n")
    
    return {
        'pc_count': len(pc_points),
        'lm_count': len(lm_points),
        'pc_width': pc_width,
        'lm_width': lm_width,
        'scale_ratio': scale_ratio
    }


def main():
    # 数据路径
    data_root = os.path.join(project_root, 'pointcloud')
    
    if not os.path.exists(data_root):
        print(f"错误: 数据目录不存在: {data_root}")
        return
    
    # 获取所有项目
    projects = sorted([d for d in os.listdir(data_root) 
                      if os.path.isdir(os.path.join(data_root, d))])
    
    print(f"找到 {len(projects)} 个样本")
    
    # 检查第一个样本
    if projects:
        first_project = projects[0]
        project_dir = os.path.join(data_root, first_project)
        stats = inspect_sample(project_dir, first_project)
        
        # 检查多几个样本
        print("\n快速扫描其他样本...")
        all_stats = [stats]
        
        for project in projects[1:min(5, len(projects))]:
            project_dir = os.path.join(data_root, project)
            try:
                s = inspect_sample(project_dir, project)
                all_stats.append(s)
            except Exception as e:
                print(f"错误 - {project}: {e}")
        
        # 汇总统计
        if len(all_stats) > 1:
            print(f"\n{'='*80}")
            print("数据集总体统计 (前{len(all_stats)}个样本)")
            print(f"{'='*80}")
            
            pc_counts = [s['pc_count'] for s in all_stats]
            lm_counts = [s['lm_count'] for s in all_stats]
            scale_ratios = [s['scale_ratio'] for s in all_stats]
            
            print(f"点云点数: {np.mean(pc_counts):.0f} ± {np.std(pc_counts):.0f}")
            print(f"地标点数: {np.mean(lm_counts):.1f} ± {np.std(lm_counts):.1f}")
            print(f"尺度比率: {np.mean(scale_ratios):.2f} ± {np.std(scale_ratios):.2f}")
            
            unique_lm_counts = np.unique(lm_counts)
            if len(unique_lm_counts) == 1:
                print(f"\n✓ 所有样本的地标点数一致: {unique_lm_counts[0]}")
            else:
                print(f"\n⚠ 地标点数不一致: {unique_lm_counts}")


if __name__ == '__main__':
    main()
