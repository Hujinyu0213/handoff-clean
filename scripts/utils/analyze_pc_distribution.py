#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析单个点云的坐标分布
Shows what percentage of points lie within various percentile ranges
"""

import os
import sys
import numpy as np
import open3d as o3d

# 添加项目根目录到路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

def analyze_pointcloud_distribution(pc_path, sample_name):
    """
    分析点云坐标分布
    
    Args:
        pc_path: 点云文件路径
        sample_name: 样本名称
    """
    print(f"\n{'='*80}")
    print(f"点云分布分析: {sample_name}")
    print(f"文件: {pc_path}")
    print(f"{'='*80}\n")
    
    # 加载点云
    if pc_path.endswith('.npy'):
        points = np.load(pc_path)
    else:
        pcd = o3d.io.read_point_cloud(pc_path)
        points = np.asarray(pcd.points)
    
    print(f"点云总点数: {len(points):,}")
    print(f"点云形状: {points.shape}")
    print()
    
    # 分析每个坐标轴
    for axis_idx, axis_name in enumerate(['X', 'Y', 'Z']):
        coords = points[:, axis_idx]
        
        print(f"\n--- {axis_name} 轴分布 ---")
        print(f"最小值: {coords.min():.2f}")
        print(f"最大值: {coords.max():.2f}")
        print(f"范围: {coords.max() - coords.min():.2f}")
        print(f"均值: {coords.mean():.2f}")
        print(f"中位数: {np.median(coords):.2f}")
        print(f"标准差: {coords.std():.2f}")
        print()
        
        # 计算百分位数范围
        print(f"百分位数范围 ({axis_name}轴):")
        print(f"{'覆盖率':<10} {'下界百分位':<12} {'上界百分位':<12} {'下界值':<12} {'上界值':<12} {'范围宽度':<12}")
        print("-" * 80)
        
        percentages = [99, 95, 90, 80, 70, 60, 50, 40, 30, 20]
        
        for pct in percentages:
            lower_pct = (100 - pct) / 2
            upper_pct = 100 - lower_pct
            
            lower_val = np.percentile(coords, lower_pct)
            upper_val = np.percentile(coords, upper_pct)
            range_width = upper_val - lower_val
            
            print(f"{pct}%{'':<7} "
                  f"P{lower_pct:05.2f}{'':<6} "
                  f"P{upper_pct:05.2f}{'':<6} "
                  f"{lower_val:>10.2f}{'':<2} "
                  f"{upper_val:>10.2f}{'':<2} "
                  f"{range_width:>10.2f}")
    
    # 整体3D分布
    print(f"\n\n--- 整体3D分布 ---")
    
    # 计算到质心的距离
    centroid = points.mean(axis=0)
    distances = np.linalg.norm(points - centroid, axis=1)
    
    print(f"质心: [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]")
    print(f"\n到质心距离的分布:")
    print(f"最小距离: {distances.min():.2f}")
    print(f"最大距离: {distances.max():.2f}")
    print(f"平均距离: {distances.mean():.2f}")
    print(f"中位距离: {np.median(distances):.2f}")
    print()
    
    print(f"{'覆盖率':<10} {'距离范围':<30}")
    print("-" * 40)
    
    for pct in percentages:
        lower_pct = (100 - pct) / 2
        upper_pct = 100 - lower_pct
        
        lower_dist = np.percentile(distances, lower_pct)
        upper_dist = np.percentile(distances, upper_pct)
        
        print(f"{pct}%{'':<7} {lower_dist:>8.2f} ~ {upper_dist:>8.2f}  (宽度: {upper_dist - lower_dist:.2f})")
    
    print(f"\n{'='*80}\n")


def main():
    # 数据路径
    data_root = os.path.join(project_root, 'data', 'pointcloud')
    
    # 获取第一个样本
    projects = sorted([d for d in os.listdir(data_root) 
                      if os.path.isdir(os.path.join(data_root, d))])
    
    if not projects:
        print("未找到点云数据!")
        return
    
    first_project = projects[0]
    pc_path = os.path.join(data_root, first_project, 'pointcloud_full.npy')
    
    if not os.path.exists(pc_path):
        print(f"点云文件不存在: {pc_path}")
        return
    
    analyze_pointcloud_distribution(pc_path, first_project)


if __name__ == '__main__':
    main()
