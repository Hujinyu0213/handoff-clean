import os
import numpy as np
import random
import glob

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
# PROJECTS_LIST_FILE = os.path.join(ROOT_DIR, "results", "valid_projects.txt")
# LABELS_FILE = os.path.join(ROOT_DIR, "results", "labels.csv")

# Get all project directories from data/real_pointcloud
projects = sorted([d for d in os.listdir(EXPORT_ROOT) if os.path.isdir(os.path.join(EXPORT_ROOT, d))])

if not projects:
    raise RuntimeError("No projects found in data/pointcloud")

name = random.choice(projects)
project_index = projects.index(name)
pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
if not os.path.exists(pc_path):
    raise FileNotFoundError(f"Missing pointcloud: {pc_path}")

pc = np.load(pc_path).astype(np.float32)
if pc.shape[0] == 0:
    raise RuntimeError(f"Empty point cloud for project: {name}")

# Remove extreme outliers by clipping to per-axis percentile range
lower_q = 10.0
upper_q = 90.0
pc_q_low = np.percentile(pc, lower_q, axis=0)
pc_q_high = np.percentile(pc, upper_q, axis=0)
mask = np.all((pc >= pc_q_low) & (pc <= pc_q_high), axis=1)
pc_filtered = pc[mask]
if pc_filtered.shape[0] == 0:
    pc_filtered = pc

# Majority range (e.g., 5th-95th percentile) for each axis
major_low_q = 5.0
major_high_q = 95.0
pc_major_low = np.percentile(pc, major_low_q, axis=0)
pc_major_high = np.percentile(pc, major_high_q, axis=0)
pc_major_range = pc_major_high - pc_major_low

# Load landmarks from nose_landmarks.npy
landmark_npy = os.path.join(EXPORT_ROOT, name, "nose_landmarks.npy")
if not os.path.exists(landmark_npy):
    raise FileNotFoundError(f"Missing landmark file: {landmark_npy}")

lm = np.load(landmark_npy).astype(np.float32)
if lm.ndim == 1:
    lm = lm.reshape(-1, 3)
if lm.shape[1] != 3:
    raise RuntimeError(f"Landmarks should have shape (N, 3), got {lm.shape}")

bb_min = pc.min(axis=0)
bb_max = pc.max(axis=0)
size = bb_max - bb_min
width = size[0]
height = size[1]
depth = size[2]
diagonal = np.linalg.norm(size)

bb_min_f = pc_filtered.min(axis=0)
bb_max_f = pc_filtered.max(axis=0)
size_f = bb_max_f - bb_min_f
width_f = size_f[0]
height_f = size_f[1]
depth_f = size_f[2]
diagonal_f = np.linalg.norm(size_f)

lm_min = lm.min(axis=0)
lm_max = lm.max(axis=0)
lm_size = lm_max - lm_min
lm_diag = np.linalg.norm(lm_size)

print(f"Project: {name}")
print(f"Point count: {pc.shape[0]}")
print(f"BBox min: {bb_min}")
print(f"BBox max: {bb_max}")
print(f"BBox size (width, height, depth): {size}")
print(f"Width (x): {width}")
print(f"Height (y): {height}")
print(f"Depth (z): {depth}")
print(f"Diagonal length: {diagonal}")

print(f"\nFiltered Point count: {pc_filtered.shape[0]} (percentile {lower_q}-{upper_q})")
print(f"Filtered BBox min: {bb_min_f}")
print(f"Filtered BBox max: {bb_max_f}")
print(f"Filtered BBox size (width, height, depth): {size_f}")
print(f"Filtered Width (x): {width_f}")
print(f"Filtered Height (y): {height_f}")
print(f"Filtered Depth (z): {depth_f}")
print(f"Filtered Diagonal length: {diagonal_f}")

print(f"\nMajority range ({major_low_q}-{major_high_q} percentile per axis):")
print(f"Majority min: {pc_major_low}")
print(f"Majority max: {pc_major_high}")
print(f"Majority size (width, height, depth): {pc_major_range}")

print("\nLandmarks (from nose_landmarks.npy):")
print(f"Landmark file: {os.path.basename(landmark_npy)}")
print(f"Landmark count: {lm.shape[0]}")
print(f"LM min: {lm_min}")
print(f"LM max: {lm_max}")
print(f"LM size (width, height, depth): {lm_size}")
print(f"LM diagonal length: {lm_diag}")

print(f"\nScale Ratio:")
print(f"PC diagonal / LM diagonal = {diagonal:.2f} / {lm_diag:.2f} = {diagonal/lm_diag:.2f}")
print(f"PC filtered diagonal / LM diagonal = {diagonal_f:.2f} / {lm_diag:.2f} = {diagonal_f/lm_diag:.2f}")
