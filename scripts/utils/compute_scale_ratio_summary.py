import os
import numpy as np
import glob

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
PROJECTS_LIST_FILE = os.path.join(ROOT_DIR, "results", "valid_projects.txt")
LABELS_FILE = os.path.join(ROOT_DIR, "results", "labels.csv")

# Outlier filtering percentiles (per-axis)
LOW_Q = 1.0
HIGH_Q = 99.0

with open(PROJECTS_LIST_FILE, "r", encoding="utf-8") as f:
    projects = [ln.strip() for ln in f if ln.strip()]

if not projects:
    raise RuntimeError("No valid projects found in valid_projects.txt")

labels = np.loadtxt(LABELS_FILE, delimiter=",", dtype=np.float32)
if labels.ndim == 1:
    labels = labels.reshape(1, -1)

ratios = []
ratios_filtered = []
valid = 0

for idx, name in enumerate(projects):
    pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")
    if not os.path.exists(pc_path) or idx >= labels.shape[0]:
        continue

    pc = np.load(pc_path).astype(np.float32)
    if pc.shape[0] == 0:
        continue

    lm = labels[idx].reshape(-1, 3)

    # Point cloud bbox
    pc_min = pc.min(axis=0)
    pc_max = pc.max(axis=0)
    pc_size = pc_max - pc_min
    pc_width = pc_size[0]

    # Filter outliers and recompute
    pc_q_low = np.percentile(pc, LOW_Q, axis=0)
    pc_q_high = np.percentile(pc, HIGH_Q, axis=0)
    mask = np.all((pc >= pc_q_low) & (pc <= pc_q_high), axis=1)
    pc_f = pc[mask] if np.any(mask) else pc
    pc_f_min = pc_f.min(axis=0)
    pc_f_max = pc_f.max(axis=0)
    pc_f_size = pc_f_max - pc_f_min
    pc_f_width = pc_f_size[0]

    # Landmark bbox
    lm_min = lm.min(axis=0)
    lm_max = lm.max(axis=0)
    lm_size = lm_max - lm_min
    lm_width = lm_size[0]

    if lm_width <= 0 or pc_width <= 0 or pc_f_width <= 0:
        continue

    ratios.append(pc_width / lm_width)
    ratios_filtered.append(pc_f_width / lm_width)
    valid += 1

if not ratios:
    raise RuntimeError("No valid samples found to compute scale ratios")

ratios = np.array(ratios, dtype=np.float32)
ratios_filtered = np.array(ratios_filtered, dtype=np.float32)

print(f"Total samples: {len(projects)}")
print(f"Valid samples used: {valid}")
print(f"Outlier filter: {LOW_Q}-{HIGH_Q} percentile per axis")

print("\nScale ratio (point cloud width / landmark width):")
print(f"  Mean: {ratios.mean():.2f}")
print(f"  Median: {np.median(ratios):.2f}")
print(f"  P10: {np.percentile(ratios, 10):.2f}")
print(f"  P90: {np.percentile(ratios, 90):.2f}")
print(f"  Min: {ratios.min():.2f}")
print(f"  Max: {ratios.max():.2f}")

print("  Percentile bands (raw):")
for low in range(5, 50, 5):
    high = 100 - low
    p_low = np.percentile(ratios, low)
    p_high = np.percentile(ratios, high)
    print(f"    P{low:02d}-P{high:02d}: {p_low:.2f} - {p_high:.2f}")

print("\nScale ratio (filtered point cloud width / landmark width):")
print(f"  Mean: {ratios_filtered.mean():.2f}")
print(f"  Median: {np.median(ratios_filtered):.2f}")
print(f"  P10: {np.percentile(ratios_filtered, 10):.2f}")
print(f"  P90: {np.percentile(ratios_filtered, 90):.2f}")
print(f"  Min: {ratios_filtered.min():.2f}")
print(f"  Max: {ratios_filtered.max():.2f}")

print("  Percentile bands (filtered):")
for low in range(5, 50, 5):
    high = 100 - low
    p_low = np.percentile(ratios_filtered, low)
    p_high = np.percentile(ratios_filtered, high)
    print(f"    P{low:02d}-P{high:02d}: {p_low:.2f} - {p_high:.2f}")

print("\nSuggested scale factor to align point cloud to landmarks (inverse of median ratio):")
print(f"  Raw: {1.0 / np.median(ratios):.5f}")
print(f"  Filtered: {1.0 / np.median(ratios_filtered):.5f}")
