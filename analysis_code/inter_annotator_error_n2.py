"""
Inter-annotator error analysis for samples with a second nose annotation (n2).

Reads pointcloud_n.inp  (first annotation)  and
      pointcloudn2.inp  (second annotation)
from data/pointcloud_NE_dup/<sample>/

Reports per-landmark and overall Euclidean error (mm) between the two annotations.

Landmark mapping (last 9 of 21 nodes, indices 12-20):
  0 -> Glabella
  1 -> Nasion
  2 -> Rhinion
  3 -> Nasal Tip
  4 -> Subnasale
  5 -> Alare (R)
  6 -> Alare (L)
  7 -> Zygion (R)
  8 -> Zygion (L)
"""

from __future__ import annotations
import os
import numpy as np
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "pointcloud_NE_dup"

LANDMARK_NAMES = [
    "Glabella",
    "Nasion",
    "Rhinion",
    "Nasal Tip",
    "Subnasale",
    "Alare (R)",
    "Alare (L)",
    "Zygion (R)",
    "Zygion (L)",
]
N_LANDMARKS = len(LANDMARK_NAMES)  # 9
NOSE_LM_OFFSET = 12               # nodes 13-21 = indices 12-20


# ── Parser ────────────────────────────────────────────────────────────────────
def parse_inp(filepath: Path) -> np.ndarray:
    """Return (N, 3) float64 array of node coordinates from an Abaqus .inp file."""
    coords = []
    in_node_block = False
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line.upper().startswith("*NODE"):
                in_node_block = True
                continue
            if in_node_block:
                if line.startswith("*"):
                    break
                parts = line.split(",")
                if len(parts) >= 4:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    coords.append([x, y, z])
    return np.array(coords, dtype=np.float64)


# ── Find samples with n2 ──────────────────────────────────────────────────────
samples_with_n2: list[str] = []
for d in sorted(DATA_DIR.iterdir()):
    if d.is_dir() and (d / "pointcloudn2.inp").exists():
        samples_with_n2.append(d.name)

print(f"Samples with double annotation (n2): {len(samples_with_n2)}\n")
print("Sample list:")
for s in samples_with_n2:
    print(f"  {s}")
print()

# ── Compute errors ────────────────────────────────────────────────────────────
# errors[sample][lm_idx] = Euclidean distance (mm)
errors: dict[str, np.ndarray] = {}
skipped: list[str] = []

for sample in samples_with_n2:
    f1 = DATA_DIR / sample / "pointcloud_n.inp"
    f2 = DATA_DIR / sample / "pointcloudn2.inp"
    if not f1.exists() or not f2.exists():
        skipped.append(sample)
        continue
    pts1 = parse_inp(f1)
    pts2 = parse_inp(f2)
    if pts1.shape[0] < NOSE_LM_OFFSET + N_LANDMARKS or pts2.shape[0] < NOSE_LM_OFFSET + N_LANDMARKS:
        print(f"  WARNING: {sample} has fewer than {NOSE_LM_OFFSET + N_LANDMARKS} nodes "
              f"(ann1={pts1.shape[0]}, ann2={pts2.shape[0]}) — skipping")
        skipped.append(sample)
        continue
    nose1 = pts1[NOSE_LM_OFFSET: NOSE_LM_OFFSET + N_LANDMARKS]  # (9, 3)
    nose2 = pts2[NOSE_LM_OFFSET: NOSE_LM_OFFSET + N_LANDMARKS]  # (9, 3)
    dists = np.linalg.norm(nose1 - nose2, axis=1)                 # (9,)
    errors[sample] = dists

if skipped:
    print(f"Skipped (missing/incomplete): {skipped}\n")

# ── Per-sample table ──────────────────────────────────────────────────────────
col_width = max(len(s) for s in errors) + 2
lm_col = 12

header = f"{'Sample':<{col_width}}" + "".join(f"{n:>{lm_col}}" for n in LANDMARK_NAMES) + f"{'Mean':>{lm_col}}"
print("=" * len(header))
print("Per-sample inter-annotation error (mm)")
print("=" * len(header))
print(header)
print("-" * len(header))

all_errors_mat = np.zeros((len(errors), N_LANDMARKS), dtype=np.float64)
for row_idx, (sample, dists) in enumerate(sorted(errors.items())):
    mean_err = float(np.mean(dists))
    row = f"{sample:<{col_width}}" + "".join(f"{d:>{lm_col}.3f}" for d in dists) + f"{mean_err:>{lm_col}.3f}"
    print(row)
    all_errors_mat[row_idx] = dists

print("-" * len(header))

# ── Per-landmark summary ──────────────────────────────────────────────────────
mean_per_lm = all_errors_mat.mean(axis=0)
std_per_lm  = all_errors_mat.std(axis=0)
max_per_lm  = all_errors_mat.max(axis=0)
overall_mean = float(all_errors_mat.mean())

print(f"{'Mean':<{col_width}}" + "".join(f"{v:>{lm_col}.3f}" for v in mean_per_lm) + f"{overall_mean:>{lm_col}.3f}")
print(f"{'Std':<{col_width}}" + "".join(f"{v:>{lm_col}.3f}" for v in std_per_lm) + f"{float(all_errors_mat.std()):>{lm_col}.3f}")
print(f"{'Max':<{col_width}}" + "".join(f"{v:>{lm_col}.3f}" for v in max_per_lm) + f"{float(all_errors_mat.max()):>{lm_col}.3f}")
print("=" * len(header))

# ── Ranked worst samples ──────────────────────────────────────────────────────
sorted_samples = sorted(errors.items(), key=lambda kv: float(np.mean(kv[1])), reverse=True)
print("\nSamples ranked by mean error (worst first):")
for rank, (sample, dists) in enumerate(sorted_samples, start=1):
    worst_lm = LANDMARK_NAMES[int(np.argmax(dists))]
    print(f"  {rank:>3}. {sample:<{col_width - 5}} mean={np.mean(dists):.3f} mm  worst_lm={worst_lm} ({np.max(dists):.3f} mm)")

print(f"\nOverall mean inter-annotation error across all {len(errors)} samples: {overall_mean:.3f} mm")
