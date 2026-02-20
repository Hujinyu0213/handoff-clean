"""
Inter-annotator (human) error analysis for landmark data.

Reads .inp files from landmarks_seperate/{landmarks_hou, landmarks_hu, landmarks_ti},
computes pairwise Euclidean distances between annotators for each landmark and subject,
and reports mean inter-annotator error per landmark and overall.

Landmark mapping (nodes 13-21 = indices 12-20 = last 9 of 21):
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

import os
import re
import itertools
import numpy as np

# ── Configuration ────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "landmarks_seperate")

ANNOTATORS = {
    "Hou": os.path.join(BASE_DIR, "landmarks_hou"),
    "Hu":  os.path.join(BASE_DIR, "landmarks_hu"),
    "Ti":  os.path.join(BASE_DIR, "landmarks_ti"),
}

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

SUBJECTS = [f"m{i}" for i in range(1, 11)]   # m1 … m10


# ── Parser ───────────────────────────────────────────────────────────────────
def parse_inp(filepath):
    """Return (N, 3) numpy array of node coordinates from an Abaqus .inp file."""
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
                    break        # next keyword → end of node block
                parts = line.split(",")
                if len(parts) >= 4:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    coords.append([x, y, z])
    return np.array(coords, dtype=np.float64)


# ── Load all data ─────────────────────────────────────────────────────────────
#  data[annotator][subject] = (21, 3) array
data = {}
for ann, folder in ANNOTATORS.items():
    data[ann] = {}
    for subj in SUBJECTS:
        fpath = os.path.join(folder, f"{subj}.inp")
        if not os.path.exists(fpath):
            print(f"  WARNING: missing {fpath}")
            continue
        pts = parse_inp(fpath)
        if len(pts) != 21:
            print(f"  WARNING: {fpath} has {len(pts)} nodes (expected 21)")
        data[ann][subj] = pts


# ── Compute inter-annotator errors  ──────────────────────────────────────────
annotator_pairs = list(itertools.combinations(ANNOTATORS.keys(), 2))
n_landmarks_total = 21
n_anat = 9                        # last-9 anatomical landmarks

# per_landmark_errors[lm_name] = list of Euclidean distances across all
#   (subject, pair) combinations
per_landmark_errors = {name: [] for name in LANDMARK_NAMES}
all_anat_errors = []              # flat list for an overall number

# also collect full-21-node errors for a curiosity table
per_node_errors = {i: [] for i in range(n_landmarks_total)}

for subj in SUBJECTS:
    for ann_a, ann_b in annotator_pairs:
        if subj not in data[ann_a] or subj not in data[ann_b]:
            continue
        pts_a = data[ann_a][subj]   # (21, 3)
        pts_b = data[ann_b][subj]   # (21, 3)

        # Make sure shapes match
        n = min(len(pts_a), len(pts_b))
        for idx in range(n):
            dist = np.linalg.norm(pts_a[idx] - pts_b[idx])
            per_node_errors[idx].append(dist)

        # anatomical landmarks (last 9)
        anat_a = pts_a[-9:]   # (9, 3)
        anat_b = pts_b[-9:]   # (9, 3)
        for li, name in enumerate(LANDMARK_NAMES):
            dist = np.linalg.norm(anat_a[li] - anat_b[li])
            per_landmark_errors[name].append(dist)
            all_anat_errors.append(dist)


# ── Print results ─────────────────────────────────────────────────────────────
print("=" * 65)
print("  INTER-ANNOTATOR (HUMAN) ERROR ANALYSIS")
print(f"  Annotators : {', '.join(ANNOTATORS.keys())}")
print(f"  Subjects   : {len(SUBJECTS)}  ({', '.join(SUBJECTS)})")
print(f"  Pairs      : {', '.join(f'{a}-{b}' for a,b in annotator_pairs)}")
print("=" * 65)

print("\n── Anatomical Landmarks (last 9 nodes, nodes 13-21) ──────────────\n")
print(f"  {'Landmark':<15}  {'Mean (mm)':>10}  {'Std (mm)':>9}  {'Min (mm)':>9}  {'Max (mm)':>9}  {'N':>4}")
print("  " + "-" * 60)

landmark_means = []
for name in LANDMARK_NAMES:
    errs = per_landmark_errors[name]
    if errs:
        m, s, mn, mx = np.mean(errs), np.std(errs), np.min(errs), np.max(errs)
        landmark_means.append(m)
        print(f"  {name:<15}  {m:>10.3f}  {s:>9.3f}  {mn:>9.3f}  {mx:>9.3f}  {len(errs):>4}")

print("  " + "-" * 60)
overall_mean = np.mean(all_anat_errors)
overall_std  = np.std(all_anat_errors)
print(f"  {'OVERALL MEAN':<15}  {overall_mean:>10.3f}  {overall_std:>9.3f}  {'':>9}  {'':>9}  {len(all_anat_errors):>4}")
print(f"\n  >> Mean Human Error (all 9 landmarks) = {overall_mean:.3f} mm\n")


# ── Per-pair breakdown ────────────────────────────────────────────────────────
print("\n── Per-Annotator-Pair Breakdown ──────────────────────────────────\n")
print(f"  {'Pair':<10}  {'Mean (mm)':>10}  {'Std (mm)':>9}")
print("  " + "-" * 35)
for ann_a, ann_b in annotator_pairs:
    pair_errs = []
    for subj in SUBJECTS:
        if subj not in data[ann_a] or subj not in data[ann_b]:
            continue
        pts_a = data[ann_a][subj][-9:]
        pts_b = data[ann_b][subj][-9:]
        for li in range(9):
            pair_errs.append(np.linalg.norm(pts_a[li] - pts_b[li]))
    print(f"  {ann_a}-{ann_b:<7}  {np.mean(pair_errs):>10.3f}  {np.std(pair_errs):>9.3f}")


# ── Per-subject breakdown ─────────────────────────────────────────────────────
print("\n── Per-Subject Mean Error (averaged over 9 landmarks & all pairs) ─\n")
print(f"  {'Subject':<10}  {'Mean (mm)':>10}  {'Std (mm)':>9}")
print("  " + "-" * 35)
for subj in SUBJECTS:
    subj_errs = []
    for ann_a, ann_b in annotator_pairs:
        if subj not in data[ann_a] or subj not in data[ann_b]:
            continue
        pts_a = data[ann_a][subj][-9:]
        pts_b = data[ann_b][subj][-9:]
        for li in range(9):
            subj_errs.append(np.linalg.norm(pts_a[li] - pts_b[li]))
    if subj_errs:
        print(f"  {subj:<10}  {np.mean(subj_errs):>10.3f}  {np.std(subj_errs):>9.3f}")


# ── All-21-node table (optional insight) ─────────────────────────────────────
print("\n── All 21 Nodes: Mean Pairwise Error ──────────────────────────────\n")
print(f"  {'Node':>6}  {'Type':<12}  {'Mean (mm)':>10}  {'Std (mm)':>9}")
print("  " + "-" * 45)
for idx in range(21):
    errs = per_node_errors[idx]
    node_type = "anatomical" if idx >= 12 else "other"
    if errs:
        print(f"  {idx+1:>6}  {node_type:<12}  {np.mean(errs):>10.3f}  {np.std(errs):>9.3f}")


# ── Overall mean across ALL 21 nodes ─────────────────────────────
all_21_errors = [d for idx in range(21) for d in per_node_errors[idx]]
print(f"\n  >> Mean Human Error (all 21 nodes) = {np.mean(all_21_errors):.3f} mm  "
      f"(std = {np.std(all_21_errors):.3f} mm,  N = {len(all_21_errors)})\n")

print("\n" + "=" * 65)
