"""
Intra-annotator (test-retest) error analysis for annotator Hou.

Compares:
  • landmarks_hou     – session 1  (21 nodes per file; last 9 used)
  • landmarks_hou_re  – session 2  (21 nodes per file; last 9 used)

Node-to-landmark mapping (same as Hu):

  Index  Node   Landmark
  -----  ----   ----------------
    0     13    Glabella
    1     14    Nasion
    2     15    Rhinion
    3     16    Nasal Tip
    4     17    Subnasale
    5     18    Alare (R)
    6     19    Alare (L)
    7     20    Zygion (R)
    8     21    Zygion (L)
"""

import os
import re
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
NEW_HOU_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "new hou data",
)

DIR_S1 = os.path.join(NEW_HOU_DIR, "landmarks_hou")
DIR_S2 = os.path.join(NEW_HOU_DIR, "landmarks_hou_re")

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


# ── Parser ────────────────────────────────────────────────────────────────────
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
                    break
                parts = line.split(",")
                if len(parts) >= 4:
                    coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(coords, dtype=np.float64)


def discover_subjects(*folders):
    """Return sorted subject ids present in any folder (case-insensitive)."""
    subjects = set()
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            m = re.fullmatch(r"([fFmM]\d+)\.inp", name)
            if m:
                subjects.add(m.group(1).lower())
    return sorted(subjects, key=lambda s: (s[0].lower(), int(s[1:])))


# ── Load data ─────────────────────────────────────────────────────────────────
all_subjects = discover_subjects(DIR_S1, DIR_S2)

data_s1 = {}
data_s2 = {}

for subj in all_subjects:
    for data_dict, folder in [(data_s1, DIR_S1), (data_s2, DIR_S2)]:
        # try both lower and upper case filenames
        for fname in [f"{subj}.inp", f"{subj.upper()}.inp", f"{subj[0].upper()}{subj[1:]}.inp"]:
            path = os.path.join(folder, fname)
            if os.path.exists(path):
                pts = parse_inp(path)
                if len(pts) >= 21:
                    data_dict[subj] = pts
                else:
                    print(f"  WARNING: {path} has only {len(pts)} nodes (need ≥21)")
                break

valid_subjects = [s for s in all_subjects if s in data_s1 and s in data_s2]

print(f"Session 1 loaded : {len(data_s1)} subjects")
print(f"Session 2 loaded : {len(data_s2)} subjects")
print(f"Valid (both)     : {len(valid_subjects)} → {', '.join(valid_subjects)}")

# ── Compute intra-annotator errors ────────────────────────────────────────────
per_landmark_errors = {name: [] for name in LANDMARK_NAMES}
per_subject_errors  = {subj: [] for subj in valid_subjects}
all_errors = []

for subj in valid_subjects:
    pts_s1 = data_s1[subj][-9:]   # last 9 of 21 = nodes 13-21
    pts_s2 = data_s2[subj][-9:]

    for li, name in enumerate(LANDMARK_NAMES):
        dist = float(np.linalg.norm(pts_s1[li] - pts_s2[li]))
        per_landmark_errors[name].append(dist)
        per_subject_errors[subj].append(dist)
        all_errors.append(dist)


# ── Print results ─────────────────────────────────────────────────────────────
SEP = "=" * 65

print()
print(SEP)
print("  INTRA-ANNOTATOR (TEST-RETEST) ERROR ANALYSIS — Hou")
print(f"  Session 1 : landmarks_hou     (nodes 13-21, last 9 of 21)")
print(f"  Session 2 : landmarks_hou_re  (nodes 13-21, last 9 of 21)")
print(f"  Subjects  : {len(valid_subjects)}  ({', '.join(valid_subjects)})")
print(SEP)

# ── Per-landmark table ────────────────────────────────────────────────────────
print(f"\n── Per-Landmark Intra-Annotator Error ────────────────────────────\n")
print(f"  {'Landmark':<15}  {'Mean (mm)':>10}  {'Std (mm)':>9}  "
      f"{'Min (mm)':>9}  {'Max (mm)':>9}  {'N':>4}")
print("  " + "-" * 60)

for name in LANDMARK_NAMES:
    errs = per_landmark_errors[name]
    if errs:
        print(f"  {name:<15}  {np.mean(errs):>10.3f}  {np.std(errs):>9.3f}  "
              f"{np.min(errs):>9.3f}  {np.max(errs):>9.3f}  {len(errs):>4}")

print("  " + "-" * 60)
overall_mean = np.mean(all_errors)
overall_std  = np.std(all_errors)
print(f"  {'OVERALL':<15}  {overall_mean:>10.3f}  {overall_std:>9.3f}  "
      f"{'':>9}  {'':>9}  {len(all_errors):>4}")
print(f"\n  >> Mean Intra-Annotator Error (all 9 landmarks) = {overall_mean:.3f} mm")

# ── Per-subject table ─────────────────────────────────────────────────────────
print(f"\n── Per-Subject Mean Error (averaged over 9 landmarks) ────────────\n")
print(f"  {'Subject':<10}  {'Mean (mm)':>10}  {'Std (mm)':>9}  "
      f"{'Min (mm)':>9}  {'Max (mm)':>9}")
print("  " + "-" * 50)

for subj in valid_subjects:
    errs = per_subject_errors[subj]
    if errs:
        print(f"  {subj:<10}  {np.mean(errs):>10.3f}  {np.std(errs):>9.3f}  "
              f"{np.min(errs):>9.3f}  {np.max(errs):>9.3f}")

# ── Per-subject per-landmark detail ──────────────────────────────────────────
print(f"\n── Detailed Errors per Subject × Landmark (mm) ──────────────────\n")
col_w = 11
header = f"  {'Subject':<10}" + "".join(f"  {n[:col_w-2]:>{col_w-2}}" for n in LANDMARK_NAMES)
print(header)
print("  " + "-" * (10 + col_w * 9))

for subj in valid_subjects:
    pts_s1 = data_s1[subj][-9:]
    pts_s2 = data_s2[subj][-9:]
    dists = [np.linalg.norm(pts_s1[li] - pts_s2[li]) for li in range(9)]
    row = f"  {subj:<10}" + "".join(f"  {d:>{col_w-2}.3f}" for d in dists)
    print(row)

print("\n" + SEP + "\n")
