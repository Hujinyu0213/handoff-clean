"""
Intra-annotator (test–retest) error analysis for annotator Hu.

Compares:
  • landmarks_hu     – original annotations  (21 nodes per file; last 9 used)
  • landmarks_hu_re  – re-annotations        (9 nodes per file; all 9 used)

The last 9 nodes of landmarks_hu (nodes 13-21) correspond to the anatomical
landmarks that were re-annotated in landmarks_hu_re in the same order:

  Index  Node (hu)   Landmark
  -----  ---------   ----------------
    0       13        Glabella
    1       14        Nasion
    2       15        Rhinion
    3       16        Nasal Tip
    4       17        Subnasale
    5       18        Alare (R)
    6       19        Alare (L)
    7       20        Zygion (R)
    8       21        Zygion (L)
"""

import os
import re
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "landmarks_seperate",
)

DIR_HU    = os.path.join(BASE_DIR, "landmarks_hu")
DIR_HU_RE = os.path.join(BASE_DIR, "landmarks_hu_re")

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

def discover_subjects(*folders):
    """Return sorted subject ids like ['m1', 'm2', ...] present in any folder."""
    subject_set = set()
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            m = re.fullmatch(r"(m\d+)\.inp", name, flags=re.IGNORECASE)
            if m:
                subject_set.add(m.group(1).lower())
    return sorted(subject_set, key=lambda s: int(s[1:]))


SUBJECTS = discover_subjects(DIR_HU, DIR_HU_RE)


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
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    coords.append([x, y, z])
    return np.array(coords, dtype=np.float64)


# ── Load data ─────────────────────────────────────────────────────────────────
data_hu    = {}   # subject -> (21, 3) — original
data_hu_re = {}   # subject -> ( 9, 3) — re-annotation

for subj in SUBJECTS:
    path_hu    = os.path.join(DIR_HU,    f"{subj}.inp")
    path_hu_re = os.path.join(DIR_HU_RE, f"{subj}.inp")

    if not os.path.exists(path_hu):
        print(f"  WARNING: missing {path_hu}")
    else:
        pts = parse_inp(path_hu)
        if len(pts) < 9:
            print(f"  WARNING: {path_hu} has only {len(pts)} nodes (need ≥9)")
        else:
            data_hu[subj] = pts

    if not os.path.exists(path_hu_re):
        print(f"  WARNING: missing {path_hu_re}")
    else:
        pts = parse_inp(path_hu_re)
        if len(pts) != 9:
            print(f"  WARNING: {path_hu_re} has {len(pts)} nodes (expected 9)")
        else:
            data_hu_re[subj] = pts

# subjects present in both sets, in numeric order
valid_subjects = [
    subj for subj in SUBJECTS if subj in data_hu and subj in data_hu_re
]


# ── Compute intra-annotator errors ────────────────────────────────────────────
per_landmark_errors = {name: [] for name in LANDMARK_NAMES}
per_subject_errors  = {subj: [] for subj in valid_subjects}
all_errors = []

for subj in valid_subjects:
    pts_hu    = data_hu[subj][-9:]      # last 9 nodes of original  → (9, 3)
    pts_hu_re = data_hu_re[subj]        # all 9 nodes of re-annotation → (9, 3)

    for li, name in enumerate(LANDMARK_NAMES):
        dist = float(np.linalg.norm(pts_hu[li] - pts_hu_re[li]))
        per_landmark_errors[name].append(dist)
        per_subject_errors[subj].append(dist)
        all_errors.append(dist)


# ── Print results ─────────────────────────────────────────────────────────────
SEP = "=" * 65

print(SEP)
print("  INTRA-ANNOTATOR (TEST-RETEST) ERROR ANALYSIS — Hu")
print(f"  Session 1 : landmarks_hu     (nodes 13-21, last 9 of 21)")
print(f"  Session 2 : landmarks_hu_re  (all 9 nodes)")
print(f"  Available : {len(SUBJECTS)}  ({', '.join(SUBJECTS)})")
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
        m  = np.mean(errs)
        s  = np.std(errs)
        mn = np.min(errs)
        mx = np.max(errs)
        print(f"  {name:<15}  {m:>10.3f}  {s:>9.3f}  {mn:>9.3f}  {mx:>9.3f}  {len(errs):>4}")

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
print("  " + "-" * (10 + (col_w) * 9))

for subj in valid_subjects:
    pts_hu    = data_hu[subj][-9:]
    pts_hu_re = data_hu_re[subj]
    dists = [np.linalg.norm(pts_hu[li] - pts_hu_re[li]) for li in range(9)]
    row = f"  {subj:<10}" + "".join(f"  {d:>{col_w-2}.3f}" for d in dists)
    print(row)

print("\n" + SEP + "\n")
