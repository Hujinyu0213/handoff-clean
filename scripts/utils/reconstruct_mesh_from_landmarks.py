"""
Reconstruct a mesh from landmark points (sparse) using alpha shape.
Requires: pip install open3d
"""
import os
import sys
import numpy as np
import random
import glob

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
PROJECTS_LIST_FILE = os.path.join(ROOT_DIR, "results", "valid_projects.txt")
LABELS_FILE = os.path.join(ROOT_DIR, "results", "labels.csv")

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d not installed. Install with: pip install open3d")
    sys.exit(1)

with open(PROJECTS_LIST_FILE, "r", encoding="utf-8") as f:
    projects = [ln.strip() for ln in f if ln.strip()]

if not projects:
    raise RuntimeError("No valid projects found")

name = random.choice(projects)
project_index = projects.index(name)

# Prefer per-scan landmark .npy if present
landmark_npy_candidates = glob.glob(os.path.join(EXPORT_ROOT, name, "*landmarks*.npy"))
landmark_csv_candidates = glob.glob(os.path.join(EXPORT_ROOT, name, "*landmarks*.csv"))

lm = None
source = None

if landmark_npy_candidates:
    source = landmark_npy_candidates[0]
    lm = np.load(source).astype(np.float32).reshape(-1, 3)
elif landmark_csv_candidates:
    source = landmark_csv_candidates[0]
    lm = np.loadtxt(source, delimiter=",", dtype=np.float32).reshape(-1, 3)
else:
    labels = np.loadtxt(LABELS_FILE, delimiter=",", dtype=np.float32)
    if labels.ndim == 1:
        labels = labels.reshape(1, -1)
    if project_index >= labels.shape[0]:
        raise RuntimeError(f"labels.csv has {labels.shape[0]} rows, but project index is {project_index}")
    lm = labels[project_index].reshape(-1, 3)
    source = LABELS_FILE

print(f"Project: {name}")
print(f"Landmark source: {source}")
print(f"Landmark count: {lm.shape[0]}")

# Create Open3D point cloud
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(lm)

# Estimate a reasonable alpha from point spacing
if len(lm) >= 4:
    distances = pcd.compute_nearest_neighbor_distance()
    avg_dist = float(np.mean(distances))
else:
    avg_dist = 1.0

alpha = max(avg_dist * 2.5, 1e-3)
print(f"Average NN distance: {avg_dist:.4f}")
print(f"Alpha used: {alpha:.4f}")

print("Reconstructing mesh using alpha shape (sparse points)...")
mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
mesh.compute_vertex_normals()

print(f"Mesh vertices: {len(mesh.vertices)}")
print(f"Mesh triangles: {len(mesh.triangles)}")

output_dir = os.path.join(ROOT_DIR, "results", "reconstructed_meshes")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, f"{name}_landmarks_alpha.ply")
o3d.io.write_triangle_mesh(output_path, mesh)
print(f"Mesh saved to: {output_path}")

# Visualize (optional)
print("\nAttempting to open 3D viewer...")
print("If viewer fails, open the .ply in MeshLab/CloudCompare.")
o3d.visualization.draw_geometries([mesh], window_name=f"Landmarks Mesh - {name}")
