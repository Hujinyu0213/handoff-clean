"""
Reconstruct 3D mesh from point cloud using surface reconstruction.
Requires: pip install open3d
"""
import os
import sys
import numpy as np
import random

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORT_ROOT = os.path.join(ROOT_DIR, "data", "pointcloud")
PROJECTS_LIST_FILE = os.path.join(ROOT_DIR, "results", "valid_projects.txt")

try:
    import open3d as o3d
except ImportError:
    print("ERROR: open3d not installed. Install with: pip install open3d")
    sys.exit(1)

# Load random project
with open(PROJECTS_LIST_FILE, "r", encoding="utf-8") as f:
    projects = [ln.strip() for ln in f if ln.strip()]

if not projects:
    raise RuntimeError("No valid projects found")

name = random.choice(projects)
pc_path = os.path.join(EXPORT_ROOT, name, "pointcloud_full.npy")

print(f"Loading project: {name}")
print(f"Point cloud path: {pc_path}")

# Load point cloud
pc = np.load(pc_path).astype(np.float32)
print(f"Point count: {pc.shape[0]}")

# Compute bounding box diagonal for scale-adaptive parameters
bbox_min = pc.min(axis=0)
bbox_max = pc.max(axis=0)
bbox_diagonal = np.linalg.norm(bbox_max - bbox_min)
print(f"Bounding box diagonal: {bbox_diagonal:.2f}")

# Create Open3D point cloud object
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pc)

# Estimate average point spacing
distances = pcd.compute_nearest_neighbor_distance()
avg_dist = np.mean(distances)
print(f"Average nearest neighbor distance: {avg_dist:.2f}")

# Use adaptive radius (5-10x average spacing)
normal_radius = avg_dist * 8
print(f"\nEstimating normals with radius: {normal_radius:.2f}")
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30)
)

# Orient normals consistently
pcd.orient_normals_consistent_tangent_plane(k=15)

print("\nReconstructing surface using Poisson reconstruction...")
mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd, depth=9
)

print(f"Mesh vertices: {len(mesh.vertices)}")
print(f"Mesh triangles: {len(mesh.triangles)}")

# Remove low density vertices (optional cleanup)
vertices_to_remove = densities < np.quantile(densities, 0.01)
mesh.remove_vertices_by_mask(vertices_to_remove)

print(f"After cleanup - vertices: {len(mesh.vertices)}, triangles: {len(mesh.triangles)}")

# Compute vertex normals for better visualization
mesh.compute_vertex_normals()

# Save mesh
output_dir = os.path.join(ROOT_DIR, "results", "reconstructed_meshes")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, f"{name}_reconstructed.ply")
o3d.io.write_triangle_mesh(output_path, mesh)
print(f"\nMesh saved to: {output_path}")

# Visualize
print("\nOpening 3D viewer...")
print("Controls:")
print("  - Mouse: Rotate view")
print("  - Scroll: Zoom")
print("  - Ctrl+Mouse: Pan")
print("  - Q: Quit viewer")

o3d.visualization.draw_geometries(
    [mesh],
    window_name=f"Reconstructed Mesh - {name}",
    width=1024,
    height=768,
)
