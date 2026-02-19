"""
预处理：为点云计算法向（kNN+PCA）
结果保存为 pointcloud_normals.npy，用于 surface-constrained 训练
"""
import os
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

# sklearn for KNN
try:
    from sklearn.neighbors import NearestNeighbors
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

DATA_ROOT = Path(ROOT_DIR) / "data" / "pointcloud"
K_NEIGHBORS = 20  # 用于法向估计的邻域大小


def estimate_normals_knn(points_np: np.ndarray, k: int = K_NEIGHBORS) -> np.ndarray:
    """
    使用 kNN + PCA 估计点云法向。
    
    Args:
        points_np: (N, 3) float32 点云
        k: 邻域大小
    Returns:
        normals: (N, 3) float32 法向向量，未归一化但接近单位长
    """
    if not HAS_SKLEARN:
        raise RuntimeError("需要 sklearn，请 pip install scikit-learn")
    
    n_points = points_np.shape[0]
    normals = np.zeros((n_points, 3), dtype=np.float32)
    
    nbrs = NearestNeighbors(n_neighbors=k).fit(points_np)
    distances, indices = nbrs.kneighbors(points_np)
    
    for i in range(n_points):
        neighbors = points_np[indices[i]]  # (k, 3)
        
        # 中心化
        centered = neighbors - neighbors.mean(axis=0)
        
        # SVD
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        
        # 最小奇异值对应的向量是法向
        normal = Vt[-1, :]
        normals[i] = normal.astype(np.float32)
    
    return normals


def compute_normals_for_dataset(data_root: Path, k: int = K_NEIGHBORS):
    """遍历所有样本，计算并保存法向"""
    project_names = sorted([d.name for d in data_root.iterdir() if d.is_dir()])
    
    for name in tqdm(project_names, desc="计算点云法向"):
        pc_path = data_root / name / "pointcloud_full.npy"
        normals_path = data_root / name / "pointcloud_normals.npy"
        
        if not pc_path.exists():
            continue
        
        if normals_path.exists():
            print(f"  {name}: 法向已存在，跳过")
            continue
        
        try:
            pc = np.load(pc_path).astype(np.float32)
            if pc.shape[0] == 0:
                continue
            
            normals = estimate_normals_knn(pc, k=k)
            np.save(str(normals_path), normals)
            print(f"  {name}: 计算完成 {pc.shape[0]} 点")
        except Exception as e:
            print(f"  {name}: 错误 {e}")


if __name__ == "__main__":
    print(f"数据根目录: {DATA_ROOT}")
    print(f"邻域大小 k={K_NEIGHBORS}")
    
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"数据目录不存在: {DATA_ROOT}")
    
    compute_normals_for_dataset(DATA_ROOT, k=K_NEIGHBORS)
    print("完成！")
