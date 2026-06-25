# 3D Photograph Training

Code for 3D facial landmark prediction from point clouds and meshes.


## Repository Layout

```text
data/                         # ignored; local input data
models/                       # model definitions
pointnet2_ops_lib/            # PointNet++ CUDA/C++ extension source
scripts/
  data_processing/            # input conversion and inspection
  preprocessing/              # preprocessing helpers
  training/                   # maintained training entry points
  evaluation/                 # maintained evaluation scripts
  testing/                    # single-case inference helper
  utils/                      # shared utilities
  visualization/              # optional VTK / rendering helpers
results/                      # ignored; generated outputs
diffusion-net-repo            # git submodule used by DiffusionNet scripts
```

## Data Layout

Training scripts expect the data directory to be outside git:

```text
data/
  pointcloud/
    <sample_id>/
      pointcloud_full.npy
      ...
results/
  labels.csv
  valid_projects.txt
```

Large data files, model weights, logs, and generated results are intentionally
ignored by git.

## Environment

Install the normal scientific Python stack:

```powershell
pip install torch numpy pandas scikit-learn tqdm
```

For PointNet++ based models, build the local extension:

```powershell
cd pointnet2_ops_lib
pip install -e .
cd ..
```

For DiffusionNet models, initialize the submodule if needed:

```powershell
git submodule update --init --recursive
```

## Training Entry Points

The maintained scripts are:

```powershell
python scripts/training/train_heatmap_joint_unified_flip_v1.py
python scripts/training/train_heatmap_joint_unified_flip_v1_kfold.py
python scripts/training/train_heatmap_joint_hybrid_pt_patch_floor_v1_kfold.py
python scripts/training/train_heatmap_joint_hybrid_pt_patch_floor_c01_no_conditioning_kfold.py
python scripts/training/train_heatmap_joint_hybrid_pt_patch_floor_c02_conditioning_serial_kfold.py
python scripts/training/train_heatmap_joint_hybrid_pt_patch_floor_c03_no_patch_radius_kfold.py
python scripts/training/train_heatmap_joint_hybrid_diffnet_floor_v1_kfold.py
python scripts/training/main_script_diffusionnet_kfold.py
```

Internal dependencies kept for those scripts:

```text
scripts/training/train_heatmap_joint_flip_v3.py
scripts/training/train_heatmap_joint_flip_v5_cascade_soft_roi.py
```

Use `--help` on any training script to see available options.

## Evaluation And Inference

Common evaluation scripts are in `scripts/evaluation/`.

For a single STL inference workflow, start from:

```powershell
python scripts/testing/infer_feng_stl.py --help
```

## VTK Result Browser

Launch the Tk/VTK GUI for browsing training and test samples:

```powershell
python scripts/visualization/gui_vtk_training_result_browser.py
```

If running it from another directory, pass the repository root explicitly:

```powershell
python scripts/visualization/gui_vtk_training_result_browser.py --project-root .
```

Visualization helpers are in `scripts/visualization/`; they write generated
files under `results/`.
