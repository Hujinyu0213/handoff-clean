# GUI: Training Result VTK Browser

Launch:

```bash
python scripts/visualization/gui_vtk_training_result_browser.py
```

Requirements:

- `numpy`
- `vtk`

If VTK is missing:

```bash
pip install vtk
```

What it does:

- Left sidebar lists `Test Set` and `Train Set` samples.
- Split is reproduced with the same 80/20 seed rule used in your k-fold training script.
- Select a sample, then:
  - `Export VTK (.vtp)` writes to `results/vtk_models/<train|test>/<sample>.vtp`
  - `Render in GUI` draws the sample inside an embedded VTK panel in the same window.
  - `Predict Selected (Stage1+2)` runs single-sample inference with the two `flip_v3` model paths and auto-refreshes the embedded view.
- Layer toggles let you show/hide `coarse`, `pred`, `snapped`, `gt` landmarks.

Model fields:

- `Stage1 .pth` and `Stage2 .pth` are editable in GUI so you can choose exact checkpoint files.
- Default values are set to your requested `flip_v3` checkpoints:
  - `models/joint_stage1_seed42_sigma0.05.pth`
  - `models/joint_heatmap_s2_seed42_sigma0.05.pth`

Data sources:

- Point cloud and mesh: `data/pointcloud/<sample>/pointcloud_full.npy` and optional `triangles.npy`
- Landmark xyz overlays (auto-detected, first available):
  - `results/predicted_points_9landmarks/<sample>/*.xyz`
  - `results/predicted_points_stage2/<sample>_*.xyz`
  - `results/predicted_points_all_landmarks_heatmap/<sample>_*.xyz`

## Embedded VTK notes

The viewer is embedded in Tkinter via `vtkTkRenderWindowInteractor`. This avoids opening a second window and keeps interaction in one GUI.
If `vtkRenderingTk-*.dll` is missing/blocked on your system, the GUI automatically falls back to popup VTK rendering.

## About v5 cascade soft-ROI models

- `scripts/training/train_heatmap_joint_flip_v5_cascade_soft_roi.py` **does output models**:
  - `models/cascaded_v5_seed<seed>_ep<epochs>_inner<k>.pth`
- It also writes evaluation JSON files (for metrics/outliers), e.g.:
  - `results/cascaded_v5_eval_seed<seed>_ep<epochs>_inner<k>.json`
  - `results/cascaded_v5_holdout_innerkfold_summary_seed<seed>.json`
- Current GUI prediction button is wired to `flip_v3` two-checkpoint inference/export path for per-sample XYZ visualisation.
- For `cascaded_v5` models, GUI can display them once XYZ files are exported into one of supported landmark output directories.

## Debugging tips

1. In GUI, enable `Debug` checkbox, then click `Render in GUI`.
2. Or run preview mode directly from terminal:

```bash
python scripts/visualization/gui_vtk_training_result_browser.py --preview-sample <SAMPLE_NAME> --project-root . --debug
```

3. If it fails, terminal will print traceback (e.g., missing `vtk`, bad `.npy` shape, missing sample files).
4. In GUI mode, render/predict failures are shown in a popup and appended to the log panel.
