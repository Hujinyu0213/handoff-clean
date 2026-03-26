# ═══════════════════════════════════════════════════════════════════════
#  DiffusionNet + Patch Hybrid — 5-fold inner CV + final train + eval
#  Mirrors the PT+Patch pipeline, with DiffusionNet as Stage1 backbone
# ═══════════════════════════════════════════════════════════════════════
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = "Stop"

Push-Location $PSScriptRoot

$SCRIPT = "scripts\training\train_heatmap_joint_hybrid_diffnet_floor_v1_kfold.py"

conda activate pointnet_gpu

# === Safer low-load settings to reduce CPU watchdog / BSOD risk ===
# Force single-threaded CPU math to avoid MKL/OpenMP stalls during training
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:KMP_AFFINITY = "disabled"
$env:KMP_BLOCKTIME = "0"

# === Full training config: full 5-fold inner CV + final retrain + eval ===
python $SCRIPT `
    --seed 42 `
    --sigma 0.04 `
    --batch-size 1 `
    --epochs-total 320 `
    --lr 2e-4 `
    --diffnet-c-width 64 `
    --diffnet-n-block 2 `
    --diffnet-global-dim 256 `
    --k-eig 32 `
    --input-features xyz `
    --diffnet-device cpu `
    --kfold-splits 5 `
    --val-every 5 `
    --log-every-epochs 1 `
    --mix-prob-start 0.7 `
    --mix-prob-end 0.2 `
    --radius-scale-start 1.2 `
    --radius-scale-end 1.0 `
    --jitter-start 0.08 `
    --jitter-end 0.05 `
    --w-coarse-start 1.0 `
    --w-coarse 0.5 `
    --w-stage2-start 0.5 `
    --w-stage2 1.0 `
    --w-refined-start 0.2 `
    --w-refined 0.5 `
    --cond-dim 128 `
    --cond-dropout 0.1

Write-Host ""
Write-Host "═══════════════════════════════"
Write-Host " Done.  Check results\ folder"
Write-Host "═══════════════════════════════"

Pop-Location
