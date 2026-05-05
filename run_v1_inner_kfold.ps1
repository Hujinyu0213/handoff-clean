param(
    [int]$InnerFold = 0,     # 0 = train all 5; 1-5 = single fold
    [int]$Seed = 42,
    [double]$Sigma = 0.05,
    [int]$PatchPoints = 512,
    [int]$KFoldEpochs = 300,
    [int]$S2KFoldEpochs = 300,
    [int]$InnerSplits = 5,
    [string]$PythonExe = 'C:\Users\mkale\anaconda3\envs\pointnet_gpu\python.exe'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$ScriptPath = 'scripts/training/train_v1_inner_fold.py'
$LogDir = 'results/training_logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1'

function Run-Fold($fold) {
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logPath = Join-Path $LogDir ("v1_inner_kfold_fold{0}_seed{1}_sigma{2}_{3}.log" -f $fold, $Seed, $Sigma, $timestamp)

    $argList = @(
        '-u', $ScriptPath,
        '--backbone', 'pt',
        '--inner-fold', $fold,
        '--inner-splits', $InnerSplits,
        '--seed', $Seed,
        '--sigma', $Sigma,
        '--patch-points', $PatchPoints,
        '--kfold-epochs', $KFoldEpochs,
        '--s2-kfold-epochs', $S2KFoldEpochs
    )

    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " V1 Inner K-Fold Training" -ForegroundColor Cyan
    Write-Host " Inner fold : $fold / $InnerSplits"
    Write-Host " Seed       : $Seed"
    Write-Host " Sigma      : $Sigma"
    Write-Host " Log        : $logPath"
    Write-Host "============================================================" -ForegroundColor Cyan

    & $PythonExe @argList *>&1 | Tee-Object -FilePath $logPath
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Fold $fold failed (exit $LASTEXITCODE). See $logPath"
    } else {
        Write-Host "[OK] Fold $fold done. Model: models/joint_unified_v1_inner${fold}_seed${Seed}_sigma${Sigma}.pth" -ForegroundColor Green
    }
}

if ($InnerFold -eq 0) {
    # Train all 5 folds sequentially
    for ($f = 1; $f -le $InnerSplits; $f++) {
        Run-Fold $f
    }
    Write-Host "`n[DONE] All $InnerSplits inner folds trained." -ForegroundColor Green
    Write-Host "Run eval_v1_inner_ensemble.py to compute ensemble results." -ForegroundColor Yellow
} else {
    Run-Fold $InnerFold
}
