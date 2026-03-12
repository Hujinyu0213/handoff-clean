param(
    [ValidateSet('train','eval')]
    [string]$Mode = 'train',

    [ValidateSet('pn2','pt')]
    [string]$Backbone = 'pt',

    [int]$Seed = 42,
    [double]$Sigma = 0.05,
    [int]$PatchPoints = 512,
    [int]$KFoldEpochs = 300,
    [int]$S2KFoldEpochs = 300,

    [string]$CondaEnv = 'pointnet_gpu',
    [string]$PythonExe = 'C:\Users\mkale\anaconda3\envs\pointnet_gpu\python.exe',

    [switch]$UseConda
)

$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$ScriptPath = 'scripts/training/train_heatmap_joint_unified_flip_v1_kfold.py'
$LogDir = 'results/training_logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$modeTag = if ($Mode -eq 'eval') { 'eval_only' } else { 'train' }
$logPath = Join-Path $LogDir ("joint_unified_flip_v1_kfold_{0}_seed{1}_sigma{2}_{3}.log" -f $modeTag, $Seed, $Sigma, $timestamp)

$argList = @(
    '-u',
    $ScriptPath,
    '--backbone', $Backbone,
    '--seed', $Seed,
    '--sigma', $Sigma,
    '--patch-points', $PatchPoints,
    '--kfold-epochs', $KFoldEpochs,
    '--s2-kfold-epochs', $S2KFoldEpochs
)

if ($Mode -eq 'eval') {
    $argList += '--eval-only'
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Unified launcher (KFold Stage1)" -ForegroundColor Cyan
Write-Host " Project : $ProjectRoot"
Write-Host " Script  : $ScriptPath"
Write-Host " Mode    : $Mode"
Write-Host " Seed    : $Seed"
Write-Host " Sigma   : $Sigma"
Write-Host " Backbone: $Backbone"
Write-Host " PatchPts: $PatchPoints"
Write-Host " S1KFold : $KFoldEpochs"
Write-Host " S2KFold : $S2KFoldEpochs"
Write-Host " Log     : $logPath"
Write-Host "============================================================" -ForegroundColor Cyan

if ((-not $UseConda) -and (Test-Path $PythonExe)) {
    Write-Host "[RUN] $PythonExe $($argList -join ' ')" -ForegroundColor Yellow
    & $PythonExe @argList *>&1 | Tee-Object -FilePath $logPath
    $exitCode = $LASTEXITCODE
} else {
    $condaExe = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($null -eq $condaExe) {
        throw "Python exe not found ($PythonExe) and conda.exe is not available in PATH."
    }
    Write-Host "[RUN] conda run -n $CondaEnv python $($argList -join ' ')" -ForegroundColor Yellow
    & conda.exe run -n $CondaEnv python @argList *>&1 | Tee-Object -FilePath $logPath
    $exitCode = $LASTEXITCODE
}

if ($exitCode -ne 0) {
    Write-Error "Training script failed with exit code: $exitCode. See log: $logPath"
    exit $exitCode
}

Write-Host "[OK] Finished successfully. Log saved to: $logPath" -ForegroundColor Green
