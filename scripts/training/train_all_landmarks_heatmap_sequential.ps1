# train_all_landmarks_heatmap_sequential.ps1
# ----------------------------------------------------
# Run Heatmap Soft-Argmax Stage-2 for all 9 landmarks
# Usage:
#   .\train_all_landmarks_heatmap_sequential.ps1
#   .\train_all_landmarks_heatmap_sequential.ps1 -StartFrom rhinion
#   .\train_all_landmarks_heatmap_sequential.ps1 -EvalOnly
# ----------------------------------------------------
param(
    [string]$Python    = "C:/Users/mkale/anaconda3/envs/pointnet_gpu/python.exe",
    [string]$StartFrom = "",
    [switch]$EvalOnly  = $false
)

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir   = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$Script    = Join-Path $ScriptDir "train_heatmap_single_landmark.py"
$LogDir    = Join-Path $RootDir "results\training_logs_heatmap"
$ResultDir = Join-Path $RootDir "results"

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

$Landmarks = @(
    "glabella",
    "nasion",
    "rhinion",
    "nasal_tip",
    "subnasale",
    "alare_r",
    "alare_l",
    "zygion_r",
    "zygion_l"
)

$StartIdx = 0
if ($StartFrom -ne "") {
    $i = [Array]::IndexOf($Landmarks, $StartFrom)
    if ($i -lt 0) {
        Write-Host "[WARNING] landmark '$StartFrom' not found, starting from beginning" -ForegroundColor Yellow
    } else {
        $StartIdx = $i
        Write-Host "[RESUME] Starting from landmark '$StartFrom' (index $i)" -ForegroundColor Cyan
    }
}

$Total    = $Landmarks.Count
$Done     = 0
$Results  = @()
$StartAll = Get-Date

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Heatmap Soft-Argmax Stage-2 -- 9 Landmarks Sequential Training" -ForegroundColor Cyan
if ($EvalOnly) { Write-Host "  MODE: Eval-Only (no retraining)" -ForegroundColor Yellow }
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""

for ($idx = $StartIdx; $idx -lt $Total; $idx++) {
    $LM      = $Landmarks[$idx]
    $LogFile = Join-Path $LogDir "${LM}_heatmap.log"
    $t0      = Get-Date

    Write-Host ""
    Write-Host "----------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host "  [$($idx+1)/$Total]  Landmark: $LM" -ForegroundColor Yellow
    Write-Host "  Start: $($t0.ToString('HH:mm:ss'))" -ForegroundColor Gray
    Write-Host "----------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host ""

    if ($EvalOnly) {
        & $Python -u $Script --landmark $LM --eval-only 2>&1 | Tee-Object -FilePath $LogFile
    } else {
        & $Python -u $Script --landmark $LM 2>&1 | Tee-Object -FilePath $LogFile
    }

    $ExitCode = $LASTEXITCODE
    $t1       = Get-Date
    $elapsed  = ($t1 - $t0).TotalMinutes

    $EvalFile    = Join-Path $ResultDir "${LM}_heatmap_eval.json"
    $refined_mm  = "N/A"
    $snapped_mm  = "N/A"
    $delta_str   = ""

    if (Test-Path $EvalFile) {
        try {
            $js = Get-Content $EvalFile -Raw | ConvertFrom-Json
            $refined_mm = "{0:F3}" -f $js.refined_mean_mm
            $snapped_mm = "{0:F3}" -f $js.snapped_nearest_mean_mm
            if ($null -ne $js.delta_refined_mm) {
                $dr = [double]$js.delta_refined_mm
                if ($dr -le 0) {
                    $delta_str = "(improved {0:F3}mm)" -f (-$dr)
                } else {
                    $delta_str = "(worse +{0:F3}mm)" -f $dr
                }
            }
        } catch {}
    }

    if ($ExitCode -eq 0) {
        $status = "OK"
        $col    = "Green"
    } else {
        $status = "FAILED(exit=$ExitCode)"
        $col    = "Red"
    }

    Write-Host ""
    Write-Host ("  [{0}] {1,-12} | {2:F1} min | soft-argmax={3}mm  snap={4}mm  {5}" -f `
        $status, $LM, $elapsed, $refined_mm, $snapped_mm, $delta_str) -ForegroundColor $col
    Write-Host ""

    $Results += [PSCustomObject]@{
        Landmark     = $LM
        Status       = $status
        Min          = [Math]::Round($elapsed, 1)
        SoftArgmax   = $refined_mm
        SnapNearest  = $snapped_mm
        Delta        = $delta_str
    }

    $Done++
}

$TotalMin = (((Get-Date) - $StartAll)).TotalMinutes
Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ("  Done! {0} landmarks, total {1:F1} min" -f $Done, $TotalMin) -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  --- Summary ---" -ForegroundColor Cyan
$Results | Format-Table -AutoSize | Out-String | Write-Host

$SummaryFile = Join-Path $ResultDir "all_landmarks_heatmap_summary.json"
@{
    run_date      = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    total_minutes = [Math]::Round($TotalMin, 2)
    landmarks     = $Results
} | ConvertTo-Json -Depth 5 | Out-File -FilePath $SummaryFile -Encoding utf8

Write-Host "  Summary saved: $SummaryFile" -ForegroundColor Green
Write-Host ""
