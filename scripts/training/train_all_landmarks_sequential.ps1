param(
    [string]$Mode      = "grid_search_cv",
    [string]$Python    = "C:/Users/mkale/anaconda3/envs/pointnet_gpu/python.exe",
    [string]$StartFrom = ""
)

$Script    = "scripts/training/train_single_landmark.py"
$LogDir    = "results/training_logs"
$StartTime = Get-Date
$Sep       = [string]::new("=", 65)

# Force UTF-8 so Python's Unicode print chars display correctly
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

$Landmarks = @(
    "glabella","nasion","rhinion","nasal_tip","subnasale",
    "alare_r","alare_l","zygion_r","zygion_l"
)

$Total   = $Landmarks.Count
$Results = [System.Collections.ArrayList]@()
$Skip    = ($StartFrom -ne "")

Write-Host ""
Write-Host $Sep
Write-Host "  Training all $Total landmarks  (mode: $Mode)"
Write-Host "  Start: $($StartTime.ToString('yyyy-MM-dd HH:mm:ss'))"
if ($StartFrom -ne "") { Write-Host "  Resume from: $StartFrom" }
Write-Host $Sep

$Idx = 0
foreach ($LM in $Landmarks) {
    if ($Skip) {
        if ($LM -eq $StartFrom) { $Skip = $false }
        else { Write-Host "  [SKIP] $LM"; continue }
    }

    $Idx++
    $LMStart = Get-Date
    $LogFile = "$LogDir/${LM}_${Mode}.log"

    Write-Host ""
    Write-Host $Sep
    Write-Host "  [$Idx/$Total]  landmark: $LM   mode: $Mode"
    Write-Host "  log: $LogFile"
    Write-Host "  start: $($LMStart.ToString('HH:mm:ss'))"
    Write-Host $Sep

    & $Python $Script --landmark $LM --radius-mode $Mode 2>&1 | Tee-Object -FilePath $LogFile

    $ExitCode = $LASTEXITCODE
    $Elapsed  = ([DateTime]::Now - $LMStart).TotalMinutes

    if ($ExitCode -eq 0) {
        $Status = "OK"
        Write-Host "  [DONE] $LM  time=$([math]::Round($Elapsed,1))min" -ForegroundColor Green
    } else {
        $Status = "FAILED(exit $ExitCode)"
        Write-Host "  [FAIL] $LM  exit=$ExitCode" -ForegroundColor Red
    }

    $null = $Results.Add([PSCustomObject]@{
        Landmark = $LM
        Status   = $Status
        Minutes  = [math]::Round($Elapsed, 1)
        Log      = $LogFile
    })
}

$TotalMin = ([DateTime]::Now - $StartTime).TotalMinutes
$Failed   = $Results | Where-Object { $_.Status -ne "OK" }

Write-Host ""
Write-Host $Sep
Write-Host "  SUMMARY"
Write-Host $Sep
$Results | Format-Table -AutoSize Landmark, Status, Minutes, Log
Write-Host "  Total time: $([math]::Round($TotalMin,1)) min"
Write-Host "  End: $([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss'))"

if ($Failed.Count -gt 0) {
    Write-Host ""
    Write-Host "  FAILED landmarks:" -ForegroundColor Red
    $Failed | ForEach-Object { Write-Host "    - $($_.Landmark)" -ForegroundColor Red }
    Write-Host ""
    Write-Host "  Retry commands:" -ForegroundColor Yellow
    $Failed | ForEach-Object {
        Write-Host "  $Python $Script --landmark $($_.Landmark) --radius-mode $Mode" -ForegroundColor Yellow
    }
} else {
    Write-Host "  All $($Results.Count) landmarks trained successfully!" -ForegroundColor Green
}
Write-Host $Sep