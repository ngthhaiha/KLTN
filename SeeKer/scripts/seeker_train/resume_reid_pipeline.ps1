# Resume interrupted ReID tracking + convert + SeeKer train
$ErrorActionPreference = "Continue"
$Repo = "c:\Users\shion\Desktop\server\seeker"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$VidRoot = "C:\Users\shion\Desktop\server\ShanghaiTech\ShangHaiTech"
$ReidCfg = "configs/reid_tracking/v1_osnet_x1_0_market1501.yaml"
$TrainCfg = "configs/seeker_train/v1_osnet_x1_0_reid_20ep.yaml"
$LogDir = Join-Path $Repo "runs\seeker_train"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Log = Join-Path $LogDir "resume_pipeline_$Stamp.log"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location $Repo

function Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $Log -Value $line
    Write-Host $line
}

Log "=== Resume ReID pipeline ==="

foreach ($split in @("train", "test")) {
    Log ">> ReID tracking split=$split (skip-existing)"
    & $Py scripts/run_reid_tracking.py `
        --config $ReidCfg `
        --split $split `
        --vid-root $VidRoot `
        --skip-existing `
        --no-run-dir `
        --log-file (Join-Path $LogDir "resume_tracking_$split.log") 2>&1 | Tee-Object -FilePath $Log -Append
    $exit = $LASTEXITCODE
    if ($exit -ne 0) { Log "FAILED tracking $split exit=$exit"; exit $exit }
}

Log ">> Convert + SeeKer train (skip-tracking)"
& $Py scripts/seeker_train/run_full_pipeline.py `
    --config $TrainCfg `
    --skip-tracking 2>&1 | Tee-Object -FilePath $Log -Append
$exit = $LASTEXITCODE
if ($exit -ne 0) { Log "FAILED pipeline exit=$exit"; exit $exit }

Log "=== Resume pipeline finished ==="
