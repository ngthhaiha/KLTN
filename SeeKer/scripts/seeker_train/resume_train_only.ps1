# Train-only resume (tracking + convert already done). num_workers=0 for Windows stability.
param(
    [string]$Config = "configs/seeker_train/v1_osnet_x1_0_reid_20ep.yaml",
    [int]$TargetEpochs = 20
)
$ErrorActionPreference = "Continue"
$Repo = "c:\Users\shion\Desktop\server\seeker"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$TrainCfg = $Config
$LogDir = Join-Path $Repo "runs\seeker_train"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$RunDir = Join-Path $LogDir "train_only_$Stamp"
$Log = Join-Path $RunDir "train.log"
$DoneFile = Join-Path $LogDir "TRAIN_COMPLETE.json"

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Set-Location $Repo

function Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $Log -Value $line
    Write-Host $line
}

Log "=== Train-only resume (skip tracking + convert) ==="
& $Py scripts/seeker_train/run_full_pipeline.py `
    --config $TrainCfg `
    --skip-tracking `
    --skip-convert 2>&1 | Tee-Object -FilePath $Log -Append

$exit = $LASTEXITCODE
if ($exit -ne 0) {
    Log "FAILED train exit=$exit"
    exit $exit
}

# Find latest exp_dir with checkpoint_epoch_{N}.pth
$expRoot = Join-Path $Repo "exp_dir\ShanghaiTech"
$ckptFinal = Get-ChildItem $expRoot -Directory |
    Sort-Object LastWriteTime -Descending |
    ForEach-Object {
        $p = Join-Path $_.FullName "checkpoint_epoch_$TargetEpochs.pth"
        if (Test-Path $p) { return @{ dir = $_.FullName; ckpt = $p } }
    } | Select-Object -First 1

if ($ckptFinal) {
    @{
        finished_at = (Get-Date).ToUniversalTime().ToString("o")
        status = "complete"
        epochs = $TargetEpochs
        checkpoint_dir = $ckptFinal.dir
        checkpoint_latest = $ckptFinal.ckpt
        log = $Log
    } | ConvertTo-Json | Set-Content $DoneFile -Encoding UTF8
    Log "=== TRAIN COMPLETE: $($ckptFinal.ckpt) ==="
} else {
    Log "Train finished but checkpoint_epoch_$TargetEpochs.pth not found"
    exit 1
}
