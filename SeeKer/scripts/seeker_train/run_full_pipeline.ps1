# Full pipeline: ReID track (osnet_x1_0) -> convert -> SeeKer train 20 epochs
# Usage:
#   .\scripts\seeker_train\run_full_pipeline.ps1
#   .\scripts\seeker_train\run_full_pipeline.ps1 -SkipTracking   # only convert+train
param(
    [string]$Config = "configs/seeker_train/v1_osnet_x1_0_reid_20ep.yaml",
    [switch]$SkipTracking,
    [switch]$SkipConvert,
    [switch]$SkipTrain
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Args = @("scripts/seeker_train/run_full_pipeline.py", "--config", $Config)
if ($SkipTracking) { $Args += "--skip-tracking" }
if ($SkipConvert) { $Args += "--skip-convert" }
if ($SkipTrain) { $Args += "--skip-train" }

& $Python @Args
