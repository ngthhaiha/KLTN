# Run ReID tracking with a versioned YAML config.
# Usage:
#   .\scripts\reid_tracking\run_tracking.ps1 -Split test
#   .\scripts\reid_tracking\run_tracking.ps1 -Config configs/reid_tracking/v1_osnet_x1_0_market1501.yaml -Split train
param(
    [string]$Config = "configs/reid_tracking/v2_osnet_ain_x1_0_multi_source.yaml",
    [Parameter(Mandatory = $true)]
    [ValidateSet("train", "test")]
    [string]$Split,
    [string[]]$Files = @(),
    [switch]$DownloadOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "Python venv not found at $Python"
}

Write-Host "=== ReID tracking run ==="
Write-Host "Repo   : $RepoRoot"
Write-Host "Config : $Config"
Write-Host "Split  : $Split"

& $Python scripts/reid_tracking/download_checkpoint.py --config $Config
if ($DownloadOnly) { exit 0 }

$Args = @(
    "scripts/run_reid_tracking.py",
    "--config", $Config,
    "--split", $Split
)
if ($Files.Count -gt 0) {
    $Args += "--files"
    $Args += $Files
}

& $Python @Args
