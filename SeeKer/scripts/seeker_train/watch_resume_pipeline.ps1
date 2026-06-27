# Watchdog: auto-resume ReID pipeline until fully complete, then write status report.
$Repo = "c:\Users\shion\Desktop\server\seeker"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$ResumeScript = Join-Path $Repo "scripts\seeker_train\resume_reid_pipeline.ps1"
$StatusDir = Join-Path $Repo "runs\seeker_train"
$StatusFile = Join-Path $StatusDir "pipeline_status.json"
$CompleteFile = Join-Path $StatusDir "PIPELINE_COMPLETE.json"
$Log = Join-Path $StatusDir "watchdog.log"
$TargetTrain = 329
$TargetTest = 106

Set-Location $Repo
New-Item -ItemType Directory -Force -Path $StatusDir | Out-Null

function WLog($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $Log -Value $line
    Write-Host $line
}

function Get-Counts {
    $train = @(Get-ChildItem "data\ShanghaiTech\pose_reid_tracked\v1_osnet_x1_0_market1501\train\*reid-tracked.json" -ErrorAction SilentlyContinue).Count
    $test = @(Get-ChildItem "data\ShanghaiTech\pose_reid_tracked\v1_osnet_x1_0_market1501\test\*reid-tracked.json" -ErrorAction SilentlyContinue).Count
    $seekerTrain = @(Get-ChildItem "data\ShanghaiTech\pose_reid_tracked\v1_osnet_x1_0_market1501\seeker\train" -ErrorAction SilentlyContinue).Count
    $seekerTest = @(Get-ChildItem "data\ShanghaiTech\pose_reid_tracked\v1_osnet_x1_0_market1501\seeker\test" -ErrorAction SilentlyContinue).Count
    return @{ train = $train; test = $test; seekerTrain = $seekerTrain; seekerTest = $seekerTest }
}

function Get-ReidTrainCheckpoint {
    $seekerTrainDir = Join-Path $Repo "data\ShanghaiTech\pose_reid_tracked\v1_osnet_x1_0_market1501\seeker\train"
    if (-not (Test-Path $seekerTrainDir)) { return $null }
    $seekerFiles = @(Get-ChildItem $seekerTrainDir -ErrorAction SilentlyContinue)
    if ($seekerFiles.Count -lt $TargetTrain) { return $null }

    $convertTime = ($seekerFiles | Sort-Object LastWriteTime -Descending | Select-Object -First 1).LastWriteTime
    $expRoot = Join-Path $Repo "exp_dir\ShanghaiTech"
    if (-not (Test-Path $expRoot)) { return $null }

    foreach ($d in (Get-ChildItem $expRoot -Directory | Sort-Object LastWriteTime -Descending)) {
        if ($d.LastWriteTime -lt $convertTime) { continue }
        $ckpt20 = Join-Path $d.FullName "checkpoint_epoch_20.pth"
        if (Test-Path $ckpt20) {
            $all = Get-ChildItem $d.FullName -Filter "checkpoint_epoch_*.pth" -ErrorAction SilentlyContinue
            return @{
                dir = $d.FullName
                latest = $ckpt20
                count = $all.Count
            }
        }
    }
    return $null
}

function Test-PipelineRunning {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        if ($p.CommandLine -match 'run_reid_tracking|seeker\.py|run_full_pipeline|resume_reid') {
            return $true
        }
    }
    return $false
}

function Start-ResumeIfNeeded {
    if (Test-PipelineRunning) { return $false }
    WLog "Starting resume_reid_pipeline.ps1"
    Start-Process -FilePath "powershell.exe" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $ResumeScript) `
        -WorkingDirectory $Repo `
        -WindowStyle Hidden | Out-Null
    return $true
}

WLog "=== Watchdog started ==="
$stallChecks = 0
$lastTrain = -1
$lastTest = -1

while ($true) {
    $c = Get-Counts
    $ckpt = Get-ReidTrainCheckpoint
    $running = Test-PipelineRunning

    $status = @{
        updated_at = (Get-Date).ToUniversalTime().ToString("o")
        train_tracked = $c.train
        test_tracked = $c.test
        seeker_train_files = $c.seekerTrain
        seeker_test_files = $c.seekerTest
        target_train = $TargetTrain
        target_test = $TargetTest
        pipeline_running = $running
        checkpoint_dir = if ($ckpt) { $ckpt.dir } else { $null }
        checkpoint_latest = if ($ckpt) { $ckpt.latest } else { $null }
        checkpoint_count = if ($ckpt) { $ckpt.count } else { 0 }
    }
    $status | ConvertTo-Json | Set-Content $StatusFile -Encoding UTF8

    $trackingDone = ($c.train -ge $TargetTrain) -and ($c.test -ge $TargetTest)
    $convertDone = ($c.seekerTrain -ge $TargetTrain) -and ($c.seekerTest -ge $TargetTest)
    $trainDone = ($null -ne $ckpt)

    WLog ("train={0}/{1} test={2}/{3} seeker={4}/{5} ckpt={6} running={7}" -f `
        $c.train, $TargetTrain, $c.test, $TargetTest, $c.seekerTrain, $c.seekerTest, `
        $(if ($ckpt) { $ckpt.count } else { 0 }), $running)

    if ($trackingDone -and $convertDone -and $trainDone) {
        $report = @{
            finished_at = (Get-Date).ToUniversalTime().ToString("o")
            train_tracked = $c.train
            test_tracked = $c.test
            seeker_train_files = $c.seekerTrain
            seeker_test_files = $c.seekerTest
            checkpoint_dir = $ckpt.dir
            checkpoint_latest = $ckpt.latest
            checkpoint_epochs = $ckpt.count
            status = "complete"
        }
        $report | ConvertTo-Json -Depth 4 | Set-Content $CompleteFile -Encoding UTF8
        WLog "=== PIPELINE COMPLETE ==="
        break
    }

    if (-not $running) {
        if ($c.train -eq $lastTrain -and $c.test -eq $lastTest) {
            $stallChecks++
        } else {
            $stallChecks = 0
        }
        $lastTrain = $c.train
        $lastTest = $c.test

        if ($stallChecks -ge 2 -or (-not $trackingDone) -or ($trackingDone -and -not $convertDone) -or ($convertDone -and -not $trainDone)) {
            Start-ResumeIfNeeded | Out-Null
            $stallChecks = 0
            Start-Sleep -Seconds 30
        }
    } else {
        $stallChecks = 0
        $lastTrain = $c.train
        $lastTest = $c.test
    }

    Start-Sleep -Seconds 90
}
