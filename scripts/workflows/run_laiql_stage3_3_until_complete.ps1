[CmdletBinding()]
param(
    [string]$Python = "D:\Anaconda3\envs\TaskForge\python.exe",
    [int]$MaxProcessRetries = 200,
    [int]$RetryDelaySeconds = 300,
    [switch]$Fresh
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$CheckpointRelative = "checkpoints\sft_stage3_3\final"
$Checkpoint = Join-Path $Root $CheckpointRelative
$TrajectoryRoot = Join-Path $Root "traj_rd\formal_100\la_iql"
$ArtifactRoot = Join-Path $Root "artifacts\g1_formal_100"
$LogRoot = Join-Path $ArtifactRoot "laiql_logs"
$ResultRoot = Join-Path $ArtifactRoot "laiql_results"
$InvalidRoot = Join-Path $ArtifactRoot "laiql_invalid"
$Runner = Join-Path $Root "baselines\run_laiql_formal_100.py"
$Finalizer = Join-Path $Root "baselines\finalize_laiql_formal_100.py"
$Seeds = @(42, 43, 44)
$LessonsPerSeed = 10

function Assert-SafeWorkspacePath {
    param([Parameter(Mandatory = $true)][string]$Path)

    $workspace = [IO.Path]::GetFullPath($Root)
    $candidate = [IO.Path]::GetFullPath($Path)
    $prefix = $workspace + [IO.Path]::DirectorySeparatorChar
    if (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to operate outside the workspace: $candidate"
    }
}

function Clear-PreviousLaiqlRecords {
    $targets = @($TrajectoryRoot, $LogRoot, $ResultRoot, $InvalidRoot)
    foreach ($target in $targets) {
        Assert-SafeWorkspacePath -Path $target
        if (Test-Path -LiteralPath $target) {
            Remove-Item -LiteralPath $target -Recurse -Force
        }
    }

    $diagnostic = Join-Path $ArtifactRoot "laiql_rationale_corruption.md"
    Assert-SafeWorkspacePath -Path $diagnostic
    if (Test-Path -LiteralPath $diagnostic) {
        Remove-Item -LiteralPath $diagnostic -Force
    }
}

function Get-TrajectoryAudit {
    param(
        [Parameter(Mandatory = $true)][IO.FileInfo]$File,
        [Parameter(Mandatory = $true)][int]$Seed
    )

    $errors = [Collections.Generic.List[string]]::new()
    try {
        $value = Get-Content -LiteralPath $File.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    }
    catch {
        $errors.Add("JSON parse failed: $($_.Exception.Message)")
        return [pscustomobject]@{ File = $File; Valid = $false; Errors = @($errors) }
    }

    try {
        $config = $value.config
        $checks = [ordered]@{
            system_id = $value.system_id -eq "la_iql"
            generation_seed = $value.generation_seed -eq $Seed
            checkpoint = $config.checkpoint -eq $CheckpointRelative
            max_steps = $config.max_steps -eq 100
            end_min_step = $config.end_min_step -eq 50
            generation_mode = $config.generation_mode -eq "candidate_rerank"
            candidates_per_role = $config.candidates_per_role -eq 3
            role_text_window = $config.role_text_window -eq 30
            role_action_window = $config.role_action_window -eq 5
            policy_text_window = $config.policy_text_window -eq 2
            policy_action_window = $config.policy_action_window -eq 2
            ended_by = $value.ended_by -in @("END", "max_steps")
        }
        foreach ($entry in $checks.GetEnumerator()) {
            if (-not $entry.Value) {
                $errors.Add("Protocol field mismatch: $($entry.Key)")
            }
        }

        $turnCount = @($value.turn_records).Count
        if ($value.ended_by -eq "max_steps" -and $turnCount -ne 100) {
            $errors.Add("A max_steps trajectory must contain 100 turns; got $turnCount")
        }
        if ($value.ended_by -eq "END" -and ($turnCount -lt 50 -or $turnCount -gt 100)) {
            $errors.Add("An END trajectory must contain 50..100 turns; got $turnCount")
        }
    }
    catch {
        $errors.Add("Protocol audit failed: $($_.Exception.Message)")
    }

    return [pscustomobject]@{
        File = $File
        Valid = $errors.Count -eq 0
        Errors = @($errors)
    }
}

function Get-SeedState {
    param([Parameter(Mandatory = $true)][int]$Seed)

    $seedDirectory = Join-Path $TrajectoryRoot "seed$Seed"
    $files = @(
        Get-ChildItem -LiteralPath $seedDirectory -File -Filter "*.json" -ErrorAction SilentlyContinue
    )
    $audits = @($files | ForEach-Object { Get-TrajectoryAudit -File $_ -Seed $Seed })
    return [pscustomobject]@{
        Directory = $seedDirectory
        Valid = @($audits | Where-Object Valid)
        Invalid = @($audits | Where-Object { -not $_.Valid })
    }
}

function Move-InvalidTrajectories {
    param(
        [Parameter(Mandatory = $true)][int]$Seed,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][array]$Audits
    )

    if ($Audits.Count -eq 0) {
        return
    }
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss-fff"
    $destination = Join-Path $InvalidRoot "$stamp\seed$Seed"
    New-Item -ItemType Directory -Path $destination -Force | Out-Null
    foreach ($audit in $Audits) {
        $reason = $audit.Errors -join "; "
        Write-Warning "Quarantining invalid trajectory $($audit.File.Name): $reason"
        Move-Item -LiteralPath $audit.File.FullName -Destination $destination -Force
    }
}

function Write-RunStatus {
    param(
        [Parameter(Mandatory = $true)][string]$Status,
        [Nullable[int]]$CurrentSeed,
        [Nullable[int]]$Attempt,
        [string]$Message = ""
    )

    New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null
    $counts = [ordered]@{}
    foreach ($seed in $Seeds) {
        $state = Get-SeedState -Seed $seed
        $counts["seed$seed"] = $state.Valid.Count
    }
    [ordered]@{
        pid = $PID
        updated_at = (Get-Date).ToString("o")
        status = $Status
        checkpoint = $CheckpointRelative.Replace("\", "/")
        current_seed = $CurrentSeed
        attempt = $Attempt
        completed_trajectories = $counts
        target_per_seed = $LessonsPerSeed
        message = $Message
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $LogRoot "run.json") -Encoding UTF8
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python interpreter does not exist: $Python"
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Container)) {
    throw "stage3_3 checkpoint does not exist: $Checkpoint"
}
foreach ($required in @($Runner, $Finalizer)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required script is missing: $required"
    }
}
if ($MaxProcessRetries -lt 1) {
    throw "MaxProcessRetries must be at least 1"
}
if ($RetryDelaySeconds -lt 0) {
    throw "RetryDelaySeconds cannot be negative"
}

$mutex = [Threading.Mutex]::new($false, "Local\LAIQL_stage3_3_formal_100")
$hasMutex = $false
$transcriptStarted = $false
$evaluationStarted = $false
$runSucceeded = $false
try {
    $hasMutex = $mutex.WaitOne(0)
    if (-not $hasMutex) {
        throw "Another stage3_3 test orchestrator is already running."
    }

    $existingStatusPath = Join-Path $LogRoot "run.json"
    if (Test-Path -LiteralPath $existingStatusPath -PathType Leaf) {
        try {
            $existingStatus = Get-Content -LiteralPath $existingStatusPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $activeStates = @("running", "cooldown", "finalizing")
            $existingProcess = $null
            if ($null -ne $existingStatus.pid) {
                $existingProcess = Get-Process -Id ([int]$existingStatus.pid) -ErrorAction SilentlyContinue
            }
            if ($existingStatus.status -in $activeStates -and $null -ne $existingProcess -and $existingStatus.pid -ne $PID) {
                throw "An existing LAIQL run is active with PID $($existingStatus.pid). Do not start a duplicate."
            }
        }
        catch {
            if ($_.Exception.Message -like "An existing LAIQL run is active*") {
                throw
            }
            Write-Warning "Ignoring unreadable or stale run status: $($_.Exception.Message)"
        }
    }

    Set-Location $Root
    if ($Fresh) {
        Write-Host "-Fresh enabled: deleting previous LAIQL trajectories, logs, results, and invalid-file quarantine."
        Clear-PreviousLaiqlRecords
    }
    New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null
    $transcript = Join-Path $LogRoot ("stage3_3-{0}.transcript.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))
    Start-Transcript -LiteralPath $transcript -Append | Out-Null
    $transcriptStarted = $true
    $evaluationStarted = $true

    Write-Host "LAIQL stage3_3 formal evaluation"
    Write-Host "Checkpoint: $CheckpointRelative"
    Write-Host "Seeds: $($Seeds -join ', '); lessons per seed: $LessonsPerSeed"
    Write-Host "Checkpoint resume: enabled; final metric aggregation: enabled"

    foreach ($seed in $Seeds) {
        for ($attempt = 1; $attempt -le $MaxProcessRetries; $attempt++) {
            $state = Get-SeedState -Seed $seed
            Move-InvalidTrajectories -Seed $seed -Audits $state.Invalid
            $state = Get-SeedState -Seed $seed

            if ($state.Valid.Count -eq $LessonsPerSeed) {
                Write-Host "seed=$seed already complete and audited: $($state.Valid.Count)/$LessonsPerSeed"
                break
            }
            if ($state.Valid.Count -gt $LessonsPerSeed) {
                throw "seed=$seed has $($state.Valid.Count) valid trajectories, exceeding the required $LessonsPerSeed."
            }

            Write-RunStatus -Status "running" -CurrentSeed $seed -Attempt $attempt -Message "resuming from checkpoints"
            Write-Host "seed=$seed attempt=${attempt}: $($state.Valid.Count)/$LessonsPerSeed complete; starting or resuming inference."
            & $Python $Runner --seed $seed
            $exitCode = $LASTEXITCODE

            $state = Get-SeedState -Seed $seed
            Move-InvalidTrajectories -Seed $seed -Audits $state.Invalid
            $state = Get-SeedState -Seed $seed
            if ($exitCode -eq 0 -and $state.Valid.Count -eq $LessonsPerSeed) {
                Write-Host "seed=$seed complete and audited: $($state.Valid.Count)/$LessonsPerSeed"
                break
            }

            if ($attempt -eq $MaxProcessRetries) {
                throw "seed=$seed is incomplete after $MaxProcessRetries process attempts; current count $($state.Valid.Count)/$LessonsPerSeed, last exit code $exitCode."
            }
            Write-Warning "seed=$seed attempt=$attempt incomplete (exit code $exitCode, count $($state.Valid.Count)/$LessonsPerSeed); resuming after $RetryDelaySeconds seconds."
            Write-RunStatus -Status "cooldown" -CurrentSeed $seed -Attempt $attempt -Message "waiting to retry"
            if ($RetryDelaySeconds -gt 0) {
                Start-Sleep -Seconds $RetryDelaySeconds
            }
        }
    }

    Write-RunStatus -Status "finalizing" -CurrentSeed $null -Attempt $null -Message "running metrics and final audit"
    & $Python $Finalizer
    if ($LASTEXITCODE -ne 0) {
        throw "All trajectories completed, but final metrics or audit failed with exit code $LASTEXITCODE"
    }

    foreach ($seed in $Seeds) {
        $state = Get-SeedState -Seed $seed
        if ($state.Invalid.Count -ne 0 -or $state.Valid.Count -ne $LessonsPerSeed) {
            throw "Final audit failed for seed=${seed}: valid $($state.Valid.Count)/$LessonsPerSeed, invalid $($state.Invalid.Count)."
        }
    }
    $requiredResults = @(
        "paper_baseline_table.csv",
        "lesson_metrics.csv",
        "aggregate_metrics.json",
        "metric_config.json",
        "unit_test_report.txt"
    )
    foreach ($name in $requiredResults) {
        $path = Join-Path $ResultRoot $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Final audit is missing result file: $path"
        }
    }

    $runSucceeded = $true
    Write-RunStatus -Status "complete" -CurrentSeed $null -Attempt $null -Message "three seeds, ten lessons each, and metrics complete"
    Write-Host "Complete: seeds 42/43/44 are all 10/10. Results: $ResultRoot"
}
catch {
    try {
        Write-RunStatus -Status "failed" -CurrentSeed $null -Attempt $null -Message $_.Exception.Message
    }
    catch {
        Write-Warning "Failed again while recording failed status: $($_.Exception.Message)"
    }
    throw
}
finally {
    if ($transcriptStarted) {
        Stop-Transcript | Out-Null
    }
    if ($hasMutex) {
        $mutex.ReleaseMutex()
    }
    $mutex.Dispose()
    if ($evaluationStarted -and -not $runSucceeded) {
        Write-Host "LAIQL stage3_3 evaluation is incomplete; run this script again to resume."
    }
}
