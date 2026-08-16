[CmdletBinding()]
param(
    [string]$Python = ".venv\Scripts\python.exe",
    [int]$MaxProcessRetries = 200,
    [int]$RetryDelaySeconds = 30,
    [double]$RationaleTemperature = 0.6,
    [ValidateSet("direct", "candidate_rerank")]
    [string]$GenerationMode = "candidate_rerank"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Checkpoint = "checkpoints\sft_stage3\final"
$TrajectoryRoot = "traj_rd\formal_100\sft_stage3"
$LogRoot = "artifacts\sft_stage3_formal_100"
$Runner = "baselines\run_laiql_formal_100.py"
$Seeds = @(42, 43, 44)
$LessonsPerSeed = 10

Set-Location $Root
New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null

function Get-ValidTrajectoryCount {
    param([Parameter(Mandatory = $true)][int]$Seed)

    $directory = Join-Path $TrajectoryRoot "seed$Seed"
    $valid = 0
    foreach ($file in @(Get-ChildItem -LiteralPath $directory -Filter "*.json" -File -ErrorAction SilentlyContinue)) {
        try {
            $value = Get-Content -LiteralPath $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
            $configCheckpoint = ([string]$value.config.checkpoint).Replace("/", "\")
            $turnCount = @($value.turn_records).Count
            $turnCountValid = (
                ($value.ended_by -eq "max_steps" -and $turnCount -eq 100) -or
                ($value.ended_by -eq "END" -and $turnCount -ge 50 -and $turnCount -le 100)
            )
            if (
                $value.system_id -eq "sft_stage3" -and
                $value.generation_seed -eq $Seed -and
                $configCheckpoint -eq $Checkpoint -and
                $value.config.generation_mode -eq $GenerationMode -and
                [double]$value.config.rationale_temperature -eq $RationaleTemperature -and
                $value.config.max_steps -eq 100 -and
                $value.config.end_min_step -eq 50 -and
                $turnCountValid
            ) {
                $valid++
            }
        }
        catch {
            Write-Warning "Invalid trajectory $($file.FullName): $($_.Exception.Message)"
        }
    }
    return $valid
}

function Write-Status {
    param(
        [Parameter(Mandatory = $true)][string]$Status,
        [Nullable[int]]$CurrentSeed,
        [Nullable[int]]$Attempt,
        [string]$Message = ""
    )

    $counts = [ordered]@{}
    foreach ($seed in $Seeds) {
        $counts["seed$seed"] = Get-ValidTrajectoryCount -Seed $seed
    }
    [ordered]@{
        pid = $PID
        updated_at = (Get-Date).ToString("o")
        status = $Status
        checkpoint = $Checkpoint.Replace("\", "/")
        current_seed = $CurrentSeed
        attempt = $Attempt
        completed_trajectories = $counts
        target_per_seed = $LessonsPerSeed
        message = $Message
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $LogRoot "run.json") -Encoding UTF8
}

try {
    foreach ($seed in $Seeds) {
        for ($attempt = 1; $attempt -le $MaxProcessRetries; $attempt++) {
            $count = Get-ValidTrajectoryCount -Seed $seed
            if ($count -eq $LessonsPerSeed) {
                break
            }
            Write-Status -Status "running" -CurrentSeed $seed -Attempt $attempt -Message "$count/$LessonsPerSeed complete"
            & $Python $Runner `
                --seed $seed `
                --checkpoint $Checkpoint `
                --system-id sft_stage3 `
                --trajectory-root $TrajectoryRoot `
                --generation-mode $GenerationMode `
                --rationale-temperature $RationaleTemperature
            $exitCode = $LASTEXITCODE
            $count = Get-ValidTrajectoryCount -Seed $seed
            if ($exitCode -eq 0 -and $count -eq $LessonsPerSeed) {
                break
            }
            if ($attempt -eq $MaxProcessRetries) {
                throw "seed=$seed incomplete after $attempt attempts; valid=$count/$LessonsPerSeed, exit=$exitCode"
            }
            Write-Status -Status "cooldown" -CurrentSeed $seed -Attempt $attempt -Message "valid=$count/$LessonsPerSeed, exit=$exitCode"
            Start-Sleep -Seconds $RetryDelaySeconds
        }
    }

    foreach ($seed in $Seeds) {
        $count = Get-ValidTrajectoryCount -Seed $seed
        if ($count -ne $LessonsPerSeed) {
            throw "Final audit failed for seed=${seed}: $count/$LessonsPerSeed valid"
        }
    }
    Write-Status -Status "complete" -CurrentSeed $null -Attempt $null -Message "30 formal trajectories complete and audited"
}
catch {
    Write-Status -Status "failed" -CurrentSeed $null -Attempt $null -Message $_.Exception.Message
    throw
}
