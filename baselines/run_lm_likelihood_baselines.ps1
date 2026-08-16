param(
    [ValidateSet("dynamic", "freeze", "frozen", "all")]
    [string]$Mode = "all",
    [int[]]$Seeds = @(42, 43, 44),
    [string]$PythonPath = "",
    [ValidateSet("deepseek", "openai")]
    [string]$ApiProvider = "deepseek",
    [string]$ApiModel = "",
    [string]$ScorerModel = "Qwen/Qwen3.5-0.8B",
    [string]$LaiqlCheckpoint = "checkpoints\sft_stage3_3\final",
    [string]$ContractPath = "baselines\contracts\lm_likelihood_shared_pool_v1.json",
    [string]$BaseUrl = "",
    [string]$ExpertDir = "artifacts\g1_formal\splits\test\expert_data",
    [string]$DataDir = "artifacts\g1_formal\splits\test\data",
    [string]$FixedStateDir = "artifacts\g1_formal\splits\test\data",
    [string]$DynamicOutputRoot = "traj_baselines\formal_100\lm_likelihood_rerank",
    [string]$FrozenPoolRoot = "artifacts\g4_frozen_candidate_pools",
    [string]$FrozenOutputRoot = "traj_baselines\g4_fixed\lm_likelihood_rerank_frozen",
    [string]$LaiqlFrozenOutputRoot = "traj_rd\g4_fixed\la_iql_frozen",
    [string]$SharedPoolAuditRoot = "artifacts\g4_shared_pool_audit",
    [int]$CandidatesPerRole = 3,
    [int]$MaxSteps = 100,
    [int]$MinEndStep = 50,
    [int]$MaxStatesPerLesson = 5,
    [int]$MaxLength = 512,
    [int]$MaxNewTokens = 256,
    [double]$Temperature = 0.8,
    [int]$LimitLessons = 0,
    [int]$MaxProcessRetries = 3,
    [int]$RetryDelaySeconds = 30,
    [switch]$AllowDownload,
    [switch]$Preflight,
    [switch]$Smoke,
    [switch]$Formal,
    [switch]$Overwrite
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Import-DotEnv {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return }
    foreach ($RawLine in Get-Content -LiteralPath $Path -Encoding UTF8) {
        $Line = $RawLine.Trim()
        if (-not $Line -or $Line.StartsWith("#") -or -not $Line.Contains("=")) { continue }
        $Parts = $Line.Split("=", 2)
        $Name = $Parts[0].Trim()
        $Value = $Parts[1].Trim().Trim('"').Trim("'")
        if ($Name -and -not [Environment]::GetEnvironmentVariable($Name, "Process")) {
            [Environment]::SetEnvironmentVariable($Name, $Value, "Process")
        }
    }
}

Import-DotEnv -Path (Join-Path $RepoRoot ".env")

if ($ApiProvider -eq "deepseek") {
    $ApiKeyEnv = "DEEPSEEK_API_KEY"
    if (-not $BaseUrl) { $BaseUrl = $env:DEEPSEEK_BASE_URL }
    if (-not $ApiModel) {
        $ApiModel = if ($env:DEEPSEEK_MODEL) { $env:DEEPSEEK_MODEL } else { "deepseek-chat" }
    }
} else {
    $ApiKeyEnv = "OPENAI_API_KEY"
    if (-not $BaseUrl) { $BaseUrl = $env:OPENAI_BASE_URL }
    if (-not $ApiModel) { $ApiModel = "gpt-5.5" }
}

if ($Smoke -and $Formal) {
    throw "-Smoke and -Formal are mutually exclusive."
}
if ($Smoke) {
    if ($Seeds.Count -ne 1) { throw "Smoke mode requires exactly one seed, for example -Seeds 42." }
    $LimitLessons = 1
    $MaxSteps = 2
    $MinEndStep = 2
    $MaxStatesPerLesson = 1
    $MaxNewTokens = 16
    $DynamicOutputRoot = "traj_baselines\smoke_lm_likelihood_rerank"
    $FrozenPoolRoot = "artifacts\smoke_g4_frozen_candidate_pools"
    $FrozenOutputRoot = "traj_baselines\smoke_lm_likelihood_rerank_frozen"
    $LaiqlFrozenOutputRoot = "traj_rd\smoke_laiql_frozen"
    $SharedPoolAuditRoot = "artifacts\smoke_g4_shared_pool_audit"
}

if (-not $PythonPath) {
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $TaskForgePython = "D:\Anaconda3\envs\TaskForge\python.exe"
    if (Test-Path -LiteralPath $VenvPython) {
        $PythonPath = $VenvPython
    } elseif (Test-Path -LiteralPath $TaskForgePython) {
        $PythonPath = $TaskForgePython
    } else {
        throw "Python not found. Pass -PythonPath with the project environment's python.exe."
    }
}

if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Python executable does not exist: $PythonPath"
}
if ($Seeds.Count -eq 0) {
    throw "At least one seed is required."
}
if ($CandidatesPerRole -le 0) {
    throw "CandidatesPerRole must be positive."
}
if ($MaxLength -lt 2) {
    throw "MaxLength must be at least 2."
}
if ($MaxProcessRetries -le 0) {
    throw "MaxProcessRetries must be positive."
}
if (
    $Mode -in @("dynamic", "freeze", "all") -and
    -not [Environment]::GetEnvironmentVariable($ApiKeyEnv, "Process")
) {
    throw "$ApiKeyEnv is required for dynamic rollout or candidate generation."
}
if (-not (Test-Path -LiteralPath $ContractPath)) {
    throw "Frozen experiment contract does not exist: $ContractPath"
}
if ($Formal) {
    $SeedContract = (($Seeds | Sort-Object) -join ",")
    if ($SeedContract -ne "42,43,44") { throw "Formal mode requires seeds 42,43,44." }
    if ($LimitLessons -ne 0) { throw "Formal mode forbids -LimitLessons." }
    if ($CandidatesPerRole -ne 3) { throw "Formal mode requires exactly 3 candidates per role." }
    if ($MaxStatesPerLesson -ne 5) { throw "Formal mode requires exactly 5 fixed states per lesson." }
    if ($Temperature -ne 0.8) { throw "Formal mode requires temperature 0.8." }
    if ($ApiProvider -ne "deepseek") { throw "Formal mode requires the frozen DeepSeek provider." }
    if ($ApiModel -ne "deepseek-chat") { throw "Formal mode requires API model deepseek-chat." }
    if (-not $BaseUrl) { throw "Formal mode requires DEEPSEEK_BASE_URL from .env or -BaseUrl." }
    if ($ScorerModel -ne "Qwen/Qwen3.5-0.8B") { throw "Formal mode requires the frozen LM scorer." }
    if ($LaiqlCheckpoint -ne "checkpoints\sft_stage3_3\final") { throw "Formal mode requires the frozen LA-IQL checkpoint." }
    if ($MaxLength -ne 512 -or $MaxNewTokens -ne 256) { throw "Formal mode requires max lengths 512/256." }
}
if ($Preflight) {
    Write-Host "configuration=ok"
    Write-Host "api_provider=$ApiProvider"
    Write-Host "api_model=$ApiModel"
    Write-Host "api_key_env=$ApiKeyEnv present=$([bool][Environment]::GetEnvironmentVariable($ApiKeyEnv, 'Process'))"
    Write-Host "base_url=$BaseUrl"
    Write-Host "python=$PythonPath"
    Write-Host "contract=$ContractPath"
    exit 0
}

function Invoke-BaselineCommand {
    param(
        [string]$Label,
        [string[]]$CommandArgs
    )
    for ($Attempt = 1; $Attempt -le $MaxProcessRetries; $Attempt++) {
        Write-Host "[$Label] attempt $Attempt/$MaxProcessRetries"
        & $PythonPath @CommandArgs
        if ($LASTEXITCODE -eq 0) {
            return
        }
        if ($Attempt -lt $MaxProcessRetries) {
            Write-Warning "[$Label] failed with exit code $LASTEXITCODE; retrying in $RetryDelaySeconds seconds"
            Start-Sleep -Seconds $RetryDelaySeconds
        }
    }
    throw "[$Label] failed after $MaxProcessRetries attempts."
}

foreach ($Seed in $Seeds) {
    if ($Mode -in @("dynamic", "all")) {
        $DynamicArgs = @(
            "baselines\g1_baselines.py", "rollout-lm-rerank",
            "--expert-dir", $ExpertDir,
            "--data-dir", $DataDir,
            "--output-dir", (Join-Path $DynamicOutputRoot "seed$Seed"),
            "--api-model", $ApiModel,
            "--api-key-env", $ApiKeyEnv,
            "--scorer-model", $ScorerModel,
            "--candidates-per-role", "$CandidatesPerRole",
            "--temperature", "$Temperature",
            "--max-steps", "$MaxSteps",
            "--min-end-step", "$MinEndStep",
            "--text-window", "30",
            "--action-window", "5",
            "--max-length", "$MaxLength",
            "--seed", "$Seed"
        )
        if ($BaseUrl) { $DynamicArgs += @("--base-url", $BaseUrl) }
        if (-not $AllowDownload) { $DynamicArgs += "--local-only" }
        if ($LimitLessons -gt 0) { $DynamicArgs += @("--limit-lessons", "$LimitLessons") }
        if ($Overwrite) { $DynamicArgs += "--overwrite" }
        Invoke-BaselineCommand -Label "dynamic seed=$Seed" -CommandArgs $DynamicArgs
    }

    $PoolDir = Join-Path $FrozenPoolRoot "seed$Seed"
    if ($Mode -in @("freeze", "all")) {
        $FreezeArgs = @(
            "baselines\g1_baselines.py", "freeze-lm-candidates",
            "--state-dir", $FixedStateDir,
            "--lesson-dir", $ExpertDir,
            "--contract", $ContractPath,
            "--output-dir", $PoolDir,
            "--api-model", $ApiModel,
            "--api-key-env", $ApiKeyEnv,
            "--candidates-per-role", "$CandidatesPerRole",
            "--temperature", "$Temperature",
            "--max-states-per-lesson", "$MaxStatesPerLesson",
            "--seed", "$Seed"
        )
        if ($BaseUrl) { $FreezeArgs += @("--base-url", $BaseUrl) }
        if ($LimitLessons -gt 0) { $FreezeArgs += @("--limit-lessons", "$LimitLessons") }
        if ($Overwrite) { $FreezeArgs += "--overwrite" }
        Invoke-BaselineCommand -Label "freeze seed=$Seed" -CommandArgs $FreezeArgs
    }

    if ($Mode -in @("frozen", "all")) {
        if (-not (Test-Path -LiteralPath $PoolDir)) {
            throw "Frozen pool directory does not exist for seed ${Seed}: $PoolDir. Run -Mode freeze first."
        }
        $FrozenArgs = @(
            "baselines\g1_baselines.py", "rerank-lm-frozen",
            "--candidate-pool-dir", $PoolDir,
            "--output-dir", (Join-Path $FrozenOutputRoot "seed$Seed"),
            "--scorer-model", $ScorerModel,
            "--max-length", "$MaxLength",
            "--seed", "$Seed"
        )
        if (-not $AllowDownload) { $FrozenArgs += "--local-only" }
        if ($LimitLessons -gt 0) { $FrozenArgs += @("--limit-lessons", "$LimitLessons") }
        if ($Overwrite) { $FrozenArgs += "--overwrite" }
        Invoke-BaselineCommand -Label "frozen rerank seed=$Seed" -CommandArgs $FrozenArgs

        $LaiqlOutputDir = Join-Path $LaiqlFrozenOutputRoot "seed$Seed"
        $LaiqlArgs = @(
            "baselines\laiql_frozen_rerank.py",
            "--candidate-pool-dir", $PoolDir,
            "--checkpoint", $LaiqlCheckpoint,
            "--output-dir", $LaiqlOutputDir,
            "--max-length", "$MaxLength",
            "--max-new-tokens", "$MaxNewTokens",
            "--seed", "$Seed"
        )
        if (-not $AllowDownload) { $LaiqlArgs += "--local-only" }
        if ($LimitLessons -gt 0) { $LaiqlArgs += @("--limit-lessons", "$LimitLessons") }
        if ($Overwrite) { $LaiqlArgs += "--overwrite" }
        Invoke-BaselineCommand -Label "LA-IQL frozen rerank seed=$Seed" -CommandArgs $LaiqlArgs

        $ExpectedLessons = if ($LimitLessons -gt 0) { $LimitLessons } else { 10 }
        $AuditArgs = @(
            "baselines\audit_shared_candidate_comparison.py",
            "--candidate-pool-dir", $PoolDir,
            "--lm-dir", (Join-Path $FrozenOutputRoot "seed$Seed"),
            "--laiql-dir", $LaiqlOutputDir,
            "--seed", "$Seed",
            "--expected-lessons", "$ExpectedLessons",
            "--expected-states-per-lesson", "$MaxStatesPerLesson",
            "--expected-per-role", "$CandidatesPerRole",
            "--output", (Join-Path $SharedPoolAuditRoot "seed$Seed.json")
        )
        Invoke-BaselineCommand -Label "shared-pool audit seed=$Seed" -CommandArgs $AuditArgs
    }
}

Write-Host "LM-likelihood baseline workflow completed: mode=$Mode seeds=$($Seeds -join ',')"
