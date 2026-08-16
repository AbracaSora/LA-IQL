param(
    [string]$PythonPath = "",
    [string]$TargetSystem = "la_iql",
    [string[]]$BaselineSystems = @(
        "lora_policy",
        "lm_likelihood_rerank",
        "sft_bc",
        "direct_role_llm",
        "constrained_teacher_prompt",
        "role_multi_agent",
        "educhat_1_8b",
        "uniform_random",
        "expert_frequency",
        "markov_1",
        "expert"
    ),
    [int[]]$Seeds = @(42, 43, 44),
    [string]$OutputDir = "artifacts\g4_kg_formal_100",
    [int]$MaxCalls = 0,
    [switch]$NoResponseFormat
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
if (-not $PythonPath) { $PythonPath = Join-Path $RepoRoot ".venv\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Python not found: $PythonPath" }
if (-not $env:DEEPSEEK_API_KEY) { throw "DEEPSEEK_API_KEY is missing from .env" }
$BaseUrl = if ($env:DEEPSEEK_BASE_URL) { $env:DEEPSEEK_BASE_URL } else { "https://api.deepseek.com" }
$Model = if ($env:DEEPSEEK_MODEL) { $env:DEEPSEEK_MODEL } else { "deepseek-chat" }

$Systems = @($TargetSystem) + @($BaselineSystems | Where-Object { $_ -ne $TargetSystem })
$Sources = @()
foreach ($System in $Systems) {
    if ($System -eq "expert") {
        $ExpertDir = "artifacts\g1_formal\splits\test\expert_data"
        $Count = @(Get-ChildItem -LiteralPath $ExpertDir -Filter "*.json" -File).Count
        if ($Count -ne 10) { throw "expert: expected 10 lessons, found $Count" }
        $Sources += "expert@0=$ExpertDir"
        continue
    }
    foreach ($Seed in $Seeds) {
        $Root = if ($System -eq "la_iql") {
            "traj_rd\formal_100\la_iql\seed$Seed"
        } else {
            "traj_baselines\formal_100\$System\seed$Seed"
        }
        $Count = if (Test-Path -LiteralPath $Root) {
            @(Get-ChildItem -LiteralPath $Root -Filter "*.json" -File).Count
        } else { 0 }
        if ($Count -ne 10) { throw "${System}@${Seed}: expected 10 trajectories, found $Count" }
        $Sources += "${System}@${Seed}=$Root"
    }
}

$ExtractArgs = @(
    "-m", "scripts.evaluation.evaluate_g4_knowledge_graph", "extract",
    "--output-dir", $OutputDir,
    "--model", $Model,
    "--base-url", $BaseUrl,
    "--max-calls", "$MaxCalls"
)
foreach ($Source in $Sources) { $ExtractArgs += @("--source", $Source) }
if ($NoResponseFormat) { $ExtractArgs += "--no-response-format" }

& $PythonPath @ExtractArgs
if ($LASTEXITCODE -ne 0) { throw "G4-KG extraction failed" }

if ($MaxCalls -gt 0) {
    Write-Host "Pilot extraction completed with MaxCalls=$MaxCalls; rerun without -MaxCalls to finish before summarize."
    exit 0
}

$SummaryArgs = @(
    "-m", "scripts.evaluation.evaluate_g4_knowledge_graph", "summarize",
    "--evaluation-dir", $OutputDir,
    "--target-system", $TargetSystem
)
foreach ($System in $BaselineSystems) { $SummaryArgs += @("--baseline-system", $System) }
& $PythonPath @SummaryArgs
if ($LASTEXITCODE -ne 0) { throw "G4-KG summarize failed" }
