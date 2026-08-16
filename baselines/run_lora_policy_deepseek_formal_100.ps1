param(
    [string]$PythonPath = "",
    [int[]]$Seeds = @(42, 43, 44),
    [int]$MaxProcessRetries = 5,
    [int]$RetryDelaySeconds = 30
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

if (-not $PythonPath) {
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $VenvPython) {
        $PythonPath = $VenvPython
    } else {
        throw "Project Python not found: $VenvPython"
    }
}
if (-not $env:DEEPSEEK_API_KEY) { throw "DEEPSEEK_API_KEY is missing from .env" }
$BaseUrl = if ($env:DEEPSEEK_BASE_URL) { $env:DEEPSEEK_BASE_URL } else { "https://api.deepseek.com" }
$ApiModel = if ($env:DEEPSEEK_MODEL) { $env:DEEPSEEK_MODEL } else { "deepseek-chat" }
if ($ApiModel -ne "deepseek-chat") { throw "Formal DeepSeek run requires deepseek-chat, got $ApiModel" }

foreach ($Seed in $Seeds) {
    $Succeeded = $false
    foreach ($Attempt in 1..$MaxProcessRetries) {
        Write-Host "[lora_policy seed=$Seed] attempt $Attempt/$MaxProcessRetries"
        & $PythonPath -u baselines\g1_baselines.py rollout-bc `
            --expert-dir artifacts\g1_formal\splits\test\expert_data `
            --data-dir artifacts\g1_formal\splits\test\data `
            --output-dir "traj_baselines\formal_100\lora_policy\seed$Seed" `
            --checkpoint "checkpoints\baselines\formal\lora_policy_seed$Seed" `
            --system-id lora_policy `
            --api-model $ApiModel `
            --api-key-env DEEPSEEK_API_KEY `
            --base-url $BaseUrl `
            --max-steps 100 --min-end-step 50 `
            --temperature 0.8 --text-window 30 --action-window 5 `
            --seed $Seed --local-only
        if ($LASTEXITCODE -eq 0) {
            $Succeeded = $true
            break
        }
        if ($Attempt -lt $MaxProcessRetries) {
            Write-Warning "seed=$Seed failed; retrying in $RetryDelaySeconds seconds"
            Start-Sleep -Seconds $RetryDelaySeconds
        }
    }
    if (-not $Succeeded) { throw "LoRA Policy DeepSeek rollout failed: seed=$Seed" }
}

