$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = if (Test-Path ".venv\Scripts\python.exe") {
    ".venv\Scripts\python.exe"
} else {
    "python"
}

foreach ($Seed in @(42, 43, 44)) {
    & $Python -m baselines.sft_rationale_baseline preflight --seed $Seed --device cuda --local-only --require-cuda --check-model
    if ($LASTEXITCODE -ne 0) {
        throw "SFT-Rationale preflight failed for seed=$Seed"
    }

    & $Python -m baselines.sft_rationale_baseline train --seed $Seed --stage all --device cuda --local-only
    if ($LASTEXITCODE -ne 0) {
        throw "SFT-Rationale training failed for seed=$Seed"
    }

    & $Python -m baselines.sft_rationale_baseline rollout --seed $Seed --local-only
    if ($LASTEXITCODE -ne 0) {
        throw "SFT-Rationale rollout failed for seed=$Seed"
    }

    & $Python -m baselines.sft_rationale_baseline audit --seed $Seed
    if ($LASTEXITCODE -ne 0) {
        throw "SFT-Rationale audit failed for seed=$Seed"
    }
}
