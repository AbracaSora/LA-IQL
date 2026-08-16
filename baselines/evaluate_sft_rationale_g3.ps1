$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = if (Test-Path ".venv\Scripts\python.exe") {
    ".venv\Scripts\python.exe"
} else {
    "python"
}

& $Python -m baselines.sft_rationale_baseline check-comparator
if ($LASTEXITCODE -ne 0) {
    throw "Matched LA-IQL comparator contract failed"
}

& $Python -m scripts.evaluation.evaluate_g3 `
    --expert-train-dir artifacts\g1_formal\splits\train\data `
    --expert-eval-dir artifacts\g1_formal\splits\test\data `
    --source sft_rationale@42=traj_baselines\formal_100\sft_rationale\seed42 `
    --source sft_rationale@43=traj_baselines\formal_100\sft_rationale\seed43 `
    --source sft_rationale@44=traj_baselines\formal_100\sft_rationale\seed44 `
    --source la_iql@42=traj_rd\formal_100_matched\la_iql\seed42 `
    --source la_iql@43=traj_rd\formal_100_matched\la_iql\seed43 `
    --source la_iql@44=traj_rd\formal_100_matched\la_iql\seed44 `
    --output-dir artifacts\g3_sft_rationale

if ($LASTEXITCODE -ne 0) {
    throw "SFT-Rationale G3 evaluation failed"
}
