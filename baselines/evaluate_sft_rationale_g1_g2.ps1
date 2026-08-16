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

$Sources = @(
    "sft_rationale@42=traj_baselines\formal_100\sft_rationale\seed42",
    "sft_rationale@43=traj_baselines\formal_100\sft_rationale\seed43",
    "sft_rationale@44=traj_baselines\formal_100\sft_rationale\seed44",
    "la_iql@42=traj_rd\formal_100_matched\la_iql\seed42",
    "la_iql@43=traj_rd\formal_100_matched\la_iql\seed43",
    "la_iql@44=traj_rd\formal_100_matched\la_iql\seed44"
)

$G1Args = @(
    "-m", "scripts.evaluation.evaluate_g1",
    "--expert-train-dir", "artifacts\g1_formal\splits\train\data",
    "--output-dir", "artifacts\g1_sft_rationale"
)
foreach ($Source in $Sources) {
    $G1Args += @("--source", $Source)
}
& $Python @G1Args
if ($LASTEXITCODE -ne 0) {
    throw "SFT-Rationale G1 evaluation failed"
}

$G2Args = @(
    "-m", "scripts.evaluation.evaluate_g2",
    "--expert-train-dir", "artifacts\g1_formal\splits\train\data",
    "--expert-eval-dir", "artifacts\g1_formal\splits\test\data",
    "--reference-system", "la_iql",
    "--output-dir", "artifacts\g2_sft_rationale"
)
foreach ($Source in $Sources) {
    $G2Args += @("--source", $Source)
}
& $Python @G2Args
if ($LASTEXITCODE -ne 0) {
    throw "SFT-Rationale G2 evaluation failed"
}
