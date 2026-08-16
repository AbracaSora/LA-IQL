$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Checkpoint = "checkpoints\sft_stage4_closure\final\rationale_dual_head.pt"
while (-not (Test-Path -LiteralPath $Checkpoint)) {
    Start-Sleep -Seconds 60
}

& $Python -m scripts.evaluation.validate_rationale_closure_stage4
if ($LASTEXITCODE -ne 0) {
    throw "Stage4 rationale closure validation failed"
}
