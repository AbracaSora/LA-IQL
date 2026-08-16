$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$State = Get-Content artifacts\g1_formal_100\laiql_logs\stage4_transition.json | ConvertFrom-Json
Wait-Process -Id $State.seed42_scheduler_pid -ErrorAction SilentlyContinue

$Completed = @(Get-ChildItem traj_rd\formal_100\la_iql\seed42 -File -Filter *.json -ErrorAction SilentlyContinue).Count
if ($Completed -ne 10) {
    throw "Seed 42 incomplete: $Completed/10 trajectories; stage4 training not started"
}

& $Python -m scripts.evaluation.analyze_rationale_corruption
if ($LASTEXITCODE -ne 0) {
    throw "Rationale corruption analysis failed"
}

& $Python -m scripts.training.train_rationale_closure_stage4
if ($LASTEXITCODE -ne 0) {
    throw "Stage4 rationale closure training failed"
}
