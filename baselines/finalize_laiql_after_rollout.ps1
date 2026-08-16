$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Run = Get-Content artifacts\g1_formal_100\laiql_logs\run.json | ConvertFrom-Json
Wait-Process -Id $Run.pid -ErrorAction SilentlyContinue
& $Python baselines\finalize_laiql_formal_100.py
if ($LASTEXITCODE -ne 0) {
    throw "LA-IQL G1@100 evaluation or audit failed"
}
