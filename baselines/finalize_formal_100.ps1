$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Pids = Get-Content artifacts\formal_100_logs\pids.json | ConvertFrom-Json
Wait-Process -Id $Pids.api_pid -ErrorAction SilentlyContinue
Wait-Process -Id $Pids.educhat_watcher_pid -ErrorAction SilentlyContinue
& $Python baselines\evaluate_formal_100.py
if ($LASTEXITCODE -ne 0) { throw "Formal @100 evaluation failed" }
& $Python baselines\render_formal_100.py
if ($LASTEXITCODE -ne 0) { throw "Formal @100 paper rendering failed" }
& $Python baselines\audit_formal_100.py
if ($LASTEXITCODE -ne 0) { throw "Formal @100 audit failed" }
