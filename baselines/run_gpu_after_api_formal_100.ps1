$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Pids = Get-Content artifacts\formal_100_logs\pids.json | ConvertFrom-Json
Wait-Process -Id $Pids.api_pid -ErrorAction SilentlyContinue
& $PSScriptRoot\run_gpu_formal_100.ps1
if ($LASTEXITCODE -ne 0) { throw "GPU formal queue failed" }
