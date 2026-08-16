$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Pids = Get-Content artifacts\formal_100_logs\pids.json | ConvertFrom-Json
Wait-Process -Id $Pids.gpu_pid -ErrorAction SilentlyContinue
if ($null -ne $Pids.download_pid) {
    Wait-Process -Id $Pids.download_pid -ErrorAction SilentlyContinue
}
$Succeeded = $false
foreach ($Attempt in 1..20) {
    & $Python baselines\educhat_baseline.py
    if ($LASTEXITCODE -eq 0) { $Succeeded = $true; break }
    Write-Error "EduChat process attempt=$Attempt failed; retrying in 60 seconds" -ErrorAction Continue
    Start-Sleep -Seconds 60
}
if (-not $Succeeded) { throw "EduChat formal run failed after retries" }
