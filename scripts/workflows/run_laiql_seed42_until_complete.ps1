$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$MaxProcessRetries = 200
$RetryDelaySeconds = 300
$Succeeded = $false
foreach ($Attempt in 1..$MaxProcessRetries) {
    & $Python baselines\run_laiql_formal_100.py --seed 42
    if ($LASTEXITCODE -eq 0) {
        $Succeeded = $true
        break
    }
    Write-Error "LA-IQL seed=42 attempt=$Attempt failed; retrying after cooldown" -ErrorAction Continue
    Start-Sleep -Seconds $RetryDelaySeconds
}
if (-not $Succeeded) {
    throw "LA-IQL seed=42 failed after $MaxProcessRetries attempts"
}

$Completed = @(Get-ChildItem traj_rd\formal_100\la_iql\seed42 -File -Filter *.json -ErrorAction SilentlyContinue).Count
if ($Completed -ne 10) {
    throw "LA-IQL seed=42 process exited successfully but produced $Completed/10 trajectories"
}
