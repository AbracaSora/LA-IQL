$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$MaxProcessRetries = 200
$RetryDelaySeconds = 300

foreach ($Seed in @(42, 43, 44)) {
    $Succeeded = $false
    foreach ($Attempt in 1..$MaxProcessRetries) {
        & $Python baselines\run_laiql_formal_100.py --seed $Seed
        if ($LASTEXITCODE -eq 0) {
            $Succeeded = $true
            break
        }
        Write-Error "LA-IQL seed=$Seed attempt=$Attempt failed; retrying after cooldown" -ErrorAction Continue
        Start-Sleep -Seconds $RetryDelaySeconds
    }
    if (-not $Succeeded) {
        throw "LA-IQL seed=$Seed failed after $MaxProcessRetries attempts"
    }
}
