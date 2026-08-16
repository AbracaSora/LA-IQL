$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$MaxProcessRetries = 200
$ProcessRetryDelaySeconds = 300

$Systems = @(
    @{ Command = "rollout-direct"; Output = "direct_role_llm" },
    @{ Command = "rollout-constrained"; Output = "constrained_teacher_prompt" },
    @{ Command = "rollout-multi-agent"; Output = "role_multi_agent" },
    @{ Command = "rollout-bc"; Output = "sft_bc" }
)

foreach ($System in $Systems) {
    foreach ($Seed in @(42, 43, 44)) {
        $Succeeded = $false
        foreach ($Attempt in 1..$MaxProcessRetries) {
            if ($System.Command -eq "rollout-bc") {
                & $Python baselines\g1_baselines.py rollout-bc `
                    --expert-dir artifacts\g1_formal\splits\test\expert_data `
                    --data-dir artifacts\g1_formal\splits\test\data `
                    --output-dir "traj_baselines\formal_100\sft_bc\seed$Seed" `
                    --checkpoint "checkpoints\baselines\formal\sft_bc_seed$Seed" `
                    --api-model gpt-5.5 --max-steps 100 --min-end-step 50 `
                    --temperature 0.8 --text-window 30 --action-window 5 `
                    --seed $Seed --local-only
            } else {
                & $Python baselines\g1_baselines.py $System.Command `
                    --expert-dir artifacts\g1_formal\splits\test\expert_data `
                    --data-dir artifacts\g1_formal\splits\test\data `
                    --output-dir "traj_baselines\formal_100\$($System.Output)\seed$Seed" `
                    --api-model gpt-5.5 --max-steps 100 --min-end-step 50 `
                    --temperature 0.8 --text-window 30 --action-window 5 `
                    --candidates-per-role 3 --seed $Seed
            }
            if ($LASTEXITCODE -eq 0) {
                $Succeeded = $true
                break
            }
            Write-Error "$($System.Command) seed=$Seed process attempt=$Attempt failed; retrying after cooldown" -ErrorAction Continue
            Start-Sleep -Seconds $ProcessRetryDelaySeconds
        }
        if (-not $Succeeded) {
            throw "$($System.Command) failed after $MaxProcessRetries process attempts: seed=$Seed"
        }
    }
}
