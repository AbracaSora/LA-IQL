$ErrorActionPreference = "Stop"
$Python = "D:\Anaconda3\envs\TaskForge\python.exe"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$MaxProcessRetries = 200
$ProcessRetryDelaySeconds = 300

# Train LoRA-policy seeds, then run GPU-dependent rollouts.
foreach ($Seed in @(42, 43, 44)) {
    $Metadata = "checkpoints\baselines\formal\lora_policy_seed$Seed\baseline_meta.json"
    if (Test-Path $Metadata) { continue }
    & $Python baselines\g1_baselines.py train-bc `
        --data-dir artifacts\g1_formal\splits\train\data `
        --validation-data-dir artifacts\g1_formal\splits\validation\data `
        --output-dir "checkpoints\baselines\formal\lora_policy_seed$Seed" `
        --model Qwen/Qwen3.5-0.8B --epochs 3 --batch-size 32 `
        --gradient-accumulation-steps 1 --gradient-checkpointing `
        --learning-rate 1e-4 --max-length 256 `
        --training-mode lora --dtype bfloat16 `
        --lora-rank 8 --lora-alpha 16 --lora-dropout 0.05 `
        --seed $Seed --local-only
    if ($LASTEXITCODE -ne 0) { throw "LoRA policy training failed: seed=$Seed" }
}

foreach ($Seed in @(42, 43, 44)) {
    $Succeeded = $false
    foreach ($Attempt in 1..$MaxProcessRetries) {
        & $Python baselines\g1_baselines.py rollout-bc `
        --expert-dir artifacts\g1_formal\splits\test\expert_data `
        --data-dir artifacts\g1_formal\splits\test\data `
        --output-dir "traj_baselines\formal_100\lora_policy\seed$Seed" `
        --checkpoint "checkpoints\baselines\formal\lora_policy_seed$Seed" `
        --system-id lora_policy --api-model gpt-5.5 `
        --max-steps 100 --min-end-step 50 `
        --temperature 0.8 --text-window 30 --action-window 5 `
            --seed $Seed --local-only
        if ($LASTEXITCODE -eq 0) { $Succeeded = $true; break }
        Write-Error "LoRA rollout seed=$Seed process attempt=$Attempt failed; retrying after cooldown" -ErrorAction Continue
        Start-Sleep -Seconds $ProcessRetryDelaySeconds
    }
    if (-not $Succeeded) { throw "LoRA policy rollout failed after retries: seed=$Seed" }
}

foreach ($Seed in @(42, 43, 44)) {
    $Succeeded = $false
    foreach ($Attempt in 1..$MaxProcessRetries) {
        & $Python baselines\g1_baselines.py rollout-lm-rerank `
        --expert-dir artifacts\g1_formal\splits\test\expert_data `
        --data-dir artifacts\g1_formal\splits\test\data `
        --output-dir "traj_baselines\formal_100\lm_likelihood_rerank\seed$Seed" `
        --api-model gpt-5.5 --scorer-model Qwen/Qwen3.5-0.8B `
        --max-steps 100 --min-end-step 50 `
        --temperature 0.8 --text-window 30 --action-window 5 `
            --candidates-per-role 3 --max-length 512 --seed $Seed --local-only
        if ($LASTEXITCODE -eq 0) { $Succeeded = $true; break }
        Write-Error "LM likelihood seed=$Seed process attempt=$Attempt failed; retrying after cooldown" -ErrorAction Continue
        Start-Sleep -Seconds $ProcessRetryDelaySeconds
    }
    if (-not $Succeeded) { throw "LM likelihood rollout failed after retries: seed=$Seed" }
}
