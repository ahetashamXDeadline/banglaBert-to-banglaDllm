$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:RUN_HF_INTEGRATION = "1"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Push-Location $ProjectRoot
try {
    if (Test-Path (Join-Path $ProjectRoot "STOP_TRAINING")) {
        throw "STOP_TRAINING exists. Remove it only after confirming no trainer is shutting down."
    }
    $SmokeOutput = Join-Path $ProjectRoot "runs\smoke"
    if (Test-Path $SmokeOutput) {
        Write-Host "Removing the previous disposable smoke-test output: $SmokeOutput"
        Remove-Item -Recurse -Force $SmokeOutput
    }
    & $Python -m bangla_diffusion.doctor --require-4090
    & $Python -m pytest -ra
    & $Python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 `
        -m bangla_diffusion.train --config configs/smoke.toml
    & $Python -m bangla_diffusion.sample --model runs/smoke/final `
        --prompt "বাংলাদেশের" --length 12 --steps 4 --device cuda
    & $Python -m bangla_diffusion.evaluate --model runs/smoke/final `
        --config configs/smoke.toml --mask-rates 0.5 --batches 1 `
        --batch-size 2 --device cuda
}
finally {
    Pop-Location
}
