param(
    [string]$PythonVersion = "3.11"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    py "-$PythonVersion" -m venv .venv
    $Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    & $Python -m pip install --upgrade pip setuptools wheel
    & $Python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    & $Python -m pip install -r requirements.txt
    & $Python -m bangla_diffusion.doctor --require-4090
}
finally {
    Pop-Location
}
