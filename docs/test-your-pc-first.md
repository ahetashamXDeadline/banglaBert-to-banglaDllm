# Test Your Research PC Before Training

Use this checklist on the university PC before spending any GPU hours. It is
written for Windows 11, VS Code, PowerShell, Python 3.11, and one NVIDIA RTX
4090 with 24 GB VRAM.

Do not begin the 12,000-update training run until every required check below
passes. The full preflight downloads the real BanglaBERT checkpoint and data
metadata, so allow approximately 15–30 minutes on the first run.

## Pass criteria

The PC is accepted for training only when all of these are true:

- Windows starts normally and has no pending forced restart.
- `nvidia-smi` detects an RTX 4090 with approximately 24 GiB VRAM.
- No other user is consuming significant GPU memory.
- At least 30 GB of free space is available on the project drive.
- Python 3.11 64-bit, Git, and VS Code are available.
- The project installs into its own `.venv`.
- PyTorch reports CUDA available and BF16 supported.
- `pip check` reports no broken requirements.
- The complete test suite passes.
- The two-update GPU smoke train saves, reloads, samples, and evaluates.

The CUDA-only test may not be skipped on the research PC. If the final pytest
summary says `1 skipped` because CUDA is unavailable, the PC has **not** passed.

## Before touching the PC

Ask the lab administrator:

1. whether the GPU is reserved for you;
2. whether another training job is running;
3. when Windows may automatically restart;
4. which drive should hold model caches and checkpoints;
5. whether the machine may remain logged in overnight;
6. whether you are allowed to change NVIDIA drivers.

Do not update the NVIDIA driver, BIOS, CUDA Toolkit, or system Python without
permission. This project needs a working NVIDIA driver, but it does not need a
separately installed CUDA Toolkit because the PyTorch wheel includes its CUDA
runtime.

Use a short project path such as `C:\ml\bangla-diffusion-lm`. Deep OneDrive or
network-drive paths can cause slow I/O, synchronization conflicts, or Windows
path-length problems.

## 1. Open the correct terminal

Open **Windows PowerShell**:

1. press the Windows key;
2. type `PowerShell`;
3. open Windows PowerShell;
4. do not use Command Prompt for these commands.

Optionally record the whole acceptance session:

```powershell
New-Item -ItemType Directory -Force C:\ml\pc-checks
Start-Transcript -Path C:\ml\pc-checks\pc-acceptance.txt -Append
```

At the very end, stop the transcript with:

```powershell
Stop-Transcript
```

## 2. Check Windows and PowerShell

```powershell
$PSVersionTable
Get-CimInstance Win32_OperatingSystem |
  Select-Object Caption, Version, OSArchitecture, LastBootUpTime
```

Required:

- Windows 11, 64-bit;
- PowerShell starts without policy or profile errors;
- the machine was not just left in a pending-update state.

Check for a pending reboot:

```powershell
$PendingReboot = @(
  'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending',
  'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired'
) | Where-Object { Test-Path $_ }

if ($PendingReboot) {
  Write-Host "FAIL: Windows has a pending reboot." -ForegroundColor Red
} else {
  Write-Host "PASS: No standard pending-reboot marker found." -ForegroundColor Green
}
```

If it reports a pending reboot, save all work and ask the lab administrator
before restarting.

## 3. Check disk and system RAM

```powershell
Get-PSDrive -PSProvider FileSystem |
  Select-Object Name,
    @{Name='UsedGB';Expression={[math]::Round($_.Used / 1GB, 1)}},
    @{Name='FreeGB';Expression={[math]::Round($_.Free / 1GB, 1)}}

Get-CimInstance Win32_ComputerSystem |
  Select-Object Manufacturer, Model,
    @{Name='RAM_GB';Expression={[math]::Round($_.TotalPhysicalMemory / 1GB, 1)}}
```

Required:

- at least 30 GB free on the drive containing the project and Hugging Face
  cache;
- at least 16 GB system RAM; 32 GB or more is recommended.

If `C:` is nearly full, ask which lab drive to use. Do not delete another
researcher's cache or checkpoints.

## 4. Check the RTX 4090 and NVIDIA driver

```powershell
nvidia-smi
```

Then print machine-readable details:

```powershell
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,temperature.gpu,power.draw --format=csv
```

Required:

- GPU name contains `RTX 4090`;
- total memory is approximately 24,564 MiB;
- no unexplained process is using several GiB of VRAM;
- temperature is reasonable while idle;
- `nvidia-smi` completes without a driver communication error.

List GPU processes:

```powershell
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

Do not terminate an unfamiliar process. Ask the lab administrator who owns it.

If `nvidia-smi` is not recognized or reports that it cannot communicate with
the driver, stop here. Project installation cannot fix a broken system driver.

## 5. Check Git, Python, and VS Code

```powershell
git --version
py -0p
py -3.11 --version
code --version
```

Required:

- Git works;
- `py -0p` lists a 64-bit Python 3.11 installation;
- `py -3.11 --version` reports Python 3.11.x;
- the `code` command works, or VS Code can be opened from the Start menu.

If Python 3.11 is absent, install it only through the lab-approved method.
Do not substitute Python 3.13/3.14 for this pinned environment.

## 6. Put the project in a short local path

For the supplied ZIP:

```powershell
New-Item -ItemType Directory -Force C:\ml
Expand-Archive -Path .\bangla-diffusion-lm.zip -DestinationPath C:\ml -Force
Set-Location C:\ml\bangla-diffusion-lm
```

For a Git repository:

```powershell
New-Item -ItemType Directory -Force C:\ml
Set-Location C:\ml
git clone https://github.com/ahetashamXDeadline/banglaBert-to-banglaDllm.git bangla-diffusion-lm
Set-Location C:\ml\bangla-diffusion-lm
```

Confirm that you are in the correct folder:

```powershell
Get-Location
Get-ChildItem
Test-Path .\pyproject.toml
Test-Path .\configs\4090_wikipedia.toml
Test-Path .\scripts\setup_windows.ps1
```

All three `Test-Path` commands must print `True`.

## 7. Install the isolated environment

Allow scripts only in this PowerShell process:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

Run the project installer:

```powershell
.\scripts\setup_windows.ps1
```

This creates `.venv`, installs the official PyTorch 2.11.0 CUDA 12.8 wheel,
installs pinned dependencies and the pinned Bangla normalizer, and runs the GPU
doctor.

Do not run global `pip install` commands. Everything should be inside
`C:\ml\bangla-diffusion-lm\.venv`.

## 8. Configure VS Code

Open the project:

```powershell
code .
```

In VS Code:

1. install Microsoft's **Python** extension if the lab permits extensions;
2. press `Ctrl+Shift+P`;
3. choose **Python: Select Interpreter**;
4. choose `C:\ml\bangla-diffusion-lm\.venv\Scripts\python.exe`;
5. choose **Terminal → New Terminal**;
6. confirm that the prompt begins with `(.venv)`.

If VS Code does not activate it automatically:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

Confirm the interpreter:

```powershell
python -c "import sys; print(sys.executable); print(sys.version)"
```

The path must end with:

```text
bangla-diffusion-lm\.venv\Scripts\python.exe
```

## 9. Run dependency and CUDA checks

```powershell
python -m pip check
python -m bangla_diffusion.doctor --require-4090
```

Then run an independent PyTorch check:

```powershell
python -c "import torch; print('torch=',torch.__version__); print('cuda_build=',torch.version.cuda); print('cuda_available=',torch.cuda.is_available()); print('gpu=',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('vram_gib=',round(torch.cuda.get_device_properties(0).total_memory/1024**3,1) if torch.cuda.is_available() else 0); print('bf16=',torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

Required output:

- `cuda_available=True`;
- GPU name contains `4090`;
- VRAM is about `23.6` GiB;
- `bf16=True`;
- `pip check` says `No broken requirements found`;
- doctor ends with `OK: CUDA and BF16 smoke test passed`.

## 10. Run the complete project preflight

```powershell
.\scripts\run_smoke_test.ps1
```

This performs:

1. GPU doctor;
2. all unit tests;
3. live pinned BanglaBERT conversion;
4. live Bangla Wikipedia stream access;
5. CUDA BF16 forward/backward;
6. two optimizer updates;
7. validation;
8. checkpoint/final-model saving;
9. final-model reload;
10. CUDA generation;
11. CUDA evaluation.

The script replaces only the previous disposable `runs\smoke` output. It does
not touch `runs\banglabert-mdlm`.

Required:

- pytest reports all tests passed and the CUDA test is not skipped;
- the smoke trainer reaches step 2;
- `runs\smoke\final` exists;
- generation prints Bangla text;
- evaluation prints finite JSON metrics.

Inspect the smoke artifacts:

```powershell
Test-Path .\runs\smoke\final\model.safetensors
Test-Path .\runs\smoke\conversion_report.json
Get-Content .\runs\smoke\conversion_report.json
```

Both `Test-Path` commands must print `True`. The conversion report must show:

```text
parameter_count: 34877184
missing_keys: []
unexpected_keys: []
input_output_embeddings_tied: true
conversion_mode: native_generator_full_reuse
```

## 11. Observe the GPU during a short run

Open a second VS Code PowerShell terminal and run:

```powershell
nvidia-smi -l 2
```

During the smoke training, confirm:

- the Python process appears;
- GPU utilization rises;
- GPU memory stays well below 24 GB;
- no second unexpected training process appears;
- temperature and power remain within the lab's normal operating range.

Press `Ctrl+C` in the monitoring terminal only. Do not press it in the training
terminal.

For a CSV monitoring log:

```powershell
New-Item -ItemType Directory -Force .\runs\logs
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv -l 30 |
  Tee-Object -FilePath .\runs\logs\gpu-monitor.csv
```

Stop this monitor with `Ctrl+C` after training ends.

## 12. Final go/no-go decision

Run:

```powershell
$Checks = [ordered]@{
  Project       = Test-Path .\pyproject.toml
  Environment   = Test-Path .\.venv\Scripts\python.exe
  SmokeModel    = Test-Path .\runs\smoke\final\model.safetensors
  ConversionLog = Test-Path .\runs\smoke\conversion_report.json
}
$Checks
```

Every value must be `True`.

**GO** only if the hardware inspection, doctor, pytest suite, smoke training,
save/reload, sampling, and evaluation all passed.

**NO-GO** if CUDA is unavailable, the GPU test skipped, another user occupies
the GPU, the smoke loss is non-finite, saving failed, or free disk is below
30 GB. Fix the problem and rerun the entire preflight.

## Failure guide

### `nvidia-smi` fails

This is a system/driver problem. Send the transcript to the lab administrator.
Do not reinstall random CUDA packages.

### PyTorch reports `cuda_available=False`

Make sure VS Code selected `.venv`. Run:

```powershell
python -c "import sys,torch; print(sys.executable); print(torch.__version__); print(torch.version.cuda)"
```

If `torch.version.cuda` is `None`, the CPU PyTorch wheel was installed. Rerun
`scripts\setup_windows.ps1`.

### The GPU is not an RTX 4090

Do not bypass `--require-4090`. Ask whether the correct research PC was
assigned or create a separately reviewed configuration for that GPU.

### CUDA out of memory during smoke testing

Another process is probably using the GPU, because the smoke configuration is
small. Check `nvidia-smi` and ask the process owner or administrator.

### Hugging Face or GitHub download fails

Check internet access:

```powershell
Test-NetConnection huggingface.co -Port 443
Test-NetConnection github.com -Port 443
```

If the lab uses a proxy, get the official proxy settings from the
administrator. Do not disable certificate verification.

### PowerShell script execution is blocked

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

If organization policy still blocks it, invoke the commands manually from the
README or ask the administrator. Do not change machine-wide policy.

### Tests pass but generation is poor

Smoke generation tests the code path, not model quality. Two updates are not a
training result. Start the real run only after all technical checks pass.

## Serial PC acceptance commands

Run these from top to bottom:

```powershell
New-Item -ItemType Directory -Force C:\ml\pc-checks
Start-Transcript -Path C:\ml\pc-checks\pc-acceptance.txt -Append

$PSVersionTable
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,OSArchitecture,LastBootUpTime
Get-PSDrive -PSProvider FileSystem
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,@{Name='RAM_GB';Expression={[math]::Round($_.TotalPhysicalMemory/1GB,1)}}
nvidia-smi
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,temperature.gpu,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
git --version
py -0p
py -3.11 --version
code --version

New-Item -ItemType Directory -Force C:\ml
Expand-Archive -Path .\bangla-diffusion-lm.zip -DestinationPath C:\ml -Force
Set-Location C:\ml\bangla-diffusion-lm
Test-Path .\pyproject.toml
Test-Path .\configs\4090_wikipedia.toml
Test-Path .\scripts\setup_windows.ps1

Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
code .
.\.venv\Scripts\Activate.ps1
python -m pip check
python -m bangla_diffusion.doctor --require-4090
python -c "import torch; print('torch=',torch.__version__); print('cuda_build=',torch.version.cuda); print('cuda_available=',torch.cuda.is_available()); print('gpu=',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('vram_gib=',round(torch.cuda.get_device_properties(0).total_memory/1024**3,1) if torch.cuda.is_available() else 0); print('bf16=',torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
.\scripts\run_smoke_test.ps1
Test-Path .\runs\smoke\final\model.safetensors
Test-Path .\runs\smoke\conversion_report.json
Get-Content .\runs\smoke\conversion_report.json

Stop-Transcript
```

After this passes, continue with the real-training procedure in `README.md`.
