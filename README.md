# BanglaBERT → Bangla Masked-Diffusion LM

This is a complete, Windows-compatible research project for adapting the
official 34.9M-parameter
[`csebuetnlp/banglabert_generator`](https://huggingface.co/csebuetnlp/banglabert_generator)
into an absorbing-mask diffusion language model. The default run targets one
RTX 4090 with 24 GB VRAM and stops after 12,000 optimizer updates or 44 total
training hours, whichever comes first.

This is deliberately a small academic experiment. It continues from a
pretrained Bangla masked-language-model generator; it does not train a
language model from scratch. That is what makes useful Bangla completion
possible within a 48 GPU-hour allocation.

## What “conversion” means

The network remains a Hugging Face `ElectraForMaskedLM`. Conversion consists
of:

1. loading an immutable revision of the official BanglaBERT generator;
2. auditing every checkpoint key, tokenizer ID, tensor shape, and tied weight;
3. recording diffusion metadata in the model config;
4. continuing training over mask rates from 0.02 to 1.0 with the MDLM loss;
5. generating with repeated parallel denoising rather than one-pass fill-mask.

For the default checkpoint, **all 34,877,184 parameters are reused**:

| Component | Shape/detail | Parameters | Status |
|---|---|---:|---|
| token/position/type embeddings | vocab 32,000; embedding 768 | 24,972,288 | reused |
| embedding projection | 768 → 256 | 196,864 | reused |
| ELECTRA encoder | 12 layers, hidden 256, 4 heads, FFN 1,024 | 9,477,120 | reused |
| generator prediction transform | 256 → 768 | 198,912 | reused |
| tied decoder + output bias | decoder shares token embeddings | 32,000 untied bias | reused |
| newly initialized layers | none | 0 | none |

The loader refuses missing encoder weights, unexpected non-discriminator
weights, shape mismatches, vocabulary mismatches, incorrect special-token
layout, or an untied output decoder. It writes the complete result to
`conversion_report.json`.

## Diffusion formulation

For each eligible token independently, the forward process is

```text
q(x_t[i] | x_0[i]) = (1 - t) δ(x_0[i]) + t δ([MASK])
t ~ Uniform(0.02, 1.0)
```

`[CLS]`, `[SEP]`, `[PAD]`, and every other special token are never corrupted.
The cumulative corruption schedule is linear: at time `t`, a token is masked
with probability `t`. The default Rao-Blackwellized objective is

```text
L = Σ_i 1(masked_i) × CE(model(x_t)[i], x_0[i]) / t
    -------------------------------------------------
                  number of eligible tokens
```

The model is not explicitly time-conditioned. For an absorbing-mask process,
the visible mask pattern supplies the corruption information and this
time-independent denoiser is the efficient SUBS/MDLM-style parameterization.
Cross-entropy is computed in FP32 even during BF16 training.

Sampling starts with `[MASK]` at every requested output position. At each
step, the model predicts every unresolved position, then commits the
highest-confidence predictions according to a linear reveal schedule. Tokens
are never re-masked. This is a practical monotonic confidence sampler, **not an
exact ancestral reverse-diffusion sampler**.

## First-time research-PC workflow

This is the recommended order for your first use of the university machine:

1. reserve the RTX 4090 and confirm that no other researcher is using it;
2. complete every check in
   [`test-your-pc-first.md`](test-your-pc-first.md);
3. install the isolated project environment;
4. select that environment in VS Code;
5. run the complete two-update smoke test;
6. inspect its checkpoint, generation, evaluation, VRAM, and temperature;
7. record the exact real-run configuration;
8. start the real training process in one VS Code terminal;
9. monitor the GPU and disk from separate terminals;
10. stop only through the `STOP_TRAINING` file or the 44-hour guard;
11. resume from the newest complete checkpoint if interrupted;
12. evaluate and sample before publishing.

Do not skip directly to the real training command. A Python/CUDA mismatch can
otherwise waste the lab booking before producing a single checkpoint.

## Windows 11 + VS Code setup

Use 64-bit Python **3.11** (3.12 is also supported), Git, a current NVIDIA
driver, and VS Code with Microsoft's Python extension. The PyTorch wheel
contains its CUDA runtime; a separate CUDA Toolkit is not required unless you
plan to compile custom CUDA extensions.

First confirm that this works in PowerShell:

```powershell
nvidia-smi
py -3.11 --version
git --version
code --version
```

For a complete hardware, disk, driver, Python, dependency, CUDA, and smoke-test
acceptance procedure, follow
[`test-your-pc-first.md`](test-your-pc-first.md). That document defines the
pass/fail criteria for the research PC.

From a fresh clone:

```powershell
git clone YOUR_REPOSITORY_URL
Set-Location bangla-diffusion-lm
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

The setup script creates `.venv`, installs the official PyTorch 2.11.0 CUDA
12.8 wheel, installs all pinned project dependencies, and checks for an RTX
4090-class GPU, CUDA, and BF16.

In VS Code:

1. run `code .` from the repository root or use **File → Open Folder**;
2. install Microsoft's Python extension if permitted by lab policy;
3. press `Ctrl+Shift+P`;
4. choose **Python: Select Interpreter**;
5. select `C:\ml\bangla-diffusion-lm\.venv\Scripts\python.exe`;
6. open **Terminal → New Terminal**;
7. run `python -c "import sys; print(sys.executable)"`;
8. verify that it prints the `.venv\Scripts\python.exe` path.

Activate the environment in later terminals:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by university policy, do not activate it; replace
`python` below with `.\.venv\Scripts\python.exe`.

## Mandatory preflight

Run this before committing GPU hours:

```powershell
.\scripts\run_smoke_test.ps1
```

It verifies CUDA/BF16, runs unit and integration tests, downloads the pinned
BanglaBERT model, checks the real Wikipedia stream, performs two smoke
updates, saves a checkpoint, reloads the final model, generates text, and
evaluates one mask rate. Smoke output is not expected to be high quality.
Each invocation replaces only the disposable `runs\smoke` directory so that
the preflight can be rerun cleanly; it never removes the real
`runs\banglabert-mdlm` experiment.

The PC passes only if:

- the doctor names the RTX 4090 and reports BF16 support;
- pytest reports every test passed, including the CUDA test;
- the smoke trainer reaches step 2 without NaN, Inf, or out-of-memory;
- `runs\smoke\final\model.safetensors` exists;
- `runs\smoke\conversion_report.json` has no missing or unexpected keys;
- generation prints Bangla text;
- evaluation returns finite JSON metrics.

Check the files:

```powershell
Test-Path .\runs\smoke\final\model.safetensors
Test-Path .\runs\smoke\conversion_report.json
Get-Content .\runs\smoke\conversion_report.json
```

If the CUDA test is skipped, treat that as a failure on the research PC even
if the rest of pytest is green.

You can also audit and save the unchanged diffusion initialization:

```powershell
bangla-diffusion-convert --output converted\banglabert-diffusion-init
```

Inspect `converted\banglabert-diffusion-init\conversion_report.json`. For the
default generator it must report:

```text
conversion_mode: native_generator_full_reuse
parameter_count: 34877184
missing_keys: []
unexpected_keys: []
input_output_embeddings_tied: true
```

## Arrange VS Code for the real run

Keep the repository root open as the VS Code workspace. Create three
PowerShell terminals and rename them from the terminal dropdown:

- **TRAIN** — runs only the training command;
- **GPU-MONITOR** — runs `nvidia-smi` monitoring;
- **CONTROL** — checks disk, checkpoints, logs, and creates the stop file.

In every terminal, confirm:

```powershell
Get-Location
python -c "import sys; print(sys.executable)"
```

The location must be `C:\ml\bangla-diffusion-lm`, and the interpreter must be
the project's `.venv`. Do not run training from `scripts`, `configs`, a
OneDrive folder, or a second clone.

Before starting, create a log folder and record the configuration checksum:

```powershell
New-Item -ItemType Directory -Force .\runs\logs
Get-FileHash .\configs\4090_wikipedia.toml -Algorithm SHA256 |
  Format-List |
  Out-File .\runs\logs\config-sha256.txt

python -m pip freeze |
  Out-File .\runs\logs\installed-packages.txt

nvidia-smi |
  Out-File .\runs\logs\nvidia-smi-before-training.txt
```

These files make the experiment easier to reproduce in a paper or project
report.

## Train on Bangla Wikipedia

The default dataset is the 344 MB `20231101.bn` snapshot from
`wikimedia/wikipedia`. It streams from Hugging Face, reserves 512 documents
for validation, normalizes using BanglaBERT's exact pipeline, filters
low-Bengali records, and packs fixed 128-token sequences without padding.

In the **TRAIN** terminal:

```powershell
$TrainingCommand = @(
  '-m', 'accelerate.commands.launch',
  '--num_processes', '1',
  '--mixed_precision', 'bf16',
  '-m', 'bangla_diffusion.train',
  '--config', 'configs\4090_wikipedia.toml'
)

python @TrainingCommand 2>&1 |
  Tee-Object -FilePath .\runs\logs\training-console.log

if ($LASTEXITCODE -ne 0) {
  throw "Training exited with code $LASTEXITCODE. Read runs\logs\training-console.log"
}
```

The equivalent shorter command is:

```powershell
python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 `
  -m bangla_diffusion.train `
  --config configs\4090_wikipedia.toml
```

Use the logged version for the real experiment.

Default RTX 4090 profile:

| Setting | Value |
|---|---:|
| micro-batch | 32 sequences |
| sequence length | 128 tokens |
| gradient accumulation | 8 |
| effective batch | 256 sequences / 32,768 tokens |
| precision | BF16 model math, FP32 loss |
| gradient checkpointing | off |
| DataLoader workers | 0 |
| learning rate | 3e-5 |
| warmup | 500 updates |
| updates | at most 12,000 |
| time guard | 44 cumulative hours |

`num_workers = 0` is intentional: it is the safest deterministic Windows
default and permits the corruption RNG to be checkpointed exactly. If Task
Manager shows one CPU core saturated while the GPU is underused, try 2
workers. Revert to 0 if worker startup, pickling, memory, or resume behavior
is abnormal.

Gradient checkpointing is off because this small model fits comfortably and
checkpointing costs speed. If measured peak allocation exceeds 20 GiB, first
set batch size to 16 and accumulation to 16. Only then enable
`gradient_checkpointing = true`.

The log includes `updates/s`, `vram_peak`, and reserved VRAM. After 200
updates, estimate remaining time:

```text
remaining hours = (12000 - current_step) / updates_per_second / 3600
```

On an otherwise idle RTX 4090, a reasonable planning range is **0.4–1.5
updates/s** and roughly **3–10 hours** for 12,000 updates. Dataset/network and
deterministic-kernel overhead can make it slower. Treat this as an estimate,
not a benchmark; the 44-hour guard is authoritative.

Expected memory for batch 32 × length 128 is approximately **4–8 GiB
allocated** and **6–10 GiB reserved**. The training log reports the real
number for your exact driver/PyTorch build.

## Monitor and maintain the run

### GPU monitoring

In **GPU-MONITOR**:

```powershell
nvidia-smi -l 2
```

For a persistent CSV log instead:

```powershell
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv -l 30 |
  Tee-Object -FilePath .\runs\logs\gpu-monitor.csv
```

Normal observations:

- one Python training process;
- GPU utilization repeatedly rises during training;
- VRAM remains comfortably below 24 GB;
- `vram_peak` appears in the training log;
- checkpoints appear every 500 optimizer updates;
- validation runs every 500 updates.

Investigate before continuing if utilization stays near zero for several
minutes, memory approaches the full card, the temperature exceeds the lab's
approved range, another user starts a GPU process, disk becomes nearly full,
or the training log stops changing.

### Disk and checkpoint monitoring

In **CONTROL**:

```powershell
Get-PSDrive C
Get-ChildItem .\runs\banglabert-mdlm -Directory |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 10 Name, LastWriteTime

Get-Content .\runs\logs\training-console.log -Tail 30
```

Inspect the newest completed checkpoint:

```powershell
$LatestCheckpoint = Get-ChildItem .\runs\banglabert-mdlm -Directory -Filter 'step-*' |
  Sort-Object {[int]($_.Name -replace 'step-','')} -Descending |
  Select-Object -First 1

$LatestCheckpoint.FullName
Get-Content (Join-Path $LatestCheckpoint.FullName 'trainer_state.json')
Test-Path (Join-Path $LatestCheckpoint.FullName 'model\model.safetensors')
```

Do not rename, move, synchronize, upload, or manually edit a checkpoint while
the trainer is writing it. Wait until the training terminal resumes logging
steps after the save.

### Safe manual stop

Do **not** close VS Code, click the terminal trash icon, sign out, reboot, or
press `Ctrl+C` in the **TRAIN** terminal during normal operation. Those actions
can stop between checkpoints.

To request a clean stop, create the configured stop file from **CONTROL**:

```powershell
New-Item -ItemType File -Path .\STOP_TRAINING -Force
```

The trainer checks this after the current optimizer update. It then saves a
resumable checkpoint if needed, writes `final`, and prints:

```text
Detected STOP_TRAINING; saving step ... and stopping cleanly.
Finished. Final model: runs\banglabert-mdlm\final
```

Wait for that message and the PowerShell prompt to return. Then remove the
stop file before any resume:

```powershell
Remove-Item .\STOP_TRAINING
```

If the process crashes or power is lost, do not delete anything. Resume from
the newest checkpoint whose `trainer_state.json` and
`model\model.safetensors` both exist.

### Daily lab-session checklist

Before each resumed session:

```powershell
Set-Location C:\ml\bangla-diffusion-lm
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
Remove-Item .\STOP_TRAINING -ErrorAction SilentlyContinue
python -m bangla_diffusion.doctor --require-4090
nvidia-smi
Get-PSDrive C
```

Confirm that no one else is using the card and that the machine has no planned
restart. Do not change dependencies, configuration, worker count, model
revision, or dataset settings in the middle of a run.

## Train on local data

Put one Bangla document or paragraph per UTF-8 line in:

```text
data\train_bn.txt
data\validation_bn.txt
```

Then run:

```powershell
python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 `
  -m bangla_diffusion.train `
  --config configs\4090_local.toml
```

JSON Lines is supported by setting `source = "jsonl"` and pointing
`text_column` at the text field. Local training records receive a
deterministic bounded-memory shuffle. Paths in TOML are relative to the
project directory, so always launch commands from the repository root.

## Resume safely

Checkpoints are `runs\banglabert-mdlm\step-N`; the latest three are retained.
First identify the newest complete one:

```powershell
$LatestCheckpoint = Get-ChildItem .\runs\banglabert-mdlm -Directory -Filter 'step-*' |
  Where-Object {
    (Test-Path (Join-Path $_.FullName 'trainer_state.json')) -and
    (Test-Path (Join-Path $_.FullName 'model\model.safetensors'))
  } |
  Sort-Object {[int]($_.Name -replace 'step-','')} -Descending |
  Select-Object -First 1

$LatestCheckpoint.FullName
Get-Content (Join-Path $LatestCheckpoint.FullName 'trainer_state.json')
```

Copy the original TOML and add only `resume_from`. Forward slashes are used
inside TOML to avoid backslash escape problems:

```powershell
Copy-Item .\configs\4090_wikipedia.toml .\configs\4090_wikipedia_resume.toml
$ResumePath = "runs/banglabert-mdlm/$($LatestCheckpoint.Name)"
Add-Content .\configs\4090_wikipedia_resume.toml `
  "resume_from = `"$ResumePath`""
```

The resulting final line looks like:

```toml
resume_from = "runs/banglabert-mdlm/step-6000"
```

Make sure the stop file is absent:

```powershell
Remove-Item .\STOP_TRAINING -ErrorAction SilentlyContinue
```

Then run:

```powershell
python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 `
  -m bangla_diffusion.train `
  --config configs\4090_wikipedia_resume.toml 2>&1 |
  Tee-Object -FilePath .\runs\logs\training-resume-console.log
```

The code restores model,
optimizer, scheduler, mixed-precision scaler, global RNG, corruption RNG, and
cumulative elapsed time. It rejects changed hyperparameters to prevent an
incompatible scheduler or optimizer resume.

Do not change `max_steps`, batch size, accumulation, learning rate, seed,
dataset, source revision, or time limit in the resume copy. If the trainer
reports that the resume config differs, compare it to
`runs\banglabert-mdlm\resolved_config.json` rather than bypassing the check.

One limitation remains: the packed streaming dataset iterator itself is not
serializable, so it restarts at the beginning of its deterministic shuffled
stream. Some data can repeat after a resume. Optimizer progress does not
restart, and the different restored corruption RNG avoids replaying identical
noise.

## Verify a completed training run

Training is complete only after the terminal prints `Finished` and returns to
PowerShell. Verify the expected artifacts:

```powershell
Test-Path .\runs\banglabert-mdlm\final\model.safetensors
Test-Path .\runs\banglabert-mdlm\final\config.json
Test-Path .\runs\banglabert-mdlm\final\tokenizer.json
Test-Path .\runs\banglabert-mdlm\conversion_report.json
Test-Path .\runs\banglabert-mdlm\resolved_config.json

Get-ChildItem .\runs\banglabert-mdlm\final
Get-Content .\runs\banglabert-mdlm\conversion_report.json
Get-Content .\runs\banglabert-mdlm\resolved_config.json
```

All `Test-Path` commands must be `True`. Copy the logs, configuration,
evaluation JSON, selected generations, exact final step, and measured peak
VRAM into your research notes. Do not claim the scheduled 12,000 steps if the
44-hour guard or a manual stop ended earlier; use the actual completed step.

Create checksums before copying or uploading:

```powershell
Get-FileHash .\runs\banglabert-mdlm\final\model.safetensors -Algorithm SHA256 |
  Format-List |
  Out-File .\runs\logs\final-model-sha256.txt

Get-FileHash .\runs\banglabert-mdlm\resolved_config.json -Algorithm SHA256 |
  Format-List |
  Out-File .\runs\logs\resolved-config-sha256.txt
```

## Evaluate

Evaluate reproducibly at fixed corruption rates:

```powershell
bangla-diffusion-evaluate `
  --model runs\banglabert-mdlm\final `
  --config configs\4090_wikipedia.toml `
  --mask-rates 0.15 0.50 0.90 `
  --batches 50 `
  --device cuda `
  --output runs\banglabert-mdlm\evaluation.json
```

This reports masked-token cross-entropy and masked-token accuracy. Compare
against the unadapted output from `bangla-diffusion-convert`; a project result
should show lower loss at medium/high mask rates and improved qualitative
generation.

## Generate

Greedy, reproducible prefix completion:

```powershell
bangla-diffusion-sample `
  --model runs\banglabert-mdlm\final `
  --prompt "বাংলাদেশের ইতিহাসে" `
  --length 64 `
  --steps 64 `
  --temperature 0 `
  --device cuda
```

Diverse generation:

```powershell
bangla-diffusion-sample `
  --model runs\banglabert-mdlm\final `
  --prompt "একদিন সকালে" `
  --length 80 `
  --steps 40 `
  --temperature 0.8 `
  --top-k 50 `
  --seed 7 `
  --device cuda
```

`--device cpu` is supported for debugging. Output length is a fixed token
budget, not an autoregressive maximum. The model is a corpus model, not a chat
assistant, and factual accuracy is not guaranteed.

## Publish to Hugging Face

Training creates a Hugging Face-compatible `final` folder and model card.
Review samples and evaluation first, then edit the card with your name,
measured metrics, dataset details, and limitations.

```powershell
hf auth login
hf upload YOUR_USERNAME/banglabert-masked-diffusion `
  runs\banglabert-mdlm\final .
```

Upload `final`, not `step-N`; checkpoints include optimizer state and are much
larger. The project code is MIT-licensed, but the upstream BanglaBERT model and
normalizer are restricted to non-commercial research under CC BY-NC-SA 4.0.
Keep their attribution and license when publishing.

## Reproducibility

- the source model is pinned to commit
  `6b36cf4fab487a50c1a44d7f12af563c75a9a846`;
- the normalizer is pinned to commit
  `d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9`;
- Python packages are exact-pinned and the Windows PyTorch wheel is pinned;
- dataset shuffle, model, sampling, and corruption have explicit seeds;
- validation resets its private corruption RNG before every evaluation;
- deterministic PyTorch algorithms and cuBLAS workspace configuration are
  enabled by default;
- resolved configuration and transfer details are saved with every run.

Exact bitwise equality is expected only on the same OS, GPU architecture,
PyTorch/CUDA build, configuration, and worker count. Cross-device floating
point results can differ.

## Troubleshooting

### `CUDA is not available`

Run `nvidia-smi`. If that fails, install/update the NVIDIA driver through the
lab administrator. If it works, ensure VS Code selected `.venv`, then rerun
`scripts\setup_windows.ps1`. `bangla-diffusion-doctor` reports a CPU-only
PyTorch install explicitly.

### PowerShell says scripts are disabled

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

This changes policy only for the current PowerShell process.

### `normalizer is not installed`

Rerun:

```powershell
python -m pip install -e ".[banglabert]"
```

`normalizer = "unicode"` is a diagnostic fallback, but it changes preprocessing
from the original BanglaBERT pipeline.

### `Training produced zero batches`

Check UTF-8 encoding, `text_column`, file paths, internet access, and
`min_bengali_fraction`. A local corpus also needs enough tokens to create at
least one full sequence.

### CUDA out of memory

Close other GPU processes. Change batch size 32 → 16 and accumulation 8 → 16.
If necessary, enable gradient checkpointing. Do not reduce sequence length
below 128 for the main reported experiment unless you document the change.

### Loss is NaN or Inf

Do not use FP16 on the 4090; keep BF16. Restore the latest healthy checkpoint,
inspect corpus encoding, reduce learning rate to `2e-5`, and rerun the smoke
test. The trainer stops immediately on a non-finite logged loss.

### Hugging Face download fails

Confirm the lab machine can reach `huggingface.co`. The first run downloads
the model, tokenizer, normalizer source, and dataset metadata. Subsequent runs
use the local cache.

### Generation is repetitive

Two smoke updates cannot improve generation. Compare 32–64 steps, use
temperature 0.7–0.9, and evaluate the full checkpoint. A 12,000-step compact
adaptation is still not equivalent to large-scale generative pretraining.

### `Stop file already exists`

The previous manual stop marker was not removed. If no trainer is currently
running and you really intend to start/resume:

```powershell
Remove-Item .\STOP_TRAINING
```

Never remove it merely to silence the message while another training process
is shutting down.

### VS Code or the PC closed unexpectedly

Reopen the same repository, activate `.venv`, run the doctor, inspect the
newest complete `step-N`, and follow **Resume safely**. Do not start a new run
with the original configuration because it would reload the base model rather
than the checkpoint.

### The CUDA test is skipped

On the target PC this is a failed preflight. Verify the selected interpreter,
the PyTorch CUDA build, and `torch.cuda.is_available()`. Do not begin the real
run until the CUDA test executes and passes.

## Repository layout

```text
bangla-diffusion-lm/
├── configs/
│   ├── 4090_local.toml
│   ├── 4090_wikipedia.toml
│   └── smoke.toml
├── data/
│   └── smoke_bn.txt
├── scripts/
│   ├── run_smoke_test.ps1
│   ├── run_smoke_test.sh
│   ├── setup_4090.sh
│   └── setup_windows.ps1
├── src/bangla_diffusion/
│   ├── config.py
│   ├── convert.py
│   ├── data.py
│   ├── diffusion.py
│   ├── doctor.py
│   ├── evaluate.py
│   ├── model.py
│   ├── normalization.py
│   ├── sample.py
│   └── train.py
├── tests/
├── AUDIT_REPORT.md
├── LICENSE
├── pyproject.toml
├── README.md
├── test-your-pc-first.md
└── requirements.txt
```

## References

- [BanglaBERT paper](https://arxiv.org/abs/2101.00204)
- [official BanglaBERT repository](https://github.com/csebuetnlp/banglabert)
- [official Bangla normalizer](https://github.com/csebuetnlp/normalizer)
- [DiffusionBERT paper and code](https://github.com/Hzfinfdu/Diffusion-BERT)
- [MDLM paper](https://arxiv.org/abs/2406.07524)
- [MDLM reference implementation](https://github.com/kuleshov-group/mdlm)
- [ModernBERT diffusion experiment](https://huggingface.co/johnowhitaker/modernbert-diffusion)

## Complete serial command sheet

This is the condensed command sequence to use in the lab after reading the
explanations above and `test-your-pc-first.md`.

### A. First PowerShell session: inspect and install

Run from the folder containing `bangla-diffusion-lm.zip`:

```powershell
nvidia-smi
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,temperature.gpu,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
Get-PSDrive -PSProvider FileSystem
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,@{Name='RAM_GB';Expression={[math]::Round($_.TotalPhysicalMemory/1GB,1)}}
git --version
py -0p
py -3.11 --version
code --version

New-Item -ItemType Directory -Force C:\ml
Expand-Archive -Path .\bangla-diffusion-lm.zip -DestinationPath C:\ml -Force
Set-Location C:\ml\bangla-diffusion-lm

Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
code .
```

### B. VS Code CONTROL terminal: activate and preflight

```powershell
Set-Location C:\ml\bangla-diffusion-lm
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1

python -c "import sys; print(sys.executable); print(sys.version)"
python -m pip check
python -m bangla_diffusion.doctor --require-4090
python -c "import torch; print('torch=',torch.__version__); print('cuda_build=',torch.version.cuda); print('cuda_available=',torch.cuda.is_available()); print('gpu=',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('vram_gib=',round(torch.cuda.get_device_properties(0).total_memory/1024**3,1) if torch.cuda.is_available() else 0); print('bf16=',torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

.\scripts\run_smoke_test.ps1
Test-Path .\runs\smoke\final\model.safetensors
Test-Path .\runs\smoke\conversion_report.json
Get-Content .\runs\smoke\conversion_report.json

bangla-diffusion-convert --output converted\banglabert-diffusion-init
Get-Content .\converted\banglabert-diffusion-init\conversion_report.json
```

### C. CONTROL terminal: record the real-run environment

```powershell
New-Item -ItemType Directory -Force .\runs\logs
Get-FileHash .\configs\4090_wikipedia.toml -Algorithm SHA256 | Format-List | Out-File .\runs\logs\config-sha256.txt
python -m pip freeze | Out-File .\runs\logs\installed-packages.txt
nvidia-smi | Out-File .\runs\logs\nvidia-smi-before-training.txt
Remove-Item .\STOP_TRAINING -ErrorAction SilentlyContinue
```

### D. TRAIN terminal: start the real run

```powershell
Set-Location C:\ml\bangla-diffusion-lm
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1

python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 `
  -m bangla_diffusion.train `
  --config configs\4090_wikipedia.toml 2>&1 |
  Tee-Object -FilePath .\runs\logs\training-console.log

if ($LASTEXITCODE -ne 0) {
  throw "Training failed. Read runs\logs\training-console.log"
}
```

### E. GPU-MONITOR terminal: monitor while D is running

```powershell
Set-Location C:\ml\bangla-diffusion-lm
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv -l 30 |
  Tee-Object -FilePath .\runs\logs\gpu-monitor.csv
```

Press `Ctrl+C` in **GPU-MONITOR** after training ends.

### F. CONTROL terminal: check progress

```powershell
Get-PSDrive C
Get-Content .\runs\logs\training-console.log -Tail 30

$LatestCheckpoint = Get-ChildItem .\runs\banglabert-mdlm -Directory -Filter 'step-*' |
  Sort-Object {[int]($_.Name -replace 'step-','')} -Descending |
  Select-Object -First 1

$LatestCheckpoint.FullName
Get-Content (Join-Path $LatestCheckpoint.FullName 'trainer_state.json')
Test-Path (Join-Path $LatestCheckpoint.FullName 'model\model.safetensors')
```

### G. CONTROL terminal: request a safe early stop only if needed

```powershell
New-Item -ItemType File -Path .\STOP_TRAINING -Force
```

Wait for `Finished` in **TRAIN**, then:

```powershell
Remove-Item .\STOP_TRAINING
```

### H. Resume after interruption

```powershell
Set-Location C:\ml\bangla-diffusion-lm
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
Remove-Item .\STOP_TRAINING -ErrorAction SilentlyContinue
python -m bangla_diffusion.doctor --require-4090

$LatestCheckpoint = Get-ChildItem .\runs\banglabert-mdlm -Directory -Filter 'step-*' |
  Where-Object {
    (Test-Path (Join-Path $_.FullName 'trainer_state.json')) -and
    (Test-Path (Join-Path $_.FullName 'model\model.safetensors'))
  } |
  Sort-Object {[int]($_.Name -replace 'step-','')} -Descending |
  Select-Object -First 1

Copy-Item .\configs\4090_wikipedia.toml .\configs\4090_wikipedia_resume.toml -Force
$ResumePath = "runs/banglabert-mdlm/$($LatestCheckpoint.Name)"
Add-Content .\configs\4090_wikipedia_resume.toml "resume_from = `"$ResumePath`""

python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 `
  -m bangla_diffusion.train `
  --config configs\4090_wikipedia_resume.toml 2>&1 |
  Tee-Object -FilePath .\runs\logs\training-resume-console.log
```

### I. Verify, evaluate, and generate after training

```powershell
Test-Path .\runs\banglabert-mdlm\final\model.safetensors
Test-Path .\runs\banglabert-mdlm\final\config.json
Test-Path .\runs\banglabert-mdlm\final\tokenizer.json
Get-Content .\runs\banglabert-mdlm\conversion_report.json
Get-Content .\runs\banglabert-mdlm\resolved_config.json

bangla-diffusion-evaluate `
  --model runs\banglabert-mdlm\final `
  --config configs\4090_wikipedia.toml `
  --mask-rates 0.15 0.50 0.90 `
  --batches 50 `
  --device cuda `
  --output runs\banglabert-mdlm\evaluation.json

bangla-diffusion-sample `
  --model runs\banglabert-mdlm\final `
  --prompt "বাংলাদেশের ইতিহাসে" `
  --length 64 `
  --steps 64 `
  --temperature 0 `
  --device cuda

bangla-diffusion-sample `
  --model runs\banglabert-mdlm\final `
  --prompt "একদিন সকালে" `
  --length 80 `
  --steps 40 `
  --temperature 0.8 `
  --top-k 50 `
  --seed 7 `
  --device cuda

Get-FileHash .\runs\banglabert-mdlm\final\model.safetensors -Algorithm SHA256 |
  Format-List |
  Out-File .\runs\logs\final-model-sha256.txt
```

### J. Publish only after reviewing results

```powershell
hf auth login
hf upload YOUR_USERNAME/banglabert-masked-diffusion `
  runs\banglabert-mdlm\final .
```
