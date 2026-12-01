# BanglaBERT MDLM Phase 2 — 65/25/10 curriculum continuation

This module implements the Phase-2 continuation pipeline:

```text
65% filtered CulturaX Bengali token positions
25% cleaned Bangladesh-news token positions
10% cleaned NCTB-textbook token positions
```

It continues from the protected 12,000-step model weights, but deliberately uses
a fresh optimizer and a fresh 10,000-step scheduler. The data distribution,
corruption curriculum, and scheduler differ from Phase 1, so silently restoring
the old scheduler would be scientifically unsafe.

The full run is never launched by a data-preparation command. The required order
is: install, inspect schemas, build local data, audit, doctor, 500-step pilot,
compare, then explicitly resume toward global step 22,000.

## Added and replaced files

```text
configs/phase2_10k.json
requirements-phase2.txt
docs/README_PHASE2.md
scripts/phase2_data.py
scripts/audit_phase2_data.py
scripts/protect_phase1_baseline.py
scripts/run_phase2_pilot.py
scripts/compare_phase2_results.py
src/bangla_diffusion/phase2_config.py
src/bangla_diffusion/data_manifest.py
src/bangla_diffusion/data_cleaning.py
src/bangla_diffusion/data_quality.py
src/bangla_diffusion/dataset_sources.py
src/bangla_diffusion/deduplication.py
src/bangla_diffusion/packing_phase2.py
src/bangla_diffusion/source_sampler.py
src/bangla_diffusion/masking_curriculum.py
src/bangla_diffusion/phase2_loss.py
src/bangla_diffusion/phase2_metrics.py
src/bangla_diffusion/train_phase2.py
src/bangla_diffusion/evaluate_phase2.py
src/bangla_diffusion/doctor_phase2.py
src/bangla_diffusion/sample.py                 # backward-compatible replacement
tests/test_phase2_config.py
tests/test_data_cleaning.py
tests/test_source_sampler.py
tests/test_masking_curriculum.py
tests/test_sample_eos.py
```

The Phase-1 sampler is preserved alongside it as:

```text
src/bangla_diffusion/sample_phase1_backup.py
```

It does not modify `train.py`, `data.py`, `diffusion.py`, `model.py`, or any
Phase-1 checkpoint.

## 1. Clone and install base dependencies

All Phase-2 modules are integrated directly into this repository:

```powershell
git clone https://github.com/ahetashamXDeadline/banglaBert-to-banglaDllm.git
Set-Location banglaBert-to-banglaDllm
pip install -e ".[dev,banglabert]"
```

## 2. Install the additional Phase-2 dependencies

```powershell
pip install -r .\requirements-phase2.txt
```

The existing project dependencies (`torch`, `transformers`, `datasets`,
`accelerate`, and the BanglaBERT normalizer) are still required.

## 3. Run focused tests and the existing test suite

```powershell
python -m pytest .\tests\test_phase2_config.py .\tests\test_data_cleaning.py .\tests\test_source_sampler.py .\tests\test_masking_curriculum.py .\tests\test_sample_eos.py -q
```

```powershell
python -m pytest -q
```

The focused patch tests should report nine passing tests.

## 4. Set Hugging Face authentication

Accept the gated-access terms for CulturaX and `nahidstaq/bangla-llm-data`, then
set the token for the current PowerShell window:

```powershell
$env:HF_TOKEN = "hf_your_token_here"
```

Confirm that it exists without printing the secret:

```powershell
if ($env:HF_TOKEN) { "HF_TOKEN is set" } else { "HF_TOKEN is missing" }
```

## 5. Protect the 12k baseline

The script copies the complete `step-12000` directory, including its model and
Accelerate state. It never deletes the source checkpoint.

```powershell
python .\scripts\protect_phase1_baseline.py --config .\configs\phase2_10k.json
```

Expected protected path:

```text
runs/banglabert-mdlm/step-12000-baseline/
```

Phase 2 initializes model weights from:

```text
runs/banglabert-mdlm/step-12000-baseline/model/
```

If the protected copy does not exist, the code can fall back to
`runs/banglabert-mdlm/final`, but protecting `step-12000` is preferred.

## 6. Sequence length and token budget

`packing.sequence_length` is `null` in the supplied JSON. This is intentional.
The loader reads the exact Phase-1 sequence length from:

```text
runs/banglabert-mdlm/resolved_config.json
```

It refuses to guess when that file is missing. To set the value manually, edit:

```json
"sequence_length": 256
```

Use the exact value from the original run. The doctor prints:

```text
phase steps × per-device batch × accumulation × sequence length
```

With batch 8, accumulation 16, sequence 256, and 10,000 steps, the run processes
327,680,000 token positions. If the original sequence length was 128, the
reported budget will correctly be 163,840,000 instead.

## 7. Inspect real dataset schemas before filtering

This command samples the current hosted datasets, prints actual columns, and
records sampled news source labels:

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json inspect
```

Review:

```text
data/reports/dataset_schema_report.json
```

Do not continue when the primary news schema does not contain `text`, `source`,
and `meta`, or when `potrika_newspaper` is absent from the sampled source labels.
The code has a configurable fallback adapter for
`zabir-nabil/bangla_newspaper_dataset`; enable it by changing:

```json
"adapter": "fallback"
```

Use only one news adapter in the primary experiment.

## 8. Create immutable local raw snapshots

The source streams are deterministically shuffled before selection. Training
never reads directly from a live Hugging Face stream.

All three sources:

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json snapshot
```

Or one at a time:

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json snapshot --source culturax
```

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json snapshot --source news
```

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json snapshot --source nctb
```

Outputs:

```text
data/raw/culturax/selected_raw.jsonl
data/raw/news/selected_raw.jsonl
data/raw/nctb/selected_raw.jsonl
```

The snapshot stage over-collects CulturaX and news so that filtering and
cross-source deduplication can still reach 135M and 60M unique tokenizer tokens.
NCTB uses its complete hosted split. Every snapshot report records the local
JSONL SHA-256 hash and the exact configured dataset settings; training uses these
local snapshots rather than a changing live stream.

## 9. Normalize and source-filter

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json clean
```

The stage follows this order:

```text
UTF-8 text
→ HTML/script removal
→ whitespace and control repair
→ existing BanglaBERT normalizer
→ paragraph-preserving cleanup
→ source-specific quality checks
```

It writes accepted text to `data/filtered/` and rejected records—with explicit
flags—to `data/manifests/`.

News balancing is applied only when usable publisher/category/year metadata is
available and at least five distinct values have been observed. It does not
invent missing metadata.

## 10. Add evaluation exclusions before deduplication

Place custom evaluation material in:

```text
data/evaluation_exclusions/
```

Supported text-bearing formats are `.txt`, `.md`, `.jsonl`, `.json`, and `.csv`.
Use fields such as `text`, `prompt`, `context`, `passage`, and `answer`.

Include Phase-1 validation examples and every benchmark passage that may later
be used for evaluation. The fixed generation prompts in the central config are
also automatically added to the exclusion index.

## 11. Run exact, paragraph, near, and evaluation-overlap deduplication

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json dedup
```

The preferred survivor order is:

```text
NCTB > Bangladesh news > CulturaX
```

The near-deduplication default is word-level 5-gram MinHash/LSH with threshold
0.85 and 64 permutations. The stage fails when CulturaX or news does not reach
its post-deduplication unique-token target. Increase that source's
`snapshot_overcollect_factor`, delete only that source's generated downstream
artifacts, and rebuild it rather than lowering the quota silently.

Review:

```text
data/reports/deduplication_report.json
```

## 12. Create document-level splits

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json split
```

The default is 99.5% train and 0.5% validation. Group metadata is used when
available; otherwise the complete normalized row/document remains the split
unit. No individual sentence is randomly split.

## 13. Tokenize with the 12k tokenizer

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json tokenize
```

Tokenized documents are stored as compressed Parquet shards with token IDs and
paragraph boundaries. No tokenizer replacement, vocabulary expansion, or
whitespace token counting is used.

## 14. Pack deterministic sequences

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json pack
```

Each packed sample uses:

```text
[CLS] document/segment A [SEP] document/segment B [SEP] ... [PAD]
```

`segment_ids` are stored outside the visible text and allow suffix corruption
to stay within one document segment and supervise only its ending `[SEP]`.
Train and validation indexes are written to:

```text
data/packed/train_index.json
data/packed/validation_index.json
```

## 15. Optional one-command data build

After reviewing the config, this command performs inspect, snapshot, clean,
dedup, split, tokenize, and pack in order:

```powershell
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json all
```

It does not run an audit or start training.

## 16. Generate the required dataset audit

```powershell
python .\scripts\audit_phase2_data.py --config .\configs\phase2_10k.json --manual-samples 500
```

Review all of:

```text
data/reports/phase2_dataset_audit.json
data/reports/phase2_dataset_audit.md
data/reports/phase2_manual_review.csv
```

Label the manual CSV rows with:

```text
PASS
MINOR_NOISE
REJECT
```

Do not start the pilot until random samples from all three sources are acceptable.

## 17. Run the complete preflight

Without checking hosted access again:

```powershell
python -m bangla_diffusion.doctor_phase2 --config .\configs\phase2_10k.json --require-data
```

Also verify gated dataset access:

```powershell
python -m bangla_diffusion.doctor_phase2 --config .\configs\phase2_10k.json --require-data --check-hf-access
```

The doctor checks CUDA, BF16, model/tokenizer compatibility, special-token IDs,
position capacity, packed source coverage, sequence length, effective batch,
and planned token positions.

## 18. Run the 500-update pilot

This wrapper performs baseline evaluation, trains exactly to phase step 500
(global step 12,500), evaluates it, and verifies full-state resume loading:

```powershell
python .\scripts\run_phase2_pilot.py --config .\configs\phase2_10k.json
```

Outputs include:

```text
runs/banglabert-mdlm-phase2-10k/evaluation_step_12000.json
runs/banglabert-mdlm-phase2-10k/step-12500/
runs/banglabert-mdlm-phase2-10k/evaluation_step_12500.json
```

The checkpoint contains model, optimizer, scheduler, scaler where applicable,
PyTorch RNG state, source-sampler state, corruption RNG state, global and phase
steps, config hash, source token counts, and masking-mode counts.

## 19. Compare pilot against baseline

```powershell
python .\scripts\compare_phase2_results.py --config .\configs\phase2_10k.json --baseline .\runs\banglabert-mdlm-phase2-10k\evaluation_step_12000.json --pilot .\runs\banglabert-mdlm-phase2-10k\evaluation_step_12500.json
```

Review:

```text
runs/banglabert-mdlm-phase2-10k/pilot_comparison.md
```

The automatic gate checks single-token forgetting, news/NCTB domain stability,
8-token suffix accuracy, and loops. The configured first stage has 0% suffix
examples, so `[SEP]` production at global step 12,500 is reported as information,
not a hard pass/fail condition. The suffix branch begins at global step 13,000;
termination becomes a real model-selection criterion after that point. The gate is
not a substitute for reading qualitative outputs and the manual data audit.

## 20. Continue the complete run only after pilot approval

Resume the pilot checkpoint toward phase step 10,000/global step 22,000:

```powershell
python -m bangla_diffusion.train_phase2 --config .\configs\phase2_10k.json --resume .\runs\banglabert-mdlm-phase2-10k\step-12500
```

Configured named checkpoints are:

```text
step-12500
step-13000
step-14000
step-16000
step-18000
step-20000
step-21000
step-22000
```

## 21. Stop safely

From another PowerShell window:

```powershell
New-Item -ItemType File -Force .\STOP_PHASE2
```

The trainer saves at the next optimizer boundary and exits. Delete the file
before resuming:

```powershell
Remove-Item .\STOP_PHASE2
```

Resume from the newest saved Phase-2 checkpoint, not from Phase 1.

## 22. Evaluate any checkpoint

Example for global step 14,000:

```powershell
python -m bangla_diffusion.evaluate_phase2 --config .\configs\phase2_10k.json --model .\runs\banglabert-mdlm-phase2-10k\step-14000\model --output .\runs\banglabert-mdlm-phase2-10k\evaluation_step_14000.json --device cuda
```

The report includes:

```text
1/2/4/8/16-token reconstruction
random 15/50/90% corruption
contiguous spans
source-specific validation
suffix token and exact accuracy
SEP production and correct termination
premature/failure-to-terminate rates
distinct-1/2/3
repeated 3/4-gram ratios
maximum repeated phrase count
consecutive-loop detection
fixed qualitative generations
```

## 23. EOS-aware sampling

The replacement remains compatible with the existing text-only `generate()` API.
The CLI also reports whether `[SEP]` was produced:

```powershell
bangla-diffusion-sample --model .\runs\banglabert-mdlm-phase2-10k\step-12500\model --prompt "ঢাকা বাংলাদেশের" --length 32 --steps 32 --temperature 0 --top-k 50 --seed 42 --device cuda
```

Machine-readable output with token IDs:

```powershell
bangla-diffusion-sample --model .\runs\banglabert-mdlm-phase2-10k\step-12500\model --prompt "ঢাকা বাংলাদেশের" --length 32 --steps 32 --temperature 0 --top-k 50 --seed 42 --device cuda --json
```

The sampler forbids `[CLS]`, `[PAD]`, and `[MASK]`, permits `[SEP]`, and stops at
the first generated `[SEP]`. It does not force positions after EOS to be filled.

## Masking curriculum implemented

```text
Global 12,000–13,000
80% ordinary MDLM random masking
15% low masking (usually 1–4 tokens)
 5% contiguous spans
 0% suffix

Global 13,000–20,000
65% ordinary MDLM random masking
20% low masking
10% spans
 5% suffix with ending SEP target

Global 20,000–22,000
55% ordinary MDLM random masking
20% low masking
10% spans
15% suffix with ending SEP target
```

Random MDLM examples retain inverse-corruption weighting. Low/span/suffix
examples use per-example normalized masked cross-entropy, preventing long suffix
examples from dominating only because they contain more targets.

## Known limitations

1. `nahidstaq/bangla-llm-data` exposes a consistent aggregate schema, but its
   `meta` field may not contain publisher/category/year for every Potrika row.
   The pipeline balances only metadata that actually exists and reports what it
   observed.
2. The hosted NCTB dataset currently exposes a `text` field; when book/chapter
   identifiers are absent, complete rows—not complete books—are the strongest
   available split groups.
3. In-memory MinHash/LSH is appropriate for this planned corpus scale but uses
   substantial RAM. Do not disable near deduplication for the primary experiment.
4. The patch was syntax-checked and its nine focused unit tests passed in the
   build environment. A real Hugging Face download, CUDA pilot, and full model
   forward/backward run must be performed on the research PC.
5. Dataset aggregation licences do not necessarily replace the rights attached
   to every original newspaper article. Keep the primary experiment private or
   research-only unless the source terms permit redistribution.
