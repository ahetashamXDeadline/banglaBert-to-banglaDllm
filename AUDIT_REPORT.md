# Final Readiness Audit

Audit date: 2026-07-23  
Target: Windows 11, VS Code, Python 3.11, NVIDIA RTX 4090 24 GB  
Audited release confidence: **88/100**

The score is not 100 because this audit machine is an Apple-silicon Mac. The
real model, dataset, CPU training, checkpointing, resume, evaluation, and
generation paths were exercised, but Windows/CUDA hardware execution must
still pass `scripts\run_smoke_test.ps1` on the university machine.

## Architecture verdict

The implementation is a mathematically valid MDLM-style, absorbing-mask
continued-training objective:

- forward cumulative schedule: `alpha(t) = 1 - t`;
- corruption: each eligible token independently becomes `[MASK]` with
  probability `t`;
- sampled time: uniform over `[0.02, 1.0]`;
- denoising target: clean token at corrupted positions;
- weight: `1/t`;
- normalization: total eligible tokens in the batch;
- special tokens are ineligible;
- time-independent denoiser: appropriate for this efficient absorbing-mask
  parameterization;
- reverse generation: monotonic linear reveal using model confidence.

The sampler is logically safe and always terminates without masks. It is a
heuristic confidence sampler, not an exact ancestral sampler and not the
DiffusionBERT time-conditioned transition model.

## BanglaBERT conversion verdict

Verified against pinned Hugging Face commit
`6b36cf4fab487a50c1a44d7f12af563c75a9a846`:

- architecture: `ElectraForMaskedLM`;
- parameters: 34,877,184;
- vocabulary: 32,000;
- token embedding size: 768;
- encoder hidden size: 256;
- layers: 12;
- attention heads: 4;
- intermediate size: 1,024;
- maximum positions: 512;
- token IDs: PAD 0, UNK 1, CLS 2, SEP 3, MASK 4;
- input/output embedding shapes: `[32000, 768]`;
- decoder/token embeddings: tied;
- missing keys: none;
- unexpected keys: none;
- mismatched tensors: none;
- newly initialized layers: none.

Every embedding, projection, encoder layer, prediction transform, tied
decoder, and decoder bias is reused. A discriminator ablation is accepted only
when the sole ignored tensors are its discriminator prediction head and the
sole new tensors belong to the MLM head.

## Issues found and fixed

| # | Severity | Issue | Fix |
|---:|---|---|---|
| 1 | critical | Training imported `transformers.set_seed` but passed an Accelerate-only argument, failing before step 1. | Import and call `accelerate.utils.set_seed`. |
| 2 | critical | Accelerate could not infer batch size from the custom `DiffusionBatch` dataclass. | Collator now returns a plain tensor mapping; conversion to the typed batch occurs after device transfer. |
| 3 | critical | Transformers 5 removed `build_inputs_with_special_tokens` from the real tokenizer wrapper. | Explicitly construct BanglaBERT's verified `[CLS] content [SEP]` layout. |
| 4 | high | Forcing one mask into every low-noise sequence biased the intended Bernoulli corruption estimator. | Removed forced corruption; zero-mask batches produce a connected zero loss safely. |
| 5 | high | Conversion accepted unsafe missing/unexpected checkpoint keys. | Strict allow-list enforcement; encoder or embedding omissions are fatal. |
| 6 | high | The source revision was mutable. | Pinned the exact model commit and record resolved revision. |
| 7 | high | Tokenizer vocabulary/layout, embeddings, and tied decoder were not audited. | Added hard runtime checks and detailed conversion report. |
| 8 | high | Validation used `drop_last=True`, which could produce zero batches. | Separate validation loader with `drop_last=False`. |
| 9 | high | Validation corruption changed on every evaluation. | Private seeded collator RNG is reset before evaluation. |
| 10 | high | BF16 logits went directly into cross-entropy. | Loss is always evaluated in FP32. |
| 11 | high | A Windows worker had to pickle a stored normalizer closure. | Construct the normalizer inside `__iter__`; added pickle regression test. |
| 12 | high | Default workers and checkpointing traded reliability/speed for unneeded complexity. | Windows-safe `num_workers=0`; gradient checkpointing off by default. |
| 13 | medium | Logged loss represented only the final micro-batch of an accumulated update. | Log the mean of every contributing micro-batch without per-micro GPU synchronization. |
| 14 | medium | Validation/evaluation averaged batch means and biased a short final batch. | Aggregate losses using eligible/masked-token counts. |
| 15 | medium | Weight-decay exclusion depended on one capitalization pattern. | Exclude biases, all 1-D tensors, and any LayerNorm spelling. |
| 16 | medium | Sampling changed the global PyTorch RNG. | Use a local device-specific generator. |
| 17 | medium | Top-k-renormalized confidence distorted reveal ranking. | Sample from top-k but rank with full-distribution log probability. |
| 18 | medium | Sampling intentionally failed on CPU. | Added `--device auto|cuda|cpu`. |
| 19 | medium | Sampling arguments accepted negative temperature/top-k. | Added explicit validation. |
| 20 | medium | Local data was not shuffled, and derived validation could overlap after inconsistent ordering. | Added deterministic bounded-memory local shuffle and identical derived-split order. |
| 21 | medium | Corruption RNG was not in checkpoints. | Added state protocol and registered the training collator with Accelerate. |
| 22 | medium | Resume permitted silent hyperparameter drift. | Compare against the original resolved config; only `resume_from` may change. |
| 23 | medium | Unsafe/unused `torch.compile` configuration had ambiguous save semantics. | Removed it from configuration and code. |
| 24 | medium | Dependency ranges could resolve to untested combinations. | Exact-pinned runtime/dev packages and PyTorch CUDA wheel. |
| 25 | medium | No native Windows workflow existed. | Added PowerShell setup and full smoke scripts with path-safe commands. |
| 26 | medium | No reproducible evaluation command existed. | Added fixed-mask-rate evaluation CLI and JSON output. |
| 27 | low | No actual memory telemetry was logged. | Added peak allocated/reserved CUDA memory to training logs. |
| 28 | low | Configuration accepted invalid intervals and numerical settings. | Added complete bounds validation. |
| 29 | low | Documentation described Linux as required. | Rewrote README for fresh Windows/VS Code reproduction. |
| 30 | medium | Prefix generation inserted `[SEP]` between the prompt and generated span, turning completion into a segment boundary. | Generate directly after the prompt and keep only the final `[SEP]`. |
| 31 | medium | First-time users had no safe cross-platform way to stop between scheduled checkpoints. | Added a tested `STOP_TRAINING` request that saves resumable state and `final` before exiting. |

## Test evidence

Audited environment:

- macOS Apple silicon;
- Python 3.14.6 used only for the audit harness;
- PyTorch 2.13.0 CPU;
- Transformers 5.14.1;
- Accelerate 1.14.0;
- Datasets 4.8.5;
- Safetensors 0.8.0;
- Pytest 9.1.1.

Results:

- final unified suite: **27 passed, 1 skipped** (including both live
  Hugging Face integration tests);
- skipped test: CUDA BF16 forward/backward (no NVIDIA GPU on audit machine);
- static lint: Ruff passed;
- bytecode compilation: passed;
- dependency consistency: `pip check` passed;
- pinned normalizer install and normalization call: passed;
- real pinned model transfer audit: passed;
- real Bangla Wikipedia stream first-record read: passed;
- real BanglaBERT CPU forward/backward: passed with finite gradients;
- real safetensors save/reload: logits exactly equal on the same CPU;
- real one-update train/evaluate/save: passed;
- real optimizer/model/scheduler/RNG resume to next update: passed;
- real manual stop request at step 1, checkpoint save, and final-model save:
  passed;
- final-model CPU evaluation: passed;
- final-model CPU generation: passed.

Observed two-update CPU test generation:

```text
বাংলাদেশ ও ও বাংলাদেশের জন্য শুভ গুরুত্বপূর্ণ ।
```

This only establishes that the complete generation path yields Bangla tokens;
it is not a quality claim after two updates.

## RTX 4090 defaults

Safest starting point:

| Item | Default |
|---|---:|
| batch size | 32 |
| accumulation | 8 |
| effective batch | 256 |
| sequence length | 128 |
| precision | BF16 |
| FP32 loss | yes |
| checkpointing | off |
| workers | 0 |
| max updates | 12,000 |
| hard time guard | 44 hours |

Estimated VRAM is 4–8 GiB allocated and 6–10 GiB reserved. Expected throughput
is approximately 0.4–1.5 optimizer updates/s, or 3–10 hours for 12,000
updates on an otherwise idle 4090. These are planning estimates; measured
`vram_peak` and `updates/s` after 200 steps supersede them.

## Remaining limitations

1. Windows 11 and RTX 4090 execution were not physically available to this
   audit. The PowerShell smoke test is a release gate.
2. The packed iterable-data cursor restarts on resume. Model/optimizer,
   scheduler, scaler, global RNG, and corruption RNG do resume.
3. The monotonic sampler does not remask and is not an exact reverse process.
4. A short Wikipedia adaptation cannot guarantee consistently coherent,
   factual, or unbiased long-form generation.
5. Generation length plus prompt and special tokens cannot exceed the
   pretrained 512-position limit.
6. Online first-run success depends on Hugging Face, GitHub, and the pinned
   upstream artifacts remaining reachable.
7. Bitwise reproducibility is not promised across OS, GPU, driver, or PyTorch
   builds.
8. Upstream model/normalizer licensing restricts use to non-commercial
   research under CC BY-NC-SA 4.0.

## Required lab acceptance test

From a fresh Windows clone:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
.\scripts\run_smoke_test.ps1
```

Do not start the long run unless every test passes, the doctor names the RTX
4090, CUDA and BF16 pass, and the smoke train/save/load/sample/evaluate commands
complete.

The step-by-step acceptance procedure and go/no-go criteria are in
`test-your-pc-first.md`; the complete VS Code operating runbook is in
`README.md`.

## Optional improvements, not required

- train a larger licensed, diverse Bangla corpus after the project baseline;
- compare against one-pass MLM and the unadapted generator;
- implement exact stateful streaming cursor checkpointing;
- add a remasking or exact ancestral sampler;
- add human evaluation with native Bangla speakers;
- run several seeds and report uncertainty;
- add instruction tuning only after base diffusion adaptation succeeds.
