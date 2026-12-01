# BanglaBERT → Bangla Masked Diffusion Language Model (dLLM)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahetashamXDeadline/banglaBert-to-banglaDllm/blob/main/notebooks/bangla_mdlm_colab_showcase.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-banglabert--mdlm--step18000-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Ahetasham/banglabert-mdlm-step18000)
[![CI](https://github.com/ahetashamXDeadline/banglaBert-to-banglaDllm/actions/workflows/ci.yml/badge.svg)](https://github.com/ahetashamXDeadline/banglaBert-to-banglaDllm/actions/workflows/ci.yml)
[![Base Model](https://img.shields.io/badge/Base-csebuetnlp%2Fbanglabert__generator-blue)](https://huggingface.co/csebuetnlp/banglabert_generator)
[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

An experimental, reproducible research project demonstrating how a compact **34.9M-parameter bidirectional Bangla encoder** ([`csebuetnlp/banglabert_generator`](https://huggingface.co/csebuetnlp/banglabert_generator)) can be adapted into an **absorbing-mask discrete diffusion language model (dLLM)** for Bangla text generation and multi-token infilling.

> **Research Scope & Compute Budget:** This is a **proof-of-concept adaptation trained for ~7–8 hours total on a single NVIDIA RTX 4090 (24 GB)** across two phases up to **global step 18,000**. It is not intended to compete with billion-parameter autoregressive LLMs; rather, it demonstrates that MDLM-style diffusion adaptation works end-to-end on a modest Bangla backbone within a tiny academic GPU budget—and illustrates what a **full-week training run** or larger Bangla backbone could unlock.

### Key Highlights

* **Zero-Parameter-Overhead Adaptation:** Reuses **100% of `ElectraForMaskedLM` weights (`34,877,184` parameters)** from `csebuetnlp/banglabert_generator` with strict key, shape, tokenizer, and tied-embedding audits.
* **Two-Phase Curated Training:** Phase 1 on Bangla Wikipedia (`12,000` steps) followed by Phase 2 on a deduplicated **65% CulturaX / 25% Bangladesh News / 10% NCTB Textbooks** curriculum up to **Step 18,000** (`87.2M` Phase-2 token positions).
* **Controllable Iterative Samplers:** Includes a global confidence denoiser, a semi-autoregressive blockwise sampler, and a **Quality-First V2 sampler** that tracks token confidence, margin, entropy, prediction flips, and n-gram repetition for selective remasking.
* **Open & Reproducible:** Released with pinned revisions, unit tests, deterministic evaluation scripts, [Hugging Face weights](https://huggingface.co/Ahetasham/banglabert-mdlm-step18000), and a 2-cell [Google Colab showcase](https://colab.research.google.com/github/ahetashamXDeadline/banglaBert-to-banglaDllm/blob/main/notebooks/bangla_mdlm_colab_showcase.ipynb).

---

## Motivation & Scientific Context

Recent breakthroughs in discrete diffusion have shown that non-autoregressive masked diffusion models can rival or complement causal autoregressive (AR) language models:

* **LLaDA** ([Nie et al., 2025](https://arxiv.org/abs/2502.09992)) proved that masked discrete diffusion scales to 8B parameters for general reasoning, in-context learning, and bidirectional tasks without causal attention.
* **MDLM** ([Sahoo et al., 2024](https://arxiv.org/abs/2406.07524)) showed that a clean Rao-Blackwellized absorbing-mask variational objective reduces discrete diffusion training to a time-weighted masked language modeling (MLM) loss.
* **SEDD** ([Lou et al., 2024](https://arxiv.org/abs/2310.16834)) and **DiffusionBERT** ([He et al., 2023](https://arxiv.org/abs/2211.15029)) established strong discrete diffusion formulations and the value of initializing from pretrained BERT-style denoisers.
* **DiffuLLaMA / DiffuGPT** ([Gong et al., 2025](https://arxiv.org/abs/2410.17891)) demonstrated that continual adaptation of pretrained backbones avoids the prohibitive cost of training diffusion LMs from scratch.

For low- and mid-resource languages such as **Bangla**, training a large diffusion LLM from scratch is computationally out of reach for most academic labs. Instead, this project tests whether **BanglaBERT's pretrained 34.9M MLM generator** ([Bhattacharjee et al., 2022](https://arxiv.org/abs/2101.00204))—which already has bidirectional attention and a 32,000-token Bangla WordPiece vocabulary—can be converted into a working **Bangla Masked Diffusion LM** in under 8 GPU-hours.

---

## What "Conversion" Means

```text
csebuetnlp/banglabert_generator (34.9M ElectraForMaskedLM, 100% weight reuse)
   │
   ├─► Phase 1 (Steps 0 → 12,000): Bangla Wikipedia MDLM (linear t ∈ [0.02, 1.0], 1/t CE)
   │
   ├─► Phase 2 (Steps 12,000 → 18,000): 65% CulturaX · 25% News · 10% NCTB (MinHash dedup + span/suffix curriculum)
   │
   └─► Step-18,000 Checkpoint (Hugging Face: Ahetasham/banglabert-mdlm-step18000)
          ├── Global Confidence Sampler      (sample.py)
          ├── Blockwise V1 Sampler           (sample_blockwise.py)
          └── Quality-First V2 Sampler       (sample_blockwise_v2.py)
```

The network remains a standard Hugging Face `ElectraForMaskedLM` architecture (`34,877,184` parameters), with **100% parameter reuse and zero newly initialized layers**:

| Component | Shape / Configuration | Parameters | Status |
|---|---|---:|---|
| Token / position / type embeddings | Vocab `32,000`, embedding `768` | 24,972,288 | Reused |
| Embedding projection | `768 → 256` | 196,864 | Reused |
| ELECTRA encoder | 12 layers, hidden `256`, 4 heads, FFN `1,024` | 9,477,120 | Reused |
| Generator prediction transform | `256 → 768` | 198,912 | Reused |
| Tied LM head + output bias | Tied to input token embeddings | 32,000 bias | Reused |

Strict load-time checks in [`src/bangla_diffusion/model.py`](src/bangla_diffusion/model.py) reject missing encoder weights, unexpected non-discriminator keys, vocabulary mismatches, or untied embeddings, logging full verification metadata to `conversion_report.json`.

### Absorbing-Mask Diffusion Objective (MDLM)

For each eligible (non-special) token in a sequence $x_0$, the linear forward corruption process at noise level $t \sim \mathrm{Uniform}(0.02, 1.0)$ independently replaces tokens with `[MASK]`:

$$q(x_t[i] \mid x_0[i]) = (1 - t)\,\delta(x_0[i]) + t\,\delta(\texttt{[MASK]})$$

Special tokens (`[CLS]`, `[SEP]`, `[PAD]`) are never masked during ordinary corruption. Training minimizes the FP32 Rao-Blackwellized MDLM objective:

$$\mathcal{L} = \frac{\sum_i \mathbf{1}[\text{masked}_i] \cdot \mathrm{CE}\!\left(f_\theta(x_t)_i,\, x_0[i]\right) / t}{\text{number of eligible tokens}}$$

Following MDLM's absorbing-state parameterization, the denoiser is not explicitly time-conditioned; the visible `[MASK]` density in $x_t$ carries the noise level.

### Iterative Denoising Samplers

| Sampler | Module | Decoding Strategy | Controllability Signals |
|---|---|---|---|
| **Global Confidence** | [`sample.py`](src/bangla_diffusion/sample.py) | Linear unmasking over full target window | `length`, `steps`, `temperature`, `top_k`, `seed` |
| **Blockwise V1** | [`sample_blockwise.py`](src/bangla_diffusion/sample_blockwise.py) | Semi-autoregressive block generation with immutable prefix | `block_size`, `blocks`, `steps_per_block`, repetition metrics |
| **Quality-First V2** | [`sample_blockwise_v2.py`](src/bangla_diffusion/sample_blockwise_v2.py) | Adaptive remasking & refinement per block | Confidence, top-1/top-2 margin, entropy, flip rate, n-gram repetition, NFE budget |

#### Observed Non-Autoregressive Denoising Trajectory (`step-18000`)

Unlike causal models that decode strictly left-to-right, the model fills confident anchors (including sentence-final punctuation and verbs) across positions and resolves middle tokens iteratively:

```text
Prompt : বাংলা ভাষা আমাদের  (12 masked positions, 12 steps, greedy)
Step 01: [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] ।
Step 02: মাতৃভাষা [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] ।
Step 04: মাতৃভাষা । [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] হবে ।
Step 06: মাতৃভাষা । তাই [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] করতে হবে ।
Step 08: মাতৃভাষা । তাই আমাদের মাতৃভাষা [MASK] [MASK] [MASK] [MASK] করতে হবে ।
Step 12: মাতৃভাষা । তাই আমাদের মাতৃভাষা বাংলা । তাই চিন্তা করতে হবে ।
```

---

## Training Summary (~7–8 Hours on 1× RTX 4090)

| Phase | Steps | Corpus & Mixture | Key Settings | Outcome |
|---|---:|---|---|---|
| **Phase 1** | 0 → 12,000 | `wikimedia/wikipedia` (`20231101.bn`) | `seq_len=128`, eff. batch `256`, `lr=3e-5`, `bf16` (~2.5–3h) | `val_loss=4.3644`, `val_masked_acc=0.2317` |
| **Phase 2** | 12,000 → **18,000** | 65% `uonlp/CulturaX` (`bn`), 25% Bangladesh News, 10% `Bangla-TextBook` (NCTB) | MinHash + exact dedup, curriculum (`random`/`low`/`span`/`suffix`), `seq_len=128`, eff. batch `128`, `lr=1e-5` (~3.56h, 87.2M Phase-2 tokens) | **Selected checkpoint:** `loss=4.1352`, `masked_top1=0.2156`, `masked_top5=0.3528` |

> **Why Step 18,000?** Training was also continued to step 22,000, where diagnostics showed a plateau and slight template drift. We release and showcase **Step 18,000**, which matched or outperformed Step 22,000 on both single-mask MRR (`0.4592` vs. `0.4533`) and simultaneous multi-mask MRR (`0.3338` vs. `0.3267`) and mean gold probability.

---

## Diagnostic Results (Step 18,000 vs. Unadapted BanglaBERT)

### Cloze & Multi-Mask Diagnostics

Evaluated with [`scripts/compare_checkpoint_cloze.py`](scripts/compare_checkpoint_cloze.py) (29 compatible single-mask prompts) and [`scripts/compare_checkpoint_multimask.py`](scripts/compare_checkpoint_multimask.py) (30 multi-mask prompts, one-pass):

| Benchmark | Metric | `csebuetnlp/banglabert_generator` | **Step 18,000 (Ours)** |
|---|---|---:|---:|
| Single-Mask Cloze (29 prompts) | Top-1 Accuracy | 34.48% (10/29) | **37.93% (11/29)** |
| Single-Mask Cloze (`n=5` science) | Science Subset Accuracy | 40.00% (2/5) | **60.00% (3/5)** |
| Single-Mask Cloze (29 prompts) | Mean Reciprocal Rank (MRR) | 0.4521 | **0.4592** |
| Multi-Mask Cloze (30 prompts, 1-pass) | Exact Match | 3.33% (1/30) | **10.00% (3/30)** |
| Multi-Mask Cloze (30 prompts, 1-pass) | Mean Gold Geometric Prob | 0.0332 | **0.0399** |

### Sample Qualitative Outputs (Step 18,000, Greedy 10-Token Continuation)

From our logged step-18,000 generation tests:

* **Prompt:** `ঢাকা হলো` → `একটি শহর । যা দেশের জনসংখ্যাকে প্রভাবিত করে ।`
* **Prompt:** `বাংলা ভাষা আমাদের` → `মাতৃভাষা । তাই আমরা বাংলা ভাষা ব্যবহার করতে চাই ।`
* **Prompt:** `শিক্ষা মানুষের` → `জীবন, জীবিকা ও জীবনোন্নয়নে সাহায্য করে ।`
* **Prompt:** `পদ্মা নদী বাংলাদেশের` → `অর্থনৈতিক ও সামাজিক অবস্থার উন্নয়নে গুরুত্বপূর্ণ ভূমিকা পালন করে ।`

### Honest Limitations

* **Short Coherent Horizon:** Because the model is only 34.9M parameters trained for ~7–8 hours (`seq_len=128`), 10–20 token continuations are locally grammatical, whereas longer generations (30+ tokens) often repeat formal phrases (e.g., `গুরুত্বপূর্ণ ভূমিকা পালন করে`, `নিশ্চিত করতে হবে`).
* **Continuation Model, Not Instruct/QA:** It handles cloze completion and short Bangla continuation, not direct question answering or arithmetic reasoning.
* **Diagnostic Scale:** The cloze comparisons above are small handcrafted diagnostic sets (`29` and `30` prompts), not a full held-out perplexity/BLEU benchmark.
* **Full-Week Scaling Outlook:** This 7–8h proof-of-concept shows the MDLM conversion objective works cleanly; scaling to a **full-week training budget** with a larger Bangla backbone, longer context (`seq_len=512`), stricter n-gram corpus filtering, and span-corruption schedules (detailed in [`docs/FUTURE_SCOPE.md`](docs/FUTURE_SCOPE.md)) is a direct next step toward fluent long-form Bangla diffusion generation. See also [`docs/PROJECT_LEARNINGS.md`](docs/PROJECT_LEARNINGS.md).

---

## Inference Showcase (Google Colab & Hugging Face)

Try the **Step 18,000** checkpoint directly in your browser without a local GPU using our interactive Colab notebook:

* **Colab Notebook:** [`notebooks/bangla_mdlm_colab_showcase.ipynb`](notebooks/bangla_mdlm_colab_showcase.ipynb) ([Open in Colab](https://colab.research.google.com/github/ahetashamXDeadline/banglaBert-to-banglaDllm/blob/main/notebooks/bangla_mdlm_colab_showcase.ipynb))
* **Hugging Face Model:** [`Ahetasham/banglabert-mdlm-step18000`](https://huggingface.co/Ahetasham/banglabert-mdlm-step18000)

### Quick Local Inference (From Hugging Face or Local Checkpoint)

```bash
pip install -e ".[dev,banglabert]"
```

Run iterative confidence-based generation:

```bash
bangla-diffusion-sample \
  --model Ahetasham/banglabert-mdlm-step18000 \
  --prompt "বাংলা ভাষা আমাদের" \
  --length 16 \
  --steps 16 \
  --temperature 0.0 \
  --device cuda
```

Run the **Quality-First Blockwise V2** sampler with adaptive remasking:

```bash
bangla-diffusion-sample-v2 \
  --model Ahetasham/banglabert-mdlm-step18000 \
  --prompt "বাংলাদেশের কৃষি" \
  --block-size 10 \
  --blocks 3 \
  --steps-per-block 10 \
  --quality-first \
  --device cuda
```

---

## Reproducing Training From Scratch

### 1. Environment Setup

**Windows 11 (PowerShell, RTX 4090 / CUDA 12.8):**

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

**Linux (RTX 4090):**

```bash
bash scripts/setup_4090.sh
```

**Preflight & Smoke Test (2 optimizer updates on `data/smoke_bn.txt`):**

```powershell
.\scripts\run_smoke_test.ps1
```

Or on Linux:

```bash
bash scripts/run_smoke_test.sh
```

### 2. Phase 1: Bangla Wikipedia MDLM Adaptation (Steps 0 → 12,000)

```powershell
python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 `
  -m bangla_diffusion.train --config configs/4090_wikipedia.toml
```

### 3. Phase 2: 65/25/10 Multi-Domain Curriculum Continuation (Steps 12,000 → 18,000+)

See [`docs/README_PHASE2.md`](docs/README_PHASE2.md) for the full step-by-step data snapshot, deduplication, audit, pilot gate, and resume commands:

```powershell
pip install -r .\requirements-phase2.txt
python .\scripts\protect_phase1_baseline.py --config .\configs\phase2_10k.json
python .\scripts\phase2_data.py --config .\configs\phase2_10k.json --step all
python -m bangla_diffusion.doctor_phase2 --config .\configs\phase2_10k.json --require-cuda
python -m bangla_diffusion.train_phase2 --config .\configs\phase2_10k.json
```

### 4. Reproducible Evaluation Scripts

```bash
python scripts/compare_checkpoint_cloze.py \
  --model original=csebuetnlp/banglabert_generator \
  --model step18k=runs/banglabert-mdlm-phase2-10k/step-18000/model

python scripts/compare_checkpoint_multimask.py \
  --model original=csebuetnlp/banglabert_generator \
  --model step18k=runs/banglabert-mdlm-phase2-10k/step-18000/model
```

### 5. Running the Test Suite

```bash
python -m pytest -ra
python -m unittest discover -s tests -p "test_sample_blockwise*.py" -v
```

### 6. Hosting the Step-18000 Model on Hugging Face

```bash
hf auth login
hf upload Ahetasham/banglabert-mdlm-step18000 hf_export/step-18000 .
```

---

## Repository Layout & Documentation

```text
banglaBert-to-banglaDllm/
├── .github/workflows/ci.yml  # Automated unit test matrix (Python 3.11 & 3.12)
├── configs/                  # Training configs (smoke, Phase 1 Wikipedia/local, Phase 2 JSON)
├── data/
│   └── smoke_bn.txt          # Minimal Bangla corpus for reproducible 2-step smoke tests
├── docs/                     # Audit, Phase 2 guide, empirical learnings, and roadmap
├── notebooks/
│   └── bangla_mdlm_colab_showcase.ipynb  # Google Colab inference & denoising demo
├── scripts/                  # Setup, smoke tests, Phase 2 data prep, and comparison tools
├── src/bangla_diffusion/     # Core package (conversion, MDLM training, curriculum, V1/V2 samplers)
├── tests/                    # Unit & integration tests
├── pyproject.toml
├── requirements.txt
└── requirements-phase2.txt
```

| Document | Purpose |
|---|---|
| [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) | Mathematical & implementation audit of MDLM objective, weight reuse, and numerical stability |
| [`docs/README_PHASE2.md`](docs/README_PHASE2.md) | Complete Phase-2 data snapshot, MinHash deduplication, pilot gate, and training runbook |
| [`docs/DESIGN_MAPPING_PHASE2.md`](docs/DESIGN_MAPPING_PHASE2.md) | Design decisions mapping Phase-2 curriculum and checkpoint isolation |
| [`docs/PROJECT_LEARNINGS.md`](docs/PROJECT_LEARNINGS.md) | 23 empirical findings (including negative SFT results, template bias, and plateau analysis) |
| [`docs/FUTURE_SCOPE.md`](docs/FUTURE_SCOPE.md) | Roadmap for held-out span benchmarks, corpus balancing, adaptive test-time compute, and scaling |
| [`docs/test-your-pc-first.md`](docs/test-your-pc-first.md) | Hardware, CUDA/BF16, and smoke-test acceptance checklist |

---

## References

If you build on this project, please cite the foundational works that enabled it:

* **LLaDA:** Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., & Li, C. (2025). *Large Language Diffusion Models*. [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)
* **MDLM:** Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J. T., Rush, A., & Kuleshov, V. (2024). *Simple and Effective Masked Diffusion Language Models*. NeurIPS 2024. [arXiv:2406.07524](https://arxiv.org/abs/2406.07524)
* **DiffuLLaMA:** Gong, S., Agarwal, S., Zhang, Y., Ye, J., Zheng, L., Li, M., An, C., Zhao, P., Bi, W., Han, J., Peng, H., & Kong, L. (2025). *Scaling Diffusion Language Models via Adaptation from Autoregressive Models*. ICLR 2025. [arXiv:2410.17891](https://arxiv.org/abs/2410.17891)
* **SEDD:** Lou, A., Meng, C., & Ermon, S. (2024). *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*. ICML 2024. [arXiv:2310.16834](https://arxiv.org/abs/2310.16834)
* **DiffusionBERT:** He, Z., Sun, T., Tang, Q., Wang, K., Huang, X., & Qiu, X. (2023). *DiffusionBERT: Improving Generative Masked Language Models with Diffusion Models*. ACL 2023. [arXiv:2211.15029](https://arxiv.org/abs/2211.15029)
* **BanglaBERT:** Bhattacharjee, A., Hasan, T., Ahmad, W. U., Samin, K., Islam, M. S., Iqbal, A., Rahman, M. S., & Shahriyar, R. (2022). *BanglaBERT: Language Model Pretraining and Benchmarks for Low-Resource Language Understanding Evaluation in Bangla*. Findings of NAACL 2022. [arXiv:2101.00204](https://arxiv.org/abs/2101.00204)

---

## License & Attribution

* **Repository Code:** Released under the [MIT License](LICENSE).
* **Model Weights & Normalizer:** Derived from [`csebuetnlp/banglabert_generator`](https://huggingface.co/csebuetnlp/banglabert_generator) and [`csebuetnlp/normalizer`](https://github.com/csebuetnlp/normalizer), which are licensed under **CC BY-NC-SA 4.0** (non-commercial research use; attribution and share-alike terms apply to published checkpoints).

## Citing This Project

```bibtex
@misc{shifat2026banglamdlm,
  author       = {Ahetasham Shifat},
  title        = {BanglaBERT to Bangla Masked Diffusion Language Model},
  year         = {2026},
  howpublished = {\url{https://github.com/ahetashamXDeadline/banglaBert-to-banglaDllm}},
  note         = {Step-18000 checkpoint hosted at \url{https://huggingface.co/Ahetasham/banglabert-mdlm-step18000}}
}
```
