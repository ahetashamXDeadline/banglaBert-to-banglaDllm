# Phase-2 plan mapping

This patch follows the supplied research plan with these implementation decisions:

- **Data mix:** fixed 65% CulturaX Bengali, 25% Bangladesh news, 10% NCTB, enforced by observed non-padding token positions.
- **Immutable data:** Hugging Face streams are shuffled deterministically and written to hashed local JSONL snapshots before cleaning or training.
- **Checkpoint safety:** `step-12000` is copied to `step-12000-baseline`; Phase 2 loads its model weights but starts a fresh optimizer and cosine schedule because the data pipeline and objective changed.
- **Sequence length:** automatically read from the Phase-1 resolved config; the patch refuses to guess.
- **Special tokens:** ordinary corruption excludes every special token; suffix corruption supervises only the ending `[SEP]`; generation allows `[SEP]` and stops there.
- **Pilot conflict:** the supplied 12k–13k curriculum has 0% suffix examples, so the 500-step EOS result is informational. EOS becomes a strict selection criterion after suffix training begins at global step 13,000.
- **Validation:** reconstruction, source-domain validation, suffix reconstruction, termination, repetition, qualitative output, and Phase-1 validation (when its packed index is configured) are reported separately.
