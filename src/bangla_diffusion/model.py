from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_banglabert_mlm(
    model_name: str,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load BanglaBERT as a masked-LM denoiser and audit every transferred key."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )
    required = {
        "mask_token_id": tokenizer.mask_token_id,
        "cls_token_id": tokenizer.cls_token_id,
        "sep_token_id": tokenizer.sep_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Tokenizer is missing required tokens: {missing}")
    empty_encoding = tokenizer(
        "", add_special_tokens=True, return_attention_mask=False
    )["input_ids"]
    expected_empty = [tokenizer.cls_token_id, tokenizer.sep_token_id]
    if empty_encoding != expected_empty:
        raise RuntimeError(
            "Tokenizer is not compatible with BERT-style [CLS] content [SEP] "
            f"packing: empty encoding={empty_encoding}, expected={expected_empty}"
        )

    model, loading_info = AutoModelForMaskedLM.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=trust_remote_code,
        output_loading_info=True,
    )
    model.tie_weights()

    missing_keys = list(loading_info.get("missing_keys", []))
    unexpected_keys = list(loading_info.get("unexpected_keys", []))
    mismatched_keys = list(loading_info.get("mismatched_keys", []))
    error_messages = list(loading_info.get("error_msgs", []))
    if error_messages or mismatched_keys:
        raise RuntimeError(
            "Checkpoint contains load errors or tensor shape mismatches: "
            f"errors={error_messages}, mismatched={mismatched_keys}"
        )

    architecture = type(model).__name__
    native_generator = architecture == "ElectraForMaskedLM" and not missing_keys
    if native_generator and unexpected_keys:
        raise RuntimeError(
            "Native masked-LM checkpoint had unexpected keys; refusing a partial "
            f"conversion: {unexpected_keys}"
        )
    if not native_generator:
        allowed_missing_prefixes = ("generator_predictions.", "generator_lm_head.")
        unsafe_missing = [
            key
            for key in missing_keys
            if not key.startswith(allowed_missing_prefixes)
        ]
        allowed_unexpected_prefixes = ("discriminator_predictions.",)
        unsafe_unexpected = [
            key
            for key in unexpected_keys
            if not key.startswith(allowed_unexpected_prefixes)
        ]
        if unsafe_missing or unsafe_unexpected:
            raise RuntimeError(
                "Unsafe partial checkpoint conversion. Encoder/embedding weights "
                "must never be missing and only an ELECTRA discriminator head may "
                "be ignored. "
                f"unsafe_missing={unsafe_missing}, "
                f"unsafe_unexpected={unsafe_unexpected}"
            )

    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    if input_embeddings is None or output_embeddings is None:
        raise RuntimeError("Converted model must expose input and output embeddings")
    input_shape = list(input_embeddings.weight.shape)
    output_shape = list(output_embeddings.weight.shape)
    vocab_size = int(model.config.vocab_size)
    if len(tokenizer) != vocab_size or input_shape[0] != vocab_size:
        raise RuntimeError(
            "Tokenizer/model vocabulary mismatch: "
            f"tokenizer={len(tokenizer)}, config={vocab_size}, input={input_shape[0]}"
        )
    if output_shape != input_shape:
        raise RuntimeError(
            f"Input/output embedding shapes differ: {input_shape} vs {output_shape}"
        )
    tied = input_embeddings.weight.data_ptr() == output_embeddings.weight.data_ptr()
    if not tied:
        raise RuntimeError("Masked-LM decoder weight is not tied to token embeddings")

    parameter_groups: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        prefix = ".".join(name.split(".")[:2])
        parameter_groups[prefix] = parameter_groups.get(prefix, 0) + parameter.numel()

    resolved_revision = getattr(model.config, "_commit_hash", None) or revision
    model.config.diffusion_type = "absorbing_mask"
    model.config.diffusion_schedule = "linear"
    model.config.diffusion_objective = "mdlm"
    model.config.source_checkpoint = model_name
    model.config.source_revision = resolved_revision

    report = {
        "source": model_name,
        "requested_revision": revision,
        "resolved_revision": resolved_revision,
        "architecture": architecture,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_length": len(tokenizer),
        "special_token_ids": required,
        "empty_special_token_layout": empty_encoding,
        "config": {
            key: getattr(model.config, key, None)
            for key in (
                "vocab_size",
                "embedding_size",
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "intermediate_size",
                "max_position_embeddings",
            )
        },
        "input_embedding_shape": input_shape,
        "output_embedding_shape": output_shape,
        "input_output_embeddings_tied": tied,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "parameter_groups": parameter_groups,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "mismatched_keys": mismatched_keys,
        "error_msgs": error_messages,
        "reused_layers": (
            "all embeddings, embedding projection, "
            f"{model.config.num_hidden_layers} ELECTRA encoder layers, generator "
            "prediction transform, tied decoder, and decoder bias"
            if native_generator
            else "all ELECTRA embeddings, embedding projection, and encoder layers"
        ),
        "newly_initialized_layers": (
            [] if native_generator else sorted(set(key.split(".")[0] for key in missing_keys))
        ),
        "intentionally_ignored_layers": unexpected_keys,
        "conversion_mode": (
            "native_generator_full_reuse"
            if native_generator
            else "discriminator_encoder_plus_new_mlm_head"
        ),
    }
    return tokenizer, model, report


def save_conversion_report(report: dict[str, Any], output_dir: str | Path) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "conversion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
