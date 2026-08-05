from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class DiffusionBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    clean_input_ids: torch.Tensor
    mask_rates: torch.Tensor
    eligible_mask: torch.Tensor

    def to(self, device: torch.device | str) -> "DiffusionBatch":
        return DiffusionBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            labels=self.labels.to(device),
            clean_input_ids=self.clean_input_ids.to(device),
            mask_rates=self.mask_rates.to(device),
            eligible_mask=self.eligible_mask.to(device),
        )

    def model_inputs(self) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
        }


class MaskedDiffusionCollator:
    def __init__(
        self,
        tokenizer: Any,
        min_mask_rate: float = 0.02,
        max_mask_rate: float = 1.0,
        *,
        seed: int = 42,
        fixed_mask_rate: float | None = None,
    ) -> None:
        if tokenizer.mask_token_id is None:
            raise ValueError("The tokenizer must define mask_token_id")
        self.tokenizer = tokenizer
        self.min_mask_rate = min_mask_rate
        self.max_mask_rate = max_mask_rate
        if not 0.0 < min_mask_rate <= max_mask_rate <= 1.0:
            raise ValueError("Mask rates must satisfy 0 < min <= max <= 1")
        if fixed_mask_rate is not None and not 0.0 < fixed_mask_rate <= 1.0:
            raise ValueError("fixed_mask_rate must satisfy 0 < rate <= 1")
        self.seed = seed
        self.fixed_mask_rate = fixed_mask_rate
        self.generator = torch.Generator().manual_seed(seed)
        self.special_ids = set(tokenizer.all_special_ids)

    def reset(self) -> None:
        """Reset corruption randomness, making repeated validation identical."""
        self.generator.manual_seed(self.seed)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"generator_state": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.generator.set_state(state["generator_state"])

    def __call__(
        self, examples: list[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        clean = torch.stack([example["input_ids"] for example in examples])
        attention = torch.stack([example["attention_mask"] for example in examples])
        eligible = attention.bool()
        for token_id in self.special_ids:
            eligible &= clean.ne(token_id)

        batch_size = clean.size(0)
        if self.fixed_mask_rate is None:
            rates = torch.empty(batch_size).uniform_(
                self.min_mask_rate, self.max_mask_rate, generator=self.generator
            )
        else:
            rates = torch.full((batch_size,), self.fixed_mask_rate)
        sampled = (
            torch.rand(clean.shape, generator=self.generator, dtype=torch.float32)
            < rates[:, None]
        )
        masked = sampled & eligible

        noisy = clean.clone()
        noisy[masked] = self.tokenizer.mask_token_id
        labels = clean.masked_fill(~masked, -100)
        # Accelerate's DataLoader needs a plain mapping to infer batch size and
        # move tensors to the device.
        return {
            "input_ids": noisy,
            "attention_mask": attention,
            "labels": labels,
            "clean_input_ids": clean,
            "mask_rates": rates,
            "eligible_mask": eligible,
        }


def as_diffusion_batch(
    value: DiffusionBatch | dict[str, torch.Tensor],
) -> DiffusionBatch:
    return value if isinstance(value, DiffusionBatch) else DiffusionBatch(**value)


def diffusion_loss(
    logits: torch.Tensor,
    batch: DiffusionBatch,
    objective: str = "mdlm",
) -> torch.Tensor:
    """Compute masked CE or the continuous-time MDLM Rao-Blackwellized loss."""
    token_loss = F.cross_entropy(
        logits.float().transpose(1, 2), batch.clean_input_ids, reduction="none"
    )
    masked = batch.labels.ne(-100)
    if objective == "masked_ce":
        count = masked.sum()
        return (token_loss * masked).sum() / count.clamp_min(1)
    if objective != "mdlm":
        raise ValueError(f"Unknown objective: {objective}")

    weights = batch.mask_rates.clamp_min(1e-5).reciprocal()[:, None]
    weighted = token_loss * masked * weights
    denominator = batch.eligible_mask.sum().clamp_min(1)
    return weighted.sum() / denominator


@torch.no_grad()
def masked_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> tuple[int, int]:
    mask = labels.ne(-100)
    correct = logits.argmax(dim=-1).eq(labels) & mask
    return int(correct.sum().item()), int(mask.sum().item())
