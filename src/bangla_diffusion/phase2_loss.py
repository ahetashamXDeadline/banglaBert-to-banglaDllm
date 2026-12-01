from __future__ import annotations

import torch
import torch.nn.functional as F

from .masking_curriculum import CorruptedBatch


def phase2_loss(logits: torch.Tensor, batch: CorruptedBatch) -> torch.Tensor:
    token_loss = F.cross_entropy(
        logits.float().transpose(1, 2), batch.clean_input_ids, reduction="none"
    )
    per_example = (token_loss * batch.loss_weights.to(token_loss.device)).sum(dim=1)
    return per_example.mean()


@torch.no_grad()
def phase2_batch_metrics(logits: torch.Tensor, batch: CorruptedBatch) -> dict[str, float]:
    mask = batch.labels.ne(-100)
    total = int(mask.sum().item())
    correct = int((logits.argmax(dim=-1).eq(batch.labels) & mask).sum().item())
    top5 = logits.topk(min(5, logits.size(-1)), dim=-1).indices
    top5_correct = int((top5.eq(batch.labels[..., None]).any(dim=-1) & mask).sum().item())
    return {
        "masked_tokens": float(total),
        "top1_correct": float(correct),
        "top5_correct": float(top5_correct),
        "top1_accuracy": correct / max(1, total),
        "top5_accuracy": top5_correct / max(1, total),
    }
