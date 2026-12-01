from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch

from .phase2_config import ResolvedPhase2Config, curriculum_stage


MODE_TO_ID = {"random": 0, "low": 1, "span": 2, "suffix": 3}
ID_TO_MODE = {value: key for key, value in MODE_TO_ID.items()}


@dataclass
class CorruptedBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    clean_input_ids: torch.Tensor
    loss_weights: torch.Tensor
    mode_ids: torch.Tensor
    source_ids: torch.Tensor
    segment_ids: torch.Tensor
    mask_rates: torch.Tensor

    def model_inputs(self) -> dict[str, torch.Tensor]:
        return {"input_ids": self.input_ids, "attention_mask": self.attention_mask}


class Phase2MaskingCurriculum:
    def __init__(self, tokenizer, config: ResolvedPhase2Config, seed: int) -> None:
        required = {
            "mask": tokenizer.mask_token_id,
            "cls": tokenizer.cls_token_id,
            "sep": tokenizer.sep_token_id,
            "pad": tokenizer.pad_token_id,
        }
        missing = [key for key, value in required.items() if value is None]
        if missing:
            raise ValueError(f"Tokenizer is missing required tokens: {missing}")
        self.tokenizer = tokenizer
        self.config = config
        self.generator = torch.Generator().manual_seed(int(seed))
        self.mode_counts: Counter[str] = Counter()
        self.target_counts: Counter[str] = Counter()

    def state_dict(self) -> dict:
        return {
            "generator_state": self.generator.get_state(),
            "mode_counts": dict(self.mode_counts),
            "target_counts": dict(self.target_counts),
        }

    def load_state_dict(self, state: dict) -> None:
        self.generator.set_state(state["generator_state"])
        self.mode_counts = Counter(state.get("mode_counts", {}))
        self.target_counts = Counter(state.get("target_counts", {}))

    def _content_mask(self, clean: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        result = attention.bool()
        for token_id in (
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.pad_token_id,
            self.tokenizer.mask_token_id,
        ):
            result &= clean.ne(token_id)
        return result

    def _choice(self, probabilities: dict[str, float]) -> str:
        names = list(probabilities)
        values = torch.tensor([float(probabilities[name]) for name in names])
        index = int(torch.multinomial(values, 1, generator=self.generator).item())
        return names[index]

    def _random_targets(self, eligible: torch.Tensor) -> tuple[torch.Tensor, float]:
        settings = self.config.section("curriculum")
        rate = float(
            torch.empty(1).uniform_(
                float(settings["random_mask_min_rate"]),
                float(settings["random_mask_max_rate"]),
                generator=self.generator,
            ).item()
        )
        selected = torch.rand(eligible.shape, generator=self.generator) < rate
        selected &= eligible.cpu()
        if not selected.any() and eligible.any():
            positions = eligible.nonzero(as_tuple=False).flatten().cpu()
            selected[positions[torch.randint(len(positions), (1,), generator=self.generator)]] = True
        return selected.to(eligible.device), rate

    def _low_targets(self, eligible: torch.Tensor) -> torch.Tensor:
        settings = self.config.section("curriculum")
        counts = settings["low_mask_counts"]
        probs = torch.tensor(settings["low_mask_probabilities"], dtype=torch.float32)
        choice = int(torch.multinomial(probs, 1, generator=self.generator).item())
        requested = int(counts[choice])
        positions = eligible.nonzero(as_tuple=False).flatten()
        selected = torch.zeros_like(eligible)
        if len(positions):
            order = torch.randperm(len(positions), generator=self.generator)[:requested]
            selected[positions.cpu()[order].to(positions.device)] = True
        return selected

    def _span_targets(
        self, eligible: torch.Tensor, segment_ids: torch.Tensor, minimum: int, maximum: int
    ) -> torch.Tensor:
        selected = torch.zeros_like(eligible)
        valid_segments = []
        for segment in torch.unique(segment_ids[eligible]).tolist():
            positions = ((segment_ids == segment) & eligible).nonzero(as_tuple=False).flatten()
            if len(positions) >= minimum:
                valid_segments.append(positions)
        if not valid_segments:
            return self._low_targets(eligible)
        positions = valid_segments[
            int(torch.randint(len(valid_segments), (1,), generator=self.generator).item())
        ]
        length = int(
            torch.randint(minimum, min(maximum, len(positions)) + 1, (1,), generator=self.generator).item()
        )
        start = int(
            torch.randint(0, len(positions) - length + 1, (1,), generator=self.generator).item()
        )
        selected[positions[start : start + length]] = True
        return selected

    def _suffix_targets(
        self,
        clean: torch.Tensor,
        eligible: torch.Tensor,
        segment_ids: torch.Tensor,
        minimum: int,
        maximum: int,
    ) -> torch.Tensor:
        selected = torch.zeros_like(eligible)
        candidates: list[tuple[torch.Tensor, int]] = []
        for segment in torch.unique(segment_ids).tolist():
            if segment <= 0:
                continue
            content_positions = ((segment_ids == segment) & eligible).nonzero(as_tuple=False).flatten()
            sep_positions = (
                (segment_ids == segment) & clean.eq(self.tokenizer.sep_token_id)
            ).nonzero(as_tuple=False).flatten()
            if len(content_positions) >= minimum and len(sep_positions) == 1:
                candidates.append((content_positions, int(sep_positions[0].item())))
        if not candidates:
            return self._span_targets(eligible, segment_ids, 2, min(8, maximum))
        content, sep_position = candidates[
            int(torch.randint(len(candidates), (1,), generator=self.generator).item())
        ]
        length = int(
            torch.randint(minimum, min(maximum, len(content)) + 1, (1,), generator=self.generator).item()
        )
        selected[content[-length:]] = True
        selected[sep_position] = True
        return selected

    def __call__(self, clean_batch: dict[str, torch.Tensor], global_step: int) -> CorruptedBatch:
        clean = clean_batch["input_ids"].clone()
        attention = clean_batch["attention_mask"].clone()
        segments = clean_batch["segment_ids"].clone()
        source_ids = clean_batch["source_id"].clone()
        eligible = self._content_mask(clean, attention)
        stage = curriculum_stage(self.config, global_step)
        probabilities = stage["probabilities"]
        labels = torch.full_like(clean, -100)
        weights = torch.zeros_like(clean, dtype=torch.float32)
        modes = torch.empty(clean.size(0), dtype=torch.long)
        mask_rates = torch.zeros(clean.size(0), dtype=torch.float32)
        noisy = clean.clone()

        for row in range(clean.size(0)):
            mode = self._choice(probabilities)
            row_eligible = eligible[row]
            if mode == "random":
                targets, rate = self._random_targets(row_eligible)
                eligible_count = max(1, int(row_eligible.sum().item()))
                weights[row, targets] = 1.0 / max(rate, 1e-5) / eligible_count
                mask_rates[row] = rate
            elif mode == "low":
                targets = self._low_targets(row_eligible)
                count = max(1, int(targets.sum().item()))
                weights[row, targets] = 1.0 / count
                mask_rates[row] = count / max(1, int(row_eligible.sum().item()))
            elif mode == "span":
                targets = self._span_targets(
                    row_eligible,
                    segments[row],
                    int(stage["span_min"]),
                    int(stage["span_max"]),
                )
                count = max(1, int(targets.sum().item()))
                weights[row, targets] = 1.0 / count
                mask_rates[row] = count / max(1, int(row_eligible.sum().item()))
            elif mode == "suffix":
                targets = self._suffix_targets(
                    clean[row],
                    row_eligible,
                    segments[row],
                    int(stage["suffix_min"]),
                    int(stage["suffix_max"]),
                )
                count = max(1, int(targets.sum().item()))
                weights[row, targets] = 1.0 / count
                mask_rates[row] = count / max(1, int(row_eligible.sum().item()))
            else:
                raise AssertionError(mode)
            labels[row, targets] = clean[row, targets]
            noisy[row, targets] = self.tokenizer.mask_token_id
            modes[row] = MODE_TO_ID[mode]
            self.mode_counts[mode] += 1
            self.target_counts[mode] += int(targets.sum().item())

        return CorruptedBatch(
            input_ids=noisy,
            attention_mask=attention,
            labels=labels,
            clean_input_ids=clean,
            loss_weights=weights,
            mode_ids=modes,
            source_ids=source_ids,
            segment_ids=segments,
            mask_rates=mask_rates,
        )
