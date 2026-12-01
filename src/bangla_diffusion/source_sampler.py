from __future__ import annotations

from collections import defaultdict
from typing import Iterator

import numpy as np
from torch.utils.data import Sampler

from .packing_phase2 import SOURCE_TO_ID


class TokenProportionalBatchSampler(Sampler[list[int]]):
    """Deterministic source mixing based on observed non-padding token positions."""

    def __init__(
        self,
        *,
        source_ids: np.ndarray,
        nonpad_tokens: np.ndarray,
        proportions: dict[str, float],
        batch_size: int,
        num_batches: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.source_ids = np.asarray(source_ids)
        self.nonpad_tokens = np.asarray(nonpad_tokens)
        self.proportions = {SOURCE_TO_ID[name]: float(value) for name, value in proportions.items()}
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.indices = {
            source_id: np.flatnonzero(self.source_ids == source_id).astype(np.int64)
            for source_id in self.proportions
        }
        empty = [source_id for source_id, values in self.indices.items() if len(values) == 0]
        if empty:
            raise RuntimeError(f"Packed training data is empty for source IDs {empty}")
        self.epochs = {source_id: 0 for source_id in self.proportions}
        self.cursors = {source_id: 0 for source_id in self.proportions}
        self.orders: dict[int, np.ndarray] = {}
        self.observed_tokens = {source_id: 0 for source_id in self.proportions}
        self.global_sample_count = 0
        self.batch_count = 0
        self._regenerate_all()

    def _order(self, source_id: int, epoch: int) -> np.ndarray:
        generator = np.random.default_rng(self.seed + source_id * 100003 + epoch * 1000003)
        return generator.permutation(self.indices[source_id])

    def _regenerate_all(self) -> None:
        for source_id in self.proportions:
            self.orders[source_id] = self._order(source_id, self.epochs[source_id])

    def _next_index(self, source_id: int) -> int:
        order = self.orders[source_id]
        cursor = self.cursors[source_id]
        if cursor >= len(order):
            self.epochs[source_id] += 1
            self.cursors[source_id] = 0
            order = self._order(source_id, self.epochs[source_id])
            self.orders[source_id] = order
            cursor = 0
        index = int(order[cursor])
        self.cursors[source_id] = cursor + 1
        return index

    def _choose_source(self) -> int:
        total = sum(self.observed_tokens.values())
        if total == 0:
            return max(self.proportions, key=self.proportions.get)
        deficits = {
            source_id: proportion * total - self.observed_tokens[source_id]
            for source_id, proportion in self.proportions.items()
        }
        return max(deficits, key=lambda source_id: (deficits[source_id], self.proportions[source_id]))

    def __iter__(self) -> Iterator[list[int]]:
        produced_for_rank = 0
        while produced_for_rank < self.num_batches:
            batch: list[int] = []
            for _ in range(self.batch_size):
                source_id = self._choose_source()
                index = self._next_index(source_id)
                batch.append(index)
                self.observed_tokens[source_id] += int(self.nonpad_tokens[index])
                self.global_sample_count += 1
            current_global_batch = self.batch_count
            self.batch_count += 1
            if current_global_batch % self.world_size != self.rank:
                continue
            produced_for_rank += 1
            yield batch

    def __len__(self) -> int:
        return self.num_batches

    def observed_proportions(self) -> dict[int, float]:
        total = max(1, sum(self.observed_tokens.values()))
        return {key: value / total for key, value in self.observed_tokens.items()}

    def state_dict(self) -> dict:
        return {
            "epochs": self.epochs.copy(),
            "cursors": self.cursors.copy(),
            "observed_tokens": self.observed_tokens.copy(),
            "global_sample_count": self.global_sample_count,
            "batch_count": self.batch_count,
        }

    def load_state_dict(self, state: dict) -> None:
        self.epochs = {int(k): int(v) for k, v in state["epochs"].items()}
        self.cursors = {int(k): int(v) for k, v in state["cursors"].items()}
        self.observed_tokens = {
            int(k): int(v) for k, v in state["observed_tokens"].items()
        }
        self.global_sample_count = int(state.get("global_sample_count", 0))
        self.batch_count = int(state.get("batch_count", 0))
        self._regenerate_all()
