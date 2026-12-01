import numpy as np

from bangla_diffusion.source_sampler import TokenProportionalBatchSampler


def test_sampler_tracks_token_proportions():
    source_ids = np.array([0] * 50 + [1] * 50 + [2] * 50)
    nonpad = np.array([100] * 150)
    sampler = TokenProportionalBatchSampler(
        source_ids=source_ids,
        nonpad_tokens=nonpad,
        proportions={"culturax": 0.65, "news": 0.25, "nctb": 0.10},
        batch_size=8,
        num_batches=100,
        seed=7,
    )
    list(iter(sampler))
    observed = sampler.observed_proportions()
    assert abs(observed[0] - 0.65) < 0.03
    assert abs(observed[1] - 0.25) < 0.03
    assert abs(observed[2] - 0.10) < 0.03


def test_sampler_state_roundtrip():
    ids = np.array([0, 0, 1, 1, 2, 2])
    nonpad = np.array([10] * 6)
    first = TokenProportionalBatchSampler(
        source_ids=ids,
        nonpad_tokens=nonpad,
        proportions={"culturax": 0.65, "news": 0.25, "nctb": 0.10},
        batch_size=2,
        num_batches=2,
        seed=3,
    )
    next(iter(first))
    state = first.state_dict()
    second = TokenProportionalBatchSampler(
        source_ids=ids,
        nonpad_tokens=nonpad,
        proportions={"culturax": 0.65, "news": 0.25, "nctb": 0.10},
        batch_size=2,
        num_batches=2,
        seed=3,
    )
    second.load_state_dict(state)
    assert second.state_dict()["observed_tokens"] == state["observed_tokens"]
