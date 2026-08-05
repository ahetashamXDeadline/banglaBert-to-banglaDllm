import pickle

import pytest

torch = pytest.importorskip("torch")

from bangla_diffusion.config import DataConfig  # noqa: E402
from bangla_diffusion.data import LocalRecords, PackedTokenDataset, load_records  # noqa: E402


class TinyTokenizer:
    cls_token_id = 2
    sep_token_id = 3

    def __call__(self, text, **kwargs):
        return {"input_ids": [5 + (ord(char) % 7) for char in text]}

    def build_inputs_with_special_tokens(self, content):
        return [2, *content, 3]


def test_local_packing_shapes_attention_and_windows_pickling(tmp_path):
    data = tmp_path / "bn.txt"
    data.write_text(
        "বাংলা ভাষা একটি সুন্দর ভাষা।\nবাংলাদেশ একটি দেশ।\n",
        encoding="utf-8",
    )
    config = DataConfig(
        source="text",
        train_file=str(data),
        sequence_length=8,
        normalizer="unicode",
        min_bengali_fraction=0.1,
    )
    dataset = PackedTokenDataset(
        LocalRecords(str(data), "text", "text"), TinyTokenizer(), config
    )
    # Windows DataLoader uses spawn and must pickle the dataset.
    pickle.dumps(dataset)
    example = next(iter(dataset))
    assert example["input_ids"].shape == (8,)
    assert example["attention_mask"].tolist() == [1] * 8
    assert example["input_ids"][0].item() == 2
    assert example["input_ids"][-1].item() == 3


@pytest.mark.integration
def test_real_wikipedia_stream():
    import os

    if os.environ.get("RUN_HF_INTEGRATION") != "1":
        pytest.skip("set RUN_HF_INTEGRATION=1 to verify the real dataset")
    records = load_records(
        DataConfig(
            source="hf",
            dataset_name="wikimedia/wikipedia",
            dataset_config="20231101.bn",
            streaming=True,
            shuffle_buffer=0,
        ),
        "train",
    )
    first = next(iter(records))
    assert isinstance(first["text"], str)
    assert len(first["text"]) > 20
