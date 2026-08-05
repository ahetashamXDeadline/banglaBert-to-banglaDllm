from pathlib import Path

import pytest

from bangla_diffusion.config import load_config
from bangla_diffusion.normalization import bengali_fraction, get_normalizer


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "name", ["configs/4090_wikipedia.toml", "configs/4090_local.toml", "configs/smoke.toml"]
)
def test_shipped_configs_are_valid(name):
    config = load_config(ROOT / name)
    assert config.data.sequence_length >= 64
    assert config.training.per_device_batch_size > 0


def test_unknown_config_key_fails(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[training]\nnot_a_setting = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_config(path)


def test_bengali_fraction():
    assert bengali_fraction("বাংলা ভাষা") > 0.9
    assert bengali_fraction("plain English") == 0.0
    assert bengali_fraction("") == 0.0


def test_unicode_normalizer():
    normalize = get_normalizer("unicode")
    assert normalize("Ａ") == "A"

