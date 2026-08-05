import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from bangla_diffusion.model import load_banglabert_mlm  # noqa: E402


def test_native_generator_checkpoint_roundtrip_and_full_reuse(tmp_path):
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "বাংলা", "ভাষা", "দেশ",
        "ক", "খ", "গ", "ঘ", "ঙ", "চ", "ছ", "জ",
    ]
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.processors import TemplateProcessing

    backend = Tokenizer(
        WordPiece(vocab={token: index for index, token in enumerate(vocab)})
    )
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    config = transformers.ElectraConfig(
        vocab_size=len(vocab),
        embedding_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    original = transformers.ElectraForMaskedLM(config)
    original.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)

    loaded_tokenizer, loaded, report = load_banglabert_mlm(str(tmp_path))
    assert len(loaded_tokenizer) == len(vocab)
    assert report["conversion_mode"] == "native_generator_full_reuse"
    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    assert report["newly_initialized_layers"] == []
    assert report["input_output_embeddings_tied"] is True
    assert torch.equal(
        original.electra.encoder.layer[0].output.dense.weight,
        loaded.electra.encoder.layer[0].output.dense.weight,
    )


@pytest.mark.integration
def test_pinned_real_banglabert_conversion():
    import os

    if os.environ.get("RUN_HF_INTEGRATION") != "1":
        pytest.skip("set RUN_HF_INTEGRATION=1 to verify the real checkpoint")
    _, model, report = load_banglabert_mlm(
        "csebuetnlp/banglabert_generator",
        revision="6b36cf4fab487a50c1a44d7f12af563c75a9a846",
    )
    assert report["parameter_count"] == 34_877_184
    assert report["config"]["vocab_size"] == 32_000
    assert report["config"]["hidden_size"] == 256
    assert report["config"]["num_hidden_layers"] == 12
    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    assert model.get_input_embeddings().weight.shape == (32_000, 768)
