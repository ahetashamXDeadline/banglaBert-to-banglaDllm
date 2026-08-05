import json

import pytest

torch = pytest.importorskip("torch")
accelerate = pytest.importorskip("accelerate")
transformers = pytest.importorskip("transformers")

from bangla_diffusion.config import Config  # noqa: E402
from bangla_diffusion.train import (  # noqa: E402
    _resolved_config,
    _verify_resume_config,
    save_checkpoint,
    train,
)


class TinyTokenizer:
    def save_pretrained(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def test_accelerate_checkpoint_restores_model_optimizer_scheduler(tmp_path):
    engine = accelerate.Accelerator(cpu=True)
    config = transformers.ElectraConfig(
        vocab_size=16,
        embedding_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
    )
    model = transformers.ElectraForMaskedLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.9**step)
    model, optimizer, scheduler = engine.prepare(model, optimizer, scheduler)

    ids = torch.randint(0, 16, (2, 8))
    loss = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.square().mean()
    engine.backward(loss)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    expected = {
        name: parameter.detach().clone()
        for name, parameter in engine.unwrap_model(model).named_parameters()
    }
    expected_lr = scheduler.get_last_lr()[0]

    save_checkpoint(
        engine,
        model,
        TinyTokenizer(),
        tmp_path,
        step=1,
        keep=1,
        elapsed_seconds=12.5,
        data_epoch=0,
        micro_batches_in_epoch=1,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)
    optimizer.param_groups[0]["lr"] = 0.5
    engine.load_state(tmp_path / "step-1")

    for name, parameter in engine.unwrap_model(model).named_parameters():
        assert torch.equal(parameter, expected[name])
    assert scheduler.get_last_lr()[0] == pytest.approx(expected_lr)
    state = json.loads(
        (tmp_path / "step-1" / "trainer_state.json").read_text(encoding="utf-8")
    )
    assert state["completed_steps"] == 1
    assert state["elapsed_training_seconds"] == 12.5
    assert (tmp_path / "step-1" / "model" / "model.safetensors").exists()


def test_resume_rejects_hyperparameter_drift(tmp_path):
    original = Config()
    (tmp_path / "resolved_config.json").write_text(
        json.dumps(_resolved_config(original)), encoding="utf-8"
    )
    resumed = Config()
    resumed.training.resume_from = "step-1"
    _verify_resume_config(resumed, tmp_path)
    resumed.training.learning_rate *= 2
    with pytest.raises(ValueError, match="differs"):
        _verify_resume_config(resumed, tmp_path)


def test_existing_stop_file_refuses_to_start(tmp_path):
    stop_file = tmp_path / "STOP_TRAINING"
    stop_file.touch()
    config = Config()
    config.training.stop_file = str(stop_file)
    config.training.output_dir = str(tmp_path / "run")
    config.training.mixed_precision = "no"
    with pytest.raises(RuntimeError, match="Delete it before"):
        train(config)
