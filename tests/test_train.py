import json

import pytest
from conftest import ROOT

from llama_finetune.config import load_config
from llama_finetune.train import main, steps_per_epoch, total_steps, train

pytest.importorskip("peft")


def tiny_config(tiny_llama, tmp_path, *extra):
    return load_config(
        ROOT / "configs" / "default.yaml",
        [
            f"model_name={tiny_llama}",
            f"dataset={ROOT / 'data' / 'sample.jsonl'}",
            f"output_dir={tmp_path / 'run'}",
            "per_device_train_batch_size=4",
            "gradient_accumulation_steps=1",
            "learning_rate=0.02",
            "logging_steps=1",
            "eval_steps=1000",
            "save_steps=1000",
            "lora_r=4",
            "lora_alpha=8",
            "gradient_checkpointing=false",
            *extra,
        ],
    )


def test_step_counts():
    cfg = load_config(overrides=["per_device_train_batch_size=4", "gradient_accumulation_steps=2"])
    assert steps_per_epoch(cfg, 22) == 3  # 22 examples in batches of 8
    assert total_steps(cfg.__class__(**{**cfg.to_dict(), "num_train_epochs": 2.0}), 22) == 6
    assert total_steps(load_config(overrides=["max_steps=7"]), 22) == 7


def test_lora_training_on_the_tiny_model(tiny_llama, tmp_path):
    cfg = tiny_config(tiny_llama, tmp_path, "max_steps=12")
    result = train(cfg)
    run = tmp_path / "run"
    assert result.steps == 12
    assert (result.train_examples, result.eval_examples) == (22, 2)
    assert 0 < result.trainable_params < result.total_params / 5
    assert result.eval_loss is not None and result.eval_loss == result.eval_loss  # not NaN
    assert (run / "adapter" / "adapter_config.json").exists()
    assert (run / "adapter" / "adapter_model.safetensors").exists()
    assert (run / "adapter" / "tokenizer.json").exists()
    assert load_config(run / "train_config.yaml") == cfg
    assert json.loads((run / "metrics.json").read_text())["steps"] == 12


def test_the_adapter_changes_the_model_and_learns(tiny_llama, tmp_path):
    """A few dozen steps at a high learning rate on 22 examples: the loss should fall well below
    where it started. That only happens if the labels, masking and LoRA wiring are right."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from llama_finetune.data import build_splits
    from llama_finetune.modeling import load_tokenizer

    cfg = tiny_config(tiny_llama, tmp_path, "max_steps=40", "eval_size=0")
    tok = load_tokenizer(str(tiny_llama))
    splits = build_splits(cfg, tok)
    row = splits.train[0]
    batch = {k: torch.tensor([v]) for k, v in row.to_dict().items()}

    base = AutoModelForCausalLM.from_pretrained(tiny_llama)
    with torch.no_grad():
        before = base(**batch).loss.item()
    train(cfg, splits=splits, tokenizer=tok)
    tuned = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(tiny_llama), cfg.adapter_dir)
    with torch.no_grad():
        after = tuned(**batch).loss.item()
    assert after < before - 0.5, (before, after)


def test_gradient_checkpointing_works_with_lora(tiny_llama, tmp_path):
    result = train(tiny_config(tiny_llama, tmp_path, "max_steps=2", "gradient_checkpointing=true"))
    assert result.steps == 2


def test_command_line(tiny_llama, tmp_path, capsys):
    cfg = tiny_config(tiny_llama, tmp_path, "max_steps=1")
    cfg.save(tmp_path / "cfg.yaml")
    assert main(["--config", str(tmp_path / "cfg.yaml"), "--set", "eval_size=0"]) == 0
    out = capsys.readouterr().out
    assert "1 optimizer steps of 4 examples (4 per batch x 1 accumulated)" in out
    assert "trainable parameters:" in out and "adapter in" in out
