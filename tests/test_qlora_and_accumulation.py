import sys
import types

import pytest
from conftest import ROOT

from llama_finetune.config import ConfigError, load_config
from llama_finetune.modeling import model_load_kwargs

torch = pytest.importorskip("torch")


def test_cpu_loads_in_float32_even_when_4bit_is_asked_for():
    assert model_load_kwargs(load_in_4bit=True, cuda=False) == {"dtype": torch.float32}


def test_gpu_without_4bit(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert model_load_kwargs(False, cuda=True, bf16_supported=True) == {
        "dtype": torch.bfloat16,
        "device_map": {"": 0},
    }
    assert model_load_kwargs(False, cuda=True, bf16_supported=False)["dtype"] == torch.float16


def test_4bit_on_gpu_needs_bitsandbytes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)  # makes the import fail
    with pytest.raises(ImportError, match=r"llama-finetune\[qlora\]"):
        model_load_kwargs(True, cuda=True)


def test_4bit_on_gpu_uses_nf4(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setitem(sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes"))
    kwargs = model_load_kwargs(True, cuda=True, bf16_supported=True)
    q = kwargs["quantization_config"]
    assert q.load_in_4bit and q.bnb_4bit_quant_type == "nf4" and q.bnb_4bit_use_double_quant
    assert q.bnb_4bit_compute_dtype == torch.bfloat16 == kwargs["dtype"]


def test_batch_size_sets_accumulation():
    cfg = load_config(overrides=["batch_size=32", "per_device_train_batch_size=4"])
    assert cfg.gradient_accumulation_steps == 8 and cfg.effective_batch_size == 32
    # halving the per-device batch to save memory keeps the same optimizer batch
    cfg = load_config(overrides=["batch_size=32", "per_device_train_batch_size=2"])
    assert cfg.gradient_accumulation_steps == 16 and cfg.effective_batch_size == 32
    with pytest.raises(ConfigError, match="multiple of per_device_train_batch_size"):
        load_config(overrides=["batch_size=10", "per_device_train_batch_size=4"])
    # saved and loaded again, it comes out the same
    assert load_config(overrides=["batch_size=8"]).to_dict()["gradient_accumulation_steps"] == 2


def test_accumulating_two_batches_of_2_matches_one_batch_of_4(tiny_llama, tmp_path):
    """One optimizer step either way, on the same 4 examples: the LoRA weights should come out
    the same, since the loss is averaged over all target tokens in the step, not per batch."""
    from safetensors.torch import load_file

    from llama_finetune.train import train

    def run(name, per_device):
        cfg = load_config(
            ROOT / "configs" / "default.yaml",
            [
                f"model_name={tiny_llama}",
                f"dataset={ROOT / 'data' / 'sample.jsonl'}",
                f"output_dir={tmp_path / name}",
                f"per_device_train_batch_size={per_device}",
                "batch_size=4",
                "max_steps=1",
                "eval_size=0",
                "lora_dropout=0",
                "warmup=0",
                # plain SGD: Adam's first step is roughly lr * sign(gradient), which would hide
                # a gradient that's off by a factor
                "optim=sgd",
                "learning_rate=0.5",
                "lr_scheduler_type=constant",
                "gradient_checkpointing=false",
            ],
        )
        train(cfg)
        return load_file(str(cfg.adapter_dir / "adapter_model.safetensors"))

    one, two = run("one", 4), run("two", 2)
    assert one.keys() == two.keys()
    moved = [k for k in one if "lora_B" in k and one[k].abs().max() > 0]
    assert moved  # B starts at zero, so a trained step shows up there
    for key in one:
        assert torch.allclose(one[key], two[key], atol=1e-6), key
