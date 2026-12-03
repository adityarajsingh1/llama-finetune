import json

import pytest
from conftest import ROOT

from llama_finetune.config import load_config
from llama_finetune.merge import adapter_base_model, load_adapted, main, merge_adapter

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def adapter(tiny_llama, tmp_path_factory):
    """A few training steps on the tiny model, so the adapter is not a no-op."""
    from llama_finetune.train import train

    out = tmp_path_factory.mktemp("run")
    cfg = load_config(
        ROOT / "configs" / "default.yaml",
        [
            f"model_name={tiny_llama}",
            f"dataset={ROOT / 'data' / 'sample.jsonl'}",
            f"output_dir={out}",
            "max_steps=10",
            "learning_rate=0.02",
            "eval_size=0",
            "gradient_checkpointing=false",
        ],
    )
    train(cfg)
    return cfg.adapter_dir


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def test_base_model_comes_from_the_adapter(adapter, tiny_llama, tmp_path):
    assert adapter_base_model(adapter) == str(tiny_llama)
    with pytest.raises(FileNotFoundError, match="isn't a LoRA adapter"):
        adapter_base_model(tmp_path)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 4}))
    with pytest.raises(ValueError, match="pass --base"):
        adapter_base_model(tmp_path)


def test_merged_model_matches_base_plus_adapter(adapter, tiny_llama, tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = merge_adapter(adapter, tmp_path / "merged", dtype="float32")
    merged = AutoModelForCausalLM.from_pretrained(out)
    # a plain model now: no LoRA layers left
    assert not any("lora" in name for name, _ in merged.named_parameters())

    tok = AutoTokenizer.from_pretrained(out)
    assert tok.chat_template and tok.pad_token == "<|finetune_right_pad_id|>"
    ids = tok("Explain what a hash table is.", return_tensors="pt")["input_ids"]
    expected = logits(load_adapted(adapter), ids)
    assert torch.allclose(logits(merged, ids), expected, atol=1e-5)
    # and the adapter really changed something, or this test would prove nothing
    base = AutoModelForCausalLM.from_pretrained(tiny_llama)
    assert not torch.allclose(logits(base, ids), expected, atol=1e-3)


def test_refuses_to_overwrite(adapter, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        merge_adapter(adapter, tmp_path / "out")


def test_command_line(adapter, tmp_path, capsys):
    assert main([str(adapter), str(tmp_path / "m")]) == 0
    assert "merged model saved to" in capsys.readouterr().out
    config = json.loads((tmp_path / "m" / "config.json").read_text())
    assert config.get("dtype", config.get("torch_dtype")) == "bfloat16"
