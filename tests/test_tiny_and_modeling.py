import pytest

from llama_finetune.chat_format import LLAMA3_CHAT_TEMPLATE
from llama_finetune.modeling import load_base_model, load_tokenizer, pick_pad_token
from llama_finetune.tiny import build_tokenizer, main, texts_from_jsonl

torch = pytest.importorskip("torch")


def test_tokenizer_round_trips_any_text():
    tok = build_tokenizer(["hello world"] * 10, vocab_size=300)
    text = "Grüße, 日本 🦙 — not in the training text"
    assert tok.decode(tok(text, add_special_tokens=False)["input_ids"]) == text
    assert tok.convert_tokens_to_ids("<|eot_id|>") != tok.unk_token_id


def test_texts_from_jsonl_reads_both_formats(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"instruction": "a", "output": "b"}\n\n{"messages": [{"role": "user", "content": "c"}]}\n')
    assert texts_from_jsonl(p) == ["a", "b", "user", "c"]


def test_tiny_llama_loads_and_runs(tiny_llama):
    tok = load_tokenizer(str(tiny_llama))
    model = load_base_model(str(tiny_llama), load_in_4bit=True)  # no GPU here, so full precision
    assert model.config.model_type == "llama"
    assert sum(p.numel() for p in model.parameters()) < 200_000
    assert tok.chat_template == LLAMA3_CHAT_TEMPLATE
    # the tokenizer has no pad token of its own; the reserved Llama 3.1 one is used
    assert tok.pad_token == "<|finetune_right_pad_id|>" and tok.padding_side == "right"
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "hi"}], add_generation_prompt=True, return_tensors="pt"
    )
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    assert logits.shape == (1, ids.shape[1], len(tok))


def test_pad_token_choice():
    assert pick_pad_token({"<|finetune_right_pad_id|>": 1, "<pad>": 2}, "</s>") == "<|finetune_right_pad_id|>"
    assert pick_pad_token({"<pad>": 2}, "</s>") == "<pad>"
    assert pick_pad_token({}, "</s>") == "</s>"


def test_command_line(tmp_path, capsys):
    assert main([str(tmp_path / "m")]) == 0
    assert (tmp_path / "m" / "config.json").exists() and (tmp_path / "m" / "tokenizer.json").exists()
    assert main([]) == 2


def test_tokenizer_builds_without_the_sample_data(monkeypatch, tmp_path):
    import llama_finetune.tiny as tiny

    monkeypatch.setattr(tiny, "SAMPLE_DATA", tmp_path / "missing.jsonl")
    tok = tiny.build_tokenizer()
    assert tok.decode(tok("hash table", add_special_tokens=False)["input_ids"]) == "hash table"
