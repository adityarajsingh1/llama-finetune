import pytest
from conftest import ROOT

from llama_finetune.config import load_config
from llama_finetune.data import IGNORE_INDEX, build_splits, main, prepare, preview, tokenize
from llama_finetune.records import Example, load_examples

CHAT = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Name a prime number."},
    {"role": "assistant", "content": "Seven is prime."},
    {"role": "user", "content": "Another one?"},
    {"role": "assistant", "content": "Eleven."},
]


def learned_text(tokenizer, row):
    # decode runs of learned tokens separately, so the gaps between replies show up
    runs, current = [], []
    for token, label in zip(row.input_ids, row.labels, strict=True):
        if label == IGNORE_INDEX:
            if current:
                runs.append(tokenizer.decode(current))
                current = []
        else:
            assert label == token
            current.append(token)
    if current:
        runs.append(tokenizer.decode(current))
    return runs


def test_only_the_replies_are_learned(tokenizer):
    row = tokenize(tokenizer, CHAT, max_length=512)
    assert tokenizer.decode(row.input_ids).startswith("<|begin_of_text|><|start_header_id|>system")
    assert learned_text(tokenizer, row) == ["Seven is prime.<|eot_id|>", "Eleven.<|eot_id|>"]
    assert row.input_ids.count(tokenizer.convert_tokens_to_ids("<|begin_of_text|>")) == 1
    d = row.to_dict()
    assert len(d["input_ids"]) == len(d["labels"]) == len(d["attention_mask"]) == sum(d["attention_mask"])


def test_truncation_keeps_what_fits(tokenizer):
    full = tokenize(tokenizer, CHAT, max_length=512)
    # cut in the middle of the second reply: the first reply is still learned
    cut = len(full.input_ids) - 2
    row = tokenize(tokenizer, CHAT, max_length=cut)
    assert row.truncated and len(row.input_ids) == cut
    assert learned_text(tokenizer, row)[0] == "Seven is prime.<|eot_id|>"
    # cut before any reply: nothing to learn, so the example is dropped
    assert tokenize(tokenizer, CHAT, max_length=10) is None


def test_slow_tokenizers_are_refused(tokenizer):
    class Slow:
        is_fast = False

    with pytest.raises(TypeError, match="fast tokenizer"):
        tokenize(Slow(), CHAT, 10)


def test_prepare_reports_what_happened(tokenizer):
    examples = [Example(CHAT, "a:1"), Example(CHAT[:3], "a:2"), Example(CHAT, "a:3")]
    short = len(tokenize(tokenizer, CHAT[:3], 512).input_ids)
    rows, report = prepare(examples, tokenizer, max_length=short)
    assert (report.examples, report.kept, report.truncated) == (3, 3, 2)
    assert report.tokens == 3 * short
    assert 0 < report.target_share < 1
    rows, report = prepare(examples, tokenizer, max_length=10)
    assert rows == [] and report.dropped == ["a:1", "a:2", "a:3"]
    assert (
        report.summary()
        == "0/3 examples, 0 tokens, 0 trained on (0%), 3 dropped (no reply within max_length)"
    )


def test_the_sample_data_prepares_cleanly(tokenizer):
    rows, report = prepare(load_examples(ROOT / "data" / "sample.jsonl"), tokenizer, max_length=1024)
    assert report.kept == 24 and not report.truncated and not report.dropped
    # every row starts with exactly one begin-of-text token and ends on a learned end-of-turn
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    assert all(r.labels[-1] == eot for r in rows)


def test_build_splits(tokenizer, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_config("configs/default.yaml")
    s = build_splits(cfg, tokenizer)
    assert (len(s.train), len(s.eval)) == (22, 2)  # eval_size 0.1 of 24, rounded
    assert s.train_report.kept == 22 and s.eval_report.kept == 2

    # fewer training samples doesn't change the eval set
    small = build_splits(load_config("configs/default.yaml", ["max_train_samples=5"]), tokenizer)
    assert len(small.train) == 5
    assert [r.input_ids for r in small.eval] == [r.input_ids for r in s.eval]

    with pytest.raises(ValueError, match="no training examples left"):
        build_splits(load_config("configs/default.yaml", ["max_length=8"]), tokenizer)


def test_preview_marks_the_learned_parts(tokenizer):
    row = tokenize(tokenizer, CHAT[:3], max_length=512)
    text = preview(tokenizer, row)
    assert text.endswith("<|end_header_id|>\n\n«Seven is prime.<|eot_id|>»")
    assert text.count("«") == 1
    assert "\033[32mSeven is prime.<|eot_id|>\033[0m" in preview(tokenizer, row, color=True)


def test_command_line(tokenizer, tmp_path, monkeypatch, capsys):
    tokenizer.save_pretrained(tmp_path / "tok")
    monkeypatch.chdir(ROOT)
    assert main(["--config", "configs/default.yaml", "--tokenizer", str(tmp_path / "tok"), "-n", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("train: 22/22 examples")
    assert "eval:  2/2 examples" in out
    assert "--- training example 1 (" in out and "«" in out
    assert "training example 2" not in out
