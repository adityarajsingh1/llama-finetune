import math
from pathlib import Path

import pytest
from conftest import ROOT

from llama_finetune.config import load_config
from llama_finetune.data import IGNORE_INDEX, build_splits
from llama_finetune.evaluation import LossResult, base_only, compare_loss, masked_loss

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def trained(tiny_llama, tmp_path_factory):
    """The tiny model trained for a while on the sample data, plus that data as rows."""
    from llama_finetune.merge import load_adapted
    from llama_finetune.modeling import load_tokenizer
    from llama_finetune.train import train

    cfg = load_config(
        ROOT / "configs" / "default.yaml",
        [
            f"model_name={tiny_llama}",
            f"dataset={ROOT / 'data' / 'sample.jsonl'}",
            f"output_dir={tmp_path_factory.mktemp('run')}",
            "max_steps=40",
            "per_device_train_batch_size=4",
            "gradient_accumulation_steps=1",
            "learning_rate=0.02",
            "gradient_checkpointing=false",
        ],
    )
    train(cfg)
    tok = load_tokenizer(str(cfg.adapter_dir))
    splits = build_splits(cfg, tok)
    return load_adapted(cfg.adapter_dir), tok, splits, cfg


def test_loss_matches_the_models_own_loss_for_one_row(trained):
    model, tok, splits, _ = trained
    row = splits.train[0]
    ours = masked_loss(model, [row], tok.pad_token_id)
    with torch.no_grad():
        theirs = model(**{k: torch.tensor([v]) for k, v in row.to_dict().items()}).loss.item()
    assert ours.loss == pytest.approx(theirs, rel=1e-5)
    # the first label can't be predicted (nothing comes before it), hence the -1 when it's learned
    assert ours.tokens == sum(label != IGNORE_INDEX for label in row.labels[1:])


def test_loss_is_weighted_by_tokens_not_batches(trained):
    model, tok, splits, _ = trained
    rows = splits.train[:5]
    one_batch = masked_loss(model, rows, tok.pad_token_id, batch_size=8)
    singles = [masked_loss(model, [r], tok.pad_token_id) for r in rows]
    weighted = sum(s.loss * s.tokens for s in singles) / sum(s.tokens for s in singles)
    assert one_batch.loss == pytest.approx(weighted, rel=1e-4)
    # and padding a batch differently doesn't change it
    assert masked_loss(model, rows, tok.pad_token_id, batch_size=2).loss == pytest.approx(
        one_batch.loss, rel=1e-4
    )
    assert one_batch.tokens == sum(s.tokens for s in singles) and one_batch.examples == 5


def test_fine_tuning_lowers_the_loss_on_the_training_data(trained):
    model, tok, splits, _ = trained
    cmp = compare_loss(model, splits.train, tok.pad_token_id)
    assert cmp.tuned.loss < cmp.base.loss
    assert cmp.change < 0
    assert cmp.tuned.perplexity == pytest.approx(math.exp(cmp.tuned.loss))
    # switching the adapter off only lasts for the block
    rows = splits.train[:2]
    with base_only(model):
        off = masked_loss(model, rows, tok.pad_token_id).loss
    on = masked_loss(model, rows, tok.pad_token_id).loss
    assert off == pytest.approx(compare_loss(model, rows, tok.pad_token_id).base.loss)
    assert on < off


def test_perplexity_doesnt_overflow():
    assert LossResult(loss=800.0, tokens=1, examples=1).perplexity == math.inf


def test_nothing_to_evaluate(trained):
    with pytest.raises(ValueError, match="no rows"):
        masked_loss(trained[0], [], 0)


def test_side_by_side(trained):
    from llama_finetune.evaluation import side_by_side
    from llama_finetune.generation import Generator, Settings
    from llama_finetune.records import load_examples

    model, tok, _, _ = trained
    examples = load_examples(ROOT / "data" / "sample.jsonl")[:3]
    multi = [e for e in load_examples(ROOT / "data" / "sample.jsonl") if e.turns > 1][0]
    got = side_by_side(Generator(model, tok), [*examples, multi], Settings(max_new_tokens=6, temperature=0))
    assert [g.source for g in got] == [e.source for e in [*examples, multi]]
    assert got[0].reference == examples[0].messages[-1]["content"]
    assert got[0].prompt == examples[0].messages[:-1]
    # a multi-turn example is asked its last question, with the earlier turns as context
    assert got[-1].prompt[-1]["role"] == "user" and len(got[-1].prompt) == len(multi.messages) - 1
    assert all(g.base != g.tuned for g in got)  # the adapter changes the answers


def test_evaluate_run_and_command_line(trained, tmp_path, capsys):
    import json

    from llama_finetune.evaluate import main
    from llama_finetune.evaluation import evaluate_run

    cfg = trained[3]
    report = evaluate_run(cfg.output_dir, samples=2)
    # the run's own held-out split: eval_size 0.1 of 24
    assert report.loss.tuned.examples == 2 and len(report.answers) == 2
    assert report.data == f"the held-out split of {cfg.dataset}"
    md = report.markdown()
    assert "| base model |" in md and "**Fine-tuned**" in md and md.count("## ") == 2

    assert main([cfg.output_dir, "--samples", "1", "--max-new-tokens", "4"]) == 0
    out = capsys.readouterr().out
    assert "2 examples from the held-out split" in out and "perplexity" in out
    saved = json.loads((Path(cfg.output_dir) / "eval.json").read_text())
    assert saved["tuned"]["examples"] == 2 and len(saved["answers"]) == 1
    assert (Path(cfg.output_dir) / "eval_report.md").exists()

    other = evaluate_run(cfg.output_dir, dataset=str(ROOT / "data" / "sample.jsonl"), samples=0)
    assert other.loss.tuned.examples == 24 and other.answers == []
    with pytest.raises(FileNotFoundError, match="train_config.yaml"):
        evaluate_run(tmp_path)
