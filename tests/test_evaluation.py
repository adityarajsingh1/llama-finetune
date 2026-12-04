import math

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
    return load_adapted(cfg.adapter_dir), tok, splits


def test_loss_matches_the_models_own_loss_for_one_row(trained):
    model, tok, splits = trained
    row = splits.train[0]
    ours = masked_loss(model, [row], tok.pad_token_id)
    with torch.no_grad():
        theirs = model(**{k: torch.tensor([v]) for k, v in row.to_dict().items()}).loss.item()
    assert ours.loss == pytest.approx(theirs, rel=1e-5)
    # the first label can't be predicted (nothing comes before it), hence the -1 when it's learned
    assert ours.tokens == sum(label != IGNORE_INDEX for label in row.labels[1:])


def test_loss_is_weighted_by_tokens_not_batches(trained):
    model, tok, splits = trained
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
    model, tok, splits = trained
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
