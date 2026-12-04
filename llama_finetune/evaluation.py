"""
Measuring a fine-tuned model against its base model.

Loss here is the average negative log-likelihood of the assistant's tokens in the held-out
examples, computed exactly like the training loss (same template, same masking). Perplexity is
e^loss: roughly, how many tokens the model is choosing between at each step, so lower is better.

The average is over tokens, not over batches or examples. Averaging per batch would weight a
batch of short answers the same as a batch of long ones, and the number would change with the
batch size.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from llama_finetune.data import IGNORE_INDEX, Row
from llama_finetune.generation import Generator, Settings
from llama_finetune.records import Example, Message, load_examples, split_examples


@dataclass
class LossResult:
    loss: float
    tokens: int
    examples: int

    @property
    def perplexity(self) -> float:
        # exp overflows past ~709; a model that far off is reported as infinitely perplexed
        return math.exp(self.loss) if self.loss < 700 else math.inf


def _batches(rows: Sequence[Row], size: int) -> Iterator[Sequence[Row]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def masked_loss(model: Any, rows: Sequence[Row], pad_token_id: int, batch_size: int = 8) -> LossResult:
    """Token-weighted loss of `model` on the learned tokens of `rows`."""
    import torch
    import torch.nn.functional as F

    if not rows:
        raise ValueError("no rows to evaluate on")
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    model.eval()
    for batch in _batches(rows, batch_size):
        width = max(len(r.input_ids) for r in batch)
        ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, r in enumerate(batch):
            n = len(r.input_ids)
            ids[i, :n] = torch.tensor(r.input_ids)
            labels[i, :n] = torch.tensor(r.labels)
            mask[i, :n] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()
        # token t is predicted from the positions before it
        shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
        shift_labels = labels[:, 1:].reshape(-1).to(device)
        nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE_INDEX, reduction="sum")
        total_nll += nll.item()
        total_tokens += int((shift_labels != IGNORE_INDEX).sum().item())
    return LossResult(loss=total_nll / total_tokens, tokens=total_tokens, examples=len(rows))


@contextmanager
def base_only(model: Any) -> Iterator[None]:
    """Run a peft model as its base model, with the adapter switched off, inside the block."""
    disable = getattr(model, "disable_adapter", None)
    with disable() if disable is not None else nullcontext():
        yield


@dataclass
class LossComparison:
    base: LossResult
    tuned: LossResult

    @property
    def change(self) -> float:
        """Relative change in loss; negative means the fine-tuned model does better."""
        return (self.tuned.loss - self.base.loss) / self.base.loss


def compare_loss(model: Any, rows: Sequence[Row], pad_token_id: int, batch_size: int = 8) -> LossComparison:
    """Loss of the base model and of the base model with the adapter, on the same rows.

    `model` is a peft model; the base numbers come from switching its adapter off, so only one
    copy of the weights is ever in memory.
    """
    with base_only(model):
        base = masked_loss(model, rows, pad_token_id, batch_size)
    tuned = masked_loss(model, rows, pad_token_id, batch_size)
    return LossComparison(base=base, tuned=tuned)


# --- side-by-side answers ---------------------------------------------------------------------


@dataclass
class SideBySide:
    source: str
    prompt: list[Message]
    reference: str
    base: str
    tuned: str


def side_by_side(
    gen: Generator, examples: Sequence[Example], settings: Settings | None = None
) -> list[SideBySide]:
    """The base and fine-tuned answers to each example's last question, next to the reference
    answer from the data. The prompt is the conversation up to the example's final reply."""
    prompts: list[list[Message]] = []
    references = []
    for ex in examples:
        last = max(i for i, m in enumerate(ex.messages) if m["role"] == "assistant")
        prompts.append(ex.messages[:last])
        references.append(ex.messages[last]["content"])
    with base_only(gen.model):
        base = gen.generate(prompts, settings)
    tuned = gen.generate(prompts, settings)
    return [
        SideBySide(ex.source, p, ref, b, t)
        for ex, p, ref, b, t in zip(examples, prompts, references, base, tuned, strict=True)
    ]


# --- a whole run ------------------------------------------------------------------------------


@dataclass
class Report:
    run: str
    data: str
    loss: LossComparison
    answers: list[SideBySide]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "data": self.data,
            "base": {**asdict(self.loss.base), "perplexity": self.loss.base.perplexity},
            "tuned": {**asdict(self.loss.tuned), "perplexity": self.loss.tuned.perplexity},
            "loss_change": self.loss.change,
            "answers": [asdict(a) for a in self.answers],
        }

    def markdown(self) -> str:
        b, t = self.loss.base, self.loss.tuned
        lines = [
            f"# Evaluation of {self.run}",
            "",
            f"On {self.data}: {plural(t.examples, 'example')}, {plural(t.tokens, 'answer token')}.",
            "",
            "| | loss | perplexity |",
            "|---|---|---|",
            f"| base model | {b.loss:.4f} | {b.perplexity:.2f} |",
            f"| fine-tuned | {t.loss:.4f} | {t.perplexity:.2f} |",
            "",
            f"Loss change: {self.loss.change:+.1%}",
        ]
        for i, a in enumerate(self.answers, start=1):
            question = a.prompt[-1]["content"] if a.prompt else ""
            lines += [
                "",
                f"## {i}. {_one_line(question)}",
                "",
                f"*{a.source}*",
                "",
                "**Reference**",
                "",
                _quote(a.reference),
                "",
                "**Base model**",
                "",
                _quote(a.base),
                "",
                "**Fine-tuned**",
                "",
                _quote(a.tuned),
            ]
        return "\n".join(lines) + "\n"


def plural(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _one_line(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in (text or "(empty)").splitlines())


def evaluate_run(
    output_dir: str | Path,
    dataset: str | None = None,
    samples: int = 5,
    settings: Settings | None = None,
    batch_size: int = 8,
) -> Report:
    """Evaluate a training run's adapter against its base model.

    By default on the run's own eval split, rebuilt from its saved config: the same data and seed
    give the same held-out examples the training run never saw. `dataset` evaluates on every
    example of another JSONL file instead.
    """
    from peft import PeftModel

    from llama_finetune.config import load_config
    from llama_finetune.data import load_for_config, prepare
    from llama_finetune.modeling import load_base_model, load_tokenizer

    out = Path(output_dir)
    config_file = out / "train_config.yaml"
    if not config_file.exists():
        raise FileNotFoundError(f"{out} has no train_config.yaml; is it a training output_dir?")
    cfg = load_config(config_file)
    if dataset:
        examples = load_examples(dataset, cfg.system_prompt)
        data = dataset
    else:
        all_examples = load_for_config(cfg)
        _, examples = split_examples(all_examples, cfg.eval_count(len(all_examples)), seed=cfg.seed)
        data = f"the held-out split of {cfg.dataset}"
        if not examples:
            raise ValueError("the run had no eval split (eval_size: 0); pass a dataset to evaluate on")

    tokenizer = load_tokenizer(str(cfg.adapter_dir))
    rows, _ = prepare(examples, tokenizer, cfg.max_length)
    model = PeftModel.from_pretrained(load_base_model(cfg.model_name, cfg.load_in_4bit), str(cfg.adapter_dir))
    loss = compare_loss(model, rows, tokenizer.pad_token_id, batch_size)
    answers = side_by_side(Generator(model, tokenizer), examples[:samples], settings) if samples else []
    return Report(run=str(out), data=data, loss=loss, answers=answers)
