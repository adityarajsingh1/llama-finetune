"""
From examples to training rows: token ids plus labels with the prompt masked out.

Each conversation is rendered with the chat template (`chat_format.render`), tokenized once, and
every token that doesn't overlap an assistant reply gets the label -100, which the loss ignores.
The model still reads the whole conversation; it's only graded on what the assistant wrote.

Examples longer than `max_length` tokens are cut at the end. If cutting leaves nothing to learn
(the reply was entirely past the limit), the example is dropped and counted, so a `max_length`
that's too small shows up in the report instead of as a model that quietly learned nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_finetune.chat_format import ChatTokenizer, render
from llama_finetune.config import Config
from llama_finetune.records import Example, Message, load_examples, split_examples, to_messages

# the label PyTorch's cross-entropy loss skips
IGNORE_INDEX = -100


@dataclass
class Row:
    input_ids: list[int]
    labels: list[int]
    truncated: bool = False

    @property
    def target_tokens(self) -> int:
        return sum(label != IGNORE_INDEX for label in self.labels)

    def to_dict(self) -> dict[str, list[int]]:
        return {
            "input_ids": self.input_ids,
            "attention_mask": [1] * len(self.input_ids),
            "labels": self.labels,
        }


def tokenize(tokenizer: Any, messages: Sequence[Message], max_length: int) -> Row | None:
    """Tokenize one conversation with prompt masking. None if nothing to learn survives truncation."""
    if not getattr(tokenizer, "is_fast", False):
        # offsets are what tie tokens back to the assistant's characters
        raise TypeError("prompt masking needs a fast tokenizer (one backed by the tokenizers library)")
    rendered = render(tokenizer, messages)
    # the template already added the begin-of-text token, so don't add special tokens twice
    enc = tokenizer(rendered.text, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = list(enc["input_ids"])
    labels = []
    for token_id, (start, end) in zip(ids, enc["offset_mapping"], strict=True):
        # a token that overlaps a reply at all is learned; with byte-level BPE a token can span
        # the boundary between the header and the reply's first word
        learned = any(start < b and end > a for a, b in rendered.targets)
        labels.append(token_id if learned else IGNORE_INDEX)
    row = Row(input_ids=ids[:max_length], labels=labels[:max_length], truncated=len(ids) > max_length)
    return row if row.target_tokens else None


@dataclass
class Report:
    """What happened to a set of examples on the way to training rows."""

    examples: int = 0
    kept: int = 0
    truncated: int = 0
    # sources (file:line) of examples dropped because no reply fit in max_length
    dropped: list[str] = field(default_factory=list)
    tokens: int = 0
    target_tokens: int = 0

    @property
    def target_share(self) -> float:
        """Share of tokens the model is trained on. Low values mean long prompts and short answers."""
        return self.target_tokens / self.tokens if self.tokens else 0.0

    def summary(self) -> str:
        line = (
            f"{self.kept}/{self.examples} examples, {self.tokens} tokens, "
            f"{self.target_tokens} trained on ({self.target_share:.0%})"
        )
        if self.truncated:
            line += f", {self.truncated} truncated"
        if self.dropped:
            line += f", {len(self.dropped)} dropped (no reply within max_length)"
        return line


def prepare(
    examples: Sequence[Example], tokenizer: ChatTokenizer, max_length: int
) -> tuple[list[Row], Report]:
    rows: list[Row] = []
    report = Report(examples=len(examples))
    for ex in examples:
        row = tokenize(tokenizer, ex.messages, max_length)
        if row is None:
            report.dropped.append(ex.source)
            continue
        rows.append(row)
        report.kept += 1
        report.truncated += row.truncated
        report.tokens += len(row.input_ids)
        report.target_tokens += row.target_tokens
    return rows, report


def load_for_config(cfg: Config) -> list[Example]:
    """The examples `cfg.dataset` points at: a local .jsonl file, or a dataset on the Hugging Face hub
    with instruction/output or messages columns."""
    if Path(cfg.dataset).suffix == ".jsonl" or Path(cfg.dataset).exists():
        examples = load_examples(cfg.dataset, cfg.system_prompt)
    else:
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise ImportError(f"loading {cfg.dataset!r} from the hub needs `pip install datasets`") from e
        ds = load_dataset(cfg.dataset, split=cfg.dataset_split)
        examples = [
            Example(to_messages(dict(record), cfg.system_prompt), source=f"{cfg.dataset}[{i}]")
            for i, record in enumerate(ds)
        ]
    return examples


@dataclass
class Splits:
    train: list[Row]
    eval: list[Row]
    train_report: Report
    eval_report: Report


def build_splits(cfg: Config, tokenizer: ChatTokenizer) -> Splits:
    """Load, split and tokenize the data a config describes. The split happens before
    `max_train_samples` is applied, so the eval set doesn't change when you train on less."""
    examples = load_for_config(cfg)
    train_ex, eval_ex = split_examples(examples, cfg.eval_count(len(examples)), seed=cfg.seed)
    if cfg.max_train_samples is not None:
        train_ex = train_ex[: cfg.max_train_samples]
    train, train_report = prepare(train_ex, tokenizer, cfg.max_length)
    held_out, eval_report = prepare(eval_ex, tokenizer, cfg.max_length)
    if not train:
        raise ValueError(f"no training examples left after tokenizing: {train_report.summary()}")
    return Splits(train=train, eval=held_out, train_report=train_report, eval_report=eval_report)


# --- previewing what the model will learn ---------------------------------------------------------


def preview(tokenizer: Any, row: Row, color: bool = False) -> str:
    """The row's text with the learned parts marked: «like this», or in green with `color`."""
    start, end = ("\033[32m", "\033[0m") if color else ("«", "»")
    out: list[str] = []
    run: list[int] = []
    learned = False
    for token, label in [*zip(row.input_ids, row.labels, strict=True), (None, None)]:
        is_learned = label is not None and label != IGNORE_INDEX
        if token is None or is_learned != learned:
            if run:
                text = tokenizer.decode(run)
                out.append(f"{start}{text}{end}" if learned else text)
            run, learned = [], is_learned
        if token is not None:
            run.append(token)
    return "".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    from llama_finetune.chat_format import ensure_chat_template
    from llama_finetune.config import load_config

    parser = argparse.ArgumentParser(
        prog="python -m llama_finetune.data",
        description="Tokenize the training data and show what the model will be trained on.",
    )
    parser.add_argument("--config", help="YAML config (default: the built-in defaults)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    parser.add_argument("--tokenizer", help="tokenizer folder or hub id (default: the config's model_name)")
    parser.add_argument("-n", "--show", type=int, default=2, help="training examples to print (default 2)")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    cfg = load_config(args.config, args.set)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or cfg.model_name)
    if ensure_chat_template(tokenizer):
        print("note: the tokenizer has no chat template, so the Llama 3 one is used\n")
    splits = build_splits(cfg, tokenizer)
    print(f"train: {splits.train_report.summary()}")
    print(f"eval:  {splits.eval_report.summary()}")
    for source in splits.train_report.dropped + splits.eval_report.dropped:
        print(f"  dropped {source}")
    color = sys.stdout.isatty()
    for i, row in enumerate(splits.train[: args.show], start=1):
        marked = "green" if color else "«marked»"
        print(f"\n--- training example {i} ({len(row.input_ids)} tokens; the {marked} part is learned) ---")
        print(preview(tokenizer, row, color=color))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
