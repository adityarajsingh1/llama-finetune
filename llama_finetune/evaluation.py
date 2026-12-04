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
from dataclasses import dataclass
from typing import Any

from llama_finetune.data import IGNORE_INDEX, Row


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
