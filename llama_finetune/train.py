"""
LoRA fine-tuning.

    python -m llama_finetune.train --config configs/default.yaml
    python -m llama_finetune.train --config configs/default.yaml --set max_steps=50 lora_r=8

QLoRA: with `load_in_4bit: true` and a CUDA GPU, the frozen base model is stored in 4-bit (NF4),
which cuts its memory roughly fourfold, and only the LoRA layers train in 16-bit. Without a GPU
the same config trains plain LoRA in float32.

LoRA freezes the base model and trains small low-rank matrices next to the attention and MLP
projections (`lora_target_modules`). That's a fraction of a percent of the parameters, so it fits
in far less memory than full fine-tuning, and the result is an adapter of a few megabytes that
sits on top of the original model.

What ends up in `output_dir`:

    adapter/             the LoRA weights and the tokenizer, loadable with peft
    train_config.yaml    the full config the run used, defaults included
    metrics.json         train and eval loss, steps, examples, runtime
    checkpoint-*/        intermediate checkpoints (the last `save_total_limit` are kept)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from llama_finetune.config import Config, load_config
from llama_finetune.data import IGNORE_INDEX, Row, Splits, build_splits
from llama_finetune.modeling import load_base_model, load_tokenizer, prepare_for_training


class RowDataset:
    """Training rows as a map-style dataset, the shape Trainer expects."""

    def __init__(self, rows: Sequence[Row]) -> None:
        self.rows = [r.to_dict() for r in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return self.rows[i]


def lora_config(cfg: Config) -> Any:
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )


def steps_per_epoch(cfg: Config, n_train: int) -> int:
    """Optimizer steps in one pass over the data: one step per `effective_batch_size` examples."""
    return max(1, math.ceil(n_train / cfg.effective_batch_size))


def total_steps(cfg: Config, n_train: int) -> int:
    if cfg.max_steps > 0:
        return cfg.max_steps
    return math.ceil(steps_per_epoch(cfg, n_train) * cfg.num_train_epochs)


def training_arguments(cfg: Config, has_eval: bool) -> Any:
    import torch
    from transformers import TrainingArguments

    on_gpu = torch.cuda.is_available()
    bf16 = on_gpu and torch.cuda.is_bf16_supported()
    return TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        optim=cfg.optim,
        # below 1 it's a fraction of the total steps, which is what the config means too
        warmup_steps=cfg.warmup if cfg.warmup < 1 else int(cfg.warmup),
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        gradient_checkpointing=cfg.gradient_checkpointing,
        bf16=bf16,
        fp16=on_gpu and not bf16,
        # the rows only have input_ids, attention_mask and labels, which the model takes as is
        remove_unused_columns=False,
        dataloader_pin_memory=on_gpu,
        seed=cfg.seed,
        report_to="none",
    )


@dataclass
class Result:
    adapter_dir: str
    train_examples: int
    eval_examples: int
    steps: int
    train_loss: float
    eval_loss: float | None
    seconds: float
    trainable_params: int
    total_params: int


def train(cfg: Config, splits: Splits | None = None, tokenizer: Any = None) -> Result:
    from peft import get_peft_model
    from transformers import DataCollatorForSeq2Seq, Trainer, set_seed

    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(cfg.model_name)
    splits = splits if splits is not None else build_splits(cfg, tokenizer)
    print(f"train: {splits.train_report.summary()}")
    print(f"eval:  {splits.eval_report.summary()}")
    print(
        f"{total_steps(cfg, len(splits.train))} optimizer steps of {cfg.effective_batch_size} examples "
        f"({cfg.per_device_train_batch_size} per batch x {cfg.gradient_accumulation_steps} accumulated)"
    )

    model = prepare_for_training(
        load_base_model(cfg.model_name, cfg.load_in_4bit), cfg.gradient_checkpointing
    )
    if getattr(model, "is_loaded_in_4bit", False):
        print("QLoRA: base model loaded in 4-bit")
    # LoRA's A matrices start random; seeding here makes the same config give the same adapter
    set_seed(cfg.seed)
    model = get_peft_model(model, lora_config(cfg))
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable parameters: {trainable:,} of {total:,} ({trainable / total:.2%})")

    # pads input_ids with the pad token and labels with -100, so padding never counts in the loss
    collator = DataCollatorForSeq2Seq(
        tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX, pad_to_multiple_of=8
    )
    trainer = Trainer(
        model=model,
        args=training_arguments(cfg, has_eval=bool(splits.eval)),
        train_dataset=RowDataset(splits.train),
        eval_dataset=RowDataset(splits.eval) if splits.eval else None,
        data_collator=collator,
        processing_class=tokenizer,
    )
    start = time.perf_counter()
    out = trainer.train()
    eval_loss = trainer.evaluate()["eval_loss"] if splits.eval else None
    seconds = time.perf_counter() - start

    adapter_dir = cfg.adapter_dir
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    cfg.save(Path(cfg.output_dir) / "train_config.yaml")
    result = Result(
        adapter_dir=str(adapter_dir),
        train_examples=len(splits.train),
        eval_examples=len(splits.eval),
        steps=out.global_step,
        train_loss=float(out.training_loss),
        eval_loss=float(eval_loss) if eval_loss is not None else None,
        seconds=round(seconds, 1),
        trainable_params=trainable,
        total_params=total,
    )
    (Path(cfg.output_dir) / "metrics.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    loss = f", eval loss {result.eval_loss:.4f}" if result.eval_loss is not None else ""
    print(f"done in {result.seconds}s: train loss {result.train_loss:.4f}{loss}; adapter in {adapter_dir}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llama_finetune.train",
        description="LoRA fine-tuning of a Llama model on a JSONL file.",
    )
    parser.add_argument("--config", help="YAML config (default: the built-in defaults)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args(argv)
    train(load_config(args.config, args.set))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
