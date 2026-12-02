"""
A tiny, randomly initialised Llama model and tokenizer, built locally in a second.

Real Llama weights are gigabytes and need a Hugging Face login, which is no good for tests or for
trying the scripts on a laptop. This builds a model with the same architecture (LlamaForCausalLM)
and a tokenizer with Llama 3's special tokens and chat template, small enough to train for a few
steps on a CPU:

    python -m llama_finetune.tiny outputs/tiny-llama
    python -m llama_finetune.train --set model_name=outputs/tiny-llama max_steps=20

The model is untrained, so it writes gibberish. It's for checking that the pipeline works, not
for anything it says.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from llama_finetune.chat_format import LLAMA3_CHAT_TEMPLATE, LLAMA3_SPECIAL_TOKENS

PAD_TOKEN = "<|finetune_right_pad_id|>"  # the token Llama 3.1+ reserves for padding
SPECIAL_TOKENS = [*LLAMA3_SPECIAL_TOKENS, "<|end_of_text|>", PAD_TOKEN]
SAMPLE_DATA = Path(__file__).parent.parent / "data" / "sample.jsonl"
FALLBACK_TEXTS = [
    "system",
    "user",
    "assistant",
    "Give three tips for staying focused while studying.",
    "Explain what a hash table is in one or two sentences.",
    "Write a Python function that returns the n-th Fibonacci number.",
]


def texts_from_jsonl(path: str | Path) -> list[str]:
    """Every string in a JSONL data file, to train the tokenizer on."""
    texts: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                walk(json.loads(line))
    return texts


def build_tokenizer(
    texts: Iterable[str] | None = None, vocab_size: int = 600, chat_template: bool = True
) -> Any:
    """A byte-level BPE tokenizer with Llama 3's special tokens, as a Hugging Face fast tokenizer.

    Trained on `texts`, or the sample data. Any text can still be encoded (it falls back to
    bytes); a bigger, closer corpus just gives fewer tokens per word.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    if texts is None:
        # the sample data isn't there when the package is installed from a wheel
        texts = texts_from_jsonl(SAMPLE_DATA) if SAMPLE_DATA.exists() else FALLBACK_TEXTS
    tok.train_from_iterator(list(texts), trainer)
    hf = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tok,
        bos_token="<|begin_of_text|>",
        eos_token="<|eot_id|>",
        additional_special_tokens=SPECIAL_TOKENS,
    )
    if chat_template:
        hf.chat_template = LLAMA3_CHAT_TEMPLATE
    return hf


def build_tiny_llama(out_dir: str | Path, tokenizer: Any = None, seed: int = 0) -> Path:
    """Save a tiny random LlamaForCausalLM and its tokenizer to `out_dir`, ready for
    `from_pretrained`. About 100k parameters."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    tokenizer = tokenizer if tokenizer is not None else build_tokenizer()
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=False,
        # the default (0.02) leaves a model this small stuck at near-uniform predictions that
        # LoRA can barely move; wider weights give training something to visibly change
        initializer_range=0.1,
    )
    torch.manual_seed(seed)
    # transformers versions differ on whether this is typed
    model = LlamaForCausalLM(config)  # type: ignore[no-untyped-call,unused-ignore]
    out = Path(out_dir)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m llama_finetune.tiny OUT_DIR", file=sys.stderr)
        return 2
    out = build_tiny_llama(args[0])
    print(f"tiny random Llama saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
