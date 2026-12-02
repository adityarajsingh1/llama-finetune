"""Loading the tokenizer and the base model."""

from __future__ import annotations

from typing import Any

from llama_finetune.chat_format import ensure_chat_template

PAD_CANDIDATES = ["<|finetune_right_pad_id|>", "<pad>"]


def pick_pad_token(vocab: dict[str, int], eos_token: str) -> str:
    return next((t for t in PAD_CANDIDATES if t in vocab), eos_token)


def load_tokenizer(name_or_path: str) -> Any:
    """The tokenizer, with a chat template and a pad token.

    Llama 3 ships without a pad token. Llama 3.1 and later reserve `<|finetune_right_pad_id|>` for
    it, so that's used when it exists; otherwise the end-of-sequence token. Either is fine, since
    padding gets label -100 and an attention mask of 0, so it never affects the loss.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    ensure_chat_template(tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = pick_pad_token(tokenizer.get_vocab(), tokenizer.eos_token)
    # pad on the right for training; generation code switches to the left when it batches
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(name_or_path: str) -> Any:
    """The base model in float32 on CPU. Faster setups (GPU, bf16, 4-bit) come with QLoRA support."""
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(name_or_path, dtype=torch.float32)
