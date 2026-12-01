"""A small Llama-3-style tokenizer built from the sample data, so tests need no downloads.

It's a byte-level BPE with Llama 3's special tokens and a real Hugging Face tokenizer class, so
`apply_chat_template`, offsets and special-token handling behave as they do for the real model.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def build_tokenizer(chat_template: bool = True):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    from llama_finetune.chat_format import LLAMA3_CHAT_TEMPLATE, LLAMA3_SPECIAL_TOKENS

    specials = [*LLAMA3_SPECIAL_TOKENS, "<|end_of_text|>"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train([str(ROOT / "data" / "sample.jsonl")], trainer)
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|begin_of_text|>",
        eos_token="<|eot_id|>",
        additional_special_tokens=specials,
    )
    if chat_template:
        hf.chat_template = LLAMA3_CHAT_TEMPLATE
    return hf


@pytest.fixture(scope="session")
def tokenizer():
    return build_tokenizer()
