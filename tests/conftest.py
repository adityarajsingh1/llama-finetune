from pathlib import Path

import pytest

from llama_finetune.tiny import build_tokenizer

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def tokenizer():
    """A small Llama-3-style tokenizer built from the sample data, so tests need no downloads."""
    return build_tokenizer()


@pytest.fixture(scope="session")
def tiny_llama(tmp_path_factory):
    """A tiny random Llama saved to disk, loadable with from_pretrained."""
    pytest.importorskip("torch")
    from llama_finetune.tiny import build_tiny_llama

    return build_tiny_llama(tmp_path_factory.mktemp("tiny-llama"))
