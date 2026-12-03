"""
Merging a LoRA adapter into its base model.

    python -m llama_finetune.merge outputs/llama-3.2-1b-lora/adapter outputs/llama-3.2-1b-merged

The adapter on its own needs peft and the base model at load time. Merged, the LoRA update is
folded into the base weights (W + B·A·alpha/r) and the result is a plain model folder that anything
which loads Hugging Face models can use: transformers, vLLM, or llama.cpp after conversion.

The base model is always loaded in 16 or 32-bit here, never 4-bit, even if it was trained with
QLoRA. Folding the update into 4-bit weights would round it away, and a merged 4-bit model can't
be saved in a form other tools load. The adapter itself was trained against the dequantized
weights, so merging into the full-precision ones is what QLoRA intends.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DTYPES = {"float32": "float32", "bfloat16": "bfloat16", "float16": "float16"}


def adapter_base_model(adapter_dir: str | Path) -> str:
    """The base model an adapter was trained on, as peft recorded it."""
    config = Path(adapter_dir) / "adapter_config.json"
    if not config.exists():
        raise FileNotFoundError(f"{adapter_dir} isn't a LoRA adapter (no adapter_config.json)")
    base = json.loads(config.read_text()).get("base_model_name_or_path")
    if not base:
        raise ValueError(f"{config} doesn't say which base model it belongs to; pass --base")
    return str(base)


def load_adapted(adapter_dir: str | Path, base: str | None = None, dtype: str = "float32") -> Any:
    """The base model with the adapter on top, unmerged."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = base or adapter_base_model(adapter_dir)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=getattr(torch, DTYPES[dtype]))
    return PeftModel.from_pretrained(model, str(adapter_dir))


def merge_adapter(
    adapter_dir: str | Path, out_dir: str | Path, base: str | None = None, dtype: str = "bfloat16"
) -> Path:
    """Merge the adapter into the base model and save the result, with the tokenizer, to `out_dir`.

    bfloat16 is the default because that's what Llama weights are distributed in; merging in
    float32 doubles the size for no gain in the final model.
    """
    from llama_finetune.modeling import load_tokenizer

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already has files in it; pick an empty or new folder")
    model = load_adapted(adapter_dir, base, dtype)
    merged = model.merge_and_unload()
    merged.save_pretrained(out)
    # the adapter folder has the tokenizer exactly as it was trained (chat template, pad token)
    load_tokenizer(str(adapter_dir)).save_pretrained(out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llama_finetune.merge", description="Merge a LoRA adapter into its base model."
    )
    parser.add_argument("adapter", help="adapter folder, e.g. outputs/<run>/adapter")
    parser.add_argument("out", help="where to save the merged model (a new or empty folder)")
    parser.add_argument("--base", help="base model, if not the one recorded in the adapter")
    parser.add_argument("--dtype", choices=list(DTYPES), default="bfloat16")
    args = parser.parse_args(argv)
    out = merge_adapter(args.adapter, args.out, base=args.base, dtype=args.dtype)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"merged model saved to {out} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
