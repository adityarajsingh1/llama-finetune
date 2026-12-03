"""
Generate replies from the command line.

    python -m llama_finetune.generate outputs/llama-3.2-1b-merged -p "Give me three tips for focus."
    python -m llama_finetune.generate meta-llama/Llama-3.2-1B-Instruct --adapter outputs/run/adapter \\
        -p "First question" -p "Second question" --temperature 0
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from llama_finetune.generation import Generator, Settings, conversation


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", help="a merged model folder, or the base model when using --adapter")
    parser.add_argument("--adapter", help="a LoRA adapter folder to apply on top of the model")
    parser.add_argument("--4bit", dest="load_in_4bit", action="store_true", help="load in 4-bit (CUDA only)")
    parser.add_argument("--system", default="", help="system prompt")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7, help="0 for greedy decoding")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, help="for repeatable sampling")


def settings_from(args: argparse.Namespace) -> Settings:
    return Settings(
        max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, seed=args.seed
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llama_finetune.generate", description="Generate replies from a fine-tuned model."
    )
    add_generation_args(parser)
    parser.add_argument("-p", "--prompt", action="append", required=True, help="repeatable; run as one batch")
    args = parser.parse_args(argv)
    gen = Generator.load(args.model, args.adapter, args.load_in_4bit)
    replies = gen.generate([conversation(p, args.system) for p in args.prompt], settings_from(args))
    for prompt, reply in zip(args.prompt, replies, strict=True):
        if len(args.prompt) > 1:
            print(f"> {prompt}")
        print(reply)
        if len(args.prompt) > 1:
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
