"""
Compare a fine-tuned adapter with its base model.

    python -m llama_finetune.evaluate outputs/llama-3.2-1b-lora
    python -m llama_finetune.evaluate outputs/llama-3.2-1b-lora --data data/my-test-set.jsonl --samples 10

Prints the loss and perplexity of both models on the run's held-out examples, and writes
`eval.json` and `eval_report.md` (with side-by-side answers) to the run's folder.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from llama_finetune.evaluation import evaluate_run, plural
from llama_finetune.generation import Settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llama_finetune.evaluate",
        description="Compare a fine-tuned adapter with its base model.",
    )
    parser.add_argument("run", help="a training output_dir (with train_config.yaml and adapter/)")
    parser.add_argument("--data", help="a JSONL file to evaluate on instead of the run's eval split")
    parser.add_argument("--samples", type=int, default=5, help="examples to answer side by side (default 5)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    # greedy, so the comparison is the same every time it's run
    settings = Settings(max_new_tokens=args.max_new_tokens, temperature=0)
    report = evaluate_run(args.run, args.data, args.samples, settings, args.batch_size)
    out = Path(args.run)
    (out / "eval.json").write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n")
    (out / "eval_report.md").write_text(report.markdown(), encoding="utf-8")

    b, t = report.loss.base, report.loss.tuned
    print(f"{plural(t.examples, 'example')} from {report.data}, {plural(t.tokens, 'answer token')}")
    print(f"  base model  loss {b.loss:.4f}  perplexity {b.perplexity:.2f}")
    print(f"  fine-tuned  loss {t.loss:.4f}  perplexity {t.perplexity:.2f}  ({report.loss.change:+.1%})")
    print(f"side-by-side answers in {out / 'eval_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
