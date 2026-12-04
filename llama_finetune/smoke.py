"""
Check that the whole pipeline works on this machine, in a minute, with no GPU and no download.

    python -m llama_finetune.smoke
    python -m llama_finetune.smoke --keep outputs/smoke   # keep the files to look at

It builds the tiny random Llama from `llama_finetune.tiny` and runs every command on it, each as
its own process, exactly as you would: train a LoRA adapter, evaluate it, merge it, generate,
and chat. If all of them finish, the install is good and any problem with a real model is about
the model (memory, access to the weights), not the code.

The tiny model is untrained, so nothing it writes means anything. This checks plumbing only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from llama_finetune.tiny import SAMPLE_DATA

# used when the package was installed without the repo's data folder
FALLBACK_DATA = [
    {"instruction": "Say hello.", "output": "Hello!"},
    {"instruction": "What is 2 + 2?", "output": "4"},
    {"instruction": "Name a primary colour.", "output": "Red."},
    {"instruction": "What is the capital of France?", "output": "Paris."},
    {"instruction": "Give an antonym of hot.", "output": "Cold."},
    {"instruction": "Spell cat backwards.", "output": "tac"},
    {"instruction": "How many legs does a spider have?", "output": "Eight."},
    {"instruction": "What comes after Monday?", "output": "Tuesday."},
]


class SmokeError(RuntimeError):
    pass


@dataclass
class Step:
    name: str
    seconds: float


def _run(name: str, args: Sequence[str], stdin: str | None = None) -> str:
    """Run `python -m llama_finetune.<args>` and return its output, or raise with what it said."""
    cmd = [sys.executable, "-m", *args]
    proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-20:])
        raise SmokeError(f"{name} failed (exit {proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc.stdout


def _expect(path: Path, step: str) -> None:
    if not path.exists():
        raise SmokeError(f"{step} finished but didn't write {path}")


def run_smoke(work: str | Path, steps: int = 20, log: bool = True) -> list[Step]:
    """Run the pipeline in `work` (which should be empty or not exist yet)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    model, run, merged = work / "tiny-llama", work / "run", work / "merged"
    data = SAMPLE_DATA
    if not data.exists():
        data = work / "data.jsonl"
        data.write_text("".join(json.dumps(r) + "\n" for r in FALLBACK_DATA), encoding="utf-8")

    done: list[Step] = []

    def step(name: str, args: Sequence[str], stdin: str | None = None) -> str:
        if log:
            print(f"{name} ...", end=" ", flush=True)
        start = time.perf_counter()
        out = _run(name, args, stdin)
        done.append(Step(name, round(time.perf_counter() - start, 1)))
        if log:
            print(f"ok ({done[-1].seconds}s)")
        return out

    step("build the tiny model", ["llama_finetune.tiny", str(model)])
    step(
        "train a LoRA adapter",
        [
            "llama_finetune.train",
            "--set",
            f"model_name={model}",
            f"dataset={data}",
            f"output_dir={run}",
            f"max_steps={steps}",
            "load_in_4bit=false",
            "per_device_train_batch_size=4",
            "gradient_accumulation_steps=1",
            "learning_rate=0.02",
            "lora_r=4",
            "lora_alpha=8",
            "logging_steps=5",
            "eval_steps=1000",
            "save_steps=1000",
            "gradient_checkpointing=false",
        ],
    )
    _expect(run / "adapter" / "adapter_model.safetensors", "training")

    step(
        "evaluate against the base model",
        ["llama_finetune.evaluate", str(run), "--samples", "2", "--max-new-tokens", "8"],
    )
    _expect(run / "eval_report.md", "evaluation")

    step(
        "merge the adapter", ["llama_finetune.merge", str(run / "adapter"), str(merged), "--dtype", "float32"]
    )
    _expect(merged / "config.json", "merging")

    out = step(
        "generate from the merged model",
        ["llama_finetune.generate", str(merged), "-p", "Say hello.", "--max-new-tokens", "8", "--seed", "0"],
    )
    if not out.strip():
        raise SmokeError("generate printed nothing")

    out = step(
        "chat with the adapter",
        ["llama_finetune.chat", str(model), "--adapter", str(run / "adapter"), "--max-new-tokens", "8"],
        stdin="Say hello.\n/reset\n/exit\n",
    )
    if "bot>" not in out or "(conversation cleared)" not in out:
        raise SmokeError(f"chat didn't answer as expected:\n{out}")
    return done


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llama_finetune.smoke",
        description="Run the whole pipeline on a tiny random model to check the install.",
    )
    parser.add_argument(
        "--keep", metavar="DIR", help="work in DIR and keep the files (default: a temp folder)"
    )
    parser.add_argument("--steps", type=int, default=20, help="training steps (default 20)")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    try:
        if args.keep:
            run_smoke(args.keep, args.steps)
        else:
            with tempfile.TemporaryDirectory(prefix="llama-finetune-smoke-") as tmp:
                run_smoke(tmp, args.steps)
    except SmokeError as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    print(f"all steps passed in {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
