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
from collections.abc import Callable, Sequence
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


# looks at a command's output and says what's wrong with it, if anything
Check = Callable[[str], str | None]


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

    def step(name: str, args: Sequence[str], check: Check, stdin: str | None = None) -> None:
        if log:
            print(f"{name} ...", end=" ", flush=True)
        start = time.perf_counter()
        problem = check(_run(name, args, stdin))
        if problem:
            raise SmokeError(f"{name}: {problem}")
        done.append(Step(name, round(time.perf_counter() - start, 1)))
        if log:
            print(f"ok ({done[-1].seconds}s)")

    def wrote(path: Path) -> Check:
        return lambda _: None if path.exists() else f"finished but didn't write {path}"

    step("build the tiny model", ["llama_finetune.tiny", str(model)], wrote(model / "config.json"))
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
        wrote(run / "adapter" / "adapter_model.safetensors"),
    )
    step(
        "evaluate against the base model",
        ["llama_finetune.evaluate", str(run), "--samples", "2", "--max-new-tokens", "8"],
        wrote(run / "eval_report.md"),
    )
    step(
        "merge the adapter",
        ["llama_finetune.merge", str(run / "adapter"), str(merged), "--dtype", "float32"],
        wrote(merged / "config.json"),
    )
    # the model is random, so its reply can be anything, even empty (if the first token it picks
    # is end-of-turn); the checks are only that each command loads the model and gets through
    step(
        "generate from the merged model",
        ["llama_finetune.generate", str(merged), "-p", "Say hello.", "--max-new-tokens", "8", "--seed", "0"],
        lambda out: None if out.endswith("\n") else f"expected a reply line, got {out!r}",
    )
    step(
        "chat with the adapter",
        ["llama_finetune.chat", str(model), "--adapter", str(run / "adapter"), "--max-new-tokens", "8"],
        # /reset only gets an answer if the loop got past the first message
        lambda out: None if "(conversation cleared)" in out else f"unexpected transcript:\n{out}",
        stdin="Say hello.\n/reset\n/exit\n",
    )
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
