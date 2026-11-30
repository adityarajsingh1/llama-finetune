"""
Reading training examples from JSONL.

Two formats are accepted, and can be mixed in one file:

- instruction ("Alpaca") style: `{"instruction": ..., "input": ..., "output": ...}`, where
  `input` is optional extra context for the instruction
- chat style: `{"messages": [{"role": "system" | "user" | "assistant", "content": ...}, ...]}`,
  for multi-turn conversations

Both become a list of chat messages, which is what the chat template in the next step works on.
Problems are reported with the file and line number, and all of them at once, so a big file can be
fixed in one pass instead of one error per run.

Check a file from the command line:

    python -m llama_finetune.records data/sample.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

Role = Literal["system", "user", "assistant"]
ROLES: tuple[Role, ...] = ("system", "user", "assistant")


class Message(TypedDict):
    role: Role
    content: str


@dataclass
class Example:
    messages: list[Message]
    # where it came from, for error messages later on
    source: str = ""

    @property
    def turns(self) -> int:
        """Number of assistant replies, i.e. how many answers the model learns from this example."""
        return sum(m["role"] == "assistant" for m in self.messages)


class DataError(ValueError):
    """One or more records in a data file are invalid. `problems` lists each one."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        shown = problems[:20]
        more = f"\n... and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__(f"{len(problems)} problem(s):\n" + "\n".join(shown) + more)


def _text(record: dict[str, Any], key: str, required: bool) -> str:
    value = record.get(key, "")
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"{key!r} should be text, got {type(value).__name__}")
    if required and not value.strip():
        raise ValueError(f"{key!r} is empty")
    return value


def to_messages(record: Any, system_prompt: str = "") -> list[Message]:
    """Turn one record, in either format, into chat messages. Raises ValueError if it's invalid.

    `system_prompt` is added to conversations that don't start with a system message of their own.
    """
    if not isinstance(record, dict):
        raise ValueError(f"expected a JSON object, got {type(record).__name__}")

    if "messages" in record:
        extra = set(record) - {"messages"}
        if extra:
            raise ValueError(f"unexpected key(s) next to 'messages': {', '.join(sorted(extra))}")
        raw = record["messages"]
        if not isinstance(raw, list) or not raw:
            raise ValueError("'messages' should be a non-empty list")
        messages: list[Message] = []
        for i, m in enumerate(raw):
            if not isinstance(m, dict) or set(m) != {"role", "content"}:
                raise ValueError(f"message {i} should have exactly 'role' and 'content'")
            if m["role"] not in ROLES:
                raise ValueError(f"message {i} has role {m['role']!r}; use one of {', '.join(ROLES)}")
            if not isinstance(m["content"], str) or not m["content"].strip():
                raise ValueError(f"message {i} ({m['role']}) has no text")
            messages.append({"role": m["role"], "content": m["content"]})
    elif "instruction" in record or "output" in record:
        extra = set(record) - {"instruction", "input", "output"}
        if extra:
            raise ValueError(f"unexpected key(s): {', '.join(sorted(extra))}")
        instruction = _text(record, "instruction", required=True)
        context = _text(record, "input", required=False)
        output = _text(record, "output", required=True)
        prompt = f"{instruction.strip()}\n\n{context.strip()}" if context.strip() else instruction.strip()
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": output}]
    else:
        raise ValueError("expected 'messages', or 'instruction' and 'output'")

    _check_order(messages)
    if system_prompt and messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def _check_order(messages: list[Message]) -> None:
    # system first (optional), then user and assistant taking turns, ending with the assistant,
    # because the model is trained on the assistant's replies
    rest = messages[1:] if messages[0]["role"] == "system" else messages
    if any(m["role"] == "system" for m in rest):
        raise ValueError("a system message can only come first")
    if not rest:
        raise ValueError("there's no user message")
    for i, m in enumerate(rest):
        expected = "user" if i % 2 == 0 else "assistant"
        if m["role"] != expected:
            raise ValueError(
                f"expected user and assistant to take turns, starting with the user; got {m['role']!r}"
            )
    if rest[-1]["role"] != "assistant":
        raise ValueError(
            "the conversation should end with an assistant message, so there's something to learn"
        )


def load_examples(path: str | Path, system_prompt: str = "") -> list[Example]:
    """Read and check every record in a JSONL file. Blank lines are skipped."""
    path = Path(path)
    examples: list[Example] = []
    problems: list[str] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            where = f"{path}:{lineno}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"{where}: not valid JSON ({e.msg})")
                continue
            try:
                examples.append(Example(to_messages(record, system_prompt), source=where))
            except ValueError as e:
                problems.append(f"{where}: {e}")
    if problems:
        raise DataError(problems)
    if not examples:
        raise DataError([f"{path}: no examples"])
    return examples


def split_examples(
    examples: Sequence[Example], eval_count: int, seed: int = 42
) -> tuple[list[Example], list[Example]]:
    """Shuffle with a fixed seed and hold out `eval_count` examples. The same seed always gives
    the same split, so eval numbers from different runs are comparable."""
    if not 0 <= eval_count < len(examples):
        raise ValueError(f"can't hold out {eval_count} of {len(examples)} examples")
    order = list(examples)
    random.Random(seed).shuffle(order)
    return order[eval_count:], order[:eval_count]


@dataclass
class Stats:
    examples: int
    multi_turn: int
    with_system: int
    mean_chars: float
    max_chars: int


def stats(examples: Sequence[Example]) -> Stats:
    lengths = [sum(len(m["content"]) for m in ex.messages) for ex in examples]
    return Stats(
        examples=len(examples),
        multi_turn=sum(ex.turns > 1 for ex in examples),
        with_system=sum(ex.messages[0]["role"] == "system" for ex in examples),
        mean_chars=sum(lengths) / len(lengths) if lengths else 0.0,
        max_chars=max(lengths, default=0),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m llama_finetune.records FILE.jsonl", file=sys.stderr)
        return 2
    try:
        examples = load_examples(args[0])
    except (DataError, OSError) as e:
        print(f"{args[0]}: {e}", file=sys.stderr)
        return 1
    s = stats(examples)
    print(
        f"{args[0]}: {s.examples} examples, {s.multi_turn} multi-turn, "
        f"{s.with_system} with a system message, "
        f"{s.mean_chars:.0f} characters on average (longest {s.max_chars})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
