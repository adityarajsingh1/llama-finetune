"""
A small chat loop in the terminal, for trying a fine-tuned model by hand.

    python -m llama_finetune.chat outputs/llama-3.2-1b-merged
    python -m llama_finetune.chat meta-llama/Llama-3.2-1B-Instruct --adapter outputs/run/adapter

The whole conversation is sent each turn, so the model sees what was said before. When it gets
longer than `--max-context` tokens, the oldest exchanges are dropped (the system prompt is kept).

Commands: /reset starts over, /system TEXT sets the system prompt (and starts over), /exit quits.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from llama_finetune.generate import add_generation_args, settings_from
from llama_finetune.generation import Generator, Settings
from llama_finetune.records import Message

HELP = "/reset starts over, /system TEXT sets the system prompt, /exit quits"


class ChatSession:
    def __init__(self, gen: Generator, settings: Settings, system: str = "", max_context: int = 4096) -> None:
        self.gen = gen
        self.settings = settings
        self.system = system
        self.max_context = max_context
        self.history: list[Message] = []

    def messages(self) -> list[Message]:
        head: list[Message] = [{"role": "system", "content": self.system}] if self.system else []
        return head + self.history

    def _tokens(self, messages: list[Message]) -> int:
        return len(self.gen.tokenizer(self.gen.prompt(messages), add_special_tokens=False)["input_ids"])

    def _fit(self) -> None:
        # leave room for the reply; drop whole exchanges (user + assistant) from the front, but
        # always keep the message just sent
        budget = self.max_context - self.settings.max_new_tokens
        while len(self.history) > 1 and self._tokens(self.messages()) > budget:
            self.history = self.history[2:]

    def send(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        self._fit()
        reply = self.gen.reply(self.messages(), self.settings)
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def handle(self, line: str) -> str | None:
        """Process one line of input. Returns what to print, or None to quit."""
        line = line.strip()
        if not line:
            return ""
        if line in ("/exit", "/quit"):
            return None
        if line == "/reset":
            self.history = []
            return "(conversation cleared)"
        if line.startswith("/system"):
            self.system = line.removeprefix("/system").strip()
            self.history = []
            return f"(system prompt {'set' if self.system else 'cleared'}, conversation cleared)"
        if line.startswith("/"):
            return f"(unknown command; {HELP})"
        return self.send(line)


def run(
    session: ChatSession, read: Callable[[str], str] = input, write: Callable[[str], None] = print
) -> None:
    write(f"Chatting with the model. {HELP}.")
    while True:
        try:
            line = read("you> ")
        except (EOFError, KeyboardInterrupt):
            write("")
            return
        out = session.handle(line)
        if out is None:
            return
        if out:
            write(out if out.startswith("(") else f"bot> {out}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llama_finetune.chat", description="Chat with a fine-tuned model."
    )
    add_generation_args(parser)
    parser.add_argument(
        "--max-context", type=int, default=4096, help="tokens of history to keep (default 4096)"
    )
    args = parser.parse_args(argv)
    gen = Generator.load(args.model, args.adapter, args.load_in_4bit)
    run(ChatSession(gen, settings_from(args), args.system, args.max_context))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
