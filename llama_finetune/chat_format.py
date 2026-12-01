"""
Turning a conversation into the exact text the model is trained on, and finding which parts of
that text the model should learn to write.

Instruct models are trained on a chat template: special tokens that mark where each message
starts and who wrote it. Fine-tuning has to use the same template the model was trained with, or
it learns a format nobody will ever send it. So the text comes from the tokenizer's own
`apply_chat_template`, and the template below is only a fallback for tokenizers that don't ship
one (base models, mostly).

The second job is finding the assistant's replies in that text. Only those characters become
training labels; the system prompt and the user's messages are context the model reads but isn't
graded on ("prompt masking"). Without it, part of every training step goes into teaching the model
to write user questions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from llama_finetune.records import Message

# Llama 3's format, without the date line the official 3.1+ template adds to the system message.
# Used only when a tokenizer has no chat template of its own.
LLAMA3_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}"
    "{{ message['content'] | trim }}{{ '<|eot_id|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
)
LLAMA3_SPECIAL_TOKENS = ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]


class ChatTokenizer(Protocol):
    """The part of a Hugging Face tokenizer this module uses."""

    chat_template: str | None

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...


class TemplateError(ValueError):
    """The chat template can't be used for prompt masking."""


@dataclass
class Rendered:
    """A conversation as training text, with the character ranges the model should learn."""

    text: str
    # [start, end) character ranges of each assistant reply, including the end-of-turn marker
    # that follows it, so the model also learns when to stop
    targets: list[tuple[int, int]]

    def target_text(self) -> str:
        return "".join(self.text[a:b] for a, b in self.targets)


def ensure_chat_template(tokenizer: ChatTokenizer) -> bool:
    """Give a tokenizer without a chat template the Llama 3 one. Returns True if it was added.

    The fallback needs Llama 3's special tokens; a tokenizer without them (a model from another
    family, say) has to bring its own template.
    """
    if tokenizer.chat_template:
        return False
    vocab: dict[str, int] = getattr(tokenizer, "get_vocab", dict)()
    missing = [t for t in LLAMA3_SPECIAL_TOKENS if t not in vocab]
    if missing:
        raise TemplateError(
            "the tokenizer has no chat template, and the Llama 3 fallback needs tokens it doesn't "
            f"have ({', '.join(missing)}); use a tokenizer with a chat template"
        )
    tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE
    return True


def _render(tokenizer: ChatTokenizer, messages: Sequence[Message], generation_prompt: bool) -> str:
    text = tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=generation_prompt
    )
    if not isinstance(text, str):
        raise TemplateError(f"apply_chat_template returned {type(text).__name__}, expected text")
    return text


def render(tokenizer: ChatTokenizer, messages: Sequence[Message]) -> Rendered:
    """Render a conversation and find each assistant reply in it.

    A reply's range starts where the template for the conversation so far, plus the assistant's
    header, ends, and stops where the conversation up to and including that reply ends. That only
    works if rendering a longer conversation never changes the text of a shorter one, which holds
    for Llama, Mistral, Qwen and most chat templates. Templates that rewrite earlier turns (some
    reasoning models drop old "thinking" sections) break it, and get a clear error instead of
    silently wrong labels.
    """
    text = _render(tokenizer, messages, generation_prompt=False)
    targets: list[tuple[int, int]] = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        before = _render(tokenizer, messages[:i], generation_prompt=True)
        through = _render(tokenizer, messages[: i + 1], generation_prompt=False)
        if not (text.startswith(through) and through.startswith(before)):
            raise TemplateError(
                "the chat template renders earlier turns differently once later ones are added, "
                "so the assistant's replies can't be located for prompt masking"
            )
        if message["content"].strip() not in through[len(before) :]:
            raise TemplateError("the chat template changes the assistant's reply; can't mask it reliably")
        targets.append((len(before), len(through)))
    if not targets:
        raise TemplateError("the conversation has no assistant reply to learn from")
    return Rendered(text=text, targets=targets)
