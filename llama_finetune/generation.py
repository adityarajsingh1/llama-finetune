"""
Generating replies from a fine-tuned model: a merged model folder, or a base model plus adapter.

    from llama_finetune.generation import Generator

    gen = Generator.load("outputs/llama-3.2-1b-merged")
    gen.reply([{"role": "user", "content": "Give me three tips for focus."}])

Prompts go through the same chat template the model was trained with, ending in the assistant's
header, so the model continues as the assistant. Several conversations can be generated in one
batch; they're padded on the left, so every prompt ends right where generation starts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from llama_finetune.records import Message

# tokens that end an assistant turn in Llama 3 style templates, besides the tokenizer's eos
STOP_TOKENS = ["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"]


@dataclass
class Settings:
    max_new_tokens: int = 256
    # 0 means greedy: always the most likely token, so the same prompt gives the same answer
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    seed: int | None = None

    def generate_kwargs(self) -> dict[str, Any]:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature can't be negative")
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.temperature == 0:
            kwargs["do_sample"] = False
        else:
            kwargs.update(do_sample=True, temperature=self.temperature, top_p=self.top_p)
        return kwargs


class Generator:
    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        vocab = tokenizer.get_vocab()
        ids = {tokenizer.eos_token_id, *(vocab[t] for t in STOP_TOKENS if t in vocab)}
        self.stop_ids = sorted(i for i in ids if i is not None)

    @classmethod
    def load(cls, model: str, adapter: str | None = None, load_in_4bit: bool = False) -> Generator:
        """A merged model folder or hub id, optionally with a LoRA adapter on top (not merged).

        With an adapter, the tokenizer comes from the adapter folder, since that's the one the
        model was trained with.
        """
        from llama_finetune.modeling import load_base_model, load_tokenizer

        base = load_base_model(model, load_in_4bit=load_in_4bit)
        if adapter:
            from peft import PeftModel

            base = PeftModel.from_pretrained(base, adapter)
        return cls(base, load_tokenizer(adapter or model))

    def prompt(self, messages: Sequence[Message]) -> str:
        text = self.tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
        return str(text)

    def generate(
        self, conversations: Sequence[Sequence[Message]], settings: Settings | None = None
    ) -> list[str]:
        """The assistant's next reply for each conversation, in one batch."""
        import torch

        settings = settings or Settings()
        kwargs = settings.generate_kwargs()
        if settings.seed is not None:
            torch.manual_seed(settings.seed)
        # left padding: with right padding, the shorter prompts would have pad tokens between
        # the prompt and the reply
        self.tokenizer.padding_side = "left"
        try:
            batch = self.tokenizer(
                [self.prompt(c) for c in conversations],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,  # the template already starts with the bos token
            ).to(self.model.device)
        finally:
            self.tokenizer.padding_side = "right"
        with torch.no_grad():
            out = self.model.generate(
                **batch,
                eos_token_id=self.stop_ids,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs,
            )
        new_tokens = out[:, batch["input_ids"].shape[1] :]
        return [self.tokenizer.decode(t, skip_special_tokens=True).strip() for t in new_tokens]

    def reply(self, messages: Sequence[Message], settings: Settings | None = None) -> str:
        return self.generate([messages], settings)[0]


def conversation(prompt: str, system: str = "") -> list[Message]:
    messages: list[Message] = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    return messages
