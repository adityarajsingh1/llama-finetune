import pytest

from llama_finetune.chat_format import LLAMA3_CHAT_TEMPLATE, TemplateError, ensure_chat_template, render
from llama_finetune.tiny import build_tokenizer

CHAT = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Name a prime."},
    {"role": "assistant", "content": "7"},
    {"role": "user", "content": "Another?"},
    {"role": "assistant", "content": "11"},
]


def test_llama3_format(tokenizer):
    r = render(tokenizer, CHAT[:3])
    assert r.text == (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nName a prime.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n7<|eot_id|>"
    )
    # only the reply and its end-of-turn token are learned, not the header before it
    assert r.target_text() == "7<|eot_id|>"


def test_every_assistant_turn_is_a_target(tokenizer):
    r = render(tokenizer, CHAT)
    assert [r.text[a:b] for a, b in r.targets] == ["7<|eot_id|>", "11<|eot_id|>"]
    assert r.text.endswith("11<|eot_id|>")


def test_conversation_without_a_reply(tokenizer):
    with pytest.raises(TemplateError, match="no assistant reply"):
        render(tokenizer, CHAT[:2])


class RewritingTokenizer:
    """A template that drops old assistant turns, like some reasoning models do with 'thinking'."""

    chat_template = "x"

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False):
        last = len(conversation) - 1
        parts = [
            f"[{m['role']}] {m['content']}"
            for i, m in enumerate(conversation)
            if m["role"] != "assistant" or i == last
        ]
        return "\n".join(parts) + ("\n[assistant] " if add_generation_prompt else "")


def test_templates_that_rewrite_history_are_refused():
    with pytest.raises(TemplateError, match="renders earlier turns differently"):
        render(RewritingTokenizer(), CHAT)


def test_fallback_template_is_added_only_when_missing():
    tok = build_tokenizer(chat_template=False)
    assert ensure_chat_template(tok) is True
    assert tok.chat_template == LLAMA3_CHAT_TEMPLATE
    assert ensure_chat_template(tok) is False


def test_fallback_needs_llama_tokens():
    class Other:
        chat_template = None

        def get_vocab(self):
            return {"<s>": 0}

    with pytest.raises(TemplateError, match="<\\|start_header_id\\|>"):
        ensure_chat_template(Other())
