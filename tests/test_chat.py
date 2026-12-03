import pytest

from llama_finetune.chat import ChatSession, run
from llama_finetune.generation import Settings

pytest.importorskip("torch")


class FakeGenerator:
    """Answers with a count, and remembers what it was sent; tokens are characters."""

    def __init__(self):
        self.sent = []

        class Tok:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": list(text)}

        self.tokenizer = Tok()

    def prompt(self, messages):
        return "".join(f"[{m['role']}]{m['content']}" for m in messages)

    def reply(self, messages, settings):
        self.sent.append(list(messages))
        return f"reply {len(self.sent)}"


def session(**kw):
    return ChatSession(FakeGenerator(), Settings(max_new_tokens=10), **kw)


def test_history_is_sent_each_turn():
    s = session(system="Be brief.")
    assert s.handle("Hi") == "reply 1"
    assert s.handle("And?") == "reply 2"
    assert [m["content"] for m in s.gen.sent[1]] == ["Be brief.", "Hi", "reply 1", "And?"]


def test_commands():
    s = session()
    s.handle("Hi")
    assert s.handle("/reset") == "(conversation cleared)" and s.history == []
    assert s.handle("/system Answer in French.") == "(system prompt set, conversation cleared)"
    assert s.messages() == [{"role": "system", "content": "Answer in French."}]
    assert s.handle("/system") == "(system prompt cleared, conversation cleared)"
    assert s.handle("/nope").startswith("(unknown command")
    assert s.handle("   ") == ""
    assert s.handle("/exit") is None


def test_old_exchanges_are_dropped_to_fit_the_context():
    # budget is 60 - 10 = 50 characters of prompt
    s = session(system="sys", max_context=60)
    for text in ["first question", "second question", "third question"]:
        s.handle(text)
    last = s.gen.sent[-1]
    assert last[0] == {"role": "system", "content": "sys"}  # always kept
    assert last[-1]["content"] == "third question"
    assert "first question" not in [m["content"] for m in last]
    assert len(s.gen.prompt(last)) <= 50


def test_the_newest_message_is_kept_even_if_too_long():
    s = session(max_context=15)
    assert s.handle("x" * 100) == "reply 1"


def test_loop():
    lines = iter(["Hi", "/reset", "/exit", "never read"])
    out = []
    run(session(), read=lambda _: next(lines), write=out.append)
    assert out[1:] == ["bot> reply 1", "(conversation cleared)"]


def test_loop_ends_on_eof():
    def read(_):
        raise EOFError

    out = []
    run(session(), read=read, write=out.append)
    assert out[-1] == ""


def test_with_the_tiny_model(tiny_llama):
    from llama_finetune.generation import Generator

    s = ChatSession(Generator.load(str(tiny_llama)), Settings(max_new_tokens=5, temperature=0))
    assert s.handle("Hi")
    assert len(s.history) == 2 and s.history[1]["role"] == "assistant"
