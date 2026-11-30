import json
from pathlib import Path

import pytest

from llama_finetune.config import Config, load_config
from llama_finetune.records import DataError, Example, load_examples, main, split_examples, stats, to_messages

ROOT = Path(__file__).parent.parent


def write(tmp_path, *records):
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in records) + "\n")
    return path


def test_instruction_format():
    assert to_messages(
        {"instruction": "Translate to German.", "input": "Good morning", "output": "Guten Morgen"}
    ) == [
        {"role": "user", "content": "Translate to German.\n\nGood morning"},
        {"role": "assistant", "content": "Guten Morgen"},
    ]
    # input is optional, and an empty one is the same as none
    assert to_messages({"instruction": "Say hi.", "input": " ", "output": "Hi!"})[0]["content"] == "Say hi."


def test_chat_format_and_system_prompt():
    chat = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
    assert to_messages(chat, system_prompt="Be nice.")[0] == {"role": "system", "content": "Be nice."}
    own = {"messages": [{"role": "system", "content": "Be brief."}, *chat["messages"]]}
    # a conversation's own system message wins over the default one
    assert [m["content"] for m in to_messages(own, system_prompt="Be nice.")] == ["Be brief.", "Hi", "Hello!"]


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ([1, 2], "expected a JSON object"),
        ({"prompt": "x", "completion": "y"}, "expected 'messages', or 'instruction' and 'output'"),
        ({"instruction": "x"}, "'output' is empty"),
        ({"instruction": "  ", "output": "y"}, "'instruction' is empty"),
        ({"instruction": "x", "output": 3}, "'output' should be text"),
        ({"instruction": "x", "output": "y", "lang": "en"}, "unexpected key"),
        ({"messages": []}, "non-empty list"),
        ({"messages": [{"role": "user", "text": "hi"}]}, "exactly 'role' and 'content'"),
        ({"messages": [{"role": "bot", "content": "hi"}]}, "role 'bot'"),
        ({"messages": [{"role": "user", "content": " "}]}, "has no text"),
        ({"messages": [{"role": "user", "content": "hi"}]}, "should end with an assistant message"),
        ({"messages": [{"role": "assistant", "content": "hi"}]}, "take turns, starting with the user"),
        ({"messages": [{"role": "system", "content": "s"}]}, "no user message"),
        (
            {"messages": [{"role": "user", "content": "a"}, {"role": "system", "content": "s"}]},
            "system message can only come first",
        ),
        (
            {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
            "take turns",
        ),
    ],
)
def test_invalid_records(record, message):
    with pytest.raises(ValueError, match=message):
        to_messages(record)


def test_all_problems_are_reported_with_line_numbers(tmp_path):
    path = write(
        tmp_path,
        {"instruction": "ok", "output": "fine"},
        "{not json",
        "",
        {"instruction": "x"},
    )
    with pytest.raises(DataError) as err:
        load_examples(path)
    assert err.value.problems == [
        f"{path}:2: not valid JSON (Expecting property name enclosed in double quotes)",
        f"{path}:4: 'output' is empty",
    ]
    assert str(err.value).startswith("2 problem(s):")


def test_empty_file(tmp_path):
    with pytest.raises(DataError, match="no examples"):
        load_examples(write(tmp_path, ""))


def test_the_sample_data_is_valid():
    examples = load_examples(ROOT / "data" / "sample.jsonl")
    s = stats(examples)
    assert s.examples == 24
    assert s.multi_turn == 1 and s.with_system == 3
    assert all(ex.source.startswith(str(ROOT / "data" / "sample.jsonl")) for ex in examples)
    # the default config points at it
    assert load_config(ROOT / "configs" / "default.yaml").dataset == "data/sample.jsonl"


def test_split_is_repeatable_and_disjoint():
    examples = [
        Example([{"role": "user", "content": str(i)}, {"role": "assistant", "content": "x"}])
        for i in range(20)
    ]
    n_eval = Config(eval_size=0.1).eval_count(len(examples))
    train, held_out = split_examples(examples, n_eval, seed=1)
    assert (len(train), len(held_out)) == (18, 2)
    assert split_examples(examples, n_eval, seed=1) == (train, held_out)
    assert split_examples(examples, n_eval, seed=2) != (train, held_out)
    assert not {id(e) for e in train} & {id(e) for e in held_out}
    assert split_examples(examples, 0)[1] == []
    with pytest.raises(ValueError, match="can't hold out 20 of 20"):
        split_examples(examples, 20)


def test_command_line(tmp_path, capsys):
    assert main([str(ROOT / "data" / "sample.jsonl")]) == 0
    assert "24 examples, 1 multi-turn" in capsys.readouterr().out
    assert main([str(write(tmp_path, {"instruction": "x"}))]) == 1
    assert "'output' is empty" in capsys.readouterr().err
    assert main([]) == 2
