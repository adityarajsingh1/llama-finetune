import pytest

from llama_finetune.generate import main
from llama_finetune.generation import Generator, Settings, conversation

torch = pytest.importorskip("torch")
GREEDY = Settings(max_new_tokens=12, temperature=0)


@pytest.fixture(scope="module")
def gen(tiny_llama):
    return Generator.load(str(tiny_llama))


def test_settings():
    assert Settings(temperature=0).generate_kwargs() == {
        "max_new_tokens": 256,
        "repetition_penalty": 1.0,
        "do_sample": False,
    }
    assert Settings().generate_kwargs()["do_sample"] is True
    with pytest.raises(ValueError):
        Settings(max_new_tokens=0).generate_kwargs()
    with pytest.raises(ValueError):
        Settings(temperature=-1).generate_kwargs()


def test_prompt_ends_with_the_assistant_header(gen):
    p = gen.prompt(conversation("Hi", system="Be brief."))
    assert p.startswith("<|begin_of_text|><|start_header_id|>system")
    assert p.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    assert gen.tokenizer.convert_tokens_to_ids("<|eot_id|>") in gen.stop_ids


def test_greedy_is_repeatable(gen):
    a = gen.reply(conversation("What is the capital of Australia?"), GREEDY)
    assert a == gen.reply(conversation("What is the capital of Australia?"), GREEDY)
    assert a
    assert "<|" not in a  # special tokens are stripped


def test_sampling_with_a_seed_is_repeatable(gen):
    s = Settings(max_new_tokens=12, temperature=1.0, seed=3)
    assert gen.reply(conversation("Hi"), s) == gen.reply(conversation("Hi"), s)


def test_batching_gives_the_same_replies_as_one_at_a_time(gen):
    # prompts of very different lengths, so the batch really needs padding
    prompts = ["Hi", "Write a SQL query that counts the orders per customer in a table called orders."]
    batched = gen.generate([conversation(p) for p in prompts], GREEDY)
    assert batched == [gen.reply(conversation(p), GREEDY) for p in prompts]
    assert gen.tokenizer.padding_side == "right"  # put back for training


def test_command_line(tiny_llama, capsys):
    assert main([str(tiny_llama), "-p", "Hi", "--temperature", "0", "--max-new-tokens", "5"]) == 0
    one = capsys.readouterr().out
    assert one.strip() and not one.startswith(">")
    assert (
        main([str(tiny_llama), "-p", "Hi", "-p", "Bye", "--temperature", "0", "--max-new-tokens", "5"]) == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("> Hi\n" + one) and "> Bye\n" in out
