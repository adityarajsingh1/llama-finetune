import pytest

from llama_finetune import smoke

pytest.importorskip("peft")


def test_the_whole_pipeline_runs_on_the_tiny_model(tmp_path, capsys):
    """Every command, each in its own process, the way a user runs them."""
    steps = smoke.run_smoke(tmp_path, steps=4, log=False)
    assert [s.name for s in steps] == [
        "build the tiny model",
        "train a LoRA adapter",
        "evaluate against the base model",
        "merge the adapter",
        "generate from the merged model",
        "chat with the adapter",
    ]
    for path in ["run/adapter/adapter_model.safetensors", "run/eval.json", "merged/config.json"]:
        assert (tmp_path / path).exists()


def test_a_failing_step_says_which_and_why():
    with pytest.raises(smoke.SmokeError, match=r"merge the adapter failed \(exit 2\)"):
        smoke._run("merge the adapter", ["llama_finetune.merge"])


def test_the_fallback_data_is_valid(tmp_path):
    from llama_finetune.records import load_examples

    path = tmp_path / "data.jsonl"
    path.write_text("".join(__import__("json").dumps(r) + "\n" for r in smoke.FALLBACK_DATA))
    assert len(load_examples(path)) == len(smoke.FALLBACK_DATA)
