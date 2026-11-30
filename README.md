# llama-finetune

Scripts for fine-tuning a small Llama model (Llama 3.2 1B Instruct by default) with LoRA, or QLoRA on a CUDA GPU, on your own instruction data in a JSONL file.

I wanted something smaller than the big training frameworks: a handful of files I can read end to end, that take a JSONL file of examples and give back a LoRA adapter (and, if I want, a merged model), with tests that run on a laptop CPU in seconds.

## Status

Just started. So far there's the training config and the data loading. The config is a dataclass filled from a YAML file ([configs/default.yaml](configs/default.yaml)) plus `key=value` overrides, which checks types and values up front, so a typo like `lerning_rate` is an error instead of a silent default:

```python
from llama_finetune.config import load_config

cfg = load_config("configs/default.yaml", ["max_steps=50", "lora_r=8"])
cfg.save("outputs/run-1/config.yaml")  # every value, defaults included, so a run can be repeated
```

## Your data

Training data is a JSONL file, one example per line, in either of two formats (they can be mixed):

```jsonl
{"instruction": "Translate the sentence into German.", "input": "Where is the train station?", "output": "Wo ist der Bahnhof?"}
{"messages": [{"role": "system", "content": "Answer in one short paragraph."}, {"role": "user", "content": "Why is the sky blue?"}, {"role": "assistant", "content": "Sunlight contains every colour, ..."}]}
```

The first is the instruction style used by Alpaca-like datasets, where `input` is optional extra context. The second is a chat conversation, which can have several turns. A conversation starts with an optional system message, then the user and the assistant take turns, and it ends with the assistant, since the assistant's replies are what the model learns. `system_prompt` in the config is added to examples that don't have their own system message.

[data/sample.jsonl](data/sample.jsonl) has 24 examples I wrote by hand in both formats. It's there to show the format and to make quick test runs possible, not to teach a model anything. Check your own file before training:

```bash
python -m llama_finetune.records data/sample.jsonl
# data/sample.jsonl: 24 examples, 1 multi-turn, 3 with a system message, 188 characters on average (longest 501)
```

Every problem in the file is listed with its line number, so a large file can be fixed in one go. The eval split is a fixed-seed shuffle (`eval_size` and `seed` in the config), so the same data and seed always hold out the same examples.

Formatting with the model's chat template, training, merging and evaluation come next, in that order. I haven't trained anything with it yet, so there are no results here, and there won't be until I've run it myself.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on every push and pull request.

## License

MIT
