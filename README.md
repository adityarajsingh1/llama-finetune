# llama-finetune

Scripts for fine-tuning a small Llama model (Llama 3.2 1B Instruct by default) with LoRA, or QLoRA on a CUDA GPU, on your own instruction data in a JSONL file.

I wanted something smaller than the big training frameworks: a handful of files I can read end to end, that take a JSONL file of examples and give back a LoRA adapter (and, if I want, a merged model), with tests that run on a laptop CPU in seconds.

## Status

Just started. So far there's the training config: a dataclass filled from a YAML file ([configs/default.yaml](configs/default.yaml)) plus `key=value` overrides, which checks types and values up front, so a typo like `lerning_rate` is an error instead of a silent default:

```python
from llama_finetune.config import load_config

cfg = load_config("configs/default.yaml", ["max_steps=50", "lora_r=8"])
cfg.save("outputs/run-1/config.yaml")  # every value, defaults included, so a run can be repeated
```

Data preparation, training, merging and evaluation come next, in that order. I haven't trained anything with it yet, so there are no results here, and there won't be until I've run it myself.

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
