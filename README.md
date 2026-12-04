# llama-finetune

Scripts for fine-tuning a small Llama model (Llama 3.2 1B Instruct by default) with LoRA, or QLoRA on a CUDA GPU, on your own instruction data in a JSONL file.

I wanted something smaller than the big training frameworks: a handful of files I can read end to end, that take a JSONL file of examples and give back a LoRA adapter (and, if I want, a merged model), with tests that run on a laptop CPU in seconds.

## Status

Training, evaluation, merging and generation all work, and run end to end on a tiny model in CI. I haven't trained a real model with it, so there are no results here, and there won't be until I've run it myself on a GPU.

Everything is driven by one config. It's a dataclass filled from a YAML file ([configs/default.yaml](configs/default.yaml)) plus `key=value` overrides, which checks types and values up front, so a typo like `lerning_rate` is an error instead of a silent default:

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

## What the model is trained on

Each example is rendered with the model's own chat template (the special tokens that mark who's speaking), because fine-tuning on a different format teaches the model a format nobody will send it. Base models without a template get Llama 3's.

Only the assistant's replies are learned. The system prompt and the user's messages are part of the input, but their tokens get the label -100, so the loss ignores them ("prompt masking"). The end-of-turn token after each reply is learned too, so the model learns when to stop. Examples longer than `max_length` are cut at the end; if that leaves no reply, the example is dropped and listed, so a `max_length` that's too short shows up straight away.

To see exactly what will be trained on:

```bash
python -m llama_finetune.data --config configs/default.yaml
```

It loads the tokenizer for `model_name` (Llama models need `huggingface-cli login` and access approved on the hub; `--tokenizer` takes a local folder instead), splits and tokenizes the data, and prints each example with the learned part marked:

```
train: 22/22 examples, 2120 tokens, 1108 trained on (52%)
eval:  2/2 examples, 198 tokens, 82 trained on (41%)

--- training example 2 (88 tokens; the «marked» part is learned) ---
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Write a SQL query that counts the orders per customer in a table called orders with a customer_id column.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

«SELECT customer_id, COUNT(*) AS order_count
FROM orders
GROUP BY customer_id;<|eot_id|>»
```

That output is from the small tokenizer the tests build from the sample data, so the token counts are lower than Llama's would be; the text and the marked parts are the same. The split happens before `max_train_samples` is applied, so training on fewer examples never changes the eval set.

## Training

```bash
pip install -e .
huggingface-cli login     # Llama weights need an account with access approved on the hub
python -m llama_finetune.train --config configs/default.yaml
```

This trains a LoRA adapter: the base model stays frozen, and small low-rank matrices next to the attention and MLP projections (`lora_target_modules`) are trained instead. With the default `lora_r: 16` on all seven projections, that's around 1% of a 1B model's parameters. The output in `output_dir` is:

- `adapter/`: the LoRA weights (tens of megabytes, not gigabytes) and the tokenizer, loadable with peft
- `train_config.yaml`: the full config the run used, defaults included, so it can be repeated exactly
- `metrics.json`: train and eval loss, steps, examples and runtime
- `checkpoint-*/`: intermediate checkpoints, the last `save_total_limit` of them

The same config always gives the same split, the same LoRA initialisation and the same data order.

### QLoRA

With `load_in_4bit: true` (the default) and a CUDA GPU, the base model is loaded in 4-bit NF4 with double quantization, as in the QLoRA paper, which takes its weights from about 2 bytes per parameter down to about half a byte. The LoRA layers still train in 16-bit (bfloat16 where the GPU supports it). It needs bitsandbytes:

```bash
pip install -e ".[qlora]"
```

Without a CUDA GPU, the same config loads the model in float32 and trains plain LoRA, and says so. `optim: paged_adamw_8bit` saves more memory on a GPU by keeping the optimizer state in 8-bit.

### Batch size and gradient accumulation

The model is updated once every `per_device_train_batch_size × gradient_accumulation_steps` examples. When memory is tight, lower the per-device batch and raise the accumulation to keep the same training. Or set `batch_size` (examples per update) and the accumulation is worked out for you:

```bash
python -m llama_finetune.train --config configs/default.yaml --set batch_size=16 per_device_train_batch_size=2
# 8 batches of 2 are accumulated per update
```

Accumulating 2 batches of 2 gives the same update as one batch of 4: the loss is averaged over all the learned tokens in the update, not batch by batch. A test checks exactly that, comparing the adapter weights after one step each way.

### Trying it without a GPU or a download

`llama_finetune.tiny` builds a tiny, randomly initialised model with Llama's architecture and a tokenizer with Llama 3's special tokens. It's what the tests use, and it lets you run the whole pipeline on a laptop CPU in a few seconds:

```bash
python -m llama_finetune.tiny outputs/tiny-llama
python -m llama_finetune.train --config configs/default.yaml --set model_name=outputs/tiny-llama max_steps=20 output_dir=outputs/tiny-run
```

The tiny model starts from random weights, so whatever it learns from 22 examples is meaningless. It only shows that the data, masking, LoRA and saving all work together.

To check an install in one go, the smoke test builds the tiny model in a temporary folder and runs every command below on it, each in its own process: train, evaluate, merge, generate and chat.

```bash
python -m llama_finetune.smoke                      # about 30 seconds on a laptop CPU
python -m llama_finetune.smoke --keep outputs/smoke # keep the files to look at
```

If it passes, the code works on your machine, and a problem with a real model is about memory or access to the weights. CI runs it from a regular `pip install .`, outside the repo.

## Merging

```bash
python -m llama_finetune.merge outputs/llama-3.2-1b-lora/adapter outputs/llama-3.2-1b-merged
```

This folds the LoRA update into the base weights and saves an ordinary model folder, with the tokenizer from the adapter (so the chat template and pad token are the ones it was trained with). Anything that loads Hugging Face models can use it without peft, and it's the starting point for converting to other formats, like GGUF for llama.cpp.

The base model is read from the adapter's config, or `--base` if it has moved. It's always loaded in 16 or 32-bit for merging, even after QLoRA training: merging into 4-bit weights would round the update away. The output is bfloat16 by default (`--dtype` to change it), which is what Llama weights come in. A test checks that the merged model gives the same outputs as the base model with the adapter on top.

## Generating and chatting

```bash
# one or more prompts; several are generated as one batch
python -m llama_finetune.generate outputs/llama-3.2-1b-merged -p "Give me three tips for staying focused."

# or the base model with the adapter on top, without merging
python -m llama_finetune.generate meta-llama/Llama-3.2-1B-Instruct --adapter outputs/llama-3.2-1b-lora/adapter -p "..."

# a chat in the terminal: /reset, /system TEXT, /exit
python -m llama_finetune.chat outputs/llama-3.2-1b-merged --system "Answer in one short paragraph."
```

Prompts go through the same chat template as training, and generation stops at the end-of-turn token. `--temperature 0` is greedy decoding, which gives the same answer every time; with sampling, `--seed` makes it repeatable. The chat sends the whole conversation each turn and drops the oldest exchanges once it's longer than `--max-context` tokens, keeping the system prompt.

From Python:

```python
from llama_finetune.generation import Generator, Settings

gen = Generator.load("outputs/llama-3.2-1b-merged")
gen.generate(
    [[{"role": "user", "content": "What's a hash table?"}], [{"role": "user", "content": "And a heap?"}]],
    Settings(max_new_tokens=200, temperature=0),
)
```

All of this also runs on the tiny model from the section above (merge `outputs/tiny-run/adapter` after the 20-step run), which is a quick way to check the commands work. Its replies are random tokens, since it was never really trained.

## Evaluation

```bash
python -m llama_finetune.evaluate outputs/llama-3.2-1b-lora
python -m llama_finetune.evaluate outputs/llama-3.2-1b-lora --data data/my-test-set.jsonl --samples 10
```

This compares the fine-tuned model with the base model it started from. By default it uses the run's held-out examples, rebuilt from the saved `train_config.yaml` with the same data and seed, so they're the ones the training never saw. `--data` evaluates on every example of another file instead.

It reports two things:

- **Loss and perplexity** on the answers, for both models. The loss is computed the same way as in training (same chat template, only the assistant's tokens count), and averaged over tokens rather than examples, so long answers count for what they are. The base model is the same weights with the adapter switched off, not a second copy in memory.
- **Side-by-side answers** for the first few examples (`--samples`, default 5): the prompt, the reference answer, and what each model wrote, with greedy decoding so a rerun gives the same text.

Everything goes in the run's folder: `eval.json` for scripts and `eval_report.md` to read. Here is the summary from the smoke test's 20-step run on the tiny model, just to show the format; the numbers mean nothing:

```text
1 example from the held-out split of data/sample.jsonl, 17 answer tokens
  base model  loss 6.6138  perplexity 745.32
  fine-tuned  loss 5.9683  perplexity 390.85  (-9.8%)
```

A lower loss on held-out examples says the model got closer to answers like yours. It doesn't say the answers are good, which is what the side-by-side section is for. With a small dataset the held-out split is only a few examples, so for a real comparison keep a separate test file and pass it with `--data`.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on every push and pull request, plus the smoke test from a regular install. The tests train the tiny model on CPU, so they need no GPU, no downloads and no Hugging Face account.

## License

MIT
