"""
Training config: one dataclass, filled from a YAML file and then from `key=value` overrides.

    cfg = load_config("configs/default.yaml", ["max_steps=50", "lora_r=8"])

Every field has a default, so an empty file (or no file) is a valid config. Unknown keys are an
error rather than being ignored, because a typo like `lerning_rate` would otherwise train with the
default and nobody would notice until the results looked wrong.
"""

from __future__ import annotations

import types
import typing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class ConfigError(ValueError):
    """A config file or override is invalid. The message says which key and why."""


@dataclass
class Config:
    # --- model ---
    # a Hugging Face hub id or a local folder
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    # QLoRA: load the base model in 4-bit. Only takes effect on a CUDA GPU; ignored elsewhere
    load_in_4bit: bool = True

    # --- data ---
    # a .jsonl file, or a dataset id on the Hugging Face hub
    dataset: str = "data/sample.jsonl"
    dataset_split: str = "train"
    # prepended to every conversation that doesn't have its own system message
    system_prompt: str = ""
    # longer examples are truncated to this many tokens
    max_length: int = 1024
    # held out for evaluation: a fraction below 1, or a number of examples
    eval_size: float = 0.05
    # use only the first N training examples; handy for quick runs
    max_train_samples: int | None = None
    seed: int = 42

    # --- LoRA ---
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))

    # --- training ---
    output_dir: str = "outputs/llama-3.2-1b-lora"
    num_train_epochs: float = 1.0
    # stops after this many optimizer steps when above 0, whatever num_train_epochs says
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    # examples per optimizer step. When set, gradient_accumulation_steps is worked out from it,
    # so lowering per_device_train_batch_size to save memory doesn't change the training itself
    batch_size: int | None = None
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    # any optimizer name the transformers Trainer knows; with QLoRA on a GPU, "paged_adamw_8bit"
    # saves more memory by keeping the optimizer state in 8-bit
    optim: str = "adamw_torch"
    # a fraction of the total steps when below 1, otherwise a number of steps
    warmup: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        if self.batch_size is not None:
            per_device = self.per_device_train_batch_size
            if per_device < 1 or self.batch_size < 1 or self.batch_size % per_device:
                raise ConfigError(
                    f"batch_size ({self.batch_size}) should be a multiple of "
                    f"per_device_train_batch_size ({per_device})"
                )
            self.gradient_accumulation_steps = self.batch_size // per_device
        self.validate()

    @property
    def adapter_dir(self) -> Path:
        return Path(self.output_dir) / "adapter"

    @property
    def effective_batch_size(self) -> int:
        """Examples per optimizer step on one device."""
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def validate(self) -> None:
        problems = []
        for name in (
            "max_length",
            "lora_r",
            "lora_alpha",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "logging_steps",
            "eval_steps",
            "save_steps",
        ):
            if getattr(self, name) < 1:
                problems.append(f"{name} must be at least 1")
        if not 0 <= self.lora_dropout < 1:
            problems.append("lora_dropout must be between 0 and 1")
        if self.learning_rate <= 0:
            problems.append("learning_rate must be positive")
        if self.eval_size < 0 or (self.eval_size >= 1 and not float(self.eval_size).is_integer()):
            problems.append("eval_size must be a fraction below 1 or a whole number of examples")
        if self.warmup < 0:
            problems.append("warmup can't be negative")
        if self.num_train_epochs <= 0 and self.max_steps <= 0:
            problems.append("set num_train_epochs or max_steps above 0, or nothing will be trained")
        if self.max_train_samples is not None and self.max_train_samples < 1:
            problems.append("max_train_samples must be at least 1")
        if not self.lora_target_modules:
            problems.append("lora_target_modules can't be empty")
        if problems:
            raise ConfigError("; ".join(problems))

    def eval_count(self, n_examples: int) -> int:
        """How many of `n_examples` go to the eval split. At least one, if there is an eval split,
        and never all of them."""
        if self.eval_size == 0 or n_examples < 2:
            return 0
        count = int(self.eval_size) if self.eval_size >= 1 else round(n_examples * self.eval_size)
        return min(max(count, 1), n_examples - 1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """Write the full config, defaults included, so a run can be repeated exactly."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


def _coerce(name: str, hint: Any, value: Any) -> Any:
    """Check a YAML value against the field's type, fixing the cases YAML gets 'wrong'."""
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        if value is None:
            return None
        return _coerce(name, args[0], value)
    if hint is float:
        # YAML 1.1 reads "2e-4" as a string and "1" as an int
        if isinstance(value, bool):
            raise ConfigError(f"{name} should be a number, got {value!r}")
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{name} should be a number, got {value!r}") from None
    if hint is int:
        if isinstance(value, bool) or not (
            isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        ):
            raise ConfigError(f"{name} should be a whole number, got {value!r}")
        return int(value)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{name} should be true or false, got {value!r}")
        return value
    if hint is str:
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            raise ConfigError(f"{name} should be text, got {value!r}")
        return str(value)
    if origin is list:
        if isinstance(value, str):
            # `lora_target_modules=q_proj,v_proj` on the command line
            value = [v.strip() for v in value.split(",") if v.strip()]
        if not isinstance(value, list):
            raise ConfigError(f"{name} should be a list, got {value!r}")
        (item,) = typing.get_args(hint)
        return [_coerce(name, item, v) for v in value]
    return value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load a config from YAML, then apply overrides like `["learning_rate=1e-4", "lora_r=8"]`.

    Override values are parsed as YAML, so they're written the same way as in the file.
    """
    values: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if loaded is not None and not isinstance(loaded, dict):
            raise ConfigError(f"{path}: expected a mapping of keys to values")
        values.update(loaded or {})
    for item in overrides or []:
        key, eq, raw = item.partition("=")
        if not eq or not key.strip():
            raise ConfigError(f"override should look like key=value, got {item!r}")
        values[key.strip()] = yaml.safe_load(raw)

    hints = typing.get_type_hints(Config)
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(values) - known)
    if unknown:
        hint = ""
        close = [k for k in known if _close(unknown[0], k)]
        if close:
            hint = f" (did you mean {close[0]}?)"
        raise ConfigError(f"unknown config key(s): {', '.join(unknown)}{hint}")
    return Config(**{k: _coerce(k, hints[k], v) for k, v in values.items()})


def _close(a: str, b: str) -> bool:
    import difflib

    return difflib.SequenceMatcher(None, a, b).ratio() > 0.8


__all__ = ["DEFAULT_TARGET_MODULES", "Config", "ConfigError", "load_config"]
