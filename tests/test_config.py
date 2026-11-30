from pathlib import Path

import pytest

from llama_finetune.config import DEFAULT_TARGET_MODULES, Config, ConfigError, load_config

ROOT = Path(__file__).parent.parent


def test_no_file_means_defaults():
    assert load_config() == Config()


def test_default_yaml_loads():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.model_name == "meta-llama/Llama-3.2-1B-Instruct"
    # YAML 1.1 reads "2e-4" as a string; it has to come out as a float
    assert cfg.learning_rate == pytest.approx(2e-4) and isinstance(cfg.learning_rate, float)
    assert cfg.lora_target_modules == DEFAULT_TARGET_MODULES
    assert cfg.num_train_epochs == 3.0 and isinstance(cfg.num_train_epochs, float)
    assert cfg.effective_batch_size == 16


def test_default_yaml_only_uses_real_keys():
    # the example file should show real keys, so a renamed field breaks this test, not users
    import yaml

    keys = set(yaml.safe_load((ROOT / "configs" / "default.yaml").read_text()))
    assert keys <= set(Config().to_dict())


def test_overrides():
    cfg = load_config(
        ROOT / "configs" / "default.yaml",
        ["max_steps=5", "load_in_4bit=false", "lora_target_modules=[q_proj, v_proj]", "max_train_samples=8"],
    )
    assert cfg.max_steps == 5
    assert cfg.load_in_4bit is False
    assert cfg.lora_target_modules == ["q_proj", "v_proj"]
    assert cfg.max_train_samples == 8
    assert load_config(overrides=["lora_target_modules=q_proj,o_proj"]).lora_target_modules == [
        "q_proj",
        "o_proj",
    ]
    assert load_config(overrides=["max_train_samples=null"]).max_train_samples is None


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("lerning_rate=1e-4", r"unknown config key\(s\): lerning_rate \(did you mean learning_rate\?\)"),
        ("max_steps", "key=value"),
        ("lora_r=1.5", "lora_r should be a whole number"),
        ("lora_r=true", "lora_r should be a whole number"),
        ("load_in_4bit=yes please", "load_in_4bit should be true or false"),
        ("learning_rate=fast", "learning_rate should be a number"),
        ("learning_rate=0", "learning_rate must be positive"),
        ("lora_dropout=1", "lora_dropout must be between 0 and 1"),
        ("eval_size=2.5", "eval_size must be a fraction below 1 or a whole number"),
        ("lora_target_modules=[]", "lora_target_modules can't be empty"),
        ("max_train_samples=0", "max_train_samples must be at least 1"),
    ],
)
def test_bad_values_say_what_is_wrong(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=[override])


def test_nothing_to_train_is_an_error():
    with pytest.raises(ConfigError, match="nothing will be trained"):
        load_config(overrides=["num_train_epochs=0"])
    assert load_config(overrides=["num_train_epochs=0", "max_steps=10"]).max_steps == 10


def test_file_must_be_a_mapping(tmp_path):
    (tmp_path / "bad.yaml").write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="expected a mapping"):
        load_config(tmp_path / "bad.yaml")
    (tmp_path / "empty.yaml").write_text("# nothing\n")
    assert load_config(tmp_path / "empty.yaml") == Config()


@pytest.mark.parametrize(
    ("eval_size", "n", "expected"),
    [(0.1, 100, 10), (0.01, 20, 1), (5, 100, 5), (50, 10, 9), (0.1, 1, 0), (0, 100, 0)],
)
def test_eval_count(eval_size, n, expected):
    assert Config(eval_size=eval_size).eval_count(n) == expected


def test_save_round_trip(tmp_path):
    cfg = load_config(overrides=["lora_r=4", "learning_rate=1e-5"])
    cfg.save(tmp_path / "run" / "config.yaml")
    assert load_config(tmp_path / "run" / "config.yaml") == cfg
    assert cfg.adapter_dir == Path("outputs/llama-3.2-1b-lora/adapter")
