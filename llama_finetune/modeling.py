"""Loading the tokenizer and the base model, in 4-bit for QLoRA when there's a CUDA GPU."""

from __future__ import annotations

from typing import Any

from llama_finetune.chat_format import ensure_chat_template

PAD_CANDIDATES = ["<|finetune_right_pad_id|>", "<pad>"]


def pick_pad_token(vocab: dict[str, int], eos_token: str) -> str:
    return next((t for t in PAD_CANDIDATES if t in vocab), eos_token)


def load_tokenizer(name_or_path: str) -> Any:
    """The tokenizer, with a chat template and a pad token.

    Llama 3 ships without a pad token. Llama 3.1 and later reserve `<|finetune_right_pad_id|>` for
    it, so that's used when it exists; otherwise the end-of-sequence token. Either is fine, since
    padding gets label -100 and an attention mask of 0, so it never affects the loss.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    ensure_chat_template(tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = pick_pad_token(tokenizer.get_vocab(), tokenizer.eos_token)
    # pad on the right for training; generation code switches to the left when it batches
    tokenizer.padding_side = "right"
    return tokenizer


def compute_dtype(cuda: bool, bf16_supported: bool) -> Any:
    """bfloat16 on GPUs that have it (Ampere and newer), float16 on older GPUs, float32 on CPU,
    where half precision is slow and numerically shaky."""
    import torch

    if not cuda:
        return torch.float32
    return torch.bfloat16 if bf16_supported else torch.float16


def model_load_kwargs(load_in_4bit: bool, cuda: bool, bf16_supported: bool = False) -> dict[str, Any]:
    """Arguments for `from_pretrained`. 4-bit loading (QLoRA) only applies on a CUDA GPU, because
    bitsandbytes' 4-bit kernels need one; elsewhere the model loads in full precision."""
    dtype = compute_dtype(cuda, bf16_supported)
    kwargs: dict[str, Any] = {"dtype": dtype}
    if not cuda:
        return kwargs
    # the whole model on the current GPU; "auto" would spread it over several, which the
    # Trainer doesn't expect for a single-process run
    import torch

    kwargs["device_map"] = {"": torch.cuda.current_device()}
    if load_in_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "load_in_4bit needs bitsandbytes: pip install 'llama-finetune[qlora]', "
                "or set load_in_4bit=false"
            ) from e
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_4bit=True,
            # NF4 with double quantization, as in the QLoRA paper: about 0.5 bytes per weight
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            # the matmuls still run in 16-bit; only the stored weights are 4-bit
            bnb_4bit_compute_dtype=dtype,
        )
    return kwargs


def load_base_model(name_or_path: str, load_in_4bit: bool = False) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    cuda = torch.cuda.is_available()
    if load_in_4bit and not cuda:
        print("note: no CUDA GPU, so the model is loaded in full precision instead of 4-bit")
    kwargs = model_load_kwargs(load_in_4bit, cuda, cuda and torch.cuda.is_bf16_supported())
    return AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)


def prepare_for_training(model: Any, gradient_checkpointing: bool) -> Any:
    """Get the frozen base model ready for LoRA layers to be added on top."""
    if getattr(model, "is_loaded_in_4bit", False):
        from peft import prepare_model_for_kbit_training

        # casts the layer norms to float32 for stability and sets up checkpointing for k-bit weights
        return prepare_model_for_kbit_training(  # type: ignore[no-untyped-call]
            model, use_gradient_checkpointing=gradient_checkpointing
        )
    if gradient_checkpointing:
        # the base weights are frozen, so without this no gradient reaches the LoRA layers
        # through the checkpointed blocks
        model.enable_input_require_grads()
    return model
