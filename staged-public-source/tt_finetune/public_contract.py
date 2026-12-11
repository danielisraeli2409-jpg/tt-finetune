"""Public option resolution. No backend import and no device discovery."""

from .api_config import deprecated, evolve, supplied
from .config import IA3Config, LoRAConfig, TokenRowsConfig
from .model import _saved_tokenizer_handle
from .training_control import effective_eval_strategy


def adapter_from_dict(value):
    from collections.abc import Mapping

    if not isinstance(value, Mapping):
        raise TypeError("adapter_config must be a mapping, LoRAConfig or IA3Config")
    kind = str(value.get("adapter_type", "lora")).lower()
    if kind=="token_rows":return TokenRowsConfig.from_object(value)
    if kind not in {"lora", "ia3"}:
        raise ValueError("adapter_type must be lora or ia3")
    return (IA3Config if kind == "ia3" else LoRAConfig).from_object(
        {**value, "adapter_type": kind}
    )


def tokenizer_key(value):
    value = _saved_tokenizer_handle(value)
    return (value.name_or_path, value.revision, value.trust_remote_code, value.use_fast)


def resolve_contract(model, args, data, *, tokenizer, backend, has_eval_dataset):
    if not model.training:
        raise ValueError(
            "SFTTrainer requires a training model plan; call FastTTModel.for_training(model)"
        )
    lengths = []
    if args.max_seq_length is not None:
        lengths.append(("TrainingArguments.max_seq_length", args.max_seq_length))
    if data.max_seq_length is not None:
        lengths.append(("DataConfig.max_seq_length", data.max_seq_length))
    if getattr(model, "_sequence_length_explicit", model.max_seq_length != 256):
        lengths.append(("model.max_seq_length", model.max_seq_length))
    if len({value for _, value in lengths}) > 1:
        raise ValueError(f"Conflicting sequence lengths: {dict(lengths)}")
    length = lengths[0][1] if lengths else model.max_seq_length
    if type(length) is not int or length < 2:
        raise ValueError("Effective sequence length must be an integer >=2")
    if backend is not None:
        if supplied(args, "backend") and args.backend != backend:
            raise ValueError(
                "backend override conflicts with TrainingArguments.backend"
            )
        if backend != "auto":
            deprecated(
                "Trainer backend override is expert-only; prefer TrainingArguments(backend=...)."
            )
        args = evolve(args, backend=backend)
    if data.drop_last is not None:
        if (
            supplied(args, "dataloader_drop_last")
            and args.dataloader_drop_last != data.drop_last
        ):
            raise ValueError(
                "DataConfig.drop_last conflicts with legacy dataloader_drop_last"
            )
        args = evolve(args, dataloader_drop_last=data.drop_last)
    elif supplied(args, "dataloader_drop_last"):
        deprecated(
            "TrainingArguments.dataloader_drop_last is deprecated; use DataConfig.drop_last."
        )
    if supplied(data, "seed") and supplied(args, "seed") and data.seed != args.seed:
        raise ValueError("DataConfig.seed conflicts with TrainingArguments.seed")
    seed = (
        data.seed
        if supplied(data, "seed") and not supplied(args, "seed")
        else args.seed
    )
    args = evolve(args, seed=seed)
    data = evolve(data, seed=seed)
    strategy = effective_eval_strategy(
        args.eval_strategy, has_eval_dataset=has_eval_dataset
    )
    if not has_eval_dataset and any(
        supplied(args, k) and getattr(args, k) for k in ("eval_on_start", "eval_on_end")
    ):
        raise ValueError(
            "Explicit initial/final evaluation requires a separate eval_dataset"
        )
    args = evolve(
        args,
        eval_strategy="none" if strategy == "no" else strategy,
        max_seq_length=length,
    )
    data = evolve(data, max_seq_length=length, drop_last=args.dataloader_drop_last)
    # Keep inherited context out of requires_cpu_preparation's legacy heuristic.
    associated = getattr(model, "tokenizer", None)
    if (
        tokenizer is not None
        and associated is not None
        and tokenizer_key(tokenizer) != tokenizer_key(associated)
    ):
        raise ValueError(
            "Trainer tokenizer conflicts with the model's associated tokenizer"
        )
    tokenizer = tokenizer if tokenizer is not None else associated
    if tokenizer is not None:
        tokenizer = _saved_tokenizer_handle(tokenizer)
    dtype = lambda value: (
        str(value)
        .removeprefix("torch.")
        .replace("bf16", "bfloat16")
        .replace("fp32", "float32")
    )
    if (
        supplied(args, "dtype")
        and getattr(model, "_dtype_explicit", False)
        and dtype(args.dtype) != dtype(model.dtype)
    ):
        raise ValueError("model dtype conflicts with TrainingArguments.dtype")
    if not supplied(args, "dtype"):
        args = evolve(args, dtype=dtype(model.dtype))
    return args, data, length, tokenizer
