"""Stable public configuration objects for tt-finetune."""

from __future__ import annotations

import math
from abc import ABCMeta
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, TypeAlias

from .api_config import (
    ConfigMethods,
    config_values,
    explicit_options,
    supplied,
    public_base_dtype,
    public_memory_mode,
)


def _positive(name: str, value: float | None) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive, got {value}")


@explicit_options
@dataclass(frozen=True)
class LoRAConfig(ConfigMethods):
    """Portable LoRA topology, independent of the execution backend."""

    r: int = 8
    lora_alpha: int = 16
    target_modules: str | Sequence[str] = "auto"
    lora_dropout: float = 0.0
    bias: str = "none"
    modules_to_save: Sequence[str] | None = None
    use_rslora: bool = False
    use_dora: bool = False
    # LoRA+ applies a higher optimizer LR to B (and DoRA magnitude) while A
    # keeps TrainingArguments.learning_rate.  None preserves ordinary LoRA.
    lora_plus_lr_ratio: float | None = None
    # PEFT-native layer selection.  The public helpers normalize ranges to a
    # stable tuple; the model-family layer container is discovered during
    # preflight and no checkpoint name selects execution code.
    layers_to_transform: Sequence[int] | None = None
    layers_pattern: str | None = None
    init_lora_weights: bool | str = True
    backend: str = "auto"
    resident_full_mlp_backward: bool = False
    resident_output_attention_backward: bool = False
    # Internal qualification switches for the geometry-parametric full
    # projection owner. They are intentionally opt-in until public evolving
    # full-stack acceptance promotes the enclosing execution family.
    scalable_full_projection: bool = False
    scalable_projection_strict: bool = False
    adapter_type: str = field(default="lora", init=False)

    def __post_init__(self) -> None:
        if type(self.r) is not int:
            raise TypeError("LoRA rank r must be an integer")
        if isinstance(self.lora_alpha, float) and self.lora_alpha.is_integer():
            object.__setattr__(self, "lora_alpha", int(self.lora_alpha))
        if type(self.lora_alpha) is not int:
            raise TypeError(
                "lora_alpha must be an integer supported by the existing engine"
            )
        _positive("r", self.r)
        _positive("lora_alpha", self.lora_alpha)
        if not 0 <= self.lora_dropout < 1:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.bias not in {"none", "all", "lora_only"}:
            raise ValueError("bias must be none, all, or lora_only")
        for name in (
            "use_rslora",
            "use_dora",
            "resident_full_mlp_backward",
            "resident_output_attention_backward",
            "scalable_full_projection",
            "scalable_projection_strict",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"LoRAConfig.{name} must be boolean")
        if self.backend not in {
            "auto",
            "generic",
            "native_experimental",
        }:
            raise ValueError("backend must be auto, generic, or native_experimental")
        if (
            self.resident_full_mlp_backward
            or self.resident_output_attention_backward
            or self.scalable_full_projection
            or self.scalable_projection_strict
        ) and self.backend != "native_experimental":
            raise ValueError(
                "experimental native LoRA owners require backend='native_experimental'"
            )
        if self.scalable_projection_strict and not self.scalable_full_projection:
            raise ValueError(
                "strict scalable projection requires scalable_full_projection"
            )
        if self.lora_plus_lr_ratio is not None:
            _positive("lora_plus_lr_ratio", self.lora_plus_lr_ratio)
            if self.lora_plus_lr_ratio == 1:
                raise ValueError("lora_plus_lr_ratio=1 is ordinary LoRA; use None")
        if self.layers_to_transform is not None:
            layers = tuple(self.layers_to_transform)
            if not layers or any(
                not isinstance(index, int) or isinstance(index, bool) or index < 0
                for index in layers
            ):
                raise ValueError(
                    "layers_to_transform must contain non-negative integers"
                )
            if len(set(layers)) != len(layers):
                raise ValueError("layers_to_transform contains duplicates")
            object.__setattr__(self, "layers_to_transform", layers)
        for name in ("target_modules", "modules_to_save"):
            value = getattr(self, name)
            if name=='modules_to_save'and isinstance(value,str):
                object.__setattr__(self,name,(value,))
            elif value is not None and not isinstance(value, str):
                object.__setattr__(self, name, tuple(value))
        if self.layers_pattern is not None and not self.layers_pattern:
            raise ValueError("layers_pattern cannot be empty")

    @classmethod
    def from_object(cls, value):
        return config_values(
            cls,
            value,
            aliases={"rank": "r", "alpha": "lora_alpha", "dropout": "lora_dropout"},
        )

    @classmethod
    def for_layer_range(
        cls,
        start: int,
        stop: int,
        **kwargs: Any,
    ) -> LoRAConfig:
        """Create a half-open canonical decoder-layer selection."""

        if start < 0 or stop <= start:
            raise ValueError("layer range must satisfy 0 <= start < stop")
        return cls(
            layers_to_transform=tuple(range(start, stop)),
            **kwargs,
        )


class AdapterConfig(metaclass=ABCMeta):
    """Factory/type for the existing immutable LoRA and IA3 configurations."""

    def __new__(cls, adapter_type="lora", **options):
        adapter_type = str(adapter_type).lower()
        if adapter_type=='token_rows':return TokenRowsConfig.from_object(options)
        if adapter_type not in {"lora", "ia3"}:
            raise ValueError("adapter_type must be lora, ia3 or token_rows")
        return (LoRAConfig if adapter_type == "lora" else IA3Config).from_object(
            options
        )

    @classmethod
    def from_object(cls, value):
        if isinstance(value, (LoRAConfig, IA3Config, TokenRowsConfig)):
            return value
        from .public_contract import adapter_from_dict

        return adapter_from_dict(value)

    from_dict = from_object


@explicit_options
@dataclass(frozen=True)
class IA3Config(ConfigMethods):
    """Portable (IA)³ topology using canonical projection roles.

    The default ``ia3`` target policy resolves to separate K/V projections
    plus the architecture's MLP down projection.  Fused-QKV architectures are
    rejected because scaling the whole fused output would also alter Q and is
    not equivalent to the published IA3 semantics.
    """

    target_modules: str | Sequence[str] = "ia3"
    feedforward_modules: str | Sequence[str] = "ia3_feedforward"
    modules_to_save: Sequence[str] | None = None
    init_ia3_weights: bool = True
    layers_to_transform: Sequence[int] | None = None
    layers_pattern: str | None = None
    backend: str = "auto"
    adapter_type: str = field(default="ia3", init=False)

    def __post_init__(self) -> None:
        if type(self.init_ia3_weights) is not bool:
            raise TypeError("IA3Config.init_ia3_weights must be boolean")
        if self.backend not in {"auto", "generic", "native_experimental"}:
            raise ValueError(
                "IA3 backend must be auto, generic or native_experimental"
            )
        if self.layers_to_transform is not None:
            layers = tuple(self.layers_to_transform)
            if not layers or any(
                not isinstance(index, int) or isinstance(index, bool) or index < 0
                for index in layers
            ):
                raise ValueError(
                    "layers_to_transform must contain non-negative integers"
                )
            if len(set(layers)) != len(layers):
                raise ValueError("layers_to_transform contains duplicates")
            object.__setattr__(self, "layers_to_transform", layers)
        for name in ("target_modules", "feedforward_modules", "modules_to_save"):
            value = getattr(self, name)
            if name=='modules_to_save'and isinstance(value,str):
                object.__setattr__(self,name,(value,))
            elif value is not None and not isinstance(value, str):
                object.__setattr__(self, name, tuple(value))
        if self.layers_pattern is not None and not self.layers_pattern:
            raise ValueError("layers_pattern cannot be empty")

    @classmethod
    def for_layer_range(
        cls,
        start: int,
        stop: int,
        **kwargs: Any,
    ) -> IA3Config:
        if start < 0 or stop <= start:
            raise ValueError("layer range must satisfy 0 <= start < stop")
        return cls(
            layers_to_transform=tuple(range(start, stop)),
            **kwargs,
        )

    @classmethod
    def from_object(cls, value):
        return config_values(cls, value)


@explicit_options
@dataclass(frozen=True)
class TokenRowsConfig(ConfigMethods):
    """Source-exact appended-token row deltas, without LoRA or full matrices."""
    token_contract_path: str
    token_row_mode: str = 'joint'
    backend: str = 'native_experimental'
    token_contract_sha256: str | None = None
    adapter_type: str = field(default='token_rows', init=False)
    @property
    def target_modules(self):return ()
    @property
    def modules_to_save(self):return None
    @property
    def layers_to_transform(self):return None
    @property
    def layers_pattern(self):return None

    def __post_init__(self):
        from .token_rows import token_contract
        identity=token_contract(self.token_contract_path)
        if self.token_row_mode not in ('joint','output_tied'):
            raise ValueError('token_row_mode must be joint or output_tied')
        if self.backend not in ('auto','generic','native_experimental'):
            raise ValueError('Token-row backend must be auto, generic or native_experimental')
        if self.token_contract_sha256 is not None and self.token_contract_sha256!=identity['sha256']:
            raise ValueError('Token-row contract changed after model preparation')
        object.__setattr__(self,'token_contract_path',identity['path'])
        object.__setattr__(self,'token_contract_sha256',identity['sha256'])

    @classmethod
    def from_object(cls,value):return config_values(cls,value)


PEFTAdapterConfig: TypeAlias = LoRAConfig | IA3Config  # noqa: UP040 -- preserve runtime union compatibility
AdapterConfig.register(LoRAConfig)
AdapterConfig.register(IA3Config)
AdapterConfig.register(TokenRowsConfig)


@dataclass(frozen=True)
class CompileBucket:
    """One semantic geometry; rank=None denotes non-LoRA matrix adapters."""

    rank: int | None
    batch_size: int
    sequence_length: int
    gradient_accumulation_steps: int = 1

    def __post_init__(self) -> None:
        for name in (
            "rank",
            "batch_size",
            "sequence_length",
            "gradient_accumulation_steps",
        ):
            if name=='rank'and self.rank is None:continue
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.rank is not None:_positive("rank", self.rank)
        _positive("batch_size", self.batch_size)
        _positive("sequence_length", self.sequence_length)
        _positive(
            "gradient_accumulation_steps",
            self.gradient_accumulation_steps,
        )

    @classmethod
    def from_object(
        cls, value: CompileBucket | Mapping[str, Any] | Any
    ) -> CompileBucket:
        return config_values(cls, value)

    def to_dict(self) -> dict[str, int | None]:
        return asdict(self)


@explicit_options
@dataclass(frozen=True)
class TrainingArguments(ConfigMethods):
    """Transformers-like SFT arguments with Blackhole-specific safety controls."""

    output_dir: str
    run_name: str | None = None
    num_train_epochs: int = 1
    max_steps: int | None = None
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = False
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float | None = None
    max_seq_length: int | None = None
    dtype: str = "bfloat16"
    optim: str = "adamw_torch"
    backend: str = "auto"
    optimizer_layout: str = "auto"
    optimizer_pack_bytes: int = 1024 * 1024
    optimizer_packing_strategy: str = "contiguous"
    execution_graph_layout: str = "auto"
    lr_scheduler_type: str = "constant"
    warmup_steps: int = 0
    warmup_ratio: float = 0.0
    logging_steps: int = 10
    eval_steps: int = 250
    eval_strategy: str = "auto"
    eval_on_start: bool = True
    eval_on_end: bool = True
    max_eval_batches: int | None = None
    dataloader_drop_last: bool = False
    save_strategy: str = "none"
    save_steps: int = 250
    save_optimizer_state: bool = True
    keep_last_checkpoints: int = 3
    compile_cache_dir: str | None = None
    runtime_mode: str = "isolated"
    audit_training_state: bool = False
    profile_product_boundaries: bool = False
    profile_device_memory: bool = False
    memory_mode: str = "auto"
    experimental_fx_fusion: bool = False
    verbose: bool = False
    seed: int = 3407
    auto_smoke: bool = False
    smoke_steps: int = 2
    auto_tune: bool = False
    auto_tune_warmup_steps: int = 4
    auto_tune_measurement_steps: int = 20
    auto_tune_max_candidates: int = 4
    # Qualification-only: use the broader macro-first portfolio as an oracle
    # for planner-quality measurement. Ordinary users should leave this false;
    # it never changes candidate semantics, only the bounded search budget.
    auto_tune_qualification_oracle: bool = False

    def __post_init__(self) -> None:
        for name in ("save_strategy", "lr_scheduler_type", "optim"):
            object.__setattr__(
                self, name, getattr(getattr(self, name), "value", getattr(self, name))
            )
        object.__setattr__(self, "dtype", public_base_dtype(self.dtype))
        if not isinstance(self.output_dir, (str,)) and not hasattr(
            self.output_dir, "__fspath__"
        ):
            raise TypeError("output_dir must be a path")
        if not str(self.output_dir).strip():
            raise ValueError("output_dir cannot be empty")
        if not 0 < self.adam_beta1 < 1 or not 0 < self.adam_beta2 < 1:
            raise ValueError("AdamW betas must be in (0,1)")
        _positive("adam_epsilon", self.adam_epsilon)
        if not math.isfinite(self.weight_decay):
            raise ValueError("weight_decay must be finite")
        if self.lr_scheduler_type not in {
            "constant",
            "constant_with_warmup",
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
        }:
            raise ValueError("Unsupported lr_scheduler_type")
        for name in (
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "optimizer_pack_bytes",
            "warmup_steps",
            "save_steps",
            "keep_last_checkpoints",
            "smoke_steps",
            "auto_tune_warmup_steps",
            "auto_tune_measurement_steps",
            "auto_tune_max_candidates",
            "seed",
        ):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        for name in ("max_steps", "max_seq_length"):
            value = getattr(self, name)
            if value is not None:
                if type(value) is not int:
                    raise TypeError(f"{name} must be an integer or None")
                _positive(name, value)
        for name in (
            "gradient_checkpointing",
            "eval_on_start",
            "eval_on_end",
            "dataloader_drop_last",
            "save_optimizer_state",
            "audit_training_state",
            "profile_product_boundaries",
            "profile_device_memory",
            "experimental_fx_fusion",
            "verbose",
            "auto_smoke",
            "auto_tune",
            "auto_tune_qualification_oracle",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        strategy = getattr(self.eval_strategy, "value", self.eval_strategy)
        strategy = "none" if strategy == "no" else strategy
        object.__setattr__(self, "eval_strategy", strategy)
        if strategy == "none":
            for name in ("eval_on_start", "eval_on_end"):
                if supplied(self, name) and getattr(self, name):
                    raise ValueError(
                        f"eval_strategy='none' conflicts with explicit {name}=True"
                    )
                object.__setattr__(self, name, False)
        if self.backend not in {"auto", "blackhole_direct", "blackhole_xla"}:
            raise ValueError(
                "backend must be auto, blackhole_direct or blackhole_xla (expert override)"
            )
        if self.optim not in {"adamw", "adamw_torch"}:
            raise ValueError(
                "The qualified optimizer is AdamW; optim must be adamw or adamw_torch"
            )
        for name in (
            "num_train_epochs",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
        ):
            _positive(name, getattr(self, name))
        if self.max_grad_norm is not None:
            _positive("max_grad_norm", self.max_grad_norm)
        _positive("smoke_steps", self.smoke_steps)
        if self.auto_tune_warmup_steps < 0:
            raise ValueError("auto_tune_warmup_steps must be non-negative")
        _positive("auto_tune_measurement_steps", self.auto_tune_measurement_steps)
        _positive("auto_tune_max_candidates", self.auto_tune_max_candidates)
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.optimizer_layout not in {
            "auto",
            "tile_packed",
            "per_parameter",
        }:
            raise ValueError(
                "optimizer_layout must be auto, tile_packed, or per_parameter"
            )
        _positive("optimizer_pack_bytes", self.optimizer_pack_bytes)
        if self.optimizer_packing_strategy not in {
            "contiguous",
            "shape_grouped",
        }:
            raise ValueError(
                "optimizer_packing_strategy must be contiguous or shape_grouped"
            )
        if self.execution_graph_layout not in {
            "auto",
            "phase_split",
            "monolithic",
        }:
            raise ValueError(
                "execution_graph_layout must be auto, phase_split, or monolithic"
            )
        if self.warmup_steps < 0 or not 0 <= self.warmup_ratio <= 1:
            raise ValueError("invalid warmup configuration")
        if self.logging_steps <= 0 or self.eval_steps <= 0:
            raise ValueError("logging_steps and eval_steps must be positive")
        if self.eval_strategy not in {"auto", "none", "steps", "epoch"}:
            raise ValueError("eval_strategy must be auto, none, steps or epoch")
        # Transformers represents whole epoch counts as floats (e.g. 3.0).
        if (
            isinstance(self.num_train_epochs, float)
            and self.num_train_epochs.is_integer()
        ):
            object.__setattr__(self, "num_train_epochs", int(self.num_train_epochs))
        for name in ("num_train_epochs", "logging_steps", "eval_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_eval_batches is not None and (
            type(self.max_eval_batches) is not int or self.max_eval_batches < 1
        ):
            raise ValueError("max_eval_batches must be a positive integer or None")
        object.__setattr__(
            self,
            "save_strategy",
            "none" if self.save_strategy == "no" else self.save_strategy,
        )
        if self.save_strategy not in {"none", "steps", "epoch"}:
            raise ValueError("save_strategy must be none, steps, or epoch")
        _positive("save_steps", self.save_steps)
        _positive("keep_last_checkpoints", self.keep_last_checkpoints)
        if self.runtime_mode not in {"isolated", "persistent"}:
            raise ValueError("runtime_mode must be isolated or persistent")
        public_memory_mode(self.memory_mode)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_object(
        cls, value: TrainingArguments | Mapping[str, Any] | Any
    ) -> TrainingArguments:
        return config_values(
            cls,
            value,
            aliases={
                "evaluation_strategy": "eval_strategy",
                "batch_size": "per_device_train_batch_size",
                "num_epochs": "num_train_epochs",
                "max_length": "max_seq_length",
                "steps_freq": "logging_steps",
                "val_steps_freq": "eval_steps",
                "save_optim": "save_optimizer_state",
                "keep_last_n": "keep_last_checkpoints",
                "save_total_limit": "keep_last_checkpoints",
                "run_final_validation": "eval_on_end",
            },
        )


SFTConfig = TrainingArguments


@explicit_options
@dataclass(frozen=True)
class DataConfig(ConfigMethods):
    """Dataset schema and completion-loss behavior."""

    format: str = "auto"
    messages_field: str = "messages"
    prompt_field: str = "prompt"
    response_field: str = "response"
    text_field: str = "text"
    system_prompt: str | None = None
    assistant_only_loss: bool = True
    chat_template_enable_thinking: bool = False
    text_transform: str = "none"
    truncation: bool = True
    packing: bool | str = "auto"
    append_eos_token: bool = True
    sequence_bucketing: bool | str = "auto"
    sequence_buckets: Sequence[int] | None = None
    tokenization_workers: int | str = "auto"
    dataloader_workers: int | str = "auto"
    prefetch_batches: int = 2
    # CPU text preparation extensions. Legacy defaults retain the v0.2 loader.
    chat_template: str | None = None
    template_override: bool = False
    template_kwargs: Mapping[str, Any] = field(default_factory=dict)
    column_mapping: Mapping[str, str] = field(default_factory=dict)
    role_aliases: Mapping[str, str] = field(default_factory=dict)
    channel_aliases: Mapping[str, str] = field(default_factory=dict)
    loss: str | None = None
    assistant_turns: str = "all"
    reasoning_loss: bool = True
    reasoning_delimiters: Sequence[str] = ("<think>", "</think>")
    supervise_end_of_message: bool = True
    exclude_roles: Sequence[str] = ()
    exclude_token_sequences: Sequence[Sequence[int]] = ()
    fully_masked: str = "error"
    padding: str = "fixed"
    pad_to_multiple_of: int = 32
    packing_strategy: str | None = None
    packing_boundary: str = "isolated"
    packing_buffer_size: int = 256
    truncation_side: str = "right"
    long_documents: str = "truncate"
    window_stride: int | None = None
    shuffle_buffer_size: int = 1024
    seed: int = 3407
    max_record_chars: int = 2_000_000
    max_messages: int = 1024
    sample_limit: int | None = None
    eval_sample_limit: int | None = None
    invalid_records: str = "error"
    position_policy: str = "reset"
    max_seq_length: int | None = None
    drop_last: bool | None = None
    formatting_func: Any = field(default=None, repr=False, compare=False)
    formatting_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise TypeError("DataConfig.seed must be an integer")
        for name in (
            "assistant_only_loss",
            "chat_template_enable_thinking",
            "truncation",
            "append_eos_token",
            "template_override",
            "reasoning_loss",
            "supervise_end_of_message",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"DataConfig.{name} must be boolean")
        for name in (
            "template_kwargs",
            "column_mapping",
            "role_aliases",
            "channel_aliases",
        ):
            value = getattr(self, name)
            if not isinstance(value, Mapping) or any(
                not isinstance(k, str) for k in value
            ):
                raise TypeError(f"DataConfig.{name} must be a mapping with string keys")
            if name != "template_kwargs" and any(
                not isinstance(item, str) for item in value.values()
            ):
                raise TypeError(f"DataConfig.{name} must have string values")
        if self.max_seq_length is not None and (
            type(self.max_seq_length) is not int or self.max_seq_length < 2
        ):
            raise ValueError("DataConfig.max_seq_length must be an integer >=2 or None")
        if self.drop_last is not None and type(self.drop_last) is not bool:
            raise ValueError("drop_last must be boolean or None (inherit False)")
        if self.formatting_func is not None and not callable(self.formatting_func):
            raise TypeError("formatting_func must be callable or None")
        if self.formatting_id is not None and not isinstance(self.formatting_id, str):
            raise TypeError("formatting_id must be a string or None")
        if self.formatting_func is not None and not self.formatting_id:
            raise ValueError(
                "Custom formatting_func requires a stable formatting_id for deterministic resume"
            )
        if "enable_thinking" in self.template_kwargs:
            thinking = self.template_kwargs["enable_thinking"]
            if type(thinking) is not bool:
                raise TypeError("template_kwargs.enable_thinking must be boolean")
            if (
                supplied(self, "chat_template_enable_thinking")
                and self.chat_template_enable_thinking != thinking
            ):
                raise ValueError(
                    "template_kwargs.enable_thinking conflicts with chat_template_enable_thinking"
                )
            object.__setattr__(
                self,
                "chat_template_enable_thinking",
                thinking,
            )
        if self.loss is not None:
            expected = self.loss != "causal"
            if (
                supplied(self, "assistant_only_loss")
                and self.assistant_only_loss != expected
            ):
                raise ValueError(
                    "Conflicting loss and assistant_only_loss; use loss as the canonical setting"
                )
            object.__setattr__(self, "assistant_only_loss", expected)
        elif supplied(self, "assistant_only_loss") and not self.assistant_only_loss:
            object.__setattr__(self, "loss", "causal")
        if (
            self.packing_strategy
            and supplied(self, "packing")
            and self.packing is False
        ):
            raise ValueError(
                "packing=False conflicts with an explicit packing_strategy"
            )
        if self.packing is True and self.packing_strategy is None:
            object.__setattr__(self, "packing_strategy", "best_fit")
        for name in (
            "pad_to_multiple_of",
            "packing_buffer_size",
            "shuffle_buffer_size",
            "prefetch_batches",
            "max_record_chars",
            "max_messages",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("sample_limit", "eval_sample_limit", "window_stride"):
            if getattr(self, name) is not None and (
                type(getattr(self, name)) is not int or getattr(self, name) < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.format not in {
            "auto",
            "chat",
            "messages",
            "sharegpt",
            "alpaca",
            "prompt_response",
            "prompt_completion",
            "structured",
            "text",
            "raw",
            "pretokenized",
        }:
            raise ValueError(
                "Unknown text format; use auto, chat, sharegpt, alpaca, prompt_response, structured, text or pretokenized"
            )
        if self.text_transform not in {"none", "router_moa_tokens"}:
            raise ValueError("text_transform must be none or router_moa_tokens")
        for name, value in (
            ("packing", self.packing),
            ("sequence_bucketing", self.sequence_bucketing),
        ):
            if type(value) is not bool and not (
                isinstance(value, str) and value == "auto"
            ):
                raise ValueError(f"{name} must be True, False, or auto")
        for name, value in (
            ("tokenization_workers", self.tokenization_workers),
            ("dataloader_workers", self.dataloader_workers),
        ):
            if value != "auto" and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ValueError(f"{name} must be auto or a non-negative integer")
        if self.prefetch_batches <= 0:
            raise ValueError("prefetch_batches must be positive")
        if self.loss not in {None, "causal", "completion", "assistant"}:
            raise ValueError("loss must be causal, completion, assistant or None")
        if self.assistant_turns not in {"all", "last"} or self.fully_masked not in {
            "error",
            "drop",
        }:
            raise ValueError("Invalid assistant_turns/fully_masked policy")
        if self.padding not in {"fixed", "dynamic"} or self.pad_to_multiple_of < 1:
            raise ValueError("Invalid padding contract")
        if self.packing_strategy not in {
            None,
            "best_fit",
            "bfd",
            "bfd_split",
            "wrapped",
        }:
            raise ValueError("Unknown packing strategy")
        if self.packing_boundary not in {"isolated", "continuous"}:
            raise ValueError("packing_boundary must be isolated or continuous")
        if self.long_documents not in {
            "truncate",
            "split",
            "sliding",
            "error",
        } or self.truncation_side not in {"left", "right"}:
            raise ValueError("Invalid long-document policy")
        if min(self.packing_buffer_size, self.shuffle_buffer_size) < 1:
            raise ValueError("Buffer sizes must be positive")
        if min(self.max_record_chars, self.max_messages) < 1:
            raise ValueError("Record limits must be positive")
        if self.sample_limit is not None and self.sample_limit < 1:
            raise ValueError("sample_limit must be positive")
        if self.invalid_records not in {"error", "drop"}:
            raise ValueError("invalid_records must be error or drop")
        if self.position_policy not in {"reset", "document"}:
            raise ValueError("position_policy must be reset or document")
        if self.window_stride is not None and self.window_stride < 1:
            raise ValueError("window_stride must be positive")
        if any(
            not seq or any(type(t) is not int or t < 0 for t in seq)
            for seq in self.exclude_token_sequences
        ):
            raise ValueError(
                "Token exclusions must be nonempty sequences of nonnegative IDs"
            )
        if len(self.reasoning_delimiters) != 2 or any(
            not isinstance(x, str) or not x for x in self.reasoning_delimiters
        ):
            raise ValueError("reasoning_delimiters must contain start and end strings")
        if self.reasoning_delimiters[0] == self.reasoning_delimiters[1]:
            raise ValueError("Reasoning start and end delimiters must differ")
        if self.sequence_buckets is not None:
            if any(type(value) is not int for value in self.sequence_buckets):
                raise TypeError("sequence_buckets must contain integer lengths")
            normalized = tuple(int(value) for value in self.sequence_buckets)
            if not normalized or any(value <= 0 or value % 32 for value in normalized):
                raise ValueError(
                    "sequence_buckets must contain positive 32-token multiples"
                )
            object.__setattr__(self, "sequence_buckets", normalized)

    def prepare(self, dataset, tokenizer, **kwargs):
        """Public CPU-only preparation, without a trainer or device runtime."""
        from .text_data import prepare_data

        kwargs.setdefault("sample_limit", self.sample_limit)
        return prepare_data(dataset, tokenizer, self, **kwargs)

    @classmethod
    def from_object(cls, value):
        if value is None:
            return cls()
        return config_values(cls, value, aliases={"dataset_text_field": "text_field"})

    @property
    def requires_cpu_preparation(self):
        """Legacy defaults keep their exact historical worker contract."""
        defaults = DataConfig()
        advanced = (
            "chat_template",
            "template_override",
            "template_kwargs",
            "column_mapping",
            "role_aliases",
            "channel_aliases",
            "loss",
            "assistant_turns",
            "reasoning_loss",
            "reasoning_delimiters",
            "supervise_end_of_message",
            "exclude_roles",
            "exclude_token_sequences",
            "fully_masked",
            "padding",
            "pad_to_multiple_of",
            "packing_strategy",
            "packing_boundary",
            "packing_buffer_size",
            "truncation_side",
            "long_documents",
            "window_stride",
            "shuffle_buffer_size",
            "sample_limit",
            "eval_sample_limit",
        )
        advanced += (
            "invalid_records",
            "position_policy",
            "max_messages",
            "max_record_chars",
            "formatting_func",
            "formatting_id",
        )
        # Full causal loss is exactly expressible by the historical loader.
        if self.loss == "causal":
            advanced = tuple(k for k in advanced if k != "loss")
        return self.format not in {
            "auto",
            "chat",
            "prompt_response",
            "text",
            "pretokenized",
        } or any(getattr(self, k) != getattr(defaults, k) for k in advanced)
