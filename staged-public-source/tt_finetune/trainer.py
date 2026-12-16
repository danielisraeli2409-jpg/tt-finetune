"""Notebook-facing supervised fine-tuning trainer."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .api_config import deprecated, evolve, supplied
from .config import (
    CompileBucket,
    DataConfig,
    IA3Config,
    LoRAConfig,
    PEFTAdapterConfig,
    TokenRowsConfig,
    TrainingArguments,
)
from .data import resolve_dataset
from .model import BlackholeModel, TokenizerHandle


class _TrainerCore:
    """Train a causal-language-model LoRA on Blackhole.

    Normal training delegates preparation and execution to the Native engine.
    """

    def __init__(
        self,
        *,
        model: BlackholeModel,
        args: TrainingArguments | Mapping[str, Any] | Any,
        train_dataset: Any,
        eval_dataset: Any = None,
        tokenizer: TokenizerHandle | Any | None = None,
        data_config: DataConfig | None = None,
        dataset_text_field: str | None = None,
        formatting_func: Callable[[Mapping[str, Any]], str] | None = None,
        backend: str | None = None,
        workspace: str | Path | None = None,
    ):
        if not isinstance(model, BlackholeModel):
            raise TypeError("model must come from FastLanguageModel.from_pretrained")
        self.model = model
        self.args = TrainingArguments.from_object(args)
        self._original_train_dataset = train_dataset
        self._original_eval_dataset = eval_dataset
        self.data_config = DataConfig.from_object(data_config)
        from .public_contract import resolve_contract

        self.args, self.data_config, self.max_seq_length, tokenizer = resolve_contract(
            model,
            self.args,
            self.data_config,
            tokenizer=tokenizer,
            backend=backend,
            has_eval_dataset=eval_dataset is not None,
        )
        self.tokenizer = (
            replace(tokenizer)
            if tokenizer is not None
            else TokenizerHandle(
                model.name_or_path,
                revision=model.revision,
                trust_remote_code=model.trust_remote_code,
                use_fast=model.use_fast_tokenizer,
            )
        )
        if tokenizer is not None:
            tokenizer.worker_loading_settings()  # Reject unsaved live mutations now.
        self._worker_tokenizer = None if tokenizer is None else replace(tokenizer)
        if self.args.eval_strategy == "none":
            eval_dataset = None
        train_dataset = resolve_dataset(train_dataset, default_split="train")
        eval_dataset = resolve_dataset(eval_dataset, default_split="validation")
        if dataset_text_field is not None:
            deprecated("dataset_text_field belongs in DataConfig(text_field=...).")
            if (
                supplied(self.data_config, "text_field")
                and self.data_config.text_field != dataset_text_field
            ):
                raise ValueError(
                    "dataset_text_field conflicts with DataConfig.text_field"
                )
            if supplied(self.data_config, "format") and self.data_config.format not in {
                "text",
                "raw",
                "auto",
            }:
                raise ValueError("dataset_text_field conflicts with DataConfig.format")
            self.data_config = evolve(
                self.data_config,
                format="text",
                text_field=dataset_text_field,
                loss="causal",
                assistant_only_loss=False,
            )
        if formatting_func is not None:
            deprecated(
                "formatting_func belongs in DataConfig(formatting_func=..., formatting_id=...)."
            )
            if (
                self.data_config.formatting_func is not None
                and self.data_config.formatting_func is not formatting_func
            ):
                raise ValueError("Two different formatting functions were supplied")
            if not self.data_config.formatting_id:
                raise ValueError(
                    "Legacy formatting_func requires DataConfig(formatting_id='your-transform-v1') for deterministic cache/resume"
                )
            if self.data_config.loss not in {None, "causal"}:
                raise ValueError(
                    "Text formatting_func conflicts with non-causal loss masking"
                )
            self.data_config = evolve(self.data_config, formatting_func=formatting_func)
        train_dataset, _ = self._peek_row(train_dataset)
        self._data_source = train_dataset
        self._eval_data_source = eval_dataset
        self._source_data_config = self.data_config
        self.train_dataset, self.eval_dataset = train_dataset, eval_dataset
        self._prepared_data = None
        self._prepared_evaluation_data = None
        self._prepared_for_engine = False
        self._engine_data_config = self.data_config
        self._backend = None
        self._backend_explicitly_set = False
        self._backend_name = self.args.backend
        self._workspace = workspace
        self._last_result = None
        self._execution_report = {
            "status": "not_executed",
            "requested": self.args.backend,
            "selected_path": None,
            "fallback": None,
        }

    @property
    def backend(self):
        """Advanced compatibility access; ordinary inspection never needs it."""
        if self._backend is None:
            if self.data_config.requires_cpu_preparation:
                self._prepare_engine_data()
            factory = (
                BlackholeXlaBackend
                if self._backend_name == "blackhole_xla"
                else DirectBlackholeBackend
            )
            self._backend = factory(
                model=self.model,
                args=self.args,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                data_config=self._engine_data_config,
                workspace=self._workspace,
                **(
                    {"tokenizer": replace(self._worker_tokenizer)}
                    if self._worker_tokenizer
                    else {}
                ),
            )
        return self._backend

    @backend.setter
    def backend(self, value):
        self._backend = value
        self._backend_explicitly_set = value is not None

    def _prepare_engine_data(self):
        if self._prepared_for_engine:
            return
        from .runtime.native_checkpoint_identity import pin_trainer_checkpoint
        pin_trainer_checkpoint(self)
        plan = self.prepare_data()
        from .runtime.native_batch_archive import prepare_bounded_native_source
        plan = prepare_bounded_native_source(self,plan)
        # Subsequent calls must reuse the retained one-shot dataset.
        self._prepared_data = plan
        from .runtime.native_batch_context import prepare_input_requirements
        prepare_input_requirements(self,plan)
        training = plan.as_training_dataset()
        validation = None
        if self.eval_dataset is not None:
            validation = self.prepare_data(split="eval").as_training_dataset()
        self.train_dataset, self.eval_dataset = training, validation
        self._engine_data_config = DataConfig(
            format="pretokenized",
            packing=False,
            truncation=False,
            append_eos_token=False,
            sequence_bucketing=self.data_config.sequence_bucketing,
            sequence_buckets=self.data_config.sequence_buckets,
            tokenization_workers=self.data_config.tokenization_workers,
            dataloader_workers=self.data_config.dataloader_workers,
            prefetch_batches=self.data_config.prefetch_batches,
        )
        self._prepared_data = plan
        self._prepared_for_engine = True
        if not self._backend_explicitly_set:
            self._backend = None

    @staticmethod
    def _peek_row(dataset: Any) -> tuple[Any, Mapping[str, Any]]:
        if isinstance(dataset, (str, Path)):
            source = Path(dataset)
            if not source.is_file():
                raise FileNotFoundError(source)
            with source.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        break
                else:
                    raise ValueError(f"dataset is empty: {source}")
            if not isinstance(row, Mapping):
                raise TypeError("the first JSONL row is not an object")
            return dataset, row
        if (
            hasattr(dataset, "__len__")
            and hasattr(dataset, "__getitem__")
            and not isinstance(dataset, Mapping)
        ):
            if not len(dataset):
                raise ValueError("dataset is empty")
            row = dataset[0]
            return dataset, row
        if isinstance(dataset, Sequence):
            if not dataset:
                raise ValueError("dataset is empty")
            row = dataset[0]
            if not isinstance(row, Mapping):
                raise TypeError("dataset row 0 is not a mapping")
            return dataset, row
        iterator = iter(dataset)
        try:
            row = next(iterator)
        except StopIteration as error:
            raise ValueError("dataset is empty") from error
        if not isinstance(row, Mapping):
            raise TypeError("dataset row 0 is not a mapping")
        if iterator is dataset or getattr(dataset, "replayable", True) is False:
            import itertools
            retained = itertools.chain([row], iterator)
            from .text_data.sources import TextDataset
            if isinstance(dataset, TextDataset):
                # Peeking must retain finite/take bounds, composition and the
                # original source identity. A bare chain would erase these
                # contracts and misclassify a bounded source as infinite.
                from copy import copy
                consumed = False
                def once():
                    nonlocal consumed
                    if consumed:
                        from .text_data.core import DataContractError
                        raise DataContractError("one-shot dataset was already consumed")
                    consumed = True
                    yield from retained
                dataset = copy(dataset)
                dataset._factory = once
            else:
                dataset = retained
        else:
            close = getattr(iterator, "close", None)
            if close:
                close()
        return dataset, row

    def _inspect_native(self, method, *, steps=None):
        if self._backend_explicitly_set or self._backend_name == "blackhole_xla":
            return None
        from native_engine.request import inspect_context

        return inspect_context(self, method, steps=steps)

    def preflight(self) -> dict[str, Any]:
        result = self._inspect_native("preflight")
        if result is not None:
            return result
        self._prepare_engine_data()
        return self.backend.preflight()

    def smoke(self, steps: int | None = None) -> Any:
        steps = self.args.smoke_steps if steps is None else steps
        if type(steps) is not int or steps < 1:
            raise ValueError("Native smoke_steps must be a positive optimizer-update count")
        result = self._inspect_native("smoke", steps=steps)
        if result is not None:
            return result
        self._prepare_engine_data()
        return self.backend.smoke(steps)

    def train(
        self,
        *,
        resume_from_checkpoint: bool | str = False,
        stop_after: int | None = None,
    ) -> Any:
        from time import monotonic_ns

        started = monotonic_ns()
        if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
            raise ValueError("stop_after must be a positive optimizer-step limit")
        # Tokenizer preparation must not autoload an accelerator client in the
        # notebook process. The actual isolated worker initializes its runtime
        # only after inheriting the physical-card/reset leases.
        import os
        import sys
        if "torch" not in sys.modules:
            os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        from ._terminal import training_display

        with training_display(self) as display:
            return self._train_with_display(display, started, resume_from_checkpoint, stop_after)

    def _train_with_display(self, display, started, resume_from_checkpoint, stop_after):
        try:
            if not self._backend_explicitly_set and self._backend_name != "blackhole_xla":
                from native_engine import NativeEngine

                self._last_result = NativeEngine()._fit_context(
                    self, resume_from_checkpoint=resume_from_checkpoint, stop_after=stop_after,
                    fit_started_ns=started)
            else:
                from .runtime.native_resume import prepare_resume_request

                resume_from_checkpoint = prepare_resume_request(self, resume_from_checkpoint)
                self._prepare_engine_data()
                self._last_result = self.backend.train(
                    resume=resume_from_checkpoint, stop_after=stop_after)
        except BaseException as error:
            self._execution_report = {
                "status": "failed",
                "requested": self.args.backend,
                "selected_path": None,
                "fallback": "not_reported",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            for field in ("candidate_declines", "allocation_details"):
                evidence = getattr(error, field, None)
                if evidence is not None:
                    self._execution_report[field] = evidence
            if isinstance(error, Exception):
                from ._diagnostics import describe

                diagnostic = describe(error, display)
                self._execution_report["diagnostic"] = diagnostic
                if hasattr(error, "add_note"):
                    error.add_note(diagnostic)
            raise
        from .public_config import execution_evidence

        self._execution_report = execution_evidence(
            self._last_result, requested=self.args.backend, display=display
        )
        display.finish(self._last_result, self._execution_report)
        return self._last_result

    def compile(
        self,
        *,
        buckets: Sequence[CompileBucket | Mapping[str, Any] | Any] | None = None,
    ) -> dict[str, Any]:
        """Precompile/profile this exact semantic training geometry.

        Candidate jobs use isolated model and optimizer state. The resulting
        measured plan may be reused by ``train()``; candidate training state is
        never reused.
        """

        if buckets is not None:
            normalized: list[CompileBucket] = []
            seen: set[tuple[int, int, int, int]] = set()
            for value in buckets:
                bucket = CompileBucket.from_object(value)
                identity = (
                    bucket.rank,
                    bucket.batch_size,
                    bucket.sequence_length,
                    bucket.gradient_accumulation_steps,
                )
                if identity not in seen:
                    normalized.append(bucket)
                    seen.add(identity)
            if not normalized:
                raise ValueError("compile buckets cannot be empty")
            profiles = [self._compile_bucket(item) for item in normalized]
            return {
                "status": "compiled_bucket_profiles_ready",
                "bucket_count": len(profiles),
                "profiles": profiles,
                "scheduling": {
                    "device_profile_jobs": "serialized",
                    "maximum_concurrent_device_jobs": 1,
                    "reason": (
                        "one P150a cannot safely admit independent PJRT "
                        "profiling processes concurrently"
                    ),
                    "parallel_host_discovery": "allowed",
                },
                "training_state_reused": False,
            }

        result = self._inspect_native("compile_profile")
        if result is None:
            self._prepare_engine_data()
            result = self.backend.compile_profile()
        # A newly measured profile contains dataclass-derived tuples while a
        # cache hit has passed through JSON and therefore contains lists.
        # Normalize at the public boundary so first compile and cache-hit
        # results have one stable, JSON-compatible value contract.
        return json.loads(
            json.dumps(result, sort_keys=True, default=str)
        )

    def _compile_bucket(self, bucket: CompileBucket) -> dict[str, Any]:
        adapter = self.model.adapter_config
        assert adapter is not None
        if isinstance(adapter, (IA3Config, TokenRowsConfig)):
            accepted = (None, 1) if isinstance(adapter, IA3Config) else (None,)
            if bucket.rank not in accepted:
                raise ValueError(f'{adapter.adapter_type} has no LoRA rank; compile buckets use rank=None')
            # Preserve the old API's R1 placeholder as an input spelling only.
            # Never place it into the actual source/engine geometry.
            bucket=replace(bucket,rank=None)
            planned_adapter: PEFTAdapterConfig = adapter
        else:
            assert isinstance(adapter, LoRAConfig)
            if bucket.rank is None:raise ValueError('LoRA compile bucket requires its actual positive rank')
            alpha = (
                adapter.lora_alpha
                if bucket.rank == adapter.r
                else max(
                    1,
                    round(bucket.rank * adapter.lora_alpha / adapter.r),
                )
            )
            planned_adapter = replace(
                adapter,
                r=bucket.rank,
                lora_alpha=alpha,
            )
        plans = tuple(
            replace(item, adapter=planned_adapter)
            if item.name == self.model.adapter_name
            else item
            for item in self.model.adapters
        )
        planned_model = replace(
            self.model,
            max_seq_length=bucket.sequence_length,
            lora=planned_adapter,
            adapters=plans,
        )
        suffix = (
            f"compile-r{bucket.rank}-b{bucket.batch_size}-"
            f"s{bucket.sequence_length}-g{bucket.gradient_accumulation_steps}"
        )
        planned_args = replace(
            self.args,
            output_dir=f"{self.args.output_dir}.{suffix}",
            per_device_train_batch_size=bucket.batch_size,
            max_seq_length=bucket.sequence_length,
            gradient_accumulation_steps=(bucket.gradient_accumulation_steps),
        )
        trainer = SFTTrainer(
            model=planned_model,
            args=planned_args,
            train_dataset=self._data_source,
            eval_dataset=self._original_eval_dataset,
            tokenizer=(
                None
                if self._worker_tokenizer is None
                else replace(self._worker_tokenizer)
            ),
            data_config=evolve(self.data_config, max_seq_length=bucket.sequence_length),
            backend=self._backend_name,
            workspace=self._workspace,
        )
        result = trainer.compile()
        return {"bucket": bucket.to_dict(), **result}

    def compile_cache(self) -> dict[str, Any]:
        """Inspect cached preparation artifacts and measured Native profiles."""
        if self._backend_explicitly_set or self._backend_name == "blackhole_xla":
            return self.backend.profile_cache_inventory()
        from native_engine.training import native_cache_inventory

        return native_cache_inventory(self.args)

    def data_plan(self, *, cpu: bool = True, max_records: int = 1000):
        """Inspect the actual shared CPU preparation plan without a device."""
        if not cpu:
            deprecated(
                "data_plan(cpu=False) is engine-specific; use plan() for static execution support."
            )
            return self.backend.data_plan()
        result = self.prepare_data().inspect(max_records=max_records)
        result["effective_max_seq_length"] = self.max_seq_length
        result["training_arguments"] = self.args.to_dict()
        result["execution_qualification"] = "CPU_ONLY; device integration not implied"
        return result

    def prepare_data(self, *, tokenizer=None, dataset=None, split="train", **kwargs):
        """Use the same preparation owner used by train(); no device imports."""
        from .data import prepare_data

        if split not in {"train", "eval"}:
            raise ValueError("prepare_data split must be train or eval")
        if (split=='eval' and dataset is None and tokenizer is None and not kwargs
                and self._prepared_evaluation_data is not None):
            return self._prepared_evaluation_data
        if split == "eval" and dataset is None:
            dataset = self._eval_data_source
            if dataset is None:
                raise ValueError("No separate eval_dataset was supplied")
        if (
            self._prepared_data is not None
            and tokenizer is None
            and dataset is None
            and not kwargs
        ):
            return self._prepared_data
        selected = (
            tokenizer if tokenizer is not None else replace(self.tokenizer).load()
        )
        options = {
            "max_seq_length": self.max_seq_length,
            "batch_size": self.args.per_device_train_batch_size,
            "gradient_accumulation_steps": self.args.gradient_accumulation_steps,
            "drop_last": self.args.dataloader_drop_last,
        }
        for key in ("max_seq_length", "batch_size", "gradient_accumulation_steps"):
            if key in kwargs and kwargs[key] != options[key]:
                raise ValueError(
                    f"prepare_data {key} conflicts with the trainer contract"
                )
        options.update(kwargs)
        config = self._source_data_config
        if split == "eval":
            config = evolve(
                config, sample_limit=config.eval_sample_limit, drop_last=False
            )
            options["drop_last"] = False
        elif dataset is not None and options.get("drop_last") is False:
            config = evolve(config, drop_last=False)
        return prepare_data(
            self._data_source if dataset is None else dataset,
            selected,
            config,
            **options,
        )

    def preview(self, *, max_samples=1, max_tokens=64):
        """Rendered text, exact IDs/labels and supervision flags on CPU."""
        return self.prepare_data().inspect(
            max_records=max_samples,
            preview=max_samples,
            preview_tokens_limit=max_tokens,
        )["examples"]

    def execution_report(self):
        """Actual worker evidence, distinct from static planner predictions."""
        return dict(self._execution_report)

    def save_pretrained(self, path: str | Path) -> Path:
        if self._last_result is None:
            raise RuntimeError("train() must complete before save_pretrained()")
        source = Path(self._last_result.adapter_dir)
        destination = Path(path).expanduser().resolve()
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"adapter destination is not empty: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            target = destination / item.name
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
        return destination

    def save_adapter(
        self,
        path: str | Path,
        *,
        name: str | None = None,
    ) -> Path:
        """Save the active result or copy one inactive named source adapter."""

        selected = name or self.model.adapter_name
        if selected == self.model.adapter_name:
            return self.save_pretrained(path)
        try:
            plan = next(item for item in self.model.adapters if item.name == selected)
        except StopIteration as error:
            raise KeyError(
                f"unknown adapter {selected!r}; available: {self.model.adapter_names}"
            ) from error
        if plan.path is None:
            raise RuntimeError(
                f"inactive adapter {selected!r} has not been trained or loaded"
            )
        source = Path(plan.path).expanduser().resolve()
        destination = Path(path).expanduser().resolve()
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"adapter destination is not empty: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            target = destination / item.name
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
        return destination

    def save_config(self, path: str | Path) -> Path:
        from .public_config import save_trainer_config

        return save_trainer_config(self, path)

    @classmethod
    def from_yaml(cls, path, **overrides):
        from .public_config import load_trainer_config

        return cls(**load_trainer_config(path, **overrides))


class SFTTrainer(_TrainerCore):
    """Concise Hugging Face-style trainer backed by the proven TT engine."""

    @classmethod
    def supports(
        cls,
        *,
        model: Any,
        rank: int = 8,
        batch_size: int = 1,
        sequence_length: int = 128,
        target_modules: str | Sequence[str] = "auto",
        adapter_type: str = "lora",
        feedforward_modules: str | Sequence[str] = "ia3_feedforward",
        use_rslora: bool = False,
        use_dora: bool = False,
        lora_dropout: float = 0.0,
        lora_bias: str = "none",
        lora_plus_lr_ratio: float | None = None,
        layers_to_transform: Sequence[int] | None = None,
        precision: str = "bfloat16",
        revision: str | None = None,
        trust_remote_code: bool = False,
        memory_mode: str = "auto",
    ):
        """Return a structured static support/admission prediction."""

        from .capabilities import query_support

        return query_support(
            model=model,
            rank=rank,
            batch_size=batch_size,
            sequence_length=sequence_length,
            target_modules=target_modules,
            adapter_type=adapter_type,
            feedforward_modules=feedforward_modules,
            use_rslora=use_rslora,
            use_dora=use_dora,
            lora_dropout=lora_dropout,
            lora_bias=lora_bias,
            lora_plus_lr_ratio=lora_plus_lr_ratio,
            layers_to_transform=layers_to_transform,
            precision=precision,
            revision=revision,
            trust_remote_code=trust_remote_code,
            memory_mode=memory_mode,
        )

    def plan(self) -> dict[str, Any]:
        """Inspect automatic architecture, memory and execution planning.

        This is compilation-free.  ``selection_status`` inside
        ``automatic_plan`` distinguishes an analytical candidate from a
        measured silicon winner or compatible cache hit.
        """

        # Explicit streamed training has a different operand lifetime than
        # generic graph execution. Inspect the same memory contract that this
        # backend will enforce, rather than reporting a generic rejection for
        # a request that train() admits. Default/generic inspection is unchanged.
        if self._backend_explicitly_set:
            native_request = getattr(
                self.backend, "_requests_streamed_memory_contract", None
            )
            streamed = callable(native_request) and native_request()
        elif self._backend_name == "blackhole_xla":
            streamed = False
        else:
            from .backends.direct import DirectBlackholeBackend as DirectBackend

            streamed = DirectBackend._supports_streamed_memory_contract(self.model, self.args)
        if streamed:
            return self.backend._memory_support().to_dict()

        adapter = self.model.adapter_config
        assert adapter is not None
        if isinstance(adapter, LoRAConfig):
            rank = int(adapter.r)
            use_rslora = bool(getattr(adapter, "use_rslora", False))
            use_dora = bool(getattr(adapter, "use_dora", False))
            lora_plus_lr_ratio = getattr(adapter, "lora_plus_lr_ratio", None)
            feedforward = "ia3_feedforward"
        else:
            rank = None
            use_rslora = False
            use_dora = False
            lora_plus_lr_ratio = None
            feedforward = adapter.feedforward_modules if isinstance(adapter, IA3Config) else "ia3_feedforward"
        support = self.supports(
            model=self.model,
            rank=rank,
            batch_size=self.args.per_device_train_batch_size,
            sequence_length=(self.args.max_seq_length or self.model.max_seq_length),
            target_modules=adapter.target_modules,
            adapter_type=adapter.adapter_type,
            feedforward_modules=feedforward,
            use_rslora=use_rslora,
            use_dora=use_dora,
            lora_dropout=getattr(adapter, "lora_dropout", 0.0),
            lora_bias=getattr(adapter, "bias", "none"),
            lora_plus_lr_ratio=lora_plus_lr_ratio,
            layers_to_transform=adapter.layers_to_transform,
            precision=self.args.dtype,
            revision=self.model.revision,
            trust_remote_code=self.model.trust_remote_code,
            memory_mode=self.args.memory_mode,
        )
        return support.to_dict()

    def __init__(
        self,
        *,
        model: BlackholeModel,
        dataset: Any = None,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        args: TrainingArguments | Mapping[str, Any] | Any | None = None,
        tokenizer: TokenizerHandle | Any | None = None,
        adapter_config: PEFTAdapterConfig | None = None,
        rank: int | None = None,
        alpha: int | None = None,
        dropout: float | None = None,
        target_modules: str | Sequence[str] | None = None,
        bias: str | None = None,
        use_rslora: bool | None = None,
        use_dora: bool | None = None,
        lora_plus_lr_ratio: float | None = None,
        layers_to_transform: Sequence[int] | None = None,
        layers_pattern: str | None = None,
        output_dir: str | None = None,
        backend: str | None = None,
        data_config: DataConfig | None = None,
        workspace: str | Path | None = None,
        dataset_text_field: str | None = None,
        formatting_func: Callable | None = None,
        **training_kwargs: Any,
    ):
        if train_dataset is not None and dataset is not None:
            raise ValueError("pass dataset or train_dataset, not both")
        if dataset is not None:
            deprecated("dataset is a compatibility alias; use train_dataset.")
        train_dataset = train_dataset if train_dataset is not None else dataset
        if train_dataset is None:
            raise ValueError("dataset or train_dataset is required")
        if not isinstance(model, BlackholeModel):
            raise TypeError("model must come from FastTTModel.from_pretrained()")
        shorthand = {
            "r": rank,
            "lora_alpha": alpha,
            "lora_dropout": dropout,
            "target_modules": target_modules,
            "bias": bias,
            "use_rslora": use_rslora,
            "use_dora": use_dora,
            "lora_plus_lr_ratio": lora_plus_lr_ratio,
            "layers_to_transform": layers_to_transform,
            "layers_pattern": layers_pattern,
        }
        shorthand = {k: v for k, v in shorthand.items() if v is not None}
        if shorthand:
            deprecated(
                "Trainer adapter shorthand is deprecated; use adapter_config=LoRAConfig(...)."
            )
        if adapter_config is not None and isinstance(adapter_config, Mapping):
            from .public_contract import adapter_from_dict

            adapter_config = adapter_from_dict(adapter_config)
        if adapter_config is not None and shorthand:
            raise ValueError("adapter_config conflicts with trainer adapter shorthand")
        if model.adapter_config is not None:
            if adapter_config is not None and adapter_config != model.adapter_config:
                raise ValueError("model adapter conflicts with adapter_config")
            if shorthand and any(
                getattr(model.adapter_config, k, None) != v
                for k, v in shorthand.items()
            ):
                raise ValueError(
                    "model adapter conflicts with trainer adapter shorthand"
                )
        else:
            if rank is not None and alpha is None:
                shorthand["lora_alpha"] = 2 * rank
            chosen = adapter_config or LoRAConfig(**shorthand)
            model = model.add_adapter("default", adapter_config=chosen, activate=True)
        if args is None:
            args = TrainingArguments.from_object(
                {"output_dir": output_dir or "./tt-output", **training_kwargs}
            )
        else:
            args = TrainingArguments.from_object(args)
            if training_kwargs:
                raise ValueError(
                    "pass either args or individual training keyword arguments"
                )
            if output_dir is not None and output_dir != args.output_dir:
                raise ValueError(
                    "output_dir conflicts with TrainingArguments.output_dir"
                )
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            data_config=data_config,
            backend=backend,
            workspace=workspace,
            dataset_text_field=dataset_text_field,
            formatting_func=formatting_func,
        )


# Identity alias: all historical methods use the same implementation and state.
TTTrainer = SFTTrainer


def DirectBlackholeBackend(**kwargs):
    from ._runtime_bootstrap import activate_bundled_runtime

    activate_bundled_runtime()
    from .backends.direct import DirectBlackholeBackend as implementation

    return implementation(**kwargs)


def BlackholeXlaBackend(**kwargs):
    from ._runtime_bootstrap import activate_bundled_runtime

    activate_bundled_runtime()
    from .backends.blackhole import BlackholeXlaBackend as implementation

    return implementation(**kwargs)
