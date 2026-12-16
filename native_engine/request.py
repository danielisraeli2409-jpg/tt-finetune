"""Model/data/configuration boundary for the existing Native engine.

This module prepares requests and CPU data only. Numerical selection, lowering,
resource planning and execution remain in the existing engine implementations.
There is deliberately no controller, program-path or optimization-list input.
"""
from dataclasses import dataclass, replace
from pathlib import Path

from tt_finetune.errors import TTFinetuneError


class CandidateDeclined(TTFinetuneError):
    """A rejected training strategy before committing any updates."""

    def __init__(self, strategy, stage, kind, reason, *, evidence=None):
        super().__init__(reason)
        self.strategy = strategy
        self.stage = stage
        self.kind = kind
        self.evidence = evidence

    def to_dict(self):
        return dict(strategy=self.strategy, stage=self.stage, kind=self.kind,
                    reason=str(self), evidence=self.evidence)


@dataclass(frozen=True)
class TrainingRequest:
    model: object
    args: object
    train_dataset: object
    tokenizer: object = None
    data_config: object = None
    eval_dataset: object = None
    adapter_config: object = None
    revision: str | None = None
    resume_from_checkpoint: object = False


class RequestContext:
    """The small CPU request state consumed by existing data/lifecycle owners."""

    def __init__(self, request):
        from tt_finetune.config import TrainingArguments, DataConfig, LoRAConfig
        from tt_finetune.model import BlackholeModel, FastTTModel, TokenizerHandle
        from tt_finetune.public_contract import resolve_contract, adapter_from_dict
        from tt_finetune.data import resolve_dataset
        from collections.abc import Mapping

        args = TrainingArguments.from_object(request.args)
        model = request.model
        tokenizer = request.tokenizer
        if isinstance(tokenizer, Mapping):
            tokenizer = TokenizerHandle(**dict(tokenizer))
        elif isinstance(tokenizer,(str,Path)):
            tokenizer = TokenizerHandle(str(tokenizer))
        if isinstance(model, Mapping):
            options=dict(model)
            identity=options.pop('name_or_path',None)
            if not isinstance(identity,(str,Path))or not str(identity).strip():
                raise ValueError('Model descriptor requires name_or_path')
            if request.revision is not None:
                if options.get('revision',request.revision)!=request.revision:
                    raise ValueError('Request revision conflicts with its model descriptor')
                options['revision']=request.revision
            options.setdefault('max_seq_length',args.max_seq_length)
            options.setdefault('dtype',args.dtype)
            # The existing public loader validates every option. Descriptors
            # carry model identity/loading semantics, never execution rules.
            model=FastTTModel.from_pretrained(str(identity),**options)
        if isinstance(model, (str, Path)):
            model = FastTTModel.from_pretrained(
                str(model), revision=request.revision,
                max_seq_length=args.max_seq_length, dtype=args.dtype)
        if not isinstance(model, BlackholeModel):
            raise TypeError("model must be a checkpoint identity, loading descriptor or BlackholeModel")
        if request.revision is not None and request.revision != model.revision:
            raise ValueError("Request revision conflicts with its model identity")
        adapter = request.adapter_config
        if isinstance(adapter, Mapping):
            adapter = adapter_from_dict(adapter)
        if model.adapter_config is None:
            model = model.add_adapter("default", adapter_config=adapter or LoRAConfig(), activate=True)
        elif adapter is not None and model.adapter_config != adapter:
            raise ValueError("Request adapter conflicts with its model plan")
        data = DataConfig.from_object(request.data_config)
        args, data, length, tokenizer = resolve_contract(
            model, args, data, tokenizer=tokenizer, backend=None,
            has_eval_dataset=request.eval_dataset is not None)
        if args.backend == "blackhole_xla":
            raise ValueError("NativeEngine does not dispatch training to a Source backend")
        self.model, self.args, self.data_config = model, args, data
        self.max_seq_length = length
        self.tokenizer = replace(tokenizer) if tokenizer is not None else TokenizerHandle(
            model.name_or_path, revision=model.revision, trust_remote_code=model.trust_remote_code,
            use_fast=model.use_fast_tokenizer)
        self.tokenizer.worker_loading_settings()
        self._worker_tokenizer = None if tokenizer is None else replace(tokenizer)
        self.train_dataset = resolve_dataset(request.train_dataset, default_split="train")
        if self.train_dataset is None:
            raise ValueError("train_dataset is required")
        self.eval_dataset = (None if args.eval_strategy == "none" else
                             resolve_dataset(request.eval_dataset, default_split="validation"))
        self._data_source, self._eval_data_source = self.train_dataset, self.eval_dataset
        self._source_data_config = data
        self._backend_name = args.backend
        self._prepared_data = self._prepared_evaluation_data = None

    def prepare_data(self, *, split="train"):
        from tt_finetune.data import prepare_data
        from tt_finetune.api_config import evolve

        if split not in {"train", "eval"}:
            raise ValueError("prepare_data split must be train or eval")
        cached = self._prepared_data if split == "train" else self._prepared_evaluation_data
        if cached is not None:
            return cached
        dataset = self._data_source if split == "train" else self._eval_data_source
        if dataset is None:
            raise ValueError("No separate eval_dataset was supplied")
        config = self._source_data_config
        if split == "eval":
            config = evolve(config, sample_limit=config.eval_sample_limit, drop_last=False)
        return prepare_data(dataset, replace(self.tokenizer).load(), config,
            max_seq_length=self.max_seq_length,
            batch_size=self.args.per_device_train_batch_size,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            drop_last=False if split == "eval" else self.args.dataloader_drop_last)


def train_request(engine, request, *, stop_after=None):
    """Resolve the frontend request and enter the existing training pipeline."""
    from time import monotonic_ns

    started = monotonic_ns()
    return engine._fit_context(RequestContext(request), fit_started_ns=started,
                               resume_from_checkpoint=request.resume_from_checkpoint,
                               stop_after=stop_after)


def prepare_context_data(context, *, stop_after=None):
    """Normalize the same model and data before selection in either frontend."""
    from tt_finetune.runtime.native_checkpoint_identity import pin_trainer_checkpoint
    from tt_finetune.runtime.native_batch_archive import prepare_bounded_native_source
    from tt_finetune.runtime.native_batch_context import prepare_input_requirements

    context._native_checkpoint = pin_trainer_checkpoint(context, resolve_snapshot=True)
    plan = context.prepare_data()
    plan = prepare_bounded_native_source(context, plan)
    context._prepared_data = plan
    prepare_input_requirements(context, plan, stop_after=stop_after, original_streamed=True)
    return plan


def training_checkpoint(context, profile):
    """Use the resolved checkpoint that supplied this invocation's tokenizer."""
    checkpoint = getattr(context, "_native_checkpoint", None)
    if checkpoint is not None:
        return checkpoint
    from tt_finetune.runtime.native_source_capture import pinned_checkpoint

    return pinned_checkpoint(context.model, profile)


def selected_layerwise(context, plan, *, declines=None):
    from .layerwise import prepare_original_layerwise

    options = {} if declines is None else {"declines": declines}
    layerwise = prepare_original_layerwise(context, plan, **options)
    if layerwise is None:
        layerwise = prepare_original_layerwise(context, plan,
            batched_only=plan.batch_size > 1, before_compile=True, **options)
    return layerwise


def _prepared_routes(context, plan, *, resume, allow_terminal_evaluation, declines=None):
    """Use the existing precedence and defer remaining builders until needed."""
    from tt_finetune.runtime.native_autotune import native_tuning_requested

    options = {} if declines is None else {"declines": declines}
    tuning = native_tuning_requested(context.args)
    if tuning and (
            resume or context.args.runtime_mode != "isolated"
            or getattr(context.data_config, "_native_evaluation_descriptor", None) is not None):
        if declines is not None:
            declines.append(CandidateDeclined("direct", "autotune", "numerical_contract",
                "Source-free Native tuning requires a fresh isolated Full Resident plan without scheduled evaluation"))
        return
    if not resume and not tuning:
        from .layerwise import prepare_explicit_mask_layerwise

        masked = prepare_explicit_mask_layerwise(context, plan)
        if masked is not None:
            yield masked, None
    layerwise = selected_layerwise(context, plan, **options)
    if layerwise is not None:
        yield layerwise, None
    from .direct_fit import direct_request

    direct = direct_request(context, plan, resume=resume,
                            allow_terminal_evaluation=allow_terminal_evaluation, **options)
    from .layerwise import prepare_mixed_layerwise

    layerwise = prepare_mixed_layerwise(context, plan, direct, resume=resume)
    if layerwise is not None:
        yield layerwise, None
    if direct is None and not resume and not tuning and plan.batch_size == 1:
        from .layerwise import prepare_original_layerwise

        single = prepare_original_layerwise(
            context, plan, before_compile=True, fixed_single_fallback=True, **options)
        if single is not None:
            yield single, None
    if (direct is None and not resume and plan.batch_size > 1
            and getattr(context.data_config, "_native_evaluation_descriptor", None) is not None):
        from .layerwise import prepare_original_layerwise

        layerwise = prepare_original_layerwise(
            context, plan, before_compile=True, batched_only=True, fixed_batched_evaluation=True,
            **options)
        if layerwise is not None:
            yield layerwise, None
    if direct is not None:
        yield None, direct


def require_runtime(args):
    from tt_finetune.errors import TTDependencyError
    from .launch import launch_profile

    if launch_profile(args) is None:
        raise TTDependencyError("Native runtime or Blackhole device unavailable. Run tt-finetune doctor.")


def unrepresented_request(declines=()):
    from tt_finetune.errors import TTCompileError, TTOutOfMemoryError, TTUnsupportedGeometryError

    if not declines:
        return TTCompileError("Native preparation could not represent this model, data, and training configuration.")
    summary = "; ".join(f"{item.strategy} {item.stage}: {item}" for item in declines)
    kinds = {item.kind for item in declines}
    if kinds & {"capacity", "fragmentation"}:
        error_type = TTOutOfMemoryError
    elif kinds == {"numerical_contract"}:
        error_type = TTUnsupportedGeometryError
    else:
        error_type = TTCompileError
    error = error_type(f"No compatible Native execution candidate was admitted. {summary}")
    error.candidate_declines = [item.to_dict() for item in declines]
    return error


def inspect_context(context, method, *, steps=None):
    """Use Fit's preparation for public Native inspection and smoke."""
    from time import monotonic_ns
    from tt_finetune.errors import TTUnsupportedGeometryError
    from tt_finetune.runtime.native_autotune import native_tuning_requested, run_native_autotune
    from tt_finetune.runtime.native_resume import prepare_resume_request
    from .direct_fit import prepare_direct_fit
    from .launch import launch_training

    started = monotonic_ns()
    require_runtime(context.args)
    prepare_resume_request(context, False)
    plan = prepare_context_data(context)
    declines = []
    tuning = method == "compile_profile" and native_tuning_requested(context.args)
    for layerwise, selection in _prepared_routes(context, plan, resume=False,
            allow_terminal_evaluation=True, declines=declines):
        try:
            if layerwise is not None:
                if tuning:
                    raise TTUnsupportedGeometryError("The selected Layerwise strategy does not support Native Full Resident tuning")
                return layerwise.smoke(steps) if method == "smoke" else getattr(layerwise, method)()
            with prepare_direct_fit(context, plan, selection, fit_started_ns=started,
                                    stop_after=steps if method == "smoke" else None) as (backend, lease, session, _):
                if method == "smoke":
                    from tt_finetune.runtime.native_smoke import run_native_smoke

                    return run_native_smoke(backend, binding=backend.binding, prepared_data=plan,
                        tokenizer=backend.tokenizer, steps=steps,
                        launch=lambda **request: launch_training(**request, inherited_lease=lease, reserved_session=session))
                if tuning:
                    measured = run_native_autotune(backend, binding=backend.binding, prepared_data=plan,
                        tokenizer=backend.tokenizer, data_config=context.data_config, inherited_lease=lease)
                    result = dict(measured.profile, profile_path=str(measured.profile_path))
                else:
                    result = getattr(backend, method)()
                scope = backend.binding.manifest["execution_scope"]
                if method == "preflight":
                    result["selected_path"] = ("native_device_owned" if scope == "full_step_resident"
                                               else "native_bounded_resident_regions")
                result["execution_scope"] = scope
                result["source_optimizer_updates"] = 0
                return result
        except CandidateDeclined as decline:
            declines.append(decline)
    raise unrepresented_request(declines)


def train_context(context, *, resume_from_checkpoint=False, stop_after=None,
                  fit_started_ns=None):
    """Train using the normalized CPU model and data context from either frontend."""
    from time import monotonic_ns
    from tt_finetune.errors import TTUnsupportedGeometryError
    from tt_finetune.runtime.native_autotune import native_tuning_requested
    from tt_finetune.runtime.native_resume import prepare_resume_request
    from tt_finetune.text_data.core import write_json
    from .direct_fit import run_direct_fit
    from .layerwise import prepare_original_layerwise
    from .memory_policy import FullResidentMemoryDeclined

    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError("stop_after must be a positive optimizer-step limit")
    started = monotonic_ns() if fit_started_ns is None else fit_started_ns
    require_runtime(context.args)
    resume = prepare_resume_request(context, resume_from_checkpoint)
    from tt_finetune._terminal import stage
    plan = prepare_context_data(context, stop_after=stop_after)
    stage("Selecting execution strategy")
    # The five-update symbolic trace needs three matching generations of
    # the terminal cycle. At most two startup bodies can precede it.
    declines = []
    rejected_layerwise = []
    tuning = native_tuning_requested(context.args)
    routes = _prepared_routes(context, plan, resume=resume, declines=declines,
        allow_terminal_evaluation=stop_after is None or stop_after >= 3)
    for layerwise, direct in routes:
        if layerwise is not None:
            if tuning:
                raise TTUnsupportedGeometryError("The selected Layerwise strategy does not support Native Full Resident tuning")
            try:
                stage("Preparing Layerwise training")
                return layerwise.train(resume=resume, stop_after=stop_after)
            except CandidateDeclined as decline:
                declines.append(decline)
                rejected_layerwise.append(layerwise.numerical_candidate())
                continue
        _, _, _, _, _, batched_loss, plain_batched, _ = direct
        alternate = None
        if not resume and not tuning and (batched_loss is not None or plain_batched):
            alternate = prepare_original_layerwise(context, plan, batched_only=True,
                before_compile=True, compare_full_loss_workspace=True,
                direct_bounded_loss=batched_loss, declines=declines)
            if alternate is not None and any(alternate.numerical_candidate() == rejected
                                             for rejected in rejected_layerwise):
                alternate = None
            # The plain public-logits route cannot use the ordered packet
            # adjoint for a partial final query block. Prefer the admitted
            # worker that owns both the full blocks and their exact tail.
            if plain_batched and alternate is not None and alternate.has_ordered_batched_tail():
                try:
                    return alternate.train(resume=resume, stop_after=stop_after)
                except CandidateDeclined as decline:
                    declines.append(decline)
                    rejected_layerwise.append(alternate.numerical_candidate())
                    alternate = None
        startup = None
        try:
            result = run_direct_fit(context, plan, direct, fit_started_ns=started, resume=resume,
                                    stop_after=stop_after, layerwise_alternate=alternate)
            if rejected_layerwise:
                path = Path(result.output_dir) / "NATIVE_CANDIDATE_DECLINES.json"
                write_json(path, [decline.to_dict() for decline in declines], overwrite=False)
                result.artifacts["native_candidate_declines"] = str(path)
            return result
        except CandidateDeclined as decline:
            declines.append(decline)
        except FullResidentMemoryDeclined as decline:
            if resume or not alternate or decline.data_plan != plan.fingerprint:
                raise
            startup = dict(decline.receipt, preparation_phases=decline.preparation_phases)
        if alternate is not None:
            stage("Checking alternate Layerwise plan")
            try:
                result = alternate.train(resume=resume, stop_after=stop_after)
            except CandidateDeclined as decline:
                if startup is not None:
                    declines.append(CandidateDeclined(
                        "full_step_resident", "startup", "verified_recording",
                        startup["reason"], evidence=startup))
                declines.append(decline)
                continue
            output = Path(result.output_dir)
            if startup is not None:
                path = output / "FULL_RESIDENT_WORKSPACE_ADMISSION.json"
                write_json(path, startup, overwrite=False)
                result.artifacts["full_resident_workspace_admission"] = str(path)
            if declines:
                path = output / "NATIVE_CANDIDATE_DECLINES.json"
                write_json(path, [decline.to_dict() for decline in declines], overwrite=False)
                result.artifacts["native_candidate_declines"] = str(path)
            return result

    raise unrepresented_request(declines)
