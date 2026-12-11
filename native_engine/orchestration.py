"""Shared entry into the original development preparation and planning code."""

from pathlib import Path

from .compile_context import uses_original_canonical_bf16_output_rows
from .preparation import prepare_native_program


class NativeEngine:
    """Run the original pipeline; frontends provide inputs, never planning rules.

    Historical sealed controllers remain immutable reference artifacts. Public
    requests enter these same callable implementations from either frontend.
    """

    def __init__(self, source_root=None):
        self.source_root = (Path(source_root).resolve() if source_root is not None
                            else Path(__file__).resolve().parents[1])

    def fit(self, *, model, train_dataset, args, tokenizer=None,
            data_config=None, eval_dataset=None, adapter_config=None,
            revision=None, resume_from_checkpoint=False, stop_after=None):
        """One model/data/settings request; all execution choices belong here.

        No controller, prebuilt program, pass list or model-specific schedule
        can be supplied through this interface.
        """
        from .request import TrainingRequest, train_request

        return train_request(self, TrainingRequest(
            model=model, train_dataset=train_dataset, args=args,
            tokenizer=tokenizer, data_config=data_config, eval_dataset=eval_dataset,
            adapter_config=adapter_config, revision=revision,
            resume_from_checkpoint=resume_from_checkpoint), stop_after=stop_after)

    def prepare(self, *, commands, run, binding, output):
        return prepare_native_program(commands=commands, run=run, binding=binding,
                                      output=output, source_root=self.source_root)

    def _fit_context(self, context, *, resume_from_checkpoint=False, stop_after=None,
                     fit_started_ns=None):
        from .request import train_context

        return train_context(context, resume_from_checkpoint=resume_from_checkpoint,
                             stop_after=stop_after, fit_started_ns=fit_started_ns)

    def compile(self, **request):
        from .compiler import compile_native_program

        return compile_native_program(**request)

    def prepare_kernel_factories(self):
        """Install the original geometry-driven numerical owner factories.

        This runs before graph construction in an isolated worker. The
        original owner itself decides which head geometries are applicable.
        """
        from . import source_profile

        if source_profile.owner.OrdinalMQAForwardPlan is not source_profile.OutputRowsOrdinalForward:
            source_profile.install()
        # Original655 selected this generic geometry-driven implementation in
        # its Source worker. Own that same selection here rather than asking a
        # checkpoint controller or user to install it.
        from .source_phased_profile import install
        install()
        # Original1855 owns the separate BF16-score attention contract;
        # mixed-score and ordinal factories above do not install this owner.
        from .numerical_owners.attention.native_bf16_whole_heads_1855 import (
            install as install_bf16_whole_heads,
        )
        install_bf16_whole_heads()
        # Original2565 owns the distinct frozen-score arithmetic. Its own
        # geometry-driven complete-output-row scheduler must be installed at
        # construction, just as the original ordinal and BF16 owners above.
        from .numerical_owners.attention.native_frozen_score_output_rows_2565 import (
            install as install_frozen_score_rows,
        )
        install_frozen_score_rows()

    prepare_source = prepare_kernel_factories

    def source_preparation_identity(self, config, geometry, *, source_norm_kind=None, source_descriptor=None,
                                    symbolic=False):
        """Seal the original numerical implementations applicable to this request."""
        import hashlib
        import tt_finetune
        from . import original_frozen_loss
        from .numerical_owners import attention

        owner_directory = Path(attention.__file__).resolve().parent
        package = Path(tt_finetune.__file__).resolve().parent
        paths = [owner_directory / 'native_frozen_score_output_rows_2565.py',
                 owner_directory / 'native_frozen_score_output_builder_2566.py']
        paths.extend(package / 'kernels' / name for name in (
            'tt_lang_two_axis_frozen_score.py', 'tt_lang_two_axis_output_schedule.py',
            'tt_lang_two_axis_head_parallel_canonical.py'))
        canonical_rows = uses_original_canonical_bf16_output_rows(geometry, source_descriptor)
        if canonical_rows:
            paths.extend((owner_directory / "native_canonical_bf16_output_rows_2442.py",
                          owner_directory / "native_canonical_bf16_output_builder_2443.py",
                          package / "kernels" / "tt_lang_two_axis_bf16_score.py",
                          package / "kernels" / "tt_lang_two_axis_canonical_bf16.py",
                          package / "runtime" / "dense_two_axis_canonical_bf16_attention.py"))
        pressure = original_frozen_loss.loss_pressure(config, geometry, source_norm_kind=source_norm_kind,
                                                      source_descriptor=source_descriptor)
        if pressure is not None:
            paths.extend((Path(original_frozen_loss.__file__),
                          package / 'runtime' / 'dense_compiled_frozen_profile.py'))
        sources = [dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                   for path in paths]
        if pressure is not None:
            sources.extend(original_frozen_loss.owner_sources(symbolic=symbolic))
        contract = ("ORIGINAL_FROZEN_AND_CANONICAL_BF16_OUTPUT_ROWS_2565_2442_V1" if canonical_rows
                    else "ORIGINAL_FROZEN_SCORE_COMPLETE_OUTPUT_ROWS_2565_V1")
        return dict(contract=contract, sources=sources)

    def compile_source(self, source_entrypoint, /, *args, expected_native_options=None,
                       expected_original_prenorm_attention=None,
                       expected_source_kernel_selection=None, source_norm_kind=None, source_descriptor=None,
                       source_weight_map=None, source_policy=None, source_request=None,
                       source_frame_shapes=(), **kwargs):
        self.prepare_kernel_factories()
        import torch_xla
        from .compile_context import (
            PAGED_PROJECTION_SCALE_FIELD, PLAIN_BATCHED_PROJECTION_SCALE_FIELD, bound_options, fixed_lora_geometry,
            plain_batched_projection_scale, recorded_paged_projection_scale, source_compile_context,
        )
        from .original_frozen_loss import loss_pressure, original_frozen_loss_scope
        from .source_rng import input_decoder_clock, source_scope
        from .source_prenorm_profile import original_prenorm_attention_identity, original_prenorm_attention_scope
        from tt_finetune.runtime.promoted_fp32_nll import source_unit_loss_scope
        from tt_finetune.runtime.streamed_layer_backward import original_projection_scale_scope

        # Use the typed Source configuration directly, as in the original
        # ordinary Source preparation. The four bound options are unchanged.
        config = args[0] if args else kwargs.get('config')
        if config is None or type(getattr(config, 'enable_const_eval', None)) is not bool:
            raise ValueError('Source preparation requires its typed compiler configuration')
        rank = getattr(config, 'lora_r', None) if getattr(config, 'adapter_type', 'lora') == 'lora' else None
        geometry = fixed_lora_geometry(rank, source_frame_shapes)
        if expected_source_kernel_selection is not None:
            identity = self.source_preparation_identity(config, geometry, source_norm_kind=source_norm_kind,
                                                        source_descriptor=source_descriptor)
            if identity != expected_source_kernel_selection:
                raise ValueError('Source worker kernel selection differs from the sealed request')
        if uses_original_canonical_bf16_output_rows(geometry, source_descriptor):
            from .numerical_owners.attention.native_canonical_bf16_output_rows_2442 import (
                install as install_canonical_bf16_rows,
            )

            install_canonical_bf16_rows()
        pressure = loss_pressure(config, geometry, source_norm_kind=source_norm_kind,
                                 source_descriptor=source_descriptor)
        options, preserve_model_const_eval = source_compile_context(
            config.model_name, geometry, source_policy=source_policy, frozen_loss=pressure,
            source_descriptor=source_descriptor, source_weight_map=source_weight_map)
        if expected_native_options is not None and options != expected_native_options:
            raise ValueError('Source worker compiler options differ from the sealed request')
        paged_projection_scale = recorded_paged_projection_scale(
            config, source_descriptor, geometry, source_policy, source_request)
        if paged_projection_scale != (source_policy or {}).get(PAGED_PROJECTION_SCALE_FIELD):
            raise ValueError('Source worker paged projection scale differs from the sealed request')
        plain_scale = plain_batched_projection_scale(config, source_descriptor, geometry, source_policy, source_request)
        if plain_scale != (source_policy or {}).get(PLAIN_BATCHED_PROJECTION_SCALE_FIELD):
            raise ValueError('Source worker public-logit projection scale differs from the sealed request')
        projection_geometry = geometry if paged_projection_scale is not None or plain_scale is not None else None
        prenorm_attention = original_prenorm_attention_identity(config, geometry)
        if prenorm_attention != expected_original_prenorm_attention:
            raise ValueError('Source worker bounded attention differs from the sealed request')
        preparation_configuration = dict(enable_const_eval_before=config.enable_const_eval,
            memory_mode_before=getattr(config, 'memory_mode', None),
            owner='ORIGINAL_BF16_SOURCE_CONFIGURATION;ORIGINAL_PLANNER_COST_DECISIONS')
        if 'enable_const_eval' in options and not preserve_model_const_eval:
            config.enable_const_eval = options['enable_const_eval']
        if getattr(config, 'memory_mode', None) == 'auto':
            config.memory_mode = 'bf16'
        preparation_configuration.update(model_construction_const_eval=config.enable_const_eval,
            resolved_memory_mode=config.memory_mode,
            constant_evaluation_and_DRAM_reuse_owned_by_original_compiler_planner=True)
        dropout_clock = input_decoder_clock(config.model_name, geometry)
        sealed_rng = (source_request or {}).get('original_stochastic_source_context') or {}
        expected_clock = sealed_rng.get('input_decoder_contract_sha256')
        selected_clock = (dropout_clock['original_contract_sha256']
                          if dropout_clock['schedule'].get('regimes') else None)
        if source_request is not None and expected_clock != selected_clock:
            raise ValueError('Source worker dropout clock differs from the sealed request')
        calls = []
        with (bound_options(torch_xla, options, calls), source_scope(input_decoder=dropout_clock) as stochastic_context,
              original_prenorm_attention_scope(prenorm_attention),
              original_projection_scale_scope(projection_geometry, plain_batched=plain_scale is not None),
              original_frozen_loss_scope(config, geometry, source_norm_kind=source_norm_kind,
                                         source_descriptor=source_descriptor) as frozen_loss,
              source_unit_loss_scope(getattr(config, 'gradient_accumulation_steps', 1))):
            result = source_entrypoint(*args, **kwargs)
        if isinstance(result, dict):
            result['native_source_compile_context'] = dict(
                options=options, calls=calls,
                preparation_configuration=preparation_configuration,
                original_option_scope_154_reused=True,
                qualification_from_this_record_alone=False)
            if paged_projection_scale is not None:
                result['native_source_compile_context'][PAGED_PROJECTION_SCALE_FIELD] = paged_projection_scale
            if plain_scale is not None:
                result['native_source_compile_context'][PLAIN_BATCHED_PROJECTION_SCALE_FIELD] = plain_scale
            result['native_source_stochastic_context'] = stochastic_context
            if frozen_loss is not None:
                result['native_source_original_frozen_loss'] = frozen_loss
            if prenorm_attention is not None:
                result['native_original_prenorm_attention'] = prenorm_attention
        return result

    def lower_capture(self, capture, **request):
        from .assembly import lower_capture

        return lower_capture(capture, **request)

    def prepare_training(self, model, args, data_config, **data):
        """Resolve the ordinary request through the shared compiler/cache."""
        from .training import find_binding

        return find_binding(model, args, data_config, **data)

    def train(self, backend, **request):
        """Use the same input, launch, checkpoint and execution lifecycle."""
        from .training import train_from_backend

        return train_from_backend(backend, **request)

    def execute(self, **prepared):
        from .runtime import run_prepared_native_program

        return run_prepared_native_program(**prepared)

    def execute_request(self, request_path):
        """Run a prepared request inside its existing inherited worker lease."""
        from .worker import run

        return run(request_path)

    def plan(self, program, phase_partitions, **resources):
        from .planning import plan_device_schedule

        return plan_device_schedule(program, phase_partitions, **resources)

    def run_development(self, context, **request):
        from .execution import run_development

        return run_development(context, **request)
