"""Cold compiler frontend, using the unchanged source numerical executor.

This process performs compilation capture, never public training or an
independent Original-TT qualification. Its input batches are prepared by the
same public data owner. Explicit first-gradient diagnostics optionally add
a source-owned completion and bounded copy/probe reads; default capture does not.
"""
from __future__ import annotations


import ctypes
import functools
import json
import os
from pathlib import Path
import sys


def run(request_path):
    request = json.loads(Path(request_path).read_text())
    job = Path(request["job"])
    if request.get('experimental_source_compiler_statistics_ownership') is not None:
        from ._runtime_bootstrap import activate_bundled_runtime
        activate_bundled_runtime()
    from .runtime.native_qualified_sdk_repairs import descriptor_for_container,verify_worker_environment
    verify_worker_environment(request)
    repair=descriptor_for_container(request) or request.get('experimental_sdk_descriptor_repair')
    if repair is None and os.environ.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR'):
        raise ValueError('Undeclared SDK descriptor repair cannot alter old Source bytes')
    if repair is not None:
        from .runtime.native_sdk_descriptor_repair import requested_identity,verify_binding
        if requested_identity()!=repair:raise ValueError('Source SDK repair differs from exact captured request')
        verify_binding(repair,require_calls=False)
    from .text_data.core import atomic_file
    def publish(name,value,**options):
        with atomic_file(job/name,overwrite=False)as stream:
            json.dump(value,stream,indent=2,**options);stream.write('\n')
    from .runtime.native_runtime_artifact import require_inherited_native_lease
    from .runtime.native_input_tape import digest
    inherited_lease = require_inherited_native_lease(request["lease_descriptors"], request["lease_paths"])
    from .runtime.dense_lora_input_dropout import dropout_state_controller
    if list(request["lease_paths"]) != request["expected_lease_paths"]:
        raise ValueError("Cold compiler physical lane differs from its ownership")
    for path, expected in request["inputs"].items():
        if digest(path) != expected:
            raise ValueError("Cold Native compiler input changed: " + path)
    helper = request["capture_helper"]
    if digest(helper["path"]) != helper["sha256"]:
        raise ValueError("Native compiler capture binary changed")
    observer = ctypes.CDLL(helper["path"], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    # The observer is now loaded in this process. Preserve that live handle
    # and all qualified SDK-repair preloads, but do not load the observer and
    # its linked SDK afresh in every compiler/linker child. This is the same
    # parent-only observer lifetime used by the original development launcher.
    import re
    capture_path=Path(helper['path']).resolve(strict=True)
    inherited=os.environ.get('LD_PRELOAD','')
    entries=[entry for entry in re.split(r'[:\s]+',inherited)if entry]
    kept=[entry for entry in entries if Path(entry).resolve()!=capture_path]
    if len(kept)!=len(entries):
        if kept:os.environ['LD_PRELOAD']=':'.join(kept)
        else:os.environ.pop('LD_PRELOAD',None)
        publish('SOURCE_CAPTURE_CHILD_ENVIRONMENT.json',dict(
            capture_helper=helper,observer_retained_in_parent=True,
            parent_observer_handle_nonzero=bool(observer._handle),
            compiler_children_inherit_capture_observer=False,
            other_preloads_preserved=kept,
            numerical_compiler_options_and_SDK_repairs_unchanged=True))
    if request.get("numerical_reference_only", False):
        reference = observer.tt_modular_lineage_require_numerical_reference_only
        reference.argtypes = []
        reference.restype = ctypes.c_int
        if reference():
            raise RuntimeError("The Source observer could not select numerical-reference-only recording")
    exports = job / "binaries"
    exports.mkdir()
    observer.tt_modular_lineage_set_export_directory.argtypes = [ctypes.c_char_p]
    observer.tt_modular_lineage_set_export_directory.restype = ctypes.c_int
    observer.tt_modular_lineage_enable.argtypes = [ctypes.c_int]
    observer.tt_modular_lineage_mark.argtypes = [ctypes.c_char_p]
    observer.tt_modular_lineage_report.restype = ctypes.c_char_p
    if observer.tt_modular_lineage_set_export_directory(os.fsencode(exports)):
        raise RuntimeError("Native compiler capture directory refused")
    observer.tt_modular_lineage_enable(1)

    def mark(label):
        observer.tt_modular_lineage_mark(label.encode())

    mark("capture_begin_before_python_runtime_imports")
    compiler_statistics_activation=None
    compiler_ownership=request.get('experimental_source_compiler_statistics_ownership')
    if compiler_ownership is not None:
        from .runtime.dense_compiler_statistics_bootstrap import (
            activate_source_compiler_statistics,source_compiler_statistics_cache_identity)
        if request.get('compiler_statistics_cache_identity')!=source_compiler_statistics_cache_identity(compiler_ownership):
            raise ValueError('Source compiler statistics cache identity changed')
        compiler_statistics_activation=activate_source_compiler_statistics(
            compiler_ownership,runtime_libraries=request['runtime_libraries'])
    else:
        from .runtime.native_source_bootstrap import register_qualified_source_plugin
        publish('SOURCE_PLUGIN_BOOTSTRAP.json', register_qualified_source_plugin(request))
    import torch
    import yaml
    from .worker import run as source_run  # Activates the packaged SDK first.
    from . import worker as source_worker
    original_scheduler_values = source_worker._scheduler_values
    original_evaluate_batches = source_worker.evaluate_batches
    from blacksmith.datasets.torch import dataset_utils
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig
    from blacksmith.tools.device_manager import DeviceManager
    from .runtime.resident_training_ops import ResidentTrainingOps
    from .runtime.physical_memory_policy import allocator_driven_training_scope

    frames = torch.load(request["batches"], map_location="cpu", weights_only=True)
    evaluation_events=request.get('source_evaluation_events')is not None
    if evaluation_events and request.get('terminal_evaluation')is not None:
        raise ValueError('Source evaluation request declares two incompatible schemas')
    evaluation=request.get('source_evaluation_events')if evaluation_events else request.get('terminal_evaluation')
    eval_frames = []
    eval_indices = []
    if evaluation is not None:
        if digest(evaluation['path']) != evaluation['sha256']:
            raise ValueError('Held-out Source frames changed')
        eval_frames = torch.load(evaluation['path'], map_location='cpu', weights_only=True)
        from .training_control import supervised_token_count
        eval_indices = [i for i, frame in enumerate(eval_frames) if supervised_token_count(frame)]
        boundary='source_policy_events'if evaluation_events else'after_final_committed_update'
        if not eval_indices or evaluation['boundary'] != boundary:
            raise ValueError('Source evaluation requires real supervised terminal frames')
    evaluation_state = {}
    evaluation_counts = dict(prepare=0, forward=0, readback=0)
    evaluation_result = {}
    evaluation_captures=[]
    evaluation_active=False
    evaluation_prefix='terminal_eval'
    from .runtime.native_update_windows import UpdateWindow, validate_windows, window_document
    window_identity = request.get('update_windows')
    if window_identity is not None:
        if digest(window_identity['path']) != window_identity['sha256']:
            raise ValueError('Source optimizer-update window identity changed')
        window_data = json.loads(Path(window_identity['path']).read_text())
    else:
        # Preserve literal historical G1 captures, without inferring a G>1 ABI.
        window_data = window_document([UpdateWindow(i+1, 0, (i,)) for i in range(len(frames))],
            accumulation=1, frame_count=len(frames))
    windows = validate_windows(window_data, frame_count=len(frames), steps=request['steps'])
    frame_windows = [(window, micro) for window in windows for micro in range(window.divisor)]
    ordinal_frames=[]
    module_bucket_lifetime_rows=[]
    optimizer_input_document={}
    optimizer_schedule={}
    epoch_frames = {}
    for window in windows:
        epoch_frames.setdefault(window.epoch, []).extend(window.frame_indices)
    from .runtime.native_prepared_worker_data import bind_prepared_worker_data
    original_dataset = dataset_utils.get_dataset
    dataset_utils.get_dataset = bind_prepared_worker_data(
        original_dataset, frames=frames, epoch_frames=epoch_frames, windows=windows,
        window_data=window_data, data_plan=request['data_plan'], eval_frames=eval_frames,
        evaluation=evaluation)
    prepare = ResidentTrainingOps._prepare_batch_with_initial_hidden
    optimizer = ResidentTrainingOps.optimizer_step
    loss_value = ResidentTrainingOps.loss_value
    initial_step=request.get("initial_optimizer_step",0)
    counts = dict(prepare=0, optimizer=0, loss=0)
    captured_layout = {}
    frozen_parameter_owner = None
    original_device_init = DeviceManager.__init__
    from .runtime import dense_input_edges
    observe_input=dense_input_edges.observe_dense_input_edges
    dynamic_positions='dynamic_position_ids_v1' in request.get('input_requirements',())
    if dynamic_positions:
        @functools.wraps(observe_input)
        def position_input(*args,**kwargs):
            return observe_input(*args,**{**kwargs,'dynamic_positions':True})
        dense_input_edges.observe_dense_input_edges=position_input

    from .integration import streamed_public
    from .runtime.native_source_policy import (
        bounded_loss_reference_backend, expected_streamed_contract, select_original_bounded_loss,
        verify_streamed_source_execution,
    )
    from .runtime.public_bf16_nll_storage import POLICY_ENV
    from .runtime.public_training_memory_policy import bind_streamed_source_loss
    original_streamed_candidate=streamed_public.plan_streamed_public_candidate
    policy=request.get('source_numerical_policy',{})
    source_loss_pressure = request.get("source_loss_host_pressure")
    padded_loss_geometry = policy.get('original_single_batch_padded_loss_geometry')
    selected_streamed={}
    numerical_key='TT_FINETUNE_STREAMED_NUMERICAL_FAMILY'
    previous_numerical_family=os.environ.get(numerical_key)
    previous_loss_policy = os.environ.get(POLICY_ENV)
    if policy.get('streamed_family')=='original_tt':
        os.environ[numerical_key]='original_tt'
        @functools.wraps(original_streamed_candidate)
        def source_streamed_candidate(model, config, *, declines=None):
            candidate = original_streamed_candidate(model, config, declines=declines)
            if candidate is not None:
                plan = candidate[0].plan
                requested = str(getattr(config, 'tt_attention_backend', 'auto'))
                single_batch_loss = policy.get('original_single_batch_loss_candidate')
                loss_candidate = policy.get('original_batched_loss_candidate') if single_batch_loss is None else single_batch_loss
                original_safe = (loss_candidate is not None
                    and policy.get('original_safe_reference_for_bounded_loss') is True
                    and previous_loss_policy in (None, '', loss_candidate['policy']))
                effective = bounded_loss_reference_backend(plan, requested,
                                                            prefer_original_safe=original_safe)
                contract = expected_streamed_contract(plan, requested_backend=effective)
                loss_policy = select_original_bounded_loss(
                    loss_candidate, plan, contract, source_host_pressure=source_loss_pressure is not None,
                    padded_loss_geometry=padded_loss_geometry,
                )
                if effective != requested:
                    config.tt_attention_backend = effective
                    selected_streamed['original_reference_attention_backend'] = effective
                # Existing loader/factory gates run BEFORE any generic whole
                # model upload and verify the same actual selected owner.
                config._tt_require_streamed_memory_contract=True
                config._tt_expected_streamed_numerical_contract=contract
                selected_streamed.update(contract=contract)
                if (loss_policy is not None
                        and (single_batch_loss is not None or previous_loss_policy in (None, '', loss_policy))):
                    bind_streamed_source_loss(loss_policy)
                    selected_streamed['bounded_public_loss'] = loss_policy
                batched = policy.get('original_batched_loss_candidate')
                if (config.adapter_type == 'lora' and batched is not None
                        and selected_streamed.get('bounded_public_loss') != batched['policy']):
                    raise ValueError('Original batched Source compiler options require their bound loss owner')
            if source_loss_pressure is not None or padded_loss_geometry is not None:
                expected = policy['original_single_batch_loss_candidate']['policy']
                if selected_streamed.get('bounded_public_loss') != expected:
                    raise ValueError("Original Source loss planning requires its bound single-batch owner")
            return candidate
        streamed_public.plan_streamed_public_candidate=source_streamed_candidate
    builders=[]
    geometry_variants='physical_geometry_variants_v1'in request.get('input_requirements',())
    if dynamic_positions or geometry_variants:
        from .runtime import streamed_executor,dense_executor
        from .runtime.native_rotary_inputs import install_dynamic_rotary
        for module,name in ((streamed_executor,'build_streamed_executor'),(dense_executor,'build_dense_executor')):
            original=getattr(module,name)
            @functools.wraps(original)
            def build_with_positions(*args,_original=original,**kwargs):
                executor=_original(*args,**kwargs)
                if dynamic_positions and not getattr(executor.edges,'supports_dynamic_position_ids',False):
                    install_dynamic_rotary(executor,args[0]if args else kwargs['model'],
                        decoder_path=kwargs['decoder_path'],positions=frames[0]['position_ids'],
                        position_frames=[frame['position_ids']for frame in frames+eval_frames])
                if geometry_variants:
                    geometries={tuple(frame['input_ids'].shape)for frame in frames+eval_frames}
                    engine=executor.engine
                    select_geometry=getattr(engine,'select_geometry',None)
                    select=getattr(engine,'select_sequence_bucket',None)
                    initial=tuple(map(int,frames[0]['input_ids'].shape))
                    host=getattr(executor.edges,'host',None)
                    for batch,sequence in sorted(geometries):
                        if host is not None:host.plan_for(sequence,batch_size=batch)
                        prepare_edge=getattr(executor.edges,'prepare_geometry',None)
                        if prepare_edge is not None:prepare_edge(batch,sequence,materialize_frozen=True)
                        if select_geometry is not None:select_geometry(batch,sequence)
                        elif select is not None and batch==executor.plan.batch_size:select(sequence)
                        else:raise ValueError('Source engine needs its selected physical geometry owner')
                    if select_geometry is not None:select_geometry(*initial)
                    else:select(initial[1])
                return executor
            builders.append((module,name,original));setattr(module,name,build_with_positions)

    def verified_device_init(self, *args, **kwargs):
        original_device_init(self, *args, **kwargs)
        devices = set()
        for fd in Path("/proc/self/fd").iterdir():
            try:
                value = str(fd.resolve(strict=True))
            except FileNotFoundError:
                continue
            if value.startswith("/dev/tenstorrent/"):
                devices.add(value)
        if devices != {request["device"]}:
            raise RuntimeError("Cold compiler opened a different physical Blackhole: " + repr(devices))
        mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                  if len(line.split()) >= 6 and line.split()[-1].startswith("/")}
        libraries = {}
        for name, identity in request["runtime_libraries"].items():
            matches = {path for path in mapped if Path(path).name == name}
            if matches != {str(Path(identity["path"]).resolve())}:
                raise RuntimeError("Cold compiler loaded a different runtime library: " + name)
            if digest(identity["path"]) != identity["sha256"]:
                raise RuntimeError("Cold compiler runtime library changed: " + name)
            libraries[name] = identity
        (job / "LOADED_RUNTIME.json").write_text(json.dumps(dict(
            physical_devices=sorted(devices), libraries=libraries,
            inherited_lease_paths=request["lease_paths"]), indent=2) + "\n")

    DeviceManager.__init__ = verified_device_init

    @functools.wraps(prepare)
    def prepared(self, batch, *args, **kwargs):
        nonlocal frozen_parameter_owner
        if kwargs.get('training', True) is False:
            u=counts['optimizer'];micros=sum(window.divisor for window in windows[:u])
            if (evaluation is None or not evaluation_active
                    or (not evaluation_events and u!=request['steps'])
                    or counts != dict(prepare=micros, optimizer=u, loss=micros)
                    or evaluation_counts['prepare'] >= len(eval_indices)):
                raise ValueError('Source evaluation must follow all declared committed training')
            index = eval_indices[evaluation_counts['prepare']]
            expected = eval_frames[index]
            if set(batch) != set(expected) or any(not torch.equal(batch[name], expected[name]) for name in expected):
                raise ValueError('Source evaluation differs from its actual held-out frame')
            mark(f'{evaluation_prefix}_batch{index}_input_prepare_begin')
            result = prepare(self, batch, *args, **kwargs)
            mark(f'{evaluation_prefix}_batch{index}_input_prepare_return')
            evaluation_counts['prepare'] += 1
            return result
        if counts['prepare'] >= len(frame_windows):
            raise ValueError('Source prepared an undeclared extra microbatch')
        window, micro = frame_windows[counts['prepare']]
        counts["prepare"] += 1
        step = window.update
        if self.optimizer_steps != initial_step+step - 1 or counts['optimizer'] != step - 1:
            raise ValueError("Cold source preparation is not evolving training")
        expected = frames[window.frame_indices[micro]]
        if set(batch) != set(expected) or any(not torch.equal(batch[name], expected[name]) for name in expected):
            raise ValueError('Source microbatch does not match its declared ordered input frame')
        if step == 1 and micro == 0:
            from .runtime.native_frozen_parameters import SourceFrozenParameters
            storage_policy=getattr(self.executor.model,'_tt_source_frozen_storage_plan',None)
            frozen_parameter_owner=SourceFrozenParameters(self.executor.model,storage_policy=storage_policy)
            from .runtime.native_module_inputs import source_document
            actual_module_input=source_document(self.executor)
            if actual_module_input is not None:
                publish('EVOLVING_INPUT.json',actual_module_input)
            else:
                # This is the already-loaded source lookup table, before any
                # update. Preserve its literal BF16 producer; never save decoder
                # activations or instantiate another full HOST model.
                embedding = self.executor.model.get_input_embeddings()
                weight = embedding.weight.detach()
                if weight.device.type != "cpu" or weight.dtype != torch.bfloat16:
                    raise ValueError("Source lookup needs its explicitly typed HOST producer")
                matrix = weight.contiguous()
                lookup = job / "LOOKUP_BF16.bin"
                with lookup.open("xb") as stream:
                    stream.write(matrix.view(torch.uint8).numpy().tobytes())
                    stream.flush();os.fsync(stream.fileno())
                publish('LOOKUP.json',dict(
                    matrix=dict(path=str(lookup), sha256=digest(lookup)),
                    shape=list(matrix.shape), dtype="BF16",
                    captured_before_first_update=True,
                    source_pretrained_HOST_table=True,
                    decoder_activation_or_device_readback=False))
            fixed = []
            position_bindings=[]
            from .runtime.native_frozen_inputs import observed_input_plans,fixed_lookup_record
            # Full module prefixes retain their real gather/position operations
            # and source Parameters on DEVICE. Do not export stale HOST rows as
            # an invented replacement input for those changing callables.
            input_plans=()if actual_module_input is not None else observed_input_plans(self.executor)
            for plan in input_plans:
                sequence=plan.sequence_length
                position_slots=dict(getattr(plan,'position_lookups',()))
                for index,(name, table, indices) in enumerate(plan.lookups):
                    if index in position_slots:
                        from .runtime.native_position_inputs import export_position_binding
                        position_bindings.append(export_position_binding(plan,index,job=job,shared=geometry_variants))
                        continue
                    if indices is None:
                        continue
                    fixed.append(fixed_lookup_record(plan,index))
            publish('FIXED_INPUTS.json',fixed)
            if dynamic_positions:
                if position_bindings:
                    publish('POSITION_INPUTS.json',dict(schema=('native-frozen-position-inputs-v2'if geometry_variants else'native-frozen-position-inputs-v1'),
                        bindings=position_bindings))
                else:
                    actual=getattr(self.executor.engine,'native_dynamic_rotary_contract',None)
                    if actual is not None:publish('DYNAMIC_ROTARY_INPUT.json',actual)
                    elif actual_module_input is None or actual_module_input.get('runtime_position_port')!='position_ids':
                        raise ValueError('Dynamic positions lack an actual observed input consumer')
        if micro == 0:
            mark(f"step{step}_input_prepare_begin")
        mark(f"step{step}_micro{micro}_input_prepare_begin")
        previous_marker=getattr(self,'_native_optimizer_input_mark',None)
        self._native_optimizer_input_mark=lambda role,edge:mark(f'step{step}_{role}_{edge}')
        try:result = prepare(self, batch, *args, **kwargs)
        finally:self._native_optimizer_input_mark=previous_marker
        if getattr(self,'_uses_optimizer_data_inputs',False):
            from .runtime.native_optimizer_inputs import CONTRACT
            if micro==0:
                receipt=self._optimizer_input_receipts[-1]
                if receipt['previous_optimizer_step']!=initial_step+step-1:
                    raise ValueError('Source optimizer data belongs to a different absolute update')
                full=optimizer_schedule['learning_rates']
                if list(self.learning_rates)!=full[:len(self.learning_rates)]:
                    raise ValueError('Observed Source schedule differs from its sealed actual horizon')
                optimizer_input_document.update(contract=CONTRACT,learning_rates=full,
                    planned_optimizer_steps=request.get('planned_optimizer_steps',request['steps']),
                    evaluated_schedule_steps=len(full)-1,
                    hyperparameters=dict(beta1=self.beta1,beta2=self.beta2,epsilon=self.epsilon,weight_decay=self.weight_decay))
                optimizer_input_document.setdefault('updates',[]).append(dict(step=step,**receipt))
        from .runtime.native_ordinal_inputs import capture_ordinal_frame
        ordinal=capture_ordinal_frame(self.executor.engine,batch,update=step,micro=micro,
            expected_microstep=(request.get('resume_identity')or{}).get('initial_micro_step',0)+counts['prepare']-1)
        if ordinal is not None:ordinal_frames.append(ordinal)
        mark(f"step{step}_micro{micro}_input_prepare_return")
        if micro + 1 == window.divisor:
            mark(f"step{step}_input_prepare_return")
        return result

    numerical_python_owners={}
    numerical_python_owner_errors=[]
    @functools.wraps(optimizer)
    def updated(self, *args, **kwargs):
        step = self.optimizer_steps + 1-initial_step
        if (step > len(windows) or counts['optimizer'] != step-1
                or counts['prepare'] != windows[step-1].frame_indices[-1]+1):
            raise ValueError('Source optimizer does not follow a complete declared window')
        if not captured_layout:
            executor = self.executor
            from .runtime.native_source_state_lanes import source_state_layout
            captured_layout.update(source_state_layout(executor))
        if counts["optimizer"]==0:
            controller=dropout_state_controller(self.executor.engine)
            if controller is not None:captured_layout["optimizer_metadata"]["dense_dropout_state"]=controller.state_dict()
        if counts['optimizer']==0 and request.get('first_gradient_observation',False):
            from .runtime.native_first_gradient_audit import capture_first_gradient_owners
            capture_first_gradient_owners(self,request=request,window=windows[0],state_layout=captured_layout,
                mark=mark,publish=publish)
        mark(f"step{step}_optimizer_begin")
        result = optimizer(self, *args, **kwargs)
        counts["optimizer"] += 1
        mark(f"step{step}_optimizer_return_committed")
        # Metadata only; no tensor values, added completion or training work.
        from .runtime.native_owner_families import source_python_owner_descriptors,identity
        try:
            owners=source_python_owner_descriptors(self.executor,package_root=Path(__file__).parent,
                execution_context=dict(loss_divisor=self._loss_divisor,
                    declared_window_divisor=windows[step-1].divisor,
                    loss_contract='public_logits',input_requirements=list(request.get('input_requirements',()))))
            numerical_python_owners.setdefault(identity(owners),owners)
        except Exception as error:
            numerical_python_owner_errors.append(dict(update=step,type=type(error).__name__,detail=str(error)))
        # Metadata only, after existing completion-boundary root retirement.
        # No device read, Tensor arithmetic, added wait or per-update file IO.
        report_module=getattr(getattr(self.executor,'edges',None),'module_bucket_memory_report',None)
        if callable(report_module):
            module_bucket_lifetime_rows.append(dict(update=step,
                source_only_binding_metadata=report_module()))
        return result

    @functools.wraps(loss_value)
    def loss(self, *args, **kwargs):
        if counts['loss'] >= len(frame_windows):
            raise ValueError('Source read an undeclared microbatch loss')
        window, micro = frame_windows[counts['loss']]
        step = window.update
        if counts['optimizer'] != step:
            raise ValueError('Source loss read is not after its committed optimizer update')
        if micro == 0:
            mark(f"step{step}_loss_readback_begin")
        mark(f"step{step}_micro{micro}_loss_readback_begin")
        result = loss_value(self, *args, **kwargs)
        mark(f"step{step}_micro{micro}_loss_readback_end")
        counts['loss'] += 1
        if micro+1 == window.divisor:
            mark(f"step{step}_loss_readback_end")
        return result

    ResidentTrainingOps._prepare_batch_with_initial_hidden = prepared
    ResidentTrainingOps.optimizer_step = updated
    ResidentTrainingOps.loss_value = loss
    @functools.wraps(original_evaluate_batches)
    def evaluate(batches, **kwargs):
        nonlocal evaluation_state,evaluation_counts,evaluation_result,evaluation_active,evaluation_prefix
        if evaluation is None or evaluation_active or(evaluation_state and not evaluation_events):
            raise ValueError('Source evaluation requires exactly one declared terminal call')
        owner = kwargs['forward_loss'].__self__
        u=owner.optimizer_steps-initial_step
        if not 0<=u<=request['steps']:
            raise ValueError('Source evaluation has an undeclared optimizer clock')
        if evaluation_events:
            evaluation_state={};evaluation_counts=dict(prepare=0,forward=0,readback=0);evaluation_result={}
            evaluation_prefix=f'source_eval_event{len(evaluation_captures)}'
        def snapshot():
            controller = dropout_state_controller(owner.executor.engine)
            return dict(optimizer_step=owner.optimizer_steps,
                        micro_step=owner.completed_micro_steps,
                        optimizer_generation=getattr(owner, '_optimizer_input_generation', None),
                        counts=dict(counts),
                        dropout=(controller.state_dict() if controller is not None else None))
        evaluation_state['before'] = snapshot()
        forward = kwargs['forward_loss']
        readback = kwargs.get('loss_value', float)
        def eval_forward(batch):
            if evaluation_counts['forward'] >= len(eval_indices):
                raise ValueError('Source evaluated an undeclared held-out batch')
            index = eval_indices[evaluation_counts['forward']]
            mark(f'{evaluation_prefix}_batch{index}_forward_begin')
            value = forward(batch)
            mark(f'{evaluation_prefix}_batch{index}_forward_return')
            evaluation_counts['forward'] += 1
            return value
        def eval_readback(value):
            if evaluation_counts['readback'] >= evaluation_counts['forward']:
                raise ValueError('Evaluation scalar read precedes its actual forward')
            index = eval_indices[evaluation_counts['readback']]
            mark(f'{evaluation_prefix}_batch{index}_loss_readback_begin')
            result = readback(value)
            mark(f'{evaluation_prefix}_batch{index}_loss_readback_return')
            evaluation_counts['readback'] += 1
            return result
        evaluation_active=True
        mark(evaluation_prefix+'_begin')
        try:
            result = original_evaluate_batches(batches, **{**kwargs,
                'forward_loss': eval_forward, 'loss_value': eval_readback})
            mark(evaluation_prefix+'_end')
        finally:evaluation_active=False
        evaluation_state['after'] = snapshot()
        if evaluation_state['before'] != evaluation_state['after']:
            raise ValueError('Source evaluation changed training clocks or stochastic state')
        if any(count != len(eval_indices) for count in evaluation_counts.values()):
            raise ValueError('Source did not consume every declared supervised held-out frame')
        from dataclasses import asdict
        evaluation_result.update(asdict(result))
        if evaluation_events:
            evaluation_captures.append(dict(after_local_updates=u,state=evaluation_state,result=evaluation_result))
        return result
    source_worker.evaluate_batches = evaluate
    def probe_scheduler_values(config, horizon):
        if horizon != request.get('planned_optimizer_steps', request['steps']):
            raise ValueError('Source scheduler horizon differs from the actual training request')
        # The numerical source evaluates only a bounded prefix. Seal the full
        # actual training horizon separately, including any discarded tail.
        full,warmup=original_scheduler_values(config,horizon,
            evaluation_count=max(horizon,initial_step+request['steps']))
        optimizer_schedule.update(learning_rates=full)
        config._tt_native_optimizer_schedule_changes=(len(set(full))>1 or any(value==0 for value in full))
        return full[:initial_step+request['steps']+1],warmup
    source_worker._scheduler_values = probe_scheduler_values
    try:
        config_path = Path(request["config"])
        raw = yaml.safe_load(config_path.read_text())
        config = TrainingConfig(**raw)
        if "collation_padding_multiple" in request:
            config._tt_native_sequence_padding_multiple = request["collation_padding_multiple"]
        source_norm_kind = None
        descriptor = None
        source_weight_map = None
        topology = config_path.with_name("preflight_adapter.json")
        if str(topology) in request["inputs"]:
            report_document = json.loads(topology.read_text())
            descriptor = report_document.get("architecture_descriptor") or {}
            source_weight_map = report_document.get("canonical_weight_map")
            source_norm_kind = descriptor.get("norm_kind")
        if "source_frozen_base_placement_reserve_bytes" in request:
            config._tt_native_frozen_base_placement_reserve_bytes = request[
                "source_frozen_base_placement_reserve_bytes"]
        if "source_frozen_packed_placement_reserve_bytes" in request:
            config._tt_native_frozen_packed_placement_reserve_bytes = request[
                "source_frozen_packed_placement_reserve_bytes"]
        from .api_config import public_base_dtype, public_memory_mode
        public_base_dtype(config.dtype)
        public_memory_mode(getattr(config, 'memory_mode', 'auto'))
        if (request.get('experimental_frozen_storage_candidate') is not None
                or request.get('experimental_fp32_source_candidate') is not None
                or getattr(config, 'weight_dtype_overrides', None) is not None):
            raise ValueError('This version trains BF16 base models with BF16 frozen weights only')
        if evaluation_events and evaluation['policy']['strategy']=='epoch':
            from .runtime.native_epoch_boundaries import require
            epoch_ends=require(window_data.get('epoch_boundaries'),steps=request['steps'])
            config._tt_native_source_epoch_boundaries={initial_step+index:complete
                for index,complete in enumerate(epoch_ends,1)}
        config._tt_native_dynamic_optimizer_candidate=True
        config._tt_native_trainable_module_candidate=True
        config._tt_native_trainable_projection_bias_candidate=(config.lora_bias=='lora_only')
        config._tt_native_projection_expression_candidate=bool(config.lora_use_dora or config.adapter_type=='ia3')
        from blacksmith.models.torch.huggingface.hf_models import _source_capture_lora_input_dropout_candidate
        config._tt_native_lora_input_dropout_candidate=_source_capture_lora_input_dropout_candidate(config)
        if window_data['gradient_accumulation_steps'] > 1:
            config._tt_native_accumulation_candidate = True
        if int(config.gradient_accumulation_steps) != window_data['gradient_accumulation_steps']:
            raise ValueError('Source training and prepared accumulation policy differ')
        if initial_step:
            config._tt_native_resume_data_prepositioned=dict(epoch=windows[0].epoch)
        mark("public_worker_call_begin")
        from contextlib import nullcontext
        if compiler_statistics_activation is None:
            compiler_scope=nullcontext()
        else:
            from .runtime.dense_compiler_statistics_ownership import source_compiler_statistics_scope
            compiler_scope=source_compiler_statistics_scope(compiler_statistics_activation.capability,preserve_owned_bf16=bool(request.get('source_qualified_sdk_repairs')))
        from .runtime.native_used_owner_census import collect_source_custom_calls
        from .runtime.native_source_policy import (
            SOURCE_REPLAY_CONTRACT_FIELD, original_source_loss_candidate, padded_single_batch_loss_geometry,
            source_dense_unscaled_batch_scope, source_replay_abi,
        )
        source_frame_shapes = [tuple(frame['input_ids'].shape) for frame in frames]
        replay_abi = (source_replay_abi(source_frame_shapes, descriptor)
                      if source_loss_pressure is None and padded_loss_geometry is None else None)
        if replay_abi != policy.get(SOURCE_REPLAY_CONTRACT_FIELD):
            raise ValueError("Source replay ABI differs from its sealed request")
        loss_candidate = (policy.get('original_single_batch_loss_candidate')
                          or policy.get('original_batched_loss_candidate'))
        if padded_loss_geometry is not None and (
                source_loss_pressure is not None or loss_candidate is None
                or padded_single_batch_loss_geometry(source_frame_shapes, config, request,
                    pad_to_multiple_of=request.get("collation_padding_multiple", 1)) != padded_loss_geometry):
            raise ValueError("Source padded single-batch loss geometry differs from its sealed request")
        if loss_candidate is not None and ('complete_plan_estimate' in loss_candidate or padded_loss_geometry is not None):
            model_config = json.loads((Path(config.model_name) / 'config.json').read_text())
            selected_loss = original_source_loss_candidate(
                source_frame_shapes, model_config.get('vocab_size'), model_config.get('hidden_size'), config,
                source_host_pressure=source_loss_pressure is not None, padded_loss_geometry=padded_loss_geometry,
                numerical_reference_only=request.get("numerical_reference_only", False),
            )
            if selected_loss != loss_candidate:
                raise ValueError('Source complete-plan loss selection differs from its sealed request')
        dense_batch_scope = source_dense_unscaled_batch_scope(policy, source_frame_shapes)
        from .runtime.native_clip_l1_capacity import grouped_clip_l1_scope
        from .runtime.streamed_compiled_replay import retained_replay_source_scope

        from .runtime.native_source_policy import leased_source_allocator_observation
        from .runtime.physical_memory_policy import PARALLEL_AFFINE_STORAGE, bind_allocator_observation

        allocator_observation = leased_source_allocator_observation(request, lease=inherited_lease,
            descriptor=descriptor, physical_shapes=source_frame_shapes)
        clip_scope = grouped_clip_l1_scope(policy.get("grouped_clip_l1_budget_bytes"))
        replay_scope = retained_replay_source_scope() if replay_abi is not None else nullcontext()
        with (collect_source_custom_calls() as used_source_custom_calls,
              allocator_driven_training_scope(), compiler_scope, replay_scope,
              dense_batch_scope as dense_batch_policy_receipt, clip_scope):
            if allocator_observation is not None:
                bind_allocator_observation(allocator_observation, planning_domain=PARALLEL_AFFINE_STORAGE)
            from native_engine.compile_context import fixed_lora_geometry, original_fused_source_worker_options
            from .runtime.native_execution_policy import source_worker_options
            from native_engine import NativeEngine
            rank = config.lora_r if config.adapter_type == 'lora' else None
            geometry = fixed_lora_geometry(rank, source_frame_shapes)
            fused_options = original_fused_source_worker_options(config, geometry)
            if fused_options != request.get('native_original_fused_source_worker_options'):
                raise ValueError('Source optimizer preparation differs from the sealed request')
            result = NativeEngine().compile_source(source_run, config, stop_after=initial_step+request['steps'],
                expected_native_options=request.get('native_compile_options'),
                expected_original_prenorm_attention=request.get('native_original_prenorm_attention'),
                expected_source_kernel_selection=request['original_source_kernel_selection'],
                source_norm_kind=source_norm_kind, source_descriptor=descriptor, source_weight_map=source_weight_map,
                source_policy=policy, source_request=request,
                source_frame_shapes=source_frame_shapes,
                **(fused_options if fused_options is not None else source_worker_options(config)),
                loss_read_interval=1, audit_training_state=False,
                xla_cache=Path(request["xla_cache"]))
        mark("public_worker_return_after_final_save")

        # Preserve preparation metadata even if a new SDK descriptor needs a
        # reader extension; that must not force another numerical Source run.
        from .runtime.native_owner_families import pin
        publish('SOURCE_USED_CUSTOM_CALLS.json',dict(schema='ACTUAL_SOURCE_CUSTOM_CALLS_V1',
            calls=list(used_source_custom_calls.values()),constructors=used_source_custom_calls.constructors,
            metadata_errors=used_source_custom_calls.metadata_errors+numerical_python_owner_errors,
            python_owner_selections=list(numerical_python_owners.values())))
        from .native_compiler_metadata import extract
        from .runtime.native_used_owner_census import recover_used_owner_census
        original_lineage=json.loads(observer.tt_modular_lineage_report().decode())
        owner_document=dict(schema='ACTUAL_USED_SOURCE_OWNER_DESCRIPTORS_V2',
            actual_custom_calls=pin(job/'SOURCE_USED_CUSTOM_CALLS.json'),
            python_owner_selections=list(numerical_python_owners.values()),source_numerical_execution_repeated=False)
        try:
            if used_source_custom_calls.metadata_errors or numerical_python_owner_errors:
                raise ValueError('Actual Source owner metadata observer incomplete; preserved SOURCE_USED_CUSTOM_CALLS.json')
            source_images=[dict(binary_id=row['binary_id'],**pin(exports/row['filename']))
                for row in original_lineage['immutable_binaries']]
            metadata_request=dict(helper=request['metadata_helper'],images=source_images,output=str(job/'OWNER_METADATA'))
            publish('OWNER_METADATA_REQUEST.json',metadata_request)
            extract(job/'OWNER_METADATA_REQUEST.json')
            metadata_index=json.loads((job/'OWNER_METADATA/index.json').read_text())
            modules=[dict(image=image,metadata=metadata_index[image['sha256']])for image in source_images]
            from tt_torch import tt_lang
            owner_document['complete_used_GenericOp_census']=recover_used_owner_census(
                list(used_source_custom_calls.values()),modules,sdk=tt_lang,
                package_root=Path(__file__).parent,directory=job/'USED_OWNER_ARTIFACTS',
                constructors=used_source_custom_calls.constructors)
            owner_document['status']='COMPLETE_USED_GENERIC_OWNER_CENSUS'
        except Exception as error:
            # This is an explicit admission blocker, not a numerical fallback.
            # The original Source result/checkpoint remains separately usable.
            owner_document.update(status='NATIVE_OWNER_DESCRIPTOR_PENDING',
                metadata_error=dict(type=type(error).__name__,detail=str(error)))
        after_lineage=json.loads(observer.tt_modular_lineage_report().decode())
        if after_lineage['events']!=original_lineage['events']or after_lineage['immutable_binaries']!=original_lineage['immutable_binaries']:
            raise ValueError('Metadata-only owner recovery unexpectedly changed recorded numerical execution')
        owner_document['actual_source_events_and_images_unchanged']=True
        publish('SOURCE_OWNER_DESCRIPTORS.json',owner_document)
        if selected_streamed:
            verify_streamed_source_execution(result,selected_streamed['contract'])
            loss_policy = selected_streamed.get('bounded_public_loss')
            if loss_policy is not None:
                audit = result['execution']['resident']['packing_audit']
                identity = audit['dense_public_bf16_nll_storage_identity']
                if identity['contract'] != loss_policy:
                    raise ValueError('Source did not install the selected original batched loss owner')
        publish('SOURCE_NUMERICAL_POLICY.json',dict(
            requested=policy,selected_streamed=selected_streamed,
            dense_batch_policy_configuration=dense_batch_policy_receipt,
            whole_model_Source_is_not_independent_OriginalTT_qualification=True))
        if counts != dict(prepare=len(frames), optimizer=request["steps"], loss=len(frames)):
            raise ValueError("Source compiler capture did not perform all genuine updates")
        if module_bucket_lifetime_rows:
            if len(module_bucket_lifetime_rows)!=request['steps']:
                raise ValueError('Module binding observation omitted an actual Source update')
            publish('MODULE_BUCKET_BINDING_LIFETIME.json',dict(
                schema='SOURCE_COMPLETED_MODULE_BUCKET_BINDINGS_METADATA_V1',
                rows=module_bucket_lifetime_rows,
                scope='SOURCE_PREPARATION_ONLY_AFTER_EXISTING_COMPLETED_GRADIENT_AND_OPTIMIZER_CALLS',
                Native_runtime_or_actual_physical_peak_acceptance=False,
                additional_device_synchronizations=0))
        if ordinal_frames:
            if len(ordinal_frames)!=len(frames):raise ValueError('Native source changed stochastic ownership between microbatches')
            publish('ORDINAL_INPUTS.json',dict(
                schema='NATIVE_OBSERVED_ORDINAL_INPUTS_V1',frames=ordinal_frames,
                device_ordinal_execution_NOT_accepted=True))
        if optimizer_input_document:
            if len(optimizer_input_document['updates'])!=request['steps']:
                raise ValueError('Source optimizer inputs omitted an actual update')
            publish('OPTIMIZER_INPUTS.json',optimizer_input_document)
        if evaluation is not None:
            from .runtime.native_evaluation import captured_terminal_evaluation,captured_evaluation_events
            observed = json.loads(observer.tt_modular_lineage_report().decode())
            if evaluation_events:
                receipt=captured_evaluation_events(observed['events'],observed['markers'],
                    captures=evaluation_captures,reported_events=result['evaluation_events'],frame_indices=eval_indices,
                    steps=request['steps'],initial_step=initial_step,policy=evaluation['policy'],windows=windows)
                receipt.update(frames=evaluation,
                    Source_bookkeeping_is_NOT_Native_or_physical_acceptance=True)
            else:
                training_end = next(row['next_call'] for row in observed['markers']
                                if row['label'] == f"step{request['steps']}_loss_readback_end")
                receipt = captured_terminal_evaluation(observed['events'], observed['markers'],
                    frame_indices=eval_indices, training_end=training_end)
                receipt.update(frames=evaluation, frame_indices=eval_indices,
                    state=evaluation_state, result=evaluation_result,
                    absolute_optimizer_step=initial_step+request['steps'],
                    Source_bookkeeping_is_NOT_Native_or_physical_acceptance=True)
            publish('EVALUATION_CAPTURE.json',receipt)
        if compiler_statistics_activation is not None:
            publish('SOURCE_COMPILER_STATISTICS_OWNERSHIP.json',compiler_statistics_activation.completed())
        publish('SOURCE_RESULT.json',result,default=str)
        if frozen_parameter_owner is None:
            raise ValueError('Source capture did not retain its initial frozen parameter owners')
        publish('FROZEN_PARAMETERS.json',frozen_parameter_owner.completed())
        publish('STATE_LAYOUT.json',captured_layout)
    finally:
        observer.tt_modular_lineage_enable(0)
        ResidentTrainingOps._prepare_batch_with_initial_hidden = prepare
        ResidentTrainingOps.optimizer_step = optimizer
        ResidentTrainingOps.loss_value = loss_value
        source_worker._scheduler_values = original_scheduler_values
        source_worker.evaluate_batches = original_evaluate_batches
        dataset_utils.get_dataset = original_dataset
        DeviceManager.__init__ = original_device_init
        dense_input_edges.observe_dense_input_edges=observe_input
        for module,name,original in builders:setattr(module,name,original)
        streamed_public.plan_streamed_public_candidate=original_streamed_candidate
        if previous_numerical_family is None:os.environ.pop(numerical_key,None)
        else:os.environ[numerical_key]=previous_numerical_family
        observed = json.loads(observer.tt_modular_lineage_report().decode())
        # Make the captured raw words/images durable before publishing their
        # final lineage. A power interruption must not leave an accepted
        # receipt for an empty/truncated source operand file.
        for captured in exports.iterdir():
            if captured.is_file()and not captured.is_symlink():
                with captured.open('rb')as stream:os.fsync(stream.fileno())
        publish('LINEAGE.json',observed)
        if repair is not None:publish('SDK_DESCRIPTOR_REPAIR.json',verify_binding(repair,require_calls=True))
        if observed["recording_failed"]:
            raise RuntimeError("Cold Native source recording was incomplete")


if __name__ == "__main__":
    run(sys.argv[1])
