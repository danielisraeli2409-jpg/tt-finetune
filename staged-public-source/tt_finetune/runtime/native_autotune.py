"""Bounded measured selection among qualified artifacts of the SAME Native engine.

Every measurement starts from the unchanged original model/checkpoint and a
fresh current-data cursor. There is no OriginalTT campaign, runtime rewrite,
new backend, device-tensor cache or mutation of the user's training state.
"""
from contextlib import contextmanager, nullcontext
from copy import copy,deepcopy
from dataclasses import dataclass,replace
import ctypes
import fcntl
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import os
import struct
import uuid

from ..api_config import supplied
from ..text_data.core import DataContractError,write_json
from .native_input_tape import NativeInputTape,digest

POLICY_FIELDS=('optimizer_layout','optimizer_pack_bytes','optimizer_packing_strategy',
               'execution_graph_layout','experimental_fx_fusion')
TUNING_FIELDS=('auto_tune','auto_tune_warmup_steps','auto_tune_measurement_steps',
               'auto_tune_max_candidates','auto_tune_qualification_oracle')
OBSERVATION_FIELDS=(*TUNING_FIELDS,'runtime_mode','save_optimizer_state')
QUALIFIED=('COMPILED_NATIVE_EXECUTION','QUALIFIED_PUBLIC_NATIVE_EXECUTION')


def native_tuning_requested(args):
    return getattr(args, "auto_tune", False) or getattr(args, "auto_tune_qualification_oracle", False)


def policy(args):return {name:getattr(args,name)for name in POLICY_FIELDS}


def _id(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()


def equivalent_work(request):
    from .native_data_binding import numerical_request
    value=numerical_request(request)
    for name in (*POLICY_FIELDS,*OBSERVATION_FIELDS):value['training'].pop(name,None)
    return value


def measurement_window(args,remaining):
    if type(remaining)is not int or remaining<1:raise ValueError('Native tuning needs remaining genuine updates')
    warmup=min(args.auto_tune_warmup_steps,remaining-1)
    measured=min(args.auto_tune_measurement_steps,remaining-warmup)
    return dict(requested_warmup=args.auto_tune_warmup_steps,
        requested_measurements=args.auto_tune_measurement_steps,warmup=warmup,measurements=measured,
        updates=warmup+measured,remaining_training_horizon=remaining,
        horizon_limited=(warmup!=args.auto_tune_warmup_steps or measured!=args.auto_tune_measurement_steps))


@dataclass(frozen=True)
class NativeMeasuredCandidate:
    candidate_id:str
    settings:dict
    binding:object
    origin:str

    def document(self):
        return dict(candidate_id=self.candidate_id,settings=self.settings,origin=self.origin,
            binding=dict(path=str(self.binding.path),sha256=digest(self.binding.path)),
            numerical_qualification=self.binding.manifest['status'])


def baseline_candidate(backend,binding):
    return NativeMeasuredCandidate(_id(policy(backend.args)),policy(backend.args),binding,'current_static_native_plan')


def qualified_portfolio(backend,binding,data_config):
    """Reuse already qualified exact source/runtime/workload artifacts only.

    An experimental artifact is not promoted by finding it in a directory.
    Missing alternatives produce an honest baseline-only measurement. Offline
    qualification can extend the catalog without changing this selector.
    """
    from ..native_public import NativePublicBinding,request_contract
    from .native_artifact_catalog import prepare_cached_binding
    from .native_launch import cache_root, launch_profile
    from native_engine.training import binding_matches_preparation
    profile=launch_profile(backend.args)
    expected=request_contract(backend.model,backend.args,data_config)
    reference=equivalent_work(expected)
    root=cache_root(backend.args)/'native'
    paths=set(root.glob('*/binding.json'))
    indexes=[root/'catalog.json',Path(__file__).resolve().parents[1]/'_resources/native_runtime/programs/index.json']
    for index in indexes:
        if not index.is_file():continue
        catalog=json.loads(index.read_text())
        if catalog.get('schema')!='tt-native-artifact-catalog-v1':
            raise ValueError('Native tuning catalog schema differs')
        for entry in catalog['entries']:
            identity=entry['binding'];path=Path(identity['path'])
            if not path.is_absolute():path=index.parent/path
            if path.is_file()and digest(path)==identity['sha256']:paths.add(path)
    result=[baseline_candidate(backend,binding)];seen={result[0].candidate_id};rejected=[]
    for path in sorted(paths):
        try:
            manifest=json.loads(path.read_text())
            if (manifest.get('status') not in QUALIFIED
                    or not binding_matches_preparation(manifest, profile)):
                continue
            if (manifest['runtime']!=binding.manifest['runtime']
                    or manifest.get('source_files')!=binding.manifest.get('source_files')
                    or equivalent_work(manifest['request'])!=reference):continue
            values={name:manifest['request']['training'][name]for name in POLICY_FIELDS}
            # Experimental FX remains an explicit user choice, even when a
            # particular historical graph has its own reviewed proof.
            if values['experimental_fx_fusion']!=backend.args.experimental_fx_fusion:continue
            if any(supplied(backend.args,name)and values[name]!=getattr(backend.args,name)for name in POLICY_FIELDS):continue
            identifier=_id(values)
            if identifier in seen:continue
            NativePublicBinding(path,manifest).verify()
            args=replace(backend.args,**values,auto_tune=False)
            rebound=prepare_cached_binding(backend.model,args,data_config)
            if rebound is None:continue
            actual=NativePublicBinding(Path(rebound),json.loads(Path(rebound).read_text()))
            actual.verify()
            if actual.manifest['status']not in QUALIFIED:raise ValueError('Native tuning lost catalog qualification')
            if actual.manifest['request']!=request_contract(backend.model,args,data_config):
                raise ValueError('Native tuning artifact does not match the exact selected request')
            result.append(NativeMeasuredCandidate(identifier,values,actual,'qualified_native_artifact_catalog'))
            seen.add(identifier)
        except (OSError,ValueError,KeyError)as error:
            rejected.append(dict(binding=str(path),reason=str(error),status='CATALOG_ENTRY_NOT_CONSUMED'))
    return result,rejected


def bounded_portfolio(candidates,args):
    """Same finite portfolio; expert oracle expands the measurement budget."""
    if not candidates:raise ValueError('Static Native candidate is required')
    budget=args.auto_tune_max_candidates*(4 if args.auto_tune_qualification_oracle else 1)
    chosen=[candidates[0]];remaining=sorted(candidates[1:],key=lambda row:row.candidate_id)
    while remaining and len(chosen)<budget:
        macros={(row.settings['execution_graph_layout'],row.settings['optimizer_layout'])for row in chosen}
        strategies={row.settings['optimizer_packing_strategy']for row in chosen}
        next_row=max(remaining,key=lambda row:(
            (row.settings['execution_graph_layout'],row.settings['optimizer_layout'])not in macros,
            row.settings['optimizer_packing_strategy']not in strategies,row.candidate_id))
        chosen.append(next_row);remaining.remove(next_row)
    return chosen,dict(normal_candidate_budget=args.auto_tune_max_candidates,
        effective_candidate_budget=budget,qualification_oracle=args.auto_tune_qualification_oracle,
        oracle_semantics='SAME_QUALIFIED_PORTFOLIO_BROADER_BOUNDED_MEASUREMENT_BUDGET_NOT_NUMERICAL_ORACLE',
        actual_candidates=len(chosen),all_nonstatic_candidates_independently_qualified=True)


class MatchedNativePrefix:
    """Byte-check current actual inputs, including a shorter final train call."""
    def __init__(self,plan,tape):self._plan,self._tape=plan,tape;self.prefix_verified=False
    def __getattr__(self,name):return getattr(self._plan,name)

    def native_inputs(self,contract,*,steps,**kwargs):
        @contextmanager
        def checked():
            metadata=self._tape.metadata;count=min(steps,metadata['steps'])
            if contract.fingerprint!=metadata['contract']:
                raise DataContractError('Native tuning candidate changes the actual numerical input ABI')
            with self._plan.native_inputs(contract,steps=steps,**kwargs)as actual:
                if actual.state_dict()!=metadata['initial_state']:
                    raise DataContractError('Native tuning advanced the original input/RNG/data state')
                provider=actual.provider;original=provider._prepare
                with self._tape.native_inputs(contract,steps=metadata['steps'])as expected:
                    def compare(step):
                        frame=original(step)
                        if step<=count:
                            saved=expected.provider._prepare(step)
                            if frame.roles!=saved.roles:raise DataContractError('Native tuning input port roles differ')
                            for left,right in zip(frame.frame.ports[:frame.frame.port_count],
                                    saved.frame.ports[:saved.frame.port_count],strict=True):
                                if (left.data_type_enum!=right.data_type_enum or left.itemsize!=right.itemsize
                                        or left.bytes!=right.bytes or left.rank!=right.rank
                                        or tuple(left.shape)!=tuple(right.shape)or tuple(left.stride)!=tuple(right.stride)
                                        or ctypes.string_at(left.data,left.bytes)!=ctypes.string_at(right.data,right.bytes)):
                                    raise DataContractError('Native tuning changed current data/labels/LR/RNG input bytes')
                            if step==count:self.prefix_verified=True
                        return frame
                    provider._prepare=compare
                    try:yield actual
                    finally:provider._prepare=original
        return checked()


def _metadata_words(value):
    import torch
    if isinstance(value,torch.Tensor):
        raw=value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return dict(dtype=str(value.dtype),shape=list(value.shape),sha256=hashlib.sha256(raw).hexdigest())
    if isinstance(value,torch.dtype):return str(value)
    if isinstance(value,dict):return {key:_metadata_words(item)for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_metadata_words(item)for item in value]
    return value


def complete_state_signature(metrics):
    """Read already exported words; never download or reconstruct a reference."""
    import torch
    physical=metrics['physical_state'];lanes=physical.get('lanes')
    if lanes is None:lanes=[physical]
    if not lanes:
        raise ValueError("Native tuning has no completed physical optimizer lanes")
    states=[]
    for lane in lanes:
        path=Path(lane['path']);receipt=lane['receipt']
        if (path.is_symlink() or digest(path) != lane['sha256'] or path.stat().st_size != receipt['bytes']
                or receipt.get("steps") != metrics["invocation_steps"]
                or receipt.get("all_physical_words_finite") is not True
                or receipt.get("observed_after_real_terminal_CQ_completion") is not True):
            raise ValueError('Native tuning physical state artifact changed')
        states.append(dict(lane=receipt.get('lane'),tensor_key=receipt.get('tensor_key'),
            shape=receipt['shape'],dtype_enum=receipt['data_type_enum'],layout=receipt['layout'],
            bytes=receipt['bytes'],sha256=lane['sha256']))
    checkpoint=Path(metrics['checkpoint'])
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    optimizer=payload['optimizer_state_dict']
    if not isinstance(optimizer,dict):raise ValueError('Native tuning requires a complete disposable optimizer checkpoint')
    trainer_state = payload["metrics"]["trainer_state"]
    if (payload["step"] != metrics["optimizer_step"] or optimizer.get("optimizer_step") != payload["step"]
            or optimizer.get("learning_rate_index") != payload["step"]
            or trainer_state["prepared_data"] != metrics["prepared_data_state"]):
        raise ValueError("Native tuning checkpoint lacks the measured completed optimizer and data state")
    metadata={key:item for key,item in optimizer.items()if key not in('optimizer_state','optimizer_state_lanes')}
    losses=metrics['train_losses']
    if any(type(loss)not in(int,float)or not math.isfinite(loss)for loss in losses):
        raise ValueError('Native tuning has nonfinite losses')
    return dict(physical_states=states,loss_signed_words=[struct.pack('>d',float(loss)).hex()for loss in losses],
        optimizer_metadata=_metadata_words(metadata),trainer_state=_metadata_words(trainer_state),
        optimizer_step=metrics['optimizer_step'],prepared_data_state=metrics['prepared_data_state'])


def measured_candidate(candidate,result,*,prepared_data,window,resume,initial,maximum,source_free):
    from .native_smoke import _recorded_tape
    from .autotuner import CandidateMeasurement
    request,path,tape=_recorded_tape(result,binding=candidate.binding,prepared_data=prepared_data,
        steps=window['updates'],resume=resume)
    metrics=json.loads(Path(result.metrics_path).read_text())
    if (request["args"]["max_steps"] != maximum or request["stop_after"] != window["updates"]
            or metrics.get("optimizer_step") != initial + window["updates"]):
        raise ValueError("Native tuning did not preserve the training horizon and complete its prefix")
    if source_free and metrics["execution"]["actual_executor"] != "native_device_owned":
        raise ValueError("Source-free tuning requires measurement of the prepared Full Resident plan")
    timings=metrics.get('step_seconds',())
    if (len(timings)!=window['updates']or any(type(value)not in(int,float)or not math.isfinite(value)or value<=0 for value in timings)
            or metrics.get('step_timing_scope')!='DEVICE_FULL_STEP_BOUNDARY_ENVELOPES;DIAGNOSTIC_MARKERS_INCLUDED'):
        raise ValueError('Native tuning lacks actual completed full-step timing samples')
    samples=tuple(1000*value for value in timings[window['warmup']:])
    measured=CandidateMeasurement(candidate.candidate_id,samples).to_dict()
    if any(request['args'][name]!=candidate.settings[name]for name in POLICY_FIELDS):
        raise ValueError('Native measured request did not execute its selected policy')
    signature = complete_state_signature(metrics)
    measured.update(candidate=candidate.document(),metrics=dict(path=str(result.metrics_path),sha256=digest(result.metrics_path)),
        request=dict(path=str(path),sha256=digest(path)),initial_state=deepcopy(tape.metadata['initial_state']),
        input_payload_sha256=tape.metadata['payload']['sha256'],
        timing_scope=metrics['step_timing_scope'],clean_performance_acceptance=False,
        physical_terminal_state=signature["physical_states"], completed_optimizer_step=signature["optimizer_step"])
    return measured,tape,signature


@dataclass
class NativeTuningSelection:
    backend:object
    binding:object
    prepared_data:object
    profile:dict
    profile_path:Path


def run_native_autotune(backend,*,binding,prepared_data,tokenizer,data_config,resume=False,
                        portfolio=None,launch=None,lease_factory=None,inherited_lease=None,stop_after=None):
    from ..native_public import invocation_steps
    from .native_launch import cache_root,launch_profile,launch_training,card_lease
    from .autotune_quality import select_non_regressing_winner
    from .autotuner import ExecutionProfileCache,semantic_profile_key
    if not prepared_data.dataset.replayable:
        raise DataContractError('Native tuning requires the already bounded one-shot input archive')
    initial,maximum,horizon=invocation_steps(backend,binding,None,prepared_data)
    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError("stop_after must be a positive optimizer-step limit")
    remaining = horizon if stop_after is None else min(horizon, stop_after)
    invocation_maximum = initial + remaining
    window=measurement_window(backend.args,remaining)
    window.update(remaining_training_horizon=horizon, remaining_invocation_updates=remaining)
    if data_config is None:raise ValueError('Native tuning requires its original data configuration descriptors')
    source_free = binding.manifest.get("source_free_preparation") is True
    if source_free:
        from tt_finetune.errors import TTUnsupportedGeometryError

        if (resume or initial != 0 or backend.args.runtime_mode != "isolated"
                or binding.manifest["request"]["data"].get("native_evaluation_descriptor") is not None
                or binding.manifest.get("execution_scope") != "full_step_resident"):
            raise TTUnsupportedGeometryError(
                "Source-free Native tuning requires a fresh isolated Full Resident plan without scheduled evaluation")
        if inherited_lease is None or portfolio is not None:
            raise ValueError("Source-free Native tuning needs the current prepared binding and its original device lease")
        candidates, catalog_rejections = [baseline_candidate(backend, binding)], []
    else:
        candidates,catalog_rejections=(qualified_portfolio(backend,binding,data_config)if portfolio is None else(portfolio,[]))
    candidates,budget=bounded_portfolio(candidates,backend.args)
    if candidates[0].binding!=binding:raise ValueError('Native tuning lost the original static baseline')
    for candidate in candidates[1:]:
        candidate.binding.verify()
        if candidate.binding.manifest['status']not in QUALIFIED:
            raise ValueError('Native tuning cannot promote an unqualified policy')
    root=cache_root(backend.args)/'native/autotune'/uuid.uuid4().hex;root.mkdir(parents=True,exist_ok=False)
    profile=launch_profile(backend.args)
    if profile is None:raise RuntimeError('Native tuning requires its admitted runtime installation')
    launch=launch or launch_training;lease_factory=lease_factory or card_lease
    measurements=[];rejected=list(catalog_rejections);baseline_signature=None;baseline_tape=None
    selected_by_id={row.candidate_id:row for row in candidates}
    lease = lease_factory(profile) if inherited_lease is None else nullcontext(inherited_lease)
    with lease as inherited:
        lane=inherited[0]
        contract=dict(schema='NATIVE_MEASURED_EXECUTION_SELECTION_V1',
            architecture=equivalent_work(binding.manifest['request']),
            geometry=dict(B=backend.args.per_device_train_batch_size,S=backend.args.max_seq_length,
                G=backend.args.gradient_accumulation_steps,dtype=backend.args.dtype),
            source_hash=_id(binding.manifest['source_files']),runtime_hash=binding.manifest['runtime']['sha256'],
            compiler_hash=_id(binding.manifest.get('runtime_build',{})),
            hardware=lane,launch_profile=dict(path=profile['profile_path'],sha256=profile['profile_sha256']),
            data_shape=dict(plan=prepared_data.fingerprint,initial_step=initial,maximum=maximum,
                            invocation_maximum=invocation_maximum,requested_stop_after=stop_after),
            cpu_policy=dict(affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),
                environment={key:os.environ.get(key)for key in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}),
            measurement_window=window,portfolio_budget=budget)
        for candidate in candidates:
            temporary=copy(backend)
            temporary.args=replace(backend.args,**candidate.settings,output_dir=str(root/candidate.candidate_id/'output'),
                auto_tune=False,auto_smoke=False,verbose=False,runtime_mode='isolated',
                save_optimizer_state=True,profile_product_boundaries=True)
            checked=prepared_data if baseline_tape is None else MatchedNativePrefix(prepared_data,baseline_tape)
            try:
                from .._terminal import diagnostic_run
                with diagnostic_run("Measuring optional tuning candidate"):
                    result=launch(backend=temporary,binding=candidate.binding,prepared_data=checked,
                        tokenizer=tokenizer,resume=resume,stop_after=window['updates'],inherited_lease=inherited)
                measurement,tape,signature=measured_candidate(candidate,result,prepared_data=checked,window=window,
                    resume=resume,initial=initial,maximum=maximum,source_free=source_free)
                if baseline_tape is None:
                    baseline_tape=tape;baseline_signature=signature
                    contract['actual_input_payload_sha256']=tape.metadata['payload']['sha256']
                elif not checked.prefix_verified or signature!=baseline_signature:
                    raise ValueError('Native tuning candidate differs in signed losses/full state/padding/optimizer/RNG/data clocks')
                measurements.append(measurement)
            except Exception as error:
                rejected.append(dict(candidate=candidate.document(),error=str(error),status='REJECTED_PRESERVED'))
                if baseline_tape is None:raise
                if (Path(profile['lock_state'])/f"card-{lane['index']}-quarantine.json").exists():raise
        winner,safety=select_non_regressing_winner(measurements,static_candidate_id=candidates[0].candidate_id)
    choice=selected_by_id[winner['candidate_id']]
    selected=copy(backend);selected.args=replace(backend.args,**choice.settings,auto_tune=False)
    checked=MatchedNativePrefix(prepared_data,baseline_tape)
    report=dict(schema='NATIVE_REAL_BOUNDED_AUTOTUNE_V1',selection_status='measured',
        search_scope=('QUALIFIED_PORTFOLIO_COMPARISON'if len(measurements)>1 else'BASELINE_ONLY_MEASURED_NOT_COMPARATIVE_TUNING'),
        request_contract=contract,profile_key=semantic_profile_key(contract),selected=choice.document(),
        measurements=measurements,rejected=rejected,selection_safety=safety,
        qualification_oracle=budget,artifact_cache_is_NOT_a_measurement=True,
        original_TT_or_PyTorch_campaign_launched=False,source_cold_compilation_launched=False,
        original_training_state_or_cursor_advanced=False,training_state_reused=False,
        numerical_qualification_promoted=False,clean_performance_acceptance=False,
        selected_numerical_qualification=choice.binding.manifest['status'])
    path=root/'PROFILE.json';write_json(path,report,overwrite=False)
    # Reuse the existing profile inventory; the immutable complete report and
    # candidate outputs remain the authority. No cache hit is called tuning.
    cache=ExecutionProfileCache(cache_root(backend.args)/'native/autotune-profiles.json')
    with (root.parent/'profiles.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        cache.store_document(profile_key=report['profile_key'],profile=report)
    return NativeTuningSelection(selected,choice.binding,checked,report,path)


def train_with_native_autotune(backend,*,binding,prepared_data,tokenizer,data_config,resume,stop_after,
                               launch=None,inherited_lease=None):
    output=Path(backend.args.output_dir).expanduser().absolute()
    if output.exists()and not resume:
        raise FileExistsError('Native user output already exists; tuning did not overwrite it')
    selection=run_native_autotune(backend,binding=binding,prepared_data=prepared_data,
        tokenizer=tokenizer,data_config=data_config,resume=resume,stop_after=stop_after,
        launch=launch,inherited_lease=inherited_lease)
    # A real matched tuning prefix can also satisfy an automatic smoke. A
    # larger explicitly requested smoke remains delegated to the existing path.
    covered=selection.profile['request_contract']['measurement_window']['updates']
    if covered>=backend.args.smoke_steps:
        selection.backend.args=replace(selection.backend.args,auto_smoke=False)
    if inherited_lease is None:
        from ..native_public import train_from_backend

        result=train_from_backend(selection.backend,binding=selection.binding,prepared_data=selection.prepared_data,
            tokenizer=tokenizer,resume=resume,stop_after=stop_after)
    else:
        from .native_launch import launch_training
        from .native_smoke import train_with_native_smoke

        result = train_with_native_smoke(selection.backend, binding=selection.binding,
            prepared_data=selection.prepared_data, tokenizer=tokenizer, resume=resume, stop_after=stop_after,
            launch=partial(launch or launch_training, inherited_lease=inherited_lease))
    if not selection.prepared_data.prefix_verified:
        raise DataContractError('Real Native training did not verify its untouched tuning input prefix')
    result.artifacts['native_autotune']=str(selection.profile_path)
    return result
