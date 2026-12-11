"""Compile the requested source operations into captured, typed TT modules.

The five evolving source updates are discarded preparation state. They are
neither an independent numerical oracle nor a replacement public backend.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

from .native_input_tape import digest


def validate_source_completion(observed, request, lineage):
    """Accept a deliberately bounded capture without changing its LR horizon.

    The numerical worker calls a completed early stop 'interrupted'. A true
    incomplete capture cannot pass the exact update/return-marker checks.
    """
    last = request.get('initial_optimizer_step', 0) + request['steps']
    bounded = (observed.get('status') == 'interrupted'
               and observed.get('execution_stop_after') == last
               and observed.get('global_steps') == last
               and observed.get('planned_optimizer_steps') == request['planned_optimizer_steps']
               and last < request['planned_optimizer_steps'])
    markers = [row['label'] for row in lineage['markers']]
    returned = ('public_worker_return_after_final_save' in markers
                and all(markers.count(f'step{step}_optimizer_return_committed') == 1
                        for step in range(1, request['steps'] + 1)))
    if ((observed.get('status') != 'completed' and not bounded) or not returned
            or observed.get('global_steps') != last
            or observed['execution']['actual_executor'] != 'resident_exact'
            or observed['execution']['fallback'] is not None):
        raise ValueError('Cold compiler did not capture all admitted source updates')
    from native_engine.compile_context import PAGED_PROJECTION_SCALE_FIELD

    expected = request.get('source_numerical_policy', {}).get(PAGED_PROJECTION_SCALE_FIELD)
    if observed.get('native_source_compile_context', {}).get(PAGED_PROJECTION_SCALE_FIELD) != expected:
        raise ValueError('Cold compiler paged projection scale differs from its sealed request')
    from .native_source_policy import SOURCE_ALLOCATOR_AVAILABLE
    from .physical_memory_policy import PARALLEL_AFFINE_STORAGE

    capacity = request.get(SOURCE_ALLOCATOR_AVAILABLE)
    if capacity is not None:
        report = observed.get('physical_memory_admission_policy') or {}
        if (report.get('allocator_planning_domain') != PARALLEL_AFFINE_STORAGE
                or (report.get('allocator_observation') or {}).get('available_bytes') != capacity):
            raise ValueError('Source did not receive the sealed parallel storage capacity')
        from .dense_parallel_training_memory import CONTRACT
        resident = (observed['execution'].get('resident') or {})
        selection = (resident.get('packing_audit') or {}).get('dense_compiled_parallel_memory') or {}
        if (selection.get('engine_memory_contract') == CONTRACT
                and selection.get('observed_source_planning_capacity_bytes') != capacity):
            raise ValueError('Source parallel storage selection did not account for the sealed capacity')


def _missing_checkpoint_files(snapshot, *, require_weights):
    if not (snapshot / "config.json").is_file():
        return ["config.json"]
    if not require_weights:
        return []
    # Follow the loader's normal safetensors-before-PyTorch preference.
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (snapshot / name).is_file():
            return []
        index = snapshot / f"{name}.index.json"
        if index.is_file():
            from ..errors import TTDependencyError

            try:
                weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            except (ValueError, KeyError, TypeError) as error:
                raise TTDependencyError(f"Invalid checkpoint shard index: {index}") from error
            if not isinstance(weights, dict) or not weights or any(
                    not isinstance(shard, str) or not shard or Path(shard).is_absolute()
                    or ".." in Path(shard).parts for shard in weights.values()):
                raise TTDependencyError(f"Invalid checkpoint shard paths in {index}")
            return sorted(shard for shard in set(weights.values())
                          if not (snapshot / shard).is_file())
    return ["model.safetensors or pytorch_model.bin (single file or indexed shards)"]


def pinned_checkpoint(model, profile, *, require_weights=True):
    path = Path(model.name_or_path).expanduser()
    if path.is_dir():
        return path.resolve(), model.revision
    roots = [Path(root) for root in profile.get("model_cache_roots", [])]
    roots += [Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get(
        "HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))]
    name = "models--" + model.name_or_path.replace("/", "--")
    revision = model.revision
    metadata = None
    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"}
    import re
    if not re.fullmatch('[0-9a-fA-F]{40}', revision or '') and not offline:
        # Online floating refs must be resolved now, not indefinitely reused
        # from an old local refs/main. No authentication/network failure is
        # silently converted into permission to use stale weights.
        from huggingface_hub import HfApi
        metadata = HfApi().model_info(model.name_or_path, revision=revision)
        revision = metadata.sha
    for root in roots:
        if revision is None or len(revision) != 40:
            ref = root / name / "refs" / (revision or "main")
            candidate = ref.read_text().strip() if ref.is_file() else None
        else:
            candidate = revision
        if candidate:
            snapshot = root / name / "snapshots" / candidate
            if not _missing_checkpoint_files(snapshot, require_weights=require_weights):
                return snapshot, candidate
    from huggingface_hub import HfApi, snapshot_download
    if offline:
        from huggingface_hub.errors import LocalEntryNotFoundError
        from ..errors import TTDependencyError

        try:
            snapshot = Path(snapshot_download(model.name_or_path, revision=revision,
                                              local_files_only=True))
        except LocalEntryNotFoundError as error:
            raise TTDependencyError(
                f"Checkpoint {model.name_or_path}@{revision or 'main'} is not cached. "
                "Download it before running with HF_HUB_OFFLINE=1."
            ) from error
        resolved_revision = snapshot.name
    else:
        metadata = metadata or HfApi().model_info(model.name_or_path, revision=revision)
        files = {item.rfilename for item in metadata.siblings}
        safe = bool({"model.safetensors", "model.safetensors.index.json"} & files)
        patterns = ["*.json", "*.model", "*.txt", "*.tiktoken", "*.jinja"]
        if require_weights:
            patterns += ["*.safetensors"] if safe else ["pytorch_model*.bin"]
        if model.trust_remote_code:
            patterns += ["*.py"]
        snapshot = Path(snapshot_download(model.name_or_path, revision=metadata.sha,
                                          allow_patterns=patterns))
        resolved_revision = metadata.sha
    missing = _missing_checkpoint_files(snapshot, require_weights=require_weights)
    if missing:
        from ..errors import TTDependencyError

        scope = "offline checkpoint cache" if offline else "downloaded checkpoint"
        raise TTDependencyError(
            f"Incomplete {scope} for {model.name_or_path}@{resolved_revision}: "
            f"missing {', '.join(missing)}."
        )
    return snapshot, resolved_revision


def _source_frame(batch, plan, requirements, *, contract=None):
    """Transport the real physical input, with the same semantic admission."""
    import torch
    from ..text_data.tokenization import padding_token_id
    from .native_prepared_data import physical_native_batch
    batch = physical_native_batch(batch, pad_id=padding_token_id(plan.tokenizer),
                                  logical_ceiling=plan.max_seq_length)
    if contract is not None:
        contract.validate_batch(batch)
    compact = 'compact_attention_context_v1' in requirements
    dynamic_positions = 'dynamic_position_ids_v1' in requirements
    if batch.boundary == 'isolated' and not compact:
        raise RuntimeError('Cold Native compiler needs the block-causal input owner')
    for mask, positions in zip(batch.attention_mask, batch.position_ids, strict=True):
        if ((not compact and mask != sorted(mask, reverse=True)) or
                (not dynamic_positions and any(live and position != i
                 for i, (live, position) in enumerate(zip(mask, positions, strict=True))))):
            raise RuntimeError('Cold source capture requires its explicit position/mask owner')
    frame = {key: torch.tensor(getattr(batch, key), dtype=torch.int64)
             for key in ('input_ids', 'labels', 'attention_mask')}
    if dynamic_positions:
        frame['position_ids'] = torch.tensor(batch.position_ids, dtype=torch.int64)
    if compact:
        from .native_batch_context import compact_attention_context
        frame['attention_context'] = compact_attention_context(batch)
    return frame


def _metadata_rows(frames, ceiling):
    rows = [{key: value[index].tolist() for key, value in frame.items()
             if key in ('input_ids', 'labels', 'attention_mask')}
            for frame in frames for index in range(frame['input_ids'].shape[0])]
    for row in rows:
        if len(row['input_ids']) > ceiling:
            if any(row['attention_mask'][ceiling:]) or any(value != -100 for value in row['labels'][ceiling:]):
                raise ValueError('Source metadata cannot trim actual supervised context')
            for name in row:
                row[name] = row[name][:ceiling]
    return rows


def write_evaluation_batches(plan, directory, *, requirements=(), max_batches=None, frame_contracts=None):
    """Separate epoch-zero held-out inputs; never repeat optimizer probes."""
    import torch
    from itertools import islice
    from ..training_control import supervised_token_count
    from .native_launch import available_bytes
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError('Evaluation preparation needs a positive batch limit')
    if (max_batches is None and not plan.dataset.finite
            and plan.sample_limit is None and plan.token_limit is None):
        raise ValueError('Unbounded evaluation requires max_eval_batches or a finite data limit')
    frames=[]
    with plan.batches(epoch=0) as cursor:
        for index, batch in enumerate(islice(cursor, max_batches)):
            # Leave room for the real tensor and its legacy metadata rows;
            # evaluate again as other admitted processes consume HOST memory.
            elements=sum(len(row) for key in ('input_ids','labels','attention_mask')
                         for row in getattr(batch,key))
            if available_bytes() < (10 << 30) + elements * 64:
                raise RuntimeError('HOST RESOURCE LIMIT: held-out input staging needs 10 GiB reserve plus tensor/metadata storage')
            contract = None if frame_contracts is None else frame_contracts.get(index)
            if frame_contracts is not None and contract is None:
                raise ValueError('Public held-out data produced an uncompiled evaluation frame')
            frames.append(_source_frame(batch, plan, requirements, contract=contract))
    if frame_contracts is not None and len(frames) != len(frame_contracts):
        raise ValueError('Public held-out data omitted a compiled evaluation frame')
    if not frames or not any(supervised_token_count(frame) for frame in frames):
        raise ValueError('Evaluation dataset has no supervised next-token targets')
    path = Path(directory) / 'EVALUATION_BATCHES.pt'
    torch.save(frames, path)
    return path, _metadata_rows(frames, plan.max_seq_length)


def write_batches(plan, directory, *, steps=5,requirements=(),probe_updates=None,resume_state=None,
                  observe_epoch_boundaries=False, checkpoint_cursors=None):
    import torch
    from .native_update_windows import (UpdateWindow, epoch_windows,
        repeat_probe_windows, window_document)

    frames, windows = [], []
    epoch = resume_state["cursor"]["epoch"] if resume_state is not None else 0
    first_cursor=resume_state["cursor"] if resume_state is not None else None
    if resume_state is not None and resume_state["data_plan"]!=plan.fingerprint:
        raise ValueError("Resume Source data plan differs from the checkpoint")
    if type(steps) is not int or steps < 1 or (probe_updates is not None and (
            type(probe_updates) is not int or probe_updates < 1)):
        raise ValueError('Source preparation needs positive optimizer-update counts')
    target = min(steps, probe_updates or steps)
    if checkpoint_cursors is not None and probe_updates is not None:
        raise ValueError("Discarded preparation probes cannot stage checkpoint cursors")
    while len(windows) < target:
        count = 0
        resuming_cursor=first_cursor is not None
        with plan.batches(epoch=epoch,state=first_cursor) as cursor:
            first_cursor=None
            for batches in epoch_windows(cursor, plan.accumulation):
                begin = len(frames)
                for batch in batches:
                    frames.append(_source_frame(batch, plan, requirements))
                if observe_epoch_boundaries:
                    from .native_epoch_boundaries import observed_epoch_end
                    complete=observed_epoch_end(cursor)
                else:complete=None
                windows.append(UpdateWindow(len(windows)+1, epoch,
                    tuple(range(begin, len(frames))),complete))
                if checkpoint_cursors is not None:
                    checkpoint_cursors.append(cursor.state_dict())
                count += 1
                if len(windows) == target:
                    break
        if not count:
            if resuming_cursor:
                epoch+=1
                continue
            raise ValueError("Prepared training data has no physical batches")
        epoch += 1
    if len(windows) < steps:
        frames, windows = repeat_probe_windows(frames, windows, steps=steps,
            accumulation=plan.accumulation)
    path = Path(directory) / "batches.pt"
    torch.save(frames, path)
    (Path(directory)/'UPDATE_WINDOWS.json').write_text(json.dumps(window_document(
        windows, accumulation=plan.accumulation, frame_count=len(frames)), indent=2)+'\n')
    # The legacy loader supplies metadata only. Its shuffled rows are never
    # consumed; the compiler worker takes the literal prepared tensors above.
    return path, _metadata_rows(frames, plan.max_seq_length)



def capture_step_count(minimum,source_steps,*,horizon,initial_step,numerical_reference_only=False):
    """Keep compilation evidence and independent numerical horizons distinct.

    The original numerical pipeline, data, scheduler horizon and optimizer are
    unchanged. A numerical reference can observe an explicit prefix of the
    requested run. Compiler inputs still need the established structural count.
    """
    if numerical_reference_only:
        if type(source_steps) is not int or not 0 < source_steps <= horizon - initial_step:
            raise ValueError('An independent Source reference needs explicit positive updates within the real horizon')
        return source_steps, dict(contract='EXPLICIT_SOURCE_NUMERICAL_REFERENCE_V1',
            requested_steps=source_steps, actual_numerical_updates=source_steps,
            planned_optimizer_steps=horizon, initial_optimizer_step=initial_step,
            original_numerical_pipeline_unchanged=True, eligible_for_compiler_preparation=False,
            preparation_updates_are_user_progress=False, independent_Original_TT_qualification=False)
    if source_steps is None:return minimum,None
    if (type(source_steps)is not int or source_steps<minimum
            or source_steps>horizon-initial_step):
        raise ValueError('Source control steps must cover the structural minimum and fit the real horizon')
    return source_steps,dict(contract='EXPLICIT_SOURCE_CAPTURE_PREFIX_CONTROL_V1',
        structural_minimum=minimum,requested_steps=source_steps,
        actual_numerical_updates=source_steps,planned_optimizer_steps=horizon,
        initial_optimizer_step=initial_step,original_numerical_pipeline_unchanged=True,
        preparation_updates_are_user_progress=False,independent_Original_TT_qualification=False)

def capture_source(model, args, data_config, prepared_data, tokenizer, *, job, tools,
                   runtime, lane, descriptors, paths, profile, prepared_evaluation=None,
                   evaluation_events=False, source_steps=None, observe_allocator=None,
                   measured_clip_frontier=None, numerical_reference_only=False):
    from ..api_config import public_base_dtype, public_memory_mode
    if type(numerical_reference_only) is not bool:
        raise ValueError("Numerical reference selection must be boolean")
    public_base_dtype(model.dtype)
    public_base_dtype(args.dtype)
    public_memory_mode(args.memory_mode)
    if getattr(args, 'weight_dtype_overrides', None) is not None:
        raise ValueError('This version preserves BF16 frozen weights')
    from ..backends.direct import DirectBlackholeBackend
    from ..config import DataConfig
    from .physical_memory_policy import allocator_driven_training_scope
    from .native_launch import supervise, worker_environment

    from .native_resume import validate_resume
    resume=validate_resume(getattr(data_config,"_native_resume_identity",None))
    initial_step=resume["initial_optimizer_step"] if resume else 0
    job = Path(job)
    job.mkdir(parents=True, exist_ok=False)
    checkpoint, revision = pinned_checkpoint(model, profile)
    cadence=getattr(data_config,'_native_geometry_cadence',None)
    update_cadence=getattr(data_config,'_native_update_cadence',None)
    signatures=([(row['divisor'],tuple(tuple(shape)for shape in row['geometries']))
        for row in update_cadence['windows']]if update_cadence else
        [tuple(shape)for shape in cadence['shapes']]if cadence else[None])
    period=len(signatures)
    first_use={}
    for index,shape in enumerate(signatures,1):
        first_use.setdefault(shape,index)
    # Preserve initialization/cold first uses, then observe every steady body
    # in two complete periods. One matching suffix row is insufficient.
    steps=max(5,max(first_use.values())+2*period)
    if evaluation_events and prepared_evaluation is not None and args.eval_strategy=='steps':
        from math import lcm
        # Numerical preparation must witness the actual evaluation cadence as
        # well as the input geometry cadence. These discarded updates are not
        # user progress or a changed learning-rate horizon.
        planned=getattr(data_config,'_native_probe_updates',steps)
        if (initial_step+max(steps,planned))//args.eval_steps>initial_step//args.eval_steps:
            period=lcm(period,args.eval_steps)
            steps=max(steps,max(first_use.values())+2*period)
            if not args.eval_on_end:steps+=(-(initial_step+steps))%args.eval_steps
    if evaluation_events and prepared_evaluation is not None and args.eval_strategy=='epoch':
        from math import lcm
        epochs=getattr(data_config,'_native_evaluation_epoch_cadence',None)
        if epochs is not None:
            period=lcm(period,len(epochs['shapes']))
            steps=max(steps,max(first_use.values())+2*period)
    from .native_source_schedule import training_horizon
    horizon = training_horizon(args, prepared_data)
    steps,capture_policy=capture_step_count(steps,source_steps,horizon=horizon,initial_step=initial_step,
                                           numerical_reference_only=numerical_reference_only)
    # Compilation may repeat a geometry witness. Numerical comparison follows
    # the actual data cursor, even when two updates use the same shape.
    probe_updates = None
    if not numerical_reference_only:
        probe_updates = period if len(set(signatures)) > 1 else getattr(data_config, '_native_probe_updates', None)
    batches, rows = write_batches(prepared_data, job,steps=steps,
        requirements=getattr(data_config,'_native_input_requirements',()),
        probe_updates=probe_updates,
        resume_state=resume["prepared_data"] if resume else None,
        observe_epoch_boundaries=(numerical_reference_only or
                                  (evaluation_events and prepared_evaluation is not None
                                   and args.eval_strategy == 'epoch')))
    adapter = replace(model.adapter_config, backend="native_experimental")
    local_model = replace(model, name_or_path=str(checkpoint), revision=revision,
                          lora=adapter)
    evaluation = None
    eval_rows = None
    if type(evaluation_events)is not bool or(evaluation_events and prepared_evaluation is None):
        raise ValueError('Source evaluation events require an explicit held-out plan')
    if prepared_evaluation is not None:
        eval_path, eval_rows = write_evaluation_batches(prepared_evaluation, job,
            requirements=getattr(data_config, '_native_input_requirements', ()),
            max_batches=args.max_eval_batches)
        evaluation = dict(path=str(eval_path), sha256=digest(eval_path),
                          data_plan=prepared_evaluation.fingerprint,
                          boundary='after_final_committed_update', observations_only=True)
        if evaluation_events:
            from ..training_control import effective_eval_strategy
            strategy=effective_eval_strategy(args.eval_strategy,has_eval_dataset=True)
            if strategy not in ('steps','epoch'):raise ValueError('Source event capture needs an enabled evaluation policy')
            evaluation.update(boundary='source_policy_events',policy=dict(strategy=strategy,steps=args.eval_steps,
                on_start=args.eval_on_start,on_end=args.eval_on_end,max_batches=args.max_eval_batches))
    source_args = replace(args, output_dir=str(job / "train"), run_name="native-compile",
                          max_steps=horizon, num_train_epochs=1, auto_smoke=False,
                          eval_strategy=('steps' if evaluation else 'none'),
                          eval_steps=initial_step+steps+1, eval_on_start=False,
                          eval_on_end=bool(evaluation),
                          save_strategy="none", save_optimizer_state=True,
                          audit_training_state=False, logging_steps=1)
    if evaluation_events:
        source_args=replace(source_args,eval_strategy=evaluation['policy']['strategy'],eval_steps=args.eval_steps,
                            eval_on_start=args.eval_on_start,eval_on_end=args.eval_on_end)
    import torch
    source_frame_shapes = [tuple(frame['input_ids'].shape)
                           for frame in torch.load(batches, map_location='cpu', weights_only=True)]
    physical_sequences = tuple(sorted({sequence for _, sequence in source_frame_shapes}))
    source_data = DataConfig(format="pretokenized", packing=False, truncation=False,
        append_eos_token=False, max_seq_length=data_config.max_seq_length or args.max_seq_length,
        sequence_bucketing=len(physical_sequences)>1,sequence_buckets=physical_sequences,
        tokenization_workers=0,prefetch_batches=1)
    backend = DirectBlackholeBackend(model=local_model, args=source_args,
        train_dataset=rows, eval_dataset=eval_rows, data_config=source_data, tokenizer=tokenizer,
        workspace=job / "workspace")
    with allocator_driven_training_scope():
        _, _, resolved = backend._engine._prepare()
    config = Path(resolved["adapter"])
    # Metadata only. The experimental registry does not activate repairs.
    # A later accepted source-pinned authority can drive the existing loader;
    # no candidate gate is weakened by observing these requirements.
    report_path = config.with_name("preflight_adapter.json")
    source_norm_kind = None
    descriptor = None
    source_weight_map = None
    if report_path.is_file():
        report_document = json.loads(report_path.read_text())
        source_repair_requirements = report_document.get("source_sdk_repair_requirements")
        descriptor = report_document.get("architecture_descriptor") or {}
        source_weight_map = report_document.get("canonical_weight_map")
        source_norm_kind = descriptor.get("norm_kind")
    else:
        source_repair_requirements = None
    if resume:
        import yaml
        raw=yaml.safe_load(config.read_text());raw.update(resume_from_checkpoint=True,resume_option="path",checkpoint_path=resume["checkpoint"]["path"])
        config.write_text(yaml.safe_dump(raw,sort_keys=False))
    request = dict(job=str(job), config=str(config), batches=str(batches), steps=steps,
                   planned_optimizer_steps=horizon,initial_optimizer_step=initial_step,resume_identity=resume,
                   data_plan=prepared_data.fingerprint, input_requirements=list(getattr(data_config,"_native_input_requirements",())), lease_descriptors=descriptors,
                   lease_paths=paths, capture_helper=tools["helpers"]["capture"],
                   metadata_helper=tools["helpers"]["metadata"],
                   inputs={str(config): digest(config), str(batches): digest(batches)})
    if numerical_reference_only:
        request["numerical_reference_only"] = True
    if source_norm_kind is not None:
        request["inputs"][str(report_path)] = digest(report_path)
    # Both immutable CPU representations use their original allocators and
    # the measured placement reserve for that stage of the existing profile.
    for key in ("source_frozen_base_placement_reserve_bytes",
                "source_frozen_packed_placement_reserve_bytes"):
        placement_reserve = profile.get(key)
        if placement_reserve is None:
            continue
        minimum_headroom = max(10, profile["minimum_host_headroom_gib"]) * 1024**3
        if type(placement_reserve) is not int or placement_reserve < minimum_headroom:
            raise ValueError(f"{key} is below HOST headroom")
        request[key] = placement_reserve
        request["inputs"][profile["profile_path"]] = profile["profile_sha256"]
    if source_repair_requirements is not None:
        from .native_sdk_repair_selection import select_qualified_repairs
        source_repair_selection = select_qualified_repairs(source_repair_requirements,
            norm_owner_reports=report_document.get('typed_source_norm_owners',()))
        # This receipt is observational only. Automatic loader activation is
        # a separate final gate; accepted/candidate loader guards stay intact.
        observation_path = job / 'SOURCE_SDK_REPAIR_REQUIREMENTS.json'
        from ..text_data.core import atomic_file
        with atomic_file(observation_path,overwrite=False)as stream:
            json.dump(dict(topology=source_repair_requirements,selection=source_repair_selection,
                typed_source_norm_owners=report_document.get('typed_source_norm_owners',[]),
                typed_source_norm_owner_observation=report_document.get('typed_source_norm_owner_observation')),stream,indent=2)
            stream.write('\n')
        request['sdk_repair_requirements_observation'] = dict(path=str(observation_path),sha256=digest(observation_path))
        request['inputs'][str(observation_path)] = digest(observation_path)
    from .native_qualified_sdk_repairs import policy_identity,prepare_source_repairs,FIELD
    automatic_repairs=None
    automatic_policy=policy_identity()
    if automatic_policy is not None:
        request['automatic_sdk_repair_policy']=automatic_policy
        explicit_repair_control=bool(os.environ.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR')
            or os.environ.get('TT_FINETUNE_EXPERIMENTAL_BN_STATISTICS_COW')
            or os.environ.get('TT_FINETUNE_COMPILER_STATISTICS_MANIFEST')
            or os.environ.get('TT_FINETUNE_COMPILER_STATISTICS_MANIFEST_SHA256'))
        # Preserve explicitly invoked historical qualification controls; they
        # keep their original candidate scopes and never acquire auto PASS.
        if source_repair_requirements is not None and not explicit_repair_control:
            automatic_repairs=prepare_source_repairs(request['sdk_repair_requirements_observation'],
                directory=job/'qualified-sdk-repairs')
            if automatic_repairs is not None:request[FIELD]=automatic_repairs
    if getattr(args,'audit_training_state',False):request['first_gradient_observation']=True
    if capture_policy is not None:request['capture_step_policy']=capture_policy
    if evaluation is not None:
        request['source_evaluation_events'if evaluation_events else'terminal_evaluation'] = evaluation
        request['inputs'][evaluation['path']] = evaluation['sha256']
    if resume:request["inputs"][resume["checkpoint"]["path"]]=resume["checkpoint"]["sha256"]
    window_path = job/'UPDATE_WINDOWS.json'
    request['update_windows'] = dict(path=str(window_path), sha256=digest(window_path))
    request['inputs'][str(window_path)] = digest(window_path)
    from .native_checkpoint_identity import local_checkpoint_files,selected_adapter_identity
    request["inputs"].update(local_checkpoint_files(model))
    selected=selected_adapter_identity(model)
    if selected is not None:
        request["selected_adapter_identity"]=selected
        request["inputs"].update(selected["files"])
    import yaml
    from .native_source_policy import (
        SOURCE_ALLOCATOR_AVAILABLE, SOURCE_REPLAY_CONTRACT_FIELD,
        original_source_loss_candidate, padded_single_batch_loss_geometry, source_loss_pressure_inputs,
        uses_parallel_source_storage_planning,
        source_numerical_policy, source_replay_abi,
    )
    request['source_numerical_policy'] = source_numerical_policy(source_frame_shapes)
    model_config = json.loads((checkpoint/'config.json').read_text())
    typed_source_config = SimpleNamespace(**yaml.safe_load(config.read_text()))
    loss_pressure = profile.get("source_loss_host_pressure")
    if loss_pressure is not None:
        request["inputs"].update(source_loss_pressure_inputs(loss_pressure, request))
        request["inputs"][profile["profile_path"]] = profile["profile_sha256"]
        request["source_loss_host_pressure"] = loss_pressure
    if prepared_data.config.pad_to_multiple_of not in (1, 32):
        request["collation_padding_multiple"] = prepared_data.config.pad_to_multiple_of
    if "collation_padding_multiple" in request:
        typed_source_config._tt_native_sequence_padding_multiple = request["collation_padding_multiple"]
    padded_loss_geometry = (padded_single_batch_loss_geometry(source_frame_shapes, typed_source_config, request,
                            pad_to_multiple_of=request.get("collation_padding_multiple", 1))
                            if loss_pressure is None else None)
    bounded_loss = original_source_loss_candidate(
        source_frame_shapes, model_config.get('vocab_size'), model_config.get('hidden_size'),
        typed_source_config, source_host_pressure=loss_pressure is not None,
        padded_loss_geometry=padded_loss_geometry,
        numerical_reference_only=numerical_reference_only,
    )
    if loss_pressure is None:
        if padded_loss_geometry is not None and (bounded_loss or {}).get('complete_plan_estimate') is not None:
            request['source_numerical_policy']['original_single_batch_padded_loss_geometry'] = padded_loss_geometry
        else:
            replay_abi = source_replay_abi(source_frame_shapes, descriptor)
            if replay_abi is not None:
                request['source_numerical_policy'][SOURCE_REPLAY_CONTRACT_FIELD] = replay_abi
    if loss_pressure is not None and (bounded_loss is None or args.per_device_train_batch_size != 1):
        raise ValueError("Original single-batch loss owner is not applicable to the observed Source pressure")
    if bounded_loss is not None and (bounded_loss['batch'] > 1 or args.per_device_train_batch_size == 1):
        field = 'original_batched_loss_candidate'
        if bounded_loss['batch'] == 1:
            from .public_bf16_nll_storage import POLICY_ENV

            if os.environ.get(POLICY_ENV) not in (None, '', bounded_loss['policy']):
                raise ValueError('Explicit Source loss storage conflicts with the bounded single-batch owner')
            field = 'original_single_batch_loss_candidate'
        request['source_numerical_policy'][field] = bounded_loss
        request['source_numerical_policy']['original_safe_reference_for_bounded_loss'] = True
    # Compiler context changes the generated program, even when Python model
    # mathematics are unchanged. The existing exact Source-cache key must see
    # the same options used by the canonical engine's compilation entry point.
    from native_engine.compile_context import (FROZEN_POSITION_POLICY, PAGED_PROJECTION_SCALE_FIELD,
        PLAIN_BATCHED_PROJECTION_SCALE_FIELD, fixed_lora_geometry, original_compact_compile_inputs,
        original_fused_source_worker_options, plain_batched_projection_scale,
        recorded_paged_projection_scale, source_compile_context,
        uses_outer_options_for_affine_frozen_position)
    from native_engine.original_frozen_loss import loss_pressure as frozen_loss_pressure
    from .native_adapter_geometry import adapter_rank
    geometry = fixed_lora_geometry(adapter_rank(model), source_frame_shapes)
    paged_projection_scale = recorded_paged_projection_scale(
        typed_source_config, descriptor, geometry, request['source_numerical_policy'],
        dict(request, native_fit_save_strategy=args.save_strategy))
    if paged_projection_scale is not None:
        request['native_fit_save_strategy'] = args.save_strategy
        request['source_numerical_policy'][PAGED_PROJECTION_SCALE_FIELD] = paged_projection_scale
    plain_scale = plain_batched_projection_scale(
        typed_source_config, descriptor, geometry, request['source_numerical_policy'],
        dict(request, native_fit_save_strategy=args.save_strategy, native_fit_eval_strategy=args.eval_strategy))
    if plain_scale is not None:
        request['native_fit_save_strategy'] = args.save_strategy
        request['native_fit_eval_strategy'] = args.eval_strategy
        request['source_numerical_policy'][PLAIN_BATCHED_PROJECTION_SCALE_FIELD] = plain_scale
    frozen_loss = frozen_loss_pressure(typed_source_config, geometry, source_norm_kind=source_norm_kind,
                                      source_descriptor=descriptor)
    request['native_compile_options'], _ = source_compile_context(
        checkpoint, geometry, source_policy=request['source_numerical_policy'], frozen_loss=frozen_loss,
        source_descriptor=descriptor, source_weight_map=source_weight_map)
    from native_engine import NativeEngine

    source_kernel_selection = NativeEngine().source_preparation_identity(
        typed_source_config, geometry, source_norm_kind=source_norm_kind, source_descriptor=descriptor)
    request['original_source_kernel_selection'] = source_kernel_selection
    request['inputs'].update({item['path']: item['sha256']
                              for item in source_kernel_selection['sources']})
    fused_options = original_fused_source_worker_options(typed_source_config, geometry)
    if fused_options is not None:
        request['native_original_fused_source_worker_options'] = fused_options
    from native_engine.source_prenorm_profile import original_prenorm_attention_identity
    prenorm_attention = original_prenorm_attention_identity(typed_source_config, geometry)
    if prenorm_attention is not None:
        request['native_original_prenorm_attention'] = prenorm_attention
        request['inputs'].update({item['path']: item['sha256'] for item in prenorm_attention['sources']})
    request['inputs'].update({str(path): digest(path)
                              for path in original_compact_compile_inputs(
                                  checkpoint, geometry=geometry, source_descriptor=descriptor,
                                  source_weight_map=source_weight_map)})
    if not uses_outer_options_for_affine_frozen_position(descriptor):
        request['native_frozen_position_policy'] = FROZEN_POSITION_POLICY
    from native_engine.source_rng import source_cache_identity
    stochastic_identity = source_cache_identity(checkpoint, geometry=geometry)
    if stochastic_identity is not None:
        request['original_stochastic_source_context'] = stochastic_identity
    from .native_runtime_artifact import NativeRuntimeSource
    sdk = NativeRuntimeSource.packaged()
    request["device"] = lane["device"]
    request["expected_lease_paths"] = [str(profile["global_lock"]),
        str(Path(profile["lock_state"]) / f"card-{lane['index']}.lock")]
    libraries = [sdk.runtime_root / "pjrt_plugin_tt.so",
                 sdk.runtime_root / "lib64/libTTMLIRRuntime.so",
                 sdk.runtime_root / "lib64/libTTMLIRCompiler.so"]
    request["runtime_libraries"] = {path.name: dict(path=str(path.resolve()), sha256=digest(path))
                                    for path in libraries}
    if os.environ.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR'):
        from .native_sdk_descriptor_repair import requested_identity,load,closure
        repair=requested_identity();document=load(repair)
        request['experimental_sdk_descriptor_repair']=repair
        request['inputs'].update(closure(repair))
        item=document['dso'];request['runtime_libraries'][Path(item['path']).name]=item
    from .dense_compiler_statistics_bootstrap import (
        source_compiler_statistics_request_from_environment,
        validate_source_compiler_statistics_request,
        source_compiler_statistics_files,source_compiler_statistics_cache_identity)
    compiler_ownership=source_compiler_statistics_request_from_environment()
    if automatic_repairs is not None:
        from .native_qualified_sdk_repairs import compiler_request,files
        automatic_compiler=compiler_request(automatic_repairs)
        if automatic_compiler is not None:
            if compiler_ownership is not None:raise ValueError('Explicit and qualified compiler repair scopes cannot ambiguously mix')
            compiler_ownership=automatic_compiler
        request['inputs'].update(files(automatic_repairs))
        from .native_qualified_sdk_repairs import descriptor_for_container
        automatic_descriptor=descriptor_for_container(request)
        if automatic_descriptor is not None:
            if request.get('experimental_sdk_descriptor_repair')is not None:
                raise ValueError('Explicit and qualified descriptor repairs cannot ambiguously mix')
            from .native_sdk_descriptor_repair import load
            item=load(automatic_descriptor)['dso']
            request['runtime_libraries'][Path(item['path']).name]=item
    if compiler_ownership is not None:
        validate_source_compiler_statistics_request(compiler_ownership,
            runtime_libraries=request['runtime_libraries'])
        request['experimental_source_compiler_statistics_ownership']=compiler_ownership
        request['compiler_statistics_cache_identity']=source_compiler_statistics_cache_identity(compiler_ownership)
        request['inputs'].update(source_compiler_statistics_files(compiler_ownership))
    clip_frontier = profile.get("native_clip_l1_frontier")
    source_reference_only = profile.get("source_reuse_only") is True
    if measured_clip_frontier is not None:
        if clip_frontier is not None or source_reference_only:
            raise ValueError("Live clipping measurement conflicts with the existing Source policy")
        clip_frontier = measured_clip_frontier
    if clip_frontier is not None:
        from .native_clip_l1_capacity import source_clip_budget

        clip_budget, clip_inputs = source_clip_budget(
            clip_frontier, request, runtime, for_saved_reference=source_reference_only)
        request["inputs"].update(clip_inputs)
        request["inputs"][profile["profile_path"]] = profile["profile_sha256"]
        request["source_numerical_policy"]["grouped_clip_l1_budget_bytes"] = clip_budget
    if (observe_allocator is not None and not source_reference_only
            and uses_parallel_source_storage_planning(descriptor, source_frame_shapes)):
        from native_engine.probe import read_allocator_observation

        allocator_preflight = observe_allocator()
        observed = read_allocator_observation(allocator_preflight)
        request["source_allocator_preflight"] = allocator_preflight
        request["inputs"][allocator_preflight["path"]] = allocator_preflight["sha256"]
        request[SOURCE_ALLOCATOR_AVAILABLE] = observed["available_bytes"]
    from .native_compiler import source_identity,source_fingerprint
    from ..native_public import source_path
    package_sources=source_identity()
    sources = {str(source_path(path)): expected for path, expected in package_sources.items()}
    request["inputs"].update(sources)
    source_hash = source_fingerprint(package_sources)
    request["source_identity_schema"]="PORTABLE_PACKAGE_SOURCE_SHA256_V1"
    request["package_sources"]=package_sources
    request["source_sha256"] = source_hash
    from .native_launch import cache_root
    from ..native_public import request_id
    source_cache = cache_root(args) / "native/source-cache" / request_id(model, args, data_config)
    if SOURCE_ALLOCATOR_AVAILABLE in request:
        source_cache = source_cache / f"parallel-storage-{request[SOURCE_ALLOCATOR_AVAILABLE]}"
    if clip_frontier is not None:
        source_cache = source_cache / f"packed-clip-l1-{clip_budget}"
    request["xla_cache"] = str(source_cache)
    path = job / "request.json"
    from ..text_data.core import atomic_file
    with atomic_file(path,overwrite=False)as stream:
        json.dump(request,stream,indent=2);stream.write('\n')
    # Source words are an immutable numerical reference, not a dependency on
    # the current API/orchestration file locations. Reuse only a completed
    # compiler artifact with the same numerical request, SDK and input words.
    from native_engine.source_reuse import reuse_source_capture
    from ..native_public import request_contract
    if not numerical_reference_only:
        reused = reuse_source_capture(root=cache_root(args)/"native", job=job,
            request=request, public_request=request_contract(model,args,data_config))
        if reused is not None:
            return reused
    if source_reference_only:
        raise RuntimeError("No exact sealed Source reference matched this reuse-only profile")
    # A cold recorder needs space for frozen backing and the recording itself.
    # An exact, sealed capture above does not allocate either of these again.
    cold_disk_floor = profile.get("source_cold_capture_minimum_free_bytes")
    if cold_disk_floor is not None:
        from shutil import disk_usage

        if type(cold_disk_floor) is not int or cold_disk_floor <= 0:
            raise ValueError("The Source cold capture disk floor must be positive bytes")
        free = disk_usage(job).free
        if free < cold_disk_floor:
            raise OSError(f"HOST RESOURCE LIMIT: cold Source capture needs {cold_disk_floor:,} free disk bytes"
                          f" with {free:,} available; no exact sealed Source capture matched")
    source_environment_manifest=dict(runtime=runtime,status="INTEGRATION_CANDIDATE")
    if automatic_repairs is not None:
        source_environment_manifest.update({FIELD:automatic_repairs,'request':request})
    binding = SimpleNamespace(manifest=source_environment_manifest)
    environment = worker_environment(binding, lane, profile, job=job)
    from native_engine.source_rng import configure_source_environment
    configure_source_environment(environment, stochastic_identity)
    # Capture must interpose before TT runtime loading; the Native execution
    # library is deliberately absent from this source compilation process.
    environment["LD_PRELOAD"] = tools["helpers"]["capture"]["path"]
    from .native_qualified_sdk_repairs import descriptor_for_container
    source_descriptor=(descriptor_for_container(request) or request.get('experimental_sdk_descriptor_repair'))
    if source_descriptor is not None:
        from .native_sdk_descriptor_repair import preload
        environment['LD_PRELOAD']=preload(environment['LD_PRELOAD'],source_descriptor)
    if compiler_ownership is not None:
        from .dense_compiler_statistics_bootstrap import configure_source_compiler_statistics_environment
        configure_source_compiler_statistics_environment(environment,compiler_ownership)
    environment["TT_FINETUNE_RUNTIME_SOURCE_SHA256"] = source_hash
    environment["TT_FINETUNE_RUNTIME_SOURCE_HASH"] = source_hash
    environment["TT_FINETUNE_ALLOCATOR_DRIVEN_PUBLIC_TRAINING"] = "1"
    code = supervise([sys.executable, "-B", "-m", "tt_finetune.native_source_worker", str(path)],
                     environment=environment, descriptors=descriptors, job=job,
                     lane=lane, profile=profile)
    if code:
        raise RuntimeError("Native source compilation failed; inspect " + str(job / "runtime.log"))
    if any(digest(path) != expected for path, expected in request["inputs"].items()):
        raise ValueError("Native compiler source/input changed during capture")
    validate_resume(resume)
    if selected_adapter_identity(model)!=selected:
        raise ValueError("Selected adapter contents or file roster changed during capture")
    observed = json.loads((job / "SOURCE_RESULT.json").read_text())
    lineage = json.loads((job / 'LINEAGE.json').read_text())
    validate_source_completion(observed, request, lineage)
    if lineage.get("numerical_reference_only", False) is not numerical_reference_only:
        raise ValueError("Source provenance does not match the requested recording scope")
    if numerical_reference_only and (
        lineage["host_boundary_payload_bytes"]
        or (job / "binaries/HOST_BOUNDARY_WORDS.bin").stat().st_size
    ):
        raise ValueError("A numerical-only reference unexpectedly recorded HOST payloads")
    from native_engine.source_reuse import seal_source_images
    immutable_source_images = seal_source_images(job, lineage)
    del lineage
    from .native_source_finiteness import validate_saved_source_finiteness
    finite_state=validate_saved_source_finiteness(job/'train/checkpoints/final_model.pth')
    from ..text_data.core import write_json
    write_json(job/'SOURCE_FINITE_STATE.json',finite_state,overwrite=False)
    result = dict(checkpoint=str(checkpoint), revision=revision,
        source_result=dict(path=str(job / "SOURCE_RESULT.json"), sha256=digest(job / "SOURCE_RESULT.json")),
        source_owner_descriptors=dict(path=str(job / "SOURCE_OWNER_DESCRIPTORS.json"), sha256=digest(job / "SOURCE_OWNER_DESCRIPTORS.json")),
        lineage=dict(path=str(job / "LINEAGE.json"), sha256=digest(job / "LINEAGE.json")),
        state_layout=dict(path=str(job / "STATE_LAYOUT.json"), sha256=digest(job / "STATE_LAYOUT.json")),
        immutable_source_images=immutable_source_images,
        independent_Original_TT_qualification=False, discarded_preparation_updates=steps,
        planned_optimizer_steps=horizon,initial_optimizer_step=initial_step,resume_identity=resume)
    if request.get('first_gradient_observation',False):
        observed=job/'FIRST_GRADIENT_SOURCE.json'
        if not observed.is_file():raise ValueError('Requested first gradient source observation was not published')
        result['first_gradient_observation']=dict(path=str(observed),sha256=digest(observed))
    result['source_finite_state']=dict(path=str(job/'SOURCE_FINITE_STATE.json'),
                                     sha256=digest(job/'SOURCE_FINITE_STATE.json'))
    if capture_policy is not None:result['capture_step_policy']=capture_policy
    if automatic_repairs is not None:result[FIELD]=automatic_repairs
    if selected is not None:result["selected_adapter_identity"]=selected
    for key,name in(('optimizer_inputs','OPTIMIZER_INPUTS.json'),('ordinal_inputs','ORDINAL_INPUTS.json'),
                    ('terminal_evaluation','EVALUATION_CAPTURE.json'),('frozen_parameters','FROZEN_PARAMETERS.json'),
                    ('frozen_storage_profile','SOURCE_FROZEN_STORAGE_PROFILE.json'),
                    ('compiler_statistics_ownership','SOURCE_COMPILER_STATISTICS_OWNERSHIP.json')):
        file=job/name
        if file.is_file():result[key]=dict(path=str(file),sha256=digest(file))
    filename = 'CAPTURE.json'
    if numerical_reference_only:
        result.update(numerical_reference_only=True, eligible_for_compiler_preparation=False,
                      numerical_reference_updates=steps, discarded_preparation_updates=0)
        filename = 'NUMERICAL_REFERENCE.json'
    with atomic_file(job/filename,overwrite=False)as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    return result
