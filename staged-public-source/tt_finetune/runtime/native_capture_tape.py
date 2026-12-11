"""Literal discarded compilation inputs, separate from the user's data cursor."""
from copy import deepcopy
import json,os
from pathlib import Path


def write_capture_tape(source,program,semantics,*,directory):
    import torch
    from .native_prepared_data import NativeDataContract,NativeGeometryContracts
    from .native_input_tape import digest
    from .native_position_inputs import FrozenPositionInputs
    source=Path(source);directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    frames=torch.load(source,map_location='cpu',weights_only=True)
    contract=NativeDataContract.from_program(program,**semantics)
    from .native_update_contract import NativeUpdateContracts
    if isinstance(contract,NativeUpdateContracts):
        return _write_update_tape(source,frames,program,semantics,contract,directory)
    position=None
    if 'experimental_position_inputs'in program:
        item=program['experimental_position_inputs']
        if digest(item['path'])!=item['sha256']:raise ValueError('Captured position producer changed')
        position=FrozenPositionInputs(json.loads(Path(item['path']).read_text()))
    counts=dict(useful_tokens=0,physical_tokens=0,supervised_targets=0);rows=[]
    types={0:torch.float32,2:torch.bfloat16,12:torch.int32,14:torch.int64}
    payload=directory/'frames.bin'
    from .native_threefry_inputs import attach_threefry_auxiliary
    threefry=attach_threefry_auxiliary(program,lambda batch:{},contract)
    from .native_splitmix_inputs import attach_auxiliary as attach_splitmix_auxiliary
    splitmix=attach_splitmix_auxiliary(program,lambda batch:{})
    with payload.open('xb')as stream:
        for index,batch in enumerate(frames):
            shape=tuple(batch['input_ids'].shape)
            active=contract.for_geometry(*shape)if isinstance(contract,NativeGeometryContracts)else contract
            values=dict(batch)
            if 'original_compiled_threefry_inputs'in program:
                values.update(threefry.for_update(batch,active,
                    optimizer_update=program.get('initial_optimizer_step',0)+index,microbatch_index=0))
            if 'original_splitmix_inputs'in program:
                values.update(splitmix.for_update(batch,active,
                    optimizer_update=program.get('initial_optimizer_step',0)+index,microbatch_index=0))
            if 'ordinal_inputs'in program:
                from .native_ordinal_inputs import ordinal_placeholders
                values.update(ordinal_placeholders(program,active))
            if position is not None:values.update(position.for_positions(batch['position_ids']))
            if 'optimizer_data_inputs'in program:
                from .native_optimizer_inputs import optimizer_auxiliary
                values.update(optimizer_auxiliary(program,active,
                    optimizer_update=program.get('initial_optimizer_step',0)+index,microbatch_index=0))
            offset=stream.tell()
            for name,code,width,extent,stride,size in active.ports:
                if name=='token_lookup_rows':
                    if 'experimental_device_frozen_lookup'not in program:
                        raise ValueError('Captured token placeholder needs its actual device gather')
                    value=torch.zeros(extent,dtype=types[code])
                else:value=values[name]
                if (value.device.type!='cpu' or value.dtype!=types[code]
                        or tuple(value.shape)!=extent or tuple(value.stride())!=stride
                        or value.numel()*value.element_size()!=size):
                    raise ValueError('Captured probe port differs from its exact source ABI: '+name)
                stream.write(value.view(torch.uint8).numpy().tobytes())
            rows.append(dict(geometry=list(shape),offset=offset,bytes=stream.tell()-offset,contract=active.fingerprint))
            counts['useful_tokens']+=int(batch['attention_mask'].sum())
            counts['physical_tokens']+=batch['input_ids'].numel()
            counts['supervised_targets']+=int((batch['labels'][:,1:]!=-100).sum())
        stream.flush();os.fsync(stream.fileno())
    if not frames:raise ValueError('Compilation probe has no captured frames')
    identity=digest(source)
    initial=dict(schema='tt-native-prepared-data-v1',data_plan='discarded-compile-probe:'+identity,
                 input_contract=contract.fingerprint,cursor=dict(epoch=0,batch_cursor=0),completed_optimizer_updates=0,completed_microbatches=0)
    terminal=deepcopy(initial);terminal['cursor']['batch_cursor']=len(frames)
    terminal.update(completed_optimizer_updates=len(frames),completed_microbatches=len(frames))
    metadata=dict(schema='tt-native-input-tape-v1',steps=len(frames),contract=contract.fingerprint,
        input_semantics=semantics,initial_state=initial,speculative_terminal_state=terminal,
        token_counts=counts,payload=dict(path=str(payload),sha256=digest(payload),bytes=payload.stat().st_size),
        preparation_is_not_optimizer_completion=True,discarded_compilation_probe=True,
        original_source_frames=dict(path=str(source),sha256=identity),user_data_cursor_not_consumed=True)
    window_path=source.parent/'UPDATE_WINDOWS.json'
    if window_path.is_file():
        from .native_update_windows import validate_windows
        windows=validate_windows(json.loads(window_path.read_text()),frame_count=len(frames),steps=len(frames))
        metadata['optimizer_update_epochs']=[window.epoch for window in windows]
        if any(window.epoch_end is not None for window in windows):
            from .native_epoch_boundaries import document as epoch_document
            metadata['epoch_boundaries']=epoch_document([window.epoch_end for window in windows])
    if isinstance(contract,NativeGeometryContracts):
        metadata.update(framing='VARIABLE_TYPED_NATIVE_FRAMES_V1',frames=rows)
    _resume_probe_metadata(metadata,program)
    path=directory/'tape.json'
    with path.open('x')as stream:json.dump(metadata,stream,indent=2);stream.write('\n')
    return dict(path=str(path),sha256=digest(path))


def write_evaluation_capture_tape(source,program,semantics,*,directory):
    """Typed held-out probe inputs, never activations or future training data.

    This is for discarded compiler verification, like write_capture_tape.
    Public evaluation must bind its own prepared held-out inputs instead.
    """
    import torch
    from .native_input_tape import digest
    from .native_prepared_data import NativeDataContract
    from .native_position_inputs import FrozenPositionInputs
    source=Path(source);directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    frames=torch.load(source,map_location='cpu',weights_only=True)
    if 'evaluation_schedule' in program:
        return _write_evaluation_events(source,frames,program,semantics,directory)
    position=None
    if 'experimental_position_inputs'in program:
        item=program['experimental_position_inputs']
        if digest(item['path'])!=item['sha256']:raise ValueError('Evaluation position producer changed')
        position=FrozenPositionInputs(json.loads(Path(item['path']).read_text()))
    types={0:torch.float32,2:torch.bfloat16,12:torch.int32,14:torch.int64}
    result=[]
    for row in program['terminal_evaluation']['frames']:
        contract=NativeDataContract.from_program(row,**semantics)
        batch=frames[row['frame']];values=dict(batch)
        if position is not None:values.update(position.for_positions(batch['position_ids']))
        path=directory/f"frame-{row['frame']}.bin"
        with path.open('xb')as stream:
            for name,code,width,shape,stride,size in contract.ports:
                if name=='token_lookup_rows':
                    if 'experimental_device_frozen_lookup'not in program:
                        raise ValueError('Evaluation placeholder lacks the actual device gather')
                    value=torch.zeros(shape,dtype=types[code])
                else:value=values[name]
                if (value.device.type!='cpu' or value.dtype!=types[code]
                        or tuple(value.shape)!=shape or tuple(value.stride())!=stride
                        or value.numel()*value.element_size()!=size):
                    raise ValueError('Held-out probe differs from its declared typed input: '+name)
                stream.write(value.contiguous().view(torch.uint8).numpy().tobytes())
            stream.flush();os.fsync(stream.fileno())
        result.append(dict(frame=row['frame'],input_tape=dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size),
            contract=contract.fingerprint,supervised_tokens=int((batch['labels'][:,1:]!=-100).sum())))
    return dict(schema='native-terminal-evaluation-input-tape-v1',frames=result,
                source=dict(path=str(source),sha256=digest(source)),
                discarded_compiler_probe=True,training_cursor_or_optimizer_updates=0)


def _write_evaluation_events(source,frames,program,semantics,directory):
    """Finite actual held-out inputs at separate evaluation event clocks.

    Only original input factories run here. No model computation, observation
    tensors or training RNG mutation is used to construct these payloads.
    """
    import torch
    from .native_input_tape import digest
    from .native_prepared_data import NativeDataContract
    from .native_position_inputs import FrozenPositionInputs
    from .native_evaluation_schedule import CONTRACT
    from .native_ordinal_inputs import observed_evaluation_source_values
    schedule=program['evaluation_schedule']
    if (schedule['contract']!=CONTRACT or schedule['optimizer_updates']!=0
            or schedule['training_RNG_advances']!=0):
        raise ValueError('Evaluation inputs require their separate read-only Source contract')
    position=None
    if 'experimental_position_inputs'in program:
        item=program['experimental_position_inputs']
        if digest(item['path'])!=item['sha256']:raise ValueError('Evaluation position producer changed')
        position=FrozenPositionInputs(json.loads(Path(item['path']).read_text()))
    ordinal=None
    if 'ordinal_inputs'in program:
        item=program['ordinal_inputs']
        if digest(item['path'])!=item['sha256']:raise ValueError('Evaluation ordinal producer changed')
        ordinal=json.loads(Path(item['path']).read_text())['frames'][0]['controller']
    types={0:torch.float32,2:torch.bfloat16,12:torch.int32,14:torch.int64}
    events=[]
    for event in schedule['events']:
        rows=[]
        for row in event['frames']:
            contract=NativeDataContract.from_program(row,**semantics)
            batch=frames[row['frame']];values=dict(batch)
            if position is not None:values.update(position.for_positions(batch['position_ids']))
            if ordinal is not None:
                state=event['source_dropout_state']
                if state['microstep']!=event['absolute_micro_step']:
                    raise ValueError('Evaluation input producer uses another training clock')
                for site,value in observed_evaluation_source_values(ordinal,state,
                        sequence=int(batch['input_ids'].shape[1])):
                    values['ordinal_site_'+format(site['ordinal'],'06d')]=value
            path=directory/f"event-{event['event_id']}-frame-{row['frame']}.bin"
            with path.open('xb')as stream:
                for name,code,width,shape,stride,size in contract.ports:
                    if name=='token_lookup_rows':
                        if 'experimental_device_frozen_lookup'not in program:
                            raise ValueError('Evaluation placeholder lacks its actual device gather')
                        value=torch.zeros(shape,dtype=types[code])
                    else:value=values[name]
                    if (value.device.type!='cpu' or value.dtype!=types[code]
                            or tuple(value.shape)!=shape or tuple(value.stride())!=stride
                            or value.numel()*value.element_size()!=size):
                        raise ValueError('Evaluation event input differs from its exact Source ABI: '+name)
                    stream.write(value.contiguous().view(torch.uint8).numpy().tobytes())
                stream.flush();os.fsync(stream.fileno())
            rows.append(dict(frame=row['frame'],contract=contract.fingerprint,
                input_tape=dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size),
                supervised_tokens=int((batch['labels'][:,1:]!=-100).sum())))
        events.append(dict(event_id=event['event_id'],after_local_updates=event['after_local_updates'],
            absolute_micro_step=event['absolute_micro_step'],frames=rows))
    return dict(schema='native-evaluation-event-input-tape-v2',events=events,
        source=dict(path=str(source),sha256=digest(source)),discarded_compiler_probe=True,
        training_cursor_or_optimizer_updates=0,finite_prestaged_inputs=True,
        training_input_tape_sha256=schedule.get('training_input_tape_sha256'))


def _write_update_tape(source,frames,program,semantics,contract,directory):
    """Literal microbatch ports grouped by the pinned Source optimizer windows."""
    import torch
    from .native_input_tape import digest
    from .native_update_windows import validate_windows
    from .native_update_contract import split_microbatch_role
    from .native_position_inputs import FrozenPositionInputs
    window_path=source.parent/'UPDATE_WINDOWS.json'
    windows=validate_windows(json.loads(window_path.read_text()),frame_count=len(frames),
        accumulation=contract.accumulation)
    position=None
    if 'experimental_position_inputs'in program:
        item=program['experimental_position_inputs']
        if digest(item['path'])!=item['sha256']:raise ValueError('Captured position producer changed')
        position=FrozenPositionInputs(json.loads(Path(item['path']).read_text()))
    counts=dict(useful_tokens=0,physical_tokens=0,supervised_targets=0);rows=[]
    types={0:torch.float32,2:torch.bfloat16,12:torch.int32,14:torch.int64}
    payload=directory/'frames.bin'
    with payload.open('xb')as stream:
        for window in windows:
            batches=[frames[index]for index in window.frame_indices]
            geometries=[list(batch['input_ids'].shape)for batch in batches]
            active=contract.for_geometries(geometries)
            values=[dict(batch)for batch in batches]
            if 'ordinal_inputs'in program:
                from .native_ordinal_inputs import ordinal_placeholders
                for micro,batch in enumerate(values):
                    batch.update(ordinal_placeholders(program,active.microbatches[micro],microbatch_index=micro))
            if position is not None:
                for batch in values:batch.update(position.for_positions(batch['position_ids']))
            if 'optimizer_data_inputs'in program:
                from .native_optimizer_inputs import optimizer_auxiliary
                for micro,batch in enumerate(values):
                    batch.update(optimizer_auxiliary(program,active.microbatches[micro],
                        optimizer_update=program.get('initial_optimizer_step',0)+window.update-1,microbatch_index=micro))
            offset=stream.tell()
            for name,code,width,extent,stride,size in active.ports:
                micro,role=split_microbatch_role(name)
                if role=='token_lookup_rows':
                    if 'experimental_device_frozen_lookup'not in program:
                        raise ValueError('Captured token placeholder needs its actual device gather')
                    value=torch.zeros(extent,dtype=types[code])
                else:value=values[micro][role]
                if (value.device.type!='cpu'or value.dtype!=types[code]
                        or tuple(value.shape)!=extent or tuple(value.stride())!=stride
                        or value.numel()*value.element_size()!=size):
                    raise ValueError('Captured microbatch differs from exact source ABI: '+name)
                stream.write(value.view(torch.uint8).numpy().tobytes())
            rows.append(dict(geometries=geometries,offset=offset,bytes=stream.tell()-offset,contract=active.fingerprint))
            for batch in batches:
                counts['useful_tokens']+=int(batch['attention_mask'].sum())
                counts['physical_tokens']+=batch['input_ids'].numel()
                counts['supervised_targets']+=int((batch['labels'][:,1:]!=-100).sum())
        stream.flush();os.fsync(stream.fileno())
    identity=digest(source)
    initial=dict(schema='tt-native-prepared-data-v1',data_plan='discarded-compile-probe:'+identity,
        input_contract=contract.fingerprint,cursor=dict(epoch=0,batch_cursor=0),
        completed_optimizer_updates=0,completed_microbatches=0)
    terminal=deepcopy(initial)
    terminal.update(completed_optimizer_updates=len(windows),completed_microbatches=len(frames))
    terminal['cursor']=dict(epoch=windows[-1].epoch,batch_cursor=sum(w.divisor for w in windows if w.epoch==windows[-1].epoch))
    metadata=dict(schema='tt-native-input-tape-v1',steps=len(windows),contract=contract.fingerprint,
        input_semantics=semantics,initial_state=initial,speculative_terminal_state=terminal,
        token_counts=counts,payload=dict(path=str(payload),sha256=digest(payload),bytes=payload.stat().st_size),
        preparation_is_not_optimizer_completion=True,discarded_compilation_probe=True,
        original_source_frames=dict(path=str(source),sha256=identity),
        original_update_windows=dict(path=str(window_path),sha256=digest(window_path)),
        user_data_cursor_not_consumed=True,framing='VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1',frames=rows)
    metadata['optimizer_update_epochs']=[window.epoch for window in windows]
    if any(window.epoch_end is not None for window in windows):
        from .native_epoch_boundaries import document as epoch_document
        metadata['epoch_boundaries']=epoch_document([window.epoch_end for window in windows])
    _resume_probe_metadata(metadata,program)
    path=directory/'tape.json'
    with path.open('x')as stream:json.dump(metadata,stream,indent=2);stream.write('\n')
    return dict(path=str(path),sha256=digest(path))


def _resume_probe_metadata(metadata,program):
    resume=program.get("resume_identity")
    if resume is None:return
    from .native_resume import validate_resume
    validate_resume(resume)
    metadata["resume_identity"]=deepcopy(resume)
    start=metadata["initial_state"];end=metadata["speculative_terminal_state"]
    for key,offset in (("completed_optimizer_updates",resume["initial_optimizer_step"]),
                       ("completed_microbatches",resume["initial_micro_step"])):
        end[key]+=offset;start[key]=offset
