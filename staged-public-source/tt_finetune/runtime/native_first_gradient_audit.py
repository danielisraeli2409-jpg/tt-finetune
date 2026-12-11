"""Opt-in actual first preclip ownership and bounded Native word observation.

Cold Source probes bind actual raw-gradient arguments through a known copy
consumer. Their words are never an oracle for current Native gradients. The
current Native takes its own full physical snapshot before clipping, retaining
it until real terminal CQ completion and bounded HOST export.
"""
from copy import deepcopy
import hashlib,json,math,os
from pathlib import Path

SOURCE_CONTRACT='SOURCE_ACTUAL_FIRST_PRECLIP_GRADIENT_CONSUMERS_V1'
CONTRACT='NATIVE_FIRST_PRECLIP_PHYSICAL_GRADIENT_WORDS_V1'
MAXIMUM_CHUNK=8*1024*1024

def epoch_control_bytes(lanes):
    """Exact existing EpochIO(n=4, no window) table/counter/ledger storage.

    Each existing physical control owner is rounded to a 32KiB eight-bank
    extent by EpochIO itself; actual C++ owners are independently checked.
    """
    if type(lanes)is not int or not 0<lanes<=512:raise ValueError(
        "First gradient control plan requires bounded real typed lane count")
    table=((4096+lanes*128+32767)//32768)*32768
    return table+2*32768



def _source_lane_metadata(layout):
    if 'source_typed_optimizer_lanes'in layout:return layout['source_typed_optimizer_lanes']['lanes']
    from .native_state_dtype import source_state_precision
    return [dict(lane=0,dtype=source_state_precision(layout)['dtype'],
        parameter_names=[r['parameter_name']for r in layout['regions']if r['parameter_name']is not None])]


def capture_first_gradient_owners(operations,*,request,window,state_layout,mark,publish,
        synchronize=None,copy_factory=None,initialize=None,download=None,require_device='xla'):
    """Explicit COLD diagnostic boundary, never normal numerical execution.

    One 32x32 copy/probe per lane is sufficient to identify its full source
    input. No whole gradient is copied to HOST or retained there. Runtime
    callbacks cannot reinterpret these discarded preparation probes as the
    current invocation's observations.
    """
    import torch
    raw=operations._raw_gradients
    values=raw if isinstance(raw,tuple)else(raw,)
    lanes=_source_lane_metadata(state_layout)
    if len(values)!=len(lanes)or any(not isinstance(v,torch.Tensor)or v.device.type!=require_device for v in values):
        raise ValueError('First gradient probe requires every actual completed source lane')
    if isinstance(raw,tuple):operations.executor.packed.validate_lanes(raw,planes=1)
    elif tuple(raw.shape)!=operations.executor.packed.gradient_plan.physical_shape:
        raise ValueError('First gradient probe differs from actual source gradient arena')
    initial=request.get('initial_optimizer_step',0)
    micro=(request.get('resume_identity')or{}).get('initial_micro_step',0)
    completed=operations.completed_micro_steps
    if operations.optimizer_steps!=initial or completed!=micro+window.divisor:
        raise ValueError('First gradient observation requires complete first accumulation window before update')
    if synchronize is None:
        import torch_xla
        synchronize=lambda values:torch_xla._XLAC._xla_sync_multi(list(values),devices=[],wait=True,sync_xla_data=True)
    if copy_factory is None:
        from ..kernels.tt_lang_arena_page_copy import build_tt_lang_arena_page_copy
        copy_factory=lambda:build_tt_lang_arena_page_copy(rows=32,columns=32,source_page_offset=0)
    if initialize is None:
        from .resident_engine import _device_seed
        initialize=lambda value:_device_seed((32,32),dtype=value.dtype,device=value.device)
    if download is None:download=lambda value:value.detach().cpu()
    # Materialize the SAME actual source objects, preserving the engine's
    # pending-gradient identity. This extra diagnostic completion is explicit.
    identities=tuple(id(value)for value in values)
    synchronize(values);mark('first_preclip_actual_source_gradients_completed')
    rows=[]
    for index,(value,lane)in enumerate(zip(values,lanes,strict=True)):
        if (value.dtype not in(torch.bfloat16,torch.float32)or str(value.dtype)!=lane['dtype']
                or value.ndim!=2 or value.shape[1]!=32 or value.shape[0]<256 or value.shape[0]%256):
            raise ValueError('First gradient source needs its fully represented tiled physical lane')
        prefix=f'first_preclip_lane{index}'
        mark(prefix+'_destination_begin');destination=initialize(value);synchronize((destination,));mark(prefix+'_destination_end')
        mark(prefix+'_copy_begin');probe=copy_factory()(value,destination);synchronize((probe,));mark(prefix+'_copy_end')
        mark(prefix+'_probe_read_begin');host=download(probe);mark(prefix+'_probe_read_end')
        if host.device.type!='cpu'or host.dtype!=value.dtype or tuple(host.shape)!=(32,32):
            raise ValueError('First gradient probe changed its exact typed copy output')
        rows.append(dict(lane=index,dtype=str(value.dtype),gradient_shape=list(value.shape),
            bytes=value.numel()*value.element_size(),parameter_names=lane['parameter_names'],
            marker_prefix=prefix,source_copy='tt_finetune.arena_page_copy.32x32.page0.v2',
            source_page_offset=0,probe_shape=[32,32],
            preparation_probe_words_sha256=hashlib.sha256(host.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()))
    after=operations._raw_gradients;after=after if isinstance(after,tuple)else(after,)
    if tuple(id(value)for value in after)!=identities:
        raise RuntimeError('First gradient diagnostic replaced the engine transaction roots')
    document=dict(contract=SOURCE_CONTRACT,source_backend=require_device,
        previous_optimizer_step=initial,pending_optimizer_step=initial+1,
        initial_micro_step=micro,completed_micro_step=completed,microbatch_count=window.divisor,
        boundary='AFTER_ALL_FIRST_UPDATE_BACKWARDS;BEFORE_CLIPPING_AND_ADAMW',lanes=rows,
        original_raw_gradient_tensor_objects_preserved=True,additional_Source_CQ_completion=True,additional_Source_probe_destination_completion_per_lane=True,additional_Source_probe_completion_per_lane=True,
        additional_Source_explicit_completion_calls=1+2*len(values),
        additional_Source_bounded_copy_and_probe_read_per_lane=True,
        preparation_probe_is_NOT_current_Native_gradient_observation=True,
        numerical_or_physical_acceptance=False)
    publish('FIRST_GRADIENT_SOURCE.json',document)
    return document


def _read_pin(pin):
    raw=Path(pin['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin['sha256']:raise ValueError('First gradient source identity changed')
    return json.loads(raw)


def bind_source_gradient_observation(program,plan,modules):
    """Prove source input by scoped actual copy ancestry, never shape alone."""
    item=plan.get('first_gradient_observation')
    if item is None:return None
    document=item['document'];pin=item['identity']
    if _read_pin(pin)!=document or document.get('contract')!=SOURCE_CONTRACT or document.get('source_backend')!='xla':
        raise ValueError('First gradient ownership must come from actual compiled source')
    if(document.get('original_raw_gradient_tensor_objects_preserved')is not True or
            document.get('additional_Source_CQ_completion')is not True or
            document.get('preparation_probe_is_NOT_current_Native_gradient_observation')is not True):
        raise ValueError('First gradient source observation scope differs')
    lineage=_read_pin(plan['original_capture']);markers={x['label']:x['next_call']for x in lineage['markers']}
    bycall={x['call_id']:x for x in lineage['events']};sequence=program['blocks']['first']
    optimizer_begin=markers['step1_optimizer_begin'];bindings=[];skip_reads=[]
    for lane in document['lanes']:
        if (lane.get('source_copy')!='tt_finetune.arena_page_copy.32x32.page0.v2'or lane.get('source_page_offset')!=0 or lane.get('probe_shape')!=[32,32]):
            raise ValueError('First gradient consumer is not its exact existing bounded copy primitive')
        prefix=lane['marker_prefix'];a,b=(markers[prefix+suffix]for suffix in('_destination_begin','_destination_end'))
        creations=[e for e in lineage['events']if a<=e['call_id']<b and e['kind'].startswith('create_')]
        if len(creations)!=1:raise ValueError('First gradient probe destination creator is not unique')
        destination=creations[0];allowed=set(destination['outputs'])
        start,end=(markers[prefix+suffix]for suffix in('_copy_begin','_copy_end'))
        scoped=[e for e in lineage['events']if start<=e['call_id']<end]
        submits=[e for e in scoped if e['kind']=='submit']
        if len(submits)!=1:raise ValueError('First gradient copy must be one actual qualified source module')
        submit=submits[0]
        for event in scoped:
            if event['call_id']>=submit['call_id']:break
            if event['kind']=='toLayout':
                if len(event['inputs'])!=1 or len(event['outputs'])!=1:raise ValueError('First gradient original input conversion is not unary')
                if set(event['inputs']).issubset(allowed):allowed.update(event['outputs'])
            elif event['kind']!='getLayout':raise ValueError('First gradient copy input crossed unexplained work')
        roots=[(port,label)for port,label in enumerate(submit['inputs'])if label not in allowed]
        if len(roots)!=1:raise ValueError('First gradient actual source argument ancestry is ambiguous')
        port,label=roots[0]
        index,operation=next((i,op)for i,op in enumerate(sequence)if op['source_call']==submit['call_id'])
        if operation['kind']!='submit'or operation['inputs'][port]!=label:
            raise ValueError('First gradient source operation binding differs')
        defined={value for op in program['blocks']['initialization']for value in op['outputs']}
        defined.update(value for op in sequence[:index]for value in op['outputs'])
        if label not in defined:raise ValueError('First gradient source is an uninitialized or future producer')
        descriptor=modules[operation['binary_id']]['programs'][operation['program']]['inputs'][port]['desc']
        memory=descriptor['layout']['memory_desc']
        if(descriptor['shape']!=lane['gradient_shape']or memory['data_type']!={'torch.bfloat16':'BFloat16','torch.float32':'Float32'}[lane['dtype']]
                or memory['tile_shape']!={'x':32,'y':32}or memory['storage_type']!='Device'):
            raise ValueError('Actual source gradient input representation differs from the recorded caller')
        read_begin,read_end=(markers[prefix+suffix]for suffix in('_probe_read_begin','_probe_read_end'))
        reads=[e for e in lineage['events']if read_begin<=e['call_id']<read_end and e['kind']=='to_host']
        if len(reads)!=1 or read_end>optimizer_begin:raise ValueError('First gradient probe is not before clipping')
        read=reads[0]
        produced=set(submit['outputs'])
        for event in lineage['events']:
            if not submit['call_id']<event['call_id']<read['call_id']:continue
            if event['kind']=='toLayout'and set(event['inputs']).issubset(produced):produced.update(event['outputs'])
        if len(read['inputs'])!=1 or read['inputs'][0]not in produced:
            raise ValueError('First gradient probe read is not descended from its actual copy output')
        read_index,read_op=next((i,op)for i,op in enumerate(sequence)if op['source_call']==read['call_id'])
        if any(set(read_op['outputs'])&set(op['inputs'])for op in sequence[read_index+1:]):
            raise ValueError('First gradient discarded HOST probe unexpectedly feeds numerical work')
        skip_reads.append(read_index)
        bindings.append(dict(**lane,source_label=label,source_event=index,source_call=submit['call_id'],
            source_input_port=port,original_input_descriptor=descriptor))
    from .native_compiler_ir import pin as source_pin
    layout_pin=source_pin(Path(plan['original_capture']['path']).parent/'STATE_LAYOUT.json')
    expected_lanes=_source_lane_metadata(_read_pin(layout_pin))
    if len(expected_lanes)!=len(bindings)or any(
            lane['dtype']!=row['dtype']or lane['parameter_names']!=row['parameter_names']
            for lane,row in zip(expected_lanes,bindings,strict=True)):
        raise ValueError('First gradient source roster omits or changes an optimizer precision lane')
    policy=dict(contract=CONTRACT,source_state_layout=layout_pin,source_observation=deepcopy(pin),body='first',lanes=bindings,
        discarded_preparation_probe_reads=skip_reads,previous_optimizer_step=document['previous_optimizer_step'],
        pending_optimizer_step=document['pending_optimizer_step'],initial_micro_step=document['initial_micro_step'],
        completed_micro_step=document['completed_micro_step'],microbatch_count=document['microbatch_count'],
        extra_snapshot_DRAM_bytes=sum(x['bytes']for x in bindings),
        extra_control_DRAM_bytes=epoch_control_bytes(len(bindings)),
        additional_total_diagnostic_DRAM_bytes=sum(x['bytes']for x in bindings)+epoch_control_bytes(len(bindings)),
        control_allocation='EXISTING_EPOCH_IO_TABLE_COUNTER_LEDGER;ALL_ALLOCATED_BEFORE_WORKSPACE_SIZING',
        control_declared_CB_bytes_per_core=12288,maximum_chunk_bytes=MAXIMUM_CHUNK,
        physical_scope='FULL_SOURCE_BOUND_PRECLIP_CONSUMER_ARENAS_INCLUDING_PADDING',
        lifetime='PRELAUNCH_ALLOCATION_THROUGH_TERMINAL_CQ_DRAIN_AND_EXPORT',
        clocks_scope='SOURCE_PROVEN_FIRST_UPDATE_WINDOW;NO_ADDITIONAL_MIDSTEP_CLOCK_READ',
        actual_allocator_and_safety_guards_unchanged=True,Source_probes_are_NOT_current_Native_words=True)
    required=program.setdefault('required_runtime_capabilities',[])
    if 'first_preclip_gradient_observation_v1'not in required:required.append('first_preclip_gradient_observation_v1')
    program['source_first_gradient_observation']=policy
    return policy


def bind_first_gradient_audit(program):
    from .native_initial_audit import _clock
    source=program.get('source_first_gradient_observation')
    if not isinstance(source,dict)or source.get('contract')!=CONTRACT:
        raise ValueError('First gradient audit requires an explicitly observed source boundary; reprepare with diagnostics')
    previous,micro=_clock(program)
    if source['previous_optimizer_step']!=previous or source['initial_micro_step']!=micro or source['pending_optimizer_step']!=previous+1:
        raise ValueError('First gradient observation source clocks differ from actual invocation')
    observations=program.get('body_loss_observations',{}).get('first')
    count=len(observations)if observations is not None else 1
    if source['microbatch_count']!=count or source['completed_micro_step']!=micro+count:
        raise ValueError('First gradient first-update accumulation/microclock scope differs')
    _read_pin(source['source_observation'])
    from .native_initial_audit import _pin
    if source['source_state_layout']!=_pin(program):raise ValueError('First gradient original state layout differs')
    expected=_source_lane_metadata(_read_pin(source['source_state_layout']))
    if len(expected)!=len(source['lanes'])or any(a['dtype']!=b['dtype']or a['parameter_names']!=b['parameter_names']
            for a,b in zip(expected,source['lanes'],strict=True)):
        raise ValueError('First gradient policy does not cover all original typed parameters')
    program['public_first_gradient_audit']=deepcopy(source)
    return program['public_first_gradient_audit']


def stream_first_gradient_digests(directory,program,*,chunk_bytes=MAXIMUM_CHUNK):
    """Read actual Native snapshots with bounded unsigned-word operations.

    Full physical finiteness is reported only after every declared lane byte
    is read. Nonfinite failures preserve complete raw evidence and counts.
    Nonzero scope is the physical packed arena, explicitly including padding.
    """
    import numpy as np
    if type(chunk_bytes)is not int or not 4096<=chunk_bytes<=MAXIMUM_CHUNK or chunk_bytes%4096:
        raise ValueError('First gradient reader needs bounded full source tiles')
    policy=program.get('public_first_gradient_audit');expected=deepcopy(program)
    if policy is None or bind_first_gradient_audit(expected)!=policy:
        raise ValueError('First gradient snapshot was not explicitly requested')
    root=Path(directory);path=root/'NATIVE_STEP_WORDS.bin.FIRST_GRADIENTS.json'
    if path.is_symlink():raise ValueError('First gradient receipt cannot redirect its authority')
    with path.open('rb')as stream:
        if os.fstat(stream.fileno()).st_size>4*1024*1024:raise ValueError('First gradient receipt is unexpectedly large')
        receipt=json.load(stream)
    if(receipt.get('contract')!=CONTRACT or receipt.get('policy')!=policy
            or receipt.get('full_physical_word_export')is not True
            or receipt.get('all_snapshot_words_prelaunch_poisoned')is not True
            or receipt.get('source_preparation_probe_words_NOT_current_Native_observation')is not True
            or receipt.get('no_HOST_interstep_numerical_coordination_added')is not True
            or receipt.get('additional_device_snapshot_bytes')!=policy['extra_snapshot_DRAM_bytes']
            or receipt.get('actual_control_owner_bytes')!=policy['extra_control_DRAM_bytes']
            or receipt.get('additional_total_diagnostic_DRAM_bytes')!=policy['additional_total_diagnostic_DRAM_bytes']
            or receipt.get('all_diagnostic_owners_allocated_before_workspace_sizing')is not True):
        raise ValueError('First gradient actual Native receipt differs from its source-bound observation')
    records=receipt.get('lanes')
    if not isinstance(records,list)or len(records)!=len(policy['lanes']):
        raise ValueError('First gradient observation omits an actual precision lane')
    rows=[]
    for source,record in zip(policy['lanes'],records,strict=True):
        lane=source['lane'];dtype=source['dtype'];width=2 if dtype=='torch.bfloat16'else 4
        filename=f'NATIVE_STEP_WORDS.bin.FIRST_GRADIENT.lane_{lane}.bin'
        extent=source['bytes'];layout='TILE32_FACE16_BF16_WORDS'if width==2 else'TILE32_FACE16_FP32_WORDS'
        if(record.get('lane')!=lane or record.get('source_label')!=source['source_label']
                or record.get('shape')!=source['gradient_shape']or record.get('dtype')!=dtype
                or record.get('parameter_names')!=source['parameter_names']or record.get('bytes')!=extent
                or record.get('itemsize')!=width or record.get('physical_page_bytes')!=width*1024
                or record.get('layout')!=layout or record.get('file')!=filename
                or record.get('observed_current_Native_first_update_before_clipping')is not True
                or record.get('observed_after_real_terminal_CQ_completion')is not True):
            raise ValueError('First gradient lane has a different type, source owner or completion')
        file=root/filename
        if file.is_symlink():raise ValueError('First gradient words cannot redirect their authority')
        raw_hash=hashlib.sha256();canonical_hash=hashlib.sha256()
        counts=dict(physical_words=0,nonfinite_words=0,magnitude_nonzero_words=0,positive_zero_words=0,negative_zero_words=0)
        with file.open('rb')as stream:
            before=os.fstat(stream.fileno())
            if before.st_size!=extent:raise ValueError('First gradient full physical export is truncated or has trailing words')
            at=0
            while at<extent:
                data=stream.read(min(chunk_bytes,extent-at))
                if not data or len(data)% (width*1024):raise ValueError('First gradient word stream changed or lost tile alignment')
                raw_hash.update(data);words=np.frombuffer(data,dtype='<u2'if width==2 else'<u4')
                sign=0x8000 if width==2 else 0x80000000;exponent=0x7f80 if width==2 else 0x7f800000
                zero=(words&(sign-1))==0
                counts['physical_words']+=len(words)
                counts['nonfinite_words']+=int(np.count_nonzero((words&exponent)==exponent))
                counts['magnitude_nonzero_words']+=int(np.count_nonzero(~zero))
                counts['positive_zero_words']+=int(np.count_nonzero(zero&((words&sign)==0)))
                counts['negative_zero_words']+=int(np.count_nonzero(zero&((words&sign)!=0)))
                canonical=words.reshape(-1,2,2,16,16).transpose(0,1,3,2,4).reshape(-1,32)
                canonical_hash.update(memoryview(canonical).cast('B'));at+=len(data)
            after=os.fstat(stream.fileno())
            if(before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
                raise ValueError('First gradient physical words changed during read')
        if(record.get('physical_word_counts')!=counts or record.get('all_physical_words_finite')!=(counts['nonfinite_words']==0)
                or record.get('any_magnitude_nonzero_word')!=(counts['magnitude_nonzero_words']>0)):
            raise ValueError('First gradient physical bit counts disagree with actual streamed words')
        rows.append(dict(lane=lane,dtype=dtype,shape=source['gradient_shape'],physical_bytes=extent,
            raw_sha256=raw_hash.hexdigest(),source_packed_word_sha256=canonical_hash.hexdigest(),
            physical_word_counts=counts,finite=counts['nonfinite_words']==0,
            physical_any_nonzero=counts['magnitude_nonzero_words']>0))
    finite=all(row['finite']for row in rows)
    return dict(status='COMPLETED_ACTUAL_NATIVE_FIRST_PRECLIP_PHYSICAL_GRADIENTS'if finite else'OBSERVED_NONFINITE_FIRST_PRECLIP_PHYSICAL_GRADIENTS',
        contract=CONTRACT,previous_optimizer_step=policy['previous_optimizer_step'],
        pending_optimizer_step=policy['pending_optimizer_step'],completed_micro_step=policy['completed_micro_step'],
        lanes=rows,finite=finite,physical_any_nonzero=any(row['physical_any_nonzero']for row in rows),
        scope='ALL_PHYSICAL_PACKED_RAW_GRADIENT_WORDS_INCLUDING_PADDING;NOT_A_LOGICAL_NONZERO_CLASSIFIER',
        maximum_read_chunk_bytes=chunk_bytes,full_gradient_HOST_tensor_materialized=False,
        additional_snapshot_DRAM_bytes=policy['extra_snapshot_DRAM_bytes'],
        additional_control_DRAM_bytes=receipt['actual_control_owner_bytes'],
        additional_total_diagnostic_DRAM_bytes=receipt['additional_total_diagnostic_DRAM_bytes'],
        no_HOST_interstep_numerical_coordination_added=True,
        source_preparation_probe_is_NOT_current_Native_observation=True,
        independent_numerical_acceptance=False)
