"""Cold source capture to the existing Native structural compiler."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import ctypes, hashlib, json, math

from .structural import read,pin,normalize,compile_program,emit,initializer_role
from tt_finetune.runtime.native_counter_resource import prepare_counter


def post_optimizer_initializer_allowed(typed, *, optimizer_data=False):
    # Dynamic AdamW may create its completed DPS output destination here.
    # initializer_role already verifies every identity/sentinel word. This
    # grants no admission to arbitrary nonzero HOST optimizer inputs.
    return (typed['role']=='EXACT_ORIGINAL_HOST_ZERO_INITIALIZER'
            or (optimizer_data and typed['role']=='DENSE_DESTINATION_IDENTITY_V1'))


def evaluation_initializer_role(payload,raw,*,fixed_inputs):
    """Only actual frozen lookups and existing literal initializer protocols.

    Evaluation coefficients and RNG metadata are declared input ports, never
    admitted here as arbitrary nonzero HOST initializer exemptions.
    """
    allowed=[row for row in fixed_inputs if row['shape']==payload['shape']
        and row['sha256']==hashlib.sha256(raw).hexdigest()]
    if allowed:
        return dict(role='ORIGINAL_ONE_SHOT_FROZEN_INPUT_LOOKUP',bytes_verified=len(raw),source_producer=allowed[0])
    return initializer_role(payload,raw)


def input_preparation_end(markers,step,lookup_conversion_call,*,post_return_transport=None):
    """Keep typed scalar preparation out of numerical head/loss discovery.

    G>1's overall return occurs after its last microbatch. Only the actual
    first microbatch's return is an appropriate boundary for this region.
    This labels existing instructions; it neither removes nor reorders them.
    """
    result=markers.get(f'step{step}_micro0_input_prepare_return',lookup_conversion_call+1)
    if result<=lookup_conversion_call and post_return_transport is not None:
        proof=post_return_transport
        assert (proof['contract']in('SOURCE_LITERAL_POST_PREPARE_LOOKUP_CONVERSION_V1',
                                   'SOURCE_LITERAL_POST_PREPARE_LOOKUP_CONVERSION_V2')
            and proof['original_prepare_return']==result and proof['conversion_call']==lookup_conversion_call
            and (proof['only_metadata_before_literal_conversion']is True
                 or proof.get('original_source_schedule_preserved')is True)), 'UNPROVEN_POST_PREPARE_LOOKUP_TRANSPORT'
        result=lookup_conversion_call+1
    assert type(result)is int and result>lookup_conversion_call,'SOURCE_INPUT_RETURN_PRECEDES_LOOKUP'
    next_micro=markers.get(f'step{step}_micro1_input_prepare_begin')
    assert next_micro is None or result<=next_micro,'SOURCE_FIRST_INPUT_RETURN_CROSSES_MICROBATCH'
    return result


def post_prepare_lookup_transport(markers,step,lookup,conversion,events):
    """Locate the literal input conversion in the original Source schedule.

    Require the actual typed dynamic creator and literal conversion, with only
    metadata or original device operations between the callback and conversion.
    Parameter refreshes belong to the ordinary compiled body, not the input
    producer proof. They remain in their original order; no operation is moved,
    removed or treated as an identity. HOST creators/readbacks stay excluded.
    """
    end=markers.get(f'step{step}_micro0_input_prepare_return')
    call=conversion['source_call']
    if end is None or end>call:return None
    assert (lookup.get('dynamic_role')=='token_lookup_rows'and lookup['source_call']<end
        and len(lookup['outputs'])==1 and conversion['kind']=='toLayout'
        and conversion['inputs']==lookup['outputs']),'POST_PREPARE_LOOKUP_NOT_ACTUAL_SOURCE_PORT'
    interval=[event for event in events if end<=event['call_id']<=call]
    assert (interval and interval[-1]['kind']=='toLayout'and interval[-1]['call_id']==call
        and interval[-1]['inputs']==lookup['outputs']
        and all(event['kind']in('getLayout','toLayout','submit')for event in interval[:-1])), 'POST_PREPARE_LOOKUP_UNREPRESENTED_HOST_BOUNDARY'
    metadata_only=all(event['kind']=='getLayout'and not event['inputs']and not event['outputs']for event in interval[:-1])
    result=dict(contract=('SOURCE_LITERAL_POST_PREPARE_LOOKUP_CONVERSION_V1'if metadata_only
                          else'SOURCE_LITERAL_POST_PREPARE_LOOKUP_CONVERSION_V2'),
        source_creator=lookup['source_call'],source_wrapper=lookup['outputs'][0],
        original_prepare_return=end,conversion_call=call,
        original_conversion=conversion,only_metadata_before_literal_conversion=metadata_only,
        conversion_preserved_NOT_alias_or_identity_credit=True)
    if not metadata_only:
        result.update(original_source_schedule_preserved=True,
            original_device_operation_calls=[event['call_id']for event in interval[:-1]
                                             if event['kind']in('toLayout','submit')])
    return result


def source_plan(directory,*,source,model,geometry,steps=5):
    directory=Path(directory);observation=read(directory/'LINEAGE.json')
    assert observation['schema']=='experimental_public_HOST_boundary_payload_lineage_v1'
    assert not any(observation[k]for k in ('recording_failed','captures_device_intermediate_payloads','retains_runtime_tensor_handles','adds_waits_readbacks_or_numerical_operations','trace_replay'))
    request=read(source["path"])
    initial_step=request.get("initial_optimizer_step",0)
    events=observation['events'];assert[e['call_id']for e in events]==list(range(len(events)))
    from tt_finetune.runtime.native_capture_validation import validate
    words=directory/'binaries/HOST_BOUNDARY_WORDS.bin'
    events,_,_,_=validate(observation,words.stat().st_size)
    from tt_finetune.runtime.native_update_windows import validate_windows,captured_update_steps
    window_path=directory/'UPDATE_WINDOWS.json'
    windows=None
    if window_path.is_file():
        import torch
        count=len(torch.load(directory/'batches.pt',map_location='cpu',weights_only=True))
        windows=validate_windows(read(window_path),frame_count=count,steps=steps)
    evaluation_path=directory/'EVALUATION_CAPTURE.json'
    evaluation=read(evaluation_path) if evaluation_path.is_file() else None
    event_evaluation=request.get('source_evaluation_events')is not None
    if bool(request.get('source_evaluation_events')if event_evaluation else request.get('terminal_evaluation')) != bool(evaluation):
        raise ValueError('Source evaluation request and capture differ')
    if evaluation is not None:
        expected=request['source_evaluation_events'if event_evaluation else'terminal_evaluation']
        if evaluation.get('frames')!=expected:raise ValueError('Source held-out identity/policy differs from its sealed request')
    schedule=captured_update_steps(events,observation['markers'],steps=steps,windows=windows,
                                   evaluation=evaluation)
    images=[]
    for image in observation['immutable_binaries']:
        path=directory/'binaries'/image['filename'];assert path.stat().st_size==image['bytes']
        images.append(dict(binary_id=image['binary_id'],**pin(path)))
    assert all(e['binary_id']in {b['binary_id']for b in images}for e in events if e['kind']in('submit','getLayout'))
    result=dict(schema='experimental_HOST_initialized_runtime_training_program_v1',source=source,model=model,geometry=geometry,
                source_training_steps=steps,steps=schedule,events=events,binaries=images,HOST_boundary_word_file=str(words),
                original_capture=pin(directory/'LINEAGE.json'),unobserved_producers=0,trace_replay=False,numerical_programs_modified=False,
                initial_optimizer_step=initial_step,resume_identity=request.get("resume_identity"))
    if windows is not None:
        result['optimizer_update_windows']=dict(document=read(window_path),identity=pin(window_path))
    if evaluation is not None:
        result['source_evaluations'if event_evaluation else'terminal_evaluation']=dict(document=evaluation,identity=pin(evaluation_path))
    from tt_finetune.runtime.native_qualified_sdk_repairs import descriptor_for_container
    repair=descriptor_for_container(request) or request.get('experimental_sdk_descriptor_repair')
    if repair is not None:
        from tt_finetune.runtime.native_sdk_descriptor_repair import load
        load(repair);result['source_sdk_descriptor_repair']=repair
    module_input_path=directory/'EVOLVING_INPUT.json'
    if module_input_path.is_file():
        from tt_finetune.runtime.native_module_inputs import validate_document
        if (directory/'LOOKUP.json').exists():
            raise ValueError('Actual evolving module input cannot also claim a frozen HOST lookup')
        result['source_evolving_module_input']=dict(document=validate_document(read(module_input_path)),identity=pin(module_input_path))
    gradient_path=directory/'FIRST_GRADIENT_SOURCE.json'
    if gradient_path.is_file():
        if request.get('first_gradient_observation')is not True:
            raise ValueError('Unrequested first gradient Source observation cannot change numerical preparation')
        result['first_gradient_observation']=dict(document=read(gradient_path),identity=pin(gradient_path))
    elif request.get('first_gradient_observation',False):
        raise ValueError('Requested first gradient Source observation is missing')
    frozen_path=directory/'FROZEN_PARAMETERS.json'
    if frozen_path.is_file():
        result['source_frozen_parameters']=dict(document=read(frozen_path),identity=pin(frozen_path))
    return result


def _literal_source_row_index(payload, raw, *, shape):
    """Validate an immutable source HOST index constant, preserve its literal.

    This is NOT a runtime position port or a replacement numerical producer.
    Source preparation may create its zero-based B/S indices after the actual
    batch ID/mask/label uploads. Every original byte and original instruction
    remains in the Native program. Other integer creators remain unqualified.
    """
    import torch
    b,s=shape
    if (payload.get('data_type_enum')!=14 or payload.get('itemsize')!=8
            or payload.get('shape')!=[b,s] or payload.get('stride')!=[s,1]
            or payload.get('bytes')!=b*s*8 or len(raw)!=b*s*8):
        raise ValueError('Source implicit row-index constant changed its actual typed B/S layout')
    actual=torch.frombuffer(bytearray(raw),dtype=torch.int64).reshape(b,s)
    expected=torch.arange(s,dtype=torch.int64).reshape(1,s).expand(b,s)
    if not torch.equal(actual,expected):
        raise ValueError('Source implicit integer creator is not its literal zero-based row index')
    return dict(role='EXACT_ORIGINAL_HOST_ROW_ARANGE_CONSTANT_V1',
        bytes_verified=len(raw),sha256=hashlib.sha256(raw).hexdigest(),shape=[b,s],
        original_HOST_literal_and_instruction_preserved=True,
        runtime_position_or_training_value_oracle=False)


def _bind_micro_ports(plan,batch,lookup,position_owner,source,*,step,micro,begin,end,excluded=()):
    import torch
    if 'source_evolving_module_input'in plan:
        from tt_finetune.runtime.native_module_inputs import validate_document
        validate_document(plan['source_evolving_module_input']['document'])
        if lookup is not None:raise ValueError('Evolving source input must not receive a HOST frozen lookup')
        roles=('input_ids','attention_mask','labels')
        values=(batch['input_ids'],batch['attention_mask'],batch['labels'])
    else:
        if lookup is None:raise ValueError('Historical frozen source input needs its original lookup table')
        roles=('token_lookup_rows','input_ids','attention_mask','labels')
        values=(torch.nn.functional.embedding(batch['input_ids'],lookup),batch['input_ids'],batch['attention_mask'],batch['labels'])
    for role in ('position_ids','attention_context'):
        if role in batch:roles+=(role,);values+=(batch[role],)
    if position_owner is not None:
        roles+=position_owner.roles
        values+=tuple(position_owner.for_positions(batch['position_ids']).values())
    creators=[e for e in plan['events']if begin<=e['call_id']<end and e['kind'].startswith('create_')and e['call_id']not in excluded]
    integers=[e for e in creators if e['data_type_enum']==14]
    integer_roles=[key for key,value in batch.items()if value.dtype==torch.int64]
    expected={'input_ids','attention_mask','labels'}|({'position_ids'}if'position_ids'in batch else set())
    assert set(integer_roles)==expected and len(integers)>=len(integer_roles)
    # The actual data uploads are ordered by the original prepared frame.
    # An actual source module may then create its default zero-based row
    # indices. Keep that immutable literal; never fabricate a dynamic field.
    extra=integers[len(integer_roles):]
    if extra:
        if ('source_evolving_module_input'not in plan or 'position_ids'in batch
                or len(extra)!=1):
            raise ValueError('Unrepresented source integer creator beyond the actual data ports')
        event,=extra;payload,=event['host_payloads']
        source.seek(payload['offset']);raw=source.read(payload['bytes'])
        proof=_literal_source_row_index(payload,raw,shape=tuple(batch['input_ids'].shape))
        receipt=dict(step=step,micro=micro,creator_call=event['call_id'],**proof)
        constants=plan.setdefault('original_literal_integer_initializers',{})
        previous=constants.setdefault(str(event['call_id']),receipt)
        if previous!=receipt:raise ValueError('Source integer constant belongs to conflicting microbatch owners')
        integers=integers[:len(integer_roles)]
    ports=[];selected=set()
    for role,value in zip(roles,values,strict=True):
        raw=value.contiguous().view(torch.uint8).numpy().tobytes();matches=[]
        candidates=([integers[integer_roles.index(role)]]if role in integer_roles else creators)
        for event in candidates:
            payload=event['host_payloads'][0]
            code={torch.float32:0,torch.bfloat16:2,torch.int32:12,torch.int64:14}[value.dtype]
            if (payload['shape']!=list(value.shape)or payload['itemsize']!=value.element_size()
                    or payload['data_type_enum']!=code or payload['stride']!=list(value.contiguous().stride())):continue
            source.seek(payload['offset']);expected_words=source.read(payload['bytes'])
            if raw==expected_words:matches.append(event)
        assert len(matches)==1,(step,micro,role,'AMBIGUOUS_OR_DIFFERENT_SOURCE_INPUT',len(matches))
        event,=matches;payload=event['host_payloads'][0];selected.add(event['call_id'])
        ports.append(dict(role=(role if micro==0 else f'micro{micro}.'+role),
            creator_call=event['call_id'],wrapper=event['outputs'][0],
            **{k:payload[k]for k in('shape','stride','itemsize','data_type_enum','bytes')},
            expected_HOST_bytes_sha256=hashlib.sha256(raw).hexdigest()))
    return ports,selected


def bind_real_ports(plan,frames,lookup,fixed_inputs=(),position_inputs=None,optimizer_inputs=None,ordinal_inputs=None,
                    *, metadata=None):
    from tt_finetune.runtime.native_update_windows import UpdateWindow,validate_windows
    position_owner=None
    if position_inputs is not None:
        from tt_finetune.runtime.native_position_inputs import FrozenPositionInputs
        position_owner=FrozenPositionInputs(position_inputs)
    declared=plan.get('optimizer_update_windows')
    windows=(validate_windows(declared['document'],frame_count=len(frames),steps=len(plan['steps']))
        if declared is not None else tuple(UpdateWindow(i,0,(i-1,))for i in range(1,len(frames)+1)))
    markers={x['label']:x['next_call']for x in read(plan['original_capture']['path'])['markers']}
    # The original emitter already owns literal, first-use HOST initialization.
    # Keep that scope separate from recurrent data/RNG/optimizer inputs. In
    # particular, never turn a value produced after a numerical readback into
    # a saved initialization value. The emitter checks first/cycle membership.
    first_begin=markers['step1_input_prepare_begin']
    first_optimizer=markers['step1_optimizer_begin']
    first_readback=min((event['call_id']for event in plan['events']
        if first_begin<=event['call_id']<first_optimizer and event['kind']=='to_host'),
        default=first_optimizer)
    optimizer_document=None
    if optimizer_inputs is not None:
        from tt_finetune.runtime.native_optimizer_inputs import CONTRACT
        if pin(optimizer_inputs['path'])!=optimizer_inputs:raise ValueError('Source optimizer input receipt changed')
        optimizer_document=read(optimizer_inputs['path'])
        if optimizer_document['contract']!=CONTRACT:raise ValueError('Unknown source optimizer data contract')
        plan.update(optimizer_data_inputs=optimizer_inputs,optimizer_data_contract=CONTRACT)
    ordinal_document=None
    if ordinal_inputs is not None:
        if pin(ordinal_inputs['path'])!=ordinal_inputs:raise ValueError('Original ordinal source receipt changed')
        ordinal_document=read(ordinal_inputs['path'])
        from tt_finetune.runtime.native_ordinal_inputs import validate_source_frames
        validate_source_frames(plan,ordinal_document,windows,frames)
        plan['ordinal_inputs']=ordinal_inputs
    from tt_finetune.runtime.native_threefry_inputs import source_fields
    threefry_frames=source_fields(plan,windows,markers)
    from tt_finetune.runtime.native_splitmix_inputs import source_fields as splitmix_source_fields
    splitmix_frames=splitmix_source_fields(plan,windows,markers,metadata=metadata or {})
    rows=[];initializers=[]
    with Path(plan['HOST_boundary_word_file']).open('rb')as source:
        event_frames=[];evaluation_creators=set()
        if 'source_evaluations'in plan:
            receipt=plan['source_evaluations']['document'];eval_identity=receipt['frames']
            if pin(eval_identity['path'])!={key:eval_identity[key]for key in ('path','sha256')}:
                raise ValueError('Source evaluation event frames changed before binding')
            import torch
            actual=torch.load(eval_identity['path'],map_location='cpu',weights_only=True)
            for evaluation in receipt['events']:
                for batch in evaluation['batches']:
                    index=batch['frame']
                    stochastic=[];stochastic_used=set()
                    if ordinal_document is not None:
                        from tt_finetune.runtime.native_ordinal_inputs import bind_evaluation_source_fields
                        stochastic,stochastic_used=bind_evaluation_source_fields(plan,source,ordinal_document,
                            evaluation['state']['before']['dropout'],sequence=int(actual[index]['input_ids'].shape[1]),
                            begin=batch['forward'][0],end=batch['readback'][1])
                    ports,used=_bind_micro_ports(plan,actual[index],lookup,position_owner,source,
                        step='evaluation_event',micro=0,
                        begin=batch['input_prepare'][0],end=batch['input_prepare'][1],excluded=stochastic_used)
                    if used&stochastic_used:raise ValueError('Evaluation stochastic and data creators overlap')
                    ports.extend(stochastic);used.update(stochastic_used)
                    if evaluation_creators.intersection(used):raise ValueError('Evaluation creators belong to two source events')
                    typed_ports=[dict(port,role=f"evaluation.frame{index}."+port['role'])for port in ports]
                    event_frames.append(dict(event_id=evaluation['event_id'],after_local_updates=evaluation['after_local_updates'],
                        reason=evaluation['reason'],frame=index,ports=typed_ports,
                        geometry=dict(R=plan['geometry']['R'],B=int(actual[index]['input_ids'].shape[0]),S=int(actual[index]['input_ids'].shape[1])),
                        forward=batch['forward'],readback=batch['readback'],scalar_readback_call=batch['scalar_readback_call']))
                    evaluation_creators.update(used)
                for event in plan['events']:
                    if not(evaluation['begin_call']<=event['call_id']<evaluation['end_call']
                            and event['kind'].startswith('create_')):continue
                    if event['call_id']not in evaluation_creators:
                        payload=event['host_payloads'][0];source.seek(payload['offset']);raw=source.read(payload['bytes'])
                        try:
                            original=plan.get('original_literal_integer_initializers',{}).get(str(event['call_id']))
                            typed=(_literal_source_row_index(payload,raw,shape=tuple(original['shape']))
                                if original is not None else evaluation_initializer_role(payload,raw,fixed_inputs=fixed_inputs))
                        except AssertionError as error:
                            raise ValueError('Source evaluation has an unrepresented HOST creator at '+str(event['call_id']))from error
                        initializers.append(dict(step=evaluation['after_local_updates']+1,
                            creator_call=event['call_id'],phase='EVALUATION_SOURCE_CREATOR',**typed))
                        evaluation_creators.add(event['call_id'])
        for window in windows:
            step=window.update
            begin=markers[f'step{step}_input_prepare_begin'];end=markers[f'step{step}_optimizer_begin']
            finish=markers.get(f'step{step+1}_input_prepare_begin',
                markers.get('terminal_eval_begin',markers['public_worker_return_after_final_save']))
            if 'source_evaluations'in plan:
                finish=(plan['steps'][step]['begin_call']if step<len(plan['steps'])else
                    next((event['begin_call']for event in plan['source_evaluations']['document']['events']
                        if event['after_local_updates']==len(plan['steps'])),finish))
            selected=set();ports=[];intervals=[];geometries=[]
            for micro,index in enumerate(window.frame_indices):
                prefix=f'step{step}_micro{micro}_input_prepare'
                own_begin=markers.get(prefix+'_begin',begin)
                own_end=markers.get(prefix+'_return',end)
                if window.divisor>1 and (prefix+'_begin'not in markers or prefix+'_return'not in markers):
                    raise ValueError('Accumulated input needs every actual microbatch preparation boundary')
                if not begin<=own_begin<=own_end<=end:
                    raise ValueError('Microbatch input preparation escaped its optimizer window')
                if intervals and own_begin<intervals[-1][1]:
                    raise ValueError('Microbatch input preparation order changed')
                extra=[];bound=set()
                if threefry_frames is not None:
                    stochastic=threefry_frames[step]
                    extra.extend(stochastic)
                    bound.update(row['creator_call']for row in stochastic)
                if optimizer_document is not None:
                    from tt_finetune.runtime.native_optimizer_inputs import bind_source_fields
                    extra,bound=bind_source_fields(plan,source,optimizer_document,markers,step=step,micro=micro)
                    if any(not own_begin<=call<own_end for call in bound):
                        raise ValueError('Optimizer source inputs escaped their actual microbatch preparation')
                if ordinal_document is not None:
                    from tt_finetune.runtime.native_ordinal_inputs import bind_source_fields as bind_ordinal_fields
                    stochastic_end=(markers[f'step{step}_micro{micro+1}_input_prepare_begin']
                                    if micro+1<window.divisor else end)
                    stochastic,ordinal_bound=bind_ordinal_fields(plan,source,ordinal_document,
                        step=step,micro=micro,begin=own_begin,end=stochastic_end,excluded=bound)
                    extra.extend(stochastic);bound.update(ordinal_bound)
                if splitmix_frames is not None:
                    stochastic=splitmix_frames[step]
                    splitmix_calls={row['creator_call']for row in stochastic}
                    if splitmix_calls & bound:
                        raise ValueError('SplitMix inputs overlap another Source input owner')
                    extra.extend(stochastic);bound.update(splitmix_calls)
                current,used=_bind_micro_ports(plan,frames[index],lookup,position_owner,source,
                    step=step,micro=micro,begin=own_begin,end=own_end,excluded=bound)
                current.extend(extra);used.update(bound)
                if selected.intersection(used):raise ValueError('Source input creator belongs to two microbatches')
                selected.update(used);ports.extend(current);intervals.append((own_begin,own_end))
                geometries.append(list(frames[index]['input_ids'].shape))
            for event in plan['events']:
                if not(begin<=event['call_id']<finish and event['kind'].startswith('create_')
                        and event['call_id']not in selected and event['call_id']not in evaluation_creators):continue
                payload=event['host_payloads'][0];source.seek(payload['offset']);raw=source.read(payload['bytes'])
                try:
                    allowed=[x for x in fixed_inputs if any(a<=event['call_id']<b for a,b in intervals)
                        and x['shape']==payload['shape']and x['sha256']==hashlib.sha256(raw).hexdigest()]
                    threefry_tag=plan.get('original_threefry_initializers',{}).get(str(event['call_id']))
                    if threefry_tag is not None:
                        if (step!=1 or payload['data_type_enum']!=12
                                or hashlib.sha256(raw).hexdigest()!=threefry_tag['sha256']):
                            raise ValueError('Original ThreeFry destination initializer changed')
                        typed=threefry_tag
                    elif allowed:
                        typed=dict(role='ORIGINAL_ONE_SHOT_FROZEN_INPUT_LOOKUP',bytes_verified=len(raw),source_producer=allowed[0])
                    else:
                        from tt_finetune.runtime.native_frozen_parameters import frozen_parameter_initializer
                        typed=frozen_parameter_initializer(plan.get('source_frozen_parameters',{}).get('document'),event,payload,raw)
                        if typed is None:
                            original=plan.get('original_literal_integer_initializers',{}).get(str(event['call_id']))
                            if original is not None:
                                typed=_literal_source_row_index(payload,raw,shape=tuple(original['shape']))
                                if typed!={key:value for key,value in original.items()
                                           if key not in('step','micro','creator_call')}:
                                    raise ValueError('Source immutable integer literal changed after port binding')
                            else:typed=initializer_role(payload,raw)
                except AssertionError as error:
                    if (step==1 and first_begin<=event['call_id']<first_readback
                            and payload['data_type_enum']in(0,2)):
                        from .structural import original_host_initializer
                        literal=original_host_initializer(payload,raw)
                        typed=dict(role='ORIGINAL_FIRST_SOURCE_HOST_LITERAL',
                            bytes_verified=literal['bytes'],sha256=literal['sha256'],
                            original_HOST_literal_and_instruction_preserved=True)
                    else:
                        raise ValueError(f"Unrepresented source HOST creator at step {step}, call {event['call_id']}; preserve capture for a typed producer correction") from error
                if event['call_id']>=end:
                    assert post_optimizer_initializer_allowed(typed,optimizer_data=optimizer_document is not None)
                initializers.append(dict(step=step,creator_call=event['call_id'],phase='ORIGINAL_SOURCE_CREATOR',**typed))
            row=dict(step=step,ports=ports)
            if declared is not None and declared['document']['gradient_accumulation_steps']>1:
                row['microbatch_geometries']=geometries
                row['loss_divisor']=window.divisor
            rows.append(row)
        evaluation_frames=[]
        if 'terminal_evaluation' in plan:
            receipt=plan['terminal_evaluation']['document']
            eval_identity=receipt['frames']
            if pin(eval_identity['path'])!={key:eval_identity[key] for key in ('path','sha256')}:
                raise ValueError('Held-out source frames changed before port binding')
            import torch
            actual=torch.load(eval_identity['path'],map_location='cpu',weights_only=True)
            for row in receipt['batches']:
                index=row['frame']
                ports,_=_bind_micro_ports(plan,actual[index],lookup,position_owner,source,
                    step='terminal_evaluation',micro=0,
                    begin=row['input_prepare'][0],end=row['input_prepare'][1])
                evaluation_frames.append(dict(frame=index,ports=ports,
                    geometry=dict(R=plan['geometry']['R'],B=int(actual[index]['input_ids'].shape[0]),
                                  S=int(actual[index]['input_ids'].shape[1])),
                    forward=row['forward'],readback=row['readback'],
                    scalar_readback_call=row['scalar_readback_call']))
    plan.update(dynamic_HOST_port_frames=rows,dynamic_HOST_values_must_be_supplied=True,verify_supplied_HOST_port_bytes=False,
                defer_output_word_validation_until_after_execution=True,diagnostic_per_step_allocator_probes=False)
    result=dict(frames=rows,verified_original_HOST_initializers=initializers)
    if event_frames:
        plan['dynamic_evaluation_event_frames']=event_frames
        result['evaluation_event_frames']=event_frames
    if evaluation_frames:
        plan['dynamic_evaluation_port_frames']=evaluation_frames
        result['evaluation_frames']=evaluation_frames
    if declared is not None and declared['document']['gradient_accumulation_steps']>1:
        result['gradient_accumulation_steps']=declared['document']['gradient_accumulation_steps']
    return result


def source_input_prelude(program,plan,block="first"):
    """Prove original device position preprocessing before frozen token gather.

    This annotation covers the actual input callback. Later parameter refreshes
    remain ordinary Source body instructions, with their existing state owners.
    No operation is removed/reordered. All initializer bytes are source-pinned;
    no optimizer/activation root or undeclared HOST computation is admitted as
    an input-only producer.
    """
    if 'source_evolving_module_input'in plan:
        from tt_finetune.runtime.native_module_inputs import input_boundary
        return input_boundary(program,plan,block)[3]
    seq=program['blocks'][block]
    if block in program.get('body_source_update',{}):
        step=program['body_source_update'][block]
        markers={row['label']:row['next_call']for row in read(plan['original_capture']['path'])['markers']}
        begin=markers[f'step{step}_input_prepare_begin']
        seq=[op for op in seq if op['source_call']>=begin]
    lookup,=[op for op in seq if op.get('dynamic_role')=='token_lookup_rows']
    root,=lookup['outputs']
    boundary=next(i for i,op in enumerate(seq)if op['kind']=='toLayout'and op['inputs']==[root])
    prefix=seq[:boundary+1]
    if block in program.get('body_source_update',{}):
        end=markers.get(f'step{step}_micro0_input_prepare_return',
                        markers[f'step{step}_input_prepare_return'])
        prefix=[op for op in prefix if op['source_call']<end]
    submits=[op for op in prefix if op['kind']=='submit']
    if not submits:return None
    if plan.get('optimizer_data_contract')or any(op.get('dynamic_role','').startswith('ordinal_site_')for op in prefix):
        return source_optimizer_input_prelude(program,plan,prefix,lookup)
    origin=Path(plan['original_capture']['path']).parent/'DYNAMIC_ROTARY_INPUT.json'
    if not origin.is_file():
        # Some original Source owners refresh the packed parameter views
        # before publishing the frozen embedding input. This is ordinary
        # numerical work, not a rotary/input-only producer. Keep its original
        # instructions and full state owners; grant no data-producer credit.
        return source_numerical_state_prelude(program,plan,block,prefix)
    observed=read(origin)
    plans=(observed['geometries']if observed.get('contract')=='PREPLANNED_ACTUAL_FROZEN_ROTARY_GEOMETRIES_V1'else[observed])
    assert plans and all(item['contract']=='ACTUAL_FROZEN_TT_MODULE_DYNAMIC_POSITION_INPUT_V1'
        and item['runtime_position_port']is True and item['CPU_trig_selected']is False for item in plans), 'UNQUALIFIED_DEVICE_INPUT_PRODUCER'
    buffers=[buffer for item in plans for buffer in item['actual_frozen_buffers'].values()]
    events={root:e for e in plan['events']for root in e['outputs']}
    allowed=set();position_roots=set();frozen_roots=set();frozen_views=set();producer_calls=[];position_dependencies=set();position_used=False
    def frozen(root):
        event=events.get(root)
        if event is not None and event['kind']=='toLayout'and len(event['inputs'])==1:
            frozen(event['inputs'][0]);frozen_views.add(root);allowed.add(root);return
        assert event is not None and event['kind']in('create_owned_host','create_borrowed_host')and not event['inputs'], 'INPUT_PRELUDE_EXTERNAL_ROOT_NOT_FROZEN_SOURCE_BUFFER'
        payload,=event['host_payloads']
        with Path(plan['HOST_boundary_word_file']).open('rb')as data:
            data.seek(payload['offset']);raw=data.read(payload['bytes'])
        dtype={0:'torch.float32',2:'torch.bfloat16'}.get(payload['data_type_enum'])
        assert len(raw)==payload['bytes']and any(buffer['shape']==payload['shape']and buffer['dtype']==dtype
            and buffer['sha256']==hashlib.sha256(raw).hexdigest()for buffer in buffers), 'INPUT_PRELUDE_BUFFER_BYTES_NOT_OBSERVED'
        frozen_roots.add(root);allowed.add(root)
    for op in prefix:
        if op['kind'].startswith('create_'):
            if op.get('dynamic_role')=='position_ids':
                allowed.update(op['outputs']);position_roots.update(op['outputs']);position_dependencies.update(op['outputs'])
            continue
        if op['kind']=='toLayout'and op['inputs']==[root]:continue
        assert op['kind']in('toLayout','submit'), 'INPUT_PRELUDE_UNQUALIFIED_EFFECT'
        for value in op['inputs']:
            if value not in allowed:frozen(value)
        if position_dependencies.intersection(op['inputs']):
            position_dependencies.update(op['outputs'])
            position_used=position_used or op['kind']=='submit'
        allowed.update(op['outputs'])
        if op['kind']=='submit':producer_calls.append(op['source_call'])
    assert position_roots and position_used and frozen_roots and producer_calls, 'INPUT_PRELUDE_MISSING_ACTUAL_POSITION_DEPENDENCIES'
    return dict(contract='ORIGINAL_SOURCE_DEVICE_POSITION_PRELUDE_V1',source_producer=pin(origin),
        actual_position_roots=sorted(position_roots),exact_frozen_buffer_roots=sorted(frozen_roots),
        retained_source_layout_views=sorted(frozen_views),
        original_submit_calls=producer_calls,source_instruction_order_preserved=True,
        CPU_trig_or_optimizer_roots_admitted=False)


def source_numerical_state_prelude(program,plan,block,prefix):
    """Original numerical prefix with explicit initialized/carry dependencies.

    No instruction is removed, moved, aliased or initialized by this annotation.
    The structural compiler and owned_program retain their complete state,
    lifetime, effect and terminal-owner checks.
    """
    initialized={root for op in program['blocks']['initialization']for root in op['outputs']}
    if block=='first':
        bindings=program.get('first_bindings',[])
    else:
        rows=[row for row in program['variant_schedule']['startup']+program['variant_schedule']['cycle']
              if row['block']==block]
        assert rows,'NUMERICAL_PRELUDE_MISSING_ORIGINAL_ENTRY_BINDINGS'
        bindings=[binding for row in rows for binding in row.get('entry_bindings',row['bindings'])]
    allowed=initialized|{row['destination']for row in bindings}
    initializers=program['initializers'];calls=[];external=set()
    for op in prefix:
        if op['kind'].startswith('create_'):
            assert op.get('dynamic_role')is not None or str(op['source_call'])in initializers, 'NUMERICAL_PRELUDE_UNBOUND_SOURCE_CREATOR'
        else:
            assert op['kind']in('toLayout','submit'),'NUMERICAL_PRELUDE_UNREPRESENTED_EFFECT'
            assert set(op['inputs'])<=allowed,'NUMERICAL_PRELUDE_UNOWNED_EXTERNAL_ROOT'
            external.update(set(op['inputs'])&initialized)
            if op['kind']=='submit':calls.append(op['source_call'])
        allowed.update(op['outputs'])
    assert calls and external,'NUMERICAL_PRELUDE_HAS_NO_ORIGINAL_INITIALIZED_DEPENDENCY'
    return dict(contract='ORIGINAL_STATE_DEPENDENT_NUMERICAL_PRELUDE_V1',
        source_producer=plan['original_capture'],original_submit_calls=calls,
        initialized_external_roots=sorted(external),source_instruction_order_preserved=True,
        input_only_producer_credit=False,early_retirement_or_alias_credit=False,
        original_full_graph_state_and_ownership_validation_required=True)


def source_optimizer_input_prelude(program,plan,prefix,lookup):
    """Keep literal Source typed-input preparation before the device gather.

    Only declared optimizer DATA, source zeros/DPS identities, and separately
    pinned position buffers may feed these operations. Evolving state and
    activations cannot enter through an undeclared external root.
    """
    from tt_finetune.runtime.native_optimizer_inputs import CONTRACT,ROLES
    optimizer=bool(plan.get('optimizer_data_contract'))
    if optimizer:assert plan['optimizer_data_contract']==CONTRACT
    item=plan['optimizer_data_inputs']if optimizer else plan['ordinal_inputs'];assert pin(item['path'])==item
    ordinal_roles={port['role']for frame in plan['dynamic_HOST_port_frames']for port in frame['ports']if 'source_site'in port}
    if ordinal_roles:
        ordinal=plan['ordinal_inputs'];assert pin(ordinal['path'])==ordinal
    dynamic={role:set()for role in ROLES}if optimizer else{}
    allowed=set();frozen_roots=set();calls=[]
    events={root:event for event in plan['events']for root in event['outputs']}
    origin=Path(plan['original_capture']['path']).parent/'DYNAMIC_ROTARY_INPUT.json'
    buffers=[]
    if origin.is_file():
        observed=read(origin)
        plans=(observed['geometries']if observed.get('contract')=='PREPLANNED_ACTUAL_FROZEN_ROTARY_GEOMETRIES_V1'else[observed])
        assert plans and all(row['contract']=='ACTUAL_FROZEN_TT_MODULE_DYNAMIC_POSITION_INPUT_V1'
            and row['runtime_position_port']is True and row['CPU_trig_selected']is False for row in plans)
        buffers=[value for row in plans for value in row['actual_frozen_buffers'].values()]
    def frozen(root):
        event=events.get(root)
        if event is not None and event['kind']=='toLayout'and len(event['inputs'])==1:
            frozen(event['inputs'][0]);allowed.add(root);return
        assert event is not None and event['kind']in('create_owned_host','create_borrowed_host')and not event['inputs'],'INPUT_PRELUDE_EXTERNAL_ROOT_NOT_TYPED_SOURCE_INPUT'
        payload,=event['host_payloads']
        with Path(plan['HOST_boundary_word_file']).open('rb')as data:
            data.seek(payload['offset']);raw=data.read(payload['bytes'])
        known=any(buffer['shape']==payload['shape']and buffer['dtype']=={0:'torch.float32',2:'torch.bfloat16'}.get(payload['data_type_enum'])
                  and buffer['sha256']==hashlib.sha256(raw).hexdigest()for buffer in buffers)
        if not known:
            typed=initializer_role(payload,raw)
            assert post_optimizer_initializer_allowed(typed,optimizer_data=True),'INPUT_PRELUDE_UNQUALIFIED_NONZERO_OPERAND'
        frozen_roots.add(root);allowed.add(root)
    lookup_root,=lookup['outputs']
    for op in prefix:
        if op['kind'].startswith('create_'):
            role=op.get('dynamic_role')
            if (optimizer and role in ROLES)or role in ordinal_roles:
                allowed.update(op['outputs']);dynamic.setdefault(role,set()).update(op['outputs'])
            elif role=='position_ids':
                assert buffers,'INPUT_PRELUDE_POSITION_PRODUCER_NOT_BOUND'
                allowed.update(op['outputs'])
            continue
        if op['kind']=='toLayout'and op['inputs']==[lookup_root]:continue
        assert op['kind']in('toLayout','submit'),'INPUT_PRELUDE_UNQUALIFIED_EFFECT'
        for root in op['inputs']:
            if root not in allowed:frozen(root)
        allowed.update(op['outputs'])
        if op['kind']=='submit':calls.append(op['source_call'])
    assert dynamic and all(dynamic.values())and calls,'INPUT_PRELUDE_TYPED_DATA_PORTS_MISSING'
    return dict(contract='ORIGINAL_SOURCE_TYPED_OPTIMIZER_AND_ORDINAL_INPUT_PRELUDE_V1',
        source_producer=item,position_producer=(pin(origin)if buffers else None),
        actual_optimizer_data_roots={role:sorted(roots)for role,roots in dynamic.items()},
        exact_frozen_input_roots=sorted(frozen_roots),original_submit_calls=calls,
        source_instruction_order_preserved=True,evolving_optimizer_state_or_activations_admitted=False)


