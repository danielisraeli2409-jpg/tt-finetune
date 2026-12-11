"""Dataflow scope of discarded cold first-gradient diagnostic outputs.

No operation is removed from the actual census, Native program, memory plan,
or first-gradient binding. This is not a byte-copy numerical qualification.
"""
import ast
import json
from pathlib import Path

from .native_owner_families import sha,pin


def _read(item):
    path=Path(item['path'])
    if sha(path)!=item['sha256']:raise ValueError('Diagnostic ancestry source metadata changed')
    return json.loads(path.read_text())


def _copy_generator_readonly_proof(capture_root):
    import tt_finetune
    source=Path(tt_finetune.__file__).resolve().parent/'kernels/tt_lang_arena_page_copy.py'
    request=json.loads((capture_root/'request.json').read_text())
    expected=request['package_sources'].get('package:tt_finetune/kernels/tt_lang_arena_page_copy.py')
    if sha(source)!=expected:raise ValueError('First-gradient copy generator differs from captured source')
    root=ast.parse(source.read_text())
    builder=next(x for x in root.body if isinstance(x,ast.FunctionDef)and x.name=='build_tt_lang_arena_page_copy')
    program=next(x for x in builder.body if isinstance(x,ast.FunctionDef)and x.name=='_program')
    calls=[x for x in ast.walk(program)if isinstance(x,ast.Call)]
    allowed={'ttl.make_dataflow_buffer_like','ttl.operation','ttl.datamovement','ttl.compute','ttl.node','range',
        'source.reserve','source.wait','output.reserve','output.wait','ttl.copy','tx.wait','target.store'}
    if any(ast.unparse(call.func)not in allowed for call in calls):
        raise ValueError('Diagnostic copy generator gained an unreviewed effectful call')
    copies=[call for call in calls if ast.unparse(call.func)=='ttl.copy']
    def subscript(node,name):return isinstance(node,ast.Subscript)and isinstance(node.value,ast.Name)and node.value.id==name
    if (len(copies)!=2 or any(len(call.args)!=2 or call.keywords for call in copies)
            or not any(subscript(call.args[0],'source_tensor')and isinstance(call.args[1],ast.Name)and call.args[1].id=='target'for call in copies)
            or not any(isinstance(call.args[0],ast.Name)and call.args[0].id=='tile'and subscript(call.args[1],'output_tensor')for call in copies)):
        raise ValueError('Diagnostic source reader or destination-only write changed')
    for node in ast.walk(program):
        targets=(node.targets if isinstance(node,ast.Assign)else(node.target,)if isinstance(node,(ast.AnnAssign,ast.AugAssign,ast.NamedExpr))else())
        if any(isinstance(target,ast.Name)and target.id in('source_tensor','output_tensor')for target in targets):
            raise ValueError('Diagnostic source/destination ports were rebound')
    binder=Path(tt_finetune.__file__).resolve().parent/'runtime/native_first_gradient_audit.py'
    if sha(binder)!=request['package_sources'].get('package:tt_finetune/runtime/native_first_gradient_audit.py'):
        raise ValueError('Original Source first-gradient producer/binder changed')
    return dict(generator=pin(source),original_first_gradient_producer_and_binder=pin(binder),
        source_request=pin(capture_root/'request.json'),original_source_input_read_only_by_TTL_operand_graph=True,
        output_only_write_by_TTL_operand_graph=True,raw_bit_preservation_NOT_claimed=True)


def _ssa(events):
    current={};inputs={};outputs={};previous=-1
    for event in events:
        call=event['call_id']
        if type(call)is not int or call<=previous:raise ValueError('Source call identities are repeated or out of order')
        previous=call
        inputs[call]=tuple(current.get(label,(label,None))for label in event['inputs'])
        tokens=[]
        for label in event['outputs']:
            token=(label,call);current[label]=token;tokens.append(token)
        outputs[call]=tuple(tokens)
    return inputs,outputs


def _descendant_scope(events,inputs,outputs,submit,read):
    tainted=set(outputs[submit['call_id']]);descendants=[]
    for event in events:
        call=event['call_id']
        if call<=submit['call_id']or not tainted.intersection(inputs[call]):continue
        if event['kind']not in('toLayout','to_host'):
            raise ValueError('Discarded first-gradient probe feeds numerical or unexplained work')
        if len(inputs[call])!=1 or len(outputs[call])!=1:
            raise ValueError('Diagnostic probe descendant no longer unary')
        if event['kind']=='to_host'and call!=read['call_id']:
            raise ValueError('Diagnostic probe has an unscoped HOST descendant')
        tainted.update(outputs[call]);descendants.append(call)
    if read['call_id']not in descendants:raise ValueError('Recorded diagnostic read is not a copy descendant')
    return descendants


def _optimizer_layout_consumers(events,inputs,outputs,raw_token,*,after,begin,end):
    """Trace the original gradient through SDK layout bindings, without math.

    This is dependency ancestry only. It grants no layout bit-preservation,
    numerical-owner, physical-alias or completion exemption. All actual layout
    operations and their typed optimizer consumers remain independently gated.
    """
    ancestry={raw_token:()};consumers=[];paths=[]
    for event in events:
        call=event['call_id']
        if call<=after or call>=end:continue
        parents=[token for token in inputs[call]if token in ancestry]
        if not parents:continue
        if event['kind']=='toLayout':
            if (len(inputs[call])!=1 or len(outputs[call])!=1
                    or event.get('real_exception',False)):
                raise ValueError('Raw-gradient optimizer layout ancestry is not a completed unary binding')
            ancestry[outputs[call][0]]=ancestry[parents[0]]+(call,)
        elif event['kind']=='submit'and call>=begin:
            consumers.append(call)
            paths.append(dict(optimizer_submit=call,
                input_paths=[dict(token=list(token),layout_calls=list(ancestry[token]))for token in parents]))
    return consumers,paths


def _root_program(site,submit,source_port,destination_ports,lane):
    metadata=_read(site['metadata']);program=metadata['programs'][site['program_index']]
    if (site['program_index']!=submit['program']or site['operation_index']!=0
            or program.get('private')is not False or not program['operations']
            or any(op['type_type']!='DeallocateOp'for op in program['operations'][1:])
            or program['operations'][0]['type_type']!='GenericOp'
            or len(program['inputs'])!=2 or len(program['outputs'])!=1):
        raise ValueError('Diagnostic copy no longer one isolated source module')
    op=program['operations'][0]['type'];io=op['io_tensors']
    raw=program['inputs'][source_port];dest=program['inputs'][destination_ports[0]]
    if (len(io)!=2 or io[0]!=raw or io[1]!=dest or program['outputs'][0]!=dest
            or raw['global_id']==dest['global_id']):
        raise ValueError('Diagnostic module changed read-only source/destination effects')
    local_retirements=[]
    for operation in program['operations'][1:]:
        effect=operation['type']
        if effect.get('force')is not False or effect.get('in')!=raw:
            raise ValueError('Diagnostic module gained forcing or unrelated local retirement')
        local_retirements.append(raw['global_id'])
    expected={'torch.bfloat16':'BFloat16','torch.float32':'Float32'}[lane['dtype']]
    for port,shape in ((raw,lane['gradient_shape']),(dest,[32,32])):
        desc=port['desc'];memory=desc['layout']['memory_desc']
        if (desc['shape']!=shape or memory['data_type']!=expected
                or memory['tile_shape']!={'x':32,'y':32}or memory['storage_type']!='Device'):
            raise ValueError('Diagnostic source or destination lost its original typed shape')
    programs=site['descriptor']['program']['kernels']
    def addresses(kernel):
        result=[]
        for key in('rt_args','common_rt_args'):
            values=kernel[key]
            if isinstance(values,dict):values=[values]
            for value in values:
                for arg in value.get('args',[]):
                    if arg['arg_type']=='KernelArgBufferAddressOfTensor':result.append(arg['arg']['operand_index'])
        return result
    by_kind={kernel['config_type']:kernel for kernel in programs}
    if (set(by_kind)!={'ReaderKernelConfig','WriterKernelConfig','ComputeKernelConfig'}or len(programs)!=3
            or addresses(by_kind['ReaderKernelConfig'])!=[0]
            or addresses(by_kind['WriterKernelConfig'])!=[1]
            or addresses(by_kind['ComputeKernelConfig'])!=[]):
        raise ValueError('Diagnostic kernel addresses no longer isolate source reads and destination writes')
    return dict(actual_original_source_global_ids=[raw['global_id'],dest['global_id']],
        wrapper_or_global_ID_distinctness_is_NOT_physical_alias_proof=True,
        typed_root_input_and_output_effects_verified=True,SDK_reader_source0_writer_destination1_verified=True,
        local_nonforcing_raw_input_DeallocateOps=local_retirements,
        retained_original_gradient_and_CQ_lifetime_guards_NOT_exempted=True)


def classify_first_gradient_probe_sites(capture,census):
    item=capture.get('first_gradient_observation')
    if item is None:return dict(schema='SOURCE_DISCARDED_FIRST_GRADIENT_PROBE_SCOPES_V1',sites=[])
    from .native_first_gradient_audit import SOURCE_CONTRACT,_source_lane_metadata
    document=_read(item);lineage=_read(capture['lineage']);layout=_read(capture['state_layout'])
    if (document.get('contract')!=SOURCE_CONTRACT or document.get('source_backend')!='xla'
            or document.get('boundary')!='AFTER_ALL_FIRST_UPDATE_BACKWARDS;BEFORE_CLIPPING_AND_ADAMW'
            or document.get('original_raw_gradient_tensor_objects_preserved')is not True
            or document.get('additional_Source_CQ_completion')is not True
            or document.get('preparation_probe_is_NOT_current_Native_gradient_observation')is not True
            or document.get('additional_Source_probe_destination_completion_per_lane')is not True
            or document.get('additional_Source_probe_completion_per_lane')is not True
            or document.get('numerical_or_physical_acceptance')is not False):
        raise ValueError('Diagnostic first-gradient source contract changed')
    initial=capture.get('initial_optimizer_step',0)
    micro=(capture.get('resume_identity')or{}).get('initial_micro_step',0)
    count=document.get('microbatch_count')
    if (type(count)is not int or count<1 or document.get('previous_optimizer_step')!=initial
            or document.get('pending_optimizer_step')!=initial+1
            or document.get('initial_micro_step')!=micro or document.get('completed_micro_step')!=micro+count):
        raise ValueError('Discarded diagnostic scope differs from real initial update/microstep clocks')
    lanes=document['lanes'];expected=_source_lane_metadata(layout)
    if (len(lanes)!=len(expected)or document.get('additional_Source_explicit_completion_calls')!=1+2*len(lanes)
            or any(a['dtype']!=b['dtype']or a['parameter_names']!=b['parameter_names']for a,b in zip(lanes,expected,strict=True))):
        raise ValueError('Diagnostic first-gradient typed lane roster changed')
    events=lineage['events'];inputs,outputs=_ssa(events)
    marks=lineage['markers']
    def mark(name):
        found=[row['next_call']for row in marks if row['label']==name]
        if len(found)!=1:raise ValueError('Missing or repeated exact diagnostic Source marker: '+name)
        return found[0]
    optimizer_begin=mark('step1_optimizer_begin');optimizer_end=mark('step1_optimizer_return_committed')
    root=Path(capture['lineage']['path']).parent;generator=_copy_generator_readonly_proof(root)
    scopes=[];scoped_submits=set()
    for index,lane in enumerate(lanes):
        if (lane['lane']!=index or lane['source_copy']!='tt_finetune.arena_page_copy.32x32.page0.v2'
                or lane['source_page_offset']!=0 or lane['probe_shape']!=[32,32]):
            raise ValueError('Diagnostic primitive differs from original first-gradient binder')
        prefix=lane['marker_prefix'];a,b=mark(prefix+'_destination_begin'),mark(prefix+'_destination_end')
        creates=[event for event in events if a<=event['call_id']<b and event['kind'].startswith('create_')]
        if len(creates)!=1 or len(creates[0]['outputs'])!=1:raise ValueError('Diagnostic destination lacks its unique actual creator')
        allowed=set(creates[0]['outputs']);a,b=mark(prefix+'_copy_begin'),mark(prefix+'_copy_end')
        work=[event for event in events if a<=event['call_id']<b]
        submits=[event for event in work if event['kind']=='submit']
        if len(submits)!=1:raise ValueError('First-gradient probe is not one scoped actual source submit')
        submit=submits[0]
        for event in work:
            if event['call_id']>=submit['call_id']:break
            if event['kind']=='toLayout'and len(event['inputs'])==len(event['outputs'])==1 and set(event['inputs'])<=allowed:
                allowed.update(event['outputs'])
            elif event['kind']!='getLayout':raise ValueError('Diagnostic destination crosses unexplained work')
        roots=[port for port,label in enumerate(submit['inputs'])if label not in allowed]
        destinations=[port for port,label in enumerate(submit['inputs'])if label in allowed]
        if len(roots)!=1 or len(destinations)!=1:raise ValueError('Diagnostic source/destination arity changed')
        raw_token=inputs[submit['call_id']][roots[0]]
        rb,re=mark(prefix+'_probe_read_begin'),mark(prefix+'_probe_read_end')
        reads=[event for event in events if rb<=event['call_id']<re and event['kind']=='to_host']
        if len(reads)!=1 or re>optimizer_begin:raise ValueError('Diagnostic read is not bounded before optimizer work')
        descendants=_descendant_scope(events,inputs,outputs,submit,reads[0])
        consumers,layout_paths=_optimizer_layout_consumers(events,inputs,outputs,raw_token,
            after=submit['call_id'],begin=optimizer_begin,end=optimizer_end)
        if not consumers:raise ValueError('Original raw-gradient source no longer feeds actual first optimizer roots')
        matching=[(i,site)for i,site in enumerate(census['actual_generics'])if site['image']['binary_id']==submit['binary_id']
            and site['program_index']==submit['program']]
        if len(matching)!=1:raise ValueError('Diagnostic submit has ambiguous GenericOp ancestry')
        gi,site=matching[0]
        if sha(site['image']['path'])!=site['image']['sha256']:raise ValueError('Diagnostic original numerical image changed')
        effects=_root_program(site,submit,roots[0],destinations,lane)
        scoped_submits.add(submit['call_id'])
        scopes.append(dict(actual_GenericOp_index=gi,source_submit=submit['call_id'],binary_id=submit['binary_id'],program=submit['program'],
            lane=index,dtype=lane['dtype'],raw_gradient_source_label=submit['inputs'][roots[0]],
            raw_gradient_version_producer=raw_token[1],actual_probe_descendant_calls=descendants,
            unchanged_raw_gradient_first_optimizer_consumers=consumers,
            raw_gradient_optimizer_layout_ancestry=layout_paths,effects=effects))
    for scope in scopes:
        all_submits={event['call_id']for event in events if event['kind']=='submit'
            and(event['binary_id'],event['program'])==(scope['binary_id'],scope['program'])}
        if not all_submits<=scoped_submits:raise ValueError('Diagnostic module is also used outside discarded probe scope')
    return dict(schema='SOURCE_DISCARDED_FIRST_GRADIENT_PROBE_SCOPES_V1',source_observation=item,
        source_lineage=capture['lineage'],sites=scopes,source_generator_effects=generator,
        all_actual_GenericOps_remain_in_complete_census=True,
        original_first_gradient_binder_and_Native_snapshot_guards_unchanged=True,
        classification='DISCARDED_COLD_PROBE_OUTPUTS_NOT_TRAINING_ARITHMETIC_ROOTS',
        numerical_bitcopy_precision_or_physical_alias_exemption=False,
        actual_resource_CQ_and_readonly_source_ownership_guards_still_required=True)
