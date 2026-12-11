"""Actual Source export/phi/publication proofs for distinct precision lanes.

No tensor is allocated or converted here. Owner labels come only from the
original numerical producer ports and the already-proved parallel bindings.
The historical singular terminal functions and ABI remain unchanged.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .native_compiler_ir import read,pin


CONTRACT='SOURCE_TYPED_FINAL_EXPORT_PARALLEL_PHI_OWNERS_BY_BLOCK_V1'


def typed_manifest(layout):
    from .dense_mixed_lane_update import MixedLaneTerminalLayout
    document=layout.get('source_typed_optimizer_lanes')
    if document is None:raise ValueError('Source has no explicit plural optimizer state contract')
    if any(key in layout for key in('physical_optimizer_shape','state_dtype','regions')):
        raise ValueError('Plural Source state cannot also claim a homogeneous precision arena')
    return MixedLaneTerminalLayout.from_document(document).document()


def lane_layout(lane):
    from .native_state_dtype import source_state_precision
    table={'torch.bfloat16':(2,2,2048),'torch.float32':(4,0,4096)}
    width,code,page=table[lane['dtype']]
    result=dict(state_dtype=lane['dtype'],state_itemsize=width,state_data_type_enum=code,
        state_tile_page_bytes=page,physical_optimizer_shape=lane['shape'],regions=lane['regions'])
    source_state_precision(result)
    return result


def source_state_contract(layout,path):
    manifest=typed_manifest(layout)
    return dict(contract='ORIGINAL_DISTINCT_PARAMETER_PRECISION_LANES_V1',
        source_identity=manifest['source_identity'],terminal_layout_sha256=manifest['sha256'],
        source_layout=pin(path),lanes=[dict(lane=lane['lane'],tensor_key=lane['tensor_key'],
            parameter_names=lane['parameter_names'],**lane_layout(lane))for lane in manifest['lanes']],
        no_homogeneous_precision_assumption=True)


def _bindings(program,steps):
    if type(steps)is not int or steps<1:raise ValueError('Completed update count must be positive integral')
    schedule=program.get('variant_schedule')
    if schedule is None:
        return program['first_step_final_bindings'if steps==1 else'final_bindings'],'first'if steps==1 else'body','legacy_final_bindings'
    startup=schedule['startup']
    if steps<=len(startup)and str(steps)in schedule.get('startup_final_bindings_by_step',{}):
        return schedule['startup_final_bindings_by_step'][str(steps)],'first'if steps==1 else startup[steps-2]['block'],'startup_final_bindings_by_step'
    if steps==len(startup)+1:
        return schedule['startup_final_bindings'],'first'if steps==1 else startup[-1]['block'],'startup_final_bindings'
    if steps>len(startup)+1 and schedule['cycle']:
        index=(steps-len(startup)-2)%len(schedule['cycle']);row=schedule['cycle'][index]
        return row['final_bindings'],row['block'],f'cycle[{index}].final_bindings'
    raise ValueError('Original intermediate startup final bindings are unavailable')


def _module(program,operation):
    matches=[row for row in program['modules']if row['image']['binary_id']==operation['binary_id']]
    if len(matches)!=1:raise ValueError('Numerical terminal producer has no unique original module')
    row,=matches
    if pin(row['metadata']['path'])!=row['metadata']:raise ValueError('Numerical terminal metadata identity changed')
    return read(row['metadata']['path'])['programs'][operation['program']]


def _descriptor_matches(descriptor,lane):
    from .native_state_dtype import source_state_precision
    precision=source_state_precision(lane_layout(lane))
    memory=descriptor.get('layout',{}).get('memory_desc',{})
    return (descriptor.get('shape')==lane['shape']and descriptor.get('local_shape')==lane['shape']
        and descriptor.get('shard_status')=='Unsharded'
        and memory.get('data_type')==precision['descriptor_type']and memory.get('storage_type')=='Device'
        and memory.get('memory_config')==dict(tensor_memory_layout='Interleaved',buffer_type='DRAM')
        and memory.get('tile_shape')==dict(y=32,x=32))


def _layout_descriptor(program,operation):
    rows=[row for row in program['layouts']if row['label']==operation['layout']]
    if len(rows)!=1:raise ValueError('Original terminal conversion lacks its explicit physical layout')
    row,=rows
    proxy=dict(binary_id=row['binary_id'],program=row['program'])
    return _module(program,proxy)['inputs'][row['port']]['desc']


def _export_roots(program,manifest):
    tail=program['blocks']['finalization'];defined={};external=[];exports=[]
    for operation in tail:
        for root in operation.get('inputs',()):
            if root not in defined and root not in external:external.append(root)
        for root in operation.get('outputs',()):defined[root]=operation
        if operation['kind']=='to_host':
            if len(operation.get('inputs',()))!=1 or len(operation.get('readbacks',()))!=1:
                raise ValueError('Plural state needs each original full-arena readback port')
            exports.append((operation,dict(defined)))
    grouped=[];by_root={}
    for operation,prior_definitions in exports:
        root=operation['inputs'][0];conversions=[];copies=[];seen=set()
        while root in prior_definitions:
            if root in seen:raise ValueError('Cyclic Source terminal transport')
            seen.add(root);edge=prior_definitions[root]
            if (edge['kind']=='to_host'and len(edge['inputs'])==len(edge['outputs'])==len(edge['readbacks'])==1
                    and edge.get('blocking')is True):
                copies.append(edge);root=edge['inputs'][0];continue
            if (edge['kind']!='toLayout'or len(edge['inputs'])!=1 or len(edge['outputs'])!=1 or edge.get('retain_option')!=1):
                raise ValueError('Plural terminal root requires original layout-only/readback-copy transport')
            conversions.append(edge);root=edge['inputs'][0]
        if root not in by_root:
            by_root[root]=len(grouped);grouped.append(dict(export_root=root,readback=operation,
                tail_conversions=conversions,source_readbacks=[operation],HOST_readback_copies=copies))
        else:
            item=grouped[by_root[root]]
            if conversions!=item['tail_conversions']:raise ValueError('Repeated Source readback changes original layout transport')
            item['source_readbacks'].append(operation);item['HOST_readback_copies'].extend(copies)
    if len(grouped)!=len(manifest['lanes']):
        raise ValueError('Source terminal readbacks do not export every distinct original precision lane')
    result=[]
    for lane,item in zip(manifest['lanes'],grouped,strict=True):
        width,code={'torch.bfloat16':(2,2),'torch.float32':(4,0)}[lane['dtype']]
        for operation in(*item['source_readbacks'],*item['HOST_readback_copies']):
            observed=operation['readbacks'][0]
            if (observed.get('shape')!=lane['shape']or observed.get('itemsize')!=width
                    or observed.get('data_type_enum')!=code or observed.get('bytes')!=lane['shape'][0]*32*width
                    or operation.get('blocking')is not True):
                raise ValueError('Original ordered Source tuple readback differs from its actual dtype/physical lane')
        result.append(dict(lane=lane,**item))
    roots=[row['export_root']for row in result]
    if len(roots)!=len(set(roots))or set(roots)!=set(external):
        raise ValueError('Original plural exports omit/duplicate an external state root')
    return result


def terminal_state_ports(program,steps,*,layout):
    """Each actual Source tuple export through exactly one final phi edge."""
    manifest=typed_manifest(layout);bindings,block,branch=_bindings(program,steps)
    routes=[]
    for item in _export_roots(program,manifest):
        lane=item['lane'];root=item['export_root']
        original=root;export_transport=[]
        if not any(row.get('destination')==root for row in bindings):
            candidates=[row for row in program.get('source_checkpoint_export_transport',())if row['original_export_root']==root]
            if len(candidates)!=1:raise ValueError('Typed state needs its unique actual checkpoint layout transport')
            proof,=candidates
            from .native_compiler_ir import qualify_terminal_layout_transport
            for edge in proof['original_source_layout_conversions']:
                if (edge['output']!=root or edge.get('actual_layout_conversion_retained')is not True
                        or edge.get('retain_option')!=1 or edge.get('typed_state_lane')!=lane['lane']
                        or pin(edge['state_layout']['path'])!=edge['state_layout']
                        or typed_manifest(read(edge['state_layout']['path']))!=manifest):
                    raise ValueError('Typed checkpoint transport source/precision/lane identity changed')
                qualify_terminal_layout_transport(edge['input_descriptor'],edge['output_descriptor'],
                    physical_shape=lane['shape'],state_dtype=lane['dtype'])
                metadata=edge['layout_provenance']['metadata']
                if pin(metadata['path'])!=metadata:raise ValueError('Typed checkpoint transport module metadata changed')
                blocks=({row['block']for row in program['evaluation_schedule']['sites']}if'evaluation_schedule'in program else
                    {row['block']for row in program.get('terminal_evaluation',{}).get('frames',())})
                actual=[op for name in blocks for op in program['blocks'][name]if op['source_call']==edge['source_call']]
                if (len(actual)!=1 or actual[0]['kind']!='toLayout'or actual[0]['inputs']!=[edge['input']]
                        or actual[0]['outputs']!=[edge['output']]or actual[0]['layout']!=edge['layout']or actual[0]['retain_option']!=1):
                    raise ValueError('Typed checkpoint transport differs from actual original inference operations')
                export_transport.append(edge);root=edge['input']
            if root!=proof['committed_training_frontier_root']:raise ValueError('Typed checkpoint transport omits original training frontier')
        matches=[row for row in bindings if row.get('destination')==root]
        if len(matches)!=1 or matches[0].get('kind')!='cell':raise ValueError('Plural terminal export needs its unique original parallel phi')
        owner=matches[0]['source'];writes=[(index,op)for index,op in enumerate(program['blocks'][block])if owner in op.get('outputs',())]
        if not writes or writes[-1][1]['kind']!='submit':raise ValueError('Plural terminal owner has no actual completed numerical producer')
        index,producer=writes[-1];port=producer['outputs'].index(owner);body=_module(program,producer)
        if len(body['outputs'])!=len(producer['outputs'])or not _descriptor_matches(body['outputs'][port]['desc'],lane):
            raise ValueError('Actual plural producer output changes its Source state precision/physical geometry')
        from .native_compiler_ir import qualify_terminal_layout_transport
        descriptor=body['outputs'][port]['desc'];transport=[]
        for edge in reversed(item['tail_conversions']):
            target=_layout_descriptor(program,edge)
            proof=qualify_terminal_layout_transport(descriptor,target,physical_shape=lane['shape'],state_dtype=lane['dtype'])
            transport.append(dict(original_source_call=edge['source_call'],original_operation=deepcopy(edge),**proof))
            descriptor=target
        routes.append(dict(steps=steps,lane=lane['lane'],tensor_key=lane['tensor_key'],dtype=lane['dtype'],shape=lane['shape'],
            parameter_names=lane['parameter_names'],original_export_root=original,terminal_owner=owner,
            committed_training_frontier_root=root,original_checkpoint_layout_transport=deepcopy(export_transport),
            original_export_readback_call=item['readback']['source_call'],
            original_export_readback_calls=[row['source_call']for row in item['source_readbacks']],
            source_tuple_readback_ordinal=lane['lane'],selected_final_binding=deepcopy(matches[0]),
            selected_branch=branch,producer_block=block,producer_event=index,
            producer_binary=producer['binary_id'],producer_output_port=port,
            parallel_phi_one_edge=True,shape_only_or_alias_credit=False,
            tail_layout_conversions=transport))
    return tuple(routes)


def verify_original_readback_copies(routes,plan):
    """Repeated HOST exports must preserve actual signed captured words."""
    events={row['call_id']:row for row in plan['events']};proofs=[]
    with Path(plan['HOST_boundary_word_file']).open('rb')as stream:
        for route in routes:
            digests=[]
            for call in route['original_export_readback_calls']:
                event=events.get(call)
                if event is None or event['kind']!='to_host'or len(event['host_payloads'])!=1:
                    raise ValueError('Repeated terminal readback lacks its actual Source capture event')
                payload=event['host_payloads'][0]
                width,code={'torch.bfloat16':(2,2),'torch.float32':(4,0)}[route['dtype']]
                if (payload.get('shape')!=route['shape']or payload.get('itemsize')!=width
                        or payload.get('data_type_enum')!=code or payload.get('bytes')!=route['shape'][0]*32*width
                        or type(payload.get('offset'))is not int or payload['offset']<0):
                    raise ValueError('Repeated Source readback changes original physical lane ABI')
                stream.seek(payload['offset']);remaining=payload['bytes'];digest=hashlib.sha256()
                while remaining:
                    data=stream.read(min(1<<20,remaining))
                    if not data:raise ValueError('Original terminal HOST words are truncated')
                    digest.update(data);remaining-=len(data)
                digests.append(digest.hexdigest())
            if len(set(digests))!=1:raise ValueError('Repeated original HOST export changes signed physical state words')
            proofs.append(dict(lane=route['lane'],source_readback_calls=route['original_export_readback_calls'],
                all_original_HOST_export_words_sha256=digests[0],readback_copy_NOT_numerical_or_device_alias_credit=True))
    return proofs


def _publication(module,*,lane,port):
    """The original raw-word merge that writes this exact real output port."""
    from .native_state_dtype import physical_publication_plan
    layout=lane_layout(lane);rows,columns=lane['shape'];plane_rows=rows//3
    regions=tuple((plane*plane_rows//32+region['page_offset'],*region['physical_shape'],*region['logical_shape'])
        for plane in range(3)for region in lane['regions']if region['parameter_name']is not None)
    expected=physical_publication_plan(layout,rows,regions).kernel_source()
    if type(port)is not int or not 0<=port<len(module['outputs']):raise ValueError('Raw-state publication output port is absent')
    destination=module['outputs'][port]
    if not _descriptor_matches(destination['desc'],lane):raise ValueError('Raw-state publication changes original precision/physical layout')
    matches=[]
    for index,operation in enumerate(module['operations']):
        if operation['type_type']!='GenericOp':continue
        generic=operation['type'];kernels=generic['program']['kernels']
        if len(kernels)==1 and kernels[0]['source']==expected and len(generic['io_tensors'])==3 and generic['io_tensors'][2]==destination:
            matches.append((index,generic))
    if len(matches)!=1:raise ValueError('No unique exact source-typed raw-state publication kernel writes this output')
    index,merge=matches[0];old,candidate,actual=merge['io_tensors']
    if old['desc']!=candidate['desc']or old['desc']!=actual['desc']:
        raise ValueError('Raw-state publication input/updated/output descriptors differ')
    ports=[i for i,value in enumerate(module['inputs'])if value==old]
    if len(ports)!=1:raise ValueError('Original state must be an explicit unique numerical module input')
    def mentions(value):
        if isinstance(value,dict):return value==destination or any(mentions(child)for child in value.values())
        if isinstance(value,list):return any(mentions(child)for child in value)
        return False
    for operation in module['operations'][index+1:]:
        if operation['type_type']=='DeallocateOp':
            if operation['type'].get('force')is not False:raise ValueError('Source publication force-retires a live owner')
        elif mentions(operation):
            raise ValueError('Later original module work may mutate/read the committed lane output')
    return dict(program=merge['program'],descriptor=destination['desc'],old_state_input_port=ports[0],
        publication_operation_index=sum(operation['type_type']!='DeallocateOp' for operation in module['operations'][:index]),
        kernel_source_sha256=hashlib.sha256(expected.encode()).hexdigest(),output_port=port,
        physical_publication_regions=[list(row)for row in regions])


def original_merge_state_owner(program,plan,route,initial,*,layout):
    manifest=typed_manifest(layout);lane=manifest['lanes'][route['lane']]
    operation=program['blocks'][route['producer_block']][route['producer_event']]
    module=_module(program,operation);proof=_publication(module,lane=lane,port=route['producer_output_port'])
    root=operation['inputs'][proof['old_state_input_port']]
    events={root:event for event in plan['events']for root in event['outputs']};views=[];visited=set()
    while root not in initial:
        if root in visited:raise ValueError('Cyclic original state initialization conversion')
        visited.add(root);event=events.get(root)
        if event is None or event['kind']!='toLayout'or len(event['inputs'])!=1:
            raise ValueError('Typed merge old-state input does not descend from an original initialized owner')
        views.append(root);root=event['inputs'][0]
    return root,dict(contract='EXACT_TYPED_RAW_WORD_MERGE_ORIGINAL_STATE_INPUT_V1',
        lane=lane['lane'],tensor_key=lane['tensor_key'],source_identity=manifest['source_identity'],
        terminal_layout_sha256=manifest['sha256'],original_initialized_owner=root,
        retained_conversion_owners=views,producer_call=operation['source_call'],
        original_state_input_port=proof['old_state_input_port'],
        kernel_source_sha256=proof['kernel_source_sha256'],future_output_alias_credit=False)


def committed_merge_optimizer_output(event,port,*,source_step,target_step,events,markers,images,metadata,plan):
    """Match exact per-lane publication, not the transaction's last submit."""
    layout_path=Path(plan['original_capture']['path']).parent/'STATE_LAYOUT.json'
    manifest=typed_manifest(read(layout_path))
    def module(value):
        image=images[value['binary_id']]['sha256'];item=metadata[image]
        if pin(item['path'])!=item:raise ValueError('Original state publisher metadata seal changed')
        return read(item['path'])['programs'][value['program']],image
    body,image=module(event);possible=[]
    for lane in manifest['lanes']:
        try:proof=_publication(body,lane=lane,port=port)
        except(ValueError,KeyError):continue
        possible.append((lane,proof))
    if len(possible)!=1:raise ValueError('Source output has no unique actual typed lane publication')
    lane,source=possible[0]
    def window(step):
        start=markers[f'step{step}_optimizer_begin'];end=markers[f'step{step}_optimizer_return_committed']
        if not start['next_call']<end['next_call']or end['inflight']!=0:raise ValueError('Original optimizer transaction is not committed')
        return [row for row in events if start['next_call']<=row['call_id']<end['next_call']and row['kind']=='submit']
    source_calls=window(source_step)
    if not any(row['call_id']==event['call_id']for row in source_calls):raise ValueError('Source lane publisher is not inside its real optimizer transaction')
    choices=[]
    for other in window(target_step):
        candidate,candidate_image=module(other)
        for target_port in range(len(candidate['outputs'])):
            try:proof=_publication(candidate,lane=lane,port=target_port)
            except(ValueError,KeyError):continue
            if proof['program']==source['program']and proof['descriptor']==source['descriptor']:
                choices.append((other,target_port,candidate_image))
    if len(choices)!=1:raise ValueError('Target update lacks one exact original per-lane raw-state publisher')
    other,target_port,target_image=choices[0]
    for selected,selected_port,calls in((event,port,source_calls),(other,target_port,window(target_step))):
        root=selected['outputs'][selected_port]
        if any(root in row.get('inputs',())or root in row.get('outputs',())for row in calls if row['call_id']>selected['call_id']):
            raise ValueError('A later Source optimizer submit may consume/mutate the published lane')
    return other,dict(contract='SOURCE_COMMITTED_EXACT_TYPED_RAW_STATE_PUBLICATION_V1',
        lane=lane['lane'],tensor_key=lane['tensor_key'],source_step=source_step,target_step=target_step,
        source_call=event['call_id'],target_call=other['call_id'],output_port=port,target_output_port=target_port,
        source_state_layout=pin(layout_path),terminal_layout_sha256=manifest['sha256'],
        source_image_sha256=image,target_image_sha256=target_image,
        kernel_source_sha256=source['kernel_source_sha256'],exact_physical_publication_schedule=True,
        original_optimizer_images_unchanged=True,optimizer_images_assumed_identical=False,shape_only_or_alias_credit=False)


def bind_owned_states(program,plan,*,blocks,layout_path):
    """All actual source body owners, with distinct original initial roots."""
    layout=read(layout_path);manifest=typed_manifest(layout)
    if program.get('source_optimizer_state_contract')!=source_state_contract(layout,layout_path):
        raise ValueError('Owned typed state source/layout seal differs from the compiled original program')
    owners=[{}for _ in manifest['lanes']];all_outputs=[];first_routes=None
    for block in blocks:
        if block not in program.get('body_source_update',{}):raise ValueError('Typed owner block has no original Source update identity')
        routes=terminal_state_ports(program,program['body_source_update'][block],layout=layout)
        if len(routes)!=len(owners)or any(route['producer_block']!=block for route in routes):
            raise ValueError('Every Source body requires every actual terminal lane producer')
        if block=='first':first_routes=routes
        for route in routes:
            owners[route['lane']][block]=route['terminal_owner'];all_outputs.append(route['terminal_owner'])
    if first_routes is None:raise ValueError('Typed Native execution needs original first-step owners')
    if any(len(route['original_export_readback_calls'])>1 for route in first_routes):
        program['source_terminal_HOST_readback_copy_proofs']=verify_original_readback_copies(first_routes,plan)
    initial={root for operation in program['blocks']['initialization']for root in operation.get('outputs',())}
    initial_owners=[];proofs=[]
    for route in first_routes:
        root,proof=original_merge_state_owner(program,plan,route,initial,layout=layout)
        initial_owners.append(root);proofs.append(proof)
    if len(initial_owners)!=len(set(initial_owners)):
        raise ValueError('Distinct original precision lanes cannot share an initialized physical root')
    program['source_initial_optimizer_owner_proofs_by_lane']=proofs
    program['source_future_optimizer_terminal_owners']=dict(
        initialized_source_owners=initial_owners,
        future_numerical_output_owners=list(dict.fromkeys(root for root in all_outputs if root not in initial)),
        every_terminal_owner_has_original_completed_submit_producer=True,future_initial_values_assumed=False,
        future_workspace_poison_and_terminal_completion_guards_required=True)
    typed=dict(contract=CONTRACT,state_layout=pin(layout_path),source_identity=manifest['source_identity'],
        terminal_layout_sha256=manifest['sha256'],source_final_bindings_preserved=True,
        lanes=[dict(lane=lane['lane'],tensor_key=lane['tensor_key'],dtype=lane['dtype'],shape=lane['shape'],
                    parameter_names=lane['parameter_names'],owners=owners[lane['lane']])for lane in manifest['lanes']])
    cycle=program['variant_schedule']['cycle']
    final_block=cycle[0]['block']if cycle else blocks[-1]
    final_owners=[row[final_block]for row in owners]
    return initial_owners,final_owners,typed


def bind_direct_states(program, layout_path):
    """Seal fresh compiler outputs under the same plural terminal ABI."""
    layout = read(layout_path)
    manifest = typed_manifest(layout)
    schedule = program['variant_schedule']
    names = ['first', *(row['block'] for row in schedule['startup'] + schedule['cycle'])]
    boundaries = program['direct_physical_boundaries']
    terminals = boundaries['terminal_optimizer_cells']
    keeps = {'first': program['completion_keep_cells']['first']}
    keeps.update((body['block'], body['completion_keep_cells'])
                 for body in schedule['startup'] + schedule['cycle'])
    variants = [schedule['startup_final_bindings_by_step'][str(index)]
                for index in range(1, len(schedule['startup']) + 2)]
    variants.extend(body['final_bindings'] for body in schedule['cycle'])
    lanes = []
    for lane, export in zip(manifest['lanes'], _export_roots(program, manifest), strict=True):
        owners = {}
        for name, bindings in zip(names, variants, strict=True):
            cell = terminals[name][lane['lane']]
            route, = [row for row in bindings if row['destination'] == export['export_root']]
            writer, = [op for op in program['blocks'][name] if op['kind'] == 'submit' and cell in op['outputs']]
            _publication(_module(program, writer), lane=lane, port=writer['outputs'].index(cell))
            if cell not in keeps[name] or route != dict(kind='cell', source=cell,
                                                       destination=export['export_root']):
                raise ValueError('Typed terminal is outside its original compiled completion generation')
            owners[name] = cell
        lanes.append(dict(lane=lane['lane'], tensor_key=lane['tensor_key'], dtype=lane['dtype'],
                          shape=lane['shape'], parameter_names=lane['parameter_names'], owners=owners))
    for name in names:
        if terminals[name] != [lane['owners'][name] for lane in lanes] or len(set(terminals[name])) != len(lanes):
            raise ValueError('Typed terminal completion owns a different lane set')
    program['source_optimizer_state_contract'] = source_state_contract(layout, layout_path)
    program['public_typed_optimizer_terminal_owners'] = dict(
        contract=CONTRACT, state_layout=pin(layout_path), source_identity=manifest['source_identity'],
        terminal_layout_sha256=manifest['sha256'], source_final_bindings_preserved=True, lanes=lanes)
