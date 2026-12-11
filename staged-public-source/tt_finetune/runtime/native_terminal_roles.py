"""Source-declared committed optimizer outputs across differing body layouts."""


def wrapper_pattern(event):
    ids={};pattern=[]
    for root in event['inputs']+event['outputs']:
        if root not in ids:ids[root]=len(ids)
        pattern.append(ids[root])
    return pattern


def committed_optimizer_output(event,port,*,source_step,target_step,events,markers,images):
    """Map only a unique final submit in the actual optimizer transaction.

    Hash/program/output index preserve physical ABI. Never use shape, whole
    body ordinal, value equality, model identity or a latest-nonnull heuristic.
    Other final roles still need their existing exact producer proof.
    """
    def window(step):
        start=markers[f'step{step}_optimizer_begin'];end=markers[f'step{step}_optimizer_return_committed']
        assert start['next_call']<end['next_call'] and end['inflight']==0,'FINAL_ROLE_OPTIMIZER_NOT_COMMITTED'
        result=[e for e in events if start['next_call']<=e['call_id']<end['next_call'] and e['kind']=='submit']
        assert result,'FINAL_ROLE_OPTIMIZER_TRANSACTION_EMPTY'
        return result
    source=window(source_step);target=window(target_step)
    assert source[-1]['call_id']==event['call_id'],'FINAL_ROLE_NOT_FINAL_OPTIMIZER_PRODUCER'
    assert type(port)is int and 0<=port<len(event['outputs']),'FINAL_ROLE_OUTPUT_PORT'
    signature=lambda e:(images[e['binary_id']]['sha256'],e['program'])
    choices=[e for e in target if signature(e)==signature(event)]
    assert len(choices)==1,'FINAL_ROLE_OPTIMIZER_PRODUCER_NOT_UNIQUE'
    other=choices[0]
    assert other is target[-1],'FINAL_ROLE_TARGET_NOT_FINAL_OPTIMIZER_PRODUCER'
    assert len(event['inputs'])==len(other['inputs']) and len(event['outputs'])==len(other['outputs']),'FINAL_ROLE_ARITY_CHANGED'
    assert wrapper_pattern(event)==wrapper_pattern(other),'FINAL_ROLE_WRAPPER_EQUALITY_CHANGED'
    return other,dict(contract='SOURCE_COMMITTED_OPTIMIZER_FINAL_OUTPUT_ROLE_V1',source_step=source_step,
        target_step=target_step,source_call=event['call_id'],target_call=other['call_id'],
        image_sha256=signature(event)[0],program=event['program'],output_port=port,
        unique_producer_inside_original_committed_optimizer=True,exact_physical_module_ABI=True,
        source_wrapper_equality_preserved=True,shape_only_or_alias_credit=False)


def next_generation_optimizer_output(event,port,*,source_step,target_step,events,markers,rows):
    """Prove state identity via an identical subsequent Source consumer graph.

    First-use and steady optimizer programs can have different original input
    ABIs. Their committed outputs are interchangeable only when the following
    observed graph proves the same exact external SSA port. No shape matching
    or presumed arithmetic equivalence substitutes for that graph witness.
    """
    by_step={row['step']:row for row in rows}
    source_next=by_step[source_step+1];target_next=by_step[target_step+1]
    assert source_next['signature']==target_next['signature'],'FINAL_ROLE_NEXT_GRAPH_CHANGED'
    assert len(source_next['externals'])==len(target_next['externals']),'FINAL_ROLE_NEXT_ARITY_CHANGED'
    root=event['outputs'][port]
    positions=[i for i,(value,_)in enumerate(source_next['externals'])if value==root]
    assert len(positions)==1,'FINAL_ROLE_NOT_UNIQUE_NEXT_GENERATION_INPUT'
    index,=positions
    source_root,source_origin=source_next['externals'][index]
    target_root,target_origin=target_next['externals'][index]
    assert source_origin[0]==source_step and target_origin[0]==target_step,'FINAL_ROLE_NEXT_INPUT_NOT_PREVIOUS_UPDATE'
    def final(step):
        start=markers[f'step{step}_optimizer_begin'];end=markers[f'step{step}_optimizer_return_committed']
        assert start['next_call']<end['next_call'] and end['inflight']==0,'FINAL_ROLE_OPTIMIZER_NOT_COMMITTED'
        calls=[row for row in events if start['next_call']<=row['call_id']<end['next_call']and row['kind']=='submit']
        assert calls,'FINAL_ROLE_OPTIMIZER_TRANSACTION_EMPTY'
        return calls[-1]
    assert final(source_step)['call_id']==event['call_id'],'FINAL_ROLE_NOT_FINAL_OPTIMIZER_PRODUCER'
    other=final(target_step)
    assert len(other['outputs'])==len(event['outputs']) and other['outputs'][port]==target_root,'FINAL_ROLE_NEXT_INPUT_NOT_COMMITTED_OUTPUT'
    return other,dict(contract='SOURCE_NEXT_GENERATION_EXACT_CONSUMER_PORT_V1',
        source_step=source_step,target_step=target_step,source_call=event['call_id'],
        target_call=other['call_id'],output_port=port,next_graph_external_index=index,
        identical_original_next_generation_graph=True,source_origin=source_origin,target_origin=target_origin,
        original_optimizer_images_unchanged=True,optimizer_images_assumed_identical=False,
        shape_only_or_alias_credit=False)


def committed_merge_optimizer_output(event,port,*,source_step,target_step,events,markers,images,metadata,plan):
    """Bind the same typed raw-state publication across different consumers.

    Accumulation tails may have different following graphs. This proof uses
    the actual final publication operation instead: its exact qualified NoC
    kernel, complete physical schedule, and full tensor descriptors must agree.
    Upstream optimizer arithmetic remains the original image in each body.
    """
    from pathlib import Path
    import hashlib,json

    layout_path=Path(plan['original_capture']['path']).parent/'STATE_LAYOUT.json'
    layout=json.loads(layout_path.read_text());rows,columns=layout['physical_optimizer_shape']
    assert columns==32 and rows%96==0,'FINAL_ROLE_PHYSICAL_LAYOUT_CHANGED'
    plane_rows=rows//3
    regions=tuple((plane*plane_rows//32+region['page_offset'],*region['physical_shape'],*region['logical_shape'])
                  for plane in range(3)for region in layout['regions']if region['parameter_name']is not None)
    from .native_state_dtype import source_state_precision,physical_publication_plan
    precision=source_state_precision(layout)
    expected=physical_publication_plan(layout,rows,regions).kernel_source()
    def final(step):
        start=markers[f'step{step}_optimizer_begin'];end=markers[f'step{step}_optimizer_return_committed']
        assert start['next_call']<end['next_call']and end['inflight']==0,'FINAL_ROLE_OPTIMIZER_NOT_COMMITTED'
        calls=[value for value in events if start['next_call']<=value['call_id']<end['next_call']and value['kind']=='submit']
        assert calls,'FINAL_ROLE_OPTIMIZER_TRANSACTION_EMPTY'
        return calls[-1]
    assert final(source_step)['call_id']==event['call_id'],'FINAL_ROLE_NOT_FINAL_OPTIMIZER_PRODUCER'
    assert type(port)is int and port==0,'FINAL_ROLE_OUTPUT_PORT'
    other=final(target_step)
    def publication(value):
        image=images[value['binary_id']]['sha256'];item=metadata[image]
        path=Path(item['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],'FINAL_ROLE_METADATA_CHANGED'
        body=json.loads(path.read_text())['programs'][value['program']]
        assert len(value['outputs'])==len(body['outputs'])==1,'FINAL_ROLE_PUBLICATION_OUTPUT_ARITY'
        operations=body['operations']
        matches=[(i,row['type'])for i,row in enumerate(operations)if row['type_type']=='GenericOp'
                 and len(row['type']['program']['kernels'])==1
                 and row['type']['program']['kernels'][0]['source']==expected]
        assert len(matches)==1,'FINAL_ROLE_PUBLICATION_KERNEL_NOT_EXACT'
        index,merge=matches[0]
        assert all(row['type_type']=='DeallocateOp'for row in operations[index+1:]),'FINAL_ROLE_PUBLICATION_NOT_LAST_WRITER'
        assert len(merge['io_tensors'])==3,'FINAL_ROLE_PUBLICATION_PORTS'
        old,candidate,destination=merge['io_tensors']
        assert destination==body['outputs'][0],'FINAL_ROLE_PUBLICATION_NOT_TERMINAL_OUTPUT'
        descriptor=destination['desc']
        assert old['desc']==candidate['desc']==descriptor,'FINAL_ROLE_PUBLICATION_DESCRIPTOR_CHANGED'
        assert descriptor['shape']==descriptor['local_shape']==[rows,32],'FINAL_ROLE_PUBLICATION_SHAPE_CHANGED'
        memory=descriptor['layout']['memory_desc']
        assert memory['data_type']==precision['descriptor_type']and memory['storage_type']=='Device'and memory['tile_shape']==dict(y=32,x=32),'FINAL_ROLE_PUBLICATION_STORAGE_CHANGED'
        assert memory['memory_config']==dict(tensor_memory_layout='Interleaved',buffer_type='DRAM'),'FINAL_ROLE_PUBLICATION_STORAGE_CHANGED'
        assert descriptor['shard_status']=='Unsharded','FINAL_ROLE_PUBLICATION_STORAGE_CHANGED'
        assert any(value==old for value in body['inputs']),'FINAL_ROLE_PUBLICATION_OLD_STATE_NOT_INPUT'
        # Source may release an input wrapper sharing the returned global ID.
        # Non-forced release is not a physical retirement proof; the existing
        # retained-output/terminal-completion owner remains mandatory. Never
        # infer an alias or permit a forced release from this correspondence.
        assert all(row['type'].get('force')is False for row in operations[index+1:]),'FINAL_ROLE_PUBLICATION_FORCED_RETIREMENT'
        return merge['program'],descriptor,image
    source_program,source_descriptor,source_image=publication(event)
    target_program,target_descriptor,target_image=publication(other)
    assert source_program==target_program,'FINAL_ROLE_PUBLICATION_SCHEDULE_CHANGED'
    assert source_descriptor==target_descriptor,'FINAL_ROLE_PUBLICATION_DESCRIPTOR_CHANGED'
    return other,dict(contract='SOURCE_COMMITTED_EXACT_RAW_STATE_PUBLICATION_V1',source_step=source_step,
        target_step=target_step,source_call=event['call_id'],target_call=other['call_id'],output_port=port,
        source_state_layout=dict(path=str(layout_path),sha256=hashlib.sha256(layout_path.read_bytes()).hexdigest()),
        kernel_source_sha256=hashlib.sha256(expected.encode()).hexdigest(),
        source_image_sha256=source_image,target_image_sha256=target_image,
        exact_physical_publication_schedule=True,original_optimizer_images_unchanged=True,
        optimizer_images_assumed_identical=False,shape_only_or_alias_credit=False)


def original_merge_state_owner(program,plan,modules,route,initial):
    """Identify the old-state INPUT of the exact qualified raw-word merge.

    This owner supplies initial-state safety observations. It is not an alias
    claim about the separately owned future optimizer output.
    """
    from pathlib import Path
    import hashlib,json

    layout_path=Path(plan['original_capture']['path']).parent/'STATE_LAYOUT.json'
    layout=json.loads(layout_path.read_text());rows,columns=layout['physical_optimizer_shape']
    assert columns==32 and rows%3==0,'INITIAL_STATE_PHYSICAL_LAYOUT_CHANGED'
    plane_rows=rows//3
    regions=tuple((plane*plane_rows//32+region['page_offset'],*region['physical_shape'],*region['logical_shape'])
                  for plane in range(3)for region in layout['regions']if region['parameter_name']is not None)
    from .native_state_dtype import physical_publication_plan
    expected=physical_publication_plan(layout,rows,regions).kernel_source()
    operation=program['blocks'][route['producer_block']][route['producer_event']]
    body=modules[operation['binary_id']]['programs'][operation['program']]
    generic=[row['type']for row in body['operations']if row['type_type']=='GenericOp']
    matches=[row for row in generic if len(row['program']['kernels'])==1
             and row['program']['kernels'][0]['source']==expected]
    assert len(matches)==1,'INITIAL_STATE_PUBLICATION_KERNEL_NOT_EXACT'
    merge,=matches;original,candidate,destination=merge['io_tensors']
    assert len(body['outputs'])==1 and destination==body['outputs'][0],'INITIAL_STATE_PUBLICATION_NOT_TERMINAL_OUTPUT'
    indices=[index for index,value in enumerate(body['inputs'])if value==original]
    assert len(indices)==1,'INITIAL_STATE_ORIGINAL_MERGE_INPUT_NOT_EXPLICIT'
    index,=indices;root=operation['inputs'][index]
    events={value:row for row in plan['events']for value in row['outputs']}
    views=[]
    while root not in initial:
        event=events[root]
        assert event['kind']=='toLayout'and len(event['inputs'])==1,'INITIAL_STATE_NOT_ORIGINAL_INITIALIZED_OWNER'
        views.append(root);root=event['inputs'][0]
    return root,dict(contract='EXACT_RAW_WORD_MERGE_ORIGINAL_STATE_INPUT_V1',
        source_state_layout=dict(path=str(layout_path),sha256=hashlib.sha256(layout_path.read_bytes()).hexdigest()),
        kernel_source_sha256=hashlib.sha256(expected.encode()).hexdigest(),
        producer_call=operation['source_call'],original_state_input_port=index,
        original_initialized_owner=root,retained_conversion_owners=views,
        future_output_alias_credit=False)

