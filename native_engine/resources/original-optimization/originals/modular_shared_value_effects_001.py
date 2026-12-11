"""Conservative symbolic allocation provenance for an isolated shared-value pass.

This grants NO allocator alias credit. It only checks that opaque IO writes do
not reach the source generations or retained values selected for sharing.
"""
from modular_shared_value_analysis_002 import tensor_ids
VIEW={'ReshapeOp','PermuteOp','SliceOp','ConcatenateHeadsOp','RepeatOp'}
FRESH={'EmptyOp','FullOp','MatmulOp','LinearOp','ReductionOp','EltwiseBinaryOp',
 'EltwiseUnaryOp','EltwiseTernaryWhereOp','EltwiseBinaryCompositeScalarOp',
 'RMSNormOp','LayerNormOp','ConcatOp','PadOp'}
def outputs(op):
    p=op['type']
    if isinstance(p.get('out'),dict) and 'desc' in p['out']:return [p['out']]
    if isinstance(p.get('outputs'),list):return [r for r in p['outputs'] if 'desc' in r]
    return []
def module_effects(program,arguments,scope):
    assert len(program['inputs'])==len(arguments)
    origins={r['global_id']:set(a) for r,a in zip(program['inputs'],arguments,strict=True)}
    descriptors={r['global_id']:r['desc'] for r in program['inputs']};writes=set();opaque=[]
    for i,op in enumerate(program['operations']):
        k=op['type_type'];p=op['type'];out=outputs(op);outids={x['global_id'] for x in out}
        if k=='DeallocateOp':
            assert not p['force'],'FORCED_RETIREMENT_HAS_NO_SHARED_PORT_EFFECT_PROOF'
            # Keep symbolic history;new exports specifically suppress their old
            # retirement. No physical-buffer address reuse assumption is made.
            continue
        if k=='GenericOp':
            io=[x['global_id'] for x in p['io_tensors']];assert all(x in origins for x in io)
            touched=set().union(*(origins[x] for x in io));writes.update(touched);opaque.append(dict(operation=i,IO=io))
            continue
        if not out:continue
        inputs=[x for x in tensor_ids(p) if x not in outids]
        assert all(x in origins for x in inputs),(k,inputs)
        parents=set().union(*(origins[x] for x in inputs)) if inputs else set()
        for r in out:
            gid=r['global_id'];fresh={('fresh',scope,i,gid)}
            if k=='LoadCachedOp':
                assert not p['inputs'];value={('immutable_constant',p['program_hash'],next(j for j,x in enumerate(out) if x['global_id']==gid))}
            elif k in VIEW:value=parents|fresh
            elif k=='ToLayoutOp':
                a=descriptors[p['in']['global_id']]['layout']['memory_desc'];b=r['desc']['layout']['memory_desc']
                # Different physical dtype/storage/tile requires a new allocation;
                # same-layout conversions remain conservative possible aliases.
                value=fresh if any(a.get(t)!=b.get(t) for t in ('data_type','storage_type','tile_shape')) else parents|fresh
            elif k=='TypecastOp':
                dtype=descriptors[p['in']['global_id']]['layout']['memory_desc']['data_type']
                value=fresh if dtype!=r['desc']['layout']['memory_desc']['data_type'] else parents|fresh
            elif k in FRESH:value=fresh
            else:
                value=parents|fresh;writes.update(parents);opaque.append(dict(operation=i,unknown=k))
            origins[gid]=value;descriptors[gid]=r['desc']
    assert all(r['global_id'] in origins for r in program['outputs'])
    return dict(origins=origins,writes=writes,opaque=opaque,
        results=[origins[r['global_id']] for r in program['outputs']])

def prove_outer(plan,docs,selected_pairs):
    cells={};summaries=[];pending={};pair_by_producer={(x['block'],x['producer_event']):x for x in selected_pairs}
    pair_by_consumer={(x['block'],x['consumer_event']):x for x in selected_pairs}
    layout={x['label']:docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']['layout']['memory_desc'] for x in plan['layouts']}
    def bind(rows):
        old=dict(cells)
        for row in rows:cells[row['destination']]=old[row['source']] if row['kind']=='cell' else {('scalar',row['port'])}
    def execute(block,epoch):
        for n,e in enumerate(plan['blocks'][block]):
            key=block,n;args=[cells[x] for x in e['inputs']]
            if e['kind'].startswith('create_'):result=[{('HOST_fresh',epoch,e['source_call'])}];writes=set()
            elif e['kind']=='toLayout':
                # CPU-created vectors have fresh retained backing. Device
                # conversions otherwise MAY alias;do not use dtype shapes as
                # a substitute for actual allocation provenance.
                cpu=all(x[0]=='HOST_fresh' for x in args[0]);target=layout[e['layout']]['storage_type']
                result=[{('HOST_to_DEVICE_fresh',epoch,e['source_call'])}] if cpu and target=='Device' else [args[0]|{('outer_layout',epoch,n)}];writes=set()
            elif e['kind']=='to_host':result=[{('HOST_read',epoch,n,j)} for j in e['outputs']];writes=set()
            else:
                program=docs[e['binary_id']]['programs'][e['program']]
                effect=module_effects(program,args,(epoch,e['source_call']));result=effect['results'];writes=effect['writes']
                if key in pair_by_producer:
                    pair=pair_by_producer[key];shared=set().union(*(effect['origins'][x] for x in pair['plan']['producer_exports']))
                    used=set(pair['producer_shared_root_cells']);roots=set().union(*(cells[x] for x in used))
                    assert not ((shared|roots)&writes),'PRODUCER_MAY_WRITE_SHARED_VALUES_OR_SOURCE_GENERATIONS'
                    pending[(epoch,pair['producer_event'])]=dict(origins=shared|roots,pair=pair)
                if key in pair_by_consumer:
                    pair=pair_by_consumer[key];p=pending.pop((epoch,pair['producer_event']))
                    assert not (p['origins']&writes),'CONSUMER_MAY_MUTATE_SHARED_INPUTS'
                    summaries.append(dict(epoch=epoch,block=block,producer_event=pair['producer_event'],consumer_event=n,
                        opaque_writes_disjoint=True,original_tensor_ownership_retained=True))
            for p in pending.values():
                if p['pair']['block']==block and n>p['pair']['producer_event']:
                    assert not (writes&p['origins']),'INTERVENING_WRITER_INVALIDATES_SHARED_VALUE'
            assert len(result)==len(e['outputs'])
            cells.update(zip(e['outputs'],result,strict=True))
    execute('initialization','init');execute('first','first');bind(plan['first_bindings']);execute('body','body1')
    bind(plan['steady_bindings']);execute('body','body2');assert not pending
    return dict(status='STATIC_RETAINED_ALLOCATION_AND_IO_EFFECT_PROOF_PASS',cases=summaries,
        unknown_owners_conservatively_may_write=True,no_allocator_alias_or_readonly_permission_added=True,
        first_and_both_phi_transitions_checked=True,scope='pinned current source and declared Generic IO ownership;not arbitrary unqualified kernels')
