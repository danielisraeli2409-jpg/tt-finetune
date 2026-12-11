"""Identical conservative suffix liveness, computed once per source block."""
from .original_streamed_owner_lifetimes import compile_policy as streamed_policy

def suffix_keeps(sequence, final_keep, pins, old_points, queries):
    queries=set(queries);assert all(0<=x<=len(sequence)for x in queries)
    consumers={}
    for point in old_points:consumers.setdefault(point['before_event'],set()).add(point['scalar_cell'])
    live=set(final_keep);result={}
    for i in range(len(sequence),-1,-1):
        live.update(consumers.get(i,()))
        if i in queries:result[i]=sorted(live|pins)
        if i:
            op=sequence[i-1];live.difference_update(op['outputs']);live.update(op['inputs'])
    return result

def compile_policy(program, capture=None, *, phase_partitions=None):
    try:return streamed_policy(program, capture, phase_partitions=phase_partitions)
    except AssertionError as error:
        if str(error)!='OWNER_REGIONS_NOT_REPRESENTED':raise
    return compile_module_dependency_policy(program)


def compile_module_dependency_policy(program):
    """Original module-boundary lifetimes before initializer certification."""
    assert not program['trace_replay']and program['all_submit_inputs_MAY_READ_WRITE']
    assert program['no_physical_alias_or_readonly_credit']
    assert len(program['scalar_module']['definition']['HOST_counter_vector'])==32
    pins=set(program['bootstrap_cache_input_cells_retained_through_device_close'])
    old=program['pre_backward_completion_retirement']['points']
    rows=[('first',program['completion_indices']['first'],program['completion_keep_cells']['first'])]
    rows += [(r['block'],r['completion_index'],r['completion_keep_cells'])for r in program['variant_schedule']['startup']+program['variant_schedule']['cycle']]
    tables={}
    for block,completion,keep in rows:
        seq=program['blocks'][block]
        assert seq[completion]['kind']=='to_host'and seq[completion]['blocking']
        queries={0}|{i for i,op in enumerate(seq[:completion])if i and op['kind']=='submit'}
        tables[block]=suffix_keeps(seq,keep,pins,[x for x in old if x['block']==block],queries)
    points=[dict(block='initialization',before_event=len(program['blocks']['initialization']),
        keep_cells=tables['first'][0],reason='initialization_generation_complete')]
    for block,completion,keep in rows:
        previous=None
        for index in sorted(tables[block]):
            if index==0:continue
            live=tables[block][index]
            if live==previous:continue
            points.append(dict(block=block,before_event=index,keep_cells=live,
                reason='PREPARATION_ONLY_ORIGINAL_MODULE_DEPENDENCY_BOUNDARY'))
            previous=live
    assert len(points)>1
    return dict(schema='streamed_owner_completion_retirement_v1',anchor='private_qualified_counter_input_copy',anchor_shape=[32],
        anchor_dtype='Float32',anchor_bytes=128,anchor_untilize=False,anchor_blocking=True,
        points=points,no_training_graph_or_numerical_input_change=True,
        original_step_and_RNG_commit_boundaries_unchanged=True,
        all_opaque_bootstrap_cache_input_pins_retained=sorted(pins),
        selection='ACTUAL_MODULE_DEPENDENCY_GRAPH;NO_SOURCE_LAYER_TAG_ASSUMPTION',
        preparation_only=True,no_new_recorded_training_CQ_or_retirement=True)
