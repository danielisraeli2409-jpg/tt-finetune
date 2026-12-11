"""Link an already composed physical region to the recurrent typed-cell graph.

No readonly/alias credit or new completion primitive. The sole allowed gap
between the two source operations is independent destination preparation.
Existing completed-owner cuts and exact fixed-point wrapper ownership remain.
"""
import bisect
import copy
from compile_modular_loop_liveness_001 import backward
from compile_variant_completion_liveness_685 import compile_liveness

CONTRACT='TYPED_RECTANGULAR_STATS_CORRECTION_RESIDENT_PAIR_V1'


def ports(metadata, arity, outputs):
    assert len(metadata['programs'])==1
    root=metadata['programs'][0]
    native=[x['type']for x in root['operations']if x['type_type']=='GenericOp']
    assert len(native)==1 and all(x['type_type']in('GenericOp','DeallocateOp')for x in root['operations'])
    operation,=native
    io=operation['io_tensors'];ins=root['inputs'];outs=root['outputs']
    assert len(io)==len(ins)==arity and len(outs)==outputs
    ids=[x['global_id']for x in ins];outids=[x['global_id']for x in outs]
    assert len(set(ids))==len(ids) and len({x['global_id']for x in io})==arity
    logical_inputs=[ids.index(x['global_id'])for x in io]
    logical_outputs=[outids.index(x['global_id'])for x in io[-outputs:]]
    assert all(x['desc']['layout']['memory_desc']==dict(data_type='Float32',
        memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'),
        storage_type='Device',tile_shape=dict(x=32,y=32))for x in io)
    return dict(logical_inputs=logical_inputs,logical_outputs=logical_outputs,
                logical_descriptors=[x['desc']for x in io])


def owner_cuts(program):
    result={name:set()for name in program['blocks']}
    for key in ('owner_completion_retirement','pre_backward_completion_retirement'):
        for point in program[key]['points']:result[point['block']].add(point['before_event'])
    for block,index in program['completion_indices'].items():result[block].add(index)
    for row in program['variant_schedule']['startup']+program['variant_schedule']['cycle']:
        result[row['block']].add(row['completion_index'])
    return result


def link(program, families):
    assert program['all_submit_inputs_MAY_READ_WRITE']and program['no_physical_alias_or_readonly_credit']and not program['trace_replay']
    assert program['experimental_normalization_only_rematerialization']['required_training_outputs_NOT_omitted']
    p=copy.deepcopy(program);by_forward={x['forward_id']:x for x in families}
    assert len(by_forward)==len(families) and families
    old_cuts=owner_cuts(program);removed={};changes=[]
    for block,seq in program['blocks'].items():
        selected=[];replacements={}
        for index,first in enumerate(seq):
            if first['kind']!='submit' or first['binary_id']not in by_forward:continue
            family=by_forward[first['binary_id']];end=index+1
            while end<len(seq)and seq[end]['kind']in('create_borrowed_host','create_owned_host','toLayout'):end+=1
            assert end<len(seq),'RESIDENT_SECOND_PHASE_ABSENT'
            second=seq[end]
            assert second['kind']=='submit'and second['binary_id']==family['correction_id'],'RESIDENT_PHASE_OR_GEOMETRY_MISMATCH'
            assert first['program']==second['program']==0
            assert not any(index<point<=end for point in old_cuts[block]),'RESIDENT_PAIR_CROSSES_EXISTING_COMPLETION_CUT'
            intermediate=seq[index+1:end];live=set(first['outputs'])
            assert not any(set(e['inputs'])&live for e in intermediate),'RESIDENT_PAIR_HAS_EARLY_OUTPUT_CONSUMER'
            # The gap must create only independent destinations. Do not move
            # an arbitrary numerical operation or overwrite an operand.
            gap_outputs={x for e in intermediate for x in e['outputs']}
            assert not gap_outputs&set(first['inputs']),'RESIDENT_GAP_MUTATES_FIRST_PHASE_OPERAND'
            fa=family['forward_ports'];ca=family['correction_ports'];ra=family['region_ports']
            f=[first['inputs'][i]for i in fa['logical_inputs']]
            c=[second['inputs'][i]for i in ca['logical_inputs']]
            fo=[first['outputs'][i]for i in fa['logical_outputs']]
            co=[second['outputs'][i]for i in ca['logical_outputs']]
            assert f[:3]==c[:3] and c[4:6]==fo[1:3],'RESIDENT_QUERY_KEY_VALUE_OR_STATISTICS_BINDING_DIFFERS'
            logical_inputs=f[:3]+[c[3]]+f[3:6]+[c[6]]
            logical_outputs=fo+co
            assert len(logical_inputs)==8 and len(logical_outputs)==4
            inputs=[None]*8;outputs=[None]*4
            for cell,at in zip(logical_inputs,ra['logical_inputs'],strict=True):inputs[at]=cell
            for cell,at in zip(logical_outputs,ra['logical_outputs'],strict=True):outputs[at]=cell
            assert None not in inputs and None not in outputs
            event=copy.deepcopy(second);event.update(binary_id=family['region_id'],inputs=inputs,outputs=outputs)
            replacements[end]=event;selected.append(index)
            changes.append(dict(block=block,forward_event=index,correction_event=end,
                original_forward=copy.deepcopy(first),original_correction=copy.deepcopy(second),combined=event,
                forward_id=family['forward_id'],correction_id=family['correction_id'],region_id=family['region_id']))
        removed[block]=selected
        selected_set=set(selected)
        p['blocks'][block]=[replacements.get(i,e)for i,e in enumerate(seq)if i not in selected_set]
    assert changes,'NO_ELIGIBLE_RESIDENT_PAIR'
    def before(block,index):return index-bisect.bisect_left(removed[block],index)
    for block,index in p['completion_indices'].items():p['completion_indices'][block]=before(block,index)
    for key in ('owner_completion_retirement','pre_backward_completion_retirement'):
        for point in p[key]['points']:point['before_event']=before(point['block'],point['before_event'])
    for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:
        row['completion_index']=before(row['block'],row['completion_index'])
    for row in changes:row['combined_event']=before(row['block'],row['correction_event'])
    original_modules={x['image']['binary_id']for x in p['modules']}
    for family in families:
        assert family['region_id']not in original_modules
        p['modules'].append(copy.deepcopy(family['module']))
    recomputed=compile_liveness(p)
    assert recomputed['completion_keep_cells']==p['completion_keep_cells']
    assert recomputed['variant_schedule']==p['variant_schedule'],'RESIDENT_CHANGE_ALTERS_LOOP_BOUNDARY_LIVENESS'
    assert recomputed['variant_completion_liveness']==p['variant_completion_liveness']
    # Compare exact logical live generations at every original retirement cut,
    # not merely the overall step boundary. All physical owner handling remains
    # in the existing runtime; this grants no physical alias credit.
    cut_counts={}
    for block,seq in program['blocks'].items():
        if block=='initialization':continue
        if block=='first':exit_live=set(program['completion_keep_cells']['first'])
        elif block=='body':exit_live=set(program['completion_keep_cells']['body'])
        else:
            rows=[x for x in program['variant_schedule']['startup']+program['variant_schedule']['cycle']if x['block']==block]
            exit_live=set(rows[0]['completion_keep_cells'])if rows else set()
        def capture(events,points):
            live=set(exit_live);got={len(events):set(live)}
            for i in range(len(events)-1,-1,-1):
                e=events[i];live.difference_update(e['outputs']);live.update(e['inputs'])
                if i in points:got[i]=set(live)
            return got
        old=capture(seq,old_cuts[block]);new=capture(p['blocks'][block],{before(block,i)for i in old_cuts[block]})
        for point in old_cuts[block]:assert old[point]==new[before(block,point)],('RESIDENT_OWNER_CUT_LIVE_GENERATION_DIFFERS',block,point)
        cut_counts[block]=len(old_cuts[block])
    inverse=copy.deepcopy(p)
    for block in program['blocks']:
        for row in reversed([x for x in changes if x['block']==block]):
            at=before(block,row['correction_event']);assert inverse['blocks'][block][at]==row['combined']
            inverse['blocks'][block][at]=row['original_correction']
            inverse['blocks'][block].insert(before(block,row['forward_event']),row['original_forward'])
    for field in ('completion_indices','owner_completion_retirement','pre_backward_completion_retirement','variant_schedule','modules'):
        inverse[field]=copy.deepcopy(program[field])
    assert inverse==program,'RESIDENT_NON_PAIR_GRAPH_FIELD_CHANGED'
    p['experimental_resident_pairs']=dict(contract=CONTRACT,source_operation_order_and_all_training_math_preserved=True,
        existing_owner_completion_cuts_and_all_boundary_keep_sets_preserved=True,
        whole_step_HOST_autonomy=False,per_block_counts={k:len(v)for k,v in removed.items()})
    proof=dict(contract=CONTRACT,changes=changes,owner_cut_counts=cut_counts,
        all_original_owner_cut_live_generations_equal=True,fixed_point_keep_sets_equal=True,
        no_cut_or_numerical_operation_inside_independent_preparation_gap=True,
        inverse_original_instruction_graph_exact=True,existing_loss_RNG_and_optimizer_commit_boundaries_preserved=True,
        no_alias_readonly_or_cache_lifetime_credit=True,no_new_HOST_scalar_readback_or_wait=True,
        all_non_pair_instructions_layouts_initializers_ports_and_state_bindings_unchanged=True)
    return p,proof
