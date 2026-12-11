"""Physical packing/lifetime ledger for bounded centered/shared-norm replay.

Use actual typed NoPE/interleaved bucket observations, actual update packing
and actual centered norm metadata. This is the GLOBAL joint-replay lifecycle:
all live checkpoints overlap the public loss. Scratch caches retire at completed
layer boundaries. Serial private phases are MAX, not SUM. No S² reservation,
invented tensor aliases, changed device guard or measured-capacity claim.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .packed_update_memory import dense_packed_update_workspace
from .dense_two_axis_centered_attention import CANDIDATE_POLICY,require_bounded_geometry
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan
from .public_logits_loss_memory import PublicLogitsLossWorkspace

CONTRACT='centered_shared_norm_physical_packing_checkpoint_bound_lifetimes_v1'
SHARED_INPUT_CONTRACT='centered_shared_norm_original_joint_inputs_shared_frozen_sources_v2'


def _bytes(shape,dtype=torch.bfloat16):
    shape=tuple(shape)
    # The actual caller includes one-dimensional raw/cast gamma leaves.
    # Preserve their META ranks; only physical TILE accounting adds leading1.
    physical=(1,)*max(0,2-len(shape))+shape
    return tiled_interleaved_dram_bytes(physical,dtype,bank_count=8,alignment_bytes=64)


def centered_head_workspace(weight,*,tokens,logit_dtype):
    """Actual F.linear layout operands, in addition to the frozen head itself.

    TTNN consumes a tiled copy of the uploaded row-major BF16 head in both
    projection directions. The incoming public gradient can remain live with
    its BF16 layout copy. Scalar DPS banks and saved norm roots are accounted
    by the containing ledger, not charged again here.
    """
    if (not isinstance(weight,torch.Tensor) or weight.ndim!=2 or weight.dtype!=torch.bfloat16
            or type(tokens) is not int or tokens<=0 or tokens%32
            or logit_dtype not in (torch.bfloat16,torch.float32)):
        raise ValueError('centered head memory needs actual BF16 weight and physical token/logit geometry')
    vocabulary,hidden=weight.shape
    layout=_bytes(weight.shape,weight.dtype)
    hidden_layout=_bytes((tokens,hidden))
    raw=_bytes((tokens,vocabulary))
    public=_bytes((tokens,vocabulary),logit_dtype)
    return dict(actual_weight_shape=list(weight.shape),actual_weight_dtype=str(weight.dtype),
        physical_tokens=tokens,weight_layout_copy_bytes=layout,hidden_layout_bytes=hidden_layout,
        raw_BF16_logit_or_gradient_layout_bytes=raw,public_logit_or_gradient_bytes=public,
        private_bytes=layout+hidden_layout+raw+public,
        resident_frozen_weight_and_scalar_DPS_NOT_counted_twice=True,
        estimate_NOT_measured_capacity=True)


def centered_norm_metadata(norm,rows,*,batch_size=1):
    """META replay of this exact centered caller, not an RMS approximation."""
    from .dense_centered_norm_caller import DenseCenteredNormCaller,_OPS,_decode
    from .dense_native_rms_norm import _node_references
    caller=norm.native_caller
    if (not isinstance(caller,DenseCenteredNormCaller) or type(batch_size) is not int
            or batch_size<=0 or type(rows) is not int or rows<=0 or rows%batch_size):
        raise ValueError('centered memory needs the actual centered caller, not a staged/RMS surrogate')
    caller.epsilon
    shape=(batch_size,rows//batch_size,caller.hidden_width)
    values={0:torch.empty(shape,dtype=torch.bfloat16,device='meta'),
        1:torch.empty((caller.hidden_width,),dtype=torch.bfloat16,device='meta'),
        2:torch.empty(shape,dtype=torch.bfloat16,device='meta')}
    sizes={}
    for label,nodes in (('forward',caller.forward_nodes),('backward',caller.backward_nodes)):
        total=0
        for node in nodes:
            v=_OPS[node.operator](*(_decode(x,values,shape) for x in node.args),
                **{k:_decode(x,values,shape) for k,x in node.kwargs})
            if v.dtype!=node.dtype:raise ValueError('centered memory metadata changed an observed dtype')
            values[node.output]=v;total+=_bytes(v.shape,v.dtype)
        sizes[label]=total
    produced={n.output for n in caller.backward_nodes}
    # Literal owner freezes ONLY raw BF16 gamma. Its FP32 source/gamma cast
    # ancestors are real saved roots, not a precomputed RMS gamma prefix.
    needed=set().union(*(_node_references(n) for n in caller.backward_nodes))-produced-{1,2}
    saved={id(values[i]):values[i] for i in needed}
    result=dict(saved_bytes=sum(_bytes(v.shape,v.dtype) for v in saved.values()),
        serial_private_bytes=max(sizes.values()),frozen_bytes=_bytes((caller.hidden_width,)),
        actual_saved_indices=sorted(needed),caller_sha256=caller.sha256)
    if batch_size!=1:result['actual_caller_shape']=list(shape)
    return result


def attention_workspace(*,tokens,dimension,query_heads,kv_heads,rotary,batch_size=1,reference_attention_family=None):
    if type(rotary) is not bool:raise ValueError('centered memory needs observed actual NoPE/interleaved selection')
    if reference_attention_family not in (None,'safe_streamed'):
        raise ValueError('unknown centered reference attention memory family')
    if reference_attention_family=='safe_streamed':
        from .streamed_two_axis_safe_attention import TwoAxisSafeStreamedWorkspace
        w=TwoAxisSafeStreamedWorkspace(tokens,query_heads,kv_heads,dimension,batch_size=batch_size)
        q=(batch_size*query_heads*tokens,dimension);k=(batch_size*kv_heads*tokens,dimension)
        frozen=5*(_bytes(q,torch.float32)+_bytes(k,torch.float32)) if rotary else 0
        specs={'backward.safe_streamed.'+n:(s,torch.float32) for n,s in w.destination_shapes().items()}
        position_cache=(8*(_bytes(q)+_bytes(k))+12*(_bytes(q,torch.float32)+_bytes(k,torch.float32)) if rotary
            else 4*(_bytes(q)+_bytes(k))+_bytes(q,torch.float32))
        checkpoint=_bytes(q,torch.float32)+2*_bytes(k)
        return dict(physical_sequence=tokens,physical_batch_size=batch_size,head_dimension=dimension,
            query_heads=query_heads,kv_heads=kv_heads,actual_rotary=rotary,
            reference_attention_family='safe_streamed',attention_tile=[32,32],frozen_position_bytes=frozen,
            destination_specs={n:dict(shape=list(s),dtype=str(dt),physical_tiled_bytes=_bytes(s,dt)) for n,(s,dt) in specs.items()},
            attention_destination_bytes=sum(_bytes(s,dt) for s,dt in specs.values()),
            position_destination_reserve_bytes=position_cache,six_linear_checkpoint_bytes=checkpoint,
            actual_checkpoint_tensor_count=3,actual_checkpoint='FP32_Q_BF16_K_V',
            serial_conversion_MAX_not_SUM_bytes=w.transient_bytes,
            existing_two_axis_safe_workspace=w.provenance(),full_mask_bytes=0,full_probability_bytes=0,
            quadratic_attention_storage_bytes=0,actual_completed_layer_cache_retirement_required=True,
            estimate_NOT_measured_capacity=True)

    _,forward,backward=require_bounded_geometry(tokens=tokens,dimension=dimension,
        query_heads=query_heads,kv_heads=kv_heads,batch_size=batch_size)
    group=BoundedGQAReducePlan(batch_size,query_heads,kv_heads,tokens,dimension)
    q=(batch_size*query_heads*tokens,dimension);k=(batch_size*kv_heads*tokens,dimension)
    specs={name:(forward.vector_shape,torch.float32) for name in ('joint.pv','dq.raw','dk.raw','dv.raw')}
    specs.update({name:(forward.statistics_shape,torch.float32) for name in ('maximum','inverse','row_correction')})
    specs.update({name:(group.output_shape,torch.bfloat16) for name in ('dk.group','dv.group')})
    # Actual promoted interleaved position owns cos/sin/sign/inverse-sign/zero,
    # all FP32, for BOTH Q and K. NoPE has NONE of those frozen tables.
    frozen=5*(_bytes(q,torch.float32)+_bytes(k,torch.float32)) if rotary else 0
    checkpoint=_bytes(q,torch.float32)+_bytes(k,torch.float32)+2*_bytes(k)+2*_bytes(forward.statistics_shape,torch.float32)
    position_cache=(8*(_bytes(q)+_bytes(k))+12*(_bytes(q,torch.float32)+_bytes(k,torch.float32)) if rotary
        else 4*(_bytes(q)+_bytes(k))+_bytes(q,torch.float32))
    private=10*_bytes(q,torch.float32)+8*_bytes(q)
    return dict(physical_sequence=tokens,physical_batch_size=batch_size,head_dimension=dimension,query_heads=query_heads,kv_heads=kv_heads,
        actual_rotary=rotary,attention_tile=[32,32],frozen_position_bytes=frozen,
        destination_specs={n:dict(shape=list(s),dtype=str(dt),physical_tiled_bytes=_bytes(s,dt)) for n,(s,dt) in specs.items()},
        attention_destination_bytes=sum(_bytes(s,dt) for s,dt in specs.values()),
        position_destination_reserve_bytes=position_cache,six_linear_checkpoint_bytes=checkpoint,
        serial_conversion_MAX_not_SUM_bytes=private,
        source_L1_CB_bytes_per_core_by_phase=dict(forward=forward.cb_bytes,
            **{n:p.cb_bytes for n,p in backward.items()},ordered_group=group.cb_bytes),
        full_mask_bytes=0,full_probability_bytes=0,quadratic_attention_storage_bytes=0,
        actual_completed_layer_cache_retirement_required=True,estimate_NOT_measured_capacity=True)


def admit_centered_replay_memory(canonical,selection,*,packed,plan,attention_buckets):
    from .dense_centered_parallel_layer import DenseCausalBucketContract
    if (selection.canonical is not canonical or packed.canonical is not canonical
            or selection.attention_memory_policy!=CANDIDATE_POLICY
            or packed.shape.batch_size!=selection.batch_size or plan.batch_size!=selection.batch_size or plan.architecture.dtype!='bfloat16'
            or packed.shape.sequence_length not in selection.sequence_buckets
            or set(attention_buckets)!=set(selection.sequence_buckets)):
        raise ValueError('centered memory requires actual same-canonical BF16 batch physical packing and observed buckets')
    from .public_bf16_nll_centered_memory import (
        configured_centered_loss_policy,CenteredReplayLossWorkspace,centered_head_loss_phases,
        memory_contract_for,RESOURCE_CONTRACT,RUNTIME_RESERVE_BYTES)
    from .public_bf16_nll_storage import (PublicBF16NLLGeometry,ROW_TILED_STORAGE_POLICIES,
        BATCHED_WORD_HANDOFF_POLICY,row_tiled_replay_schedule)
    selected_loss=getattr(selection,'public_loss_policy',None)
    bounded_loss=selected_loss is not None
    if bounded_loss and (selected_loss not in ROW_TILED_STORAGE_POLICIES
            or configured_centered_loss_policy()!=selected_loss
            or getattr(selection,'resource_budget_contract',None)!=RESOURCE_CONTRACT
            or not selection.output_contract.post_head_phases
            or any(phase[-1]!=torch.bfloat16 for phase in selection.output_contract.post_head_phases)):
        raise ValueError('centered memory cannot borrow an unselected/unrepresented public loss policy')
    loss_workspaces={}
    logical=sum(t.numel() for t in canonical.logical_state().values())
    if logical!=plan.lora_parameter_count:raise ValueError('centered memory cannot replace an unidentified logical adapter baseline')
    credit, hidden_credit = logical * 12, plan.hidden_checkpoint_baseline_bytes
    frozen=plan.estimated_device_bytes-credit-hidden_credit
    if frozen!=2*plan.estimated_base_parameter_count or frozen<=0:
        raise ValueError('centered memory cannot replace an unidentified frozen/six-hidden baseline')
    update=dense_packed_update_workspace(packed).provenance()
    ledgers={};positions=persistent=active=0;loss_constants=0
    compact_ledgers={};shared_positions=compact_active=0
    for sequence in selection.sequence_buckets:
        batch=selection.batch_size;rows=batch*sequence
        observations=attention_buckets[sequence]
        if set(observations)!=set(range(len(canonical.layers))):
            raise ValueError('centered memory needs every actual layer/bucket observation')
        layers=[];checkpoints=0;position_groups={}
        for index,layer in enumerate(canonical.layers):
            d=canonical.architecture.for_layer(index);observed=observations[index]
            if (not isinstance(observed,DenseCausalBucketContract) or observed.tokens!=sequence or observed.batch_size!=batch
                    or observed.window is not None and sequence>observed.window):
                raise ValueError('centered memory cannot infer an unobserved or non-full-causal physical window')
            w=attention_workspace(tokens=sequence,dimension=d.head_dimension,query_heads=d.attention_heads,
                kv_heads=d.kv_heads,rotary=observed.position is not None,batch_size=batch,
                reference_attention_family=getattr(selection,'reference_attention_family',None))
            positions+=w['frozen_position_bytes']
            if observed.position is not None:
                # These keys match the construction-time pool. Different
                # source words/helpers cannot receive sharing credit.
                for heads in (d.attention_heads,d.kv_heads):
                    key=(sequence,d.head_dimension,heads,tuple(observed.table_sha256),
                        repr(observed.position.provenance()))
                    position_groups[key]=5*_bytes((batch*heads*sequence,d.head_dimension),torch.float32)
            cache=w['attention_destination_bytes']+w['position_destination_reserve_bytes']
            saved=w['six_linear_checkpoint_bytes'];private=w['serial_conversion_MAX_not_SUM_bytes'];named=0
            for p in layer.projections:
                out,inp=p.weight_out_in.shape;r=(p.logical_rank+31)//32*32
                cache+=sum(_bytes(s) for s in ((rows,out),(rows,r),(rows,inp),p.lora_a.shape,p.lora_b.shape))
                saved+=_bytes((rows,inp))+_bytes((rows,r))
                named+=_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape)
                private=max(private,_bytes((rows,6*inp+6*out+3*r))+_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
            saved+=2*_bytes((rows,d.intermediate_size))
            cache+=3*_bytes((rows,d.intermediate_size))+8*_bytes((rows,d.hidden_size))
            norm=centered_norm_metadata(layer.input_norm,rows,batch_size=batch)
            saved+=norm['saved_bytes'];persistent+=norm['frozen_bytes'];private=max(private,norm['serial_private_bytes'])
            layers.append(dict(layer=index,saved_checkpoint_bytes=saved,destination_cache_bytes=cache,
                named_gradient_bytes=named,serial_private_MAX_not_SUM_bytes=private,
                actual_centered_norm=norm,attention_workspace=w))
            checkpoints+=saved
        h=canonical.architecture.hidden_size;v=canonical.architecture.vocabulary_size
        norm=centered_norm_metadata(canonical.final_norm,rows,batch_size=batch);persistent+=norm['frozen_bytes']
        output=selection.output_contract
        dtype=torch.float32 if output.post_head_phases and output.post_head_phases[-1][0]=='cast' else torch.bfloat16
        plane=_bytes((rows,v),dtype)
        # Actual _ScalarPhases caches: reported+joint forward, and joint-only
        # input-adjoint. Cast nodes do not allocate named DPS destinations.
        pre=sum(op!='cast' for op,_,_ in output.pre_head_phases)
        post=sum(op!='cast' for op,_,_ in output.post_head_phases)
        head_cache=3*(pre*_bytes((rows,h))+post*_bytes((rows,v)))
        if bounded_loss:
            head_cache=0
        else:
            persistent+=head_cache+8*_bytes((rows,h))+4*_bytes((rows,h),torch.float32)
        loss_private=7*plane+16*rows*h+16*rows
        # The ordinary loss's batched split/flatten TILE reshapes upload
        # uint32 segment maps owned by the SDK workload cache. Both directions
        # remain live during subsequent head/optimizer phases and steps. The
        # selected bounded row-tiled loss keeps both batch/row reshape maps:
        # prepare_logprob merges shifted examples; completed-gradient assembly
        # splits them back before padding. It omits the ordinary mask/arange,
        # not the cached mapping metadata. These maps outlive serial scratch.
        cached_loss=None
        if bounded_loss and selected_loss==BATCHED_WORD_HANDOFF_POLICY:
            # This separately identified owner copies raw rank3 logits and
            # publishes rank3 gradient words, so neither batch reshape runs.
            # Never grant this credit to the older bounded flatten/concat path.
            cached_loss=dict(cached_reshape_mapping_bytes=0,reshape_mapping_workspaces=[],
                persistent_constant_reserve_bytes=0,
                ordinary_prefix_mask_and_arange_NOT_executed=True,
                actual_lifetime='no_batch_reshape_mapping_created_raw_rank3_words')
        elif bounded_loss:
            loss=PublicLogitsLossWorkspace(batch,sequence,v)
            cached_loss=dict(cached_reshape_mapping_bytes=loss.cached_mapping_bytes,
                reshape_mapping_workspaces=[p.provenance() for p in loss.reshape_plans()],
                persistent_constant_reserve_bytes=loss.cached_mapping_bytes,
                ordinary_prefix_mask_and_arange_NOT_executed=True,
                actual_lifetime='cached_workload_descriptor_until_eviction')
            loss_constants+=loss.cached_mapping_bytes
        else:
            loss=PublicLogitsLossWorkspace(batch,sequence,v)
            cached_loss=dict(loss.provenance(),actual_public_logit_dtype=str(dtype),
                cached_prefix_mask_bytes=plane,private_loss_plane_reserve_bytes=7*plane,
                persistent_constant_reserve_bytes=plane+loss.arange_bytes+loss.cached_mapping_bytes)
            loss_constants+=cached_loss['persistent_constant_reserve_bytes']
        head=centered_head_workspace(canonical.lm_head_weight,tokens=rows,logit_dtype=dtype)
        # Native final norm retires its forward roots before F.linear. The
        # emitted head-adjoint graph retires its layout operands before norm
        # arithmetic, so these private phases are MAX, not SUM.
        head_private=max(head['private_bytes'],norm['serial_private_bytes'])
        # A non-cast POST-head scalar custom call materializes F.linear before
        # CE; a pre-head scalar or cast alone does not establish that fence.
        # Keep unproved head/loss overlap reserved instead of granting credit.
        head_before_loss=post>0
        if bounded_loss and (not head_before_loss or dtype!=torch.bfloat16):
            raise ValueError('centered bounded loss requires an actual BF16 post-head materialization boundary')
        unseparated_head=0 if head_before_loss else head['private_bytes']
        prefix=0;named_suffix=sum(l['named_gradient_bytes'] for l in layers);fw=[];bw=[]
        for layer in layers:
            prefix+=layer['saved_checkpoint_bytes'];local=layer['destination_cache_bytes']+layer['serial_private_MAX_not_SUM_bytes']
            fw.append(prefix+local);bw.append(prefix+named_suffix+local);named_suffix-=layer['named_gradient_bytes']
        named=sum(l['named_gradient_bytes'] for l in layers);terminal=3*_bytes((rows,h))
        phases=dict(forward=max(fw)+terminal,
            head_projection=checkpoints+2*norm['saved_bytes']+head_private+terminal,
            causal_loss=checkpoints+2*norm['saved_bytes']+max(loss_private,norm['serial_private_bytes'])+unseparated_head+terminal,
            backward=max(bw)+terminal,gradient_packing=named+update['raw_gradient_bytes']+terminal,
            packed_update=named+update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes']+terminal)
        workspace=None
        if bounded_loss:
            workspace=CenteredReplayLossWorkspace(PublicBF16NLLGeometry(batch,sequence,v),selected_loss)
            loss_workspaces[sequence]=workspace.provenance()
            loss_private=workspace.private_bytes
            phases.update(centered_head_loss_phases(workspace,retained_inputs=checkpoints,
                norm=norm,head=head,terminal=terminal))
        active=max(active,max(phases.values()))
        inputs=sum(_bytes((rows,canonical.architecture.for_layer(l['layer']).hidden_size)) for l in layers)
        prefix=0;named_suffix=named;compact_fw=[];compact_bw=[]
        for layer in layers:
            prefix+=_bytes((rows,canonical.architecture.for_layer(layer['layer']).hidden_size))
            local=layer['saved_checkpoint_bytes']+layer['destination_cache_bytes']+layer['serial_private_MAX_not_SUM_bytes']
            compact_fw.append(prefix+local);compact_bw.append(prefix+named_suffix+local)
            named_suffix-=layer['named_gradient_bytes']
        compact_phases=dict(phases,forward=max(compact_fw)+terminal,
            head_projection=inputs+2*norm['saved_bytes']+head_private+terminal,
            causal_loss=inputs+2*norm['saved_bytes']+max(loss_private,norm['serial_private_bytes'])+unseparated_head+terminal,
            backward=max(compact_bw)+terminal)
        if bounded_loss:
            compact_phases.update(centered_head_loss_phases(workspace,retained_inputs=inputs,
                norm=norm,head=head,terminal=terminal))
        compact_active=max(compact_active,max(compact_phases.values()))
        shared_positions+=sum(position_groups.values())
        ledgers[sequence]=dict(layers=layers,all_layer_checkpoint_bytes=checkpoints,phase_bytes=phases,
            actual_public_logit_dtype=str(dtype),public_logit_plane_bytes=plane,public_loss_private_bytes=loss_private,
            head_projection_workspace=head,head_projection_private_MAX_not_SUM_bytes=head_private,
            head_materialized_before_loss=head_before_loss,unseparated_head_loss_reserve_bytes=unseparated_head,
            final_norm_saved_bytes=norm['saved_bytes'],final_norm_serial_private_bytes=norm['serial_private_bytes'],
            retained_reported_joint_head_scalar_destinations_bytes=head_cache,
            actual_cache_only_retirement_at_existing_boundary=True,unproven_alias_credit_bytes=0)
        if bounded_loss:
            ledgers[sequence].update(selected_public_bounded_loss_workspace=workspace.provenance(),
                selected_public_bounded_loss_cached_reshape_maps=cached_loss,
                reported_final_norm_checkpoints_live_during_NLL=0,
                JOINT_final_norm_checkpoints_live_during_head_backward=1,
                scalar_destinations_retired_after_each_completed_primitive=True,
                final_norm_hidden_destination_persistent_reserve_bytes=0)
        else:
            ledgers[sequence]['ordinary_public_loss_cached_workspaces']=cached_loss
        compact_ledgers[sequence]=dict(ledgers[sequence],phase_bytes=compact_phases,
            retained_original_joint_input_bytes=inputs,expanded_checkpoint_layers=1,
            shared_immutable_position_groups=len(position_groups))
    refreshed=len(selection.sequence_buckets)*sum(_bytes(r.physical_shape) for r in packed.regions)
    # Native causal edges upload this distinct transpose EVEN when tied and
    # even when the centered F.linear head does not directly consume it.
    head_transpose=_bytes(tuple(reversed(canonical.lm_head_weight.shape)))
    common=frozen+head_transpose+update['persistent_buffer_reserve_bytes']+refreshed+positions+persistent
    runtime=RUNTIME_RESERVE_BYTES if bounded_loss else 0
    common+=runtime+loss_constants
    total=common+active
    coupled_total=total;compact=False
    if total>selection.budget_bytes or bounded_loss or getattr(selection,'reference_attention_family',None)=='safe_streamed':
        # Only take credit for a schedule that the engine explicitly builds:
        # original JOINT inputs, one same-layer remat, construction-time source
        # sharing and no unused transposed head. Loss private planes unchanged.
        common=frozen+update['persistent_buffer_reserve_bytes']+refreshed+shared_positions+persistent+runtime+loss_constants
        total=common+compact_active;compact=True
        ledgers=compact_ledgers;active=compact_active;positions=shared_positions;head_transpose=0
    if estimated_memory_rejected(total,selection.budget_bytes):
        failure=MemoryError(f'SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: centered complete physical estimate {total} exceeds budget {selection.budget_bytes}; NOT measured hardware capacity')
        if bounded_loss:
            # Preserve the actual packed terms even when admission fails.
            # Never require an oversized device run or a guard bypass merely
            # to distinguish the dominant phase from a guessed capacity label.
            failure.centered_memory_estimate=dict(status='HOST_ESTIMATE_BLOCK_NOT_MEASURED_DEVICE_CAPACITY',
                estimated_device_bytes=total,budget_bytes=selection.budget_bytes,
                common_persistent_bytes=common,serial_active_phase_MAX_not_SUM_bytes=active,
                unchanged_frozen_baseline_bytes=frozen,packed_update_workspace=update,
                refreshed_adapter_matrix_reserve_bytes=refreshed,bucket_private_frozen_position_bytes=positions,
                persistent_frozen_norm_and_head_destinations_bytes=persistent,runtime_reserve_bytes=runtime,
                physical_bucket_engine_ledgers=ledgers,physical_capacity_proven=False)
        raise failure
    result=dict(contract=memory_contract_for(selected_loss) if bounded_loss else SHARED_INPUT_CONTRACT if compact else CONTRACT,estimated_device_bytes=total,budget_bytes=selection.budget_bytes,
        physical_sequence_buckets=list(selection.sequence_buckets),physical_batch_size=selection.batch_size,
        unchanged_frozen_baseline_bytes=frozen,logical_adapter_baseline_replaced_bytes=credit,
        six_hidden_baseline_replaced_bytes=hidden_credit,packed_update_workspace=update,
        uploaded_lm_head_transpose_reserve_bytes=head_transpose,refreshed_adapter_matrix_reserve_bytes=refreshed,
        bucket_private_frozen_position_bytes=positions,persistent_frozen_norm_and_head_destinations_bytes=persistent,
        common_persistent_bytes=common,serial_active_phase_MAX_not_SUM_bytes=active,physical_bucket_engine_ledgers=ledgers,
        actual_completed_layer_cache_retirement=True,global_joint_replay_all_checkpoints_overlap_loss=not compact,
        base_terms_replaced_NOT_double_counted=True,device_budget_unchanged=True,quadratic_attention_storage_bytes=0,
        complete_physical_peak='UNKNOWN',estimate_NOT_measured_capacity=True,numerical_or_lifecycle_accepted=False)
    if getattr(selection,'reference_attention_family',None)=='safe_streamed':
        result['reference_attention_family']='safe_streamed'
    if loss_constants:
        result['bounded_public_loss_cached_mapping_bytes' if bounded_loss
            else 'ordinary_public_loss_persistent_constant_bytes']=loss_constants
    if compact:
        from .dense_joint_checkpoint_lifetime import JOINT_INPUT_REPLAY_SCHEDULE,REPORTED_INPUT_REPLAY_SCHEDULE
        from .dense_native_norm_causal_edges import LINEAR_ONLY_UPLOAD_CONTRACT
        safe_reported=getattr(selection,'reference_attention_family',None)=='safe_streamed'
        result.update(replay_checkpoint_schedule=(REPORTED_INPUT_REPLAY_SCHEDULE if safe_reported else JOINT_INPUT_REPLAY_SCHEDULE),
            shared_literal_position_sources=True,output_upload_contract=LINEAR_ONLY_UPLOAD_CONTRACT,
            unselected_all_checkpoint_estimated_device_bytes=coupled_total,
            original_joint_final_hidden_NOT_replaced=True,position_sharing_during_construction=True,
            unused_generic_BF16_rotary_upload_omitted=True,protected_public_loss_reserve_NOT_reduced=not bounded_loss)
        if safe_reported:
            result.pop('original_joint_final_hidden_NOT_replaced')
            result.update(reported_final_hidden_preserved=True,local_joint_outputs_propagated_to_neighbors=False)
            for ledger in ledgers.values():
                ledger['retained_original_reported_input_bytes']=ledger.pop('retained_original_joint_input_bytes')
    if bounded_loss:
        from .execution_planner import HardwareCapabilities
        from .memory_planner import P150A_GUARDED_DRAM_BYTES
        from .public_bf16_nll_centered_memory import require_selected_centered_budget
        result.update(resource_budget_contract=RESOURCE_CONTRACT,runtime_reserve_bytes=runtime,
            public_device_guard_bytes=P150A_GUARDED_DRAM_BYTES,public_device_guard_unchanged=True,
            legacy_default_budget_bytes=HardwareCapabilities().dram_bytes,legacy_admission_relabelled=False,
            device_budget_unchanged=False,
            selected_public_centered_replay_loss_memory=dict(policy=selected_loss,
                loss_storage_schedule=row_tiled_replay_schedule(selected_loss),physical_bucket_workspaces=loss_workspaces,
                head_scalar_cache_lifetime='completed_each_scalar_primitive',
                reported_norm_saved_roots_overlap_NLL=False,
                head_forward_and_JOINT_backward_are_separate=True))
        require_selected_centered_budget(result,selection)
    return result
