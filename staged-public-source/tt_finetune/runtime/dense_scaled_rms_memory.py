"""Complete physical ledger for bounded promoted-GQA scaled-RMS replay.

Use actual packed update state, observed norm metadata and linear destinations.
Completed layer caches expire; checkpoints and named gradients remain live.
Serial private phases are MAX, not SUM. No quadratic reservation, optimistic
alias credit, changed numerical formula or enlarged device guard.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .packed_update_memory import dense_packed_update_workspace
from .dense_global_replay_memory import _literal_saved_bytes
from .dense_two_axis_promoted_gqa_attention import require_bounded_geometry,CANDIDATE_POLICY
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan

CONTRACT='scaled_RMS_promoted_GQA_physical_packing_checkpoint_bound_lifetimes_v1'


def _bytes(shape,dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)


@dataclass(frozen=True)
class PromotedGQAWorkspace:
    tokens:int
    dimension:int
    query_heads:int
    kv_heads:int
    batch_size:int=1

    def plans(self):
        return require_bounded_geometry(tokens=self.tokens,dimension=self.dimension,
            query_heads=self.query_heads,kv_heads=self.kv_heads,batch_size=self.batch_size)

    def destination_specs(self):
        _,p,_=self.plans();group=BoundedGQAReducePlan(self.batch_size,self.query_heads,self.kv_heads,self.tokens,self.dimension)
        out={n:(p.vector_shape,torch.float32) for n in ('statistics.pv','dq.raw','dk.raw','dv.raw')}
        out.update({n:(p.statistics_shape,torch.float32) for n in ('maximum','inverse','row_correction')})
        out.update({n:(group.output_shape,torch.bfloat16) for n in ('dk.group','dv.group')})
        return out

    def provenance(self):
        _,p,b=self.plans();q=(self.batch_size*self.query_heads*self.tokens,self.dimension);k=(self.batch_size*self.kv_heads*self.tokens,self.dimension)
        group=BoundedGQAReducePlan(self.batch_size,self.query_heads,self.kv_heads,self.tokens,self.dimension)
        specs=self.destination_specs()
        # Existing promoted position owners retain repeated F32 cos/sin/sign
        # for BOTH Q/K. No assumed sharing or deletion of an unused sign table.
        frozen=3*(_bytes(q,torch.float32)+_bytes(k,torch.float32))
        checkpoint=_bytes(q,torch.float32)+_bytes(k,torch.float32)+2*_bytes(k)+2*_bytes(p.statistics_shape,torch.float32)
        # Position head transport / inverse DPS: raw BF16 rows and widened
        # operands/zero-sign destinations; all are per serial containing layer.
        position_dest=8*_bytes(q)+8*_bytes(k)+8*_bytes(q,torch.float32)+8*_bytes(k,torch.float32)
        # The live joint Query producer survives its SDK BF16 cast until qs
        # retires. One additional LINEAR transient, not a layer checkpoint or
        # a permanent destination and never an attention score plane.
        joint_query_primal=_bytes(q,torch.float32)
        private=10*_bytes(q,torch.float32)+8*_bytes(q)+joint_query_primal
        return dict(physical_sequence=self.tokens,physical_batch_size=self.batch_size,physical_head_dimension=self.dimension,
            query_heads=self.query_heads,kv_heads=self.kv_heads,attention_tile=[32,32],
            destination_specs={n:dict(shape=list(s),dtype=str(t),physical_tiled_bytes=_bytes(s,t)) for n,(s,t) in specs.items()},
            attention_destination_bytes=sum(_bytes(s,t) for s,t in specs.values()),
            position_destination_reserve_bytes=position_dest,frozen_position_bytes=frozen,
            six_linear_checkpoint_bytes=checkpoint,serial_conversion_MAX_not_SUM_bytes=private,
            live_joint_FP32_query_primal_transient_bytes=joint_query_primal,
            source_L1_CB_bytes_per_core_by_phase=dict(forward=p.cb_bytes,
                **{phase:plan.cb_bytes for phase,plan in b.items()},ordered_group=group.cb_bytes),
            L1_CB_phases_NOT_added_to_DRAM=True,quadratic_attention_storage_bytes=0,
            numerical_and_measured_physical_acceptance=False)


def _norm_metadata(norm,rows):
    from .dense_rms_norm_caller import _OPS,_decode
    from .dense_native_rms_norm import _node_references
    from .dense_scaled_rms_norm import require_branch_rounded_rms
    caller=norm.native_caller;shape=(1,rows,caller.hidden_width)
    require_branch_rounded_rms(caller)
    values={0:torch.empty(shape,dtype=torch.bfloat16,device='meta'),
            1:torch.empty((caller.hidden_width,),dtype=torch.bfloat16,device='meta'),
            2:torch.empty(shape,dtype=torch.bfloat16,device='meta')}
    forward=backward=0
    for label,nodes in (('forward',caller.forward_nodes),('backward',caller.backward_nodes)):
        total=0
        for n in nodes:
            value=_OPS[n.operator](*(_decode(v,values,shape) for v in n.args),
                **{k:_decode(v,values,shape) for k,v in n.kwargs})
            if value.dtype!=n.dtype:raise ValueError('scaled RMS memory metadata changed observed norm dtype')
            values[n.output]=value;total+=_bytes(value.shape,value.dtype)
        if label=='forward':forward=total
        else:backward=total
    needed=set().union(*(_node_references(n) for n in caller.backward_nodes))-{n.output for n in caller.backward_nodes}-{2}
    return dict(saved_bytes=_literal_saved_bytes(norm,rows)+(int(0 in needed)*_bytes((rows,caller.hidden_width))),
        serial_private_bytes=max(forward,backward),
        frozen_bytes=_bytes((1,caller.hidden_width))+_bytes((1,1),torch.float32))


def admit_scaled_rms_memory(canonical,selection,*,packed,plan):
    if (selection.canonical is not canonical or packed.canonical is not canonical
            or selection.attention_memory_policy!=CANDIDATE_POLICY or packed.shape.batch_size!=selection.batch_size
            or plan.batch_size!=selection.batch_size
            or plan.architecture.dtype!='bfloat16' or packed.shape.sequence_length not in selection.sequence_buckets):
        raise ValueError('scaled RMS memory needs actual same-canonical bounded BF16 batch selection and packing')
    logical=sum(v.numel() for v in canonical.logical_state().values())
    if logical!=plan.lora_parameter_count:raise ValueError('scaled RMS memory cannot replace unidentified logical adapter baseline')
    credit, hidden_credit = logical * 12, plan.hidden_checkpoint_baseline_bytes
    frozen=plan.estimated_device_bytes-credit-hidden_credit
    if frozen!=2*plan.estimated_base_parameter_count or frozen<=0:
        raise ValueError('scaled RMS memory cannot replace unidentified frozen/six-hidden baseline')
    update=dense_packed_update_workspace(packed).provenance()
    positions=persistent=active=compact_active=0;ledgers={};compact_ledgers={}
    for sequence in selection.sequence_buckets:
        rows=selection.batch_size*sequence
        layers=[];checkpoints=0
        for i,layer in enumerate(canonical.layers):
            d=canonical.architecture.for_layer(i)
            w=PromotedGQAWorkspace(sequence,d.head_dimension,d.attention_heads,d.kv_heads,selection.batch_size).provenance()
            positions+=w['frozen_position_bytes']
            cache=w['attention_destination_bytes']+w['position_destination_reserve_bytes']
            saved=w['six_linear_checkpoint_bytes'];private=w['serial_conversion_MAX_not_SUM_bytes'];named=0
            for p in layer.projections:
                out,inp=p.weight_out_in.shape;r=(p.logical_rank+31)//32*32
                cache+=sum(_bytes(s) for s in ((rows,out),(rows,r),(rows,inp),p.lora_a.shape,p.lora_b.shape))
                saved+=_bytes((rows,inp))+_bytes((rows,r))
                named+=_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape)
                private=max(private,_bytes((rows,6*inp+6*out+3*r))+_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
            # Actual gate/up replay checkpoints, product + chunked activation
            # pair DPS, and scalar residual/adjoint destinations. No source alias credit.
            saved+=2*_bytes((rows,d.intermediate_size))
            cache+=3*_bytes((rows,d.intermediate_size))+8*_bytes((rows,d.hidden_size))
            for norm in (layer.input_norm,layer.post_norm):
                n=_norm_metadata(norm,rows);saved+=n['saved_bytes'];persistent+=n['frozen_bytes']
                private=max(private,n['serial_private_bytes'])
            layers.append(dict(layer=i,saved_checkpoint_bytes=saved,destination_cache_bytes=cache,
                named_gradient_bytes=named,serial_private_MAX_not_SUM_bytes=private,attention_workspace=w))
            checkpoints+=saved
        h=canonical.architecture.hidden_size;n=_norm_metadata(canonical.final_norm,rows)
        persistent+=n['frozen_bytes']
        # Actual public scalar head ends with FP32 logits, not RAW's BF16 CE.
        plane=_bytes((rows,canonical.architecture.vocabulary_size),torch.float32)
        persistent+=plane+8*_bytes((rows,h))+4*_bytes((rows,h),torch.float32)
        loss_private=7*plane+16*rows*h+16*rows
        prefix=0;named_suffix=sum(l['named_gradient_bytes'] for l in layers);fw=[];bw=[]
        for l in layers:
            prefix+=l['saved_checkpoint_bytes'];local=l['destination_cache_bytes']+l['serial_private_MAX_not_SUM_bytes']
            fw.append(prefix+local);bw.append(prefix+named_suffix+local);named_suffix-=l['named_gradient_bytes']
        named=sum(l['named_gradient_bytes'] for l in layers);terminal=3*_bytes((rows,h))
        phases=dict(forward=max(fw)+terminal,causal_loss=checkpoints+2*n['saved_bytes']+max(loss_private,n['serial_private_bytes'])+terminal,
            backward=max(bw)+terminal,gradient_packing=named+update['raw_gradient_bytes']+terminal,
            packed_update=named+update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes']+terminal)
        active=max(active,max(phases.values()))
        ledgers[sequence]=dict(layers=layers,all_layer_checkpoint_bytes=checkpoints,phase_bytes=phases,
            public_FP32_logit_plane_bytes=plane,public_loss_private_bytes=loss_private,
            actual_cache_only_retirement_at_existing_boundary=True,unproven_alias_credit_bytes=0)
        # The original JOINT trajectory still executes completely. Only
        # completed checkpoints are replaced by their actual joint input;
        # one same-layer checkpoint is reconstructed at reverse backward.
        inputs=[_bytes((rows,canonical.architecture.for_layer(l['layer']).hidden_size)) for l in layers]
        prefix=0;named_suffix=named;compact_fw=[];compact_bw=[]
        for l,input_bytes in zip(layers,inputs,strict=True):
            prefix+=input_bytes
            local=l['saved_checkpoint_bytes']+l['destination_cache_bytes']+l['serial_private_MAX_not_SUM_bytes']
            compact_fw.append(prefix+local)
            compact_bw.append(prefix+named_suffix+local)
            named_suffix-=l['named_gradient_bytes']
        compact_phases=dict(phases,forward=max(compact_fw)+terminal,
            causal_loss=sum(inputs)+2*n['saved_bytes']+max(loss_private,n['serial_private_bytes'])+terminal,
            backward=max(compact_bw)+terminal)
        compact_active=max(compact_active,max(compact_phases.values()))
        compact_ledgers[sequence]=dict(ledgers[sequence],phase_bytes=compact_phases,
            all_layer_joint_input_bytes=sum(inputs),joint_input_bytes_per_layer=inputs,
            joint_forward_windows=compact_fw,joint_backward_windows=compact_bw,
            maximum_live_expanded_checkpoint_layers=1,
            inputs_are_original_joint_NOT_reported_SDK=True,
            original_full_checkpoint_phase_bytes=phases)
    refreshed=len(selection.sequence_buckets)*sum(_bytes(r.physical_shape) for r in packed.regions)
    common=frozen+update['persistent_buffer_reserve_bytes']+refreshed+positions+persistent
    total=common+active
    full_joint_total=total
    compact=False
    if total>selection.budget_bytes:
        compact_total=common+compact_active
        if compact_total<=selection.budget_bytes:
            compact=True;total=compact_total;active=compact_active;ledgers=compact_ledgers
    if estimated_memory_rejected(total,selection.budget_bytes):
        raise MemoryError(f'SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: scaled RMS complete physical estimate {total}, joint-input local replay estimate {common+compact_active}, exceed budget {selection.budget_bytes}; NOT measured hardware capacity')
    result=dict(contract=CONTRACT,estimated_device_bytes=total,budget_bytes=selection.budget_bytes,
        physical_sequence_buckets=list(selection.sequence_buckets),physical_batch_size=selection.batch_size,
        unchanged_frozen_baseline_bytes=frozen,logical_adapter_baseline_replaced_bytes=credit,
        six_hidden_baseline_replaced_bytes=hidden_credit,packed_update_workspace=update,
        refreshed_adapter_matrix_reserve_bytes=refreshed,bucket_private_frozen_position_bytes=positions,
        persistent_frozen_norm_and_logit_destination_bytes=persistent,common_persistent_bytes=common,
        serial_active_phase_MAX_not_SUM_bytes=active,physical_bucket_engine_ledgers=ledgers,
        actual_completed_layer_cache_retirement=True,global_joint_replay_all_checkpoints_overlap_loss=not compact,
        base_terms_replaced_NOT_double_counted=True,
        device_budget_unchanged=True,quadratic_attention_storage_bytes=0,
        complete_physical_peak='UNKNOWN',estimate_NOT_measured_capacity=True,numerical_or_lifecycle_accepted=False)
    if compact:
        from .dense_joint_checkpoint_lifetime import JOINT_INPUT_REPLAY_SCHEDULE
        result.update(replay_checkpoint_schedule=JOINT_INPUT_REPLAY_SCHEDULE,
            original_full_checkpoint_estimated_device_bytes=full_joint_total,
            maximum_live_expanded_checkpoint_layers=1,
            inputs_are_original_joint_NOT_reported_SDK=True)
    return result
