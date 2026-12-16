"""Opt-in component candidate for the literal safe-streamed FP32 adjoint.

Explicit public selection only. Keep the original query-chunk and GQA
accumulation boundaries, replacing only each chunk's quadratic-width matrix
operations with fixed two-axis native loops. No reference/CPU/autograd fallback.
"""
import math
import os
from dataclasses import dataclass
import torch

from ..kernels.tt_lang_two_axis_query_chunk import (
    QueryChunkGeometry,QueryChunkForwardPlan,QueryChunkBackwardPlan,build_query_chunk)

POLICY_ENV='TT_FINETUNE_SAFE_STREAMED_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'


def safe_attention_adjoint_class(legacy):
    requested=os.environ.get(POLICY_ENV,'legacy')
    if requested=='legacy':return legacy
    if requested!=CANDIDATE_POLICY:raise ValueError('unknown safe-streamed attention memory policy')
    from .streamed_safe_attention import SafeStreamedFP32Adjoint
    if legacy is not SafeStreamedFP32Adjoint:
        raise ValueError('two-axis safe candidate requires the explicit original FP32 query-chunk contract')
    return TwoAxisSafeStreamedFP32Adjoint


@dataclass(frozen=True)
class TwoAxisSafeStreamedWorkspace:
    """Actual bounded adjoint destinations, not the legacy Cq-by-S owner.

    Only a completed layer's backward owns this cache. Its existing synchronous
    boundary materializes returned gradients before dropping backward.* roots.
    Saved BF16 forward checkpoints and the second replay-forward bank remain
    separately reserved for ALL layers; they are not this serial workspace.
    """
    sequence_length: int
    query_heads: int
    kv_heads: int
    head_dim: int
    query_chunk_tokens: int = 128
    batch_size: int = 1
    simultaneous_workspace_layers = 1

    def __post_init__(self):
        values = (self.sequence_length, self.query_heads, self.kv_heads,
            self.head_dim, self.query_chunk_tokens, self.batch_size)
        if (any(type(v) is not int or v <= 0 for v in values)
                or any(v % 32 for v in (self.sequence_length, self.head_dim, self.query_chunk_tokens))
                or self.query_heads % self.kv_heads):
            raise ValueError('two-axis safe workspace needs actual tiled complete GQA geometry')

    def destination_shapes(self):
        s, h, d, chunk = self.sequence_length, self.query_heads, self.head_dim, self.query_chunk_tokens
        counts = {min(chunk, s)}
        if s % chunk:
            counts.add(s % chunk)
        result = {}
        for count in sorted(counts):
            key = 'query' + str(count) + '.'
            for role in ('unused_forward', 'dq'):
                result[key + role] = (self.batch_size * h * count, d)
            for role in ('maximum', 'inverse', 'correction'):
                result[key + role] = (self.batch_size * h * count, 32)
        result.update(dk_part=(self.batch_size * h * s, d), dv_part=(self.batch_size * h * s, d))
        return result

    @property
    def destination_bytes(self):
        return 4 * sum(math.prod(shape) for shape in self.destination_shapes().values())

    @property
    def persistent_mask_bytes(self):
        return 0  # Predicate is generated inside the fixed32x32 native tile.

    def transient_components(self):
        s, h, k, d = self.sequence_length, self.query_heads, self.kv_heads, self.head_dim
        vector = 4 * self.batch_size * s * h * d
        return dict(FP32_expanded_Q_K_V_dY=4 * vector,
            FP32_accumulator_old_new_and_scaled_partial_overlap=6 * vector,
            FP32_dQ_parts_and_concatenation=2 * vector,
            BF16_dQ_terminal_and_transport=vector,
            FP32_reduced_GQA_and_BF16_terminals_and_transport=16 * self.batch_size * s * k * d)

    @property
    def transient_bytes(self):
        return sum(self.transient_components().values())

    def provenance(self):
        return dict(contract='two_axis_safe_streamed_completed_layer_workspace_v1',
            sequence_length=self.sequence_length, query_heads=self.query_heads, kv_heads=self.kv_heads,
            head_dim=self.head_dim, query_chunk_tokens=self.query_chunk_tokens,
            **(dict(physical_batch_size=self.batch_size) if self.batch_size != 1 else {}),
            destination_shapes=self.destination_shapes(), destination_bytes=self.destination_bytes,
            persistent_mask_bytes=0, transient_components=self.transient_components(), transient_bytes=self.transient_bytes,
            temporary_layer_concurrency=1, completed_backward_destination_prefix='backward.safe_streamed',
            requires_existing_synchronous_completed_layer_retirement=True,
            all_layer_saved_BF16_inputs_and_replay_forward_bank_separately_reserved=True,
            attention_tiles=[32, 32], no_Cq_times_S_or_S_times_Ck_attention_workspace=True,
            source_derived_reservation_NOT_measured_capacity=True)


def safe_streamed_workspace_class():
    """Bind estimates to the SAME selector used by the actual layer owner."""
    from .streamed_safe_attention import SafeStreamedFP32Adjoint, SafeStreamedWorkspace
    selected = safe_attention_adjoint_class(SafeStreamedFP32Adjoint)
    return TwoAxisSafeStreamedWorkspace if selected is TwoAxisSafeStreamedFP32Adjoint else SafeStreamedWorkspace


class TwoAxisSafeStreamedFP32Adjoint:
    completed_backward_destination_prefix = 'backward.safe_streamed'

    def __init__(self,*,query_chunk_tokens,scale,destinations,prefix,kernel_policy=None):
        if (type(query_chunk_tokens) is not int or query_chunk_tokens<=0 or query_chunk_tokens%32
                or isinstance(scale,bool) or not isinstance(scale,(int,float))
                or not math.isfinite(scale) or scale<=0 or not prefix
                or destinations.device.type!='xla'):
            raise ValueError('two-axis safe adjoint needs its explicit query-chunk/scale/device contract')
        self.chunk,self.scale,self.destinations,self.prefix=query_chunk_tokens,float(scale),destinations,prefix
        from ..kernels.tt_lang_query_chunk_execution import (
            QueryChunkExecutionPolicy, current_query_chunk_execution_policy,
        )
        if kernel_policy is None:
            kernel_policy = current_query_chunk_execution_policy()
        if kernel_policy is not None and not isinstance(kernel_policy, QueryChunkExecutionPolicy):
            raise ValueError('two-axis adjoint requires an explicit typed kernel execution policy')
        self._kernel_policy=kernel_policy
        self._selected_public_policy=os.environ.get(POLICY_ENV,'legacy')==CANDIDATE_POLICY
        self.calls=0;self.chunks=[]
        self.grouped_attention_calls = 0

    def _retire(self,*ts):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(ts),allow_materialized_aliases=True)

    def _buffer(self,name,shape):
        return self.destinations.buffer(self.prefix+'.'+name,shape,torch.float32)

    def _plan(self,geometry,phase='forward'):
        if self._kernel_policy is None:
            return QueryChunkForwardPlan(geometry) if phase=='forward' else QueryChunkBackwardPlan(geometry,phase)
        from ..kernels.tt_lang_query_chunk_execution import query_chunk_execution_plan
        return query_chunk_execution_plan(geometry,phase,policy=self._kernel_policy)

    def _operation(self,plan):
        if self._kernel_policy is not None and self._kernel_policy.selected:
            from ..kernels.tt_lang_query_chunk_execution import build_query_chunk_execution
            return build_query_chunk_execution(plan)
        return build_query_chunk(plan)

    def _chunk(self,q,k,v,dy,*,start):
        b,h,c,d=q.shape;s=k.shape[2]
        geometry=QueryChunkGeometry(b,h,s,d,query_tokens=c,query_start=start,score_scale=self.scale)
        forward=self._plan(geometry)
        operands=self._retire(q.reshape(forward.vector_shape),k.reshape(forward.key_value_shape),
            v.reshape(forward.key_value_shape),dy.reshape(forward.vector_shape))
        # Only query-vector/statistic shapes differ at a tail. Full-S part
        # buffers have identical names across chunks, never query offsets.
        key='query'+str(c)+'.'
        targets=[self._buffer(key+'unused_forward',forward.vector_shape),
            self._buffer(key+'maximum',forward.statistics_shape),self._buffer(key+'inverse',forward.statistics_shape)]
        out,maximum,inverse=self._retire(*self._operation(forward)(*operands[:3],*targets))
        del out
        common=(*operands,maximum,inverse)
        correction=self._buffer(key+'correction',forward.statistics_shape)
        correction,=self._retire(self._operation(self._plan(geometry,'row_correction'))(*common,correction))
        dq=self._buffer(key+'dq',forward.vector_shape)
        dq,=self._retire(self._operation(self._plan(geometry,'dq'))(*common,correction,dq))
        dk,dv=(self._buffer(n,forward.key_value_shape) for n in ('dk_part','dv_part'))
        dk,dv=self._retire(*self._operation(self._plan(geometry,'dkdv'))(*common,correction,dk,dv))
        return self._retire(dq.reshape(b,h,c,d),dk.reshape(b,h,s,d),dv.reshape(b,h,s,d))

    @torch.no_grad()
    def __call__(self,q,k,v,dy):
        from ..kernels.original_ordered_attention.selection import width_scope
        with width_scope(q.shape[2] if q.ndim == 4 else None):
            return self._execute(q,k,v,dy)

    def _execute(self,q,k,v,dy):
        if (q.ndim!=4 or k.shape!=v.shape or q.shape[0]!=1 or q.shape[2:]!=k.shape[2:]
                or q.shape!=dy.shape or q.shape[1]%k.shape[1] or q.shape[2]%32 or q.shape[3]%32
                or q.device!=self.destinations.device
                or any(t.dtype!=torch.bfloat16 or t.device!=q.device for t in (q,k,v,dy))):
            raise ValueError('two-axis safe adjoint requires actual BF16 B1 causal complete GQA geometry')
        b,h,s,d=q.shape;hk=k.shape[1];group=h//hk
        def repeat(t):return t if group==1 else t[:,:,None].expand(b,hk,group,s,d).reshape(b,h,s,d)
        from ..kernels.original_ordered_attention.selection import (
            causal_packet_route, resolve_attention, use_ordered_kv_page_expansion,
            use_guarded_dq_suffix, use_guarded_row_correction,
        )
        ordered = resolve_attention(b,h,hk,s,d,self.chunk,self.scale)
        if ordered is not None:
            from .streamed_phase_attribution import phase_clock

            phase = phase_clock("attention_transport")
            # The existing GQA expansion is applied before the FP32 owners.
            # The existing group sum and BF16 publication remain after them.
            if use_ordered_kv_page_expansion():
                from ..kernels.tt_lang_ordered_gqa_page_expand import build_ordered_gqa_page_expand
                expand = build_ordered_gqa_page_expand(tokens=s, query_heads=h, kv_heads=hk, width=d)
                key = expand(k.float().reshape(hk*s,d), self._buffer("ordered.k_expand", ordered.vectors))
                value = expand(v.float().reshape(hk*s,d), self._buffer("ordered.v_expand", ordered.vectors))
                inputs = self._retire(q.float().reshape(ordered.vectors), key, value,
                                      dy.float().reshape(ordered.vectors))
            else:
                inputs = self._retire(*(item.reshape(ordered.vectors) for item in
                                    (q.float(), repeat(k).float(), repeat(v).float(), dy.float())))
            phase("fp32_inputs_and_completion")
            causal = causal_packet_route(q.device,self._retire)
            # The preceding typed expansion establishes identical FP32 words
            # for every representative head used by the peer cache.
            gradients, _ = ordered.run(*inputs,
                destination=lambda role, shape: self._buffer("ordered." + role, shape),
                ready=self._retire, causal=causal, guarded_correction=use_guarded_row_correction(causal),
                guarded_dq_suffix=use_guarded_dq_suffix(causal),
                grouped_kv_heads=hk)
            phase("ordered_adjoint")
            raw_q, raw_k, raw_v = gradients
            raw_q, = self._retire(raw_q * self.scale)
            qout = raw_q.reshape(b,h,s,d).bfloat16()
            if group != 1 and ordered.tail_tokens:
                # Keep the literal legacy GQA reduction while qualifying the
                # new partial-epoch composition.
                dk = raw_k.reshape(b,hk,group,s,d).sum(2)
                dv = raw_v.reshape(b,hk,group,s,d).sum(2)
            elif group != 1:
                from ..kernels.original_ordered_attention.group_reduction import FP32GroupReduce, build
                reduction = FP32GroupReduce(b,h,hk,s,d)
                reduce = build(reduction)
                dk, dv = self._retire(
                    reduce(raw_k, self._buffer("ordered.group_dk", reduction.output_shape)),
                    reduce(raw_v, self._buffer("ordered.group_dv", reduction.output_shape)),
                )
                dk = dk.reshape(b,hk,s,d)
                dv = dv.reshape(b,hk,s,d)
            else:
                dk = raw_k.reshape(b,h,s,d)
                dv = raw_v.reshape(b,h,s,d)
            result = self._retire(qout,dk.bfloat16(),dv.bfloat16())
            phase("gqa_reduction_and_bf16_publication")
            self.grouped_attention_calls += 1
            self.calls += 1
            self.chunks = []
            return result
        qf,kf,vf,gf=self._retire(q.float(),repeat(k).float(),repeat(v).float(),dy.float())
        dk,dv=self._retire(torch.zeros_like(kf),torch.zeros_like(vf))
        parts=[];self.chunks=[]
        for start in range(0,s,self.chunk):
            end=min(start+self.chunk,s)
            dq,dkpart,dvpart=self._chunk(qf[:,:,start:end],kf,vf,gf[:,:,start:end],start=start)
            # These are distinct F32 boundaries in the accepted original
            # safe contract. Do not fold scale into dS, combine all chunks'
            # MMA carries, or cast before the final GQA group sum.
            dq,dk,dv=self._retire(dq*self.scale,dk+dkpart*self.scale,dv+dvpart)
            parts.append(dq)
            self.chunks.append(dict(start=start,query_tokens=end-start,key_tokens=s,
                attention_tile=[32,32],full_attention_matrix_bytes=0,custom_calls=4))
        qout=torch.cat(parts,dim=2).bfloat16()
        if group!=1:
            dk=dk.reshape(b,hk,group,s,d).sum(2)
            dv=dv.reshape(b,hk,group,s,d).sum(2)
        result=self._retire(qout,dk.bfloat16(),dv.bfloat16())
        self.calls+=1
        return result

    def provenance(self):
        result=dict(contract='original_safe_streamed_FP32_query_chunks_two_axis_candidate_v1',
            configured_memory_policy=CANDIDATE_POLICY,
            query_chunk_tokens=self.chunk,scale=self.scale,calls=self.calls,chunks=self.chunks,
            score_and_probability_and_gradient_tile=[32,32],query_and_key_tiles_independent_of_S=True,
            literal_dS_transpose_Q=True,FP32_per_chunk_dK_scale_then_add=True,
            GQA_repeat_before_float_and_group_sum_before_terminal_BF16=True,
            no_Cq_times_S_or_S_times_Ck_attention_workspace=True,no_full_mask_tensor=True,
            no_reference_function_or_autograd_or_CPU_fallback=True,numerical_accepted=False,
            source_bounds_NOT_actual_physical_memory_evidence=True,
            registered_public_dispatch=self._selected_public_policy,
            explicit_public_selector_available=True,default_public_selected=False,
            completed_backward_destination_namespace=self.prefix,
            completed_layer_retirement_selected=self.prefix==self.completed_backward_destination_prefix)
        if self._kernel_policy is not None and self._kernel_policy.selected:
            result['kernel_execution_policy']=self._kernel_policy.provenance()
        if self.grouped_attention_calls:
            result['grouped_attention_calls']=self.grouped_attention_calls
        return result


class TwoAxisSafeStreamedFP32QKAdjoint(TwoAxisSafeStreamedFP32Adjoint):
    """Distinct joint-graph FP32 position boundaries, not BF16 promotion.

    The installed TT compiler retains unrounded Q/K position producers and
    unrounded dQ/dK until the inverse-position products. Reuse the SAME native
    query128/two-axis programs and ordered scaled-partial accumulation. The
    previously qualified BF16-primal owner above is unchanged.
    """
    @torch.no_grad()
    def __call__(self,q,k,v,dy):
        if (q.ndim!=4 or k.shape!=v.shape or q.shape[0]<=0 or q.shape[0]!=k.shape[0] or q.shape[2:]!=k.shape[2:]
                or q.shape!=dy.shape or q.shape[1]%k.shape[1] or q.shape[2]%32 or q.shape[3]%32
                or q.device!=self.destinations.device
                or any(t.device!=q.device for t in (q,k,v,dy))
                or q.dtype!=torch.float32 or k.dtype!=torch.float32
                or v.dtype!=torch.bfloat16 or dy.dtype!=torch.bfloat16):
            raise ValueError('joint safe adjoint requires actual FP32 Q/K and BF16 V/dY causal batch geometry')
        b,h,s,d=q.shape;hk=k.shape[1];group=h//hk
        def repeat(t):return t if group==1 else t[:,:,None].expand(b,hk,group,s,d).reshape(b,h,s,d)
        qf,kf,vf,gf=self._retire(q,repeat(k),repeat(v).float(),dy.float())
        dk,dv=self._retire(torch.zeros_like(kf),torch.zeros_like(vf))
        parts=[];self.chunks=[]
        for start in range(0,s,self.chunk):
            end=min(start+self.chunk,s)
            dq,dkpart,dvpart=self._chunk(qf[:,:,start:end],kf,vf,gf[:,:,start:end],start=start)
            dq,dk,dv=self._retire(dq*self.scale,dk+dkpart*self.scale,dv+dvpart)
            parts.append(dq)
            self.chunks.append(dict(start=start,query_tokens=end-start,key_tokens=s,
                attention_tile=[32,32],full_attention_matrix_bytes=0,custom_calls=4))
        qout=torch.cat(parts,dim=2)
        if group!=1:
            dk=dk.reshape(b,hk,group,s,d).sum(2)
            dv=dv.reshape(b,hk,group,s,d).sum(2)
        result=self._retire(qout,dk,dv.bfloat16())
        self.calls+=1
        return result

    def provenance(self):
        value=super().provenance()
        value.update(primal_boundary='joint_unrounded_FP32_Q_K_BF16_V',
            derivative_boundary='FP32_dQ_dK_until_original_inverse_position_products_BF16_dV',
            default_BF16_primal_owner_NOT_changed=True)
        return value
