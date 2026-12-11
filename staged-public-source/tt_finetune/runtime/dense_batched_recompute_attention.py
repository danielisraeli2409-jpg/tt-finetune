"""Opt-in bounded head-batched eager candidate, NOT public qualification.

Keep the compiled FP32-score/softmax -> BF16-probability contract and actual
batch/head ABI. Checkpoints contain Q/K/V only. Recompute query rows and build
one narrow key-gradient slice, retaining full-query dK/dV reduction instead of
summing separately rounded BF16 partials. No full score, probability, dP, dS or
mask bank is allocated by this owner.

This is deliberately a conservative exact-contract candidate, not a claim of
two-axis online Flash equivalence: normalization still consumes complete keys
for a bounded query slice. Key-slice recomputation trades work for linear
storage. Actual TT words, compiler-private allocations and lifecycle must be
qualified before routing any public model to it. Other numerical semantics
are rejected, never silently replaced with this one.
"""
from dataclasses import dataclass
import math

import torch

from .dense_attention_semantics import DenseAttentionExecutionContract


@dataclass(frozen=True)
class BatchedRecomputeAttentionPlan:
    batch_size:int
    heads:int
    tokens:int
    dimension:int
    query_tile:int=32
    key_tile:int=32
    causal:bool=True
    window:int|None=None
    mask_fill:float=float('-inf')

    def __post_init__(self):
        if (any(type(v) is not int or v<=0 for v in (self.batch_size,self.heads,self.tokens,
                self.dimension,self.query_tile,self.key_tile))
                or self.tokens>=2**31 or any(v%32 for v in (self.tokens,self.query_tile,self.key_tile))
                or type(self.causal) is not bool
                or self.window is not None and (type(self.window) is not int or self.window<=0 or not self.causal)
                or isinstance(self.mask_fill,bool) or not isinstance(self.mask_fill,(int,float))
                or not self.mask_fill<0):
            raise ValueError('bounded batched attention needs actual tiled positive geometry and represented mask semantics')

    def block(self,requested):
        # A single 32-row tile may cover a tiny whole problem. Larger problems
        # never request a whole-sequence square even if the tile ceiling is high.
        return min(requested,max(32,(self.tokens-1)//32*32))

    @property
    def query_rows(self):return self.block(self.query_tile)
    @property
    def key_rows(self):return self.block(self.key_tile)
    @property
    def vector_shape(self):return self.batch_size,self.heads,self.tokens,self.dimension

    def provenance(self):
        b,h,s,d=self.vector_shape;q,k=self.query_rows,self.key_rows
        pad=lambda x:(x+31)//32*32
        # Source-derived upper bounds, NOT runtime allocator observations.
        return dict(contract='head_batched_full_reduction_recompute_v1',batch_size=b,heads=h,
            physical_sequence=s,logical_head_dimension=d,physical_head_dimension=pad(d),
            requested_query_tile=self.query_tile,requested_key_tile=self.key_tile,
            causal=self.causal,local_window=self.window,mask_fill=self.mask_fill,
            actual_query_rows=q,actual_key_rows=k,
            score_scratch_shape=[b,h,q,s],key_slice_shape=[b,h,s,k],
            compact_checkpoint_shapes=[list(self.vector_shape)]*3,
            compact_checkpoint_logical_bytes=b*h*s*d*(4+4+2),
            score_tile_physical_bytes=b*h*q*s*4,
            current_key_slices_physical_bytes=b*h*s*k*(4+2),
            full_sequence_probability_checkpoint=False,full_attention_mask_bank=False,
            complete_key_softmax_with_bounded_query_rows=True,
            full_query_dK_dV_reduction_preserved=True,
            two_axis_online_flash_qualified=False,
            repeated_key_slice_recomputation_NOT_performance_acceptance=True,
            source_bounds_NOT_measured_runtime_peak=True,numerical_accepted=False,lifecycle_accepted=False)


class BoundedBatchedEagerAttention:
    """Native candidate for ONE explicitly observed numerical family.

    This is a primitive, not architecture admission. Projection/position/QK
    normalization ownership is outside this unchanged token/head tensor ABI.
    GQA/MQA, score bias/scaling/softcap and dropout need distinct qualified
    adapters; they are not inferred from matching shapes.
    """
    def __init__(self,plan,contract,*,device,destinations,mask_contract=None):
        if not isinstance(plan,BatchedRecomputeAttentionPlan) or not isinstance(contract,DenseAttentionExecutionContract):
            raise ValueError('bounded batched attention requires typed actual geometry and observed arithmetic')
        if (contract.algorithm!='eager' or contract.score_operand_dtype!=torch.float32
                or contract.score_output_dtype!=torch.float32 or contract.score_scale!=1.
                or contract.query_scale_operations or contract.query_scale_phases or contract.score_scale_operations
                or contract.softmax_input_dtype!=torch.float32 or contract.softmax_output_dtype!=torch.float32
                or contract.probability_dtype!=torch.bfloat16 or contract.probability_dropout is not None
                or contract.position_provenance):
            raise NotImplementedError('bounded batched candidate does not own this attention numerical/semantic contract')
        if mask_contract is not None or contract.eager_mask_provenance:
            from .dense_eager_mask import DenseEagerMaskContract
            if (not isinstance(mask_contract,DenseEagerMaskContract) or not plan.causal
                    or mask_contract.score_mask_operation!='where'
                    or mask_contract.producer_sha256 is not None or mask_contract.mask_after_phase is not None
                    or mask_contract.mask_dtype not in (None,torch.bool,torch.uint8)
                    or mask_contract.mask_fill!=plan.mask_fill or mask_contract.window!=plan.window
                    or dict(contract.eager_mask_provenance)!=mask_contract.provenance()):
                raise NotImplementedError('bounded batched candidate needs matching actual Boolean mask provenance')
            mask_contract.require_geometry(tokens=plan.tokens,expected_window=plan.window)
        self.plan=plan;self.device=torch.device(device);self.destinations=destinations
        if self.device.type!='xla' or self.device!=destinations.device:
            raise ValueError('bounded batched native candidate requires one XLA destination owner')
        self.forward_calls=self.backward_calls=0;self.matmul_shapes={};self.pending=None
        self.position_keys=None

    def _retire(self,*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _buffer(self,role,shape,dtype):
        # Never encode query/key offsets in persistent destination names.
        name='bounded_batched.'+role+'.'+'.'.join(map(str,shape))+'.'+str(dtype)
        return self.destinations.buffer(name,tuple(shape),dtype)

    def _matmul(self,left,right,*,role,transpose_a=False,transpose_b=False):
        from tt_finetune.kernels.tt_lang_context_batched_matmul import ContextBatchedMatmulPlan,build_context_batched_matmul
        s,d=self.plan.tokens,self.plan.dimension
        contexts=dict(qk=(s,s),dp=(s,s),pv=(s,d),dq_mm=(s,d),dk_mm=(d,s),dv_mm=(s,d))
        if role not in contexts:
            raise ValueError('bounded batched matmul needs its original unsliced reduction role')
        rows,columns=contexts[role]
        plan=ContextBatchedMatmulPlan(tuple(left.shape),tuple(right.shape),left.dtype,rows,columns,
            transpose_a=transpose_a,transpose_b=transpose_b)
        op=build_context_batched_matmul(plan)
        output=self._buffer(role,op.output_shape,left.dtype)
        result,=self._retire(op(left,right,output))
        identity=(role,tuple(left.shape),tuple(right.shape),str(left.dtype),transpose_a,transpose_b)
        self.matmul_shapes[identity]=dict(role=role,lhs=list(left.shape),rhs=list(right.shape),
            output=list(op.output_shape),dtype=str(left.dtype),descriptor=op.native_descriptor,
            source_geometry_identity=op.source_geometry_identity,
            original_reference_rows=rows,original_reference_columns=columns,K_tiles_per_phase=plan.k_phase)
        return result

    def _allowed(self,start,rows):
        # ONE materialized linear coordinate vector. Do not embed a distinct
        # CPU q_tile*S mask in each cached query executable: that can retain a
        # quadratic constant bank even when Python drops its mask references.
        p=self.plan
        if self.position_keys is None:
            self.position_keys,=self._retire(torch.arange(p.tokens,dtype=torch.int32)
                .reshape(1,1,1,p.tokens).to(self.device))
        key=self.position_keys
        query=key[:,:,:,start:start+rows].reshape(1,1,rows,1)
        allowed=(key<=query) if p.causal else (key==key).expand(1,1,rows,p.tokens)
        if p.window is not None:allowed=allowed & (key>query-p.window)
        return allowed

    def _probability(self,q,k,start):
        score=self._matmul(q,k,role='qk',transpose_b=True)
        score,=self._retire(torch.where(self._allowed(start,q.shape[-2]),score,self.plan.mask_fill))
        probability=score.softmax(-1)
        return self._retire(probability,probability.bfloat16())

    def _score_gradient(self,q,k,v,gradient,start):
        probability,rounded=self._probability(q,k,start)
        dp=self._matmul(gradient,v,role='dp',transpose_b=True).float()
        ds=torch.ops.aten._softmax_backward_data.default(dp,probability,-1,torch.float32)
        ds,=self._retire(torch.where(self._allowed(start,q.shape[-2]),ds,0.))
        return ds,rounded

    def _assign(self,target,start,stop,value):
        target[:,:,start:stop]=value
        target,=self._retire(target)
        return target

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if self.pending is not None:
            raise RuntimeError('consume the pending bounded attention backward before destination reuse')
        training=getattr(context,'training',True)
        if type(training) is not bool:
            raise ValueError('bounded attention checkpoint lifetime needs an explicit Boolean')
        p=self.plan;b,h,s,d=p.vector_shape
        if (query.shape!=(b,s,h,d) or key.shape!=query.shape or value.shape!=p.vector_shape
                or isinstance(scale,bool) or scale!=1.
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('bounded batched forward differs from actual BF16 MHA token/head geometry')
        q,k,v=self._retire(query.transpose(1,2).float(),key.transpose(1,2).float(),value)
        output=self._buffer('forward',p.vector_shape,torch.bfloat16)
        for start in range(0,s,p.query_rows):
            stop=min(start+p.query_rows,s)
            _,rounded=self._probability(q[:,:,start:stop],k,start)
            block=self._matmul(rounded,v,role='pv')
            output=self._assign(output,start,stop,block)
        # The existing layer ABI distinguishes reported loss forward (False)
        # from actual backward rematerialization (True). Never retain a lease
        # across a reported-only forward, otherwise the next replay cannot run.
        context.saved_tensors=(q,k,v) if training else ()
        self.pending=context if training else None
        self.forward_calls+=1
        return output

    @torch.no_grad()
    def backward(self,context,gradient):
        if self.pending is not context:
            raise RuntimeError('bounded attention backward does not own the current checkpoint lease')
        p=self.plan;b,h,s,d=p.vector_shape
        if len(context.saved_tensors)!=3 or gradient.shape!=p.vector_shape or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device:
            raise ValueError('bounded batched backward requires its compact Q/K/V checkpoint and actual BF16 gradient')
        q,k,v=context.saved_tensors
        if (q.shape!=p.vector_shape or k.shape!=q.shape or v.shape!=q.shape
                or q.dtype!=torch.float32 or k.dtype!=torch.float32 or v.dtype!=torch.bfloat16
                or any(t.device!=self.device for t in (q,k,v))):
            raise ValueError('bounded batched checkpoint differs from its observed precision/geometry')
        gradient,=self._retire(gradient)
        dq,dk,dv=(self._buffer(role,p.vector_shape,torch.bfloat16) for role in ('dq','dk','dv'))
        for start in range(0,s,p.query_rows):
            stop=min(start+p.query_rows,s)
            ds,_=self._score_gradient(q[:,:,start:stop],k,v,gradient[:,:,start:stop],start)
            block=self._matmul(ds,k,role='dq_mm').bfloat16()
            dq=self._assign(dq,start,stop,block)
        for first in range(0,s,p.key_rows):
            last=min(first+p.key_rows,s);shape=(b,h,s,last-first)
            ds_slice=self._buffer('ds_slice',shape,torch.float32)
            probability_slice=self._buffer('probability_slice',shape,torch.bfloat16)
            for start in range(0,s,p.query_rows):
                stop=min(start+p.query_rows,s)
                ds,rounded=self._score_gradient(q[:,:,start:stop],k,v,gradient[:,:,start:stop],start)
                ds_slice=self._assign(ds_slice,start,stop,ds[:,:,:,first:last])
                probability_slice=self._assign(probability_slice,start,stop,rounded[:,:,:,first:last])
            # Keep the entire S reduction, original transpose ABI and terminal
            # BF16 cast before dK transpose. No sum of rounded block gradients.
            key_block=self._matmul(q,ds_slice,role='dk_mm',transpose_a=True).bfloat16().transpose(-1,-2)
            value_block=self._matmul(probability_slice,gradient,role='dv_mm',transpose_a=True)
            dk=self._assign(dk,first,last,key_block)
            dv=self._assign(dv,first,last,value_block)
        self.backward_calls+=1
        context.saved_tensors=()
        self.pending=None
        return dq.transpose(1,2),dk.transpose(1,2),dv

    def provenance(self):
        buffers=[]
        for name,tensor in self.destinations.values.items():
            if not (name.startswith('bounded_batched.') or '.bounded_batched.' in name):continue
            shape=tuple(tensor.shape);physical=math.prod(shape[:-2])*((shape[-2]+31)//32*32)*((shape[-1]+31)//32*32)
            buffers.append(dict(name=name,logical_shape=list(shape),dtype=str(tensor.dtype),
                logical_bytes=tensor.numel()*tensor.element_size(),physical_tile_bytes=physical*tensor.element_size()))
        return dict(self.plan.provenance(),forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            actual_named_destinations=buffers,matmuls=list(self.matmul_shapes.values()),
            single_runtime_position_vector_materialized=self.position_keys is not None,
            per_query_CPU_mask_constant_bank=False,
            registered_public_dispatch=False,native_or_model_acceptance=False,
            compiler_private_and_runtime_peak_NOT_observed=True)
