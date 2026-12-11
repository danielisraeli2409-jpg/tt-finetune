"""Experimental two-axis eager attention, never an implicit fallback.

Both attention axes are fixed physical tiles. Multipass normalization retains
the established FP32 softmax -> BF16 probability -> PV contract. Backward
recomputes tiles and carries original ordered MMA reductions, rather than
allocating Cq*S/S*Ck slices or summing rounded BF16 partial gradients.

This owner is deliberately not publicly routed or numerically accepted.
Only its explicitly represented MHA/Boolean-mask precision contract is admitted.
Other semantics require a typed, independently qualified extension. Existing
SDK two-axis and all historical owners/references remain unchanged.
"""
from dataclasses import dataclass
import torch

from .dense_attention_semantics import DenseAttentionExecutionContract


@dataclass(frozen=True)
class TwoAxisEagerPlan:
    batch_size:int
    heads:int
    tokens:int
    dimension:int
    causal:bool=True
    window:int|None=None
    mask_fill:float=float('-inf')

    def __post_init__(self):
        if (any(type(x) is not int or x<=0 for x in (self.batch_size,self.heads,self.tokens,self.dimension))
                or self.tokens>=2**31 or self.tokens%32 or self.dimension%32
                or type(self.causal) is not bool
                or self.window is not None and (type(self.window) is not int or self.window<=0 or not self.causal)
                or isinstance(self.mask_fill,bool) or not isinstance(self.mask_fill,(int,float)) or not self.mask_fill<0):
            raise ValueError('two-axis eager candidate requires actual tiled geometry and represented Boolean masking')

    @property
    def vector_shape(self):return self.batch_size,self.heads,self.tokens,self.dimension
    @property
    def statistics_shape(self):return self.batch_size,self.heads,self.tokens,32
    @property
    def tile_shape(self):return 32,32

    def k_phase(self,role):
        from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
        s,d=self.tokens,self.dimension
        original=dict(qk=(s,d,s),pv=(s,s,d),dp=(s,d,s),dq=(s,s,d),dk=(d,s,s),dv=(s,s,d))
        if role not in original:raise ValueError('MMA needs its unsliced original attention reduction role')
        m,k,n=original[role]
        return interleaved_matmul_k_phase(rows=m,reduction=k,columns=n)

    def provenance(self):
        b,h,s,d=self.vector_shape
        return dict(contract='two_axis_multipass_eager_candidate_v1',batch_size=b,heads=h,
            physical_sequence=s,physical_head_dimension=d,query_tile=32,key_tile=32,
            attention_matrix_scratch_shapes=[[32,32]],
            compact_checkpoint_shapes=[list(self.vector_shape)]*3+[list(self.statistics_shape)]*2,
            compact_checkpoint_logical_bytes=b*h*s*(10*d+2*32*4),
            backward_row_correction_shape=list(self.statistics_shape),
            causal=self.causal,local_window=self.window,mask_fill=self.mask_fill,
            original_K_phase={role:self.k_phase(role) for role in ('qk','pv','dp','dq','dk','dv')},
            no_query_times_S_or_S_times_key_attention_slice=True,
            source_bounds_NOT_measured_runtime_peak=True,numerical_accepted=False,
            whole_engine_two_axis_accepted=False,registered_public_dispatch=False)


class TwoAxisEagerAttention:
    """One serial workspace lease, Q/K/V + compact max/inverse checkpoints."""
    def __init__(self,plan,contract,*,device,destinations,mask_contract=None):
        if not isinstance(plan,TwoAxisEagerPlan) or not isinstance(contract,DenseAttentionExecutionContract):
            raise ValueError('two-axis owner needs typed actual geometry and numerical semantics')
        if (contract.algorithm!='eager' or contract.score_operand_dtype!=torch.float32
                or contract.score_output_dtype!=torch.float32 or contract.score_scale!=1.
                or contract.query_scale_operations or contract.query_scale_phases or contract.score_scale_operations
                or contract.softmax_input_dtype!=torch.float32 or contract.softmax_output_dtype!=torch.float32
                or contract.probability_dtype!=torch.bfloat16 or contract.probability_dropout is not None
                or contract.position_provenance):
            raise NotImplementedError('two-axis eager candidate does not represent this numerical/attention contract')
        if mask_contract is not None or contract.eager_mask_provenance:
            from .dense_eager_mask import DenseEagerMaskContract
            if (not isinstance(mask_contract,DenseEagerMaskContract) or not plan.causal
                    or mask_contract.score_mask_operation!='where'
                    or mask_contract.producer_sha256 is not None or mask_contract.mask_after_phase is not None
                    or mask_contract.mask_dtype not in (None,torch.bool,torch.uint8)
                    or mask_contract.mask_fill!=plan.mask_fill or mask_contract.window!=plan.window
                    or dict(contract.eager_mask_provenance)!=mask_contract.provenance()):
                raise NotImplementedError('two-axis candidate requires matching actual Boolean mask provenance')
            mask_contract.require_geometry(tokens=plan.tokens,expected_window=plan.window)
        self.plan=plan;self.device=torch.device(device);self.destinations=destinations
        if self.device.type!='xla' or self.device!=destinations.device:
            raise ValueError('two-axis native candidate requires one XLA destination owner')
        self.pending=None;self.positions=None;self.zero=None
        self.batch_attention_context=None
        self.forward_calls=self.backward_calls=0

    def validate_attention_context(self,value):
        if self.pending is not None:
            raise RuntimeError('Cannot replace compact metadata during a pending backward')
        if value is None:return
        if (type(self)is not TwoAxisEagerAttention or value.device!=self.device
                or value.dtype!=torch.float32 or tuple(value.shape)!=(self.plan.batch_size*self.plan.tokens,32)):
            raise ValueError('Compact input needs its actual literal two-axis owner/geometry')

    def bind_attention_context(self,value):
        self.validate_attention_context(value)
        self.batch_attention_context=value

    def _retire(self,*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _buffer(self,role,shape=(32,32),dtype=torch.float32):
        # No query/key offsets in persistent names. Terminal BF16 and FP32
        # accumulators must have different identities even with equal shapes.
        return self.destinations.buffer('two_axis.'+role+'.'+str(dtype),shape,dtype)

    def _initialize(self):
        if self.zero is None:
            self.zero,=self._retire(torch.zeros(32,32,dtype=torch.float32).to(self.device))
            self.positions,=self._retire(torch.arange(self.plan.tokens,dtype=torch.int32).to(self.device))

    def _allowed(self,q,k,*,batch=0):
        query=self.positions[q:q+32].reshape(32,1)
        key=self.positions[k:k+32].reshape(1,32)
        mask=(key<=query) if self.plan.causal else (key==key).expand(32,32)
        if self.plan.window is not None:mask=mask & (key>query-self.plan.window)
        if self.batch_attention_context is not None:
            start=batch*self.plan.tokens
            query_segment=self.batch_attention_context[start+q:start+q+32,1:2]
            key_segment=self.batch_attention_context[start+k:start+k+32,1:2].transpose(0,1)
            key_live=self.batch_attention_context[start+k:start+k+32,0:1].transpose(0,1)
            mask=mask & (key_live!=0) & (query_segment==key_segment)
        return mask

    def _mma(self,left,right,previous,*,role,offset,last,transpose_a=False,transpose_b=False):
        from tt_finetune.kernels.tt_lang_tile_matmul_carry import TileMatmulCarryPlan,build_tile_matmul_carry
        phase=self.plan.k_phase(role)
        output_dtype=left.dtype if last else torch.float32
        plan=TileMatmulCarryPlan(left.dtype,output_dtype,offset==0,transpose_a,transpose_b,
            phase,reference_phase_boundary=(offset//32)%phase==0)
        operation=build_tile_matmul_carry(plan)
        target=self._buffer(role+'.carry.'+str((offset//32)%2),dtype=output_dtype)
        return self._retire(operation(left,right,previous,target))[0]

    def _row(self,kind,tile,previous,*,offset):
        from tt_finetune.kernels.tt_lang_streaming_row_carry import StreamingRowCarryPlan,build_streaming_row_carry
        operation=build_streaming_row_carry(StreamingRowCarryPlan(1,kind,offset==0))
        target=self._buffer(kind+'.carry.'+str((offset//32)%2))
        return self._retire(operation(tile,previous,target))[0]

    def _softmax_stage(self,kind,tile,stat):
        from tt_finetune.kernels.tt_lang_tiled_softmax_stage import TiledSoftmaxStagePlan,build_tiled_softmax_stage
        operation=build_tiled_softmax_stage(TiledSoftmaxStagePlan(kind,True))
        return self._retire(operation(tile,stat,self._buffer(kind)))[0]

    def _score(self,q,k,b,h,qi,ki):
        state=self.zero;d=self.plan.dimension
        for channel in range(0,d,32):
            left,right=self._retire(q[b,h,qi:qi+32,channel:channel+32],k[b,h,ki:ki+32,channel:channel+32])
            state=self._mma(left,right,state,role='qk',offset=channel,last=channel+32==d,transpose_b=True)
        return self._retire(torch.where(self._allowed(qi,ki,batch=b),state,self.plan.mask_fill))[0]

    def _probability(self,q,k,maximum,inverse,b,h,qi,ki):
        score=self._score(q,k,b,h,qi,ki)
        exponential=self._softmax_stage('exp',score,maximum)
        probability=self._softmax_stage('normalize',exponential,inverse)
        return self._retire(probability,probability.bfloat16())

    def _dp(self,dy,v,b,h,qi,ki):
        state=self.zero;d=self.plan.dimension
        for channel in range(0,d,32):
            left,right=self._retire(dy[b,h,qi:qi+32,channel:channel+32],v[b,h,ki:ki+32,channel:channel+32])
            state=self._mma(left,right,state,role='dp',offset=channel,last=channel+32==d,transpose_b=True)
        return self._retire(state.float())[0]

    def _ds(self,q,k,v,dy,maximum,inverse,correction,b,h,qi,ki):
        probability,rounded=self._probability(q,k,maximum,inverse,b,h,qi,ki)
        dp=self._dp(dy,v,b,h,qi,ki)
        # The component must prove these exact TT expression boundaries. CPU
        # agreement and mathematical equivalence do not grant byte acceptance.
        ds=(dp-correction[:,:1])*probability
        ds=self._retire(torch.where(self._allowed(qi,ki,batch=b),ds,0.))[0]
        return ds,rounded

    def _put(self,target,b,h,row,column,tile):
        # Preserve all four axes. Scalar head/batch indexing lowers through
        # xla::unselect and an unsupported compiler-side FullOp buffer type.
        # Typed slices retain the existing update-slice path, without touching
        # attention arithmetic or adding an index/mask bank.
        target[b:b+1,h:h+1,row:row+32,column:column+32]=tile.reshape(1,1,32,32)
        return self._retire(target)[0]

    def _statistics(self,q,k):
        p=self.plan
        maximum=self._buffer('row_max',p.statistics_shape)
        inverse=self._buffer('row_inverse',p.statistics_shape)
        for b in range(p.batch_size):
            for h in range(p.heads):
                for qi in range(0,p.tokens,32):
                    row_max=self.zero
                    for ki in range(0,p.tokens,32):
                        row_max=self._row('max',self._score(q,k,b,h,qi,ki),row_max,offset=ki)
                    # Retire the complete maximum before the SUM carry uses
                    # its own separate pair of destinations.
                    row_sum=self.zero
                    for ki in range(0,p.tokens,32):
                        exp=self._softmax_stage('exp',self._score(q,k,b,h,qi,ki),row_max)
                        row_sum=self._row('sum',exp,row_sum,offset=ki)
                    recip=self._softmax_stage('reciprocal',row_sum,self.zero)
                    maximum=self._put(maximum,b,h,qi,0,row_max)
                    inverse=self._put(inverse,b,h,qi,0,recip)
        return maximum,inverse

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if self.pending is not None:raise RuntimeError('consume the current two-axis checkpoint lease before scratch reuse')
        p=self.plan;b,h,s,d=p.vector_shape;training=getattr(context,'training',True)
        if (type(training) is not bool or isinstance(scale,bool) or scale!=1.
                or query.shape!=(b,s,h,d) or key.shape!=query.shape or value.shape!=p.vector_shape
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('two-axis forward differs from actual BF16 MHA geometry/scale/lifetime')
        self._initialize()
        q,k,v=self._retire(query.transpose(1,2).float(),key.transpose(1,2).float(),value)
        maximum,inverse=self._statistics(q,k)
        output=self._buffer('forward',p.vector_shape,torch.bfloat16)
        for b in range(p.batch_size):
            for h in range(p.heads):
                for qi in range(0,s,32):
                    m,r=self._retire(maximum[b,h,qi:qi+32],inverse[b,h,qi:qi+32])
                    for channel in range(0,d,32):
                        state=self.zero
                        for ki in range(0,s,32):
                            _,prob=self._probability(q,k,m,r,b,h,qi,ki)
                            val=self._retire(v[b,h,ki:ki+32,channel:channel+32])[0]
                            state=self._mma(prob,val,state,role='pv',offset=ki,last=ki+32==s)
                        output=self._put(output,b,h,qi,channel,state)
        extra=()if self.batch_attention_context is None else(self.batch_attention_context,)
        context.saved_tensors=(q,k,v,maximum,inverse,*extra) if training else ()
        self.pending=context if training else None;self.forward_calls+=1
        return output

    @torch.no_grad()
    def backward(self,context,gradient):
        p=self.plan;s,d=p.tokens,p.dimension
        if (self.pending is not context or len(context.saved_tensors) not in(5,6)
                or gradient.shape!=p.vector_shape or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('two-axis backward requires the current compact checkpoint and matching output gradient')
        q,k,v,maximum,inverse=context.saved_tensors[:5]
        self.batch_attention_context=context.saved_tensors[5]if len(context.saved_tensors)==6 else None
        if (any(t.shape!=p.vector_shape or t.device!=self.device or t.dtype!=dtype
                for t,dtype in zip((q,k,v),(torch.float32,torch.float32,torch.bfloat16),strict=True))
                or any(t.shape!=p.statistics_shape or t.device!=self.device or t.dtype!=torch.float32
                    for t in (maximum,inverse))):
            raise ValueError('two-axis checkpoint changed its actual geometry or precision contract')
        gradient=self._retire(gradient)[0]
        correction=self._buffer('row_correction',p.statistics_shape)
        dq,dk,dv=(self._buffer(role,p.vector_shape,torch.bfloat16) for role in ('dq','dk','dv'))
        for b in range(p.batch_size):
            for h in range(p.heads):
                for qi in range(0,s,32):
                    m,r=self._retire(maximum[b,h,qi:qi+32],inverse[b,h,qi:qi+32])
                    state=self.zero
                    for ki in range(0,s,32):
                        prob,_=self._probability(q,k,m,r,b,h,qi,ki)
                        dp=self._dp(gradient,v,b,h,qi,ki)
                        product=self._retire(dp*prob)[0]
                        state=self._row('sum',product,state,offset=ki)
                    correction=self._put(correction,b,h,qi,0,state)
                for qi in range(0,s,32):
                    m,r,c=self._retire(maximum[b,h,qi:qi+32],inverse[b,h,qi:qi+32],correction[b,h,qi:qi+32])
                    for channel in range(0,d,32):
                        state=self.zero
                        for ki in range(0,s,32):
                            ds,_=self._ds(q,k,v,gradient,m,r,c,b,h,qi,ki)
                            key=self._retire(k[b,h,ki:ki+32,channel:channel+32])[0]
                            state=self._mma(ds,key,state,role='dq',offset=ki,last=ki+32==s)
                        dq=self._put(dq,b,h,qi,channel,state.bfloat16())
                for ki in range(0,s,32):
                    for channel in range(0,d,32):
                        key_state=value_state=self.zero
                        for qi in range(0,s,32):
                            m,r,c=self._retire(maximum[b,h,qi:qi+32],inverse[b,h,qi:qi+32],correction[b,h,qi:qi+32])
                            ds,prob=self._ds(q,k,v,gradient,m,r,c,b,h,qi,ki)
                            query,dy=self._retire(q[b,h,qi:qi+32,channel:channel+32],gradient[b,h,qi:qi+32,channel:channel+32])
                            # Preserve Q.T@dS, then BF16, then transpose.
                            key_state=self._mma(query,ds,key_state,role='dk',offset=qi,last=qi+32==s,transpose_a=True)
                            value_state=self._mma(prob,dy,value_state,role='dv',offset=qi,last=qi+32==s,transpose_a=True)
                        dk=self._put(dk,b,h,ki,channel,key_state.bfloat16().transpose(0,1))
                        dv=self._put(dv,b,h,ki,channel,value_state)
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return self._retire(dq.transpose(1,2),dk.transpose(1,2),dv)

    def provenance(self):
        value=self.plan.provenance()
        value.update(forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            compact_checkpoint_live=self.pending is not None,
            single_linear_runtime_coordinate_vector=self.positions is not None,
            actual_named_destinations=[dict(name=n,shape=list(t.shape),dtype=str(t.dtype),
                logical_bytes=t.numel()*t.element_size()) for n,t in self.destinations.values.items()
                if n.startswith('two_axis.') or '.two_axis.' in n],
            compiler_private_allocations_and_physical_peak_NOT_observed=True)
        return value
