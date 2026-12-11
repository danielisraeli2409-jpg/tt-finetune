"""Experimental bounded eager-attention arithmetic, NOT public admission.

The explicit softmax -> BF16 probability boundary is not Flash attention.
This CPU component oracle has manual backward and stores only Q/K/V between
passes. Score/probability scratch is at most ``block_tokens * tokens`` per
head, including backward. dK/dV retain ONE full-query matmul reduction rather
than summing separately rounded BF16 partial gradients. A native implementation
must preserve that reduction's full-geometry K phase, not the scratch geometry.

This base class is a CPU component, not native support; the native subclass
owns explicit device execution. An optional typed probability-dropout owner
replays immutable frames in bounded slices. This is not backend RNG equality
or automatic model admission. ALiBi, query-phase placement and position
transforms remain unowned. Existing SDPA and Qwen owners are untouched.
"""
from dataclasses import dataclass

import torch

from .dense_attention_semantics import DenseAttentionExecutionContract


def dense_eager_block_tokens(tokens, *, maximum_score_elements=32*4096):
    """Largest tiled query/key slice under an explicit bounded score workspace.

    This changes scheduling, never the complete-key softmax or full-query
    dK/dV reduction. The default ceiling is the existing 32x4096 score block,
    so short geometries avoid needless repeated recomputation without growing
    that established long-sequence workspace. This is NOT total device-memory
    admission or a proof that a TTNN program's L1 allocations fit.
    """
    if (type(tokens) is not int or tokens<=0 or tokens%32
            or type(maximum_score_elements) is not int or maximum_score_elements<=0):
        raise ValueError('bounded eager block planning requires tiled tokens and a positive score-element budget')
    rows=min(tokens,maximum_score_elements//tokens//32*32)
    if rows<32:
        raise ValueError('minimum tiled eager score block exceeds the declared scratch capacity')
    return rows


@dataclass(frozen=True)
class DenseEagerAttentionPlan:
    tokens: int
    query_heads: int
    kv_heads: int
    dimension: int
    block_tokens: int = 32
    window: int | None = None
    mask_fill: float = float('-inf')

    def __post_init__(self):
        if any(isinstance(x,bool) or not isinstance(x,int) or x <= 0
               for x in (self.tokens,self.query_heads,self.kv_heads,self.dimension,self.block_tokens)):
            raise ValueError('positive integer eager attention geometry is required')
        if self.query_heads % self.kv_heads:
            raise ValueError('eager query heads must form complete KV groups')
        if self.window is not None and (isinstance(self.window,bool)
                or not isinstance(self.window,int) or self.window <= 0):
            raise ValueError('eager local window must be a positive integer')
        if (isinstance(self.mask_fill,bool) or not isinstance(self.mask_fill,(int,float))
                or not self.mask_fill < 0):
            raise ValueError('eager mask fill must retain a negative observed value')

    @property
    def score_scratch_elements(self):
        return min(self.block_tokens,self.tokens)*self.tokens


class DenseBoundedEagerAttention:
    """CPU-only construction of the bounded manual owner; no autograd replay."""
    def __init__(self,plan,contract,*,allow_unqualified_fp32=False,
                 dropout_owner=None,dropout_controller=None,mask_contract=None):
        if not isinstance(plan,DenseEagerAttentionPlan) or not isinstance(contract,DenseAttentionExecutionContract):
            raise ValueError('eager attention requires typed geometry and observed arithmetic')
        contract.requires_bounded_eager()
        if (contract.score_operand_dtype==torch.float32 and plan.tokens>plan.block_tokens
                and not allow_unqualified_fp32):
            raise ValueError('blocked FP32 CPU reductions are unqualified; diagnostics require explicit opt-in')
        self.plan,self.contract=plan,contract
        self.device=torch.device('cpu')
        self.unqualified_fp32=contract.score_operand_dtype==torch.float32 and plan.tokens>plan.block_tokens
        self.additive_mask=None
        self.ordered_mask=None
        if mask_contract is not None:
            from .dense_eager_mask import DenseEagerMaskContract
            if not isinstance(mask_contract,DenseEagerMaskContract):
                raise ValueError('eager mask consumer must have an actual typed contract')
            mask_contract.require_geometry(tokens=plan.tokens,expected_window=plan.window)
            if mask_contract.mask_fill!=plan.mask_fill:
                raise ValueError('eager mask fill differs from its arithmetic plan')
            if mask_contract.score_mask_operation!='additive' and mask_contract.mask_after_phase is not None:
                raise ValueError('mask placement variant has no qualified legacy numerical owner')
            if mask_contract.score_mask_operation=='additive':
                from .dense_score_pipeline import DenseOrderedScorePipeline,DenseScoreScalarPhase
                self.ordered_mask=DenseOrderedScorePipeline(mask_contract,
                    score_dtype=contract.score_output_dtype,
                    scalar_phases=tuple(DenseScoreScalarPhase(o,s,d) for o,s,d in contract.score_scale_operations),
                    mask_after_phase=mask_contract.mask_after_phase)
            elif mask_contract.score_mask_operation!='where':
                from .dense_additive_mask import DenseAdditiveMaskOwner
                self.additive_mask=DenseAdditiveMaskOwner(mask_contract,score_dtype=contract.score_output_dtype)
        self._bind_dropout(dropout_owner,dropout_controller)

    def _bind_dropout(self,owner,controller):
        from .dense_dropout import DenseDropoutOwner,DenseDropoutController
        if (owner is None)!=(controller is None):
            raise ValueError('eager dropout requires both actual consumer and shared step authority')
        if owner is not None and (not isinstance(owner,DenseDropoutOwner)
                or not isinstance(controller,DenseDropoutController) or owner.device!=self.device
                or owner.site.dtype!=self.contract.probability_dtype):
            raise ValueError('eager dropout owner differs from probability boundary/device')
        self.dropout_owner,self.dropout_controller=owner,controller

    def _drop_probability(self,probability,head,start,frame):
        if self.dropout_owner is None:
            return probability
        return self.dropout_owner.apply(probability,frame,
            full_shape=(self.plan.query_heads*self.plan.tokens,self.plan.tokens),
            row_start=head*self.plan.tokens+start)

    def _validate_inputs(self,q,k,v):
        p,c=self.plan,self.contract
        if (q.shape != (1,p.query_heads,p.tokens,p.dimension)
                or k.shape != (1,p.kv_heads,p.tokens,p.dimension) or v.shape != k.shape
                or q.dtype != c.score_operand_dtype or k.dtype != c.score_operand_dtype
                or v.dtype != torch.bfloat16 or any(x.device.type != 'cpu' for x in (q,k,v))):
            raise ValueError('eager inputs differ from post-position CPU geometry/dtypes')

    def _blocks(self):
        return range(0,self.plan.tokens,self.plan.block_tokens)

    def _allowed(self,start,rows):
        query=torch.arange(start,start+rows).unsqueeze(1)
        key=torch.arange(self.plan.tokens).unsqueeze(0)
        allowed=key <= query
        if self.plan.window is not None:
            allowed=allowed & (key > query-self.plan.window)
        return allowed

    def _score_logits(self,q,k):
        c=self.contract
        scores=self._matmul(q,k,role='qk',transpose_b=True)
        for operation,scalar,dtype in c.score_scale_operations:
            scores=(scores*scalar if operation=='mul' else scores/scalar).to(dtype)
        return scores

    def _probabilities(self,q,k,start):
        c=self.contract
        if self.ordered_mask is not None:
            # New explicit additive-only consumer. Preserve legacy Boolean
            # and add/maximum code below verbatim, including their boundaries.
            raw=self._matmul(q,k,role='qk',transpose_b=True)
            scores=self.ordered_mask.forward(raw,DenseBoundedEagerAttention._allowed(self,start,len(q)),
                destinations=getattr(self,'destinations',None))
            probabilities=scores.to(c.softmax_input_dtype).softmax(dim=-1)
            return self._retire(probabilities,probabilities.to(c.probability_dtype))
        scores=self._score_logits(q,k)
        if self.additive_mask is not None:
            scores=self.additive_mask.forward(scores,DenseBoundedEagerAttention._allowed(self,start,len(q)),
                destinations=getattr(self,'destinations',None))
        scores=scores.to(c.softmax_input_dtype)
        if self.additive_mask is None:
            scores=scores.masked_fill(~self._allowed(start,len(q)),self.plan.mask_fill)
        probabilities=torch.softmax(scores,dim=-1)
        if self.additive_mask is not None:
            # Preserve the block before reverse clamp recomputation reuses
            # the bounded addition destination. Never retain an S*S history.
            return self._retire(probabilities,probabilities.to(c.probability_dtype))
        return probabilities,probabilities.to(c.probability_dtype)

    def _head_probabilities(self,q,k,start,*,head):
        # Legacy owners retain their exact operation sequence. A separate
        # observed frozen-head-bias consumer needs the semantic head index.
        return self._probabilities(q,k,start)

    @staticmethod
    def _matmul(lhs,rhs,*,role,transpose_a=False,transpose_b=False):
        # The consumer is batched attention, not an interchangeable BLAS mm.
        lhs=lhs.T if transpose_a else lhs
        rhs=rhs.T if transpose_b else rhs
        return torch.bmm(lhs.unsqueeze(0),rhs.unsqueeze(0)).squeeze(0)

    def _retire(self,*values):
        return values

    def _allocate(self,shape,dtype):
        return torch.empty(shape,dtype=dtype,device=self.device)

    def _retain_group_gradient(self,value,*,role,group_head):
        # CPU slice assignments own storage. Native overrides this for a
        # full-block assignment that can alias a reusable DPS matmul result.
        return value

    def _score_gradient(self,do,v,softmax,probability,start,*,head=None,frame=None,query=None,key=None):
        # The backward of the BF16 probability cast starts with a BF16 dP
        # matmul, then crosses BACK into the actual softmax accumulation dtype.
        c=self.contract
        dp=self._matmul(do,v,role='dp',transpose_b=True)
        # The derivative consumes the SAME rounded BF16 mask before crossing
        # back into FP32 softmax. The original no-dropout boundary is unchanged.
        dp=self._drop_probability(dp,head,start,frame).to(c.softmax_output_dtype)
        ds=torch.ops.aten._softmax_backward_data.default(dp,softmax,-1,c.softmax_input_dtype)
        if self.ordered_mask is not None:
            if query is None or key is None:
                raise ValueError('ordered additive mask derivative needs original bounded score operands')
            raw=self._matmul(query,key,role='qk',transpose_b=True)
            ds=self.ordered_mask.backward(ds.to(c.score_output_dtype),raw,
                DenseBoundedEagerAttention._allowed(self,start,len(do)),
                destinations=getattr(self,'destinations',None))
            ds,=self._retire(ds)
            return ds
        if self.additive_mask is None:
            ds=ds.masked_fill(~self._allowed(start,len(do)),0).to(c.score_output_dtype)
        else:
            if query is None or key is None:
                raise ValueError('additive mask derivative needs its original bounded score operands')
            ds=ds.to(c.score_output_dtype)
            scores=self._score_logits(query,key)
            ds=self.additive_mask.backward(ds,scores,DenseBoundedEagerAttention._allowed(self,start,len(do)),
                destinations=getattr(self,'destinations',None))
        for operation,scalar,dtype in reversed(c.score_scale_operations):
            ds=(ds*scalar if operation=='mul' else ds/scalar).to(dtype)
        if self.dropout_owner is not None or self.additive_mask is not None:
            # dK recomputation next drops the forward probability into the
            # same bounded dropout scratch used for dP. Consume the COMPLETE
            # softmax/score derivative before that destination is overwritten.
            # Retiring the dropped dP alone does not consume its lazy readers.
            ds,=self._retire(ds)
        return ds

    @torch.no_grad()
    def forward(self,context,q,k,v,*,training=True):
        self._validate_inputs(q,k,v)
        p=self.plan
        frame=None if self.dropout_controller is None else self.dropout_controller.frame(training=training)
        if frame is not None:
            context.dropout_frame=frame
        # Assemble in a two-dimensional row arena. Nested batch/head updates
        # introduce unrelated broadcast/fill lowering and are not the owned
        # numerical contract. Only reshape after every physical row is filled.
        output=self._allocate((p.query_heads*p.tokens,p.dimension),v.dtype)
        for head in range(p.query_heads):
            kv=head//(p.query_heads//p.kv_heads)
            for start in self._blocks():
                stop=min(start+p.block_tokens,p.tokens)
                _,probability=self._head_probabilities(q[0,head,start:stop],k[0,kv],start,head=head)
                probability=self._drop_probability(probability,head,start,frame)
                output[head*p.tokens+start:head*p.tokens+stop]=self._matmul(probability,v[0,kv],role='pv')
                output,=self._retire(output)
        context.save_for_backward(q,k,v)
        return output.reshape(1,p.query_heads,p.tokens,p.dimension)

    @torch.no_grad()
    def backward(self,context,gradient):
        p=self.plan
        if (len(context.saved_tensors) != 3 or gradient.device != self.device
                or gradient.shape != (1,p.query_heads,p.tokens,p.dimension)
                or gradient.dtype != torch.bfloat16):
            raise ValueError('eager backward needs saved CPU Q/K/V and its BF16 output gradient')
        q,k,v=context.saved_tensors
        frame=None
        if self.dropout_owner is not None:
            from .dense_dropout import DenseDropoutFrame
            frame=getattr(context,'dropout_frame',None)
            if not isinstance(frame,DenseDropoutFrame):
                raise ValueError('eager dropout backward needs its immutable saved forward frame')
        self._validate_inputs(q,k,v)
        dq=self._allocate((p.query_heads*p.tokens,p.dimension),q.dtype)
        dk=self._allocate((p.kv_heads*p.tokens,p.dimension),k.dtype)
        dv=self._allocate((p.kv_heads*p.tokens,p.dimension),v.dtype)
        group=p.query_heads//p.kv_heads
        # Match repeat_interleave's typed group reduction. Store only O(S*D)
        # head gradients, never an S*S attention matrix.
        for kv in range(p.kv_heads):
            key_heads,value_heads=[],[]
            for head in range(kv*group,(kv+1)*group):
                kh=self._allocate(k[0,kv].shape,k.dtype)
                vh=self._allocate(v[0,kv].shape,v.dtype)
                for start in self._blocks():
                    stop=min(start+p.block_tokens,p.tokens)
                    sm,probability=self._head_probabilities(q[0,head,start:stop],k[0,kv],start,head=head)
                    ds=self._score_gradient(gradient[0,head,start:stop],v[0,kv],sm,probability,start,
                        head=head,frame=frame,query=q[0,head,start:stop],key=k[0,kv])
                    dq[head*p.tokens+start:head*p.tokens+stop]=self._matmul(ds,k[0,kv],role='dq')
                    dq,=self._retire(dq)
                for key_start in self._blocks():
                    key_stop=min(key_start+p.block_tokens,p.tokens)
                    # Keep the complete query reduction operand, but only one
                    # narrow key slice. Recompute full-key softmax per row.
                    ds_slice=self._allocate((p.tokens,key_stop-key_start),k.dtype)
                    probability_slice=self._allocate(ds_slice.shape,v.dtype)
                    for start in self._blocks():
                        stop=min(start+p.block_tokens,p.tokens)
                        sm,probability=self._head_probabilities(q[0,head,start:stop],k[0,kv],start,head=head)
                        ds=self._score_gradient(gradient[0,head,start:stop],v[0,kv],sm,probability,start,
                            head=head,frame=frame,query=q[0,head,start:stop],key=k[0,kv])
                        probability=self._drop_probability(probability,head,start,frame)
                        ds_slice[start:stop]=ds[:,key_start:key_stop]
                        probability_slice[start:stop]=probability[:,key_start:key_stop]
                        ds_slice,probability_slice=self._retire(ds_slice,probability_slice)
                    # K entered QK through a transpose. Autograd reduces
                    # Q.T @ dScores FIRST, then transposes that gradient.
                    # dScores.T @ Q is algebraically equal but not the same
                    # FP32 reduction/packing context.
                    kh[key_start:key_stop]=self._matmul(q[0,head],ds_slice,role='dk',transpose_a=True).T
                    vh[key_start:key_stop]=self._matmul(probability_slice,gradient[0,head],role='dv',transpose_a=True)
                    kh,vh=self._retire(kh,vh)
                if group>1 and p.block_tokens>=p.tokens:
                    # Whole-tensor slice updates may lower to the matmul's
                    # reusable destination, unlike partial block updates.
                    # Retain each group member BEFORE the next head overwrites
                    # that destination; do not change typed group reduction.
                    kh=self._retain_group_gradient(kh,role='key',group_head=head-kv*group)
                    vh=self._retain_group_gradient(vh,role='value',group_head=head-kv*group)
                key_heads.append(kh)
                value_heads.append(vh)
            dk[kv*p.tokens:(kv+1)*p.tokens]=key_heads[0] if group==1 else torch.stack(key_heads).sum(dim=0)
            dv[kv*p.tokens:(kv+1)*p.tokens]=value_heads[0] if group==1 else torch.stack(value_heads).sum(dim=0)
            dk,dv=self._retire(dk,dv)
        return dq.reshape_as(q),dk.reshape_as(k),dv.reshape_as(v)
