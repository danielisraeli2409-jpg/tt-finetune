"""Native TTNN adjoint for the distinct original safe-streamed contract.

Explicit selection only; component evidence is not whole-model qualification.
Historical full-sequence split-root attention remains a separate owner.
"""
import math
from dataclasses import dataclass
import torch

def safe_workspace_key(role,shape):
    """A serial query phase reuses only a destination of the identical shape.

    The caller retires every consumer before the next phase writes it. The
    numerical descriptor and ascending query order do not depend on this key.
    """
    kind=role.split('.')[0]
    if kind not in ('score','dp','dq','dk','dv') or len(shape)!=4:
        raise ValueError('unknown safe-streamed destination phase')
    return kind+'.'+'.'.join(map(str,shape))

@dataclass(frozen=True)
class SafeStreamedWorkspace:
    sequence_length:int
    query_heads:int
    kv_heads:int
    head_dim:int
    query_chunk_tokens:int=128
    def __post_init__(self):
        values=(self.sequence_length,self.query_heads,self.kv_heads,self.head_dim,self.query_chunk_tokens)
        if (any(type(v) is not int or v<=0 for v in values)
                or any(v%32 for v in (self.sequence_length,self.head_dim,self.query_chunk_tokens))
                or self.query_heads%self.kv_heads):
            raise ValueError('safe-streamed workspace needs actual tiled complete GQA geometry')
    def destination_shapes(self):
        s,h,d=self.sequence_length,self.query_heads,self.head_dim
        rows={min(self.query_chunk_tokens,s)}
        if s%self.query_chunk_tokens:rows.add(s%self.query_chunk_tokens)
        result={}
        for count in sorted(rows):
            for role,shape in (('score',(1,h,count,s)),('dp',(1,h,count,s)),
                    ('dq',(1,h,count,d)),('dk',(1,h,s,d)),('dv',(1,h,s,d))):
                result[safe_workspace_key(role,shape)]=shape
        return result
    @property
    def destination_bytes(self):
        return 4*sum(math.prod(shape) for shape in self.destination_shapes().values())
    @property
    def persistent_mask_bytes(self):
        # Reserve four bytes per predicate even if the runtime stores fewer.
        # Only the current query mask is retained, not all S/chunk masks.
        return 4*min(self.query_chunk_tokens,self.sequence_length)*self.sequence_length
    @property
    def transient_bytes(self):
        s,h,d,k=self.sequence_length,self.query_heads,self.head_dim,self.kv_heads
        # One serialized layer's FP32 inputs, old/new accumulators, dq pieces
        # and concatenation/output; sixteen score-sized arithmetic temporaries;
        # reduced GQA outputs and one overlapping replacement query mask.
        # Conservative source-derived reservation, NOT measured allocation peak.
        return (48*s*h*d+12*s*k*d
            +64*h*min(self.query_chunk_tokens,s)*s+self.persistent_mask_bytes)
    def provenance(self):
        return dict(contract='safe_streamed_serial_query_workspace_v1',
            sequence_length=self.sequence_length,query_heads=self.query_heads,kv_heads=self.kv_heads,
            head_dim=self.head_dim,query_chunk_tokens=self.query_chunk_tokens,
            destination_shapes=self.destination_shapes(),destination_bytes=self.destination_bytes,
            persistent_mask_bytes=self.persistent_mask_bytes,transient_bytes=self.transient_bytes,
            mask_cache_limit=1,temporary_layer_concurrency=1,
            source_derived_reservation_NOT_measured_capacity=True)

class SafeStreamedFP32Adjoint:
    def __init__(self,*,query_chunk_tokens,scale,destinations,prefix):
        if (type(query_chunk_tokens) is not int or query_chunk_tokens<=0 or query_chunk_tokens%32
                or isinstance(scale,bool) or not isinstance(scale,(int,float))
                or not math.isfinite(scale) or scale<=0 or not prefix
                or destinations.device.type!='xla'):
            raise ValueError('explicit tiled FP32 safe-streamed candidate geometry required')
        self.chunk,self.scale,self.destinations,self.prefix=query_chunk_tokens,float(scale),destinations,prefix
        self.masks={};self.matmul_descriptors=[];self.calls=0;self.workspace=None
    def _retire(self,*values):
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)
    def _mm(self,left,right,*,role,transpose_a=False,transpose_b=False):
        from tt_finetune.kernels.tt_lang_compiled_batched_matmul import build_compiled_batched_matmul
        op=build_compiled_batched_matmul(lhs_shape=tuple(left.shape),rhs_shape=tuple(right.shape),dtype=torch.float32,
            transpose_a=transpose_a,transpose_b=transpose_b)
        target=self.destinations.buffer(self.prefix+'.'+safe_workspace_key(role,op.output_shape),op.output_shape,torch.float32)
        result=op(left,right,target)
        self.matmul_descriptors.append(dict(role=role,descriptor=op.native_descriptor,source_identity=op.source_geometry_identity))
        return self._retire(result)[0]
    @torch.no_grad()
    def __call__(self,q,k,v,dy):
        if (q.ndim!=4 or k.shape!=v.shape or q.shape[0]!=1 or q.shape[2:]!=k.shape[2:]
                or q.shape!=dy.shape or q.shape[1]%k.shape[1] or q.shape[2]%32 or q.shape[3]%32
                or any(t.dtype!=torch.bfloat16 or t.device!=q.device for t in (q,k,v,dy))):
            raise ValueError('candidate requires actual BF16 B1 causal complete GQA geometry')
        _,hq,s,d=q.shape;hk=k.shape[1];group=hq//hk
        self.workspace=SafeStreamedWorkspace(s,hq,hk,d,self.chunk)
        def repeat(t):return t if group==1 else t[:,:,None].expand(1,hk,group,s,d).reshape(1,hq,s,d)
        qf,kf,vf,gf=self._retire(q.float(),repeat(k).float(),repeat(v).float(),dy.float())
        dk,dv=self._retire(torch.zeros_like(kf),torch.zeros_like(vf))
        parts=[];self.matmul_descriptors=[]
        for start in range(0,s,self.chunk):
            end=min(start+self.chunk,s);key=(s,start,end)
            if key not in self.masks:
                mask=(torch.arange(s)[None,:]>torch.arange(start,end)[:,None]).reshape(1,1,end-start,s).to(q.device)
                # Previous consumers have completed at the preceding _retire.
                # Do not retain an aggregate quadratic bank of query masks.
                self.masks.clear()
                self.masks[key]=self._retire(mask)[0]
            qb,gb=qf[:,:,start:end],gf[:,:,start:end]
            score=self._mm(qb,kf,role=f'score.{start}',transpose_b=True)
            score,=self._retire((score*self.scale).masked_fill(self.masks[key],-torch.inf))
            p,=self._retire(torch.softmax(score,dim=-1))
            dp=self._mm(gb,vf,role=f'dp.{start}',transpose_b=True)
            rowdot=(dp*p).sum(-1,keepdim=True)
            ds,=self._retire(p*(dp-rowdot))
            dq=self._mm(ds,kf,role=f'dq.{start}')
            dkpart=self._mm(ds,qb,role=f'dk.{start}',transpose_a=True)
            dvpart=self._mm(p,gb,role=f'dv.{start}',transpose_a=True)
            dq,dk,dv=self._retire(dq*self.scale,dk+dkpart*self.scale,dv+dvpart)
            parts.append(dq)
        qout=torch.cat(parts,dim=2).bfloat16()
        if group!=1:
            dk=dk.reshape(1,hk,group,s,d).sum(2)
            dv=dv.reshape(1,hk,group,s,d).sum(2)
        result=self._retire(qout,dk.bfloat16(),dv.bfloat16())
        self.calls+=1
        return result
    def provenance(self):
        return dict(contract='original_safe_streamed_FP32_query_chunks_v1',
            query_chunk_tokens=self.chunk,scale=self.scale,calls=self.calls,matmuls=self.matmul_descriptors,
            native_TTNN_explicit_matmul=True,FP32_query_and_GQA_accumulation=True,
            workspace=None if self.workspace is None else self.workspace.provenance(),
            no_autograd_or_reference_function_or_CPU_fallback=True,numerical_accepted=False)

class _LayerDestinations:
    def __init__(self,layer):
        import weakref
        self.layer=weakref.proxy(layer)
        self.device=layer.device
    def buffer(self,name,shape,dtype=torch.bfloat16):
        return self.layer._buffer(name,shape,dtype)

class SafeStreamedCompiledAttention:
    sdk_forward_scale_contract = 'literal'
    accepts_prepositioned_qk = True

    """SDK forward plus the actual FP32 safe-streamed query-block adjoint."""
    query_chunk_tokens=128
    def __init__(self,layer):
        import weakref
        self.layer=weakref.proxy(layer)
        self.sdk_forward_calls=self.replay_forward_calls=self.replay_backward_calls=0
        from .streamed_two_axis_safe_attention import safe_attention_adjoint_class
        selected=safe_attention_adjoint_class(SafeStreamedFP32Adjoint)
        prefix=getattr(selected,'completed_backward_destination_prefix','safe_streamed')
        self.adjoint=selected(query_chunk_tokens=self.query_chunk_tokens,
            scale=layer.shape.attention_scale,destinations=_LayerDestinations(layer),prefix=prefix)
    def forward(self,ctx,query,key,value,cosine,sine,arena,scale,*,positioned_qk=None):
        from tt_finetune.kernels.native_composed_attention_autograd import _validate
        from .streamed_compiled_replay import position_qk
        import tt_torch.custom_ops
        tokens,qh,kh,dim=_validate(query,key,value)
        if query.device.type!='xla' or scale!=self.layer.shape.attention_scale:
            raise ValueError('safe-streamed owner requires actual TT causal scale/device')
        mode=self.layer.position_mode
        q,k,cosine,sine=position_qk(query,key,cosine,sine,position_mode=mode,positioned_qk=positioned_qk)
        # The safe-streamed custom op consumes its actual scalar. Do not apply
        # the different split-root compiler-forward scalar from the old owner.
        result=torch.ops.tt.scaled_dot_product_attention(q,k,value,None,True,float(scale))
        ctx.sequence,ctx.query_heads,ctx.kv_heads,ctx.head_dim=tokens,qh,kh,dim
        ctx._position_mode=mode
        ctx._compiled_replay=self.layer.compiled_replay_active
        ctx.save_for_backward(q,k,value,*(() if mode=='none' else (cosine,sine,arena)))
        if ctx._compiled_replay:self.replay_forward_calls+=1
        else:self.sdk_forward_calls+=1
        return result
    def backward(self,ctx,gradient):
        from tt_finetune.kernels.tt_lang_inverse_rope_backward import build_tt_lang_inverse_rope_backward
        if not getattr(ctx,'_compiled_replay',False):
            from .streamed_checkpoint_retention import retain_reported_layer
            layer = self.layer
            if (not retain_reported_layer(layer.state.layer)
                    or getattr(ctx, '_retained_reported_checkpoint', None) != layer.state.trainable_generation):
                raise RuntimeError('safe-streamed backward requires its owned current checkpoint')
            del ctx._retained_reported_checkpoint
        if ctx._position_mode!=self.layer.position_mode:
            raise RuntimeError('safe-streamed position semantics changed')
        q,k,v,*position=ctx.saved_tensors
        s,hq,hk,d=ctx.sequence,ctx.query_heads,ctx.kv_heads,ctx.head_dim
        dq,dk,dv=self.adjoint(q,k,v,gradient)
        if ctx._position_mode!='none':
            cosine,sine,arena=position
            inverse=build_tt_lang_inverse_rope_backward(sequence_length=s,query_heads=hq,kv_heads=hk,head_dim=d)(
                dq.reshape(hq*s,d),dk.reshape(hk*s,d),cosine.reshape(s,d),sine.reshape(s,d),arena)
            dq=inverse[:hq*s].reshape(1,hq,s,d)
            dk=inverse[hq*s:(hq+hk)*s].reshape(1,hk,s,d)
        self.replay_backward_calls+=1
        return dq.transpose(1,2).contiguous(),dk.transpose(1,2).contiguous(),dv,None,None,None,None
    def provenance(self):
        return dict(self.adjoint.provenance(),actual_SDK_forward_scale=True,
            replay_uses_SDK_forward=True,sdk_forward_calls=self.sdk_forward_calls,
            replay_forward_calls=self.replay_forward_calls,replay_backward_calls=self.replay_backward_calls)


class BoundedSafeStreamedCompiledAttention(SafeStreamedCompiledAttention):
    """Advertise fixed tiles only after checking the selected bounded adjoint.

    The legacy class keeps its historical selector and has no such capability.
    Batch transport must reject query-only selection before it can allocate.
    """
    fixed_attention_tile_tokens = 32

    def __init__(self,layer):
        from .streamed_two_axis_safe_attention import safe_attention_adjoint_class, TwoAxisSafeStreamedFP32Adjoint
        if safe_attention_adjoint_class(SafeStreamedFP32Adjoint) is not TwoAxisSafeStreamedFP32Adjoint:
            raise NotImplementedError('batch safe-streamed attention requires the selected two-axis adjoint')
        super().__init__(layer)
        if type(self.adjoint) is not TwoAxisSafeStreamedFP32Adjoint:
            raise RuntimeError('bounded safe attention selection changed during construction')

