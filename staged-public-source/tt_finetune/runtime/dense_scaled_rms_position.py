"""Explicit compiled-TT promoted position; Query keeps its FP32 inverse edge.

The existing unfused native FP32 forward agrees with CPU in the saved floating
component, but differs from the established fused TT numerical contract. This
scoped alternative targets that TT contract, not a new CPU oracle or global
precision policy. Construction/CPU diagnostics are not numerical acceptance.
"""
from types import MethodType

import torch

from .dense_promoted_split_position import (
    DensePromotedRowPosition, PromotedSplitPositionContract)

CONTRACT='explicit_original_TT_fused_promoted_split_forward_native_inverse_v1'
FRONTEND=dict(tt_legacy_compile=True,tt_use_aot_autograd=False,
    tt_enable_torch_fx_fusion_pass=False)


class PromotedForwardSpelling(torch.nn.Module):
    def __init__(self,*,heads,tokens,dimension):
        super().__init__()
        if (any(type(v) is not int or v<=0 for v in (heads,tokens,dimension))
                or tokens%32 or dimension%32):
            raise ValueError('promoted compiled spelling requires actual positive tiled heads')
        self.heads,self.tokens,self.dimension=heads,tokens,dimension

    def forward(self,rows,cosine,sine):
        source=rows.reshape(1,self.heads,self.tokens,self.dimension).float()
        half=self.dimension//2
        rotated=torch.cat((-source[...,half:],source[...,:half]),dim=-1)
        result=(source*cosine+rotated*sine).bfloat16()
        return result.reshape(self.heads*self.tokens,self.dimension)


class PromotedQueryCheckpointSpelling(PromotedForwardSpelling):
    """Joint TT caller's live FP32 edge, distinct from its rounded SDK input."""
    def forward(self,rows,cosine,sine):
        source=rows.reshape(1,self.heads,self.tokens,self.dimension).float()
        half=self.dimension//2
        rotated=torch.cat((-source[...,half:],source[...,:half]),dim=-1)
        return (source*cosine+rotated*sine).reshape(self.heads*self.tokens,self.dimension)


class BatchedPromotedForwardSpelling(PromotedForwardSpelling):
    """Keep actual B/H/S axes inside the compiled promoted position primitive.

    Folding B into S changes the compiled TT rounding contract for some head
    geometries. The surrounding head-row transport remains unchanged. Both
    outputs retain the same source promotion and split-half operation order.
    """
    def __init__(self,*,heads,tokens,dimension,batch_size,checkpoint=False):
        super().__init__(heads=heads,tokens=tokens,dimension=dimension)
        if (type(batch_size) is not int or batch_size<=0 or tokens%batch_size
                or (tokens//batch_size)%32):
            raise ValueError('batched promoted spelling requires actual positive tiled B/S')
        self.batch_size,self.sequence=batch_size,tokens//batch_size
        self.checkpoint=checkpoint

    def forward(self,rows,cosine,sine):
        source=rows.reshape(self.heads,self.batch_size,self.sequence,self.dimension).transpose(0,1).float()
        cosine=cosine[...,:self.sequence,:]
        sine=sine[...,:self.sequence,:]
        half=self.dimension//2
        rotated=torch.cat((-source[...,half:],source[...,:half]),dim=-1)
        result=source*cosine+rotated*sine
        if not self.checkpoint:
            result=result.bfloat16()
        return result.transpose(0,1).reshape(self.heads*self.tokens,self.dimension)


class CompiledPromotedForwardContext:
    def __init__(self,owner,*,batch_size=1):
        if (type(owner) is not DensePromotedRowPosition
                or not isinstance(owner.contract,PromotedSplitPositionContract)
                or owner.contract.table_dtype!=torch.bfloat16
                or owner.contract.head_dimension!=owner.forward_plan.dimension
                or owner.device.type not in ('cpu','xla')
                or getattr(owner,'_original_tt_promoted_forward_context',None) is not None):
            raise ValueError('promoted TT forward needs its fresh actual full indexed-source-promoted owner')
        p=owner.forward_plan
        if (type(batch_size) is not int or batch_size<=0 or p.tokens%batch_size
                or (p.tokens//batch_size)%32):
            raise ValueError('promoted TT forward requires actual positive tiled batch/sequence geometry')
        self.owner=owner
        self.batch_size=batch_size
        self.old_forward,self.old_backward=owner.forward,owner.backward
        self.spelling=PromotedForwardSpelling(heads=p.heads,tokens=p.tokens,dimension=p.dimension)
        expected=(p.heads*p.tokens,p.dimension)
        if (owner.cosine.shape!=expected or owner.sine.shape!=expected
                or owner.cosine.dtype!=torch.float32 or owner.sine.dtype!=torch.float32
                or owner.cosine.device!=owner.device or owner.sine.device!=owner.device):
            raise ValueError('promoted TT context requires unchanged repeated FP32 frozen tables')
        self.compiled=None
        self.compiled_checkpoint=None
        self.checkpoint_spelling=PromotedQueryCheckpointSpelling(
            heads=p.heads,tokens=p.tokens,dimension=p.dimension)
        if batch_size!=1:
            options=dict(heads=p.heads,tokens=p.tokens,dimension=p.dimension,batch_size=batch_size)
            self.spelling=BatchedPromotedForwardSpelling(**options)
            self.checkpoint_spelling=BatchedPromotedForwardSpelling(**options,checkpoint=True)
        self.joint_fp32_checkpoint_calls=0
        self.calls=[]
        context=self
        def forward(bound,projection,*,name):
            if bound is not context.owner:
                raise RuntimeError('promoted forward lost its actual owner')
            return context.forward(projection,name=name)
        self.installed_forward=forward
        owner.forward=MethodType(forward,owner)
        owner._original_tt_promoted_forward_context=self

    def _boundary(self,values):
        if self.owner.device.type=='cpu':return tuple(values)
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    @torch.no_grad()
    def forward(self,projection,*,name):
        owner=self.owner
        if owner.backward.__func__ is not self.old_backward.__func__ or owner.backward.__self__ is not owner:
            raise RuntimeError('promoted forward cannot silently replace the qualified native inverse')
        p=owner.forward_plan
        if (projection.shape!=(p.tokens,p.heads*p.dimension) or projection.dtype!=torch.bfloat16
                or projection.device!=owner.device):
            raise ValueError('promoted forward projection ABI changed')
        rows=owner.pack(projection,name=name)
        c=owner.cosine[:p.tokens].reshape(1,1,p.tokens,p.dimension)
        s=owner.sine[:p.tokens].reshape(1,1,p.tokens,p.dimension)
        rows,c,s=self._boundary((rows,c,s))
        from .segmented_resident_engine import building_symbolic_streamed_graph

        if building_symbolic_streamed_graph():
            forward = self.spelling
        else:
            if self.compiled is None:
                self.compiled=(self.spelling if owner.device.type=='cpu' else
                    torch.compile(self.spelling,backend='tt',options=FRONTEND))
            forward = self.compiled
        result,=self._boundary((forward(rows,c,s),))
        if result.shape!=(p.heads*p.tokens,p.dimension) or result.dtype!=torch.bfloat16 or result.device!=owner.device:
            raise ValueError('promoted TT forward changed output geometry/dtype/device')
        self.calls.append(dict(name=name,heads=p.heads,tokens=p.tokens,dimension=p.dimension,
            runtime='HOST_component_diagnostic' if owner.device.type=='cpu' else 'TT_compiled_primitive'))
        return result

    def restore(self):
        owner=self.owner
        if (owner.forward.__func__ is not self.installed_forward
                or owner._original_tt_promoted_forward_context is not self):
            raise RuntimeError('promoted per-instance binding changed unexpectedly')
        owner.forward=self.old_forward
        del owner._original_tt_promoted_forward_context

    @torch.no_grad()
    def forward_with_fp32_checkpoint(self,projection,*,name):
        """Keep the actual fused position producer BEFORE the terminal cast.

        Only the explicitly bound bounded joint owner requests this edge.
        Reported/legacy forward and the qualified inverse remain unchanged.
        A later BF16->FP32 conversion cannot reconstruct these lost words.
        """
        owner=self.owner;p=owner.forward_plan
        if (getattr(owner,'_original_tt_promoted_forward_context',None) is not self
                or owner.forward.__func__ is not self.installed_forward
                or owner.backward.__func__ is not self.old_backward.__func__
                or owner.backward.__self__ is not owner):
            raise RuntimeError('joint promoted checkpoint lost its actual bound owner/inverse')
        if (projection.shape!=(p.tokens,p.heads*p.dimension) or projection.dtype!=torch.bfloat16
                or projection.device!=owner.device):
            raise ValueError('joint promoted checkpoint projection ABI changed')
        rows=owner.pack(projection,name=name)
        c=owner.cosine[:p.tokens].reshape(1,1,p.tokens,p.dimension)
        s=owner.sine[:p.tokens].reshape(1,1,p.tokens,p.dimension)
        rows,c,s=self._boundary((rows,c,s))
        from .segmented_resident_engine import building_symbolic_streamed_graph

        if building_symbolic_streamed_graph():
            forward = self.checkpoint_spelling
        else:
            if self.compiled_checkpoint is None:
                self.compiled_checkpoint=(self.checkpoint_spelling if owner.device.type=='cpu' else
                    torch.compile(self.checkpoint_spelling,backend='tt',options=FRONTEND))
            forward = self.compiled_checkpoint
        raw,=self._boundary((forward(rows,c,s),))
        if raw.shape!=(p.heads*p.tokens,p.dimension) or raw.dtype!=torch.float32 or raw.device!=owner.device:
            raise ValueError('joint promoted checkpoint changed its FP32 physical edge')
        rounded,=self._boundary((raw.bfloat16(),))
        self.joint_fp32_checkpoint_calls+=1
        self.calls.append(dict(name=name,heads=p.heads,tokens=p.tokens,dimension=p.dimension,
            runtime='HOST_component_diagnostic' if owner.device.type=='cpu' else 'TT_compiled_primitive',
            joint_FP32_primal_before_SDK_BF16_cast=True))
        return rounded,raw

    def provenance(self):
        p=self.owner.forward_plan
        result=dict(contract=CONTRACT,actual_helper_sha256=self.owner.contract.helper_sha256,
            heads=p.heads,tokens=p.tokens,dimension=p.dimension,
            forward_call_count=len(self.calls),calls=self.calls,
            unchanged_native_inverse=True,per_instance=True,no_global_default_change=True,
            declared_forward='source_FP32_then_full_split_FP32_products_join_then_BF16_as_one_compiled_primitive',
            CPU_agreement_NOT_elected_TT_oracle=True,numerical_accepted=False,
            full_lifecycle_accepted=False,whole_model_cause_NOT_proven=True)
        if self.batch_size!=1:
            result.update(physical_batch_size=self.batch_size,physical_sequence=p.tokens//self.batch_size,
                compiled_position_preserves_actual_BHS_axes=True)
        return result


import torch.nn.functional as F

@torch.no_grad()
def query_inverse_fp32(position,gradient,*,name):
    plan=position.forward_plan
    if (type(position) is not DensePromotedRowPosition or gradient.shape!=plan.head_shape
            or gradient.dtype!=torch.float32 or gradient.device!=position.device):
        raise ValueError('promoted Query inverse requires its actual FP32 head-row derivative')
    value=gradient.reshape(1,plan.heads,plan.tokens,plan.dimension)
    cosine=position.cosine[:plan.tokens].reshape(1,1,plan.tokens,plan.dimension)
    sine=position.sine[:plan.tokens].reshape(1,1,plan.tokens,plan.dimension)
    term=value*sine
    half=plan.dimension//2
    right=F.pad(-term[...,:half],(half,0))
    left=F.pad(term[...,half:],(0,half))
    result=((right+left)+value*cosine).bfloat16()
    if position.device.type=='xla':
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        result,=_device_data_leaves((result,),allow_materialized_aliases=True)
    return position.unpack(result.reshape(plan.head_shape),name=name)



