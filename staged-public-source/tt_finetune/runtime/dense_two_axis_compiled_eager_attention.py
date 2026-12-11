"""Explicit two-axis candidate bridge for the existing compiled-affine ABI.

No legacy constructor, quadratic mask or saved probability bank. The new
selection is opt-in qualification scope; historical/default routing and
accepted numerical owners remain unchanged. This is not universal memory
acceptance merely because a policy selected it.
"""
import torch

from .dense_compiled_eager_attention import DenseCompiledEagerLayerAttention
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_eager_mask import DenseEagerMaskContract
from .dense_two_axis_eager_attention import TwoAxisEagerPlan,TwoAxisEagerAttention


class DenseTwoAxisCompiledEagerAttention(DenseCompiledEagerLayerAttention):
    def __init__(self,*,query_heads,kv_heads,dimension,tokens,contract,mask_contract,
                 device,destinations,batch_size=1):
        # Deliberately do NOT invoke the full-square legacy constructor.
        if (not isinstance(mask_contract,DenseEagerMaskContract)
                or mask_contract.score_mask_operation!='where'
                or mask_contract.producer_sha256 is not None or mask_contract.mask_after_phase is not None
                or mask_contract.mask_dtype not in (None,torch.bool,torch.uint8)
                or type(query_heads) is not int or query_heads!=kv_heads
                or type(dimension) is not int or dimension<=0 or dimension%32):
            raise NotImplementedError('two-axis compiled eager needs represented Boolean causal/local MHA semantics')
        mask_contract.require_geometry(tokens=tokens,expected_window=mask_contract.window)
        contract.requires_bounded_eager()
        self.contract,self.mask_contract=contract,mask_contract
        self.device,self.destinations=torch.device(device),destinations
        self.batch_size=batch_size
        actual=TwoAxisEagerPlan(batch_size,query_heads,tokens,dimension,
            window=mask_contract.window,mask_fill=mask_contract.mask_fill)
        self.plan=DenseEagerAttentionPlan(tokens,query_heads,kv_heads,dimension,block_tokens=32,
            window=mask_contract.window,mask_fill=mask_contract.mask_fill)
        self.owner=TwoAxisEagerAttention(actual,contract,device=device,destinations=destinations,
            mask_contract=mask_contract)

    @property
    def tensors(self):
        return tuple(value for value in (self.owner.positions,self.owner.zero,getattr(self.owner,'batch_attention_context',None)) if value is not None)

    def rebind(self,mapping):
        # Enclosing DenseOrdinaryLayer retires context.saved_tensors on the
        # SAME live context. Do not replace/clear that backward lease here.
        for name in ('positions','zero','batch_attention_context'):
            value=getattr(self.owner,name,None)
            if value is not None:setattr(self.owner,name,mapping[id(value)])

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        return self.owner.forward(context,query,key,value,scale)

    @torch.no_grad()
    def backward(self,context,gradient):
        return self.owner.backward(context,gradient)

    def provenance(self):
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            execution_contract=self.contract.provenance(),physical_plan=vars(self.plan).copy(),
            observed_mask=self.mask_contract.provenance(),
            saved_forward_contract='compact_FP32_Q_K_BF16_V_FP32_row_max_inverse_recompute_no_probability_checkpoint',
            configured_memory_policy='two_axis_recompute_candidate',bounded_attention=self.owner.provenance(),
            scope='explicit_two_axis_candidate_NOT_accepted_model_or_universal_memory_architecture')
