"""SDK loss-forward with the unchanged owned-FP32 adjoint checkpoint.

Loss output and saved adjoint forward are distinct declared contracts. No
new attention arithmetic, reference substitution or whole-model acceptance.
"""
import torch
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_aligned_partial_position import ALIGNED_PARTIAL_SPLIT_CONTRACT


class DenseSDKLossForwardAttention(DenseLogicalHeadAttention):
    sdk_loss_forward=True

    def __init__(self,**kwargs):
        if (kwargs.get('statistics_precision')!='fp32-scratch-adjoint-v2'
                or kwargs.get('aligned_partial_split_contract')!=ALIGNED_PARTIAL_SPLIT_CONTRACT):
            raise ValueError('SDK loss forward needs explicit aligned partial position and unchanged FP32 adjoint')
        super().__init__(**kwargs)

    def _sdk_forward(self,q,k,v):
        if self.device.type=='xla':
            import tt_torch.custom_ops  # noqa: F401
            return torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,self.scale)
        return torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,
            scale=self.scale,enable_gqa=self.query_geometry.heads!=self.kv_geometry.heads)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        # Keep the existing native FW/output/LSE and ALL saved operands used
        # by its unchanged backward; do not replace those with SDK output.
        super().forward(context,query,key,value,scale)
        if self.device.type=='xla' and len(context.saved_tensors)!=5:
            raise RuntimeError('SDK loss forward lost its distinct FP32 adjoint checkpoint')
        q,k,v=context.saved_tensors[:3]
        result=self._sdk_forward(q,k,v)
        logical=self._matrix(result,self.query_transport,'sdk_loss_output')
        return logical.reshape(1,self.tokens,self.query_geometry.heads,
            self.query_geometry.logical_dimension).transpose(1,2)

    def provenance(self):
        return dict(contract='sdk_loss_forward_with_owned_fp32_adjoint_checkpoint_v1',
            loss_forward='existing_TTNN_SDK_causal_SDPA',
            adjoint_saved_forward='existing_owned_BF16_output_FP32_LSE',
            SDK_loss_output_is_NOT_the_saved_adjoint_output=True,
            attention_backward_kernel_unchanged=True,
            aligned_partial_position_contract=self.aligned_partial_split_contract,
            numerical_accepted=False,lifecycle_accepted=False)
