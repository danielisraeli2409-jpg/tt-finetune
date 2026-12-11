"""Head-batched compiled frozen-score contract; reuse accepted batched MM owner.

Separate experimental numerical path, not a direct-baddbmm/default replacement.
Keeps the actual forward probability checkpoint, no CPU attention or gradients.
"""
import torch
from tt_finetune.runtime.dense_native_baddbmm_attention import DenseNativeFrozenBaddbmmAttention
from tt_finetune.runtime.dense_compiled_eager_attention import DenseCompiledEagerLayerAttention
from tt_finetune.runtime.dense_eager_attention import DenseBoundedEagerAttention

CONTRACT='explicit_original_TT_head_batched_frozen_baddbmm_FP32_opmath_v1'


class DenseCompiledFrontendBaddbmmAttention(DenseNativeFrozenBaddbmmAttention):
    # All six forward/adjoint matmuls retain their actual head-batched logical
    # ABI. The legacy per-head rectangular owner must keep its tiled guard.
    logical_head_matmul_owned=True

    def __init__(self,plan,observation,**kwargs):
        if (plan.query_heads != plan.kv_heads
                or observation.arithmetic.probability_dropout is not None
                or kwargs.get('dropout_owner') is not None
                or kwargs.get('dropout_controller') is not None
                or kwargs.get('physical_dimension') is not None):
            raise ValueError('compiled frozen-score owner needs actual logical no-dropout MHA')
        super().__init__(plan,observation,
            **(dict(batch_size=observation.batch_size) if observation.batch_size!=1 else {}),
            **(dict(_logical_head_tiles=True) if plan.dimension%32 else {}),**kwargs)
        self.batch_size=observation.batch_size
        if observation.compiled_frozen_product is not None:
            product=observation.compiled_frozen_product
            product.validate(observation.bias)
            self.bias=product.materialize(self.device)

    def _batch_matmul(self,left,right,*,role,transpose_a=False,transpose_b=False):
        # The compiled frontend has actual transpose data boundaries. In the
        # saved TT control a bare transpose flag changed dV words. Preserve
        # literal operands for ALL roles rather than a dV/model-name exception.
        if transpose_a:left,=self._retire(left.transpose(-1,-2))
        if transpose_b:right,=self._retire(right.transpose(-1,-2))
        logical=any(v%32 for v in (*left.shape[-2:],*right.shape[-2:]))
        return DenseCompiledEagerLayerAttention._matmul(self,left,right,role=role,
            transpose_a=False,transpose_b=False,
            **(dict(allow_partial_tiles=True) if logical else {}))

    @torch.no_grad()
    def forward(self,context,q,k,v,*,training=True):
        self._validate_inputs(q,k,v)
        if self.plan.query_heads!=self.plan.kv_heads or self.dropout_owner is not None:
            raise ValueError('batched frozen-score candidate needs actual no-dropout MHA')
        self.batch_size=1
        q,k,v=self._retire(q.float(),k.float(),v)
        raw=self._batch_matmul(q,k,role='qk',transpose_b=True)
        scores=(self.bias.float().reshape(1,self.plan.query_heads,1,self.plan.tokens)
            +raw*self.observation.alpha).bfloat16()
        allowed=DenseBoundedEagerAttention._allowed(self,0,self.plan.tokens)
        mask=torch.zeros(self.plan.tokens,self.plan.tokens,dtype=self.observation.mask_contract.mask_dtype).masked_fill(
            ~allowed,self.plan.mask_fill).reshape(1,1,self.plan.tokens,self.plan.tokens).to(self.device)
        probability=(scores+mask).float().softmax(-1)
        probability,rounded=self._retire(probability,probability.bfloat16())
        output=self._batch_matmul(rounded,v,role='pv')
        context.saved_tensors=(q,k,v,probability,rounded)
        return output

    @torch.no_grad()
    def backward(self,context,gradient):
        if len(context.saved_tensors)!=5:
            raise ValueError('batched frozen-score candidate needs its exact forward probability checkpoint')
        q,k,v,probability,rounded=context.saved_tensors
        if gradient.shape!=v.shape or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device:
            raise ValueError('batched frozen-score candidate gradient differs from its actual saved geometry')
        gradient,=self._retire(gradient)
        dv=self._batch_matmul(rounded,gradient,role='dv',transpose_a=True)
        dp=self._batch_matmul(gradient,v,role='dp',transpose_b=True).float()
        ds=torch.ops.aten._softmax_backward_data.default(dp,probability,-1,torch.float32).bfloat16()
        # Actual additive-score derivative is identity. Keep the BF16 dScore
        # before widening and FP32 alpha; no Boolean-mask overwrite or BF16 alpha.
        scaled,=self._retire(ds.float()*self.observation.alpha)
        dk=self._batch_matmul(q,scaled,role='dk',transpose_a=True).bfloat16().transpose(-1,-2)
        dq=self._batch_matmul(scaled,k,role='dq').bfloat16()
        return self._retire(dq,dk,dv)

    def provenance(self):
        value=super().provenance()
        value.update(contract=CONTRACT,arithmetic_reference='actual_Original_TT_compiled_frontend_NOT_direct_eager_TT',
            matmul_owner='existing_compiled_head_batched_matmul',
            QK='FP32_QK_alpha_bias_then_one_BF16_score',
            QK_adjoint='BF16_dS_then_FP32_alpha_and_batched_FP32_dQ_dK_then_BF16',
            probability_checkpoint='actual_forward_FP32_probability_and_BF16_P',
            default_direct_BF16_baddbmm_owner_unchanged=True,
            transpose_boundary='materialized_operands_before_batched_matmul',
            total_memory_NOT_sequence_bounded=True,native_qualified=False)
        if self.plan.dimension%32:
            value['logical_head_tiles']=dict(logical_dimension=self.plan.dimension,
                physical_dimension=(self.plan.dimension+31)//32*32,
                actual_TTNN_logical_shape_preserved=True,python_reduction_padding=False,
                descriptor_contract='existing_HiFi4_FP32_destination_logical1_batched_matmul')
        if self.observation.compiled_frozen_product is not None:
            value['compiled_static_FP32_product']=self.observation.compiled_frozen_product.materialized_provenance()
        return value
