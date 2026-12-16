"""Post-position BF16 eager contract; no implicit FP32/Flash substitution.

The caller retains query/key scaling and positional derivatives. This core
owns BF16 QK + actual finite additive band, FP32 softmax and BF16 P/PV and
Q/K/V adjoints. Shared compact lifetime/metadata helpers do not change math.
"""
import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_eager_mask import DenseEagerMaskContract
from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerAttention
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan
from ..kernels.tt_lang_two_axis_bf16_score import build_bf16_score_forward,build_bf16_score_backward


class CanonicalTwoAxisBF16EagerAttention(CanonicalTwoAxisEagerAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations):
        if not isinstance(plan,DenseEagerAttentionPlan) or not isinstance(contract,DenseAttentionExecutionContract):
            raise ValueError('canonical BF16 attention needs actual typed geometry/arithmetic')
        contract.requires_bounded_eager()
        if (plan.query_heads!=plan.kv_heads or plan.block_tokens!=32
                or any(dtype!=torch.bfloat16 for dtype in (contract.score_operand_dtype,
                    contract.score_output_dtype,contract.probability_dtype))
                or contract.softmax_input_dtype!=torch.float32 or contract.softmax_output_dtype!=torch.float32
                or contract.score_scale!=1. or contract.score_scale_operations or contract.probability_dropout is not None):
            raise NotImplementedError('canonical BF16 core does not represent this grouped/scalar/dropout/precision contract')
        if (not isinstance(mask_contract,DenseEagerMaskContract)
                or mask_contract.score_mask_operation!='additive' or mask_contract.mask_dtype!=torch.bfloat16
                or mask_contract.clamp_min is not None or mask_contract.mask_after_phase!=0
                or not isinstance(mask_contract.producer_sha256,str) or len(mask_contract.producer_sha256)!=64
                or dict(contract.eager_mask_provenance)!=mask_contract.provenance()
                or mask_contract.window!=plan.window or mask_contract.mask_fill!=plan.mask_fill):
            raise NotImplementedError('canonical BF16 core requires its actual observed finite additive band, not overwrite/clamp')
        mask_contract.require_geometry(tokens=plan.tokens,expected_window=plan.window)
        from .dense_score_pipeline import DenseOrderedScorePipeline
        # A producer hash alone is NOT authority for an arbitrary fill value.
        # Retain the established full-word observed-literal gate unchanged.
        DenseOrderedScorePipeline(mask_contract,score_dtype=torch.bfloat16,
            scalar_phases=(),mask_after_phase=0)
        self._bind_bf16_geometry(plan,contract,mask_contract,device,destinations,batch_size=1)

    def _bind_bf16_geometry(self,plan,contract,mask_contract,device,destinations,*,batch_size):
        self.device=torch.device(device);self.destinations=destinations
        if self.device.type!='xla' or destinations.device!=self.device:
            raise ValueError('canonical BF16 core requires shared actual XLA destinations')
        self.plan,self.contract,self.mask_contract=plan,contract,mask_contract
        self.geometry=TwoAxisEagerPlan(batch_size,plan.query_heads,plan.tokens,plan.dimension,
            window=plan.window,mask_fill=plan.mask_fill)
        self.forward_plan=CanonicalBF16ForwardPlan(self.geometry)
        self.correction_plan=CanonicalBF16BackwardPlan(self.geometry,'row_correction')
        self.backward_plans={phase:CanonicalBF16BackwardPlan(self.geometry,phase) for phase in ('dq','dkdv')}
        self.batch_attention_context=None
        self.ordered_additive=False
        self.pending=None;self.forward_calls=self.backward_calls=self.rematerialization_calls=0;self.operation_ids=set()

    def destination_specs(self):
        values=super().destination_specs()
        for role in ('dq','dk'):values[role]=(self.forward_plan.vector_shape,torch.bfloat16)
        return values

    def workspace_provenance(self):
        from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
        value=super().workspace_provenance();p=self.forward_plan
        physical=lambda shape,dtype:tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)
        value.update(contract='canonical_BF16_two_axis_core_workspace_v1',
            source_checkpoint_reserve_bytes=3*physical(p.vector_shape,torch.bfloat16)+2*physical(p.statistics_shape,torch.float32))
        return value

    def _evaluate(self,q,k,v,*,prefix='',attention_context=None):
        p=self.forward_plan
        values=self._retire(q.reshape(p.vector_shape),k.reshape(p.vector_shape),v.reshape(p.vector_shape))
        targets=(self._buffer(prefix+'forward',p.vector_shape,torch.bfloat16),
            self._buffer(prefix+'maximum',p.statistics_shape,torch.float32),
            self._buffer(prefix+'inverse',p.statistics_shape,torch.float32))
        if attention_context is None:
            operation=build_bf16_score_forward(p);extra=()
        else:
            from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
            operation=build_compact_attention_mask(CompactAttentionMaskPlan(p));extra=(attention_context,)
        result=self._retire(*operation(*values,*targets,*extra));self._record(operation)
        return values,result

    @torch.no_grad()
    def forward(self,context,q,k,v,*,training=True):
        expected=self.geometry.vector_shape
        if self.pending is not None:raise RuntimeError('consume BF16 compact checkpoint before scratch reuse')
        if (type(training) is not bool or any(t.shape!=expected or t.device!=self.device or t.dtype!=torch.bfloat16 for t in (q,k,v))):
            raise ValueError('canonical BF16 inputs differ from actual post-position BF16 Q/K/V ABI')
        values,(out,maximum,inverse)=self._evaluate(q,k,v,attention_context=self.batch_attention_context)
        extra=()if self.batch_attention_context is None else(self.batch_attention_context,)
        context.saved_tensors=(*values,maximum,inverse,*extra) if training else ()
        self.pending=context if training else None;self.forward_calls+=1
        return self._retire(out.reshape(expected))[0]

    @torch.no_grad()
    def backward(self,context,gradient):
        p=self.forward_plan
        if (self.pending is not context or len(context.saved_tensors)not in(5,6) or gradient.shape!=self.geometry.vector_shape
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('canonical BF16 backward needs its exact compact checkpoint and BF16 top')
        q,k,v,maximum,inverse=context.saved_tensors[:5];extra=context.saved_tensors[5:]
        if (any(t.shape!=p.vector_shape or t.dtype!=torch.bfloat16 or t.device!=self.device for t in (q,k,v))
                or any(t.shape!=p.statistics_shape or t.dtype!=torch.float32 or t.device!=self.device for t in (maximum,inverse))):
            raise ValueError('canonical BF16 checkpoint precision/geometry changed')
        dy,=self._retire(gradient.reshape(p.vector_shape))
        common=(q,k,v,dy,maximum,inverse)
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
        build=lambda parent:build_compact_attention_mask(CompactAttentionMaskPlan(parent))if extra else build_bf16_score_backward(parent)
        operation=build(self.correction_plan)
        correction,=self._retire(operation(*common,self._buffer('correction',p.statistics_shape,torch.float32),*extra))
        self._record(operation)
        operation=build(self.backward_plans['dq'])
        dq,=self._retire(operation(*common,correction,self._buffer('dq',p.vector_shape,torch.bfloat16),*extra));self._record(operation)
        operation=build(self.backward_plans['dkdv'])
        dk,dv=self._retire(*operation(*common,correction,self._buffer('dk',p.vector_shape,torch.bfloat16),
            self._buffer('dv',p.vector_shape,torch.bfloat16),*extra));self._record(operation)
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return self._retire(*(value.reshape(self.geometry.vector_shape) for value in (dq,dk,dv)))

    def provenance(self):
        value=super().provenance()
        value.update(contract='canonical_post_position_BF16_eager_two_axis_candidate_v1',
            score_mask_profile='BF16_finite_additive_no_postscore_scalar',QK_input_and_adjoint_dtype='torch.bfloat16',
            actual_mask_fill=self.mask_contract.mask_fill)
        return value
