"""Canonical SplitMix/BF16 probability-dropout lifecycle; component-qualified.

No host probability masks, query-times-sequence scratch or RNG substitution.
Forward, every adjoint and replay consume the SAME immutable metadata INPUT.
Caller scope selects public execution; model/physical qualification is separate.
The original nonstochastic numerical owner is unchanged.
"""
from dataclasses import replace

import torch

from .dense_dropout import DenseDropoutController, DenseDropoutFrame, DenseDropoutSite
from .dense_splitmix_dropout_tiles import SplitMixTileGeometry
from .native_splitmix_inputs import symbolic_splitmix_metadata
from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerAttention
from ..kernels.tt_lang_two_axis_canonical_dropout import (
    CanonicalDropoutAttentionPlan, build_canonical_dropout_attention)


class CanonicalDropoutTwoAxisEagerAttention(CanonicalTwoAxisEagerAttention):
    # Its typed SplitMix wrapper consumes literal unscheduled parent plans.
    _schedule_complete_heads=False
    def __init__(self,plan,contract,*,mask_contract,device,destinations,dropout_controller):
        if (type(contract.probability_dropout) is not DenseDropoutSite
                or type(dropout_controller) is not DenseDropoutController):
            raise ValueError('canonical probability dropout requires its exact SplitMix site/controller')
        contract.requires_bounded_eager()
        # Reuse only the existing NONSTOCHASTIC geometry/mask/score validation
        # and plan construction. No base execution occurs. Immediately wrap
        # ALL phases and retain the ACTUAL stochastic contract for reporting.
        constructor=CanonicalTwoAxisEagerAttention.__init__
        if contract.score_operand_dtype==torch.bfloat16:
            from .dense_two_axis_canonical_bf16_attention import CanonicalTwoAxisBF16EagerAttention
            constructor=CanonicalTwoAxisBF16EagerAttention.__init__
        constructor(self,plan,replace(contract,probability_dropout=None),mask_contract=mask_contract,
            device=device,destinations=destinations)
        self._bind_probability_dropout(contract,dropout_controller,CanonicalDropoutAttentionPlan)

    def _bind_probability_dropout(self,contract,dropout_controller,wrap_plan):
        self.contract=contract
        from .public_attention_memory_policy import public_attention_memory_report
        self.public_scope_selected_at_construction=public_attention_memory_report() is not None
        self.dropout_controller=dropout_controller
        g=self.geometry
        self.splitmix_geometry=SplitMixTileGeometry((g.batch_size*g.heads*g.tokens,g.tokens))
        self._wrap_probability_plans(wrap_plan)

    def _wrap_probability_plans(self, wrap_plan):
        self.forward_plan=wrap_plan(self.forward_plan)
        self.correction_plan=wrap_plan(self.correction_plan)
        self.backward_plans={name:wrap_plan(value) for name,value in self.backward_plans.items()}

    def destination_specs(self):
        values=super().destination_specs()
        for role in ('dq','dk'):values[role]=(self.forward_plan.vector_shape,self.contract.score_operand_dtype)
        return values

    @property
    def qkv_shapes(self):return (self.geometry.vector_shape,)*3

    @property
    def correction_dtype(self):return torch.float32

    @property
    def qkv_flat_shapes(self):return (self.forward_plan.vector_shape,)*3

    def workspace_provenance(self):
        from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
        value=super().workspace_provenance()
        metadata=tiled_interleaved_dram_bytes((32,32),torch.int32,bank_count=8,alignment_bytes=64)
        value.update(contract='canonical_splitmix_BF16_two_axis_workspace_v1',
            immutable_metadata_shape=[32,32],immutable_metadata_dtype='torch.int32',
            immutable_metadata_physical_DRAM_bytes=metadata,
            BF16_mask_or_probability_matrix_DRAM_bytes=0,
            source_checkpoint_reserve_bytes=(2*tiled_interleaved_dram_bytes(self.forward_plan.vector_shape,
                self.contract.score_operand_dtype,bank_count=8,alignment_bytes=64)
                +tiled_interleaved_dram_bytes(self.forward_plan.vector_shape,torch.bfloat16,bank_count=8,alignment_bytes=64)
                +2*tiled_interleaved_dram_bytes(self.forward_plan.statistics_shape,torch.float32,bank_count=8,alignment_bytes=64)+metadata),
            backward_exclusive_reader_epoch_CB31_for_correction_CB18_for_adjoints=True,
            backward_metadata_raw_startup_NO_FIFO_publication=True,
            no_CB33_or_sequence_dependent_CB_capacity=True)
        return value

    def _evaluate_dropout(self,q,k,v,metadata,*,prefix='',attention_context=None):
        p=self.forward_plan
        values=self._retire(*(t.reshape(shape) for t,shape in zip((q,k,v),self.qkv_flat_shapes,strict=True)))
        targets=(self._buffer(prefix+'forward',p.vector_shape,torch.bfloat16),
            self._buffer(prefix+'maximum',p.statistics_shape,torch.float32),
            self._buffer(prefix+'inverse',p.statistics_shape,torch.float32))
        if attention_context is None:
            operation=build_canonical_dropout_attention(p);extra=()
        else:
            from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
            operation=build_compact_attention_mask(CompactAttentionMaskPlan(p));extra=(attention_context,)
        result=self._retire(*operation(*values,metadata,*targets,*extra));self._record(operation)
        return values,result

    def _probability_metadata(self, frame):
        site = self.contract.probability_dropout
        metadata = symbolic_splitmix_metadata(frame, site, self.splitmix_geometry, row_start=0, column_start=0)
        if metadata is None:
            metadata = self.splitmix_geometry.metadata(frame, site, row_start=0, column_start=0).to(self.device)
        return metadata

    def _valid_checkpoint_frame(self, frame):
        return type(frame) is DenseDropoutFrame and frame.training

    @torch.no_grad()
    def forward(self,context,q,k,v,*,training=True):
        if self.pending is not None:
            raise RuntimeError('consume canonical dropout checkpoint before scratch reuse')
        expected=self.geometry.vector_shape
        if (type(training) is not bool or any(t.shape!=shape or t.device!=self.device or t.dtype!=dtype
                for t,shape,dtype in zip((q,k,v),self.qkv_shapes,(self.contract.score_operand_dtype,self.contract.score_operand_dtype,torch.bfloat16),strict=True))):
            raise ValueError('canonical dropout requires its actual typed Q/K and BF16 V')
        frame=self.dropout_controller.frame(training=training)
        metadata, = self._retire(self._probability_metadata(frame))
        values,(out,maximum,inverse)=self._evaluate_dropout(q,k,v,metadata,attention_context=getattr(self,"batch_attention_context",None))
        extra=()if getattr(self,"batch_attention_context",None)is None else(self.batch_attention_context,)
        context.saved_tensors=(*values,maximum,inverse,metadata,*extra) if training else ()
        context.dropout_frame=frame
        self.pending=context if training else None;self.forward_calls+=1
        return self._retire(out.reshape(expected))[0]

    def _require_checkpoint(self,context):
        if (self.pending is not context or len(context.saved_tensors)not in(6,7)
                or not self._valid_checkpoint_frame(getattr(context,'dropout_frame',None))):
            raise ValueError('canonical dropout needs its immutable saved training frame and metadata')
        q,k,v,maximum,inverse,metadata=context.saved_tensors[:6];p=self.forward_plan
        if (any(t.shape!=shape or t.dtype!=dtype or t.device!=self.device
                for t,shape,dtype in zip((q,k,v),self.qkv_flat_shapes,(self.contract.score_operand_dtype,self.contract.score_operand_dtype,torch.bfloat16),strict=True))
                or any(t.shape!=p.statistics_shape or t.dtype!=torch.float32 or t.device!=self.device
                    for t in (maximum,inverse))
                or metadata.shape!=(32,32) or metadata.dtype!=torch.int32 or metadata.device!=self.device):
            raise ValueError('canonical dropout checkpoint changed its precision or geometry')
        return q,k,v,maximum,inverse,metadata

    @torch.no_grad()
    def rematerialize_output(self,context):
        q,k,v,_,_,metadata=self._require_checkpoint(context)
        _,(out,_,_)=self._evaluate_dropout(q,k,v,metadata,prefix='replay.',attention_context=context.saved_tensors[6]if len(context.saved_tensors)==7 else None)
        self.rematerialization_calls+=1
        return self._retire(out.reshape(self.geometry.vector_shape))[0]

    @torch.no_grad()
    def backward(self,context,gradient):
        q,k,v,maximum,inverse,metadata=self._require_checkpoint(context);p=self.forward_plan
        if gradient.shape!=self.geometry.vector_shape or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device:
            raise ValueError('canonical dropout requires its original BF16 output gradient')
        dy,=self._retire(gradient.reshape(p.vector_shape))
        extra=context.saved_tensors[6:]
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
        build=lambda parent:build_compact_attention_mask(CompactAttentionMaskPlan(parent))if extra else build_canonical_dropout_attention(parent)
        operation=build(self.correction_plan)
        row,=self._retire(operation(q,k,v,dy,maximum,inverse,metadata,
            self._buffer('correction',p.statistics_shape,self.correction_dtype),*extra));self._record(operation)
        operation=build(self.backward_plans['dq'])
        dq,=self._retire(operation(q,k,v,dy,maximum,inverse,row,metadata,
            self._buffer('dq',p.vector_shape,self.contract.score_operand_dtype),*extra));self._record(operation)
        operation=build(self.backward_plans['dkdv'])
        dk,dv=self._retire(*operation(q,k,v,dy,maximum,inverse,row,metadata,
            self._buffer('dk',self.qkv_flat_shapes[1],self.contract.score_operand_dtype),self._buffer('dv',self.qkv_flat_shapes[2],torch.bfloat16),*extra))
        self._record(operation)
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return self._retire(*(t.reshape(shape) for t,shape in zip((dq,dk,dv),self.qkv_shapes,strict=True)))

    def provenance(self):
        value=super().provenance()
        value.update(contract='canonical_splitmix_BF16_probability_two_axis_candidate_v1',
            QK_input_and_adjoint_dtype=str(self.contract.score_operand_dtype),
            score_mask_profile=('BF16_finite_additive_no_postscore_scalar' if self.contract.score_operand_dtype==torch.bfloat16
                else value['score_mask_profile']),
            canonical_stochastic_input='splitmix64-indexed-bf16-mask-v1',
            probability_and_dP_product='BF16_mask_div_then_BF16_multiply_before_original_BF16_consumers',
            saved_checkpoint_tensors=6,immutable_metadata_reused_in_all_adjoints_and_rematerialization=True,
            public_admission_UNCHANGED=not self.public_scope_selected_at_construction,
            public_scope_selected_at_construction=self.public_scope_selected_at_construction)
        value['public_selection_changed']=self.public_scope_selected_at_construction
        return value
