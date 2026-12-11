"""Complete native-loop two-axis owner, explicit qualification candidate.

One physical forward program, three backward programs. Both attention axes are
fixed32 independently of S. Only vector outputs, Q/K/V and compact row statistics
are persistent. Same restricted typed MHA numerical contract as the qualified
literal two-axis owner; no implicit fallback or universal memory acceptance.
"""
import torch

from .dense_two_axis_eager_attention import TwoAxisEagerAttention
from .dense_two_axis_compiled_eager_attention import DenseTwoAxisCompiledEagerAttention
from ..kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan,build_native_loop_forward
from ..kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan,build_native_loop_backward,PHASES
from ..kernels.tt_lang_two_axis_output_schedule import output_scheduled_plan


class NativeLoopTwoAxisEagerAttention(TwoAxisEagerAttention):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.native_forward_plan=output_scheduled_plan(NativeLoopForwardPlan(self.plan))
        self.native_backward_plans={p:output_scheduled_plan(NativeLoopBackwardPlan(self.plan,p)) for p in PHASES}

    def bind_attention_context(self,value):
        if self.pending is not None:
            raise RuntimeError('Cannot replace compact metadata during a pending native-loop backward')
        if value is None:
            self.batch_attention_context=None;return
        if (value.device!=self.device or value.dtype!=torch.float32
                or tuple(value.shape)!=(self.plan.batch_size*self.plan.tokens,32)):
            raise ValueError('Compact native-loop input differs from its sequence-linear ABI')
        self.batch_attention_context=value

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if self.pending is not None:raise RuntimeError('consume the native-loop checkpoint lease before scratch reuse')
        p=self.plan;b,h,s,d=p.vector_shape;training=getattr(context,'training',True)
        if (type(training) is not bool or isinstance(scale,bool) or scale!=1.
                or query.shape!=(b,s,h,d) or key.shape!=query.shape or value.shape!=p.vector_shape
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('native-loop forward changed actual BF16 MHA geometry/scale/lifetime')
        q,k,v=query.transpose(1,2).float(),key.transpose(1,2).float(),value
        actual=self.native_forward_plan
        inputs=(q.reshape(actual.vector_shape),k.reshape(actual.vector_shape),v.reshape(actual.vector_shape))
        # Complete both checkpoint-shaped sources and flattened call operands.
        # Views alone cannot replace the live source roots at this boundary.
        q,k,v,*inputs=self._retire(q,k,v,*inputs)
        output=self._buffer('native_loop.forward',actual.vector_shape,torch.bfloat16)
        maximum=self._buffer('native_loop.maximum',actual.statistics_shape)
        inverse=self._buffer('native_loop.inverse',actual.statistics_shape)
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
        attention_context=getattr(self,'batch_attention_context',None)
        extra=()if attention_context is None else(attention_context,)
        operation=(build_compact_attention_mask(CompactAttentionMaskPlan(actual))
            if extra else build_native_loop_forward(actual))
        output,maximum,inverse=self._retire(*operation(*inputs,output,maximum,inverse,*extra))
        output,maximum,inverse=self._retire(output.reshape(p.vector_shape),
            maximum.reshape(p.statistics_shape),inverse.reshape(p.statistics_shape))
        context.saved_tensors=(q,k,v,maximum,inverse,*extra) if training else ()
        self.pending=context if training else None;self.forward_calls+=1
        return output

    @torch.no_grad()
    def backward(self,context,gradient):
        p=self.plan
        if (self.pending is not context or len(context.saved_tensors) not in(5,6)
                or gradient.shape!=p.vector_shape or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('native-loop backward needs its current compact checkpoint and output gradient')
        q,k,v,maximum,inverse=context.saved_tensors[:5]
        extra=context.saved_tensors[5:]
        if (any(t.shape!=p.vector_shape or t.device!=self.device or t.dtype!=dtype
                for t,dtype in zip((q,k,v),(torch.float32,torch.float32,torch.bfloat16),strict=True))
                or any(t.shape!=p.statistics_shape or t.device!=self.device or t.dtype!=torch.float32 for t in (maximum,inverse))):
            raise ValueError('native-loop compact checkpoint changed actual geometry or precision')
        actual=self.native_forward_plan
        common=self._retire(q.reshape(actual.vector_shape),k.reshape(actual.vector_shape),
            v.reshape(actual.vector_shape),gradient.reshape(actual.vector_shape),
            maximum.reshape(actual.statistics_shape),inverse.reshape(actual.statistics_shape))
        correction=self._buffer('native_loop.row_correction',actual.statistics_shape)
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
        def operation(phase):
            plan=self.native_backward_plans[phase]
            return build_compact_attention_mask(CompactAttentionMaskPlan(plan))if extra else build_native_loop_backward(plan)
        correction,=self._retire(operation('row_correction')(*common,correction,*extra))
        dq=self._buffer('native_loop.dq',actual.vector_shape,torch.bfloat16)
        dq,=self._retire(operation('dq')(*common,correction,dq,*extra))
        dk,dv=(self._buffer('native_loop.'+name,actual.vector_shape,torch.bfloat16) for name in ('dk','dv'))
        dk,dv=self._retire(*operation('dkdv')(*common,correction,dk,dv,*extra))
        result=self._retire(dq.reshape(p.vector_shape).transpose(1,2),
            dk.reshape(p.vector_shape).transpose(1,2),dv.reshape(p.vector_shape))
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return result

    def provenance(self):
        result=super().provenance()
        result.update(contract='two_axis_native_loop_multipass_eager_candidate_v1',
            public_custom_calls_per_forward=1,public_custom_calls_per_backward=3,
            no_Python_query_or_key_tile_dispatch=True,no_runtime_coordinate_or_mask_tensor=True,
            registered_public_dispatch=True,opt_in_candidate_only=True,
            source_CB_bytes_per_phase=dict(forward=self.native_forward_plan.cb_bytes,
                **{p:v.cb_bytes for p,v in self.native_backward_plans.items()}),
            source_CB_bound_NOT_measured_peak=True,
            mutually_exclusive_program_CB_sizes_NOT_summed_as_peak=True)
        plans=dict(forward=self.native_forward_plan,**self.native_backward_plans)
        grids={name:getattr(plan,'core_grid',(1,1)) for name,plan in plans.items()}
        sizes={name:plan.cb_bytes for name,plan in plans.items()}
        result['physical_core_workspace']=dict(
            contract='native_loop_complete_output_row_schedule_workspace_v1',
            attention_tile=[32,32],score_probability_matrix_DRAM_bytes=0,
            source_L1_CB_bytes_per_core_by_phase=sizes,
            source_L1_CB_core_grid_by_phase={name:list(grid) for name,grid in grids.items()},
            source_L1_CB_reserved_grid_bytes_by_phase={name:sizes[name]*grid[0]*grid[1] for name,grid in grids.items()},
            L1_CB_phases_NOT_added_to_DRAM=True,
            source_core_schedule='complete_independent_output_rows_no_split_reductions',
            checkpoint_and_destination_storage_unchanged=True,
            actual_complete_physical_peak='UNKNOWN')
        return result


class DenseNativeLoopCompiledEagerAttention(DenseTwoAxisCompiledEagerAttention):
    def __init__(self,**kwargs):
        # The already-guarded compact bridge allocates NO device buffers at
        # construction. Reuse its semantic/mask/affine ABI without invoking
        # the legacy full-square-mask constructor, then select the loop owner.
        super().__init__(**kwargs)
        self.owner=NativeLoopTwoAxisEagerAttention(self.owner.plan,self.contract,
            device=self.device,destinations=self.destinations,mask_contract=self.mask_contract)

    def provenance(self):
        result=super().provenance()
        result.update(configured_memory_policy='two_axis_native_loop_candidate',
            scope='explicit_native_loop_two_axis_candidate_NOT_universal_memory_acceptance')
        return result
