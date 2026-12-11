"""Centered caller of the existing Original-TT safe-streamed adjoint.

This is a distinct execution contract from short SDPA's split-root/FP32-PV
replay. Keep its actual SDK primal, live FP32 rotary Query, BF16 Key score
operand, query-chunk accumulation, and FP32 grouped Key inverse. All score
and probability kernels are the existing fixed32x32 safe owner.
The initial standalone SDK partition instead saves its retired BF16 query;
widen those exact words for the same FP32 adjoint workspace.
"""
import torch

from .dense_centered_compiled_replay import (
    interleaved_query_replay, interleaved_query_inverse, _retire_bf16)
from .dense_two_axis_centered_attention import DenseTwoAxisCenteredAttention
from .streamed_two_axis_safe_attention import (
    TwoAxisSafeStreamedFP32QKAdjoint, TwoAxisSafeStreamedWorkspace)

CONTRACT = 'two_axis_centered_Original_safe_streamed_SDK_query128_FP32_Q_BF16_K_v1'
INITIAL_RETIRED_CONTRACT = 'two_axis_centered_Original_safe_streamed_initial_retired_BF16_Query_v2'


class DenseTwoAxisCenteredSafeAttention(DenseTwoAxisCenteredAttention):
    def __init__(self, original, profile, *, initial_retired_query=False):
        if profile.selection.reference_attention_family != 'safe_streamed':
            raise ValueError('centered safe owner requires the actual installed reference family')
        indices = getattr(profile, 'layer_indices', None)
        if (type(initial_retired_query) is not bool or (initial_retired_query
                and (not isinstance(indices, dict) or indices.get(id(original)) != 0))):
            raise ValueError('retired initial query requires its actual first reference owner')
        super().__init__(original, profile)
        self.initial_retired_query = initial_retired_query
        self.safe_adjoint = TwoAxisSafeStreamedFP32QKAdjoint(
            query_chunk_tokens=128, scale=self.scale, destinations=self.destinations,
            prefix='backward.safe_streamed')

    def workspace(self):
        return TwoAxisSafeStreamedWorkspace(self.sequence_length, self.geometry.heads,
            self.group_plan.kv_heads, self.geometry.dimension, batch_size=self.batch_size)

    def destination_specs(self):
        return {'backward.safe_streamed.' + name: (shape, torch.float32)
            for name, shape in self.workspace().destination_shapes().items()}

    def boundary_scratch_names(self):
        return tuple(self.destination_specs())

    def _sdk_forward(self, q, k, v):
        import tt_torch.custom_ops  # noqa: F401
        return torch.ops.tt.scaled_dot_product_attention(q, k, v, None, True, self.scale)

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        g = self.geometry
        b, h, hk, s, d = self.batch_size, g.heads, self.group_plan.kv_heads, g.tokens, g.dimension
        if (self.pending is not None or self.profile.phase not in ('reported', 'joint')
                or scale != self.scale or scale != d**-.5
                or query.shape != (b,s,h,d) or key.shape != (b,s,hk,d) or value.shape != (b,hk,s,d)
                or any(t.dtype != torch.bfloat16 or t.device != self.device for t in (query,key,value))):
            raise ValueError('centered safe forward changed geometry, inputs or checkpoint ownership')
        joint = self.profile.phase == 'joint'
        rotary = self.bucket_contract.position is not None
        if joint and rotary and not self.initial_retired_query:
            raw = interleaved_query_replay(self.query_position,query.reshape(b*s,h*d),name='q')
            rounded = _retire_bf16(self.query_position,raw,name='safe.q')
        else:
            rounded = self.query_position.forward(query.reshape(b*s,h*d),name='q')
            raw = rounded.float() if joint and not self.initial_retired_query else None
        k = self.key_position.forward(key.reshape(b*s,hk*d),name='k')
        v = self.value_transport.pack(value.transpose(1,2).reshape(b*s,hk*d),name='v')
        q,k,v = self._retire(rounded.reshape(b,h,s,d),k.reshape(b,hk,s,d),v.reshape(b,hk,s,d))
        if joint and self.initial_retired_query:
            # The first compiled QKV partition returns actual BF16 device-data
            # roots to the standalone SDK op. Widen that RETIRED root, not its
            # unrounded rotary producer. Later decoder checkpoints stay FP32.
            raw = q.float()
        result = self._sdk_forward(q,k,v)
        training=getattr(context,'training',None)
        if type(training) is not bool:
            raise ValueError('centered safe forward requires an explicit checkpoint lifetime')
        if joint:
            raw, = self._retire(raw.reshape(b,h,s,d))
        if joint or training:
            self.generation += 1
            context.centered_owner,context.centered_consumed = self,False
            context.centered_generation = self.generation
            context.centered_phase=self.profile.phase
            context.save_for_backward(raw if joint else q,k,v)
            self.pending = context
        else:
            context.saved_tensors = ()
        if joint:
            self.joint_forward_calls += 1
        else:
            self.reported_forward_calls += 1
        matrix = self.query_position.unpack(result.reshape(b*h*s,d),name='centered.output')
        self.profile.attention_calls.append(dict(layer=self.profile.layer_indices[id(self.original)],
            phase=self.profile.phase,position='interleaved' if rotary else 'NoPE',
            reported_SDK=not joint,replay_FP32_PV=False,joint_SDK=joint,
            reference_attention_family='safe_streamed',attention_tile=[32,32],full_probability=False))
        return matrix.reshape(b,s,h,d).transpose(1,2)

    @torch.no_grad()
    def discard_completed_checkpoint(self, context, *, completed_boundary=False):
        if (completed_boundary is not True or self.pending is not context
                or getattr(context,'centered_owner',None) is not self
                or getattr(context,'centered_consumed',True)
                or getattr(context,'centered_discarded',False)
                or getattr(context,'centered_generation',None) != self.generation):
            raise RuntimeError('centered safe discard requires its completed same-owner generation')
        self._validate_checkpoint(context)
        context.saved_tensors = ()
        context.centered_discarded = True
        self.pending = None
        self.discarded_checkpoint_calls += 1

    def _validate_checkpoint(self, context):
        g = self.geometry
        b,h,hk,s,d = self.batch_size,g.heads,self.group_plan.kv_heads,g.tokens,g.dimension
        shapes = ((b,h,s,d),(b,hk,s,d),(b,hk,s,d))
        phase=getattr(context,'centered_phase','joint')
        if phase not in ('reported','joint'):
            raise ValueError('centered safe checkpoint lost its forward phase')
        dtypes = (torch.float32 if phase=='joint' else torch.bfloat16,torch.bfloat16,torch.bfloat16)
        if (len(context.saved_tensors) != 3
                or any(tuple(t.shape) != shape or t.dtype != dtype or t.device != self.device
                    for t,shape,dtype in zip(context.saved_tensors,shapes,dtypes,strict=True))):
            raise ValueError('centered safe checkpoint changed actual linear precision/geometry')

    @torch.no_grad()
    def backward(self, context, gradient):
        g = self.geometry
        b,h,hk,s,d = self.batch_size,g.heads,self.group_plan.kv_heads,g.tokens,g.dimension
        if (getattr(context,'centered_phase',None)!='joint'
                or self.pending is not context or getattr(context,'centered_owner',None) is not self
                or getattr(context,'centered_consumed',True)
                or getattr(context,'centered_generation',None) != self.generation
                or gradient.shape != (b,h,s,d) or gradient.dtype != torch.bfloat16
                or gradient.device != self.device):
            raise RuntimeError('centered safe backward lost its same-owner unconsumed checkpoint')
        self._validate_checkpoint(context)
        q,k,v = context.saved_tensors
        dy = self.query_position.pack(gradient.transpose(1,2).reshape(b*s,h*d),name='centered.dy')
        kf, = self._retire(k.float())
        dq,dk,dv = self.safe_adjoint(q,kf,v,dy.reshape(b,h,s,d))
        if self.bucket_contract.position is not None:
            qm = interleaved_query_inverse(self.query_position,dq.reshape(b*h*s,d),name='centered.dq')
            km = interleaved_query_inverse(self.key_position,dk.reshape(b*hk*s,d),name='centered.dk')
        else:
            qm = self.query_position.unpack(_retire_bf16(self.query_position,dq.reshape(b*h*s,d),name='NoPE.dq'),name='centered.dq')
            km = self.key_position.unpack(_retire_bf16(self.key_position,dk.reshape(b*hk*s,d),name='NoPE.dk'),name='centered.dk')
        vm = self.value_transport.unpack(dv.reshape(b*hk*s,d),name='centered.dv')
        context.centered_consumed = True
        context.saved_tensors = ()
        self.pending = None
        self.backward_calls += 1
        return qm.reshape(b,s,h,d),km.reshape(b,s,hk,d),vm.reshape(b,s,hk,d).transpose(1,2)

    def provenance(self):
        result = dict(contract=CONTRACT,owner_class=type(self).__module__+'.'+type(self).__qualname__,
            reference_attention_family='safe_streamed',attention_tile=[32,32],query_chunk_tokens=128,
            physical_sequence=self.sequence_length,physical_batch_size=self.batch_size,
            query_heads=self.geometry.heads,kv_heads=self.group_plan.kv_heads,head_dimension=self.geometry.dimension,
            reported='SDK_causal_original_scale',joint='SDK_causal_original_scale',
            score_Query='live_FP32_rotary_Query_or_NoPE_widen',score_Key='BF16_before_FP32_expand',
            dQ_dK_boundary='FP32_grouped_adjoint_until_inverse_position',
            dV_boundary='FP32_group_sum_then_terminal_BF16',
            checkpoint='three_linear_FP32_Q_BF16_K_V',checkpoint_bound_destination_lifetime=True,
            reported_checkpoint='three_BF16_Q_K_V_discarded_only_after_completed_boundary',
            backward_requires_local_joint_checkpoint=True,
            backward_owner=self.safe_adjoint.provenance(),workspace=self.workspace().provenance(),
            full_mask_bytes=0,full_probability_bytes=0,full_resident_adjoint_arena_bytes=0,
            reported_forward_calls=self.reported_forward_calls,joint_forward_calls=self.joint_forward_calls,
            backward_calls=self.backward_calls,discarded_completed_checkpoints=self.discarded_checkpoint_calls,
            numerical_accepted=False,lifecycle_accepted=False,physical_peak='UNKNOWN')
        if self.initial_retired_query:
            result.update(contract=INITIAL_RETIRED_CONTRACT,
                score_Query='retired_BF16_Query_widened_after_completed_boundary',
                initial_query_checkpoint_source='actual_SDK_BF16_device_data_root',
                noninitial_live_FP32_query_contract_unchanged=True)
        return result
