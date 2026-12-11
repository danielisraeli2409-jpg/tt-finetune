"""Distinct 2D projection/position/nonlinear attention composition candidate.

No default Flash/SDPA replacement. Actual full physical mask, nonlinear score
and BF16 split-helper authorities must already exist; construction is not model
or attention numerical qualification. Native evolving data never goes to host.
"""
import torch

from .dense_bf16_split_position_observation import BF16SplitPositionObservation
from .dense_eager_attention import DenseEagerAttentionPlan, dense_eager_block_tokens
from .dense_eager_mask import DenseEagerMaskContract
from .dense_row_head_position import DenseRowHeadPosition
from .dense_softcap_attention import (DenseSoftcapAttentionContract, DenseSoftcapRowArenaAttention,
    DenseNativeSoftcapBoundedEagerAttention)


class DenseSoftcapHeadAttention:
    def __init__(self, *, tokens, query_heads, kv_heads, dimension, device, destinations,
            execution_contract, mask_contract, position_contract, cosine, sine, numerical_profile=None,batch_size=1):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('softcap head composition requires actual positive batch geometry')
        if batch_size != 1 and torch.device(device).type != 'xla':
            raise NotImplementedError('batched softcap composition has no CPU/legacy training substitute')
        if (not isinstance(execution_contract, DenseSoftcapAttentionContract)
                or not isinstance(mask_contract, DenseEagerMaskContract)
                or not isinstance(position_contract, BF16SplitPositionObservation)
                or position_contract.head_dimension != dimension
                or dict(execution_contract.position_provenance) != position_contract.provenance()
                or dict(execution_contract.eager_mask_provenance) != mask_contract.provenance()):
            raise ValueError('softcap head composition needs its actual typed mask/score/full-position authorities')
        execution_contract.requires_softcap_eager()
        mask_contract.require_geometry(tokens=tokens, expected_window=mask_contract.window)
        self.device, self.destinations = torch.device(device), destinations
        self.contract, self.mask_contract, self.position_contract = execution_contract, mask_contract, position_contract
        # Select the declared workspace of the actual owner. CPU diagnostics
        # and the legacy native owner retain their original Cq*S budget. Only
        # the explicit two-axis XLA policy has bounded32x32 scratch; its typed
        # literal numerical-profile admission still happens in the factory.
        if self.device.type == 'xla':
            from .dense_two_axis_softcap_attention import (
                CANDIDATE_POLICY, DenseTwoAxisSoftcapRows, configured_softcap_memory_policy)
            block_tokens = (DenseTwoAxisSoftcapRows.fixed_attention_tile_tokens
                if configured_softcap_memory_policy() == CANDIDATE_POLICY
                else dense_eager_block_tokens(tokens))
        else:
            block_tokens = dense_eager_block_tokens(tokens)
        self.plan = DenseEagerAttentionPlan(tokens, query_heads, kv_heads, dimension,
            block_tokens=block_tokens, window=mask_contract.window, mask_fill=mask_contract.mask_fill)
        common = dict(tokens=tokens, dimension=dimension, device=device, destinations=destinations,
            **(dict(batch_size=batch_size) if batch_size != 1 else {}))
        build_position=(DenseRowHeadPosition if numerical_profile is None else numerical_profile.build_row_position)
        self.query_position = build_position(heads=query_heads, prefix='softcap.head.q',
            cosine=cosine, sine=sine, position_contract=position_contract, **common)
        self.key_position = build_position(heads=kv_heads, prefix='softcap.head.k',
            cosine=cosine, sine=sine, position_contract=position_contract, **common)
        self.value_transport = DenseRowHeadPosition(heads=kv_heads, prefix='softcap.head.v', **common)
        if self.device.type == 'xla':
            from .dense_two_axis_softcap_attention import build_softcap_rows
            self.attention = build_softcap_rows(self.plan, execution_contract,
                device=device, destinations=destinations, mask_contract=mask_contract,
                numerical_profile=numerical_profile,
                **(dict(batch_size=batch_size) if batch_size != 1 else {}))
        elif self.device.type == 'cpu':
            self.attention = DenseSoftcapRowArenaAttention(self.plan, execution_contract, mask_contract=mask_contract)
        else:
            raise ValueError('softcap head composition requires CPU diagnostic or native XLA')

    @property
    def tensors(self):
        return (*self.query_position.tensors, *self.key_position.tensors)

    @property
    def pending(self):
        return self.attention.pending

    @property
    def generation(self):
        return self.attention.generation

    def discard_completed_checkpoint(self, context, *, completed_boundary=False):
        from .dense_two_axis_softcap_attention import DenseTwoAxisSoftcapRows
        if not isinstance(self.attention,DenseTwoAxisSoftcapRows):
            raise ValueError('completed checkpoint lifetime requires the actual compact two-axis row owner')
        self.attention.discard_completed_checkpoint(context,completed_boundary=completed_boundary)

    def rebind(self, mapping):
        self.query_position.rebind(mapping)
        self.key_position.rebind(mapping)

    def boundary_scratch_names(self):
        # The head wrapper is the actual layer's boundary consumer. Legacy
        # rows opt out; compact rows declare ONLY their native/transport names.
        scratch=getattr(self.attention,'boundary_scratch_names',None)
        if scratch is None:return ()
        from .dense_softcap_attention_memory import SoftcapAttentionWorkspace
        workspace=SoftcapAttentionWorkspace(self.plan,self.contract.score_steps,self.attention.batch_size)
        return (*scratch(),*workspace.head_destination_specs())

    @torch.no_grad()
    def forward(self, context, query, key, value):
        q = self.query_position.forward(query, name='query')
        k = self.key_position.forward(key, name='key')
        v = self.value_transport.pack(value, name='value')
        output = self.attention.forward_rows(context, q, k, v)
        return self.query_position.unpack(output, name='output')

    @torch.no_grad()
    def backward(self, context, gradient):
        dy = self.query_position.pack(gradient, name='dy')
        dq, dk, dv = self.attention.backward_rows(context, dy)
        return (self.query_position.backward(dq, name='dq'),
            self.key_position.backward(dk, name='dk'), self.value_transport.unpack(dv, name='dv'))

    def provenance(self):
        result = dict(contract='actual_softcap_full_split_head_major_2D_v1',
            owner=f'{type(self.attention).__module__}.{type(self.attention).__qualname__}',
            physical_plan=vars(self.plan), position=self.position_contract.provenance(),
            saved_attention='only_original_post_position_head_major_2D_q_k_v',
            public_model_accepted=False, attention_numerical_accepted=False)
        from .dense_two_axis_softcap_attention import DenseTwoAxisSoftcapRows
        if isinstance(self.attention, DenseTwoAxisSoftcapRows):
            result.update(saved_attention='compact_original_2D_q_k_v_plus_FP32_maximum_inverse',
                attention_memory=self.attention.provenance())
        return result
