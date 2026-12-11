"""Explicit typed softcap output transaction, without changing its arithmetic.

Only an actually admitted four-boundary engine may bind this owner. Full
projection GEMMs, full-HW BF16 loss, literal pointwise adjoint and the existing
raw FP32 final-norm handoff remain separate numerical authorities.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import hashlib
import json

import torch
from torch.nn import functional as F

from .dense_four_norm_profile import DenseFourNormCompiledProfile, CONTRACT as NUMERICAL_PROFILE
from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges, LINEAR_ONLY_UPLOAD_CONTRACT
from .dense_projection import DenseDestinations
from .dense_softcap_causal_edges import DenseSoftcapDeviceEdges
from .dense_softcap_row_adjoint import DenseSoftcapRowAdjoint
from .public_bf16_nll_storage import (PublicBF16NLLGeometry, PublicBF16NLLStorage,
    BATCHED_WORD_HANDOFF_POLICY, BATCHED_WORD_REPLAY_SCHEDULE, BOUNDED_REPLAY_ROW_TILE)

POLICY = 'typed_softcap_full_head_replay_row_adjoint_storage_v1'
MEMORY_CONTRACT = 'four_boundary_softcap_shared_inputs_typed_output_replay_v5'
DETACHED_POLICY = 'typed_softcap_detached_loss_row_adjoint_storage_v2'
DETACHED_MEMORY_CONTRACT = 'four_boundary_softcap_shared_inputs_detached_loss_replay_v6'
TYPED_OUTPUT_MEMORY_CONTRACTS = (MEMORY_CONTRACT, DETACHED_MEMORY_CONTRACT)
DETACHED_LOSS_SCHEDULE = 'completed_compact_full_HW_scalars_exp_then_raw_probability_words_v2'



def require_selected_memory(memory, *, batch_size, buckets):
    from .execution_planner import HardwareCapabilities
    if (type(batch_size) is not int or batch_size <= 0
            or not isinstance(memory, dict) or (memory.get('contract'), memory.get('typed_softcap_output_storage_policy')) not in
                ((MEMORY_CONTRACT, POLICY), (DETACHED_MEMORY_CONTRACT, DETACHED_POLICY))
            or memory.get('public_NLL_storage_policy') != BATCHED_WORD_HANDOFF_POLICY
            or memory.get('replay_checkpoint_schedule') != FORWARD_INPUT_CHECKPOINT_SCHEDULE
            or memory.get('shared_literal_position_sources') is not True
            or memory.get('output_upload_contract') != LINEAR_ONLY_UPLOAD_CONTRACT
            or type(memory.get('physical_batch_size')) is not int or memory.get('physical_batch_size') != batch_size
            or memory.get('physical_sequence_buckets') != list(buckets)
            or memory.get('device_budget_unchanged') is not True
            or any(type(memory.get(key)) is not int for key in
                   ('estimated_device_bytes', 'budget_bytes', 'output_softcap_row_tile'))
            or not memory_contract_valid(memory['estimated_device_bytes'],memory['budget_bytes'],legacy_upper_bound=HardwareCapabilities().dram_bytes)
            or not 32 <= memory['output_softcap_row_tile'] <= BOUNDED_REPLAY_ROW_TILE
            or memory['output_softcap_row_tile'] % 32):
        raise ValueError('typed softcap replay requires its actual unchanged-budget admitted storage schedule')
    if memory['contract'] == DETACHED_MEMORY_CONTRACT:
        from .public_bf16_nll_lifetime import LOSS_LIFETIME_CONTRACT
        from .dense_softcap_row_adjoint import COMPLETED_PUBLICATION_CONTRACT
        if (memory.get('loss_lifetime_contract') != LOSS_LIFETIME_CONTRACT
                or memory.get('pointwise_publication_buffer_contract') != COMPLETED_PUBLICATION_CONTRACT):
            raise ValueError('detached output requires its actual completed loss and publication owners')



class DenseSoftcapOutputStorage:
    """One real output/engine binding, with private healthy bucket generations."""
    def __init__(self, edges, engine, profile, *, batch_size, sequence_buckets, memory):
        from .dense_training_engine import DenseTrainingEngine
        buckets = tuple(sequence_buckets)
        if (type(batch_size) is not int or batch_size <= 0
                or type(edges) is not DenseSoftcapDeviceEdges or type(edges.base) is not DenseNativeNormDeviceEdges
                or not isinstance(engine, DenseTrainingEngine) or type(profile) is not DenseFourNormCompiledProfile
                or profile.engine is not engine or engine.four_norm_profile is not profile
                or profile.canonical is not engine.packed.canonical or profile.physical_memory is not memory
                or profile.batch_size != batch_size or engine.packed.shape.batch_size != batch_size
                or not buckets or buckets != tuple(sorted(set(buckets))) or buckets != tuple(profile.sequence_buckets)
                or buckets != tuple(engine.sequence_buckets)
                or any(type(s) is not int or s <= 0 or s % 32 for s in buckets)
                or edges.four_norm_binding.get('profile') is not profile
                or edges.base.four_norm_binding.get('profile') is not profile
                or edges.lm_head_weight.device != engine.device or engine.device.type != 'xla'
                or edges.lm_head_weight.dtype != torch.bfloat16 or edges.base.lm_head_weight_t is not None
                or tuple(edges.lm_head_weight.shape) != (edges.contract.vocabulary_size, edges.contract.hidden_features)
                or getattr(engine, 'forward_checkpoint_lifetime', None) is None
                or engine.compiled_replay_owner is not None
                or getattr(engine, 'public_bf16_nll_binding', None) is not None
                or getattr(engine, 'softcap_output_storage_binding', None) is not None
                or edges.four_norm_binding.get('output_storage') is not None):
            raise ValueError('typed softcap replay requires its actual fresh four-boundary packed engine/head')
        require_selected_memory(memory, batch_size=batch_size, buckets=buckets)
        if engine._pending_shape is not None or engine._pending_gradients is not None or engine.chain._pending or engine.chain._failed:
            raise RuntimeError('typed softcap replay must bind before a healthy first forward')
        self.edges, self.engine, self.profile, self.memory = edges, engine, profile, memory
        self._memory_identity = hashlib.sha256(json.dumps(memory, sort_keys=True).encode()).hexdigest()
        self.buckets, self.batch_size, self.row_tile = buckets, batch_size, memory['output_softcap_row_tile']
        self.packed, self.head = engine.packed, edges.lm_head_weight
        self.head_version = self.head._version
        self.norm_weight = edges.base.final_norm_weight
        self.norm_version = self.norm_weight._version
        self.norm_binding = edges.base.four_norm_binding
        self.destinations = DenseDestinations(engine.device, namespace=1 << 43)
        self.owners, self.adjoints = {}, {}
        self.state, self._pending = 'idle', None
        self.completed_calls = 0

    def _require_identity(self):
        e, p, edges = self.engine, self.profile, self.edges
        require_selected_memory(self.memory, batch_size=self.batch_size, buckets=self.buckets)
        if (e.packed is not self.packed or p.canonical is not self.packed.canonical
                or hashlib.sha256(json.dumps(self.memory, sort_keys=True).encode()).hexdigest() != self._memory_identity
                or e.four_norm_profile is not p or p.engine is not e or p.physical_memory is not self.memory
                or edges.four_norm_binding.get('output_storage') is not self
                or getattr(e, 'softcap_output_storage_binding', None) is not self
                or edges.four_norm_binding.get('profile') is not p
                or edges.base.four_norm_binding is not self.norm_binding
                or self.norm_binding.get('profile') is not p
                or edges.base.final_norm_weight is not self.norm_weight or self.norm_weight._version != self.norm_version
                or self.norm_weight is not p.canonical.final_norm.weight
                or edges.lm_head_weight is not self.head or self.head._version != self.head_version
                or self.head.dtype != torch.bfloat16 or self.head.device != e.device
                or edges.base.lm_head_weight_t is not None
                or tuple(e.sequence_buckets) != self.buckets or e.packed.shape.batch_size != self.batch_size):
            raise RuntimeError('typed softcap replay lost its actual unchanged output/norm/packed authority')

    def validate_idle(self):
        self._require_identity()
        if self.state != 'idle' or self._pending is not None or self.destinations.values:
            raise RuntimeError('typed softcap checkpoint requires a healthy retired output transaction')
        for owner in self.owners.values():
            if (owner.state != 'idle' or owner._prepared is not None or owner._probability is not None
                    or owner._gradient_chunks is not None or owner._gradient_stream_state is not None
                    or owner._gradient_stream_chunk is not None or owner._pending_gradient_assembly is not None
                    or owner._gradient_next_level is not None or owner._gradient_stream_next_row
                    or getattr(owner, '_compact_token', None) is not None):
                raise RuntimeError('typed softcap checkpoint has an unfinished private loss generation')
        for owner in self.adjoints.values():
            owner.validate_idle()

    def _lease(self):
        self._require_identity()
        e, p = self.engine, self.profile
        if (not e.chain._pending or e.chain._failed or e._pending_shape is None or e._pending_gradients is not None
                or e.forward_checkpoint_lifetime is None or p.float_top is not None):
            raise RuntimeError('typed softcap head needs the actual original-forward generation before its raw handoff')
        last = e.chain.layers[-1]
        optimizer = e.forward_checkpoint_lifetime.require_final_head_generation(last)
        if optimizer is not e.optimizer_state:
            raise RuntimeError('typed softcap head changed its physical AdamW authority')
        return optimizer, last, last.generation

    def _require_same_lease(self, lease):
        current = self._lease()
        if current[0] is not lease[0] or current[1] is not lease[1] or current[2] != lease[2]:
            raise RuntimeError('typed softcap output crossed its optimizer/layer generation')

    def _bucket(self, sequence):
        if sequence not in self.owners:
            destinations = self.destinations.scoped(f'B{self.batch_size}.S{sequence}')
            cls = PublicBF16NLLStorage
            if self.memory['typed_softcap_output_storage_policy'] == DETACHED_POLICY:
                from .public_bf16_nll_lifetime import PublicBF16NLLLifetimeStorage
                cls = PublicBF16NLLLifetimeStorage
            loss = cls(PublicBF16NLLGeometry(self.batch_size, sequence,
                self.edges.contract.vocabulary_size, self.edges.ignored_index),
                destinations=destinations, boundary=self.profile._boundary,
                allow_reported_logit_handoff=True, materialize_probability_before_seed=True,
                vjp_row_tile=BOUNDED_REPLAY_ROW_TILE, stream_gradient_words=True, stream_batched_words=True)
            self.owners[sequence] = loss
            self.adjoints[sequence] = DenseSoftcapRowAdjoint(self.edges.contract,
                batch_size=self.batch_size, sequence_length=sequence, row_tile=self.row_tile,
                destinations=destinations, complete=loss._complete, compile_module=self.profile._compile)
        return self.owners[sequence], self.adjoints[sequence]

    def loss_and_top_gradient(self, final_hidden, labels, *, loss_contract,
                              backward_hidden=None, compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        from .segmented_resident_engine import building_symbolic_streamed_graph
        self.validate_idle()
        if (loss_contract != 'public_logits' or backward_hidden is not None or compiled_backward_math
                or not isinstance(final_hidden, torch.Tensor) or final_hidden.ndim != 3
                or final_hidden.shape[0] != self.batch_size or final_hidden.shape[1] not in self.buckets
                or final_hidden.shape[2] != self.edges.contract.hidden_features
                or final_hidden.dtype != torch.bfloat16 or final_hidden.device != self.engine.device
                or not isinstance(labels, torch.Tensor) or labels.shape != final_hidden.shape[:2]
                or labels.device != self.engine.device or labels.dtype not in (torch.int32, torch.int64)):
            raise ValueError('typed softcap output changed its actual public loss/bucket/hidden/labels')
        lease = self._lease()
        loss_owner, adjoint = self._bucket(final_hidden.shape[1])
        self.state, self._pending = 'reported_head', (lease, final_hidden)
        try:
            with torch.no_grad():
                logits = self.edges.project_logits(final_hidden.detach())
                if self.memory['typed_softcap_output_storage_policy'] == DETACHED_POLICY:
                    compact = loss_owner.prepare_compact(logits, labels, **loss_divisor_options(loss_divisor))
                    del logits
                    token = loss_owner.finish_compact(compact)
                    del compact
                else:
                    token = loss_owner.prepare_logprob(logits, labels, **loss_divisor_options(loss_divisor))
                    del logits
                self.state = 'loss'
                loss, upstream = loss_owner.finish_prepared(token)
                loss, upstream = self.profile._boundary((loss, upstream))
            self._require_same_lease(lease)
            self.state = 'raw_head_replay'
            with torch.enable_grad():
                hidden = final_hidden.detach().requires_grad_(True)
                raw = F.linear(self.edges.base.final_norm(hidden), self.head)
                self._pending = (lease, hidden, raw, upstream)
                raw_words = raw
                if building_symbolic_streamed_graph():
                    # Each row gather must read the same completed projection.
                    # Keep the original autograd tensor for the head adjoint.
                    raw_words, = self.profile._boundary((raw.detach(),))
                derivative = adjoint.backward(raw_words, upstream)
                del raw_words
                del upstream
                self._require_same_lease(lease)
                self.state = 'head_backward'
                self._pending = (lease, hidden, raw, derivative)
                top, = torch.autograd.grad(raw, hidden, grad_outputs=derivative)
                del raw, hidden, derivative
            optimizer, last, generation = lease
            raw_top = self.profile.float_top
            if (self.engine.optimizer_state is not optimizer or last.generation != generation
                    or raw_top is None or raw_top[1] is not optimizer or raw_top[2] != generation
                    or raw_top[0].dtype != torch.float32
                    or raw_top[0].shape != (self.batch_size*final_hidden.shape[1], final_hidden.shape[2])):
                raise RuntimeError('typed softcap replay lost its real FP32 final-norm handoff')
            loss, top = self.profile._boundary((loss, top))
            self.state, self._pending = 'idle', None
            self.completed_calls += 1
            self.validate_idle()
            return loss, top
        except BaseException:
            self.state = 'failed'
            raise

    def checkpoint_identity(self):
        return dict(contract=self.memory['typed_softcap_output_storage_policy'], numerical_profile=NUMERICAL_PROFILE,
            physical_batch_size=self.batch_size, physical_sequence_buckets=list(self.buckets),
            output_caller_sha256=self.edges.contract.caller_sha256,
            softcap_expression_sha256=self.edges.contract.expression.sha256,
            actual_full_shape_head_GEMM=True, public_NLL_policy=BATCHED_WORD_HANDOFF_POLICY,
            public_NLL_schedule=(DETACHED_LOSS_SCHEDULE if self.memory['typed_softcap_output_storage_policy'] == DETACHED_POLICY else BATCHED_WORD_REPLAY_SCHEDULE), public_NLL_row_tile=BOUNDED_REPLAY_ROW_TILE,
            output_softcap_row_tile=self.row_tile, raw_FP32_final_norm_handoff=True,
            optimizer_authority='actual_current_forward_checkpoint_lease')

    def provenance(self):
        return dict(**self.checkpoint_identity(), state=self.state, completed_calls=self.completed_calls,
            loss_owners={s: owner.provenance() for s, owner in self.owners.items()},
            pointwise_adjoint_owners={s: owner.provenance() for s, owner in self.adjoints.items()},
            no_process_global_tensor_cache=True, physical_peak='UNKNOWN',
            numerical_or_lifecycle_accepted=False)


def bind_softcap_output_storage(edges, engine, profile, *, batch_size, sequence_buckets):
    memory = profile.physical_memory
    if memory is None or memory.get('contract') not in TYPED_OUTPUT_MEMORY_CONTRACTS:
        return None
    owner = DenseSoftcapOutputStorage(edges, engine, profile, batch_size=batch_size,
        sequence_buckets=sequence_buckets, memory=memory)
    edges.four_norm_binding['output_storage'] = owner
    engine.softcap_output_storage_binding = owner
    owner.validate_idle()
    return owner
