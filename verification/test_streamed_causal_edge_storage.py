from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tt_finetune.runtime.causal_lm import CausalLMHostEdges, causal_evaluation_loss
from tt_finetune.runtime.public_bf16_nll_storage import HANDOFF_POLICY
from tt_finetune.runtime.streamed_compiled_replay import HEAD_RMS_SAFE_STREAMED_CONTRACT
from tt_finetune.runtime.streamed_memory import StreamedStorageGeometry, _destination_dram_bytes
from tt_finetune.runtime.streamed_memory_admission import (
    PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE,
    estimate_streamed_memory,
    select_streamed_causal_edge_storage,
    streamed_layerwise_causal_edge_scope,
)


def replay_estimate(*, tied=False, observed=False, sequence=3168, vocabulary=151936,
                    accumulation=1, scheduled=False):
    geometry = StreamedStorageGeometry(layers=36 if sequence == 3168 else 4, hidden_features=4096, intermediate_features=12288,
        query_features=4096, kv_features=1024, head_dimension=128, logical_rank=75, physical_rank=96,
        sequence_length=sequence, batch_size=1, norm_kind='rms_norm', qk_norm=True)
    return estimate_streamed_memory(
        geometry, physical_sequences=(512, 1088, 2112, 3168) if sequence == 3168 else (sequence,),
        vocabulary_size=vocabulary, embedding_head_tied=tied, geometry_observed=observed,
        layerwise_local_replay=True, replay_memory_schedule=PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE,
        public_loss_contract='public_logits', public_loss_policy=HANDOFF_POLICY,
        gradient_accumulation_steps=accumulation, scheduled_optimizer=scheduled)


@pytest.mark.parametrize('tied', (False, True))
def test_public_layerwise_only_credits_omitted_frozen_owners(tied):
    estimate = replay_estimate(tied=tied, scheduled=True)
    contract = HEAD_RMS_SAFE_STREAMED_CONTRACT
    assert select_streamed_causal_edge_storage(estimate, contract) is estimate

    with streamed_layerwise_causal_edge_scope():
        compact = select_streamed_causal_edge_storage(estimate, contract)
        assert compact.to_dict()['host_lookup_only_causal_edges'] is True
        assert select_streamed_causal_edge_storage(estimate, None) is estimate
        fitting = replay_estimate(sequence=128, vocabulary=32)
        assert fitting.admitted
        assert select_streamed_causal_edge_storage(fitting, contract) is fitting

    matrix_bytes = estimate.ledger.vocabulary_size * estimate.ledger.initial.hidden_features * 2
    original = estimate.phase_components()
    selected = compact.phase_components()
    for phase in original:
        delta = matrix_bytes * (1 if tied else 2) if 'causal_edge_operands' in original[phase] else 0
        assert sum(original[phase].values()) - sum(selected[phase].values()) == delta
        for name, size in original[phase].items():
            if name != 'causal_edge_operands':
                assert selected[phase][name] == size
    assert compact.to_dict()['guarded_dram_bytes'] == estimate.to_dict()['guarded_dram_bytes']
    assert compact.to_dict()['physical_capacity_proven'] is False


def test_fixed_adamw_separates_only_completed_streamed_gradient_phases():
    estimate = replay_estimate(observed=True)
    with streamed_layerwise_causal_edge_scope(admitted=True):
        compact = select_streamed_causal_edge_storage(estimate, HEAD_RMS_SAFE_STREAMED_CONTRACT)
    baseline = estimate.phase_components()
    phases = compact.phase_components()
    geometry = compact.ledger.initial
    arena_bytes = geometry.gradient_arena_bytes
    pack = phases['gradient_pack']
    assert pack['raw_gradient_and_pack_reservation'] == 2 * arena_bytes
    assert pack['bucket_private_operands'] == baseline['local_replay_projection']['bucket_private_operands']
    assert pack['explicit_numerical_replay_reservation'] == phases['local_replay_projection']['explicit_numerical_replay_reservation']
    assert 'projection_private_clone_reservation' not in pack
    assert 'flash_linear_workspace_reservation' not in pack
    assert all('raw_gradient_and_pack_reservation' not in parts
               for name, parts in phases.items() if name != 'gradient_pack')
    for name in ('public_causal_loss', 'public_head_logprob', 'public_head_replay_backward'):
        assert phases[name]['edge_layout_conversion_reservation'] == baseline[name]['edge_layout_conversion_reservation']
        assert phases[name]['reported_inputs_and_final_hidden_reservation'] == baseline[name]['reported_inputs_and_final_hidden_reservation']
        assert phases[name]['bucket_private_operands'] == baseline[name]['bucket_private_operands']
    assert phases['clip_adamw']['raw_packed_gradient_reservation'] == arena_bytes
    assert phases['clip_adamw']['canonical_update_destinations'] == baseline['clip_adamw']['canonical_update_destinations']
    assert phases['clip_adamw']['packed_update_private_workspace_reservation'] == baseline['clip_adamw']['packed_update_private_workspace_reservation']
    assert phases['clip_adamw']['resident_batch_input_and_loss_reservation'] == (
        _destination_dram_bytes((geometry.sequence_length, geometry.hidden_features), 'bfloat16')
        + _destination_dram_bytes((1, 1), 'bfloat16'))
    assert compact.to_dict()['packed_gradient_phase_lifetime']['raw_and_pack_phase'] == 'gradient_pack'
    assert compact.to_dict()['physical_capacity_proven'] is False


def test_serial_bucket_bank_keeps_all_other_workspace_and_one_complete_adapter_copy():
    estimate = replay_estimate(observed=True)
    with streamed_layerwise_causal_edge_scope(admitted=True):
        private = select_streamed_causal_edge_storage(estimate, HEAD_RMS_SAFE_STREAMED_CONTRACT)
    with streamed_layerwise_causal_edge_scope():
        shared = select_streamed_causal_edge_storage(estimate, HEAD_RMS_SAFE_STREAMED_CONTRACT)
    bank = estimate.ledger.initial.bucket_initial_components()['trainable_operand_destinations']
    saved = bank * (len(estimate.ledger.physical_sequences) - 1)
    assert shared.ledger.share_bucket_trainables and not private.ledger.share_bucket_trainables
    assert shared.to_dict()['shared_bucket_trainable_bank']['bytes'] == bank
    for name, parts in shared.phase_components().items():
        expected = private.phase_components()[name].copy()
        if 'bucket_private_operands' in expected:
            expected['bucket_private_operands'] -= saved
        assert parts == expected
    with streamed_layerwise_causal_edge_scope(admitted=True, shared_trainables=True):
        assert select_streamed_causal_edge_storage(estimate, HEAD_RMS_SAFE_STREAMED_CONTRACT) == shared
        with pytest.raises(ValueError, match='shared adapter-bank contract'):
            select_streamed_causal_edge_storage(replay_estimate(observed=True, scheduled=True),
                                                HEAD_RMS_SAFE_STREAMED_CONTRACT)


def test_fixed_rotation_preserves_staging_and_both_recurrent_banks():
    estimate = replay_estimate(observed=True)
    with streamed_layerwise_causal_edge_scope(admitted=True, shared_trainables=True):
        staged = select_streamed_causal_edge_storage(estimate, HEAD_RMS_SAFE_STREAMED_CONTRACT)
    with streamed_layerwise_causal_edge_scope(admitted=True, shared_trainables=True, reuse_initial_state=True):
        rotated = select_streamed_causal_edge_storage(estimate, HEAD_RMS_SAFE_STREAMED_CONTRACT)
        with pytest.raises(ValueError, match='contract'):
            select_streamed_causal_edge_storage(replay_estimate(observed=True, scheduled=True),
                                                HEAD_RMS_SAFE_STREAMED_CONTRACT)
    size = staged.ledger.initial.optimizer_initial_components()['canonical_parameters_and_moments']
    assert rotated.to_dict()['initial_state_rotation']['generation_bytes'] == size
    for name, parts in staged.phase_components().items():
        if 'canonical_update_destinations' in parts:
            parts['canonical_update_destinations'] -= size
            assert parts['canonical_update_destinations'] >= 2 * size
        assert rotated.phase_components()[name] == parts
    with pytest.raises(ValueError, match='serial fixed AdamW'):
        replace(rotated, gradient_accumulation_steps=2)


def test_owner_rotates_only_idle_destination_and_preserves_initial_bytes():
    import weakref
    from tt_finetune.runtime.streamed_training_engine import StreamedTrainingEngine
    owner = StreamedTrainingEngine.__new__(StreamedTrainingEngine)
    owner._materialized = True
    owner._pending_shape = owner._pending_gradients = None
    state = torch.arange(96*32, dtype=torch.float32).to(torch.bfloat16).view(96,32)
    before = state.clone()
    first = torch.empty_like(state)
    update = owner.update_engine = SimpleNamespace(
        optimizer_state=state, _optimizer_output_index=0, optimizer_output=first,
        _optimizer_outputs=(first, torch.empty_like(first)), adamw_owner=SimpleNamespace(rows=32),
        _requested_optimizer_policy=SimpleNamespace(custom_optimizer=False))
    retired = weakref.ref(update._optimizer_outputs[1])
    owner.bind_initial_state_rotation()
    assert retired() is None and torch.equal(before.view(torch.int16), state.view(torch.int16))
    with pytest.raises(RuntimeError, match='fresh'):
        owner.bind_initial_state_rotation()
    for _ in range(5):
        slot = update._optimizer_output_index
        target = update._optimizer_outputs[slot]
        assert update.optimizer_state is update._optimizer_outputs[slot ^ 1]
        assert target.data_ptr() != update.optimizer_state.data_ptr()
        with pytest.raises(RuntimeError, match='aliases'):
            owner._bind_current_generation(target)
        update._optimizer_output_index ^= 1
        owner._bind_current_generation(target)
    assert update.optimizer_state is first


def test_bucket_bank_borrows_actual_handles_and_rejects_different_packed_offsets():
    from tt_finetune.runtime.packed_state import PackedStateRegion
    from tt_finetune.runtime.streamed_buckets import BucketedStreamedTrainingEngine
    from tt_finetune.runtime.streamed_state import StreamedLayerOperands

    region = PackedStateRegion(0,'q_a','q_proj',(9,32),(32,32),0,1)
    def metadata(region):
        return SimpleNamespace(abi_version='streamed_v2',shape=SimpleNamespace(layers=1),
            frozen_slot_names=('q',),block_template=(torch.ones(32,32),),
            block_page_offsets=((0,),),regions=(region,))

    def check_no_seed(name, shape, dtype, tag):
        pytest.fail(f"Borrowing requested an unexpected seed for {name}")

    canonical = StreamedLayerOperands(metadata(region), layer=0,device='cpu')
    other = StreamedLayerOperands(metadata(region), layer=0,device='cpu',seed_namespace=1,
        shared_frozen=canonical.frozen,trainable_bank_owner=canonical,seed_input=check_no_seed)
    assert other.trainable is canonical.trainable
    assert other.trainable['q_a'].data_ptr() == canonical.trainable['q_a'].data_ptr()
    assert not other._trainables_loaded
    engine = BucketedStreamedTrainingEngine.__new__(BucketedStreamedTrainingEngine)
    engine.share_bucket_trainables = True
    engine._initial_chain = SimpleNamespace(layers=(SimpleNamespace(state=canonical),))
    engine._chains = {64:engine._initial_chain, 32:SimpleNamespace(layers=(SimpleNamespace(state=other),))}
    engine.verify_shared_trainable_bank()
    engine._pending_shape = (1, 64)
    with pytest.raises(RuntimeError, match='pending training step'):
        engine.select_geometry(1,32)
    other.trainable = dict(other.trainable)
    with pytest.raises(RuntimeError, match='separate streamed adapter bank'):
        engine.verify_shared_trainable_bank()
    with pytest.raises(ValueError, match='optimizer offsets'):
        StreamedLayerOperands(metadata(replace(region,page_offset=1)), layer=0, device='cpu',
            shared_frozen=canonical.frozen,trainable_bank_owner=canonical)


@pytest.mark.parametrize(('accumulation', 'scheduled'), ((2, False), (1, True)))
def test_accumulation_and_scheduled_optimizer_keep_conservative_gradient_lifetimes(accumulation, scheduled):
    original = replay_estimate(accumulation=accumulation, scheduled=scheduled)
    with streamed_layerwise_causal_edge_scope():
        compact = select_streamed_causal_edge_storage(original, HEAD_RMS_SAFE_STREAMED_CONTRACT)
    assert compact.ledger.host_lookup_only_causal_edges
    assert 'gradient_pack' not in compact.phase_components()
    assert 'packed_gradient_phase_lifetime' not in compact.to_dict()
    for phase in ('decoder_projection', 'public_causal_loss', 'clip_adamw'):
        assert compact.phase_components()[phase]['raw_gradient_and_pack_reservation'] == (
            original.phase_components()[phase]['raw_gradient_and_pack_reservation'])


def test_actual_layerwise_revalidates_admitted_head_storage():
    estimate = replay_estimate(observed=True, sequence=128, vocabulary=32)
    contract = HEAD_RMS_SAFE_STREAMED_CONTRACT
    assert estimate.admitted
    with streamed_layerwise_causal_edge_scope(admitted=True):
        assert select_streamed_causal_edge_storage(estimate, contract).ledger.host_lookup_only_causal_edges
        with pytest.raises(ValueError, match='changed their admitted public loss or replay'):
            select_streamed_causal_edge_storage(estimate, None)
        with pytest.raises(ValueError, match='changed their admitted public loss or replay'):
            select_streamed_causal_edge_storage(replace(estimate, geometry_observed=False), contract)
        with pytest.raises(ValueError, match='changed their admitted public loss or replay'):
            select_streamed_causal_edge_storage(replace(estimate, public_loss_policy=None), contract)


class CausalEdgeFixture(nn.Module):
    def __init__(self, *, tied):
        super().__init__()
        self.embedding = nn.Embedding(32, 32, dtype=torch.bfloat16)
        self.head = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        if tied:
            self.head.weight = self.embedding.weight
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        self.model.norm = nn.Module()
        self.model.norm.weight = nn.Parameter(torch.ones(32, dtype=torch.bfloat16))
        self.model.norm.variance_epsilon = 1e-6

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head


@pytest.mark.parametrize('tied', (False, True))
def test_storage_upload_preserves_public_lookup_and_head_math(monkeypatch, tied):
    uploads = []

    def capture_upload(values, devices):
        assert devices == ['xla:0'] * len(values)
        uploads.append(values)
        return values

    monkeypatch.setitem(sys.modules, 'torch_xla',
        SimpleNamespace(_XLAC=SimpleNamespace(_xla_tensors_from_aten=capture_upload)))
    device = torch.device('xla:0')
    model = CausalEdgeFixture(tied=tied)
    ordinary_host = CausalLMHostEdges.from_model(model)
    compact_host = CausalLMHostEdges.from_model(model, host_lookup_only=True)
    ordinary = ordinary_host.to(device)
    compact = compact_host.to(device, host_lookup_only=True)
    assert len(uploads[0]) == (3 if tied else 4)
    assert len(uploads[1]) == 2
    assert uploads[1][0] is compact.final_norm_weight
    assert uploads[1][1] is compact.lm_head_weight
    assert ordinary.embedding_weight is not None and ordinary.lm_head_weight_t is not None
    assert compact.embedding_weight is None and compact.lm_head_weight_t is None
    assert compact_host.lm_head_weight_t is None
    labels = torch.tensor([[2, 1, 4, 7, 3, 2]])
    assert torch.equal(ordinary.embed(labels), compact.embed_host(labels))
    hidden = ordinary.embed_host(labels)
    assert torch.equal(causal_evaluation_loss(ordinary, hidden, labels),
                       causal_evaluation_loss(compact, hidden, labels))
    options = dict(loss_contract='public_logits', backward_hidden=hidden.roll(1, -1), compiled_backward_math=True)
    assert all(torch.equal(a, b) for a, b in zip(
        ordinary.loss_and_top_gradient(hidden, labels, **options),
        compact.loss_and_top_gradient(hidden, labels, **options), strict=True))
    with pytest.raises(RuntimeError, match='admitted HOST row lookup'):
        compact.embed(labels)
    with pytest.raises(RuntimeError, match='original transposed device head'):
        compact.native_bounded_loss_and_top_gradient(hidden, labels, None)
    with pytest.raises(ValueError, match='requires the actual streamed XLA RMS head'):
        ordinary_host.to(device, host_lookup_only=True)
