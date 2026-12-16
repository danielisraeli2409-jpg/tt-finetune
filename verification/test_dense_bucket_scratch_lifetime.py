from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from tt_finetune.runtime.dense_buckets import BucketedDenseTrainingEngine
from tt_finetune.runtime.dense_gated_mlp import DenseGatedMLP
from tt_finetune.runtime.dense_layer_chain import DenseLayerChain
from tt_finetune.runtime.dense_ordinary_layer import DenseOrdinaryLayer
from tt_finetune.runtime.dense_projection import DenseDestinations, DenseProjectionOwner


def dense_owner(namespace=3):
    cache = DenseDestinations('cpu', namespace=namespace)
    for start in (0, 32):
        cache.buffer(f'product.{start}', (32, 32))
        cache.buffer(f'activation_pair.{start}', (64, 32))
    cache.buffer('projection.output', (64, 32))
    cache.buffer('projection.dx', (64, 32))
    cache.buffer('residual.backward', (64, 32))
    cache.buffer('unbound.output', (64, 32))
    cache.buffer('rng_state', (32, 32), torch.int32)

    projection = DenseProjectionOwner.__new__(DenseProjectionOwner)
    projection.projection = SimpleNamespace(path='projection')
    projection.destinations = cache
    projection.weight = torch.ones((32, 32), dtype=torch.bfloat16)
    projection.bias = projection.a = projection.b = projection.pending = None
    projection.generation = 1

    mlp = DenseGatedMLP.__new__(DenseGatedMLP)
    mlp.tokens, mlp.rows_per_chunk = 64, 32
    mlp.pending, mlp.generation = None, 1
    mlp.destinations, mlp.projections = cache, {'down': projection}

    owner = DenseOrdinaryLayer.__new__(DenseOrdinaryLayer)
    owner.destinations, owner.gated_mlp = cache, mlp
    owner.cosine = owner.sine = owner.partial_rope = owner.logical_head_attention = None
    owner.eager_attention = None
    owner.numerical_contract = owner.interleaved_position_contract = owner.frozen_baddbmm_contract = None
    owner.cached_position_contract = owner.pending = owner.dropout_controller = None
    owner.norms, owner.native_norms, owner.projections = {}, {}, {}
    owner.batch_size, owner.sequence_length = 1, 64
    owner.generation = 1
    return owner


def chain_and_engine(*owners):
    def chain(sequence, layers):
        result = DenseLayerChain.__new__(DenseLayerChain)
        result.packed = SimpleNamespace(shape=SimpleNamespace(batch_size=1, sequence_length=sequence),
                                        pack_logical_gradients=lambda named: named['adapter'])
        result.device = torch.device('cpu')
        result.global_edges = result.forward_checkpoint_lifetime = None
        result._pending = result._failed = False
        result.track_completed_bucket_scratch = True
        result.layers = layers
        return result

    engine = BucketedDenseTrainingEngine.__new__(BucketedDenseTrainingEngine)
    engine.chain = chain(64, owners)
    engine.packed = engine.chain.packed
    engine._chains = {64: engine.chain, 96: chain(96, ())}
    engine._initial_chain = engine.chain
    engine._geometry_replay_owners = {}
    engine._constructed_geometries = {(1, 64), (1, 96)}
    engine._next_chain_namespace = 2
    engine.sequence_buckets = (64, 96)
    engine._pending_shape = engine._pending_gradients = None
    return engine.chain, engine


def test_bucket_switch_retires_only_declared_scratch_from_actual_completed_backward():
    owner = dense_owner()
    cache = owner.destinations
    outgoing, engine = chain_and_engine(owner)
    original_seed = cache.values['product.0'].clone()
    serials = dict(cache._identities)
    original_wrapper = cache.values['product.0']
    # Give the real rebind a replacement leaf to exercise its identity check.
    # CPU tensors witness ownership only, never accelerator numerical results.
    outgoing._boundary = lambda values: tuple(value.clone() for value in values)
    incoming_gradient = torch.ones((64, 32), dtype=torch.bfloat16)
    written_product = cache.values['product.32']
    owner.backward = lambda gradient: (gradient, {'adapter': written_product})
    outgoing._pending = True
    arena, gradient = outgoing.backward_raw(incoming_gradient)

    bound = cache.values['product.0']
    assert bound is not original_wrapper
    before = ref(cache.values['activation_pair.0'])
    engine.select_geometry(1, 64)
    assert engine.chain is outgoing
    assert cache.values['product.0'] is bound
    assert before() is cache.values['activation_pair.0']

    engine.select_geometry(1, 96)
    assert before() is None
    assert set(cache.values) == {'unbound.output', 'rng_state'}
    assert cache._identities == serials
    assert cache.boundary_release_provenance()['released_cache_entries'] == 7
    assert torch.equal(arena, written_product)
    assert torch.equal(gradient, incoming_gradient)
    engine.select_geometry(1, 64)
    assert engine.chain is outgoing
    assert torch.equal(cache.buffer('product.0', (32, 32)), original_seed)


@pytest.mark.parametrize('change', ['wrapper', 'version', 'generation'])
def test_stale_completion_refuses_entire_outgoing_roster(change):
    first, second = dense_owner(), dense_owner(4)
    outgoing, engine = chain_and_engine(first, second)
    for owner in (first, second):
        owner.rebind(outgoing._boundary, observe_completed_bucket_scratch=True)

    cache = second.destinations
    if change == 'wrapper':
        cache.values['activation_pair.32'] = cache.values['activation_pair.32'].clone()
    elif change == 'version':
        cache.values['activation_pair.32'].add_(1)
    else:
        second.generation += 1

    with pytest.raises(RuntimeError, match='Dense bucket scratch'):
        engine.select_geometry(1, 96)
    assert engine.chain is outgoing
    assert 'product.0' in first.destinations.values and 'product.0' in cache.values
    assert first.destinations.boundary_release_provenance()['released_cache_entries'] == 0


def test_forward_rebind_and_pending_backward_do_not_publish_completion():
    owner = dense_owner()
    outgoing, engine = chain_and_engine(owner)
    owner.rebind(outgoing._boundary)
    with pytest.raises(RuntimeError, match='pending or unhealthy'):
        outgoing._pending = True
        engine.select_geometry(1, 96)
    outgoing._pending = False
    engine.select_geometry(1, 96)
    assert 'product.0' in owner.destinations.values


def test_outgoing_scratch_retires_before_new_chain_construction(monkeypatch):
    from tt_finetune.runtime import dense_buckets

    owner = dense_owner()
    outgoing, engine = chain_and_engine(owner)
    owner.rebind(outgoing._boundary, observe_completed_bucket_scratch=True)
    incoming = engine._chains.pop(96)
    engine._initial_chain = outgoing
    engine._model = engine._rotary_provider = None
    engine.device = outgoing.device
    monkeypatch.setattr(dense_buckets, 'dense_bucket_view', lambda *args, **kwargs: incoming.packed)

    def construct(*args, **kwargs):
        assert set(owner.destinations.values) == {'unbound.output', 'rng_state'}
        assert kwargs['shared_frozen_from'] is outgoing
        return incoming

    monkeypatch.setattr(dense_buckets, 'DenseLayerChain', construct)
    engine.select_geometry(1, 96)
    assert engine.chain is incoming
    assert incoming.track_completed_bucket_scratch is True


@pytest.mark.parametrize(
    ('rows', 'override', 'bounded'),
    [(4096, None, False), (3129344, None, True), (3129344, 'compact_metadata_v2', False)],
)
def test_variable_layerwise_reuses_existing_private_adamw_bound(monkeypatch, rows, override, bounded):
    from tt_finetune.runtime.adamw_range_storage import (
        BOUNDED, bounded_private_budget, private_bytes, selected_range_rows,
    )
    from tt_finetune.runtime.public_training_memory_policy import (
        ADAMW, bind_variable_layerwise_adamw_storage, public_training_memory_scope,
    )

    if override is None:
        monkeypatch.delenv(ADAMW, raising=False)
    else:
        monkeypatch.setenv(ADAMW, override)
    with public_training_memory_scope():
        assert selected_range_rows(rows) is None
        bind_variable_layerwise_adamw_storage(rows)
        selected = selected_range_rows(rows)
        if bounded:
            assert 0 < selected < rows
            assert private_bytes(selected) <= bounded_private_budget(BOUNDED)
        else:
            assert selected is None


def test_prepared_cadence_uses_actual_frame_order_across_epochs():
    from tt_finetune.runtime.native_prepared_worker_data import bind_prepared_worker_data

    widths = (512, 512, 1024, 2080, 3072)
    frames = [{'input_ids': torch.zeros((1, width), dtype=torch.long)} for width in reversed(widths)]
    windows = [SimpleNamespace(divisor=1, frame_indices=(i,)) for i in reversed(range(len(widths)))]
    build = bind_prepared_worker_data(lambda: None, frames=frames, windows=windows,
        epoch_frames={0: (4, 3), 1: (2, 1, 0)}, window_data={}, data_plan='prepared',
        eval_frames=(), evaluation=None)
    assert build()._prepared_single_frame_update_geometries() == tuple((1, width) for width in widths)


def prepared_chain_retirement(widths):
    from tt_finetune.runtime.dense_head_attention import DenseLogicalHeadAttention
    from tt_finetune.runtime.resident_training_ops import ResidentTrainingOps

    _, engine = chain_and_engine(dense_owner())
    for key, chain in engine._chains.items():
        if not chain.layers:
            chain.layers = (dense_owner(namespace=key),)
        for owner in chain.layers:
            owner.logical_head_attention = DenseLogicalHeadAttention.__new__(DenseLogicalHeadAttention)
            owner.logical_head_attention.query_position = None
            owner.gated_mlp.projections['down'].a = torch.ones((17, 32), dtype=torch.bfloat16)
    engine._initial_chain = engine.chain = engine._chains[96]
    engine.packed = engine.chain.packed
    engine.update_engine = SimpleNamespace(optimizer_state=torch.zeros(1))
    engine.clip_adamw = lambda *args: None
    ops = ResidentTrainingOps.__new__(ResidentTrainingOps)
    ops.executor = SimpleNamespace(engine=engine, edges=SimpleNamespace(),
                                   plan=SimpleNamespace(batch_size=1, sequence_length=96))
    ops.optimizer_steps = ops._completed_micro_steps = 0
    ops._prepared_dense_update_geometries = tuple((1, width) for width in widths)
    ops._dense_geometry_last_use = {geometry: index for index, geometry in
                                    enumerate(ops._prepared_dense_update_geometries, 1)}
    ops._completed_dense_chain = None
    ops.dense_chain_retirement = {
        'enabled': True, 'retired_count': 0, 'retired_sequence_buckets': [], 'backward_layer_scratch': {},
    }
    ops._scalar_schedule = tuple(range(len(widths)))
    ops._debug_phase = ops._require_optimizer_rate = ops._record = lambda *args: None
    ops._device_barrier = lambda *args, **kwargs: None
    ops.max_grad_norm = None
    ops.execution_graph_layout = 'auto'
    ops.audit_gradients = False
    ops.profile_phases = False
    ops._gradient_window = None
    return ops, engine


def select_prepared(ops, width):
    return ops._select_training_geometry({'input_ids': torch.zeros((1, width), dtype=torch.long)})


def commit_prepared(ops):
    ops._completed_micro_steps += 1
    ops._raw_gradients = torch.ones((32, 32), dtype=torch.bfloat16)
    ops.optimizer_step()


def test_complete_chain_retires_only_after_its_final_committed_use(monkeypatch):
    from tt_finetune.runtime import dense_buckets

    ops, engine = prepared_chain_retirement((64, 64, 96, 64, 96))
    outgoing = ref(engine._chains[64])
    parameter = ref(outgoing().layers[0].gated_mlp.projections['down'].a)
    optimizer = engine.optimizer_state
    initial = engine._initial_chain
    for width in (64, 64, 96, 64):
        assert select_prepared(ops, width) == (1, width)
        commit_prepared(ops)
        assert outgoing() is engine._chains[64]
    assert ops._completed_dense_chain[0] == 4

    assert select_prepared(ops, 96) == (1, 96)
    assert outgoing() is None and parameter() is None
    assert engine.chain is initial and engine.optimizer_state is optimizer
    assert engine.constructed_geometries == ((1, 64), (1, 96))
    assert engine.constructed_sequence_buckets == (64, 96)
    assert ops.dense_chain_retirement == {
        'enabled': True, 'retired_count': 1, 'retired_sequence_buckets': [64], 'backward_layer_scratch': {},
    }

    namespaces = []
    def construct(*args, **kwargs):
        namespaces.append(kwargs['seed_namespace'])
        assert kwargs['shared_frozen_from'] is initial
        chain = chain_and_engine(dense_owner())[0]
        chain.packed = args[0]
        return chain

    engine._model = engine._rotary_provider = None
    engine.device = initial.device
    engine.sequence_buckets += (128,)
    monkeypatch.setattr(dense_buckets, 'DenseLayerChain', construct)
    monkeypatch.setattr(dense_buckets, 'dense_bucket_view',
                        lambda *args, **kwargs: SimpleNamespace(shape=SimpleNamespace(**kwargs)))
    engine.select_geometry(1, 64)
    engine.select_geometry(1, 128)
    assert namespaces == [2, 3]
    assert engine.constructed_geometries == ((1, 64), (1, 96), (1, 128))


@pytest.mark.parametrize('failure', ('geometry', 'cursor', 'generation', 'pending', 'uncommitted'))
def test_completed_chain_release_fails_closed(failure):
    ops, engine = prepared_chain_retirement((64, 96))
    assert select_prepared(ops, 64) == (1, 64)
    outgoing = engine.chain
    if failure != 'uncommitted':
        commit_prepared(ops)
    if failure == 'cursor':
        ops._completed_micro_steps += 1
    elif failure == 'generation':
        outgoing.layers[0].gated_mlp.projections['down'].generation += 1
    elif failure == 'pending':
        outgoing._pending = True
    with pytest.raises(RuntimeError, match='Dense chain retirement'):
        select_prepared(ops, 64 if failure == 'geometry' else 96)
    assert engine.chain is outgoing and engine._chains[64] is outgoing
    assert outgoing.layers[0].gated_mlp.projections['down'].a is not None


@pytest.mark.parametrize('widths, retires', [((96, 64), True), ((96, 64, 96), False)])
def test_last_use_retires_each_completed_backward_layer_before_next_layer(widths, retires):
    ops, engine = prepared_chain_retirement(widths)
    assert select_prepared(ops, 96) == (1, 96)
    chain = engine.chain
    early = dense_owner(99)
    late, = chain.layers
    early.logical_head_attention = late.logical_head_attention
    chain.layers = (early, late)
    chain._boundary = tuple
    chain._pending = True
    engine.compiled_replay_owner = None
    ops._initial_hidden = torch.ones((1, 96, 32), dtype=torch.bfloat16)
    ops._top_gradient = ops._initial_hidden.clone()
    ops._pending_loss = torch.ones((), dtype=torch.bfloat16)
    engine._pending_shape = tuple(ops._initial_hidden.shape)
    late_cache = late.destinations.values
    dormant = ref(late_cache['activation_pair.32'])
    hidden_alias = ref(late_cache['residual.backward'])
    adapter_alias = ref(late_cache['projection.output'])
    expected_adapter = adapter_alias().clone()
    order = []

    def backward_late(_):
        order.append('late')
        return hidden_alias(), {'late.adapter': adapter_alias()}

    def backward_early(gradient):
        order.append('early')
        assert (dormant() is None) is retires
        assert gradient is hidden_alias() and adapter_alias() is not None
        assert ('projection.output' not in late_cache) is retires
        return torch.zeros_like(ops._initial_hidden.reshape(96, 32)), {'early.adapter': gradient}

    def pack(named):
        assert tuple(named) == ('late.adapter', 'early.adapter')
        assert named['late.adapter'] is adapter_alias()
        assert named['early.adapter'] is hidden_alias()
        return torch.stack(tuple(named.values()))

    late.backward, early.backward, chain.packed.pack_logical_gradients = backward_late, backward_early, pack
    ops.backward(ops._pending_loss, 1)
    assert order == ['late', 'early']
    assert torch.equal(ops._raw_gradients[0], expected_adapter)
    assert not chain._pending and not chain._failed
    assert ops.dense_chain_retirement['backward_layer_scratch'] == (
        {'96': {'released_layers': 2, 'released_destination_entries': 14}} if retires else {})


@pytest.mark.parametrize('corruption', ['cursor', 'geometry', 'accumulation'])
def test_last_use_backward_rejects_stale_prepared_geometry(corruption):
    ops, engine = prepared_chain_retirement((96, 64))
    assert select_prepared(ops, 96) == (1, 96)
    if corruption == 'cursor':
        ops._completed_micro_steps += 1
    elif corruption == 'geometry':
        engine.select_geometry(1, 64)
    with pytest.raises(RuntimeError, match='Dense chain retirement lost its prepared frame cursor|scratch retirement requires its exact prepared microbatch cursor'):
        ops._last_use_backward_options(2 if corruption == 'accumulation' else 1)
    assert ops.dense_chain_retirement['backward_layer_scratch'] == {}


def test_last_use_backward_stale_scratch_stops_before_next_layer(monkeypatch):
    early, late = dense_owner(), dense_owner(4)
    chain, _ = chain_and_engine(early, late)
    chain._pending = True
    original_rebind = late.rebind
    late.backward = lambda gradient: (gradient, {'adapter': gradient})
    calls = []
    early.backward = lambda gradient: calls.append(gradient)

    def stale_rebind(*args, **kwargs):
        leaves = original_rebind(*args, **kwargs)
        late.generation += 1
        return leaves

    monkeypatch.setattr(late, 'rebind', stale_rebind)
    with pytest.raises(RuntimeError, match='Dense bucket scratch completion is stale'):
        chain.backward_raw(torch.zeros((64, 32)), on_layer_scratch_retired=calls.append)
    assert not calls and chain._failed
    assert 'projection.output' in late.destinations.values and 'projection.output' in early.destinations.values


@pytest.mark.parametrize('prepared_horizon, enabled', [(5, True), (6, False), (None, False)])
def test_completed_chain_horizon_uses_updates_not_terminal_scheduler_value(prepared_horizon, enabled):
    from tt_finetune.runtime.resident_training_ops import ResidentTrainingOps
    from tt_finetune.worker import _scheduler_values

    widths = (64, 64, 96, 64, 96)
    fixture, engine = prepared_chain_retirement(widths)
    engine.device = torch.device('cpu')
    engine.supports_completed_chain_retirement = lambda: True
    engine.configure_gradient_clipping = engine.materialize_device_state = lambda *args: None
    engine.canonicalize_device_tensors = lambda *items: items
    fixture.executor.packed = SimpleNamespace(abi_version='dense_adapters_v1',
                                              trainable_pages=torch.ones((32, 32), dtype=torch.bfloat16))
    config = SimpleNamespace(learning_rate=2e-4, lr_scheduler_type='constant', warmup_steps=0, warmup_ratio=0.0)
    rates, _ = _scheduler_values(config, len(widths))
    assert len(rates) == len(widths) + 1
    ops = ResidentTrainingOps(
        executor=fixture.executor, device_manager=None, learning_rates=rates,
        beta1=.9, beta2=.999, epsilon=1e-8, weight_decay=.01,
        prepared_dense_update_geometries=fixture._prepared_dense_update_geometries,
        prepared_dense_training_horizon=prepared_horizon,
    )
    assert ops.learning_rates == tuple(rates)
    assert ops._dense_geometry_last_use == ({(1, 64): 4, (1, 96): 5} if enabled else {})
    assert ops.dense_chain_retirement == {
        'enabled': enabled, 'retired_count': 0, 'retired_sequence_buckets': [], 'backward_layer_scratch': {},
    }


def test_dense_refresh_groups_current_views_once_and_rebinds_each_generation():
    from tt_finetune.runtime.dense_source_modules import source_module_norm_owners

    calls = []
    class Layer:
        def refresh(self, current):
            self.views = current

        def rebind(self, boundary, extra=()):
            calls.append(len(extra))
            return boundary(extra)

        def forward(self, hidden, *, save_backward):
            return hidden

    chain = DenseLayerChain.__new__(DenseLayerChain)
    chain.device = torch.device('cpu')
    chain.layers = (Layer(), Layer())
    assert all(not tuple(source_module_norm_owners(layer)) for layer in chain.layers)
    chain.packed = SimpleNamespace(abi_version='dense_adapters_v1',
        logical_state=lambda pages: {'b': pages[:32], 'a': pages[32:]})
    chain.collect_parameter_views = True
    chain._pending = chain._failed = False
    chain._boundary = lambda values: tuple(t.clone() for t in values)
    for offset in (0, 33):
        pages = (torch.arange(2048, dtype=torch.int16) + offset).view(torch.bfloat16).reshape(64, 32)
        chain.forward_hidden(torch.zeros(1), pages)
        first, second = (layer.views for layer in chain.layers)
        assert tuple(second) == ('b', 'a')
        assert all(second[k] is not first[k] for k in first)
        assert torch.equal(torch.cat(tuple(second.values())).view(torch.int16), pages.view(torch.int16))
        chain._pending = False
    assert calls == [2, 1, 0, 1] * 2


def test_variable_layerwise_parameter_copy_uses_only_first_state_plane(monkeypatch):
    from tt_finetune.kernels import tt_lang_arena_page_copy
    from tt_finetune.runtime import resident_engine

    words = torch.arange(3072, dtype=torch.int16)
    words[1] = -32768
    state = words.view(torch.bfloat16).reshape(96, 32)
    engine = BucketedDenseTrainingEngine.__new__(BucketedDenseTrainingEngine)
    engine.device = state.device
    engine.packed = SimpleNamespace(abi_version='dense_adapters_v1', trainable_pages=state[:32].clone())
    engine.update_engine = SimpleNamespace(optimizer_state=state)
    engine._tiled_parameter_prefix = True

    def build(*, rows, columns, source_page_offset):
        assert (rows, columns, source_page_offset) == (32, 32, 0)

        def transfer(source, destination):
            assert source is state
            assert destination.shape == (32, 32) and destination.dtype == torch.bfloat16
            return destination.copy_(source[:32])

        return transfer

    monkeypatch.setattr(tt_lang_arena_page_copy, 'build_tt_lang_arena_page_copy', build)
    monkeypatch.setattr(resident_engine, '_device_seed',
                        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    assert torch.equal(engine.current_parameter_pages().view(torch.int16), state[:32].view(torch.int16))


@pytest.mark.parametrize('index, width, retire', [
    (0, 512, False), (1, 512, True), (2, 1024, True), (3, 2080, True), (4, 3072, True),
])
def test_optimizer_leaves_completed_scratch_live_only_for_same_geometry(index, width, retire):
    from tt_finetune.runtime.resident_training_ops import ResidentTrainingOps

    owner = dense_owner()
    chain, engine = chain_and_engine(owner)
    owner.rebind(chain._boundary, observe_completed_bucket_scratch=True)
    chain.packed.shape.sequence_length = width
    calls = []
    gradients = torch.ones((64, 32), dtype=torch.bfloat16)

    class ReachedOptimizer(Exception):
        pass

    def verify_gradient_and_cache(value, scalar):
        assert value is gradients
        assert scalar == index
        assert ('projection.output' not in owner.destinations.values) == retire
        assert 'rng_state' in owner.destinations.values
        calls.append(value)
        raise ReachedOptimizer

    ops = ResidentTrainingOps.__new__(ResidentTrainingOps)
    ops.executor = SimpleNamespace(engine=engine)
    ops.optimizer_steps = index
    ops._completed_micro_steps = index + 1
    ops._raw_gradients = gradients
    ops._scalar_schedule = tuple(range(5))
    ops._prepared_dense_update_geometries = tuple((1, s) for s in (512, 512, 1024, 2080, 3072))
    ops._dense_geometry_last_use = {}
    ops.max_grad_norm = None
    ops._require_optimizer_rate = lambda: None
    ops._debug_phase = lambda *args: None
    engine.clip_adamw = verify_gradient_and_cache

    with pytest.raises(ReachedOptimizer):
        ops.optimizer_step()
    assert len(calls) == 1

    chain.packed.shape.sequence_length = 128
    before = dict(owner.destinations.values)
    with pytest.raises(RuntimeError, match='prepared physical geometry'):
        ops.optimizer_step()
    assert owner.destinations.values == before
