"""Batched reported Flash and bounded per-example replay/adjoint transport.

Reported positioning and SDK attention retain the actual batch geometry of the
compiled contract. Serializing that graph can change its floating-point words.
Replay delegates keep their bounded B1 numerical programs. The selecting batch
layer must separately qualify projections/loss/reductions and account for the
linear saved state and transport allocations before selecting this owner.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import weakref

import torch


_GROUPED_TRANSPORT = ContextVar("streamed_batch_attention_grouped_transport", default=None)


def plan_batch_attention_grouped_transport(memory, *, attention, activation, norm_reserve_bytes):
    """Admit one completion for each adjoint's Q/K/V tuple and for its joins."""
    from .dense_frozen_score_memory import tiled_interleaved_dram_bytes

    geometry = memory["initial_geometry"]
    batch, sequence, query, key, width = (geometry[name] for name in
        ("batch_size", "sequence_length", "query_features", "kv_features", "head_dimension"))
    if (batch <= 1 or not memory.get("layerwise_local_replay")
            or memory["physical_sequences"] != [sequence]
            or width <= 0 or query % width or key % width):
        return None
    shapes = ((batch, sequence, query // width, width),
              (batch, sequence, key // width, width),
              (batch, key // width, sequence, width))
    # Include physical padding and bank alignment. Charge extra storage for
    # simultaneous producer, publication and layout-conversion owners.
    reserved = sum(3 * tiled_interleaved_dram_bytes(shape, torch.bfloat16,
                                                  bank_count=8, alignment_bytes=64)
                   for shape in shapes)
    existing = (norm_reserve_bytes + (attention or {}).get("extra_replay_bytes", 0)
                + (activation or {}).get("extra_reserve_bytes", 0))
    peak = max(memory["estimated_peak_bytes"],
               memory["estimated_phase_bytes"]["local_replay_attention"] + existing + reserved)
    if peak > memory["guarded_dram_bytes"]:
        return None
    plan = dict(geometry=[batch, sequence, query, key, width],
                extra_reserve_bytes=reserved, estimated_peak_bytes=peak)
    if (attention or {}).get("serial_example_replay_batch") == batch and sequence % 32 == width % 32 == 0:
        # The seed, raw output and per-example consumer can overlap.
        head_rows = (batch * (query // width) * sequence, width)
        input_reserve = 3 * tiled_interleaved_dram_bytes(head_rows, torch.bfloat16,
                                                        bank_count=8, alignment_bytes=64)
        input_peak = max(peak, memory["estimated_phase_bytes"]["local_replay_attention"]
                         + existing + reserved + input_reserve)
        if input_peak <= memory["guarded_dram_bytes"]:
            plan.update(tiled_projection_adjoint=True, projection_adjoint_bytes=input_reserve,
                        extra_reserve_bytes=reserved + input_reserve, estimated_peak_bytes=input_peak)
    return plan


@contextmanager
def batch_attention_grouped_transport_scope(plan):
    usage = dict(delegate_completions=0, joined_completions=0)
    if plan is not None and plan.get("tiled_projection_adjoint"):
        usage["projection_adjoint_transports"] = 0
    token = _GROUPED_TRANSPORT.set((plan, usage) if plan is not None else None)
    try:
        yield usage
    finally:
        _GROUPED_TRANSPORT.reset(token)


def batch_attention_transport_bytes(geometry):
    """Old per-example BF16 adjoints and their batch joins can overlap.

    The active FP32 kernel workspace is still serial. Reserve two complete
    Q/K/V-gradient sets only for batch transport, without multiplying frozen
    operands, optimizer moments or a serial transient workspace by B.
    """
    batch = getattr(geometry,'batch_size',1)
    if batch == 1:
        return 0
    reserved = 4 * batch * geometry.sequence_length * (geometry.query_features + 2 * geometry.kv_features)
    state = _GROUPED_TRANSPORT.get()
    if state is not None:
        actual = [batch, geometry.sequence_length, geometry.query_features,
                  geometry.kv_features, geometry.head_dimension]
        if actual == state[0]["geometry"]:
            reserved += state[0]["extra_reserve_bytes"]
    return reserved


class _ExampleLayer:
    """Dynamic destination bank, disjoint example namespace, shared frozen data."""

    def __init__(self, parent, index):
        self._parent = weakref.proxy(parent)
        self.index = index
        self.shape = replace(parent.shape, batch_size=1)
        self.device = parent.device

    @property
    def position_mode(self):
        return self._parent.position_mode

    @property
    def compiled_replay_active(self):
        return self._parent.compiled_replay_active

    def _buffer(self, name, shape, dtype=torch.bfloat16):
        # Keep the existing completed-backward retirement prefix outermost.
        ordered = 'backward.safe_streamed.ordered.'
        if name.startswith(ordered):
            # Keep the original tiny-tag seed selector visible while each
            # example retains a disjoint destination identity.
            return self._parent._buffer(
                ordered + f'example{self.index}.' + name[len(ordered):], shape, dtype)
        prefix = 'backward.' if name.startswith('backward.') else ''
        suffix = name[len(prefix):]
        return self._parent._buffer(prefix + f'example{self.index}.' + suffix, shape, dtype)


class _ExampleContext:
    """A slice of the actual outer checkpoint, with no duplicate tensor roots.

    The existing layer boundary replaces outer.saved_tensors atomically. Every
    delegate immediately observes those new leaves; an old per-example tuple
    must never keep a retired lazy graph alive until backward.
    """

    def __init__(self, outer):
        self._outer = weakref.ref(outer)
        self._start = self._count = None
        self._cleared = False

    @property
    def saved_tensors(self):
        if self._cleared or self._count is None:
            return ()
        outer = self._outer()
        if outer is None:
            raise RuntimeError('batched attention lost its enclosing checkpoint')
        values = outer.saved_tensors[self._start:self._start + self._count]
        if len(values) != self._count:
            raise RuntimeError('batched attention checkpoint layout changed')
        return values

    @saved_tensors.setter
    def saved_tensors(self, values):
        values = tuple(values)
        if not values:
            self._cleared = True
            return
        if self._cleared:
            raise RuntimeError('consumed example checkpoint cannot be revived')
        outer = self._outer()
        if outer is None:
            raise RuntimeError('batched attention lost its enclosing checkpoint')
        old = tuple(getattr(outer, 'saved_tensors', ()))
        if self._count is None:
            self._start, self._count = len(old), len(values)
            outer.saved_tensors = old + values
        else:
            if len(values) != self._count or len(old) < self._start + self._count:
                raise RuntimeError('example checkpoint cannot change its saved layout')
            outer.saved_tensors = old[:self._start] + values + old[self._start + self._count:]

    def save_for_backward(self, *values):
        self.saved_tensors = values


class StreamedBatchAttention:
    """Serial bounded delegates; one logical batched checkpoint generation.

    This component is XLA-only and requires an explicit bounded owner factory.
    Metadata/host tests do not establish model or numerical acceptance.
    """

    fixed_attention_tile_tokens = 32

    def __init__(self, layer, owner_factory):
        shape = layer.shape
        if (type(shape.batch_size) is not int or shape.batch_size <= 1
                or torch.device(layer.device).type != 'xla'
                or shape.sequence_length % 32 or shape.head_dim % 32
                or shape.query_heads % shape.kv_heads
                or layer.position_mode not in ('split_half_rope', 'none')):
            raise ValueError('batch transport requires actual tiled XLA MHA/GQA and represented positions')
        # Refuse a legacy/query-only constructor BEFORE it can allocate masks.
        if getattr(owner_factory, 'fixed_attention_tile_tokens', None) != 32:
            raise NotImplementedError('batch transport requires an explicitly bounded delegate factory')
        scale_contract = getattr(owner_factory, 'sdk_forward_scale_contract', None)
        if scale_contract not in ('literal', 'compiled_tt_split_root_scale'):
            raise NotImplementedError('batch reported forward requires an explicit SDK scalar contract')
        if (layer.position_mode != 'none'
                and getattr(owner_factory,'accepts_prepositioned_qk',False) is not True):
            raise NotImplementedError('batch replay requires a delegate that accepts actual batched positions')
        self.layer = weakref.proxy(layer)
        self.shape, self.device = shape, torch.device(layer.device)
        self._sdk_scale_contract = scale_contract
        self.views = tuple(_ExampleLayer(layer, index) for index in range(shape.batch_size))
        self.owners = tuple(owner_factory(view) for view in self.views)
        if any(getattr(type(owner), 'fixed_attention_tile_tokens', None) != 32 for owner in self.owners):
            raise NotImplementedError('batch delegate changed its bounded attention capability')
        self.pending = None
        self.failed = False
        self.generation = self.reported_calls = self.replay_calls = self.backward_calls = 0

    @staticmethod
    def _retire(*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

    def _tensor(self, value, shape):
        return (isinstance(value, torch.Tensor) and tuple(value.shape) == shape
            and value.dtype == torch.bfloat16 and value.device == self.device)

    def _healthy(self):
        if self.failed or self.layer.shape != self.shape:
            raise RuntimeError('batch attention failed or its physical geometry changed')

    @staticmethod
    def _sdk_forward(query, key, value, scale):
        import tt_torch.custom_ops
        return torch.ops.tt.scaled_dot_product_attention(query,key,value,None,True,scale)

    def _reported_forward(self, context, query, key, value, cosine, sine, arena, scale):
        from .streamed_compiled_replay import position_qk
        q,k,cosine,sine = position_qk(query,key,cosine,sine,
            position_mode=self.layer.position_mode)
        selected = float(scale)
        if self._sdk_scale_contract == 'compiled_tt_split_root_scale':
            from .dense_compiled_attention import compiled_sdpa_loss_scale
            selected = compiled_sdpa_loss_scale(scale,contract=self._sdk_scale_contract)
        # Keep positioning and SDK execution in the actual batch graph. A B1
        # loop is not a byte-preserving substitute even when a random SDK-only
        # fixture happens to match. SDK Flash retains its bounded score tiles.
        out = self._sdk_forward(q,k,value,selected)
        if not self._tensor(out,(self.shape.batch_size,self.shape.query_heads,
                self.shape.sequence_length,self.shape.head_dim)):
            raise ValueError('batched SDK changed its reported output ABI')
        result, = self._retire(out)
        context.saved_tensors = (q,k,value,*(() if self.layer.position_mode == 'none'
            else (cosine,sine,arena)))
        return result

    @torch.no_grad()
    def forward(self, context, query, key, value, cosine, sine, arena, scale):
        self._healthy()
        s = self.shape
        b, n, h, k, d = s.batch_size, s.sequence_length, s.query_heads, s.kv_heads, s.head_dim
        if (self.pending is not None or getattr(context, 'saved_tensors', ())
                or any(getattr(owner, 'pending', None) is not None for owner in self.owners)
                or not self._tensor(query, (b,n,h,d)) or not self._tensor(key, (b,n,k,d))
                or not self._tensor(value, (b,k,n,d))
                or type(scale) not in (int,float) or scale != s.attention_scale):
            raise ValueError('batch forward changed its actual input geometry or checkpoint lease')
        if self.layer.position_mode == 'none':
            if any(t is not None for t in (cosine,sine,arena)):
                raise ValueError('NoPE batch transport requires absent position operands')
        elif (not any(self._tensor(cosine,shape)and self._tensor(sine,shape)for shape in((n,d),(b,n,d)))
                or not self._tensor(arena, (b*(h+k)*n,d))):
            raise ValueError('batch positions require actual shared or per-example tables and disjoint inverse destinations')
        replay = self.layer.compiled_replay_active
        if type(replay) is not bool:
            raise ValueError('batch replay phase must be explicit')
        # The normal manual layer context is weak-referenceable. Test this
        # before any delegate or destination write, not after a partial batch.
        weakref.ref(context)
        context.saved_tensors = ()
        context._batch_children = ()
        self.generation += 1
        context._batch_owner_token = id(self)
        context._batch_generation = self.generation
        context._batch_replay = replay
        outputs = []
        try:
            if not replay:
                result = self._reported_forward(context,query,key,value,cosine,sine,arena,scale)
                self.reported_calls += 1
                return result
            context._batch_children = tuple(_ExampleContext(context) for _ in range(b))
            positioned = None
            if self.layer.position_mode != 'none':
                from .streamed_compiled_replay import position_qk
                positioned = self._retire(*position_qk(query,key,cosine,sine,
                    position_mode=self.layer.position_mode)[:2])
            for index, (owner, child) in enumerate(zip(self.owners, context._batch_children, strict=True)):
                private = None if arena is None else arena[index*(h+k)*n:(index+1)*(h+k)*n]
                options = {} if positioned is None else dict(positioned_qk=(
                    positioned[0][index:index+1],positioned[1][index:index+1]))
                tables=(cosine[index],sine[index])if cosine is not None and cosine.ndim==3 else(cosine,sine)
                out = owner.forward(child, query[index:index+1], key[index:index+1],
                    value[index:index+1], *tables, private, scale, **options)
                if not self._tensor(out, (1,h,n,d)):
                    raise ValueError('batch delegate changed its terminal output ABI')
                outputs.append(self._retire(out)[0])
            result, = self._retire(torch.cat(outputs, dim=0))
            self.pending = context
            self.replay_calls += 1
            return result
        except BaseException:
            self.failed, self.pending = True, context
            raise

    @torch.no_grad()
    def backward(self, context, gradient, *, token_major=False):
        self._healthy()
        s = self.shape
        b, n, h, k, d = s.batch_size, s.sequence_length, s.query_heads, s.kv_heads, s.head_dim
        expected = (b * n, h * d) if token_major else (b, h, n, d)
        if (self.pending is not context or not getattr(context, '_batch_replay', False)
                or context._batch_owner_token != id(self) or context._batch_generation != self.generation
                or len(context._batch_children) != b or not self._tensor(gradient, expected)):
            raise RuntimeError('batch backward requires its exact current replay checkpoint')
        state = _GROUPED_TRANSPORT.get()
        parts = ([], [], [])
        grouped = state is not None and state[0]["geometry"] == [b, n, h * d, k * d, d]
        try:
            if token_major and grouped and state[0].get("tiled_projection_adjoint"):
                from ..kernels.tt_lang_dense_head_rows import build_tt_lang_dense_head_rows

                transport = build_tt_lang_dense_head_rows(
                    tokens=n, heads=h, dimension=d, to_heads=True, batch_size=b)
                destination = self.layer._buffer("backward.attention_projection_heads", transport.plan.output_shape)
                gradient = transport(gradient, destination).reshape(b, h, n, d)
                state[1]["projection_adjoint_transports"] += 1
            elif token_major:
                gradient = gradient.reshape(b, n, h, d).transpose(1, 2)
            for index, (owner, child) in enumerate(zip(self.owners, context._batch_children, strict=True)):
                result = owner.backward(child, gradient[index:index+1])
                if len(result) != 7 or any(t is not None for t in result[3:]):
                    raise ValueError('batch delegate changed its backward scalar ABI')
                adjoints = result[:3]
                for tensor, expected in zip(adjoints, ((1,n,h,d),(1,n,k,d),(1,k,n,d)), strict=True):
                    if not self._tensor(tensor, expected):
                        raise ValueError('batch delegate changed a terminal gradient ABI')
                if grouped:
                    # dQ and dK can share an inverse-position producer.
                    # Resolve each tensor ID before clearing the checkpoint.
                    adjoints = self._retire(*adjoints)
                    state[1]["delegate_completions"] += 1
                for values, tensor in zip(parts, adjoints, strict=True):
                    values.append(tensor if grouped else self._retire(tensor)[0])
                child.saved_tensors = ()
            if grouped:
                joined = self._retire(*(torch.cat(values, dim=0) for values in parts))
                state[1]["joined_completions"] += 1
            else:
                joined = []
                for values in parts:
                    joined.append(self._retire(torch.cat(values, dim=0))[0])
                    values.clear()
            context.saved_tensors, context._batch_children = (), ()
            self.pending = None
            self.backward_calls += 1
            return (*joined, None, None, None, None)
        except BaseException:
            self.failed = True
            raise

    @property
    def sdk_forward_calls(self):
        return self.reported_calls + sum(owner.sdk_forward_calls for owner in self.owners)

    @property
    def replay_forward_calls(self):
        return sum(owner.replay_forward_calls for owner in self.owners)

    @property
    def replay_backward_calls(self):
        return sum(owner.replay_backward_calls for owner in self.owners)

    def provenance(self):
        return dict(contract='streamed_batched_reported_serial_bounded_replay_transport_candidate_v2',
            batch_size=self.shape.batch_size, sequence_length=self.shape.sequence_length,
            attention_tile=[32,32], reported_forward_actual_batch_geometry=True,
            replay_positions_actual_batch_geometry=True,
            reported_SDK_scale_contract=self._sdk_scale_contract,
            serial_replay_and_adjoint_execution=True,
            disjoint_example_destination_namespaces=True, outer_checkpoint_is_only_saved_tensor_authority=True,
            positional_tables_shared_not_recomputed=True, arithmetic_contractions_or_reductions_added=False,
            reported_calls=self.reported_calls,replay_calls=self.replay_calls,backward_calls=self.backward_calls,
            checkpoint_pending=self.pending is not None,failed=self.failed,
            actual_kernel_calls=dict(sdk_forward=self.sdk_forward_calls,
                replay_forward=self.replay_forward_calls,replay_backward=self.replay_backward_calls),
            delegate_actual_kernel_calls=dict(sdk_forward=sum(owner.sdk_forward_calls for owner in self.owners),
                replay_forward=self.replay_forward_calls,replay_backward=self.replay_backward_calls),
            delegate_owners=[owner.provenance() for owner in self.owners],
            explicit_bounded_contract_selection_required=True,numerical_model_or_physical_acceptance=False)
