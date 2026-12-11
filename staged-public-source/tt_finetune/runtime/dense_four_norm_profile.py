"""Per-engine Original-TT four-boundary numerical composition.

Selection uses actual typed normalization/attention/activation/geometry, never
model identifiers. No class-global monkeypatches, host evolved arithmetic or
whole-model replay. Numerical/lifecycle qualification remains source scoped.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from types import MethodType
import torch

from .dense_four_norm_compiled_math import (FRONTEND, FusedForward, FusedAdjoint,
    SoftcapAdjoint, LiteralProduct, LiteralPosition, classify_expression, require_fused_tanh)
from .dense_native_rms_norm import DenseNativeRMSNorm, DenseRMSCheckpoint
from .dense_literal_norm import DenseLiteralNorm, terminal_float_adjoint_index

CONTRACT = 'original_tt_four_boundary_unit_offset_compound_profile_v1'


def require_unit_offset_rms(caller):
    from .dense_rms_norm_caller import DenseRMSNormCaller
    if not isinstance(caller, DenseRMSNormCaller):
        raise NotImplementedError('four-boundary profile requires actual RMS callers')
    tensor = lambda i: ('tensor', i)
    literal = lambda v: ('literal', v)
    cast = lambda i, dtype: ('aten._to_copy.default', (tensor(i),), (('dtype', literal(dtype)),), dtype)
    expected = (cast(0, torch.float32),
        ('aten.pow.Tensor_Scalar', (tensor(3), literal(2)), (), torch.float32),
        ('aten.mean.dim', (tensor(4), ('sequence', (literal(-1),)), literal(True)), (), torch.float32),
        ('aten.add.Tensor', (tensor(5), literal(caller.epsilon)), (), torch.float32),
        ('aten.rsqrt.default', (tensor(6),), (), torch.float32),
        ('aten.detach.default', (tensor(7),), (), torch.float32),
        ('aten.mul.Tensor', (tensor(3), tensor(7)), (), torch.float32),
        cast(1, torch.float32),
        ('aten.add.Tensor', (tensor(10), literal(1.0)), (), torch.float32),
        ('aten.mul.Tensor', (tensor(9), tensor(11)), (), torch.float32),
        cast(12, torch.bfloat16))
    if (tuple((n.operator, n.args, n.kwargs, n.dtype) for n in caller.forward_nodes) != expected
            or tuple(n.output for n in caller.forward_nodes) != tuple(range(3, 14)) or caller.output_index != 13):
        raise NotImplementedError('requires actual FP32 RMS times FP32(raw BF16 gamma+1), then BF16')
    return caller


def norm_contexts(canonical):
    d = canonical.architecture
    if (d.block_norm_placement != 'pre_post_norm' or d.norm_kind != 'rms_norm'
            or d.attention_qk_norm is not None or d.moe is not None or canonical.global_projections
            or canonical.final_norm is None or not canonical.layers):
        raise NotImplementedError('profile requires actual four-boundary RMS topology')
    result = {}
    roles = ('attention_input', 'attention_output', 'mlp_input', 'mlp_output')
    for index, layer in enumerate(canonical.layers):
        if (tuple(role for role, _ in layer.block_norms) != roles or len(layer.projections) != 7
                or {p.role for p in layer.projections} != {'q','k','v','o','gate','up','down'}):
            raise NotImplementedError('profile requires four norms and seven separate projection roles')
        for slot, norm in layer.block_norms:
            require_unit_offset_rms(norm.native_caller)
            if norm.path in result:
                raise ValueError('four-boundary norm paths must be distinct')
            branch = slot in ('attention_output', 'mlp_output')
            result[norm.path] = dict(layer=index, slot=slot, caller_sha256=norm.native_caller.sha256,
                owner='literal' if branch or index == 0 and slot == 'attention_input' else 'rms',
                adjoint_boundary='consumer' if branch else 'caller')
    norm = canonical.final_norm
    require_unit_offset_rms(norm.native_caller)
    if norm.path in result:
        raise ValueError('final norm must be a distinct consumer')
    result[norm.path] = dict(layer=None, slot='final', owner='tensor_power_rms',
        adjoint_boundary='caller', caller_sha256=norm.native_caller.sha256)
    return result


class DenseTensorPowerFinalRMS(DenseNativeRMSNorm):
    """Actual final RMS, with an owned immutable tensor exponent-one operand."""
    def __init__(self, caller, *args, **kwargs):
        require_unit_offset_rms(caller)
        super().__init__(caller, *args, **kwargs)
        selected = [n for n in caller.backward_nodes if n.operator == 'aten.pow.Tensor_Scalar'
            and len(n.args) == 2 and n.args[0][0] == 'tensor' and n.args[1] == ('literal', 1.0)
            and n.dtype == torch.float32 and not n.kwargs]
        if len(selected) != 1 or -1 in self.frozen:
            raise NotImplementedError('final RMS needs its single recorded F32 power-one edge')
        self.tensor_power_node = selected[0]
        self.raw_adjoint_index = terminal_float_adjoint_index(caller)
        exponent, = self._boundary((torch.ones((1,1,1), dtype=torch.float32, device=self.device),))
        self.frozen[-1] = exponent

    def _replay_device(self, nodes, values):
        if nodes is not self.caller.backward_nodes:
            return super()._replay_device(nodes, values)
        for node in nodes:
            if node is self.tensor_power_node:
                source, exponent = values[node.args[0][1]], self.frozen[-1]
                if source.shape != (1,self.rows,self.width) or source.dtype != torch.float32 or exponent.device != source.device:
                    raise ValueError('final tensor-power edge changed its actual F32/3D geometry')
                values[node.output] = torch.ops.aten.pow.Tensor_Tensor(source, exponent)
            else:
                super()._replay_device((node,), values)

    @torch.no_grad()
    def backward_edges(self, saved, gradient):
        self._check(gradient)
        if (not isinstance(saved, DenseRMSCheckpoint) or saved.caller_sha256 != self.caller.sha256
                or tuple(i for i,_ in saved.bindings) != self.saved_indices
                or any(t.device != self.device or t.dtype not in (torch.float32,torch.bfloat16) for t in saved.tensors)):
            raise ValueError('final RMS requires its unchanged actual forward checkpoint')
        values = {**dict(saved.bindings), **self.frozen, 2: gradient.reshape(1,self.rows,self.width)}
        self._replay_device(self.caller.backward_nodes, values)
        return (values[self.caller.gradient_index].reshape_as(gradient),
                values[self.raw_adjoint_index].reshape_as(gradient))

    def provenance(self):
        return dict(super().provenance(), explicit_final_power_contract='recorded_F32_tensor_power_one_v1',
            tensor_power_output=self.tensor_power_node.output, immutable_tensor_exponent_owned=True)


class DenseFourNormCompiledProfile:
    def __init__(self, canonical, *, sequence_buckets, batch_size=1):
        self.canonical, self.sequence_buckets = canonical, tuple(sequence_buckets)
        if type(batch_size) is not int or batch_size <= 0:
            raise NotImplementedError('four-boundary profile requires actual positive batch geometry')
        self.batch_size = batch_size
        if (not self.sequence_buckets or any(type(s) is not int or s <= 0 or s % 32
                for s in self.sequence_buckets)
                or tuple(sorted(set(self.sequence_buckets))) != self.sequence_buckets):
            raise NotImplementedError('four-boundary profile requires distinct ordered physical tile buckets')
        self.contexts = norm_contexts(canonical)
        self.engine, self.float_top = None, None
        self.physical_memory = None
        self._frozen_position_pool = {}
        self.calls, self.owners = [], []
        self._modules, self._seen_projection, self._seen_norm = {}, set(), set()

    def validate(self, canonical, sequence, *, batch_size=None):
        if (canonical is not self.canonical or sequence not in self.sequence_buckets
                or batch_size is not None and (type(batch_size) is not int or batch_size != self.batch_size)):
            raise ValueError('compiled four-norm profile cannot change canonical state/physical bucket')

    def build_norm(self, norm, *, rows, device, destinations, prefix):
        if type(rows) is not int or rows <= 0 or rows % self.batch_size:
            raise ValueError('four-boundary normalization requires actual B*S rows')
        self.validate(self.canonical, rows // self.batch_size)
        path = self.canonical.final_norm.path if norm.path == 'final' else norm.path
        context = self.contexts[path]
        if context['caller_sha256'] != norm.native_caller.sha256:
            raise ValueError('four-norm profile caller identity changed')
        cls = {'literal': DenseLiteralNorm, 'rms': DenseNativeRMSNorm, 'tensor_power_rms': DenseTensorPowerFinalRMS}[context['owner']]
        options = dict(adjoint_boundary=context['adjoint_boundary']) if cls is DenseLiteralNorm else {}
        owner = cls(norm.native_caller, norm.weight, rows=rows, device=device,
            destinations=destinations, prefix=prefix, **options)
        self.owners.append(dict(path=path, context=context, **owner.provenance()))
        return owner

    def build_row_position(self, **kwargs):
        """Share ONLY explicit immutable sources; keep each layer's DPS owner."""
        from .dense_row_head_position import DenseRowHeadPosition
        self.validate(self.canonical, kwargs['tokens'], batch_size=kwargs.get('batch_size', 1))
        memory=self.physical_memory
        if memory is None or not memory.get('shared_literal_position_sources',False):
            return DenseRowHeadPosition(**kwargs)
        from .dense_softcap_attention_memory import (SHARED_FROZEN_INPUT_CONTRACT,
            PHASED_HEAD_INPUT_CONTRACT,phased_head_gradient_selected)
        from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
        from .execution_planner import HardwareCapabilities
        from .dense_softcap_output_storage import TYPED_OUTPUT_MEMORY_CONTRACTS,require_selected_memory
        typed_output=memory.get('contract') in TYPED_OUTPUT_MEMORY_CONTRACTS
        if typed_output:require_selected_memory(memory,batch_size=self.batch_size,buckets=self.sequence_buckets)
        if (memory.get('contract') not in (SHARED_FROZEN_INPUT_CONTRACT,PHASED_HEAD_INPUT_CONTRACT,*TYPED_OUTPUT_MEMORY_CONTRACTS)
                or memory.get('replay_checkpoint_schedule')!=FORWARD_INPUT_CHECKPOINT_SCHEDULE
                or memory.get('physical_sequence_buckets')!=list(self.sequence_buckets)
                or memory.get('physical_batch_size')!=(self.batch_size if typed_output else 1)
                or any(type(memory.get(key)) is not int for key in ('estimated_device_bytes','budget_bytes'))
                or not memory_contract_valid(memory['estimated_device_bytes'],memory['budget_bytes'],legacy_upper_bound=HardwareCapabilities().dram_bytes)):
            raise ValueError('shared frozen positions require actual unchanged-budget physical admission')
        if memory['contract']==PHASED_HEAD_INPUT_CONTRACT:
            phased_head_gradient_selected(memory)
        self.validate(self.canonical,kwargs['tokens'],batch_size=kwargs.get('batch_size',1))
        key=(str(torch.device(kwargs['device'])),kwargs['heads'],kwargs['tokens'],kwargs['dimension'])
        previous=self._frozen_position_pool.get(key)
        owner=DenseRowHeadPosition(**kwargs,shared_frozen_from=previous)
        if previous is None:self._frozen_position_pool[key]=owner
        return owner

    def bind_engine(self, engine):
        if self.engine is not None or engine.packed.canonical is not self.canonical:
            raise ValueError('four-norm profile requires one actual engine authority')
        if any(getattr(layer, 'four_norm_profile', None) is not self for layer in engine.chain.layers):
            raise ValueError('four-norm profile must own all actual decoder layers')
        self.engine = engine

    def _current(self, layer):
        if self.engine is None or layer.pending is None or layer.pending['generation'] != layer.generation:
            raise RuntimeError('compiled profile needs its actual pending layer generation')
        return self.engine.optimizer_state

    def _compile(self, key, module):
        if key not in self._modules:
            from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input

            if building_symbolic_streamed_graph():
                # A nested torch.compile call materializes a backend-data leaf
                # without a symbolic owner. Trace the same literal module at
                # its existing boundary and declare its immutable operands.
                buffers = {
                    name: stream_initialized_input('four_norm.' + name, value, self.engine.device)
                    for name, value in module.named_buffers()
                }
                if buffers:
                    from torch.func import functional_call

                    def call(*operands):
                        return functional_call(module, buffers, operands)

                    self._modules[key] = call
                else:
                    self._modules[key] = module
            else:
                self._modules[key] = torch.compile(module, backend='tt', options=FRONTEND)
        return self._modules[key]

    @staticmethod
    def _boundary(values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

    def expression_forward(self, expression, source, destinations):
        from .dense_activation_expression import DenseActivationExpressionCheckpoint
        from .dense_softcap_attention import _ScoreSteps
        selected = classify_expression(expression)
        if source.device.type != 'xla' or selected is None:
            raise ValueError('compiled expression profile must own actual represented XLA BF16 unary')
        if source.dtype != torch.bfloat16 or source.ndim != 2 or any(n <= 0 or n % 32 for n in source.shape):
            raise ValueError('compiled unary requires tiled BF16 matrix geometry')
        kind, steps = selected
        source, = self._boundary((source,))
        key = ('unary', expression.sha256, tuple(source.shape), str(source.device))
        fw = self._compile((*key,'forward'), FusedForward() if kind == 'fused_gelu_tanh' else _ScoreSteps(steps))
        value, = self._boundary((fw(source),))
        self.calls.append(dict(kind=kind, phase='forward', shape=list(source.shape), expression_sha256=expression.sha256))
        return value, DenseActivationExpressionCheckpoint(expression.sha256, source, (), destinations)

    def expression_backward(self, expression, checkpoint, gradient):
        from .dense_activation_expression import DenseActivationExpressionCheckpoint
        if (not isinstance(checkpoint, DenseActivationExpressionCheckpoint) or checkpoint.plan_sha256 != expression.sha256
                or gradient.shape != checkpoint.source.shape or gradient.dtype != checkpoint.source.dtype
                or gradient.device != checkpoint.source.device):
            raise ValueError('compiled unary adjoint needs unchanged source/expression checkpoint')
        selected = classify_expression(expression)
        if gradient.device.type != 'xla' or selected is None:
            raise ValueError('compiled unary adjoint has no represented profile')
        kind, _ = selected
        retired_head_gradient=False
        if kind=='actual_output_softcap':
            from .dense_softcap_attention_memory import phased_head_gradient_selected
            if phased_head_gradient_selected(self.physical_memory):
                if (self.physical_memory['physical_sequence_buckets']!=list(self.sequence_buckets)
                        or gradient.shape[0] not in self.sequence_buckets
                        or gradient.shape[1]!=self.canonical.architecture.vocabulary_size):
                    raise ValueError('phased head gradient changed its actual admitted physical geometry')
                # SAME BF16 tensor, no arithmetic/host round trip. Retire CE
                # before compiling/executing the unchanged softcap adjoint;
                # its private workspace must not overlap lazy CE temporaries.
                gradient, = self._boundary((gradient,))
                retired_head_gradient=True
        key = ('unary', expression.sha256, tuple(gradient.shape), str(gradient.device), 'backward')
        if key not in self._modules:
            from .segmented_resident_engine import building_symbolic_streamed_graph

            module = FusedAdjoint(expression) if kind == 'fused_gelu_tanh' else SoftcapAdjoint(expression)
            if kind == 'fused_gelu_tanh' and not building_symbolic_streamed_graph():
                module = module.to(gradient.device)
            self._compile(key, module)
        bw = self._modules[key]
        _, value = self._boundary(bw(checkpoint.source, gradient))
        record=dict(kind=kind, phase='backward', shape=list(gradient.shape), expression_sha256=expression.sha256)
        if retired_head_gradient:
            record['head_gradient_retired_before_compiled_adjoint']=True
        self.calls.append(record)
        return value

    def bind_layer(self, layer):
        from .dense_bf16_split_position_observation import BF16SplitPositionObservation
        if layer.device.type != 'xla' or layer.four_norm_profile is not self:
            raise ValueError('compiled four-norm layer requires its explicit XLA profile')
        require_fused_tanh(layer.gated_activation_observation.expression)
        layer.destinations.compiled_expression_profile = self
        profile = self
        for role, projection in {**layer.projections, **layer.gated_mlp.projections}.items():
            bound = projection.backward
            def backward(owner, gradient, *, accumulated=None, adapter_gradient_first=False,
                         bound=bound, role=role):
                profile._current(layer)
                key = (id(owner), owner.generation)
                if owner.pending is None or owner.pending.generation != owner.generation or key in profile._seen_projection:
                    raise RuntimeError('profile projection needs one unconsumed actual checkpoint')
                result = bound(gradient, accumulated=accumulated, adapter_gradient_first=True)
                profile._seen_projection.add(key)
                profile.calls.append(dict(kind='projection', layer=layer.layer.index, role=role,
                    generation=owner.generation, adapter_gradient_first=True, accumulated=accumulated is not None))
                return result
            projection.backward = MethodType(backward, projection)
        def product(owner, left, right, *, name):
            if left.shape != right.shape or left.dtype != right.dtype or left.dtype != torch.bfloat16 or left.ndim != 2:
                raise ValueError('compiled gated product requires unchanged BF16 matrices')
            left, right = profile._boundary((left, right))
            operation = profile._compile(('product',), LiteralProduct())
            value, = profile._boundary((operation(left, right),))
            profile.calls.append(dict(kind='product', name=name, shape=list(left.shape)))
            return value
        layer.gated_mlp._observed_product = MethodType(product, layer.gated_mlp)
        head = layer.logical_head_attention
        for position in (head.query_position, head.key_position):
            if not isinstance(position.position_contract, BF16SplitPositionObservation):
                raise ValueError('compiled position requires actual BF16 full split helper')
            if position.forward_plan.batch_size != self.batch_size:
                raise ValueError('compiled position changed the profile actual batch geometry')
            from .dense_batched_row_head_position import BatchedLiteralPosition
            literal = LiteralPosition if self.batch_size == 1 else BatchedLiteralPosition
            def forward(owner, projection, *, name, literal=literal):
                rows, = profile._boundary((owner.pack(projection, name=name),))
                operation = profile._compile(('position',id(owner),'forward'), literal(owner.forward_plan))
                value, = profile._boundary((operation(rows, owner.cosine, owner.sine),))
                profile.calls.append(dict(kind='position', phase='forward', heads=owner.forward_plan.heads,
                    tokens=owner.forward_plan.tokens, dimension=owner.forward_plan.dimension))
                return value
            def backward(owner, gradient, *, name, literal=literal):
                if gradient.shape != owner.forward_plan.head_shape or gradient.dtype != torch.bfloat16 or gradient.device != owner.device:
                    raise ValueError('compiled inverse position changed actual head geometry')
                gradient, = profile._boundary((gradient,))
                operation = profile._compile(('position',id(owner),'backward'), literal(owner.forward_plan, adjoint=True))
                value, = profile._boundary((operation(gradient, owner.cosine, owner.sine),))
                profile.calls.append(dict(kind='position', phase='backward', heads=owner.forward_plan.heads,
                    tokens=owner.forward_plan.tokens, dimension=owner.forward_plan.dimension))
                return owner.unpack(value, name='compiled_adjoint.'+name)
            position.forward, position.backward = MethodType(forward, position), MethodType(backward, position)
        def score(owner, q, k):
            from .dense_softcap_attention import _ScoreSteps
            owner.contract.requires_softcap_eager()
            raw = owner._matmul(q, k, role='qk', transpose_b=True)
            operation = profile._compile(('score',id(owner),'forward'), _ScoreSteps(owner.contract.score_steps))
            value, = profile._boundary((operation(raw),))
            profile.calls.append(dict(kind='score', phase='forward', rows=raw.shape[0], columns=raw.shape[1]))
            return value
        def score_gradient(owner, do, v, sm, probability, start, *, head=None, frame=None, query=None, key=None):
            if query is None or key is None or frame is not None:
                raise ValueError('compiled score adjoint needs actual Q/K and no probability dropout')
            owner.contract.requires_softcap_eager()
            dp = owner._matmul(do, v, role='dp', transpose_b=True)
            ds = torch.ops.aten._softmax_backward_data.default(dp.float(), sm, -1, torch.float32).bfloat16()
            ds, = profile._boundary((ds,))
            raw = owner._matmul(query, key, role='qk', transpose_b=True)
            operation = profile._compile(('score',id(owner),'backward'), SoftcapAdjoint(owner.contract.score_expression))
            _, value = profile._boundary(operation(raw, ds))
            profile.calls.append(dict(kind='score', phase='backward', head=head, start=start, rows=raw.shape[0], columns=raw.shape[1]))
            return value
        head.attention._score_logits = MethodType(score, head.attention)
        head.attention._score_gradient = MethodType(score_gradient, head.attention)

    def norm_backward(self, layer, slot, owner, saved, gradient):
        optimizer = self._current(layer)
        raw = self.float_top
        if slot == 'mlp_output' and layer is self.engine.chain.layers[-1]:
            if raw is None or raw[1] is not optimizer or raw[2] != layer.generation:
                raise RuntimeError('last branch requires its actual same-generation raw FP32 final adjoint')
            result, _ = owner.backward_edges(saved, raw[0].reshape_as(gradient))
            self.float_top = None
        else:
            result = owner.backward(saved, gradient)
        if slot in ('attention_output', 'mlp_output'):
            key = (id(owner), layer.generation)
            if key in self._seen_norm or owner.adjoint_boundary != 'consumer':
                raise RuntimeError('branch norm must retire once at its actual matrix consumer')
            self._seen_norm.add(key)
            self.calls.append(dict(kind='branch_norm', layer=layer.layer.index, slot=slot,
                generation=layer.generation, raw_FP32_input=slot=='mlp_output' and layer is self.engine.chain.layers[-1]))
        return result

    def retire_final_norm_adjoint(self, owner, rounded, raw):
        shape = (1, owner.rows, owner.width)
        if rounded.dtype != torch.bfloat16 or raw.dtype != torch.float32 or rounded.shape != raw.shape:
            raise ValueError('final norm requires distinct BF16 residual and raw FP32 derivative')
        rounded, raw = owner._boundary((rounded.reshape(shape), raw.reshape(shape)))
        self.calls.append(dict(kind='final_norm', phase='backward', rows=owner.rows, width=owner.width,
            explicit_3D_dual_edge_retirement=True, exponent_operator='aten.pow.Tensor_Tensor'))
        return rounded.reshape(owner.rows,owner.width), raw.reshape(owner.rows,owner.width)

    def accept_final_norm_adjoint(self, raw):
        if self.engine is None or self.float_top is not None:
            raise RuntimeError('unconsumed final derivative cannot be replaced')
        layer = self.engine.chain.layers[-1]
        lifetime=getattr(self.engine,'forward_checkpoint_lifetime',None)
        optimizer=(self._current(layer) if lifetime is None else lifetime.require_final_head_generation(layer))
        if raw.dtype != torch.float32 or raw.shape != (layer.tokens,layer.descriptor.hidden_size):
            raise ValueError('raw final adjoint changed actual layer geometry')
        self.float_top = (raw, optimizer, layer.generation)

    def metrics_publisher(self, publish, packing_audit):
        """Refresh observed counters, not the construction-time scalar snapshot."""
        if packing_audit.get('dense_four_norm_compiled_profile', {}).get('contract') != CONTRACT:
            raise ValueError('four-norm metrics need the actual bound profile audit')

        def publish_profile_metrics():
            if getattr(self.engine, 'four_norm_profile', None) is not self:
                raise RuntimeError('four-norm metrics cannot follow a replaced engine profile')
            packing_audit['dense_four_norm_compiled_profile'] = self.provenance()
            output=getattr(self.engine,'softcap_output_storage_binding',None)
            if output is not None:
                packing_audit['dense_typed_softcap_output_storage']=output.provenance()
            return publish()

        return publish_profile_metrics

    def provenance(self):
        return dict(contract=CONTRACT, actual_norm_contexts=self.contexts, constructed_owners=self.owners,
            calls=self.calls, physical_sequence_buckets=self.sequence_buckets,
            **(dict(physical_batch_size=self.batch_size,
                normalization_rows_by_sequence={s:self.batch_size*s for s in self.sequence_buckets})
                if self.batch_size != 1 else {}),
            per_engine_instance_strategies_no_class_global_patches=True,
            no_evolving_host_math=True, numerical_accepted=False, lifecycle_accepted=False,
            **(dict(head_gradient_lifetime=dict(contract=self.physical_memory['head_gradient_lifetime_contract'],
                actual_retirement_calls=sum(v.get('head_gradient_retired_before_compiled_adjoint',False) for v in self.calls)))
                if self.physical_memory is not None and self.physical_memory.get('head_gradient_lifetime_contract') is not None else {}),
            **(dict(physical_checkpoint_schedule=self.physical_memory['replay_checkpoint_schedule'],
                physical_memory_contract=self.physical_memory['contract'],
                shared_literal_position_sources=self.physical_memory.get('shared_literal_position_sources',False),
                actual_frozen_position_groups=[dict(device=key[0],heads=key[1],tokens=key[2],dimension=key[3],
                    immutable_shapes=[list(t.shape) for t in owner.tensors])
                    for key,owner in self._frozen_position_pool.items()])
                if self.physical_memory is not None else {}))


def select_four_norm_profile(canonical, *, requested_family, sequence_buckets, device,
                            other_numerical_contract=None, dropout_controller=None, batch_size=1):
    if (requested_family != 'original_tt' or torch.device(device).type != 'xla'
            or other_numerical_contract is not None or dropout_controller is not None
            or canonical.architecture.block_norm_placement != 'pre_post_norm'
            or canonical.architecture.norm_kind != 'rms_norm'):
        return None
    try:
        if batch_size != 1:
            from .dense_batch_geometry import compiled_four_norm_batch_candidate
            from .dense_two_axis_softcap_attention import configured_softcap_memory_policy, CANDIDATE_POLICY
            if (not compiled_four_norm_batch_candidate(canonical, batch_size)
                    or configured_softcap_memory_policy() != CANDIDATE_POLICY):
                return None
        return DenseFourNormCompiledProfile(canonical, sequence_buckets=tuple(sequence_buckets),batch_size=batch_size)
    except NotImplementedError:
        return None
