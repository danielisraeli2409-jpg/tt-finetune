"""Observed unary training-expression owner, not activation-name dispatch.

Capture a tiny actual CPU training callable AND its actual adjoint once. Runtime
replay uses only the represented scalar/elementwise ATen DAG, no model forward
or device autograd. Scalars, operation order and dtype boundaries are retained;
a custom derivative must not be replaced by the derivative of a similar curve.
Host byte controls are not native/kernel/layer acceptance. Public admission is
unchanged; this separate experimental owner still needs a native gate.
"""
from dataclasses import dataclass
import hashlib
import json
import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules


_OPERATORS = {str(op): op for op in (
    torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar, torch.ops.aten.add.Tensor, torch.ops.aten.sub.Tensor,
    torch.ops.aten.rsub.Scalar, torch.ops.aten.div.Tensor, torch.ops.aten.pow.Tensor_Scalar,
    torch.ops.aten.neg.default, torch.ops.aten.tanh.default, torch.ops.aten.exp.default,
    torch.ops.aten.erf.default, torch.ops.aten.tanh_backward.default,
    torch.ops.aten.gelu.default, torch.ops.aten.gelu_backward.default,
    torch.ops.aten.relu.default, torch.ops.aten.threshold_backward.default,
    torch.ops.aten.detach.default, torch.ops.aten.clone.default, torch.ops.aten._to_copy.default)}

_BF16_SCALAR_STORAGE = ('aten.add.Tensor', 'aten.sub.Tensor', 'aten.rsub.Scalar')


def _word_preserving_widen(value, *, node_index, argument_index, destinations):
    from tt_finetune.kernels.tt_lang_bf16_widen import build_bf16_widen
    from .segmented_resident_engine import _device_data_leaves
    if destinations is None:
        raise ValueError('native expression widening requires its caller-owned destinations')
    owner = build_bf16_widen(rows=value.shape[0], columns=value.shape[1])
    result = owner(value, destinations.buffer(
        f'activation.node.{node_index}.argument.{argument_index}.fp32_widen', tuple(value.shape), torch.float32))
    return _device_data_leaves((result,), allow_materialized_aliases=True)[0]


def _native_elementwise_args(node, args, *, destinations=None):
    """Keep the actual wrapped-scalar storage boundary before FP32 arithmetic.

    CPU BF16 add/sub stores its scalar operand as BF16 first. BF16 multiply
    uses the FP32 scalar instead. These are distinct actual ATen contracts,
    not interchangeable mathematical constants. Frozen literal preparation
    on host never reads an evolving operand or gradient.
    """
    if node.dtype != torch.bfloat16:
        return args
    if node.operator in _BF16_SCALAR_STORAGE:
        args = tuple(float(torch.tensor(value, dtype=torch.bfloat16))
            if isinstance(value, (int, float)) and not isinstance(value, bool) else value for value in args)
    return tuple((_word_preserving_widen(value, node_index=node.index, argument_index=index,
        destinations=destinations) if value.device.type == 'xla' else value.float())
        if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16 else value
        for index, value in enumerate(args))


@dataclass(frozen=True)
class DenseActivationExpressionNode:
    index: int
    operator: str
    args: tuple
    kwargs: tuple
    dtype: torch.dtype


class _Record(TorchDispatchMode):
    def __init__(self, source, gradient):
        super().__init__()
        self.tags = {id(source): 0, id(gradient): 1}
        self.retained = [source, gradient]
        self.nodes = []
        self.shape = source.shape

    def encode(self, value):
        if isinstance(value, torch.Tensor):
            if id(value) not in self.tags:
                raise ValueError('activation expression consumes unowned tensor state')
            return ('tensor', self.tags[id(value)])
        if isinstance(value, bool) or value is None or isinstance(value, torch.dtype):
            return ('literal', value)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return ('literal', value)
        if isinstance(value, str) and value in ('none', 'tanh'):
            # Literal ATen GELU approximation is part of the actual primitive.
            # Never translate a fused GELU into a staged BF16 expression.
            return ('literal', value)
        raise ValueError('activation expression consumes an unrepresented literal or shape')

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        name = str(op)
        kwargs = kwargs or {}
        if name not in _OPERATORS or op._schema.is_mutable:
            raise ValueError(f'activation expression has an unrepresented operation: {name}')
        if (name == 'aten._to_copy.default' and set(kwargs) - {'dtype'}):
            raise ValueError('activation expression cannot move device or change layout')
        if name in _BF16_SCALAR_STORAGE and kwargs.get('alpha', 1) != 1:
            raise ValueError('activation expression does not yet own a scaled additive operand')
        encoded_args = tuple(self.encode(value) for value in args)
        encoded_kwargs = tuple((key, self.encode(value)) for key, value in kwargs.items())
        result = op(*args, **kwargs)
        if (not isinstance(result, torch.Tensor) or result.shape != self.shape
                or result.dtype not in (torch.bfloat16, torch.float32) or result.device.type != 'cpu'):
            raise ValueError('activation expression must remain unary elementwise BF16/FP32')
        index = len(self.nodes) + 2
        self.nodes.append(DenseActivationExpressionNode(index, name, encoded_args, encoded_kwargs, result.dtype))
        self.tags[id(result)] = index
        self.retained.append(result)
        return result


def _references(node):
    return tuple(value for kind, value in (*node.args, *(value for _key, value in node.kwargs)) if kind == 'tensor')


def _rectifier_word_operands(node, args):
    """Only actual observed BF16 primitives whose native zero words need owning."""
    if node.dtype != torch.bfloat16:
        return None
    if node.operator == 'aten.relu.default':
        return 'relu', args[0], args[0]
    if node.operator == 'aten.threshold_backward.default':
        if len(args) != 3 or args[2] != 0:
            raise ValueError('native rectifier adjoint only represents the observed zero threshold')
        return 'threshold_zero_backward', args[1], args[0]
    if node.operator == 'aten.pow.Tensor_Scalar' and len(args) == 2 and args[1] == 2:
        return 'square', args[0], args[0]
    return None


@dataclass(frozen=True)
class DenseActivationExpressionCheckpoint:
    plan_sha256: str
    source: torch.Tensor
    saved: tuple
    destinations: object | None = None


@dataclass(frozen=True)
class DenseActivationExpression:
    forward_nodes: tuple
    backward_nodes: tuple
    forward_output: int
    backward_output: int
    saved_indices: tuple
    sha256: str

    def provenance(self):
        def describe(node):
            def values(items):
                return [(kind, str(value) if isinstance(value, torch.dtype) else value) for kind, value in items]
            return dict(index=node.index, operator=node.operator, args=values(node.args),
                kwargs={key:values((value,))[0] for key, value in node.kwargs}, dtype=str(node.dtype),
                scalar_storage_dtype='torch.bfloat16' if node.dtype == torch.bfloat16 and node.operator in _BF16_SCALAR_STORAGE else None)
        return dict(contract='actual_unary_training_expression_and_adjoint_v4', sha256=self.sha256,
            forward=[describe(node) for node in self.forward_nodes], backward=[describe(node) for node in self.backward_nodes],
            forward_output=self.forward_output, backward_output=self.backward_output,
            saved_indices=self.saved_indices, native_product_zero_sign_owner='live_bf16_operand_words_v1',
            native_operand_widen_owner='immutable_bf16_to_fp32_live_words_v1',
            native_accepted=False, scope='actual CPU expression and adjoint; native/layer/public qualification pending')

    def _execute(self, nodes, bindings, *, output, keep, destinations=None):
        uses = {}
        for node in nodes:
            for index in _references(node):
                uses[index] = uses.get(index, 0) + 1
        keep = set(keep) | {output}
        def decode(encoded):
            kind, value = encoded
            return bindings[value] if kind == 'tensor' else value
        for node in nodes:
            args = tuple(decode(value) for value in node.args)
            original_args = args
            kwargs = {key:decode(value) for key, value in node.kwargs}
            xla = any(isinstance(value, torch.Tensor) and value.device.type == 'xla' for value in args)
            word_operands = _rectifier_word_operands(node, args) if xla else None
            if word_operands is not None:
                from tt_finetune.kernels.tt_lang_bf16_rectifier import build_bf16_rectifier
                mode, lhs, rhs = word_operands
                owner = build_bf16_rectifier(rows=lhs.shape[0], columns=lhs.shape[1], mode=mode)
                result = owner(lhs, rhs, destinations.buffer(
                    f'activation.{self.sha256}.node.{node.index}.rectifier.{mode}', tuple(lhs.shape)))
            elif xla and node.dtype == torch.bfloat16 and node.operator not in (
                    'aten.detach.default', 'aten.clone.default', 'aten._to_copy.default'):
                # Actual ATen BF16 elementwise operations compute in FP32 and
                # round EACH result. Do not let lazy fusion erase those nodes.
                args = _native_elementwise_args(node, args, destinations=destinations)
                result = _OPERATORS[node.operator](*args, **kwargs)
            elif (xla and node.operator == 'aten._to_copy.default' and node.dtype == torch.float32
                    and args[0].dtype == torch.bfloat16):
                result = _word_preserving_widen(args[0], node_index=node.index,
                    argument_index=0, destinations=destinations)
            else:
                result = _OPERATORS[node.operator](*args, **kwargs)
            if result.dtype != node.dtype:
                result = result.to(node.dtype)
            if xla:
                from .segmented_resident_engine import _device_data_leaves
                result, = _device_data_leaves((result,), allow_materialized_aliases=True)
                if node.operator in ('aten.mul.Tensor', 'aten.mul.Scalar') and node.dtype == torch.bfloat16:
                    from tt_finetune.kernels.tt_lang_bf16_product_zero_sign import build_bf16_product_zero_sign
                    lhs, rhs = original_args
                    tensor_rhs = isinstance(rhs, torch.Tensor)
                    scalar_sign = None if tensor_rhs else int(math.copysign(1., float(rhs)) < 0)
                    owner = build_bf16_product_zero_sign(rows=result.shape[0], columns=result.shape[1],
                        rhs_scalar_sign=scalar_sign)
                    result = owner(lhs, rhs if tensor_rhs else lhs, result,
                        destinations.buffer(f'activation.{self.sha256}.node.{node.index}.product', tuple(result.shape)))
                    result, = _device_data_leaves((result,), allow_materialized_aliases=True)
            bindings[node.index] = result
            for index in _references(node):
                uses[index] -= 1
                if uses[index] == 0 and index not in keep:
                    bindings.pop(index, None)
            if uses.get(node.index, 0) == 0 and node.index not in keep:
                bindings.pop(node.index, None)
        return bindings[output], bindings

    @torch.no_grad()
    def forward(self, source, *, destinations=None):
        if source.dtype != torch.bfloat16 or source.ndim != 2 or not source.numel():
            raise ValueError('observed activation needs its BF16 matrix operand')
        from .dense_projection import DenseDestinations
        if (destinations is not None and (not isinstance(destinations, DenseDestinations) or destinations.device != source.device)
                or source.device.type == 'xla' and (destinations is None or any(size % 32 for size in source.shape))):
            raise ValueError('native activation needs tiled geometry and its caller-owned destination lifetime')
        profile = None if destinations is None else getattr(destinations, 'compiled_expression_profile', None)
        if profile is not None and source.device.type == 'xla':
            return profile.expression_forward(self, source, destinations)
        output, values = self._execute(self.forward_nodes, {0:source}, output=self.forward_output,
            keep=self.saved_indices, destinations=destinations)
        checkpoint = DenseActivationExpressionCheckpoint(self.sha256, source,
            tuple((index, values[index]) for index in self.saved_indices if index != 0), destinations)
        return output, checkpoint

    @torch.no_grad()
    def backward(self, checkpoint, gradient):
        if (not isinstance(checkpoint, DenseActivationExpressionCheckpoint) or checkpoint.plan_sha256 != self.sha256
                or gradient.shape != checkpoint.source.shape or gradient.dtype != checkpoint.source.dtype
                or gradient.device != checkpoint.source.device):
            raise ValueError('activation derivative needs its unchanged expression/operand checkpoint')
        profile = None if checkpoint.destinations is None else getattr(checkpoint.destinations, 'compiled_expression_profile', None)
        if profile is not None and gradient.device.type == 'xla':
            return profile.expression_backward(self, checkpoint, gradient)
        output, _values = self._execute(self.backward_nodes,
            {0:checkpoint.source, 1:gradient, **dict(checkpoint.saved)}, output=self.backward_output, keep=(),
            destinations=checkpoint.destinations)
        return output


def observe_dense_activation_expression(module):
    """Only a pure actual activation callable, not an inferred config name.

    Discovery does not prove a module is geometry-independent for every shape.
    Two differently sized/value-tagged probes must agree before this candidate
    owner is constructed; model caller binding is a separate required gate.
    """
    if not isinstance(module, torch.nn.Module) or list(module.parameters()) or list(module.buffers()):
        raise ValueError('activation observation requires a stateless actual unary module')
    view = _isolated_modules(module)
    view.train()
    plans = []
    for rows, columns in ((2, 32), (3, 64)):
        source = torch.linspace(-4.25, 4.25, rows * columns).reshape(rows, columns).bfloat16().requires_grad_()
        gradient = torch.linspace(1.125, -.875, rows * columns).reshape_as(source).bfloat16()
        record = _Record(source, gradient)
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), record:
            output = view(source)
            if not isinstance(output, torch.Tensor) or output.dtype != source.dtype or output.shape != source.shape:
                raise ValueError('activation returned an unrepresented output')
            forward_end = len(record.nodes)
            forward_output = record.tags[id(output)]
            derivative, = torch.autograd.grad(output, source, gradient)
            backward_output = record.tags.get(id(derivative))
        if not record.nodes or backward_output is None:
            raise ValueError('activation has no represented training adjoint')
        forward_nodes, backward_nodes = tuple(record.nodes[:forward_end]), tuple(record.nodes[forward_end:])
        saved = tuple(sorted({index for node in backward_nodes for index in _references(node)
            if index < forward_end + 2 and index != 1}))
        if backward_output < forward_end + 2 and backward_output not in (0, 1):
            saved = tuple(sorted(set(saved) | {backward_output}))
        plan = DenseActivationExpression(forward_nodes, backward_nodes, forward_output, backward_output, saved, '')
        digest = hashlib.sha256(json.dumps(plan.provenance(), sort_keys=True).encode()).hexdigest()
        from dataclasses import replace
        plans.append(replace(plan, sha256=digest))
    if plans[0] != plans[1]:
        raise ValueError('activation expression depends on unrepresented probe geometry/values')
    return plans[0]
