"""Distinct literal BF16 TT rectifier DAG, not the default CPU-word contract.

The original compiled backend lowers actual ReLU followed by pow(2) to SDK
BF16 primitives. Its rounded words differ from exact integer-word squaring.
Select from the complete observed forward AND adjoint DAG, never a model or
activation label. No model callable, autograd or host evolving math at runtime.
"""
from dataclasses import dataclass, replace
import hashlib

import torch

from .dense_activation_expression import DenseActivationExpression, _OPERATORS


CONTRACT = 'observed_BF16_TT_rectifier_training_expression_v1'


def represents_compiled_rectifier(expression):
    """Recognize actual operation/arrival trees, including the real derivative."""
    if type(expression) is not DenseActivationExpression:
        return False
    bindings = {0: ('source',), 1: ('gradient',)}
    allowed = {'aten.relu.default', 'aten.pow.Tensor_Scalar', 'aten.mul.Scalar',
               'aten.mul.Tensor', 'aten.threshold_backward.default', 'aten.detach.default'}
    try:
        for node in (*expression.forward_nodes, *expression.backward_nodes):
            if node.dtype != torch.bfloat16 or node.kwargs or node.operator not in allowed or node.index in bindings:
                return False
            args = tuple(bindings[value] if kind == 'tensor' else ('literal', value)
                         for kind, value in node.args)
            if node.operator == 'aten.detach.default':
                if len(args) != 1:
                    return False
                bindings[node.index] = args[0]
            else:
                bindings[node.index] = (node.operator, *args)
        relu = ('aten.relu.default', ('source',))
        forward = ('aten.pow.Tensor_Scalar', relu, ('literal', 2))
        factor = ('aten.mul.Scalar', ('aten.pow.Tensor_Scalar', relu, ('literal', 1.)), ('literal', 2.))
        backward = ('aten.threshold_backward.default',
                    ('aten.mul.Tensor', ('gradient',), factor), relu, ('literal', 0))
        return (bindings[expression.forward_output] == forward
                and bindings[expression.backward_output] == backward)
    except (KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class DenseCompiledRectifierExpression(DenseActivationExpression):
    source_expression_sha256: str = ''

    def provenance(self):
        value = super().provenance()
        value.update(contract=CONTRACT, source_expression_sha256=self.source_expression_sha256,
            native_product_zero_sign_owner=None, native_operand_widen_owner=None,
            forward_owner='literal_BF16_TT_relu_pow_scalar',
            backward_owner='literal_BF16_observed_pow_scale_upstream_threshold_arrivals',
            actual_caller_rank='B1_T_I', default_CPU_word_owner_unchanged=True,
            scope='explicit original-TT unary contract; whole-model strict/lifecycle qualification separate')
        return value

    def _execute(self, nodes, bindings, *, output, keep, destinations=None):
        # Inherited forward/backward validate matrix dtype, device, checkpoint
        # identity and caller lifetime. Preserve B1/T/I primitive geometry here.
        shape = bindings[0].shape
        values = {index:value.reshape(1, *shape) for index,value in bindings.items()}
        def decode(encoded):
            kind, value = encoded
            return values[value] if kind == 'tensor' else value
        for node in nodes:
            args = tuple(decode(value) for value in node.args)
            kwargs = {key:decode(value) for key,value in node.kwargs}
            result = _OPERATORS[node.operator](*args, **kwargs)
            if result.dtype != torch.bfloat16 or result.shape != (1, *shape):
                raise ValueError('compiled rectifier changed its literal BF16 caller geometry')
            values[node.index] = result
        indices = tuple(sorted(set(keep) | {output}))
        results = tuple(values[index].reshape(shape) for index in indices)
        if bindings[0].device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            results = _device_data_leaves(results, allow_materialized_aliases=True)
        retained = dict(zip(indices, results, strict=True))
        return retained[output], retained


def compiled_rectifier_expression(expression):
    if not represents_compiled_rectifier(expression):
        raise ValueError('literal TT rectifier needs its complete observed forward and adjoint contract')
    value = DenseCompiledRectifierExpression(**vars(expression), source_expression_sha256=expression.sha256)
    digest = hashlib.sha256((CONTRACT + ':' + expression.sha256).encode()).hexdigest()
    return replace(value, sha256=digest)
