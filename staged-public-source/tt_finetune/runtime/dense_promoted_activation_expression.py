"""Distinct observed FP32 unary expression/adjoint; no activation-name dispatch.

Reuses the existing literal ATen DAG recorder/replayer, not its BF16 admission
or word owners. Actual operation order, constants and autograd arrivals are
observed on tiny inputs. Runtime has no model callable or device autograd.
Host replay is not compiled-TT/native/model numerical qualification.
"""
from dataclasses import replace
import hashlib
import json
import math

import torch

from .dense_activation_expression import (
    DenseActivationExpression, DenseActivationExpressionCheckpoint, _Record, _references)
from .dense_input_edges import _isolated_modules


class PromotedActivationExpression(DenseActivationExpression):
    def provenance(self):
        value = super().provenance()
        value.update(contract='actual_unary_FP32_training_expression_and_adjoint_v1',
            input_dtype='torch.float32', native_product_zero_sign_owner=None,
            native_operand_widen_owner=None,
            scope='actual stateless FP32 unary DAG and adjoint; TT/native/layer qualification separate')
        return value

    @torch.no_grad()
    def forward(self, source, *, destinations=None):
        if source.dtype != torch.float32 or source.ndim != 2 or not source.numel():
            raise ValueError('promoted activation needs its actual FP32 matrix operand')
        from .dense_projection import DenseDestinations
        if (destinations is not None and (not isinstance(destinations, DenseDestinations) or destinations.device != source.device)
                or source.device.type == 'xla' and (destinations is None or any(size % 32 for size in source.shape))):
            raise ValueError('promoted native activation needs actual tiled geometry and caller-owned destinations')
        output, values = self._execute(self.forward_nodes, {0: source}, output=self.forward_output,
            keep=self.saved_indices, destinations=destinations)
        checkpoint = DenseActivationExpressionCheckpoint(self.sha256, source,
            tuple((index, values[index]) for index in self.saved_indices if index != 0), destinations)
        return output, checkpoint


def observe_promoted_activation_expression(module):
    if not isinstance(module, torch.nn.Module) or list(module.parameters()) or list(module.buffers()):
        raise ValueError('promoted activation observation needs a stateless actual unary module')
    view = _isolated_modules(module)
    view.train()
    plans = []
    # Include a 3D caller probe: do not infer the model's 3D activation from
    # two matrix-only probes that would miss an ndim-dependent implementation.
    for shape in ((2, 32), (3, 64), (1, 2, 32)):
        count = math.prod(shape)
        source = torch.linspace(-4.25, 4.25, count).reshape(shape).requires_grad_()
        gradient = torch.linspace(1.125, -.875, count).reshape_as(source)
        record = _Record(source, gradient)
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), record:
            output = view(source)
            if not isinstance(output, torch.Tensor) or output.shape != source.shape or output.dtype != torch.float32:
                raise ValueError('promoted activation changed its FP32 unary geometry')
            forward_end, forward_output = len(record.nodes), record.tags.get(id(output))
            if any(node.dtype != torch.float32 for node in record.nodes):
                raise ValueError('promoted activation contains an unrepresented non-FP32 boundary')
            derivative, = torch.autograd.grad(output, source, gradient)
            backward_output = record.tags.get(id(derivative))
        if not record.nodes or forward_output is None or backward_output is None:
            raise ValueError('promoted activation has no represented FP32 training adjoint')
        if any(node.dtype != torch.float32 for node in record.nodes):
            raise ValueError('promoted activation contains an unrepresented non-FP32 boundary')
        forward, backward = tuple(record.nodes[:forward_end]), tuple(record.nodes[forward_end:])
        saved = tuple(sorted({index for node in backward for index in _references(node)
            if index < forward_end + 2 and index != 1}))
        if backward_output < forward_end + 2 and backward_output not in (0, 1):
            saved = tuple(sorted(set(saved) | {backward_output}))
        plan = PromotedActivationExpression(forward, backward, forward_output, backward_output, saved, '')
        digest = hashlib.sha256(json.dumps(plan.provenance(), sort_keys=True).encode()).hexdigest()
        plans.append(replace(plan, sha256=digest))
    if any(plan != plans[0] for plan in plans[1:]):
        raise ValueError('promoted activation depends on unrepresented probe geometry/values')
    from .promoted_activation_storage import bind_selected_activation_storage
    return bind_selected_activation_storage(plans[0])
