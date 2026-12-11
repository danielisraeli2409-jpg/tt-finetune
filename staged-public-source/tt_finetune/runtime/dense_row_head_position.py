"""Opt-in original 2D head/RoPE handoff for the nonlinear attention owner.

Existing 4D/default position consumers are untouched. Full aligned BF16 split
heads require an actual typed helper/adjoint observation, never config inference.
Frozen tables only cross the host boundary; all evolving values stay on device.
"""
import torch

from .dense_bf16_split_position_observation import BF16SplitPositionObservation
from .dense_projection import DenseDestinations
from tt_finetune.kernels.tt_lang_dense_head_rows import DenseHeadRowsPlan


class DenseRowHeadPosition:
    def __init__(self, *, heads, tokens, dimension, device, destinations, cosine=None, sine=None,
            position_contract=None, prefix='row_head_position', shared_frozen_from=None, batch_size=1):
        self.forward_plan = DenseHeadRowsPlan(tokens, heads, dimension, True, batch_size)
        self.inverse_plan = DenseHeadRowsPlan(tokens, heads, dimension, False, batch_size)
        self.device = torch.device(device)
        if (self.device.type not in ('cpu', 'xla') or not isinstance(destinations, DenseDestinations)
                or destinations.device != self.device or not isinstance(prefix, str) or not prefix):
            raise ValueError('row head position requires its containing destination/device/prefix authority')
        self.destinations, self.prefix = destinations, prefix
        self.position_contract = position_contract
        self.cosine = self.sine = self.sign = None
        self._frozen_host_tables = None
        self._frozen_source_versions = None
        if cosine is None and sine is None and position_contract is None:
            if shared_frozen_from is not None:
                raise ValueError('frozen position sharing requires actual position tables')
            return  # V/output transport has no inserted identity RoPE math.
        if (not isinstance(position_contract, BF16SplitPositionObservation)
                or position_contract.head_dimension != dimension
                or not isinstance(cosine, torch.Tensor) or not isinstance(sine, torch.Tensor)
                or cosine.device.type != 'cpu' or sine.device != cosine.device
                or cosine.shape != (1, tokens, dimension) or sine.shape != cosine.shape
                or cosine.dtype != torch.bfloat16 or sine.dtype != cosine.dtype
                or cosine.requires_grad or sine.requires_grad
                or not torch.isfinite(cosine).all() or not torch.isfinite(sine).all()):
            raise ValueError('row split position needs actual typed full BF16 helper and frozen exact bucket tables')
        if shared_frozen_from is not None:
            if (not isinstance(shared_frozen_from,DenseRowHeadPosition)
                    or shared_frozen_from.device!=self.device
                    or shared_frozen_from.forward_plan!=self.forward_plan
                    or shared_frozen_from._frozen_host_tables is None
                    or any(a is not b for a,b in zip(shared_frozen_from._frozen_host_tables,(cosine,sine),strict=True))
                    or shared_frozen_from._frozen_source_versions != (cosine._version,sine._version)
                    or any(t.shape!=self.forward_plan.head_shape or t.dtype!=torch.bfloat16
                        or t.device!=self.device for t in shared_frozen_from.tensors)):
                raise ValueError('shared position constants require identical actual source tables/device/geometry')
            self.cosine,self.sine,self.sign=shared_frozen_from.tensors
            self._frozen_host_tables=(cosine,sine)
            self._frozen_source_versions=(cosine._version,sine._version)
            return
        self._frozen_host_tables=(cosine,sine)
        self._frozen_source_versions=(cosine._version,sine._version)
        from .segmented_resident_engine import stream_initialized_input

        self.cosine = stream_initialized_input(
            prefix + '.cosine', cosine[0].repeat(batch_size * heads, 1), self.device)
        self.sine = stream_initialized_input(
            prefix + '.sine', sine[0].repeat(batch_size * heads, 1), self.device)
        sign = torch.cat((torch.full((dimension // 2,), -1., dtype=torch.bfloat16),
            torch.ones(dimension // 2, dtype=torch.bfloat16))).reshape(1, dimension).repeat(
                batch_size * heads * tokens, 1)
        self.sign = stream_initialized_input(prefix + '.sign', sign, self.device)

    def bind_dynamic_tables(self,cosine,sine):
        p=self.forward_plan
        if (type(self)is not DenseRowHeadPosition or self.cosine is None
                or cosine.device!=self.device or sine.device!=self.device
                or cosine.dtype!=torch.bfloat16 or sine.dtype!=cosine.dtype
                or tuple(cosine.shape)!=(p.batch_size,p.tokens,p.dimension)
                or sine.shape!=cosine.shape):
            raise ValueError('Dynamic BF16 row tables need the actual batch/head/position consumer')
        self.cosine=cosine.unsqueeze(1).expand(p.batch_size,p.heads,p.tokens,p.dimension).reshape(p.head_shape)
        self.sine=sine.unsqueeze(1).expand(p.batch_size,p.heads,p.tokens,p.dimension).reshape(p.head_shape)

    @property
    def tensors(self):
        return () if self.cosine is None else (self.cosine, self.sine, self.sign)

    def rebind(self, mapping):
        if self.cosine is not None:
            self.cosine, self.sine, self.sign = (mapping[id(value)] for value in self.tensors)

    def _transport(self, value, plan, name):
        if value.shape != plan.source_shape or value.dtype != torch.bfloat16 or value.device != self.device:
            raise ValueError('row head word transport differs from its physical 2D BF16 geometry')
        if self.device.type == 'cpu':
            if plan.to_heads:
                return value.reshape(plan.batch_size, plan.tokens, plan.heads, plan.dimension).permute(0, 2, 1, 3).reshape(plan.output_shape).clone()
            return value.reshape(plan.batch_size, plan.heads, plan.tokens, plan.dimension).permute(0, 2, 1, 3).reshape(plan.output_shape).clone()
        from tt_finetune.kernels.tt_lang_dense_head_rows import build_tt_lang_dense_head_rows
        operation = build_tt_lang_dense_head_rows(tokens=plan.tokens, heads=plan.heads,
            dimension=plan.dimension, to_heads=plan.to_heads,
            **(dict(batch_size=plan.batch_size) if plan.batch_size != 1 else {}))
        return operation(value, self.destinations.buffer(self.prefix + '.words.' + name, plan.output_shape))

    def pack(self, value, *, name):
        return self._transport(value, self.forward_plan, 'pack.' + name)

    def unpack(self, value, *, name):
        return self._transport(value, self.inverse_plan, 'unpack.' + name)

    def _binary(self, left, right, *, operation, name):
        if (left.shape != self.forward_plan.head_shape or right.shape != left.shape
                or left.dtype != torch.bfloat16 or right.dtype != left.dtype
                or left.device != self.device or right.device != self.device
                or operation not in ('mul', 'add')):
            raise ValueError('row position binary boundary requires its exact two BF16 matrices')
        function = torch.mul if operation == 'mul' else torch.add
        if self.device.type == 'cpu':
            return function(left, right)
        # Reuse the already-owned actual ATen boundary machinery. Bare TTNN
        # BF16 arithmetic has narrower DEST tie behavior (source012); this
        # distinct actual-helper owner widens raw words before EACH operation,
        # then rounds and retires its BF16 result. No legacy RoPE rewrite.
        from .dense_activation_expression import _word_preserving_widen
        from .segmented_resident_engine import _device_data_leaves
        destinations = self.destinations.scoped(self.prefix + '.boundary.' + name)
        wide_left = _word_preserving_widen(left, node_index=0, argument_index=0, destinations=destinations)
        wide_right = _word_preserving_widen(right, node_index=0, argument_index=1, destinations=destinations)
        result, = _device_data_leaves((function(wide_left, wide_right).bfloat16(),), allow_materialized_aliases=True)
        from tt_finetune.kernels.tt_lang_bf16_product_zero_sign import build_bf16_product_zero_sign, build_bf16_add_zero_sign
        owner = build_bf16_product_zero_sign if operation == 'mul' else build_bf16_add_zero_sign
        result = owner(rows=left.shape[0], columns=left.shape[1])(
            left, right, result, destinations.buffer(operation + '.zero_sign', left.shape))
        result, = _device_data_leaves((result,), allow_materialized_aliases=True)
        return result

    def _rotated(self, value, name, *, adjoint=False):
        dimension = self.forward_plan.dimension
        order = tuple(range(dimension // 2, dimension)) + tuple(range(dimension // 2))
        if self.device.type == 'cpu':
            permuted = value[:, order]
        else:
            from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
            operation = build_tt_lang_dense_column_permutation(rows=value.shape[0], columns=dimension, order=order)
            permuted = operation(value, self.destinations.buffer(self.prefix + '.rotate.' + name, value.shape))
        sign = -self.sign if adjoint else self.sign
        return self._binary(permuted, sign, operation='mul', name=name + '.sign')

    @torch.no_grad()
    def forward(self, projection, *, name):
        rows = self.pack(projection, name=name)
        if self.cosine is None:
            return rows
        # Preserve separate BF16 multiplies and final BF16 add. Do not fuse
        # in FP32, normalize signed zero, or move sign across the sine product.
        rotated = self._rotated(rows, 'forward.' + name)
        direct = self._binary(rows, self.cosine, operation='mul', name='forward.' + name + '.cosine')
        sine_term = self._binary(rotated, self.sine, operation='mul', name='forward.' + name + '.sine')
        return self._binary(direct, sine_term, operation='add', name='forward.' + name + '.join')

    @torch.no_grad()
    def backward(self, gradient, *, name):
        if (gradient.shape != self.forward_plan.head_shape or gradient.dtype != torch.bfloat16
                or gradient.device != self.device):
            raise ValueError('row head adjoint differs from its physical 2D BF16 geometry')
        if self.cosine is not None:
            sine_term = self._binary(gradient, self.sine, operation='mul', name='backward.' + name + '.sine')
            cosine_term = self._binary(gradient, self.cosine, operation='mul', name='backward.' + name + '.cosine')
            rotated = self._rotated(sine_term, 'backward.' + name, adjoint=True)
            # Two disjoint SliceBackward paths add zero-expanded branches
            # BEFORE arrival at the direct edge. Never normalize final dX.
            rotated = self._binary(rotated, torch.zeros_like(rotated), operation='add',
                name='backward.' + name + '.slice_join')
            gradient = self._binary(cosine_term, rotated, operation='add', name='backward.' + name + '.join')
        return self.unpack(gradient, name=name)
