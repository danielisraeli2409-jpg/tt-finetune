"""Observed BF16 native LayerNorm with actual frozen affine transformations.

Distinct from the accepted staged norm and the FP32 non-affine owner. Frozen
affine preparation replays ONLY the observed prefix on the host once; source,
statistics, input adjoint and evolving tensors stay on their execution device.
The explicit adjoint is ATen's input-only decomposition, not a claim of CPU
vector-kernel byte equivalence. No native_layer_norm_backward runs on XLA.
"""
from dataclasses import dataclass, replace

import torch

from .dense_native_layer_norm import DenseNativeLayerNorm
from .dense_native_layer_norm_caller import DenseNativeLayerNormCaller, _decode, _OPS
from .dense_projection import DenseDestinations


def require_bf16_affine_caller(caller):
    if not isinstance(caller, DenseNativeLayerNormCaller) or not caller.has_weight:
        raise NotImplementedError('native affine norm requires actual frozen affine state')
    node = caller.nodes[caller.norm_node_index]
    if (caller.norm_node_index != len(caller.nodes) - 1
            or node.args[0] != ('tensor', 0) or caller.output_index != node.outputs[0]
            or node.dtypes != (torch.bfloat16,) * 3
            or any(n.operator not in ('aten.add.Tensor', 'aten.mul.Tensor', 'aten.detach.default')
                   or n.dtypes != (torch.bfloat16,) for n in caller.nodes[:-1])):
        raise NotImplementedError('native affine norm needs actual BF16 frozen-affine prefix and direct norm output')
    # The observer has already proven affine independence from input and CPU
    # forward/adjoint replay. Require every prefix tensor to originate in raw
    # frozen affine operands, including disconnected/unconsumed operations.
    affine = {1, 2}
    def valid(v):
        kind, item = v
        return item in affine if kind == 'tensor' else (
            all(valid(x) for x in item) if kind == 'sequence' else True)
    for n in caller.nodes[:-1]:
        if not all(valid(v) for v in n.args) or not all(valid(v) for _, v in n.kwargs):
            raise NotImplementedError('native affine prefix may only consume frozen raw affine state')
        affine.update(n.outputs)
    if not valid(node.args[2]) or not valid(node.args[3]):
        raise NotImplementedError('native affine norm has unowned effective affine state')
    return caller


@torch.no_grad()
def prepare_frozen_affine(caller, weight, bias):
    require_bf16_affine_caller(caller)
    if ((weight is not None) != caller.has_weight or (bias is not None) != caller.has_bias
            or any(v.shape != (caller.hidden_width,) or v.dtype != torch.bfloat16
                   or v.device.type != 'cpu' or v.requires_grad for v in (weight, bias) if v is not None)):
        raise ValueError('native affine preparation needs unchanged frozen raw CPU BF16 operands')
    bindings = {1: weight, 2: bias}
    for node in caller.nodes[:caller.norm_node_index]:
        value = _OPS[node.operator](*( _decode(v, bindings) for v in node.args),
                                     **{k: _decode(v, bindings) for k, v in node.kwargs})
        if value.dtype != node.dtypes[0] or value.requires_grad:
            raise ValueError('frozen affine preparation changed an observed rounding boundary')
        bindings[node.outputs[0]] = value
    node = caller.nodes[caller.norm_node_index]
    return tuple(_decode(v, bindings) for v in node.args[2:4])


def native_affine_epilogue(normalized, weight, bias):
    """Literal Torch-XLA native LayerNorm affine operator spelling."""
    return normalized * weight if bias is None else torch.addcmul(bias, normalized, weight)


@dataclass(frozen=True)
class DenseNativeAffineNormCheckpoint:
    source_bf16: torch.Tensor
    source_fp32: torch.Tensor
    mean_bf16: torch.Tensor
    rstd_bf16: torch.Tensor
    caller_sha256: str

    @property
    def tensors(self):
        return self.source_bf16, self.source_fp32, self.mean_bf16, self.rstd_bf16

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if len(values) != len(self.tensors) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                                                for a, b in zip(self.tensors, values)):
            raise ValueError('native affine norm boundary changed its saved BF16/FP32 contract')
        return replace(self, source_bf16=values[0], source_fp32=values[1],
                       mean_bf16=values[2], rstd_bf16=values[3])


class DenseNativeAffineLayerNorm(DenseNativeLayerNorm):
    """Reuse physical word/destination retirement, NOT the FP32 norm contract."""
    def __init__(self, caller, weight, bias, *, rows, device, destinations, prefix,
                 prepared_frozen_affine=None):
        self.caller = require_bf16_affine_caller(caller)
        self.rows, self.width, self.device = rows, caller.hidden_width, torch.device(device)
        if (type(rows) is not int or rows <= 0 or self.device.type not in ('cpu', 'xla')
                or not isinstance(destinations, DenseDestinations) or destinations.device != self.device
                or not isinstance(prefix, str) or not prefix
                or (self.device.type == 'xla' and (rows % 32 or self.width % 32))):
            raise ValueError('native affine norm needs its explicit physical matrix/destination owner')
        self.destinations, self.prefix = destinations, prefix
        if prepared_frozen_affine is None:
            effective_weight, effective_bias = prepare_frozen_affine(caller, weight, bias)
        else:
            from .dense_raw_frozen_affine import PreparedFrozenAffine
            if not isinstance(prepared_frozen_affine, PreparedFrozenAffine):
                raise ValueError('native affine norm needs typed actual frozen prefix words')
            effective_weight, effective_bias = prepared_frozen_affine.validate(caller, weight, bias)
        self.prepared_frozen_affine = prepared_frozen_affine
        from .segmented_resident_engine import stream_initialized_input

        values = [stream_initialized_input('dense.native_affine.weight', effective_weight, self.device)]
        if effective_bias is not None:
            values.append(stream_initialized_input('dense.native_affine.bias', effective_bias, self.device))
        # Stats and source retain the actual caller's BF16 contract. Identity
        # vectors have ROWS elements and are algorithm operands, not model gamma.
        if self.device.type == 'xla':
            values.extend((
                stream_initialized_input('dense.native_affine.algorithm_scale',
                    torch.ones(rows, dtype=torch.bfloat16), self.device),
                stream_initialized_input('dense.native_affine.algorithm_offset',
                    torch.zeros(rows, dtype=torch.bfloat16), self.device),
            ))
        values = self._boundary(values)
        self.effective_weight = values[0]
        self.effective_bias = values[1] if effective_bias is not None else None
        self.algorithm_scale, self.algorithm_offset = values[-2:] if self.device.type == 'xla' else (None, None)

    @torch.no_grad()
    def _normalization_input(self, source):
        if self.device.type == 'cpu':
            return source
        # Generic row normalization's layout boundary can change an input -0
        # word. Consume an explicitly distinct private working copy, never the
        # saved/canonical BF16 source. Transport is raw NOC data, not arithmetic.
        from tt_finetune.kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
        key = self.prefix + '.normalization_input_bf16'
        copied = build_tt_lang_dense_column_transport(rows=self.rows, source_columns=self.width,
            order=tuple(range(self.width)))(source, self.destinations.buffer(key, tuple(source.shape)))
        keys = [name for name in self.destinations.values if name.startswith(self.prefix + '.')]
        unique = tuple({id(v): v for v in (source, copied, *(self.destinations.values[k] for k in keys))}.values())
        mapping = dict(zip(map(id, unique), self._boundary(unique), strict=True))
        for name in keys:
            self.destinations.values[name] = mapping[id(self.destinations.values[name])]
        return mapping[id(copied)]

    @torch.no_grad()
    def forward(self, source):
        self._check(source)
        source_fp32 = self._widen(source, 'source_fp32')
        if self.device.type == 'cpu':
            output, mean, rstd = torch.ops.aten.native_layer_norm.default(source, [self.width],
                self.effective_weight, self.effective_bias, self.caller.epsilon)
        else:
            normalized, mean, rstd = torch.ops.aten.native_batch_norm.default(
                self._normalization_input(source).reshape(1, self.rows, self.width),
                self.algorithm_scale, self.algorithm_offset,
                None, None, True, 0.0, self.caller.epsilon)
            normalized = normalized.reshape(self.rows, self.width)
            # Literal Torch-XLA native LayerNorm affine lowering. addcmul is
            # NOT interchangeable with a separately rounded BF16 mul + add.
            output = native_affine_epilogue(normalized, self.effective_weight, self.effective_bias)
        if any(v.dtype != torch.bfloat16 or v.device != self.device for v in (output, mean, rstd)):
            raise ValueError('native affine norm lowering changed its actual BF16 boundary')
        saved = DenseNativeAffineNormCheckpoint(source, source_fp32, mean.reshape(self.rows, 1),
                                                rstd.reshape(self.rows, 1), self.caller.sha256)
        return output.reshape(self.rows, self.width), saved

    @torch.no_grad()
    def backward(self, saved, gradient):
        self._check(gradient)
        if (not isinstance(saved, DenseNativeAffineNormCheckpoint) or saved.caller_sha256 != self.caller.sha256
                or saved.source_bf16.shape != gradient.shape or saved.source_fp32.shape != gradient.shape
                or saved.mean_bf16.shape != (self.rows, 1) or saved.rstd_bf16.shape != (self.rows, 1)
                or any(v.device != self.device for v in saved.tensors)
                or saved.source_fp32.dtype != torch.float32
                or any(v.dtype != torch.bfloat16 for v in (saved.source_bf16, saved.mean_bf16, saved.rstd_bf16))):
            raise ValueError('native affine adjoint needs its unchanged mixed-precision checkpoint')
        # Literal ATen decomposition: input/dy/gamma use FP32 opmath; saved
        # statistics keep their ORIGINAL BF16 dtype. In particular rstd/N is
        # rounded in BF16 BEFORE promotion for the final FP32 multiplication.
        xhat = (saved.source_fp32 - saved.mean_bf16) * saved.rstd_bf16
        weighted = self._widen(gradient, 'gradient_fp32') * self.effective_weight.float()
        a = weighted * self.width
        b = torch.sum(weighted, [-1], True)
        c1 = weighted * xhat
        c2 = torch.sum(c1, [-1], True)
        c3 = xhat * c2
        return ((saved.rstd_bf16 / self.width) * (a - b - c3)).bfloat16()

    def boundary_tensors(self):
        return tuple(v for v in (self.effective_weight, self.effective_bias,
                                  self.algorithm_scale, self.algorithm_offset) if v is not None)

    def rebind_leaves(self, mapping):
        for name in ('effective_weight', 'effective_bias', 'algorithm_scale', 'algorithm_offset'):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, mapping[id(value)])

    def provenance(self):
        return dict(contract='actual_bf16_frozen_affine_norm_owned_identity_decomposed_adjoint_v1',
            caller_sha256=self.caller.sha256, caller=self.caller.provenance(),
            physical_shape=[self.rows, self.width], raw_model_affine_retained=True,
            frozen_affine_preparation='observed BF16 prefix, once on host, never evolving arithmetic',
            normalization_input='private raw-word working copy, immutable canonical/saved BF16 input',
            forward_owner='BF16 row normalization owned identity then actual effective BF16 affine',
            backward_owner='ATen input-only opmath FP32 with actual BF16 stats/rstd_division',
            cpu_vector_kernel_byte_equivalence='UNKNOWN_REQUIRES_EVIDENCE',
            native_owner_implemented=True, numerical_accepted=False, lifecycle_accepted=False)
