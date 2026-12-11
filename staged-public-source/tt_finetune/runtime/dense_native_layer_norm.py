"""Distinct observed FP32/non-affine LayerNorm owner (experimental).

Never substitutes staged StableLayerNorm or invents model gamma/beta. XLA's
row-normalization lowering needs privately owned algorithmic identity operands:
implicit scale/offset literals were corrupted across repeated forward calls.
The explicit input adjoint avoids native_layer_norm_backward's CPU fallback.
CPU vector-kernel byte equivalence is NOT qualified by this implementation.
"""
from dataclasses import dataclass, replace

import torch

from .dense_native_layer_norm_caller import DenseNativeLayerNormCaller
from .dense_projection import DenseDestinations


def require_fp32_nonaffine_caller(caller):
    """Admission is the actual typed operator graph, never a class/model name."""
    if not isinstance(caller, DenseNativeLayerNormCaller) or caller.has_weight or caller.has_bias:
        raise NotImplementedError('native norm owner requires actual absent affine operands')
    nodes = caller.nodes
    if (len(nodes) != 3 or caller.norm_node_index != 1 or caller.output_index != nodes[2].outputs[0]
            or nodes[0].operator != 'aten._to_copy.default' or nodes[0].args != (('tensor', 0),)
            or nodes[0].kwargs != (('dtype', ('literal', torch.float32)),)
            or nodes[0].dtypes != (torch.float32,)
            or nodes[1].operator != 'aten.native_layer_norm.default' or nodes[1].kwargs
            or nodes[1].args[:4] != (('tensor', nodes[0].outputs[0]),
                ('sequence', (('literal', caller.hidden_width),)), ('literal', None), ('literal', None))
            or nodes[1].dtypes != (torch.float32,) * 3
            or nodes[2].operator != 'aten._to_copy.default'
            or nodes[2].args != (('tensor', nodes[1].outputs[0]),)
            or nodes[2].kwargs != (('dtype', ('literal', torch.bfloat16)),)
            or nodes[2].dtypes != (torch.bfloat16,)):
        raise NotImplementedError('native norm owner needs actual BF16→FP32 non-affine norm→BF16 caller')
    return caller


def validate_native_norm_state(norm, *, hidden_width):
    from .dense_centered_norm_caller import DenseCenteredNormCaller
    if isinstance(norm.native_caller, DenseCenteredNormCaller):
        if (norm.kind != 'layer_norm' or norm.native_caller.hidden_width != hidden_width
                or norm.epsilon != norm.native_caller.epsilon or norm.weight is None
                or norm.bias is not None or norm.weight.shape != (hidden_width,)):
            raise ValueError('centered norm state differs from its actual typed caller')
        return norm.native_caller
    from .dense_rms_norm_caller import DenseRMSNormCaller
    if isinstance(norm.native_caller, DenseRMSNormCaller):
        if (norm.kind != 'rms_norm' or norm.native_caller.hidden_width != hidden_width
                or norm.epsilon != norm.native_caller.epsilon
                or norm.weight is None or norm.bias is not None or norm.weight.shape != (hidden_width,)):
            raise ValueError('actual RMS norm state differs from its typed caller geometry')
        return norm.native_caller
    if norm.native_caller is not None and norm.weight is not None:
        from .dense_native_affine_layer_norm import require_bf16_affine_caller
        caller = require_bf16_affine_caller(norm.native_caller)
        if (norm.kind != 'layer_norm' or caller.hidden_width != hidden_width
                or norm.epsilon != caller.epsilon or norm.weight.shape != (hidden_width,)
                or caller.has_bias != (norm.bias is not None)):
            raise ValueError('native affine norm state differs from its actual caller')
        return caller
    if (norm.kind != 'layer_norm' or norm.weight is not None or norm.bias is not None
            or norm.native_caller is None):
        raise NotImplementedError('native norm state does not represent this distinct non-affine owner')
    caller = require_fp32_nonaffine_caller(norm.native_caller)
    if caller.hidden_width != hidden_width or norm.epsilon != caller.epsilon:
        raise ValueError('native norm canonical geometry/epsilon differs from its actual caller')
    return caller


def build_native_norm(norm, *, rows, device, destinations, prefix,
                      execution_contract=None, adjoint_boundary='consumer', caller_batch_size=1):
    from .dense_centered_norm_contract import LITERAL_CONTRACT
    from .dense_unscaled_rms_batch import ORIGINAL_PRIMAL_CONTRACT
    if (type(caller_batch_size) is not int or caller_batch_size <= 0
            or caller_batch_size != 1 and execution_contract not in (
                'recorded_caller_checkpoints', 'recorded_compiled_nonaffine',
                LITERAL_CONTRACT, ORIGINAL_PRIMAL_CONTRACT)):
        raise ValueError('caller batch geometry requires the explicit literal norm execution contract')
    validate_native_norm_state(norm, hidden_width=norm.native_caller.hidden_width)
    if execution_contract is not None:
        from .dense_unscaled_rms_batch import ORIGINAL_PRIMAL_CONTRACT
        if execution_contract == ORIGINAL_PRIMAL_CONTRACT:
            from .dense_unscaled_rms_batch import DenseBatchedUnscaledRMSNorm
            if (adjoint_boundary != 'consumer' or rows % caller_batch_size
                    or norm.kind != 'rms_norm' or norm.bias is not None):
                raise ValueError('Original unscaled RMS needs actual B/S/H, frozen gamma and consumer adjoint')
            return DenseBatchedUnscaledRMSNorm(norm.native_caller,norm.weight,rows=rows,
                batch_size=caller_batch_size,sequence_length=rows//caller_batch_size,
                device=device,destinations=destinations,prefix=prefix)
        from .dense_centered_norm_contract import LITERAL_CONTRACT
        if execution_contract == LITERAL_CONTRACT:
            from .dense_centered_norm_caller import DenseCenteredNormCaller
            from .dense_native_centered_norm import DenseNativeCenteredNorm
            if not isinstance(norm.native_caller, DenseCenteredNormCaller) or adjoint_boundary != 'consumer':
                raise ValueError('literal centered contract requires its actual centered caller/consumer boundary')
            return DenseNativeCenteredNorm(norm.native_caller, norm.weight, rows=rows,
                device=device, destinations=destinations, prefix=prefix, execution_contract=execution_contract,
                **(dict(caller_batch_size=caller_batch_size) if caller_batch_size!=1 else {}))
        if execution_contract == 'recorded_compiled_nonaffine':
            from .dense_compiled_nonaffine_norm import DenseCompiledNonAffineNorm
            return DenseCompiledNonAffineNorm(norm.native_caller, rows=rows, device=device,
                destinations=destinations, prefix=prefix, adjoint_boundary=adjoint_boundary,
                caller_batch_size=caller_batch_size)
        from .dense_literal_norm import DenseLiteralNorm
        from .dense_centered_norm_caller import DenseCenteredNormCaller
        from .dense_rms_norm_caller import DenseRMSNormCaller
        if execution_contract != 'recorded_caller_checkpoints':
            raise ValueError('unknown explicit norm execution contract')
        if not isinstance(norm.native_caller, (DenseRMSNormCaller, DenseCenteredNormCaller)):
            raise NotImplementedError('literal checkpoint contract requires actual typed RMS/centered semantics')
        return DenseLiteralNorm(norm.native_caller, norm.weight, rows=rows, device=device,
            destinations=destinations, prefix=prefix, adjoint_boundary=adjoint_boundary,
            caller_batch_size=caller_batch_size)
    if adjoint_boundary != 'consumer':
        raise ValueError('adjoint boundary requires an explicit norm execution contract')
    from .dense_centered_norm_caller import DenseCenteredNormCaller
    if isinstance(norm.native_caller, DenseCenteredNormCaller):
        from .dense_native_centered_norm import DenseNativeCenteredNorm
        return DenseNativeCenteredNorm(norm.native_caller, norm.weight, rows=rows,
            device=device, destinations=destinations, prefix=prefix)
    from .dense_rms_norm_caller import DenseRMSNormCaller
    if isinstance(norm.native_caller, DenseRMSNormCaller):
        from .dense_native_rms_norm import DenseNativeRMSNorm
        return DenseNativeRMSNorm(norm.native_caller, norm.weight, rows=rows,
            device=device, destinations=destinations, prefix=prefix)
    if norm.weight is not None:
        from .dense_native_affine_layer_norm import DenseNativeAffineLayerNorm
        return DenseNativeAffineLayerNorm(norm.native_caller, norm.weight, norm.bias,
            rows=rows, device=device, destinations=destinations, prefix=prefix)
    return DenseNativeLayerNorm(norm.native_caller, rows=rows, device=device,
                               destinations=destinations, prefix=prefix)


@dataclass(frozen=True)
class DenseNativeNormCheckpoint:
    source_fp32: torch.Tensor
    mean_fp32: torch.Tensor
    rstd_fp32: torch.Tensor
    caller_sha256: str

    @property
    def tensors(self):
        return self.source_fp32, self.mean_fp32, self.rstd_fp32

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if len(values) != 3 or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                                  for a, b in zip(self.tensors, values)):
            raise ValueError('native norm boundary changed its saved FP32 contract')
        return replace(self, source_fp32=values[0], mean_fp32=values[1], rstd_fp32=values[2])


class DenseNativeLayerNorm:
    def __init__(self, caller, *, rows, device, destinations, prefix):
        self.caller = require_fp32_nonaffine_caller(caller)
        self.rows, self.width, self.device = rows, caller.hidden_width, torch.device(device)
        if (type(rows) is not int or rows <= 0 or self.device.type not in ('cpu', 'xla')
                or not isinstance(destinations, DenseDestinations) or destinations.device != self.device
                or not isinstance(prefix, str) or not prefix
                or (self.device.type == 'xla' and (rows % 32 or self.width % 32))):
            raise ValueError('native norm needs its explicit physical matrix/destination owner')
        self.destinations, self.prefix = destinations, prefix
        self.algorithm_scale = self.algorithm_offset = None
        if self.device.type == 'xla':
            from .segmented_resident_engine import stream_initialized_input

            self.algorithm_scale, self.algorithm_offset = self._boundary((
                stream_initialized_input(f"{prefix}.algorithm_scale",
                    torch.ones(rows, dtype=torch.float32), self.device),
                stream_initialized_input(f"{prefix}.algorithm_offset",
                    torch.zeros(rows, dtype=torch.float32), self.device),
            ))

    def _boundary(self, values):
        if self.device.type != 'xla':
            return tuple(values)
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

    def _check(self, value):
        if (value.shape != (self.rows, self.width) or value.dtype != torch.bfloat16
                or value.device != self.device):
            raise ValueError('native norm operand differs from its physical BF16 matrix')

    def _widen(self, value, name):
        if self.device.type == 'cpu':
            return value.float()
        from tt_finetune.kernels.tt_lang_bf16_widen import build_bf16_widen
        key = self.prefix + '.' + name
        widened = build_bf16_widen(rows=self.rows, columns=self.width)(value,
            self.destinations.buffer(key, tuple(value.shape), torch.float32))
        # Raw-word NOC output must be materialized before the generic norm /
        # adjoint consumer. Do not retire unrelated projection destinations.
        keys = [key for key in self.destinations.values if key.startswith(self.prefix + '.')]
        unique = tuple({id(v): v for v in (value, widened, *(self.destinations.values[k] for k in keys))}.values())
        leaves = self._boundary(unique)
        mapping = dict(zip(map(id, unique), leaves, strict=True))
        for key in keys:
            self.destinations.values[key] = mapping[id(self.destinations.values[key])]
        return mapping[id(widened)]

    @torch.no_grad()
    def forward(self, source):
        self._check(source)
        fp32 = self._widen(source, 'source_fp32')
        if self.device.type == 'cpu':
            output, mean, rstd = torch.ops.aten.native_layer_norm.default(
                fp32, [self.width], None, None, self.caller.epsilon)
        else:
            # Same Torch-XLA row-normalization axis as native_layer_norm. The
            # FP32 one/zero vectors have ROWS elements (not model hidden gamma),
            # are immutable device data, and NEVER enter packed adapter state.
            output, mean, rstd = torch.ops.aten.native_batch_norm.default(
                fp32.reshape(1, self.rows, self.width), self.algorithm_scale, self.algorithm_offset,
                None, None, True, 0.0, self.caller.epsilon)
        if any(v.dtype != torch.float32 or v.device != self.device for v in (output, mean, rstd)):
            raise ValueError('native norm lowering changed its FP32 boundary')
        saved = DenseNativeNormCheckpoint(fp32, mean.reshape(self.rows, 1), rstd.reshape(self.rows, 1),
                                          self.caller.sha256)
        return output.reshape(self.rows, self.width).bfloat16(), saved

    @torch.no_grad()
    def backward(self, saved, gradient):
        self._check(gradient)
        if (not isinstance(saved, DenseNativeNormCheckpoint) or saved.caller_sha256 != self.caller.sha256
                or saved.source_fp32.shape != gradient.shape
                or any(v.device != self.device or v.dtype != torch.float32 for v in saved.tensors)
                or saved.mean_fp32.shape != (self.rows, 1) or saved.rstd_fp32.shape != (self.rows, 1)):
            raise ValueError('native norm adjoint needs its unchanged saved forward')
        # Literal input-only ATen decomposition. No device autograd through
        # native_batch_norm, no native_layer_norm_backward, no CPU gradients.
        x_hat = (saved.source_fp32 - saved.mean_fp32) * saved.rstd_fp32
        weighted = self._widen(gradient, 'gradient_fp32')
        a = weighted * self.width
        b = torch.sum(weighted, [-1], True)
        c1 = torch.mul(weighted, x_hat)
        c2 = torch.sum(c1, [-1], True)
        c3 = torch.mul(x_hat, c2)
        inner = a - b - c3
        return ((saved.rstd_fp32 / self.width) * inner).bfloat16()

    def boundary_tensors(self):
        return tuple(v for v in (self.algorithm_scale, self.algorithm_offset) if v is not None)

    def rebind_leaves(self, mapping):
        if self.algorithm_scale is not None:
            self.algorithm_scale, self.algorithm_offset = (mapping[id(v)] for v in self.boundary_tensors())

    def provenance(self):
        return dict(contract='actual_fp32_nonaffine_norm_owned_identity_decomposed_adjoint_v1',
            caller_sha256=self.caller.sha256, caller=self.caller.provenance(),
            forward_owner='row_normalization_FP32_owned_internal_identity_operands',
            backward_owner='explicit_input_only_ATen_decomposition_FP32_then_BF16',
            raw_model_affine=[None, None], internal_identity='immutable FP32 rows-scale1/offset0, not model parameters',
            physical_shape=[self.rows, self.width], source_widen='owned_exact_BF16_word_widen',
            cpu_vector_kernel_byte_equivalence='UNKNOWN_REQUIRES_EVIDENCE',
            native_owner_implemented=True, numerical_accepted=False, lifecycle_accepted=False)
