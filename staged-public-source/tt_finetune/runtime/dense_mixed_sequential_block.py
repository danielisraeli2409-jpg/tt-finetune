"""Manual typed separate-QKV sequential block with phased stochastic owners.

No model-name dispatch, decoder autograd, captured masks or default fallback.
Actual logical head-batch geometry, mixed O rank, erf GELU, finite additive
maximum, shared-QKV widths and residual arrivals remain explicit contracts.
Construction is not whole-model numerical or lifecycle acceptance.
"""
from dataclasses import dataclass, replace
import math
import torch

from .dense_activation import ordinary_activation_forward, ordinary_activation_backward
from .dense_projection import DenseDestinations, DenseProjectionOwner
from .dense_fp32_rank_lora import FP32RankLoRAProjection
from .dense_fp32_base_bf16_rank_lora import FP32BaseBF16RankProjection
from .dense_mixed_sequential_norm import MixedSequentialAffineNorm


@dataclass(frozen=True)
class MixedSequentialContract:
    tokens: int
    heads: int
    dimension: int
    input_dtype: torch.dtype
    qkv_dtype: torch.dtype
    mlp_dtype: torch.dtype
    query_scale: float
    frozen_input: bool = False
    input_residual_order: str = 'residual_then_mean'
    post_residual_order: str = 'norm_then_residual'
    batch_size: int = 1

    def __post_init__(self):
        if (any(type(n) is not int or n <= 0 for n in (self.tokens, self.heads, self.dimension, self.batch_size))
                or self.tokens % 32 or self.dimension % 32
                or self.input_dtype not in (torch.bfloat16, torch.float32)
                or (self.qkv_dtype, self.mlp_dtype) not in ((torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32))
                or self.qkv_dtype == torch.float32 and self.input_dtype != torch.float32
                or isinstance(self.query_scale, bool) or not math.isfinite(self.query_scale) or self.query_scale <= 0
                or type(self.frozen_input) is not bool
                or self.input_residual_order not in ('residual_then_mean', 'norm_then_residual')
                or self.post_residual_order not in ('residual_then_mean', 'norm_then_residual')):
            raise ValueError('mixed sequential contract needs explicit tiled caller dtypes and residual arrival order')


class MixedBF16Projection:
    """Existing BF16 owner, with explicit shared widths and uniform triplet ABI."""
    def __init__(self, projection, *, tokens, device, destinations, boundary,
                 reference_base_width=None, reference_rank_width=None, allow_cpu_diagnostic=False,
                 shared_frozen_from=None):
        device = torch.device(device)
        if (type(allow_cpu_diagnostic) is not bool or device.type not in ('xla', 'cpu')
                or (device.type == 'cpu') != allow_cpu_diagnostic or not callable(boundary)):
            raise ValueError('mixed BF16 projection needs native device; CPU is explicit diagnostic only')
        if shared_frozen_from is not None and not isinstance(shared_frozen_from, MixedBF16Projection):
            raise ValueError('mixed BF16 buckets require the same typed frozen projection owner')
        self.owner = DenseProjectionOwner(projection, tokens=tokens, device=device, destinations=destinations,
            reference_base_width=reference_base_width, reference_rank_width=reference_rank_width,
            **(dict(shared_frozen_from=shared_frozen_from.owner) if shared_frozen_from is not None else {}))
        self.boundary, self.failed = boundary, False

    @property
    def device(self): return self.owner.device
    @property
    def inputs(self): return self.owner.inputs
    @property
    def outputs(self): return self.owner.outputs
    @property
    def pending(self): return self.owner.pending

    def refresh(self, a, b):
        if self.failed:
            raise RuntimeError('mixed BF16 projection has a failed lifetime')
        p = self.owner.projection
        self.owner.refresh({p.a_parameter_name: a, p.b_parameter_name: b})

    @torch.no_grad()
    def forward(self, source, *, save_backward=True):
        if self.failed:
            raise RuntimeError('mixed BF16 projection has a failed lifetime')
        if type(save_backward) is not bool:
            raise ValueError('projection saved lifetime must be explicit Boolean')
        try:
            # The saved rank is a slice of a caller-owned TT-Lang destination.
            # Seal the raw destination with the existing projection boundary,
            # so reusing its cache cannot retrace an earlier update.
            output = self.owner.forward(source, save_backward=save_backward, complete_written_destinations=True)
            if save_backward:
                saved = self.owner.pending
                output, source, rank = self.boundary((output, saved.source, saved.rank_hidden))
                self.owner.pending = replace(saved, source=source, rank_hidden=rank)
            else:
                output, = self.boundary((output,))
            return output
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient, *, accumulated_input=None):
        if self.failed:
            raise RuntimeError('mixed BF16 projection has a failed lifetime')
        try:
            dx, named = self.owner.backward(gradient, accumulated=accumulated_input, adapter_gradient_first=True)
            p = self.owner.projection
            return tuple(self.boundary((dx, named[p.a_parameter_name], named[p.b_parameter_name])))
        except Exception:
            self.failed = True
            raise


def _require_native_stochastic_owners(stochastic, attention):
    from .dense_phased_dropout import PhasedDropoutOwner
    from .dense_two_axis_phased_attention import DensePhasedTwoAxisAttention
    for role, owner in stochastic.items():
        valid = (isinstance(attention, DensePhasedTwoAxisAttention) and owner is attention
            if role == 'probability' and attention is not None else isinstance(owner, PhasedDropoutOwner))
        if not valid:
            raise ValueError('native mixed stochastic execution needs typed device-owned phased consumers')


class MixedSequentialBlock:
    def __init__(self, projections, norms, stochastic, *, contract, mask, floor, destinations,
                 boundary, allow_cpu_diagnostic=False, attention=None):
        if (not isinstance(contract, MixedSequentialContract) or not isinstance(destinations, DenseDestinations)
                or set(projections) != {'q', 'k', 'v', 'o', 'up', 'down'} or set(norms) != {'input', 'post'}
                or set(stochastic) != {'probability', 'attention_residual', 'mlp_residual'}
                or not all(isinstance(n, MixedSequentialAffineNorm) for n in norms.values())
                or not callable(boundary) or type(allow_cpu_diagnostic) is not bool):
            raise ValueError('mixed sequential block needs its explicit typed owners and contract')
        self.device, self.contract = destinations.device, contract
        if (self.device.type not in ('xla', 'cpu') or (self.device.type == 'cpu') != allow_cpu_diagnostic):
            raise ValueError('mixed sequential block has no implicit CPU execution fallback')
        h, t = contract.heads * contract.dimension, contract.tokens
        batch = contract.batch_size
        if attention is None:
            mask_valid = (batch == 1 and isinstance(mask, torch.Tensor) and mask.shape == (1, 1, t, t)
                and mask.dtype == torch.bfloat16 and mask.device == self.device
                and isinstance(floor, torch.Tensor) and floor.numel() == 1
                and floor.dtype == torch.float32 and floor.device == self.device)
        else:
            from .dense_two_axis_phased_attention import DensePhasedTwoAxisAttention
            mask_valid = (isinstance(attention, DensePhasedTwoAxisAttention) and self.device.type == 'xla'
                and attention.device == self.device and mask is None and floor is None
                and (attention.plan.tokens, attention.plan.heads, attention.plan.dimension,
                     attention.plan.qkv_dtype, attention.plan.batch_size)
                    == (t, contract.heads, contract.dimension, contract.qkv_dtype, batch)
                and attention.plan.site == stochastic['probability'].site)
        fp32_callers = contract.qkv_dtype == torch.float32
        correct_types = (all(isinstance(p, FP32BaseBF16RankProjection) for p in projections.values()) if fp32_callers else
            all(isinstance(projections[r], MixedBF16Projection) for r in ('q', 'k', 'v', 'up', 'down'))
            and type(projections['o']) is FP32RankLoRAProjection)
        if (not correct_types
                or any(p.device != self.device for p in projections.values())
                or any((projections[r].inputs, projections[r].outputs) != (h, h) for r in ('q', 'k', 'v', 'o'))
                or projections['up'].inputs != h or projections['down'].outputs != h
                or projections['up'].outputs != projections['down'].inputs
                or not mask_valid
                or any(n.device != self.device or n.tokens != t or n.width != h or n.batch_size != batch
                       for n in norms.values())
                or norms['input'].source_dtype != contract.input_dtype or norms['input'].output_dtype != contract.qkv_dtype
                or norms['post'].source_dtype != torch.float32 or norms['post'].output_dtype != contract.mlp_dtype):
            raise ValueError('mixed block owners differ from actual separate-QKV/mixed-O/ordinary MLP geometry')
        # The original shared-LHS compiler groups the three Q/K/V consumers.
        # Effective widths belong to geometry; do not concatenate stored weights.
        qkv = [projections[r] if fp32_callers else projections[r].owner for r in ('q', 'k', 'v')]
        if any(p.reference_base_width != sum(v.outputs for v in qkv)
                or p.reference_rank_width != sum(v.logical_rank for v in qkv) for p in qkv):
            raise ValueError('mixed QKV projections must retain their actual shared-group effective widths')
        if self.device.type == 'xla':
            _require_native_stochastic_owners(stochastic, attention)
        shapes = {'probability': (batch * contract.heads, t, t),
                  'attention_residual': (batch, t, h), 'mlp_residual': (batch, t, h)}
        for role, s in stochastic.items():
            expected_dtype = torch.float32 if role != 'mlp_residual' else contract.mlp_dtype
            if (s.device != self.device or s.site.shape != shapes[role] or s.site.torch_dtype != expected_dtype
                    or s.site.api != 'native_dropout'):
                raise ValueError('mixed stochastic site differs from actual dtype, API or logical geometry')
        self.projections, self.norms, self.stochastic = projections, norms, stochastic
        self.mask, self.floor, self.destinations, self.boundary = mask, floor, destinations, boundary
        self.attention = attention
        self.tokens, self.heads, self.dimension, self.hidden = t, contract.heads, contract.dimension, h
        self.batch_size, self.rows, self.groups = batch, batch * t, batch * contract.heads
        self.pending, self.failed, self.operation_ids = None, False, set()
        self._save_backward = True

    def _retire(self, *values): return tuple(self.boundary(tuple(values)))

    def _check(self, value, dtype):
        if (value.shape != (self.batch_size, self.tokens, self.hidden)
                or value.dtype != dtype or value.device != self.device):
            raise ValueError('mixed sequential activation/adjoint changed its actual typed geometry')

    @staticmethod
    def _post_residual_adjoint(residual, centered, mean):
        # Actual sequential TT VJP finishes the norm derivative BEFORE the
        # residual arrival. The promoted parallel family's alternative
        # (residual+centered)+mean is not this numerical execution contract.
        return residual + (centered + mean)

    def _typed_post_residual_adjoint(self, residual, centered, mean):
        # The actual later FP32-caller VJP joins before mean, unlike the
        # first BF16-caller VJP. Select the observed numerical contract,
        # never a layer/model-name heuristic or a supposedly equivalent sum.
        if self.contract.post_residual_order == 'norm_then_residual':
            return self._post_residual_adjoint(residual, centered, mean)
        return (residual + centered) + mean

    def _project(self, role, value):
        source = value.reshape(self.rows, -1)
        # Keep the previously qualified default caller unchanged. Inference
        # explicitly opts out of saving, rather than clearing live state later.
        result = (self.projections[role].forward(source) if self._save_backward else
            self.projections[role].forward(source, save_backward=False))
        return result.reshape(self.batch_size, self.tokens, -1)

    def _backward(self, role, value, parameters, *, prior=None):
        dx, da, db = self.projections[role].backward(value.reshape(self.rows, -1),
            accumulated_input=None if prior is None else prior.reshape(self.rows, -1))
        parameters[role] = (da, db)
        return dx.reshape(self.batch_size, self.tokens, -1)

    def _pack_heads(self, value):
        return value.reshape(self.batch_size, self.tokens, self.heads, self.dimension).transpose(1, 2).reshape(
            self.groups, self.tokens, self.dimension)

    def _unpack_heads(self, value):
        return value.reshape(self.batch_size, self.heads, self.tokens, self.dimension).transpose(1, 2).reshape(
            self.batch_size, self.tokens, self.hidden)

    def _matrix(self, lhs, rhs, *, role, transpose_a=False, transpose_b=False):
        dtype = torch.promote_types(lhs.dtype, rhs.dtype)
        lhs, rhs = self._retire(lhs.to(dtype), rhs.to(dtype))
        if self.device.type == 'cpu':
            return (lhs.transpose(-1, -2) if transpose_a else lhs) @ (rhs.transpose(-1, -2) if transpose_b else rhs)
        from tt_finetune.kernels.tt_lang_compiled_head_batch_matmul import build_compiled_head_batch_matmul, head_batch_matmul_shape
        shape = head_batch_matmul_shape(tuple(lhs.shape), tuple(rhs.shape), transpose_a=transpose_a, transpose_b=transpose_b)
        output = self.destinations.buffer('head.' + role, shape, dtype=dtype)
        lhs, rhs, output = self._retire(lhs, rhs, output)
        operation = build_compiled_head_batch_matmul(lhs_shape=tuple(lhs.shape), rhs_shape=tuple(rhs.shape),
            dtype=dtype, transpose_a=transpose_a, transpose_b=transpose_b)
        self.operation_ids.add(operation._tt_lang_operation_entry.operation_id)
        result, = self._retire(operation(lhs, rhs, output))
        return result

    @torch.no_grad()
    def forward(self, source, frame, *, save_backward=True):
        self._check(source, self.contract.input_dtype)
        if self.failed or self.pending is not None:
            raise RuntimeError('mixed block requires a healthy idle saved-state lifetime')
        if type(save_backward) is not bool:
            raise ValueError('mixed block saved-state ownership must be an explicit Boolean')
        self._save_backward = save_backward
        try:
            normalized, n1 = self.norms['input'].forward(source)
            q, k, v = (self._project(role, normalized) for role in ('q', 'k', 'v'))
            q = q * self.contract.query_scale
            q, k, v = map(self._pack_heads, (q, k, v))
            # Preserve all three sibling roots. Q/K-only retirement changes
            # shared-LHS compilation in the original operation contract.
            q, k, v = self._retire(q, k, v)
            if self.attention is None:
                scores = self._matrix(q, k, role='qk', transpose_b=True)
                masked = scores.reshape(1, self.heads, self.tokens, self.tokens) + self.mask
                # The captured TT maximum promotes its BF16 score to the FP32
                # lifted floor. CPU weak-0D promotion is different; make the
                # actual TT operand dtype explicit, not a new score rounding.
                maximum = torch.maximum(masked.float(), self.floor)
                probability = torch.softmax(maximum.reshape(self.heads, self.tokens, self.tokens), dim=-1)
                dropped = self.stochastic['probability'].apply(probability, frame)
                context = self._matrix(dropped, v, role='pv')
            else:
                context = self.attention.forward(q, k, v, frame, save_backward=save_backward)
                self.operation_ids.update(self.attention.owner_ids)
            context = self._unpack_heads(context)
            attention = self._project('o', context)
            attention = self.stochastic['attention_residual'].apply(attention, frame)
            residual, = self._retire(source + attention)
            post, n2 = self.norms['post'].forward(residual)
            up = self._project('up', post)
            activated, activation = ordinary_activation_forward(up, kind='gelu')
            down = self._project('down', activated)
            down = self.stochastic['mlp_residual'].apply(down, frame)
            output, = self._retire(residual + down)
            if save_backward:
                if self.attention is None:
                    self.pending = dict(norm1=n1, norm2=n2, q=q, k=k, v=v, masked=masked,
                        probability=probability, dropped=dropped, activation=activation, frame=frame)
                else:
                    self.pending = dict(norm1=n1, norm2=n2, activation=activation, frame=frame,
                        attention_generation=self.attention.generation)
            return output
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient):
        self._check(gradient, torch.float32)
        if self.failed or self.pending is None:
            raise RuntimeError('mixed block backward needs its healthy exact saved forward')
        saved, parameters = self.pending, {}
        try:
            frame = saved['frame']
            down = self.stochastic['mlp_residual'].apply_backward(gradient.to(self.contract.mlp_dtype), frame)
            activated = self._backward('down', down, parameters)
            up = ordinary_activation_backward(saved['activation'], activated)
            post = self._backward('up', up, parameters)
            centered, mean = self.norms['post'].backward_parts(saved['norm2'], post)
            residual, = self._retire(self._typed_post_residual_adjoint(gradient, centered, mean))
            attention = self.stochastic['attention_residual'].apply_backward(residual, frame)
            out = self._backward('o', attention, parameters)
            head = self._pack_heads(out)
            if self.attention is None:
                dv = self._matrix(saved['dropped'], head, role='dv', transpose_a=True).to(saved['v'].dtype)
                dp = self._matrix(head, saved['v'], role='dp', transpose_b=True)
                dp = self.stochastic['probability'].apply_backward(dp, frame)
                ds = torch.ops.aten._softmax_backward_data.default(dp, saved['probability'], -1, torch.float32)
                ds = ds.reshape(1, self.heads, self.tokens, self.tokens)
                ds = torch.where(saved['masked'] == self.floor, ds / 2, ds)
                ds = ds.masked_fill(saved['masked'] < self.floor, 0).to(self.contract.qkv_dtype)
                ds, = self._retire(ds.reshape(self.heads, self.tokens, self.tokens))
                dk = self._matrix(saved['q'], ds, role='dk', transpose_a=True).transpose(-1, -2)
                dq = self._matrix(ds, saved['k'], role='dq') * self.contract.query_scale
            else:
                dq, dk, dv = self.attention.backward(head, expected_generation=saved['attention_generation'])
                dq = dq * self.contract.query_scale
                self.operation_ids.update(self.attention.owner_ids)
            dq, dk, dv = self._retire(dq, dk, dv)
            gradients = {r: self._unpack_heads(x) for r, x in zip(('q', 'k', 'v'), (dq, dk, dv), strict=True)}
            # Actual separate projection arrivals are consumed in reverse
            # construction order; the existing owner keeps adapter before base.
            normalized = self._backward('v', gradients['v'], parameters)
            normalized = self._backward('k', gradients['k'], parameters, prior=normalized)
            normalized = self._backward('q', gradients['q'], parameters, prior=normalized)
            if self.contract.frozen_input:
                result = None
            else:
                centered, mean = self.norms['input'].backward_parts(saved['norm1'], normalized)
                result = ((residual + centered) + mean if self.contract.input_residual_order == 'residual_then_mean'
                    else residual + (centered + mean))
                result, = self._retire(result.to(self.contract.input_dtype))
            self.pending = None
            return result, parameters
        except Exception:
            self.failed = True
            raise

    def provenance(self):
        precision = ('mixed_sequential_FP32_base_BF16_rank_all_projections_native_v1' if self.contract.qkv_dtype == torch.float32 else
            'mixed_sequential_separate_QKV_FP32_O_erf_GELU_norm_then_residual_native_v2')
        result = dict(contract=precision,
            tokens=self.tokens, heads=self.heads, dimension=self.dimension,
            input_dtype=str(self.contract.input_dtype), output_dtype='torch.float32',
            native_operation_ids=sorted(self.operation_ids), norms={r: n.provenance() for r, n in self.norms.items()},
            frozen_input=self.contract.frozen_input, checkpoint_live=self.pending is not None,
            post_norm_adjoint_arrival=self.contract.post_residual_order,
            input_norm_adjoint_arrival=self.contract.input_residual_order,
            qkv_output_dtype=str(self.contract.qkv_dtype), mlp_output_dtype=str(self.contract.mlp_dtype),
            failed=self.failed, CPU_diagnostic_NOT_native=self.device.type == 'cpu',
            model_accuracy_and_lifecycle_NOT_accepted=True)
        if self.attention is not None:
            result['bounded_attention'] = self.attention.provenance()
        if self.batch_size != 1:
            result['batch_size'] = self.batch_size
        return result
