"""Indexed split-half RoPE that promotes SOURCE before both products.

Distinct from BF16-source/FP32-table and full-BF16 helpers: the actual adjoint
joins all FP32 rotated/direct branches BEFORE one BF16 source-gradient cast.
Actual per-layer tables are retained in their original dtype, never regenerated.
CPU helper/adjoint observation is not native numerical acceptance.
"""
from dataclasses import dataclass
import hashlib
import inspect
from types import FunctionType, MethodType

import torch
from torch.nn import functional as F

from .dense_bf16_split_position_observation import actual_split_helper
from .dense_fp32_split_position import _PositionOps, _words
from .dense_row_head_position import DenseRowHeadPosition


def promoted_split_forward(source, cosine, sine):
    source = source.float()
    half = source.shape[-1] // 2
    rotated = torch.cat((-source[..., half:], source[..., :half]), -1)
    return (source * cosine + rotated * sine).bfloat16()


def promoted_split_backward(gradient, cosine, sine):
    wide = gradient.float()
    half = wide.shape[-1] // 2
    term = wide * sine
    rotated = F.pad(term[..., half:], (0, half)) + F.pad(-term[..., :half], (half, 0))
    return (wide * cosine + rotated).bfloat16()


class _IndexedOps(_PositionOps):
    allowed = _PositionOps.allowed | {'aten.index.Tensor'}


@dataclass(frozen=True)
class PromotedSplitPositionContract:
    head_dimension: int
    helper_sha256: str
    table_dtype: torch.dtype
    operators: tuple

    def provenance(self):
        return dict(contract='actual_indexed_split_source_promoted_before_products_v1',
            head_dimension=self.head_dimension, helper_sha256=self.helper_sha256,
            table_dtype=str(self.table_dtype), operators=self.operators,
            derivative='FP32_products_rotated_slice_join_direct_join_then_ONE_BF16_cast',
            cpu_actual_helper_and_adjoint_checked=True, native_numerical_accepted=False)


def observe_promoted_split_position(attention, *, head_dimension, rotary_dimension, table_dtype):
    if (type(head_dimension) is not int or head_dimension <= 0 or head_dimension % 32
            or rotary_dimension != head_dimension or table_dtype not in (torch.bfloat16, torch.float32)):
        raise NotImplementedError('promoted split position requires full tiled heads and actual BF16/FP32 tables')
    helper = actual_split_helper(attention)
    if 'position_ids' not in inspect.signature(helper).parameters:
        raise ValueError('promoted indexed helper needs its actual position-id interface')
    records = []
    for rows in (2, 3):
        generator = torch.Generator().manual_seed(1217 + rows)
        q = torch.randn(1, 2, rows, head_dimension, dtype=torch.bfloat16, generator=generator).requires_grad_()
        k = torch.randn(1, 1, rows, head_dimension, dtype=torch.bfloat16, generator=generator).requires_grad_()
        with torch.no_grad():
            q[..., 0] = -0.
            k[..., 0] = -0.
        cosine = torch.randn(rows + 1, head_dimension, dtype=table_dtype, generator=generator)
        sine = torch.randn(cosine.shape, dtype=table_dtype, generator=generator)
        cosine[1], sine[1] = 1., 0.
        positions = torch.arange(1, rows + 1).reshape(1, rows)
        originals = [value.detach().clone() for value in (q, k, cosine, sine, positions)]
        trace = _IndexedOps()
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), trace:
            outputs = helper(q, k, cosine, sine, positions)
        c, s = cosine[positions].unsqueeze(1), sine[positions].unsqueeze(1)
        if not isinstance(outputs, tuple) or len(outputs) != 2:
            raise ValueError('promoted position must return its actual Q/K pair')
        for source, output in zip((q, k), outputs, strict=True):
            if not _words(output, promoted_split_forward(source, c, s)):
                raise ValueError('actual indexed helper differs from source-promoted FP32 forward')
            gradient = torch.randn(source.shape, dtype=source.dtype, generator=generator)
            gradient[:, :, 0] = -0.
            with torch.enable_grad():
                derivative, = torch.autograd.grad(output, source, gradient)
            if not _words(derivative, promoted_split_backward(gradient, c, s)):
                raise ValueError('actual indexed helper differs from FP32-before-single-cast adjoint')
        if not all(_words(a, b) for a, b in zip((q, k, cosine, sine, positions), originals, strict=True)):
            raise ValueError('promoted position modified an input/frozen table')
        records.append(tuple(trace.ops))
    if records[0] != records[1]:
        raise ValueError('promoted helper graph changes with token geometry')
    return PromotedSplitPositionContract(head_dimension,
        hashlib.sha256(inspect.getsource(helper).encode()).hexdigest(), table_dtype, records[0])


def observe_indexed_layer_tables(model, mapping, *, tokens, hidden_features, head_dimension):
    """Capture the REAL per-layer producer→indexed-helper consumer lineage.

    No shared-provider guess. All weights/buffers/hooks/flags are isolated;
    tiny projection stubs run the real attention with actual S positions. Only
    frozen cosine/sine tables cross to the host; no evolved data is involved.
    """
    from .dense_input_edges import _isolated_modules
    from .dense_attention_return_observation import _Readonly, _ShapeProjection
    attention = model.get_submodule(mapping.attention_path)
    function = inspect.unwrap(getattr(attention.forward, '__func__', attention.forward))
    helper = actual_split_helper(attention)
    if 'position_ids' not in inspect.signature(helper).parameters:
        raise ValueError('per-layer indexed tables require their actual helper position interface')
    view = _isolated_modules(attention)
    producers, calls = [], []

    def produced(module, args, output):
        if (isinstance(output, tuple) and len(output) == 2 and all(isinstance(v, torch.Tensor) for v in output)
                and output[0].ndim == 2 and output[0].shape[-1] == head_dimension):
            producers.append((module, output))

    for path, module in view.named_modules():
        if path:
            module.register_forward_hook(produced)
    for projection in mapping.projections:
        if projection.role not in ('q', 'k', 'v', 'o'):
            continue
        relative = projection.path.removeprefix(mapping.attention_path + '.')
        parent, _, leaf = relative.rpartition('.')
        (view.get_submodule(parent) if parent else view)._modules[leaf] = _ShapeProjection(projection.output_features)

    def consumer(q, k, cosine, sine, position_ids, *args, **kwargs):
        if (calls or args or kwargs or cosine.ndim != 2 or cosine.shape != sine.shape
                or cosine.shape[-1] != head_dimension or cosine.dtype != sine.dtype
                or cosine.dtype not in (torch.bfloat16, torch.float32)
                or position_ids.dtype != torch.long or position_ids.shape != (1, tokens)
                or not torch.equal(position_ids, torch.arange(tokens).reshape(1, tokens))):
            raise ValueError('indexed position needs one actual full per-layer producer and absolute B1 bucket positions')
        matches = [(module, values) for module, values in producers
                   if values[0] is cosine and values[1] is sine]
        if len(matches) != 1:
            raise ValueError('actual indexed helper tables do not have one observed module producer')
        actual = helper(q, k, cosine, sine, position_ids)
        c, s = cosine[position_ids].unsqueeze(1), sine[position_ids].unsqueeze(1)
        if (not isinstance(actual, tuple) or len(actual) != 2 or
                any(not _words(output, promoted_split_forward(source, c, s))
                    for source, output in zip((q, k), actual, strict=True))):
            raise ValueError('actual per-layer helper consumer differs from source-promoted full split position')
        producer = inspect.unwrap(getattr(matches[0][0].forward, '__func__', matches[0][0].forward))
        calls.append((cosine[position_ids].detach().cpu().contiguous(), sine[position_ids].detach().cpu().contiguous(),
                      hashlib.sha256(inspect.getsource(producer).encode()).hexdigest()))
        return actual

    globals_ = dict(function.__globals__, apply_rotary_pos_emb=consumer)
    isolated = FunctionType(function.__code__, globals_, function.__name__, function.__defaults__, function.__closure__)
    isolated.__kwdefaults__ = function.__kwdefaults__
    view.forward = MethodType(isolated, view)
    values = dict(hidden_states=torch.zeros(1, tokens, hidden_features, dtype=torch.bfloat16),
        position_ids=torch.arange(tokens).reshape(1, tokens), attention_mask=None, use_cache=False,
        output_attentions=False, past_key_value=None, past_key_values=None, cache_position=torch.arange(tokens))
    signature = inspect.signature(view.forward)
    if any(name not in values and p.default is inspect.Parameter.empty
           and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL) for name, p in signature.parameters.items()):
        raise ValueError('indexed table consumer has unrepresented required attention inputs')
    with torch.random.fork_rng(devices=[]), torch.no_grad(), _Readonly(view):
        view(**{name: values[name] for name in signature.parameters if name in values})
    if len(calls) != 1:
        raise ValueError('actual attention did not consume its per-layer indexed producer tables')
    cosine, sine, producer_sha256 = calls[0]
    contract = observe_promoted_split_position(attention, head_dimension=head_dimension,
        rotary_dimension=head_dimension, table_dtype=cosine.dtype)
    return cosine, sine, contract, producer_sha256


class DensePromotedRowPosition(DenseRowHeadPosition):
    def __init__(self, *, heads, tokens, dimension, device, destinations, cosine, sine, contract, prefix,
                 batch_size=1):
        super().__init__(heads=heads, tokens=tokens, dimension=dimension, device=device,
                         destinations=destinations, prefix=prefix, batch_size=batch_size)
        if (not isinstance(contract, PromotedSplitPositionContract) or contract.head_dimension != dimension
                or cosine.shape != (1, tokens, dimension) or sine.shape != cosine.shape
                or cosine.dtype != contract.table_dtype or sine.dtype != cosine.dtype
                or cosine.device.type != 'cpu' or sine.device != cosine.device
                or cosine.requires_grad or sine.requires_grad
                or not torch.isfinite(cosine).all() or not torch.isfinite(sine).all()):
            raise ValueError('promoted row position needs actual typed helper and exact frozen per-layer bucket tables')
        self.contract = contract
        from .segmented_resident_engine import stream_initialized_input
        self.cosine = stream_initialized_input(f"{prefix}.cosine",
            cosine[0].repeat(batch_size * heads, 1).float(), self.device)
        self.sine = stream_initialized_input(f"{prefix}.sine",
            sine[0].repeat(batch_size * heads, 1).float(), self.device)
        sign = torch.cat((-torch.ones(dimension // 2), torch.ones(dimension // 2))).reshape(
            1, dimension).repeat(batch_size * heads * tokens, 1)
        self.sign = stream_initialized_input(f"{prefix}.sign", sign, self.device)

    def _wide(self, source, name):
        if self.device.type == 'cpu':
            return source.float()
        from .dense_activation_expression import _word_preserving_widen
        return _word_preserving_widen(source, node_index=0, argument_index=0,
            destinations=self.destinations.scoped(self.prefix + '.widen.' + name))

    def _swap_bf16(self, source, name):
        dimension = self.forward_plan.dimension
        order = tuple(range(dimension // 2, dimension)) + tuple(range(dimension // 2))
        if self.device.type == 'cpu':
            return source[:, order]
        from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
        from .segmented_resident_engine import _device_data_leaves
        value = build_tt_lang_dense_column_permutation(rows=source.shape[0], columns=dimension, order=order)(
            source, self.destinations.buffer(self.prefix + '.swap.' + name, source.shape))
        return _device_data_leaves((value,), allow_materialized_aliases=True)[0]

    @torch.no_grad()
    def forward(self, projection, *, name):
        rows = self.pack(projection, name=name)
        direct = self._wide(rows, 'forward.' + name)
        rotated = self._fp32_binary(self._wide(self._swap_bf16(rows, 'forward.' + name), 'rotate.' + name),
            self.sign, operation='mul', name=name+'.rotate_sign')
        cosine_term = self._fp32_binary(direct, self.cosine, operation='mul', name=name+'.cosine')
        sine_term = self._fp32_binary(rotated, self.sine, operation='mul', name=name+'.sine')
        joined = self._fp32_binary(cosine_term, sine_term, operation='add', name=name+'.join')
        return self._retire_bf16(joined, name=name)

    def _retire_bf16(self, source, *, name):
        if self.device.type == 'cpu':
            return source.bfloat16()
        from .segmented_resident_engine import _device_data_leaves
        from tt_finetune.kernels.tt_lang_fp32_bf16_zero_sign import build_fp32_bf16_zero_sign
        computed, = _device_data_leaves((source.bfloat16(),), allow_materialized_aliases=True)
        result = build_fp32_bf16_zero_sign(rows=source.shape[0], columns=source.shape[1])(
            source, computed, self.destinations.buffer(self.prefix+'.bf16_retire.'+name, source.shape))
        return _device_data_leaves((result,), allow_materialized_aliases=True)[0]

    def _fp32_binary(self, left, right, *, operation, name):
        function = torch.mul if operation == 'mul' else torch.add
        if self.device.type == 'cpu':
            return function(left, right)
        from .segmented_resident_engine import _device_data_leaves
        from tt_finetune.kernels.tt_lang_fp32_binary_zero_sign import build_fp32_binary_zero_sign
        computed, = _device_data_leaves((function(left, right),), allow_materialized_aliases=True)
        # No intermediate BF16 casts: only raw FP32 zero sign is restored from
        # live original FP32 operands; every nonzero/NaN/Inf word stays intact.
        result = build_fp32_binary_zero_sign(rows=left.shape[0], columns=left.shape[1], operation=operation)(
            left, right, computed, self.destinations.buffer(self.prefix+'.fp32_zero.'+name, left.shape, torch.float32))
        return _device_data_leaves((result,), allow_materialized_aliases=True)[0]

    @torch.no_grad()
    def backward(self, gradient, *, name):
        if (gradient.shape != self.forward_plan.head_shape or gradient.dtype != torch.bfloat16
                or gradient.device != self.device):
            raise ValueError('promoted row position adjoint differs from saved BF16 geometry')
        wide = self._wide(gradient, 'backward.' + name)
        # Both disjoint slice paths and their zero-expanded join are FP32.
        # Never cast each product/rotated term to BF16 as the legacy owner does.
        term = wide * self.sine
        half = term.shape[-1] // 2
        rotated = F.pad(term[:, half:], (0, half)) + F.pad(-term[:, :half], (half, 0))
        result = (wide * self.cosine + rotated).bfloat16()
        if self.device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            result, = _device_data_leaves((result,), allow_materialized_aliases=True)
        return self.unpack(result, name=name)
