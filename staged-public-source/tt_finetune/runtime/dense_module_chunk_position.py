"""Real two-input position MODULE: promoted split/chunk, one BF16 retirement.

No model names, generated tables or fake helper. A chunk adjoint concatenates
the disjoint halves: unlike SliceBackward it has NO zero-expanded addition.
Only actual cached FP32 tables and literal CPU forward/input-adjoint observations
establish this component contract. Native/full-model acceptance is separate.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_fp32_split_position import _words
from .dense_input_edges import _isolated_modules
from .dense_promoted_split_position import DensePromotedRowPosition, PromotedSplitPositionContract


def module_chunk_forward(source, cosine, sine):
    wide = source.float()
    first, second = wide.chunk(2, dim=-1)
    return (wide * cosine + torch.cat((-second, first), dim=-1) * sine).bfloat16()


def module_chunk_backward(gradient, cosine, sine):
    wide = gradient.float()
    first, second = (wide * sine).chunk(2, dim=-1)
    return (wide * cosine + torch.cat((second, -first), dim=-1)).bfloat16()


class _ModuleOps(TorchDispatchMode):
    allowed = {'aten.slice.Tensor', 'aten.split.Tensor', 'aten.neg.default', 'aten.cat.default',
               'aten.mul.Tensor', 'aten.add.Tensor', 'aten._to_copy.default', 'aten.alias.default'}

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if str(op) not in self.allowed or op._schema.is_mutable:
            raise ValueError('unrepresented module chunk position operation: ' + str(op))
        result = op(*args, **(kwargs or {}))
        values = result if isinstance(result, (tuple, list)) else (result,)
        if any(not isinstance(value, torch.Tensor) or value.dtype not in (torch.bfloat16, torch.float32)
               for value in values):
            raise ValueError('module chunk position requires BF16/FP32 tensor-only arithmetic')
        self.ops.append((str(op), tuple(str(value.dtype) for value in values)))
        return result


def _sha(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class ModuleChunkPositionContract(PromotedSplitPositionContract):
    query_heads: int
    kv_heads: int
    observed_tokens: int
    context_ceiling: int
    table_attributes: tuple[str, str]
    cosine_sha256: str
    sine_sha256: str

    def __post_init__(self):
        if (any(type(value) is not int or value <= 0 for value in (self.query_heads, self.kv_heads,
                self.head_dimension, self.observed_tokens, self.context_ceiling))
                or self.query_heads % self.kv_heads or self.head_dimension % 32
                or self.observed_tokens > self.context_ceiling or self.table_dtype != torch.float32
                or len(self.table_attributes) != 2 or len(set(self.table_attributes)) != 2
                or any(not isinstance(name, str) or not name for name in self.table_attributes)
                or any(not isinstance(checksum, str) or len(checksum) != 64
                       or any(character not in '0123456789abcdef' for character in checksum)
                       for checksum in (self.helper_sha256, self.cosine_sha256, self.sine_sha256))):
            raise ValueError('module chunk contract needs exact actual cached-table geometry/identity')

    def provenance(self):
        return dict(contract='actual_two_input_module_source_promoted_split_chunk_v1',
            head_dimension=self.head_dimension, module_forward_sha256=self.helper_sha256,
            table_dtype=str(self.table_dtype), operators=self.operators,
            query_heads=self.query_heads, kv_heads=self.kv_heads, observed_tokens=self.observed_tokens,
            context_ceiling=self.context_ceiling, table_attributes=self.table_attributes,
            cosine_sha256=self.cosine_sha256, sine_sha256=self.sine_sha256,
            derivative='FP32_products_disjoint_CHUNK_CONCAT_then_direct_join_ONE_BF16_cast_NO_slice_zero_join',
            cpu_actual_module_and_adjoint_checked=True, native_numerical_accepted=False,
            actual_attention_consumer_observed=False, public_model_accepted=False)


def observe_module_chunk_position(module, *, query_heads, kv_heads, head_dimension, tokens, batch_size=1):
    """Observe actual cached tables and callable at two tiny + physical lengths.

    Module role discovery must be connected to the actual attention invocation
    separately. This does not mutate/cast weights, buffers, tables or originals.
    """
    if (not isinstance(module, nn.Module) or any(True for _ in module.parameters())
            or any(type(value) is not int or value <= 0 for value in
                   (query_heads, kv_heads, head_dimension, tokens, batch_size))
            or query_heads % kv_heads or head_dimension % 32):
        raise ValueError('module chunk position requires parameter-free actual complete tiled Q/K geometry')
    function = inspect.unwrap(getattr(module.forward, '__func__', module.forward))
    signature = inspect.signature(module.forward)
    parameters = tuple(signature.parameters.values())
    if (len(parameters) != 2 or any(parameter.kind not in (parameter.POSITIONAL_ONLY,
            parameter.POSITIONAL_OR_KEYWORD) or parameter.default is not parameter.empty for parameter in parameters)):
        raise ValueError('module chunk position requires its actual two required positional inputs')
    candidates = {name: value for name, value in vars(module).items()
        if isinstance(value, torch.Tensor) and value.ndim == 4
        and tuple(value.shape[:2]) == (1, 1) and value.shape[-1] == head_dimension}
    if (len(candidates) != 2 or any(value.device.type != 'cpu' or value.dtype != torch.float32
            or value.requires_grad or not torch.isfinite(value).all() for value in candidates.values())):
        raise ValueError('module chunk position needs two real readonly cached FP32 CPU tables')
    names = tuple(candidates)
    if candidates[names[0]].shape != candidates[names[1]].shape:
        raise ValueError('module chunk position cached table geometry differs')
    ceiling = candidates[names[0]].shape[2]
    if tokens > ceiling or ceiling < 3:
        raise ValueError('module chunk position cannot extend/extrapolate actual cache geometry')
    original_hashes = {name: _sha(value) for name, value in candidates.items()}
    original_buffers = {name: _sha(value) for name, value in module.named_buffers()}
    selected_order, graphs = None, []
    for rows in tuple(dict.fromkeys((2, 3, tokens))):
        generator = torch.Generator().manual_seed(1389 + rows)
        sources = [torch.randn(batch_size, heads, rows, head_dimension, dtype=torch.bfloat16,
                     generator=generator).requires_grad_() for heads in (query_heads, kv_heads)]
        with torch.no_grad():
            for source in sources:
                source[..., 0] = -0.
        originals = [source.detach().clone() for source in sources]
        trace = _ModuleOps()
        view = _isolated_modules(module)
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), trace:
            actual = view(*sources)
        if (not isinstance(actual, tuple) or len(actual) != 2
                or any(value.shape != source.shape or value.dtype != source.dtype
                       for value, source in zip(actual, sources, strict=True))):
            raise ValueError('module chunk position must return its full unchanged Q/K geometry')
        matching = []
        for order in (names, names[::-1]):
            c, s = (candidates[name][..., :rows, :] for name in order)
            if all(_words(value, module_chunk_forward(source, c, s))
                   for source, value in zip(sources, actual, strict=True)):
                matching.append(order)
        if len(matching) != 1 or selected_order is not None and selected_order != matching[0]:
            raise ValueError('module chunk position lacks unique actual FP32 cached cosine/sine lineage')
        selected_order = matching[0]
        c, s = (candidates[name][..., :rows, :] for name in selected_order)
        with torch.enable_grad():
            for source, value in zip(sources, actual, strict=True):
                gradient = torch.randn(source.shape, dtype=source.dtype, generator=generator)
                gradient[:, :, 0] = -0.
                derivative, = torch.autograd.grad(value, source, gradient)
                if not _words(derivative, module_chunk_backward(gradient, c, s)):
                    raise ValueError('actual module differs from promoted CHUNK adjoint; do not substitute sliced joins')
        if not all(_words(source, before) for source, before in zip(sources, originals, strict=True)):
            raise ValueError('module chunk position changed a source input')
        if any(getattr(view, name) is not candidates[name] or _sha(candidates[name]) != original_hashes[name]
               for name in names):
            raise ValueError('module chunk position regenerated/modified a frozen cache')
        graphs.append(tuple(trace.ops))
    if any(graph != graphs[0] for graph in graphs[1:]):
        raise ValueError('module chunk position graph changes across actual token geometry')
    assert all(_sha(value) == original_buffers[name] for name, value in module.named_buffers())
    cosine, sine = (candidates[name][0, :, :tokens].detach().contiguous() for name in selected_order)
    contract = ModuleChunkPositionContract(head_dimension,
        hashlib.sha256(inspect.getsource(function).encode()).hexdigest(), torch.float32,
        graphs[0], query_heads, kv_heads, tokens, ceiling, selected_order, _sha(cosine), _sha(sine))
    return cosine, sine, contract


class DenseModuleChunkRowPosition(DensePromotedRowPosition):
    """Same promoted forward; distinct chunk inverse, no SliceBackward zero add."""

    def __init__(self, *, contract, **kwargs):
        if (not isinstance(contract, ModuleChunkPositionContract)
                or kwargs.get('tokens') != contract.observed_tokens
                or kwargs.get('heads') not in (contract.query_heads, contract.kv_heads)
                or kwargs.get('dimension') != contract.head_dimension):
            raise ValueError('module chunk owner needs its actual full physical module observation')
        if any(not isinstance(kwargs.get(name), torch.Tensor) or kwargs[name].device.type != 'cpu'
                or _sha(kwargs[name]) != checksum for name, checksum in
                (('cosine', contract.cosine_sha256), ('sine', contract.sine_sha256))):
            raise ValueError('module chunk owner frozen table words differ from the actual observation')
        super().__init__(contract=contract, **kwargs)
        dimension = self.forward_plan.dimension
        from .segmented_resident_engine import stream_initialized_input
        inverse_sign = torch.cat((torch.ones(dimension // 2), -torch.ones(dimension // 2))).reshape(
            1, dimension).repeat(self.forward_plan.batch_size * self.forward_plan.heads * self.forward_plan.tokens, 1)
        self.inverse_sign = stream_initialized_input(f"{self.prefix}.inverse_sign", inverse_sign, self.device)

    @property
    def tensors(self):
        return super().tensors + (self.inverse_sign,)

    def rebind(self, mapping):
        self.cosine, self.sine, self.sign, self.inverse_sign = (mapping[id(value)] for value in self.tensors)

    @torch.no_grad()
    def backward(self, gradient, *, name):
        if (gradient.shape != self.forward_plan.head_shape or gradient.dtype != torch.bfloat16
                or gradient.device != self.device):
            raise ValueError('module chunk adjoint differs from observed physical BF16 head geometry')
        wide = self._wide(gradient, 'chunk.backward.' + name)
        if self.device.type == 'cpu':
            result = module_chunk_backward(gradient, self.cosine, self.sine)
        else:
            from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
            from .segmented_resident_engine import _device_data_leaves
            term = self._fp32_binary(wide, self.sine, operation='mul', name=name + '.sine_gradient')
            half = term.shape[-1] // 2
            order = tuple(range(half, 2 * half)) + tuple(range(half))
            permuted = build_tt_lang_dense_column_permutation(rows=term.shape[0], columns=term.shape[1],
                order=order, dtype=torch.float32)(term,
                    self.destinations.buffer(self.prefix + '.chunk_inverse.' + name, term.shape, torch.float32))
            permuted, = _device_data_leaves((permuted,), allow_materialized_aliases=True)
            rotated = self._fp32_binary(permuted, self.inverse_sign, operation='mul', name=name + '.inverse_sign')
            direct = self._fp32_binary(wide, self.cosine, operation='mul', name=name + '.cosine_gradient')
            joined = self._fp32_binary(direct, rotated, operation='add', name=name + '.source_join')
            result = self._retire_bf16(joined, name=name + '.chunk_source_gradient')
        return self.unpack(result, name=name)
