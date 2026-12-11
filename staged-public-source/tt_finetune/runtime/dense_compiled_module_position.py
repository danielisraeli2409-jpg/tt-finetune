"""Explicit compiled-TT profile for observed two-input full chunk modules.

Keep constructor-cache observations separate from the active compiler-constant
producer. Only frozen constants use scalar libm; evolving values stay on device.
No checkpoint names, captured reference operands, or training acceptance here.
"""
from dataclasses import dataclass, replace
import hashlib
import inspect

import torch

from .dense_compiled_rotary import scalar_compiled_rotary_tables
from .dense_input_edges import _isolated_modules
from .dense_module_chunk_position import (
    DenseModuleChunkRowPosition, ModuleChunkPositionContract, _sha,
    module_chunk_forward, observe_module_chunk_position)


@dataclass(frozen=True)
class CompiledModuleChunkPositionContract(ModuleChunkPositionContract):
    constructor_observation: ModuleChunkPositionContract
    frequency_buffer: str
    frequency_sha256: str
    cache_miss_observation: ModuleChunkPositionContract

    def __post_init__(self):
        super().__post_init__()
        if (type(self.constructor_observation) is not ModuleChunkPositionContract
                or type(self.cache_miss_observation) is not ModuleChunkPositionContract
                or not self.frequency_buffer or len(self.frequency_sha256) != 64
                or any(c not in '0123456789abcdef' for c in self.frequency_sha256)
                or replace(self.base_contract(), cosine_sha256=self.constructor_observation.cosine_sha256,
                    sine_sha256=self.constructor_observation.sine_sha256)
                    != self.constructor_observation):
            raise ValueError('compiled module profile lost its actual constructor/geometry lineage')

    def base_contract(self):
        return ModuleChunkPositionContract(**{name: getattr(self, name)
            for name in ModuleChunkPositionContract.__dataclass_fields__})

    def provenance(self):
        value = super().provenance()
        value.update(contract='compiled_tt_scalar_cache_literal_module_chunk_v1',
            constructor_cache_observation=self.constructor_observation.provenance(),
            actual_cache_miss_observation=self.cache_miss_observation.provenance(),
            loaded_frequency_buffer=self.frequency_buffer,
            loaded_BF16_frequency_sha256=self.frequency_sha256,
            frozen_producer='loaded_BF16_frequency -> F32_outer_phase -> separate_scalar_libm_cosf_sinf',
            frozen_producer_sha256=hashlib.sha256(inspect.getsource(scalar_compiled_rotary_tables).encode()).hexdigest(),
            norm_execution_contract='recorded_caller_checkpoints',
            native_numerical_accepted=False, lifecycle_accepted=False)
        return value


@torch.no_grad()
def compiled_module_chunk_tables(module, constructor):
    """Validate actual cache-miss phase grammar without modifying the source.

    No guessed frequency/theta: use the one actual BF16 frequency buffer, prove
    the fresh module's complete vectorized tables and literal consumer, then
    apply the separately established compiled constant-evaluation contract.
    """
    if type(constructor) is not ModuleChunkPositionContract:
        raise ValueError('compiled module cache needs its actual constructor observation')
    dimension, ceiling = constructor.head_dimension, constructor.context_ceiling
    buffers = dict(module.named_buffers())
    candidates = [(name, value) for name, value in buffers.items()
        if value.device.type == 'cpu' and value.dtype == torch.bfloat16
        and value.shape == (dimension // 2,) and not value.requires_grad
        and torch.isfinite(value).all()]
    if len(candidates) != 1 or any(True for _ in module.parameters()):
        raise NotImplementedError('compiled module cache requires one actual frozen BF16 frequency buffer')
    name, inverse = candidates[0]
    before = {key: _sha(value) for key, value in buffers.items()}
    original = {key: getattr(module, key) for key in constructor.table_attributes}
    view = _isolated_modules(module)
    for key in constructor.table_attributes:
        setattr(view, key, None)  # Private cache miss, never mutate the real module.
    q = torch.zeros(1, constructor.query_heads, 3, dimension, dtype=torch.bfloat16)
    k = torch.zeros(1, constructor.kv_heads, 3, dimension, dtype=torch.bfloat16)
    with torch.random.fork_rng(devices=[]):
        view(q, k)
    phase = torch.arange(ceiling, dtype=torch.float32)[:, None] * inverse.float()[None, :]
    phase = torch.cat((phase, phase), dim=-1).reshape(1, 1, ceiling, dimension)
    for key, expected in zip(constructor.table_attributes, (phase.cos(), phase.sin()), strict=True):
        actual = getattr(view, key)
        if (actual.dtype != torch.float32 or actual.shape != expected.shape
                or actual.device.type != 'cpu' or _sha(actual) != _sha(expected)):
            raise NotImplementedError('actual module cache miss differs from F32 unit-amplitude phase/cos/sin grammar')
    _, _, fresh = observe_module_chunk_position(view, query_heads=constructor.query_heads,
        kv_heads=constructor.kv_heads, head_dimension=dimension, tokens=constructor.observed_tokens)
    if (fresh.helper_sha256 != constructor.helper_sha256 or fresh.operators != constructor.operators
            or any(_sha(value) != before[key] for key, value in module.named_buffers())
            or any(getattr(module, key) is not value for key, value in original.items())):
        raise ValueError('compiled module producer changed source state or actual consumer')
    cosine, sine = scalar_compiled_rotary_tables(inverse, constructor.observed_tokens)
    profile = CompiledModuleChunkPositionContract(**{
        **constructor.__dict__, 'cosine_sha256': _sha(cosine), 'sine_sha256': _sha(sine)},
        constructor_observation=constructor, frequency_buffer=name, frequency_sha256=_sha(inverse),
        cache_miss_observation=fresh)
    return cosine, sine, profile


def compiled_module_qk_buckets(model, observations):
    """Each actual layer/bucket gets its own validated frozen producer identity."""
    result = {}
    for index, (_, _, bucket) in observations.items():
        from .dense_module_causal_domain import _bounded_rms
        observation = bucket.observation
        _bounded_rms(observation.query_caller)
        _bounded_rms(observation.key_caller)
        cosine, sine, position = compiled_module_chunk_tables(
            model.get_submodule(observation.position_path), observation.position)
        result[index] = (cosine, sine, replace(bucket,
            observation=replace(observation, position=position, execution=replace(observation.execution,
                position_provenance=tuple(position.provenance().items())))))
    return result


class DenseCompiledModuleChunkRowPosition(DenseModuleChunkRowPosition):
    """Literal FP32 rotary SDK pattern, with unchanged explicit chunk adjoint."""
    def __init__(self, *, contract, **kwargs):
        if not isinstance(contract, CompiledModuleChunkPositionContract):
            raise ValueError('literal compiled module position requires explicit compiled cache profile')
        super().__init__(contract=contract, **kwargs)
        from .segmented_resident_engine import stream_initialized_input
        self.literal_cosine = stream_initialized_input(f"{self.prefix}.literal_cosine",
            kwargs["cosine"].unsqueeze(1), self.device)
        self.literal_sine = stream_initialized_input(f"{self.prefix}.literal_sine",
            kwargs["sine"].unsqueeze(1), self.device)

    @property
    def tensors(self):
        return super().tensors + (self.literal_cosine, self.literal_sine)

    def rebind(self, mapping):
        (self.cosine, self.sine, self.sign, self.inverse_sign,
         self.literal_cosine, self.literal_sine) = (mapping[id(value)] for value in self.tensors)

    @torch.no_grad()
    def forward(self, projection, *, name):
        rows = self.pack(projection, name=name)
        plan = self.forward_plan
        heads = rows.reshape(plan.batch_size, plan.heads, plan.tokens, plan.dimension)
        output = module_chunk_forward(heads, self.literal_cosine, self.literal_sine)
        if self.device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            output, = _device_data_leaves((output,), allow_materialized_aliases=True)
        return output.reshape(plan.head_shape)

    @torch.no_grad()
    def forward_score_edges(self, projection, *, name):
        """Keep the joint score's FP32 rotary edge beside its BF16 primal.

        The SDK primal still consumes BF16. The compiled joint's query score
        consumes the rotary result BEFORE that terminal cast, not a widened
        BF16 copy. Both edges belong to one completed position operation.
        """
        rows = self.pack(projection, name=name)
        plan = self.forward_plan
        wide = rows.reshape(plan.batch_size, plan.heads, plan.tokens, plan.dimension).float()
        first, second = wide.chunk(2, dim=-1)
        raw = wide*self.literal_cosine + torch.cat((-second, first), dim=-1)*self.literal_sine
        primal = raw.bfloat16()
        if self.device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            primal, raw = _device_data_leaves((primal, raw), allow_materialized_aliases=True)
        return primal.reshape(plan.head_shape), raw.reshape(plan.head_shape)

    @torch.no_grad()
    def backward_fp32(self, gradient, *, name):
        """Literal joint Query inverse, before its FIRST terminal BF16 cast.

        The separately qualified BF16 chunk inverse remains unchanged. The
        actual compiled joint joins two zero-padded slice derivatives, then
        the cosine term, all FP32. Do not round the incoming scaled Query or
        substitute the CPU chunk-concat derivative as its byte contract.
        """
        plan=self.forward_plan
        if (gradient.shape!=plan.head_shape or gradient.dtype!=torch.float32
                or gradient.device!=self.device):
            raise ValueError('compiled module inverse needs its actual FP32 head-row adjoint')
        value=gradient.reshape(plan.batch_size,plan.heads,plan.tokens,plan.dimension)
        term=value*self.literal_sine
        half=plan.dimension//2
        right=torch.nn.functional.pad(-term[...,:half],(half,0))
        left=torch.nn.functional.pad(term[...,half:],(0,half))
        result=((right+left)+value*self.literal_cosine).bfloat16()
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            result,=_device_data_leaves((result,),allow_materialized_aliases=True)
        return self.unpack(result.reshape(plan.head_shape),name=name)
