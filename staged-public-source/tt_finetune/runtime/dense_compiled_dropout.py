"""Separately typed replay of an explicitly qualified compiled-TT RNG contract.

Not the legacy SplitMix/mask-div owner, not TT DEFAULT election, and not public
model acceptance. Device RNG root and global-marker schedule are explicit
checkpoint identity. No captured masks, evolving host arithmetic, model names,
autograd model replay or global XLA seed mutation are used by this owner.
"""
from dataclasses import asdict, dataclass
import math

import torch

from .dense_dropout import DenseDropoutController, DenseDropoutFrame, DenseDropoutSite

RNG_CONTRACT = 'compiled-tt-explicit-threefry-marker-replay-v1'
FORWARD_CONTRACT = 'compiled-tt-bf16-binary-product-then-bf16-gain-v1'
BACKWARD_CONTRACT = 'compiled-tt-registered-native-dropout-backward-scalar-v1'
POSTNORM_NUMERICAL_PROFILE = 'compiled-tt-postnorm-ordered-residual-adjoint-v6'
_U64 = (1 << 64) - 1


def affine_seed_advance(seed, *, multiplier, increment, count):
    """Jump an explicit uint64 LCG without iteration proportional to step count."""
    if (type(seed) is not int or not 0 <= seed <= _U64
            or any(type(n) is not int or n < 0 for n in (multiplier, increment, count))):
        raise ValueError('RNG jump requires explicit nonnegative integers and a full-width seed')
    a, b = multiplier & _U64, increment & _U64
    while count:
        if count & 1:
            seed = (a * seed + b) & _U64
        a, b = a * a & _U64, b * (a + 1) & _U64
        count >>= 1
    return seed


@dataclass(frozen=True)
class CompiledTTDropoutSchedule:
    root_seed: int
    markers_before_forward: int
    markers_per_microstep: int

    def __post_init__(self):
        if (type(self.root_seed) is not int or not 0 <= self.root_seed <= _U64
                or type(self.markers_before_forward) is not int or self.markers_before_forward < 0
                or type(self.markers_per_microstep) is not int or self.markers_per_microstep <= 0):
            raise ValueError('compiled dropout requires an explicit device-root/marker schedule')

    def forward_seed(self, microstep):
        if type(microstep) is not int or not 0 <= microstep < 2**63:
            raise ValueError('compiled dropout microstep must be an explicit bounded integer')
        return affine_seed_advance(self.root_seed, multiplier=7012063, increment=1012031,
            count=self.markers_before_forward + self.markers_per_microstep * microstep)


def _validate_sites(sites):
    if (not isinstance(sites, tuple) or not sites
            or any(not isinstance(s, DenseDropoutSite) for s in sites)
            or len({s.identity for s in sites}) != len(sites)):
        raise ValueError('compiled dropout requires actual ordered unique typed sites')


@dataclass(frozen=True)
class CompiledTTDropoutFrame(DenseDropoutFrame):
    schedule: CompiledTTDropoutSchedule | None = None
    sites: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.schedule, CompiledTTDropoutSchedule):
            raise ValueError('compiled dropout frame needs its explicit schedule')
        _validate_sites(self.sites)

    def key(self, site):
        if site not in self.sites:
            raise ValueError('compiled dropout site is absent or changed in its observed order')
        return affine_seed_advance(self.schedule.forward_seed(self.microstep), multiplier=214013,
            increment=2531011, count=self.sites.index(site) + 1)

    def binary_mask(self, *args, **kwargs):
        raise RuntimeError('compiled dropout masks must be generated on the execution device')


class CompiledTTDropoutController(DenseDropoutController):
    def __init__(self, *, seed, schedule, sites, microstep=0, numerical_profile=None, linear_bases=()):
        super().__init__(seed=seed, microstep=microstep)
        if not isinstance(schedule, CompiledTTDropoutSchedule):
            raise ValueError('compiled dropout needs its explicit qualified schedule')
        _validate_sites(sites)
        self.schedule, self.sites = schedule, sites
        if numerical_profile not in (None, POSTNORM_NUMERICAL_PROFILE):
            raise ValueError('unknown compiled post-norm numerical profile')
        self.numerical_profile = numerical_profile
        from .dense_compiled_linear_base import CompiledLinearBaseContract
        if (not isinstance(linear_bases,tuple) or any(not isinstance(c,CompiledLinearBaseContract) for c in linear_bases)
                or len({(c.layer,c.role) for c in linear_bases})!=len(linear_bases)
                or (linear_bases and numerical_profile is None)):
            raise ValueError('compiled linear bases require ordered unique actual typed profile consumers')
        self.linear_bases=linear_bases

    def frame(self, *, training=True):
        return CompiledTTDropoutFrame(self._frame.seed, self._frame.microstep,
            training, self.schedule, self.sites)

    def provenance(self):
        return dict(rng_contract=RNG_CONTRACT, model_seed=self._frame.seed,
            schedule=asdict(self.schedule), site_order=[s.identity for s in self.sites],
            sites=[dict(observed_site=s.provenance(), forward_boundary=FORWARD_CONTRACT,
                        backward_boundary=BACKWARD_CONTRACT) for s in self.sites],
            host_work='scalar RNG key metadata only; no host masks or evolving tensor arithmetic',
            TT_DEFAULT_or_unaudited_public_equivalence_NOT_claimed=True,
            **(dict(numerical_profile=self.numerical_profile,
                addition_contract='literal_BF16_add_without_FP32_promotion',
                normalization_contract='existing_compiled_affine_BF16_centered_RMS_forward_variance_mean_adjoint',
                projection_adjoint_arrivals='residual_then_adapter_then_base_each_consumer_V_K_Q',
                compiled_linear_bases=[c.provenance() for c in self.linear_bases],
                attention_contract='actual_whole_block_BF16_score_FP32_softmax_BF16_probability_PV_and_adjoint')
                if self.numerical_profile is not None else {}))

    def linear_base_for(self,layer,role):
        matches=[c for c in self.linear_bases if (c.layer,c.role)==(layer,role)]
        return matches[0] if matches else None

    def add(self, left, right):
        """Literal compiled BF16 boundary, NOT the FP32-promoted residual owner.

        Leave this expression lazy: the caller owns its next retirement/norm
        boundary. An extra fence can change the compiled post-norm contract.
        """
        if (not uses_compiled_postnorm_profile(self) or left.device.type != 'xla'
                or left.device != right.device or left.dtype != torch.bfloat16
                or right.dtype != left.dtype or left.shape != right.shape):
            raise ValueError('compiled post-norm addition requires its actual XLA BF16 operands')
        return left + right

    def state_dict(self):
        return dict(**self.provenance(), microstep=self._frame.microstep)

    def validate_state_dict(self, state):
        expected = self.state_dict()
        if (not isinstance(state, dict) or set(state) != set(expected)
                or any(state[k] != expected[k] for k in expected if k != 'microstep')):
            raise ValueError('compiled dropout resume identity differs from its explicit contract')
        return CompiledTTDropoutFrame(self._frame.seed, state['microstep'], True, self.schedule, self.sites)

    def owner(self, site, *, device, destinations):
        if site not in self.sites:
            raise ValueError('compiled dropout owner differs from its bound actual site')
        return CompiledTTDropoutOwner(site, device=device, destinations=destinations)


def uses_compiled_postnorm_profile(controller):
    return (isinstance(controller, CompiledTTDropoutController)
        and controller.numerical_profile == POSTNORM_NUMERICAL_PROFILE)


def build_compiled_postnorm_norm(norm, *, controller, **kwargs):
    """Reuse the established compiled affine owner, not a rearranged derivative."""
    if not uses_compiled_postnorm_profile(controller) or torch.device(kwargs['device']).type != 'xla':
        raise ValueError('compiled post-norm affine owner needs its explicit XLA profile')
    from .dense_compiled_affine_norm import DenseCompiledAffineNorm
    return DenseCompiledAffineNorm(norm, **kwargs)


def pack_threefry_state(key, counter=0):
    if any(type(n) is not int or not 0 <= n <= _U64 for n in (key, counter)):
        raise ValueError('ThreeFry state needs explicit full-width key/counter scalars')
    state = torch.zeros((32, 32), dtype=torch.int32)
    raw = (key & 0xffffffff, key >> 32, counter & 0xffffffff, counter >> 32)
    state[0, :4] = torch.tensor([n if n < 2**31 else n-2**32 for n in raw], dtype=torch.int32)
    return state


def compiled_dropout_boundary(value, mask, probability, *, backward=False):
    """Literal repaired TT forward / ORIGINAL registered derivative, not CPU bytes."""
    if (value.dtype != torch.bfloat16 or mask.dtype != torch.bool
            or value.shape != mask.shape or value.device != mask.device
            or type(backward) is not bool or isinstance(probability, bool)
            or not isinstance(probability, (int, float)) or not math.isfinite(probability)
            or not 0 < probability < 1):
        raise ValueError('compiled dropout needs its BF16/binary-mask/scalar consumer ABI')
    scale = 1.0 / (1.0 - probability)
    if backward:
        return torch.ops.aten.native_dropout_backward.default(value, mask, scale)
    coefficient = torch.tensor(scale, dtype=value.dtype, device=value.device)
    return (value * mask) * coefficient


class CompiledTTDropoutOwner:
    logical_shape = None

    def __init__(self, site, *, device, destinations, logical_shape=None):
        self.device = torch.device(device)
        if (not isinstance(site, DenseDropoutSite) or self.device.type != 'xla'
                or destinations is None or destinations.device != self.device):
            raise ValueError('compiled dropout needs its actual site and native destination authority')
        self.site, self.destinations = site, destinations
        if logical_shape is not None:
            from tt_finetune.kernels.tt_lang_threefry_logical_uniform import bounded_uniform_shapes
            bounded_uniform_shapes(logical_shape)
        self.logical_shape = logical_shape

    @torch.no_grad()
    def _apply(self, value, frame, *, backward, logical_shape=None):
        if (not isinstance(frame, CompiledTTDropoutFrame) or self.site not in frame.sites
                or value.ndim != 2 or value.dtype != torch.bfloat16 or value.device != self.device):
            raise ValueError('compiled dropout value/frame differs from its explicit native contract')
        from tt_finetune.kernels.tt_lang_threefry_uniform import (
            build_threefry_uniform, validate_uniform_geometry)
        from tt_finetune.kernels.tt_lang_threefry_logical_uniform import (
            assemble_bounded_uniform, bounded_uniform_shapes)
        rows, columns = tuple(value.shape)
        if self.logical_shape is not None:
            if logical_shape is not None and logical_shape != self.logical_shape:
                raise ValueError('Compiled dropout invocation changed its observed operand')
            logical_shape = self.logical_shape
        shape = tuple(value.shape) if logical_shape is None else logical_shape
        chunks = bounded_uniform_shapes(shape)
        if chunks[0][1] != columns or sum(extent[0] for extent in chunks) != rows:
            raise ValueError('Compiled dropout logical shape differs from its flattened operand')
        first_even_axis = next(i for i, count in enumerate(shape) if count % 2 == 0)
        original_matrix_order = math.prod(shape[first_even_axis+1:]) == columns
        if original_matrix_order and len(chunks) == 1:
            validate_uniform_geometry(rows=rows, columns=columns, logical_shape=logical_shape)
        if not frame.training:
            return value
        from .segmented_resident_engine import (
            _device_data_leaves, bind_symbolic_auxiliary_outputs, symbolic_frame_input,
        )
        scope = 'compiled_dropout.' + self.site.identity
        state = symbolic_frame_input('threefry_site:' + self.site.identity, (32, 32), torch.int32)
        if state is None:
            state = pack_threefry_state(frame.key(self.site)).to(self.device)
        parts = []
        for index, (chunk_rows, chunk_columns) in enumerate(chunks):
            name = scope if len(chunks) == 1 else f'{scope}.part{index}'
            uniform = self.destinations.buffer(name + '.uniform', (chunk_rows, chunk_columns), dtype=torch.float32)
            advanced = self.destinations.buffer(name + '.state', (32, 32), dtype=torch.int32)
            state, uniform, advanced = _device_data_leaves(
                (state, uniform, advanced), allow_materialized_aliases=True)
            generated, state = build_threefry_uniform(rows=chunk_rows, columns=chunk_columns)(
                state, uniform, advanced)
            bind_symbolic_auxiliary_outputs((generated, state))
            generated, = _device_data_leaves((generated,), allow_materialized_aliases=True)
            parts.append(generated)
        if len(parts) != 1 or not original_matrix_order:
            generated = assemble_bounded_uniform(parts, shape, matrix=True)
        mask = generated < (1.0 - self.site.probability)
        result = compiled_dropout_boundary(value, mask, self.site.probability, backward=backward)
        result, = _device_data_leaves((result,), allow_materialized_aliases=True)
        return result

    def apply(self, value, frame, *, logical_shape=None):
        return self._apply(value, frame, backward=False, logical_shape=logical_shape)

    def apply_backward(self, value, frame, *, logical_shape=None):
        return self._apply(value, frame, backward=True, logical_shape=logical_shape)
