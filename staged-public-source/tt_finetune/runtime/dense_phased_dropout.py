"""Distinct opt-in phased compiled-TT stochastic owner and scalar regimes.

Typed API, dtype, logical geometry and marker phases are checkpoint identity.
Host work is scalar full64 seed metadata only. Existing SplitMix and one-phase
compiled owners, kernels and model selection are untouched. No host masks,
captured per-step keys, global XLA RNG mutation or autograd decoder replay.
"""
from dataclasses import asdict, dataclass
import math
import torch

from .dense_compiled_dropout import affine_seed_advance, pack_threefry_state
from tt_finetune.kernels.tt_lang_threefry_logical_uniform import (
    LOGICAL_TRANSPORT, assemble_bounded_uniform, bounded_uniform_shapes, build_logical_uniform,
    logical_geometry, logical_uniform_words)
from tt_finetune.kernels.tt_lang_threefry_random_access import ThreeFryTilePlan

CONTRACT = 'compiled_tt_typed_phased_stochastic_native_candidate_v1'


def _integer(value, name, maximum=2**63 - 1):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(name + ' must be an explicit bounded integer')


@dataclass(frozen=True)
class SeedPhase:
    identity: str
    markers_before: int

    def __post_init__(self):
        if not isinstance(self.identity, str) or not self.identity:
            raise ValueError('seed phase needs a stable semantic identity')
        _integer(self.markers_before, 'phase markers')


@dataclass(frozen=True)
class PhasedDropoutSite:
    identity: str
    phase: str
    ordinal: int
    probability: float
    shape: tuple
    dtype: str
    api: str = 'native_dropout'

    def __post_init__(self):
        if any(not isinstance(v, str) or not v for v in (self.identity, self.phase)):
            raise ValueError('phased site needs actual stable consumer and phase identities')
        _integer(self.ordinal, 'phase site ordinal')
        if (isinstance(self.probability, bool) or not isinstance(self.probability, (int, float))
                or not math.isfinite(self.probability) or not 0 < self.probability < 1
                or self.dtype not in ('bf16', 'f32')
                or self.api not in ('native_dropout', 'functional_dropout')
                or (self.api == 'functional_dropout' and self.dtype != 'bf16')):
            raise ValueError('phased site has unrepresented probability, dtype or API semantics')
        # A site identifies the complete logical RNG address space, not an
        # allocation. Tiled attention consumes this identity without ever
        # allocating a full uniform/probability matrix. The original physical
        # full-buffer guard still applies to every materializing owner below.
        ThreeFryTilePlan(self.shape, self.uniform_bits)

    def full_buffer_geometry(self):
        """Admit the legacy full uniform BEFORE any destination allocation."""
        return logical_geometry(self.shape)

    def bounded_uniform_shapes(self):
        """Preserve the original row-pair stream across bounded device calls."""
        layout = ThreeFryTilePlan(self.shape, self.uniform_bits)
        maximum_elements = 2**20
        if layout.rows * layout.columns <= maximum_elements:
            self.full_buffer_geometry()
            return (self.shape,)
        # Each physical chunk advances the same counter stream. Its logical
        # lane permutation belongs to the original full shape after joining.
        return bounded_uniform_shapes(self.shape)

    @property
    def torch_dtype(self):
        return torch.bfloat16 if self.dtype == 'bf16' else torch.float32

    @property
    def uniform_bits(self):
        return 7 if self.api == 'functional_dropout' else 23


@dataclass(frozen=True)
class PhasedDropoutPlan:
    root_seed: int
    markers_per_microstep: int
    phases: tuple
    sites: tuple

    def __post_init__(self):
        _integer(self.root_seed, 'device root', 2**64 - 1)
        _integer(self.markers_per_microstep, 'microstep markers')
        if (self.markers_per_microstep == 0 or not isinstance(self.phases, tuple) or not self.phases
                or any(not isinstance(p, SeedPhase) for p in self.phases)
                or len({p.identity for p in self.phases}) != len(self.phases)
                or any(p.markers_before >= self.markers_per_microstep for p in self.phases)
                or any(a.markers_before >= b.markers_before for a, b in zip(self.phases, self.phases[1:]))
                or not isinstance(self.sites, tuple) or not self.sites
                or any(not isinstance(s, PhasedDropoutSite) for s in self.sites)
                or len({s.identity for s in self.sites}) != len(self.sites)
                or {s.phase for s in self.sites} != {p.identity for p in self.phases}):
            raise ValueError('phased plan needs ordered, unique, nonempty observed phases and sites')
        ordered = []
        for phase in self.phases:
            rows = [s for s in self.sites if s.phase == phase.identity]
            if [s.ordinal for s in rows] != list(range(len(rows))):
                raise ValueError('phase site ordinals must be actual consecutive consumer order')
            ordered.extend(rows)
        if tuple(ordered) != self.sites:
            raise ValueError('site order must preserve the observed phase boundaries')

    def key(self, site, microstep):
        _integer(microstep, 'dropout microstep')
        if site not in self.sites:
            raise ValueError('stochastic consumer is absent or changed in its actual plan')
        phase, = [p for p in self.phases if p.identity == site.phase]
        root = affine_seed_advance(self.root_seed, multiplier=7012063, increment=1012031,
            count=self.markers_per_microstep * microstep + phase.markers_before)
        return affine_seed_advance(root, multiplier=214013, increment=2531011, count=site.ordinal + 1)


@dataclass(frozen=True)
class PhasedSeedRegime:
    """Explicit later compiler schedule, not a process-local warmup counter.

    Equal marker prefixes can continue an earlier phase's reservation chain.
    No checkpoint identity or particular transition step is inferred here.
    """
    start_microstep: int
    markers_per_microstep: int
    phases: tuple
    reservations_before: tuple

    def __post_init__(self):
        _integer(self.start_microstep, 'regime start')
        _integer(self.markers_per_microstep, 'regime marker stride')
        if (not self.start_microstep or not self.markers_per_microstep
                or not isinstance(self.phases, tuple) or not self.phases
                or any(not isinstance(p, SeedPhase) for p in self.phases)
                or len({p.identity for p in self.phases}) != len(self.phases)
                or any(p.markers_before >= self.markers_per_microstep for p in self.phases)
                or not isinstance(self.reservations_before, tuple)
                or len(self.reservations_before) != len(self.phases)):
            raise ValueError('seed regime needs explicit positive start/stride and complete ordered phases')
        for value in self.reservations_before:
            _integer(value, 'regime reservation prefix')
        if any(a.markers_before > b.markers_before for a, b in zip(self.phases, self.phases[1:])):
            raise ValueError('seed regime cannot reverse an observed marker phase')

    def provenance(self):
        return dict(start_microstep=self.start_microstep, markers_per_microstep=self.markers_per_microstep,
            phases=[dict(asdict(p), reservations_before=n)
                for p, n in zip(self.phases, self.reservations_before, strict=True)])


@dataclass(frozen=True)
class RegimePhasedDropoutPlan(PhasedDropoutPlan):
    """Distinct opt-in scalar policy; original constant-phase plans unchanged."""
    regimes: tuple

    def __post_init__(self):
        super().__post_init__()
        if (not isinstance(self.regimes, tuple) or not self.regimes
                or any(not isinstance(r, PhasedSeedRegime) for r in self.regimes)
                or any(a.start_microstep >= b.start_microstep for a, b in zip(self.regimes, self.regimes[1:]))):
            raise ValueError('phased regimes need strictly ordered explicit transition boundaries')
        for regime in self.regimes:
            if tuple(p.identity for p in regime.phases) != tuple(p.identity for p in self.phases):
                raise ValueError('seed regime changed actual phase identities/order')
            for index in range(1, len(regime.phases)):
                before, after = regime.phases[index-1:index+1]
                if before.markers_before == after.markers_before:
                    used = sum(s.phase == before.identity for s in self.sites)
                    if regime.reservations_before[index] != regime.reservations_before[index-1] + used:
                        raise ValueError('continued phase must preserve every prior reservation without overlap or gap')

    def key(self, site, microstep):
        _integer(microstep, 'dropout microstep')
        if site not in self.sites:
            raise ValueError('stochastic consumer is absent or changed in its actual plan')
        start, markers, stride = 0, 0, self.markers_per_microstep
        phases, reservations = self.phases, (0,)*len(self.phases)
        for regime in self.regimes:
            if microstep < regime.start_microstep:
                break
            markers += (regime.start_microstep-start)*stride
            start, stride = regime.start_microstep, regime.markers_per_microstep
            phases, reservations = regime.phases, regime.reservations_before
        markers += (microstep-start)*stride
        index, = [i for i, p in enumerate(phases) if p.identity == site.phase]
        root = affine_seed_advance(self.root_seed, multiplier=7012063, increment=1012031,
            count=markers+phases[index].markers_before)
        return affine_seed_advance(root, multiplier=214013, increment=2531011,
            count=reservations[index]+site.ordinal+1)


@dataclass(frozen=True)
class PhasedDropoutFrame:
    plan: PhasedDropoutPlan
    microstep: int
    training: bool = True

    def __post_init__(self):
        if not isinstance(self.plan, PhasedDropoutPlan) or type(self.training) is not bool:
            raise ValueError('phased frame needs its actual immutable plan and training mode')
        _integer(self.microstep, 'dropout microstep')

    def key(self, site):
        return self.plan.key(site, self.microstep)

    def binary_mask(self, *args, **kwargs):
        raise RuntimeError('phased masks must be generated on the execution device')


class PhasedDropoutController:
    def __init__(self, plan, *, model_seed, microstep=0):
        _integer(model_seed, 'model seed', 2**64 - 1)
        self.model_seed = model_seed
        self._frame = PhasedDropoutFrame(plan, microstep)

    def frame(self, *, training=True):
        return PhasedDropoutFrame(self._frame.plan, self._frame.microstep, training)

    @property
    def microstep(self):
        """Read-only generation shared by input, decoder and packed update."""
        return self._frame.microstep

    def set_microstep(self, microstep):
        self._frame = PhasedDropoutFrame(self._frame.plan, microstep)

    def provenance(self):
        plan = self._frame.plan
        identity = dict(root_seed=plan.root_seed, markers_per_microstep=plan.markers_per_microstep,
            phases=[asdict(p) for p in plan.phases],
            sites=[dict(asdict(s), shape=list(s.shape)) for s in plan.sites])
        contract = CONTRACT
        if isinstance(plan, RegimePhasedDropoutPlan):
            identity['regimes'] = [r.provenance() for r in plan.regimes]
            contract = 'compiled_tt_typed_phased_stochastic_regime_native_candidate_v1'
        return dict(contract=contract, model_seed=self.model_seed, plan=identity,
            word_transport=LOGICAL_TRANSPORT, host_work='scalar full64 seed metadata only; no masks or evolving tensors',
            retirement='caller_owned_no_added_value_fence', public_or_model_accuracy_NOT_accepted=True)

    def state_dict(self):
        return dict(**self.provenance(), microstep=self._frame.microstep)

    def validate_state_dict(self, state):
        expected = self.state_dict()
        if (not isinstance(state, dict) or set(state) != set(expected)
                or any(state[k] != expected[k] for k in expected if k != 'microstep')):
            raise ValueError('phased resume identity differs from its actual numerical contract')
        return PhasedDropoutFrame(self._frame.plan, state['microstep'])

    def load_state_dict(self, state):
        self.set_microstep(self.validate_state_dict(state).microstep)

    def owner(self, site, *, device, destinations):
        if site not in self._frame.plan.sites:
            raise ValueError('owner site differs from its shared phased step authority')
        return PhasedDropoutOwner(site, device=device, destinations=destinations)


def phased_dropout_boundary(value, mask, site, *, backward=False):
    """Literal API/dtype boundary. CPU calls are diagnostics, not a TT oracle."""
    if (not isinstance(site, PhasedDropoutSite) or tuple(value.shape) != site.shape
            or value.dtype != site.torch_dtype or mask.dtype != torch.bool
            or mask.shape != value.shape or mask.device != value.device or type(backward) is not bool):
        raise ValueError('phased dropout boundary differs from its typed actual consumer')
    keep = 1.0 - site.probability
    if site.api == 'functional_dropout':
        if backward:
            raise ValueError('functional frozen-input derivative is not represented by this owner')
        return value * (mask.float() / keep).to(value.dtype)
    if backward:
        return torch.ops.aten.native_dropout_backward.default(value, mask, 1.0 / keep)
    return (value * mask) * torch.tensor(1.0 / keep, dtype=value.dtype, device=value.device)


class PhasedDropoutOwner:
    def __init__(self, site, *, device, destinations):
        self.device = torch.device(device)
        if (not isinstance(site, PhasedDropoutSite) or self.device.type != 'xla'
                or destinations is None or destinations.device != self.device):
            raise ValueError('phased dropout needs explicit XLA native destination ownership')
        self.uniform_shapes = site.bounded_uniform_shapes()
        self.site, self.destinations = site, destinations

    @torch.no_grad()
    def _apply(self, value, frame, *, backward):
        site = self.site
        if (not isinstance(frame, PhasedDropoutFrame) or site not in frame.plan.sites
                or tuple(value.shape) != site.shape or value.dtype != site.torch_dtype
                or value.device != self.device):
            raise ValueError('phased value/frame differs from its actual consumer and geometry')
        if backward and site.api == 'functional_dropout':
            raise ValueError('functional frozen-input derivative is not represented by this owner')
        if not frame.training:
            return value
        from .segmented_resident_engine import (
            _device_data_leaves, bind_symbolic_auxiliary_outputs, symbolic_frame_input,
        )

        state = symbolic_frame_input('threefry_site:' + site.identity, (32, 32), torch.int32)
        if state is None:
            state = pack_threefry_state(frame.key(site)).to(self.device)
        prefix = 'phased_dropout.' + site.identity
        parts = []
        for index, shape in enumerate(self.uniform_shapes):
            suffix = '' if len(self.uniform_shapes) == 1 else f'.part{index}'
            rows, columns, _axis, _half = logical_geometry(shape)
            uniform = self.destinations.buffer(prefix + suffix + '.uniform', (rows, columns), dtype=torch.float32)
            advanced = self.destinations.buffer(prefix + suffix + '.state', (32, 32), dtype=torch.int32)
            state, uniform, advanced = _device_data_leaves((state, uniform, advanced), allow_materialized_aliases=True)
            generated, state = build_logical_uniform(shape=shape, bits=site.uniform_bits)(state, uniform, advanced)
            bind_symbolic_auxiliary_outputs((generated, state))
            parts.append(generated)
        logical = (logical_uniform_words(parts[0], site.shape) if len(parts) == 1
                   else assemble_bounded_uniform(parts, site.shape))
        if site.api == 'functional_dropout':
            logical = logical.to(value.dtype)
            mask = logical < torch.tensor(1.0 - site.probability, dtype=value.dtype, device=value.device)
        else:
            # Preserve the actual weak-scalar comparison, not an elected
            # explicitly narrowed probability tensor on a different backend.
            mask = logical < (1.0 - site.probability)
        return phased_dropout_boundary(value, mask, site, backward=backward)

    def apply(self, value, frame):
        return self._apply(value, frame, backward=False)

    def apply_backward(self, value, frame):
        return self._apply(value, frame, backward=True)
