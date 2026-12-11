"""Distinct original-TT ordinal FP32 stochastic INPUT contract.

No CPU model/activation/gradient execution and no change to the accepted BF16
splitmix owner. This generates the existing lifted-mask inputs, not stock CPU
dropout training bytes. Actual module order, probability and physical shape
must be observed before construction. Consumers own device staging separately.
"""
from dataclasses import dataclass
import hashlib
import json
import math

import torch

from .training_dropout import DropoutMaskController


RNG_CONTRACT = 'original-tt-lifted-ordinal-fp32-inputs-v1'
SEED_OFFSET = 0xD09


@dataclass(frozen=True)
class PromotedProbabilityDropoutSite:
    """Separate typed observation; never accepted by the BF16 owner guard."""
    identity: str
    probability: float
    dtype: torch.dtype = torch.float32

    def __post_init__(self):
        if (not isinstance(self.identity, str) or not self.identity
                or isinstance(self.probability, bool) or not isinstance(self.probability, (int, float))
                or not math.isfinite(self.probability) or not 0 < self.probability < 1
                or self.dtype != torch.float32):
            raise ValueError('promoted probability needs its actual FP32 coefficient consumer')

    def provenance(self):
        return dict(identity=self.identity, probability=self.probability, dtype=str(self.dtype),
            boundary='fp32_coefficient_then_product', rng_contract=RNG_CONTRACT)


@dataclass(frozen=True)
class OrdinalFP32DropoutFrame:
    seed: int
    microstep: int
    training: bool = True


def _integer(value, name):
    if type(value) is not int or not 0 <= value <= 2**63 - 1:
        raise ValueError(name + ' must be a bounded nonnegative integer')
    return value


class OrdinalFP32DropoutController:
    """Counter and actual ordered consumer geometry shared by all buckets.

    No counter advance during generation/evaluation. The bound training owner
    advances after its successful update. Public checkpoint validation rejects
    different sites, RNG implementation/version, seed or physical bucket set.
    """
    def __init__(self, sites_by_sequence, *, seed, microstep=0):
        self.config_seed = _integer(seed, 'dropout seed')
        self.seed = self.config_seed + SEED_OFFSET
        self.micro_step = _integer(microstep, 'dropout microstep')
        if not isinstance(sites_by_sequence, dict) or not sites_by_sequence:
            raise ValueError('ordinal FP32 dropout needs observed physical buckets')
        self.sites_by_sequence = {}
        signatures = []
        for sequence, sites in sorted(sites_by_sequence.items()):
            if type(sequence) is not int or sequence <= 0 or sequence % 32:
                raise ValueError('ordinal FP32 dropout needs actual tiled physical sequence')
            rows, seen, offset = [], set(), 0
            for site in sites:
                path, shape, probability = site['path'], tuple(site['shape']), site['probability']
                if (not isinstance(path, str) or not path or path in seen or not shape
                        or any(type(n) is not int or n <= 0 for n in shape)
                        or isinstance(probability, bool) or not isinstance(probability, (int, float))
                        or not math.isfinite(probability) or not 0 < probability < 1):
                    raise ValueError('ordinal FP32 dropout needs unique ordered actual consumers')
                elements = math.prod(shape)
                if site.get('packed_start', offset) != offset or site.get('elements', elements) != elements:
                    raise ValueError('ordinal FP32 dropout physical packing differs from its consumers')
                if not bool(torch.isfinite(torch.tensor(1 / (1 - probability), dtype=torch.float32))):
                    raise ValueError('ordinal FP32 dropout coefficient is not finite')
                rows.append(dict(path=path, shape=shape, probability=float(probability),
                    packed_start=offset, elements=elements))
                seen.add(path)
                offset += elements
            if not rows:
                raise ValueError('ordinal FP32 dropout needs actual positive consumers')
            signatures.append(tuple((r['path'], r['probability']) for r in rows))
            self.sites_by_sequence[sequence] = tuple(rows)
        if len(set(signatures)) != 1:
            raise ValueError('ordinal FP32 dropout consumer order/probability changes across buckets')
        code = DropoutMaskController._seed_for.__code__
        seed_code = hashlib.sha256(code.co_code + repr(code.co_consts).encode()).hexdigest()
        identity = dict(rng_contract=RNG_CONTRACT, seed=self.config_seed, seed_offset=SEED_OFFSET,
            torch_version=str(torch.__version__), original_seed_code_sha256=seed_code,
            buckets=self.sites_by_sequence, dtype='torch.float32')
        self.consumer_signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self._identity = identity

    @property
    def microstep(self):
        return self.micro_step

    def set_microstep(self, value):
        self.micro_step = _integer(value, 'dropout microstep')

    def frame(self, *, training=True):
        if type(training) is not bool:
            raise ValueError('ordinal FP32 dropout training mode must be explicit')
        return OrdinalFP32DropoutFrame(self.config_seed, self.micro_step, training)

    def host_inputs(self, sequence, *, training=True):
        """Yield one existing stochastic INPUT at a time; never flatten on TT."""
        frame = self.frame(training=training)
        if type(sequence) is not int or sequence not in self.sites_by_sequence:
            raise ValueError('ordinal FP32 dropout physical bucket was not observed')
        return self._generate(sequence, frame)

    def _generate(self, sequence, frame):
        for index, row in enumerate(self.sites_by_sequence[sequence]):
            yield row['path'], self._site_value(index, row, frame)

    def _site_value(self, index, row, frame):
        if self.micro_step != frame.microstep:
            raise RuntimeError('ordinal FP32 dropout counter changed during input generation')
        if frame.training:
            # The original source expression and original ordinal are shared
            # by full-frame generation and bounded individual-site binding.
            generator = torch.Generator().manual_seed(DropoutMaskController._seed_for(self, index))
            keep = torch.rand(row['shape'], generator=generator, dtype=torch.float32) >= row['probability']
            return keep.to(dtype=torch.float32) / (1.0 - row['probability'])
        return torch.ones(row['shape'], dtype=torch.float32)

    def host_input(self, sequence, path, *, training=True):
        """Produce one original site without generating other sites' tensors."""
        frame = self.frame(training=training)
        rows = self.sites_by_sequence.get(sequence, ())
        found = [(index, row) for index, row in enumerate(rows) if row['path'] == path]
        if len(found) != 1:
            raise ValueError('ordinal input needs one observed original consumer')
        index, row = found[0]
        return self._site_value(index, row, frame)

    def state_dict(self):
        return dict(rng_contract=RNG_CONTRACT, seed=self.config_seed, microstep=self.micro_step,
            consumer_signature=self.consumer_signature)

    def validate_state_dict(self, state):
        if (not isinstance(state, dict)
                or set(state) != {'rng_contract', 'seed', 'microstep', 'consumer_signature'}
                or state['rng_contract'] != RNG_CONTRACT or state['seed'] != self.config_seed
                or state['consumer_signature'] != self.consumer_signature):
            raise ValueError('ordinal FP32 dropout checkpoint identity differs')
        return OrdinalFP32DropoutFrame(self.config_seed, _integer(state['microstep'], 'dropout microstep'))

    def load_state_dict(self, state):
        frame = self.validate_state_dict(state)
        self.set_microstep(frame.microstep)

    def provenance(self):
        return dict(**self._identity, consumer_signature=self.consumer_signature,
            counter_boundary='one_B1_update_no_accumulation',
            host_work='stochastic inputs only; no evolving model tensors',
            numerical_accepted=False, lifecycle_accepted=False)
