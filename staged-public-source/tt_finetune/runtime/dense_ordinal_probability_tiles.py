"""Bounded stochastic INPUT representation for the existing ordinal-FP32 path.

Not a new RNG: use the original seed function and Torch CPU generator, keeping
one MT19937 starting state per32 complete query rows. Device consumers replay
fixed32x32 coefficient tiles. No CPU attention/model/gradient arithmetic and
no full probability/uniform/coefficient matrix is prepared or retained here.
HOST metadata tests do not grant native/model/physical-peak acceptance.
"""
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import struct

import torch

from .dense_promoted_dropout import OrdinalFP32DropoutController, OrdinalFP32DropoutFrame, RNG_CONTRACT
from .training_dropout import DropoutMaskController

CONTRACT = 'ordinal_FP32_MT19937_query32_state_pages_v1'
STATE_WORDS = 624
PAGE_WORDS = 1024
HOST_DRAW_WORDS = 1024


def torch_cpu_mt_identity():
    root = Path(torch.__file__).resolve().parent/'include/ATen/core'
    names = ('MT19937RNGEngine.h', 'TransformationHelper.h', 'DistributionsHelper.h')
    return dict(torch_version=str(torch.__version__), serialized_cpu_state_bytes=5056,
        headers={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names})


def _state_page(generator):
    state = generator.get_state()
    if state.device.type != 'cpu' or state.dtype != torch.uint8 or state.numel() != 5056:
        raise ValueError('unrepresented Torch CPU generator-state ABI')
    words = state.view(torch.int64)
    left, seeded, next_word = int(words[1]) & 0xffffffff, int(words[1]) >> 32, int(words[2])
    if (int(words[0]) != generator.initial_seed() or seeded != 1 or not 1 <= left <= 624
            or not 0 <= next_word <= 624 or (left+next_word != 625 and (left, next_word) != (1, 0))
            or bool(((words[3:627] < 0) | (words[3:627] > 0xffffffff)).any())
            or bool(words[627:].any())):
        raise ValueError('unrepresented MT state layout/cache or original seed identity')
    raw = torch.zeros(PAGE_WORDS, dtype=torch.int32)
    raw[:2] = torch.tensor((left, next_word), dtype=torch.int32)
    raw[2:626] = words[3:627].to(torch.int32)
    # NoC loads physical face-order pages. Express their words as the logical
    # tiled tensor that the existing Int32 upload packs into those same pages.
    return raw.reshape(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(32, 32).contiguous()


@dataclass(frozen=True)
class OrdinalProbabilityGeometry:
    heads: int
    tokens: int
    probability: float
    batch_size: int = 1

    def __post_init__(self):
        if (any(type(n) is not int or n <= 0 for n in (self.batch_size, self.heads, self.tokens)) or self.tokens % 32
                or isinstance(self.probability, bool) or not isinstance(self.probability, (int, float))
                or not math.isfinite(self.probability) or not 0 < self.probability < 1
                or self.batch_size*self.heads*self.tokens*self.tokens >= 2**63):
            raise ValueError('ordinal probability requires actual tiled causal site geometry')
        if not math.isfinite(self.gain):
            raise ValueError('original FP32 coefficient gain is not finite')

    @property
    def pages(self):
        return self.batch_size*self.heads*(self.tokens//32)

    @property
    def metadata_shape(self):
        return self.pages*32, 32

    @property
    def metadata_bytes(self):
        return self.pages*4096

    @property
    def gain(self):
        # EXACT existing CPU lifted-input coefficient operation, not elected
        # reciprocal metadata for a different dropout implementation.
        return float(torch.tensor(1., dtype=torch.float32)/(1.-self.probability))

    @property
    def gain_bits(self):
        return struct.unpack('<I', struct.pack('<f', self.gain))[0]

    @property
    def keep_threshold(self):
        probability = struct.unpack('<f', struct.pack('<f', self.probability))[0]
        return math.ceil(probability*(1 << 24))

    def validate_origin(self, head, query_tile, key_tile):
        if (any(type(n) is not int or n < 0 for n in (head, query_tile, key_tile))
                or head >= self.batch_size*self.heads or max(query_tile, key_tile) >= self.tokens//32):
            raise ValueError('ordinal probability tile exceeds the observed physical consumer')


@dataclass(frozen=True)
class PreparedOrdinalProbability:
    geometry: OrdinalProbabilityGeometry
    path: str
    ordinal: int
    frame: OrdinalFP32DropoutFrame
    consumer_signature: str
    original_site_seed: int
    torch_identity: dict
    pages: torch.Tensor = field(compare=False, repr=False)

    def provenance(self):
        geometry = dict(H=self.geometry.heads, S=self.geometry.tokens)
        if self.geometry.batch_size != 1:
            geometry['B'] = self.geometry.batch_size
        return dict(contract=CONTRACT, original_rng_contract=RNG_CONTRACT,
            geometry=geometry, probability=self.geometry.probability,
            path=self.path, ordinal=self.ordinal, frame=vars(self.frame),
            consumer_signature=self.consumer_signature, original_site_seed=self.original_site_seed,
            torch_identity=self.torch_identity, metadata_shape=list(self.geometry.metadata_shape),
            metadata_bytes=self.geometry.metadata_bytes, host_draw_scratch_bytes=HOST_DRAW_WORDS*4,
            full_probability_mask_or_uniform_bytes=0, state_pages_per_query_block=1,
            native_model_and_complete_physical_peak_NOT_accepted=True)


@torch.no_grad()
def prepare_ordinal_probability(controller, *, sequence, path, training=True):
    if (type(controller) is not OrdinalFP32DropoutController or type(training) is not bool
            or type(sequence) is not int or sequence not in controller.sites_by_sequence):
        raise ValueError('ordinal state pages require their actual original controller/bucket')
    sites = controller.sites_by_sequence[sequence]
    found = [(i, row) for i, row in enumerate(sites) if row['path'] == path]
    if len(found) != 1:
        raise ValueError('ordinal probability site is not uniquely owned')
    ordinal, row = found[0]
    shape = row['shape']
    if (len(shape) != 4 or type(shape[0]) is not int or shape[0] <= 0
            or shape[-2:] != (sequence, sequence)):
        raise ValueError('ordinal attention needs the actual B/H/S/S stochastic INPUT shape')
    geometry = OrdinalProbabilityGeometry(shape[1], sequence, row['probability'], batch_size=shape[0])
    frame = controller.frame(training=training)
    site_seed = DropoutMaskController._seed_for(controller, ordinal)
    from .segmented_resident_engine import symbolic_frame_input

    pages = symbolic_frame_input(f'ordinal_site_{ordinal:06d}', geometry.metadata_shape, torch.int32)
    if pages is not None:
        if (pages.device.type != 'xla' or tuple(pages.shape) != geometry.metadata_shape
                or pages.dtype != torch.int32 or pages.requires_grad):
            raise ValueError('Symbolic ordinal state pages changed their exact input ABI')
        return PreparedOrdinalProbability(geometry, path, ordinal, frame, controller.consumer_signature,
            site_seed, torch_cpu_mt_identity(), pages)
    generator = torch.Generator().manual_seed(site_seed)
    pages = torch.empty(geometry.metadata_shape, dtype=torch.int32)
    scratch = torch.empty(HOST_DRAW_WORDS, dtype=torch.float32)
    for page in range(geometry.pages):
        if controller.frame(training=training) != frame:
            raise RuntimeError('ordinal counter changed during bounded state preparation')
        pages[page*32:(page+1)*32] = _state_page(generator)
        # Advancing only the original uniform input stream; discard into ONE
        # fixed tile, never a Cq*S or S*S random/coefficient allocation.
        if training and page+1 < geometry.pages:
            remaining = 32*sequence
            while remaining:
                count = min(remaining, HOST_DRAW_WORDS)
                torch.rand((count,), generator=generator, out=scratch[:count])
                remaining -= count
    if controller.frame(training=training) != frame:
        raise RuntimeError('ordinal counter changed during bounded state preparation')
    return PreparedOrdinalProbability(geometry, path, ordinal, frame, controller.consumer_signature,
        site_seed, torch_cpu_mt_identity(), pages)
