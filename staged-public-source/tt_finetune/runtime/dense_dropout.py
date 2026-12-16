"""Explicit native dropout ownership, not automatic public admission.

The counter contract is independent of construction order, buffer namespaces
and forward/backward recomputation order. Host work produces stochastic INPUTS
only; evolving activations and gradients stay on their execution device. This
is a declared counter RNG, not a claim to reproduce PyTorch's backend RNG.

Only the observed BF16 ``mask.div_(1-p); input * mask`` consumer is represented.
In particular, aten.native_dropout_backward's unrounded scalar is a DIFFERENT
boundary. Admission must observe every actual site before using this owner.
"""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
import torch


RNG_CONTRACT = 'splitmix64-indexed-bf16-mask-v1'
BOUNDARY_CONTRACT = 'bf16-mask-div-then-mul-v1'


def _integer(value, name, *, maximum=2**63-1):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f'{name} must be an explicit nonnegative bounded integer')
    return value


@dataclass(frozen=True)
class DenseDropoutSite:
    """Observed semantic consumer identity; NOT a module/checkpoint allowlist."""
    identity: str
    probability: float
    dtype: torch.dtype = torch.bfloat16
    boundary: str = BOUNDARY_CONTRACT

    def __post_init__(self):
        if (not isinstance(self.identity, str) or not self.identity
                or isinstance(self.probability, bool)
                or not isinstance(self.probability, (int, float))
                or not math.isfinite(self.probability) or not 0 < self.probability < 1
                or self.dtype != torch.bfloat16 or self.boundary != BOUNDARY_CONTRACT):
            raise ValueError('dropout needs an actual positive BF16 mask-div consumer and stable site identity')
        word = self.keep_scale_word
        if not 0 < word < 0x7f80 or not (word >> 7) & 255:
            raise ValueError('dropout kept coefficient is not finite normal BF16')

    @property
    def keep_scale_word(self):
        # Preserve division of an ALREADY BF16 mask by the actual denominator.
        # This is deliberately not input.div(1-p), or FP32 mask multiplication.
        return int(torch.ones((), dtype=self.dtype).div_(1-self.probability).view(torch.int16)) & 0xffff

    def provenance(self):
        return dict(identity=self.identity, probability=self.probability,
                    dtype=str(self.dtype), boundary=self.boundary,
                    keep_scale_word=self.keep_scale_word, rng_contract=RNG_CONTRACT)


@dataclass(frozen=True)
class DenseDropoutFrame:
    seed: int
    microstep: int
    training: bool = True

    def __post_init__(self):
        _integer(self.seed, 'dropout seed', maximum=2**64-1)
        _integer(self.microstep, 'dropout microstep')
        if type(self.training) is not bool:
            raise ValueError('dropout training mode must be explicit')

    def binary_mask(self, site, *, full_shape, row_start, rows):
        """Bounded random INPUT slice; identical to that slice of the full mask.

        ``full_shape`` is the actual physical consumer geometry (including
        heads for probabilities). No configured maximum or logical token count
        may be substituted. There is no retained quadratic probability mask.
        """
        if not isinstance(site, DenseDropoutSite):
            raise ValueError('dropout mask needs an observed typed site')
        if (not isinstance(full_shape, tuple) or len(full_shape) != 2
                or any(type(x) is not int or x <= 0 for x in full_shape)
                or math.prod(full_shape) >= 2**63):
            raise ValueError('dropout needs an explicit bounded physical matrix geometry')
        _integer(row_start, 'dropout row start')
        if type(rows) is not int or rows <= 0 or row_start+rows > full_shape[0]:
            raise ValueError('dropout slice exceeds actual consumer geometry')
        columns = full_shape[1]
        if rows*columns > 2**20:
            raise ValueError('dropout mask request exceeds bounded scratch; request row slices')
        if not self.training:
            return torch.ones((rows, columns), dtype=site.dtype)
        payload = json.dumps([RNG_CONTRACT, self.seed, self.microstep, site.identity,
                              full_shape], separators=(',', ':')).encode()
        base = np.uint64(int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little'))
        # Unsigned array arithmetic has intentional modulo-2**64 wraparound.
        indices = np.arange(row_start*columns, (row_start+rows)*columns, dtype=np.uint64)
        values = indices + base + np.uint64(0x9e3779b97f4a7c15)
        values = (values ^ (values >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        values ^= values >> np.uint64(31)
        numerator, denominator = float(site.probability).as_integer_ratio()
        threshold = numerator*2**64//denominator
        keep = (values >= np.uint64(threshold)).reshape(rows, columns)
        return torch.from_numpy(keep).to(site.dtype)


class DenseDropoutController:
    """One shared step authority across buckets; frames are immutable receipts.

    Consumers save a frame, not a mutable controller or mask. Evaluation does
    not advance the training counter. The public worker must explicitly bind
    its seed/microstep and restore them before input-edge execution.
    """
    def __init__(self, *, seed, microstep=0):
        self._frame = DenseDropoutFrame(seed, microstep)

    def frame(self, *, training=True):
        return DenseDropoutFrame(self._frame.seed, self._frame.microstep, training)

    def set_microstep(self, microstep):
        self._frame = DenseDropoutFrame(self._frame.seed, microstep)

    def state_dict(self):
        return dict(rng_contract=RNG_CONTRACT, seed=self._frame.seed, microstep=self._frame.microstep)

    def load_state_dict(self, state):
        frame=self.validate_state_dict(state)
        self.set_microstep(frame.microstep)

    def validate_state_dict(self, state):
        if (not isinstance(state, dict) or set(state) != {'rng_contract', 'seed', 'microstep'}
                or state['rng_contract'] != RNG_CONTRACT or state['seed'] != self._frame.seed):
            raise ValueError('dropout resume identity differs from its explicit seed/RNG contract')
        return DenseDropoutFrame(state['seed'],state['microstep'])


class DenseDropoutOwner:
    """Manual same-mask forward/derivative; native product, no autograd fallback."""
    def __init__(self, site, *, device, destinations=None):
        self.device = torch.device(device)
        if (not isinstance(site, DenseDropoutSite) or self.device.type not in ('cpu', 'xla')
                or (self.device.type == 'xla' and
                    (destinations is None or destinations.device != self.device))):
            raise ValueError('dropout owner needs its typed site and native destination authority')
        self.site, self.destinations = site, destinations
        self.pending = None

    def _retire(self, *values):
        if self.device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            return _device_data_leaves(values, allow_materialized_aliases=True)
        return values

    @torch.no_grad()
    def apply(self, value, frame, *, full_shape=None, row_start=0):
        if (not isinstance(frame, DenseDropoutFrame) or value.ndim != 2
                or value.dtype != self.site.dtype or value.device != self.device):
            raise ValueError('dropout value/frame differs from its owned BF16 matrix ABI')
        rows, columns = value.shape
        full_shape = tuple(value.shape) if full_shape is None else full_shape
        # Validate geometry even in eval mode. Do not silently admit malformed
        # physical buckets because dropout happens to be inactive.
        if (not isinstance(full_shape, tuple) or len(full_shape) != 2
                or any(type(x) is not int or x <= 0 for x in full_shape)
                or full_shape[1] != columns or type(row_start) is not int or row_start < 0
                or rows <= 0 or row_start+rows > full_shape[0]
                or math.prod(full_shape) >= 2**63):
            raise ValueError('dropout value slice differs from actual physical consumer geometry')
        if not frame.training:
            return value
        if self.device.type == 'xla' and (rows % 32 or columns % 32):
            raise ValueError('native dropout requires tiled actual geometry')
        if self.device.type == 'cpu':
            output = torch.empty_like(value)
        else:
            from .segmented_resident_engine import stream_initialized_input

            output = stream_initialized_input(
                'dense.dropout.output_zero', torch.zeros(value.shape, dtype=value.dtype), self.device)
        # A lazy projection sliced into N separate mask submissions otherwise
        # executes its complete upstream graph N times. Keep a single device
        # root. Every mask still uses its original row offset and frame.
        if self.device.type == 'xla' and rows > 32:
            value, = self._retire(value)
        output, = self._retire(output)
        for start in range(0, rows, 32):
            count = min(32, rows-start)
            mask = None
            if self.device.type == 'xla':
                from .native_splitmix_inputs import symbolic_splitmix_mask

                mask = symbolic_splitmix_mask(frame, self.site, full_shape=full_shape,
                    row_start=row_start+start, rows=count)
            if mask is None:
                mask = frame.binary_mask(self.site, full_shape=full_shape, row_start=row_start+start, rows=count)
            if self.device.type == 'cpu':
                # Same typed product in FW and BW, including signed zero.
                scaled = mask.div_(1-self.site.probability)
                output[start:start+count] = value[start:start+count]*scaled
            else:
                from tt_finetune.kernels.tt_lang_bf16_dropout_boundary import build_bf16_dropout_boundary
                source, mask = self._retire(value[start:start+count], mask.to(self.device))
                product = build_bf16_dropout_boundary(rows=count, columns=columns,
                    keep_scale_word=self.site.keep_scale_word)(source, mask,
                        self.destinations.buffer('dropout.'+self.site.identity, (count, columns)))
                product, = self._retire(product)
                output[start:start+count] = product
                output, = self._retire(output)
        return output

    def forward(self, value, frame, *, save_backward=True):
        if self.pending is not None:
            raise RuntimeError('dropout must consume its saved derivative before a new forward')
        result = self.apply(value, frame)
        if save_backward:
            self.pending = (frame, tuple(value.shape))
        return result

    def backward(self, gradient):
        if self.pending is None:
            raise RuntimeError('dropout backward requires its saved forward frame')
        frame, shape = self.pending
        if tuple(gradient.shape) != shape:
            raise ValueError('dropout derivative differs from its saved forward geometry')
        result = self.apply(gradient, frame)
        self.pending = None
        return result
