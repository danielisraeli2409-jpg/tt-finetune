"""Actual finite additive-mask words, not an inferred dtype-min replacement.

Some real producers round a different floating dtype's floor into the actual
mask dtype. Retain the literal words that reached attention; do not infer their
source dtype or silently replace addition with Boolean overwrite. This new
authority is additive-only. Legacy where/add-maximum contracts stay unchanged.
Construction is NOT proof of an actual decoder consumer or native acceptance.
"""
from dataclasses import dataclass
import hashlib
import math

import torch

from .dense_eager_mask import DenseEagerMaskContract


def _literal_words(value, dtype):
    literal = torch.tensor(value, dtype=dtype)
    return literal.reshape(1).view(torch.uint8).numpy().tobytes()


@dataclass(frozen=True)
class DenseObservedAdditiveMaskContract(DenseEagerMaskContract):
    fill_sha256: str = ''

    def __post_init__(self):
        if (self.score_mask_operation != 'additive' or self.clamp_min is not None
                or self.mask_dtype not in (torch.bfloat16, torch.float32)
                or isinstance(self.mask_fill, bool) or not isinstance(self.mask_fill, (int, float))
                or not math.isfinite(self.mask_fill) or self.mask_fill >= 0
                or float(torch.tensor(self.mask_fill, dtype=self.mask_dtype)) != self.mask_fill
                or type(self.table_tokens) is not int or self.table_tokens < 2
                or self.window is not None and (type(self.window) is not int or self.window <= 0)
                or any(not isinstance(value, str) or len(value) != 64
                       or any(character not in '0123456789abcdef' for character in value)
                       for value in (self.table_sha256, self.producer_sha256, self.fill_sha256))
                or hashlib.sha256(_literal_words(self.mask_fill, self.mask_dtype)).hexdigest() != self.fill_sha256):
            raise ValueError('observed additive mask requires its actual finite literal words and full producer authority')

    def require_geometry(self, *, tokens, expected_window):
        super().require_geometry(tokens=tokens, expected_window=expected_window)
        if tokens != self.table_tokens:
            raise ValueError('observed additive mask requires its complete actual physical bucket')

    def shares_frozen_semantics(self, other):
        return (isinstance(other, DenseObservedAdditiveMaskContract)
            and self.fill_sha256 == other.fill_sha256 and super().shares_frozen_semantics(other))

    def provenance(self):
        return dict(super().provenance(), fill_authority='actual_full_physical_mask_words',
            fill_sha256=self.fill_sha256, fill_words_hex=_literal_words(self.mask_fill, self.mask_dtype).hex(),
            literal_source_dtype='UNKNOWN', native_literal_mask_accepted=False)


def observe_full_finite_additive_mask(mask, *, tokens, expected_window, producer_sha256):
    """Validate EVERY word in bounded chunks, including allowed positive zeros.

    A tiny prefix identifies the candidate fill only; all blocked words must
    match it and all allowed words must be +zero across the complete geometry.
    The caller separately proves one actual addition, dtype/order and the full
    consumer geometry. No evolving tensor computation is performed on host.
    """
    if (type(tokens) is not int or tokens < 2 or not isinstance(mask, torch.Tensor)
            or mask.device.type != 'cpu' or mask.requires_grad
            or mask.dtype not in (torch.bfloat16, torch.float32)
            or tuple(mask.shape) != (1, 1, tokens, tokens)
            or expected_window is not None and (type(expected_window) is not int or expected_window <= 0)):
        raise ValueError('observed additive mask requires full unpadded B1 CPU physical geometry')
    fill = float(mask[0, 0, 0, 1])  # Always a blocked future token, even for a local band.
    if not math.isfinite(fill) or fill >= 0:
        raise ValueError('actual full external mask requires a uniform finite negative literal')
    matrix = mask.reshape(tokens, tokens)
    keys = torch.arange(tokens).unsqueeze(0)
    checksum = hashlib.sha256()
    for start in range(0, tokens, 128):
        stop = min(tokens, start+128)
        rows = torch.arange(start, stop).unsqueeze(1)
        allowed = keys <= rows
        if expected_window is not None:
            allowed = allowed & (keys > rows-expected_window)
        expected = torch.zeros(stop-start, tokens, dtype=mask.dtype).masked_fill(~allowed, fill)
        actual = matrix[start:stop].contiguous()
        if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
            raise ValueError('actual full external mask is not the observed finite-literal causal/local band')
        checksum.update(actual.view(torch.uint8).numpy().tobytes())
    return DenseObservedAdditiveMaskContract(expected_window, tokens, checksum.hexdigest(), fill,
        score_mask_operation='additive', mask_dtype=mask.dtype, producer_sha256=producer_sha256,
        mask_after_phase=0, fill_sha256=hashlib.sha256(_literal_words(fill, mask.dtype)).hexdigest())
