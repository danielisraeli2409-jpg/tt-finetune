"""Unrouted observed positive-zero SDK mask transport, not a new oracle.

The existing negative-zero mask contract is intentionally unchanged. Hash the
entire actual mask with O(S) host scratch, and generate only a bounded L1 tile.
This file has no model-name or sequence-specific dispatch.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

from tt_finetune.kernels.tt_lang_finite_mask_probability import FiniteCausalPattern
from tt_finetune.kernels.tt_lang_sdk_finite_mask_forward import SDKFiniteForwardPlan


@dataclass(frozen=True)
class PositiveZeroFinitePattern(FiniteCausalPattern):
    def __post_init__(self):
        super().__post_init__()
        if self.dtype!='bfloat16':raise ValueError('this SDK contract requires an actual BF16 additive mask')

    def hash_words(self):
        zero,floor=struct.pack('<H',0),struct.pack('<H',0xff7f)
        digest=hashlib.sha256()
        for row in range(self.tokens):
            digest.update(zero*(row+1));digest.update(floor*(self.tokens-row-1))
        return digest.hexdigest()

    def tile_fp32_words(self,query_tile,key_tile,*,face_order=True):
        return tuple(0 if x==0x80000000 else x for x in
            super().tile_fp32_words(query_tile,key_tile,face_order=face_order))

    def provenance(self):
        value=super().provenance()
        value.update(contract='observed_finite_BF16_min_POSITIVE_zero_causal_tiles_candidate_v1',
            permitted_fp32_bits=0,numerical_accepted=False)
        return value


@dataclass(frozen=True)
class PositiveZeroSDKPlan(SDKFiniteForwardPlan):
    def __post_init__(self):
        super().__post_init__()
        if type(self.pattern) is not PositiveZeroFinitePattern:
            raise ValueError('positive-zero SDK plan requires its exact observed word pattern')

    def _source(self,role,dependencies):
        body=super()._source(role,dependencies)
        if role=='reader':
            old='kc<=qr ? 0x8000u : 0xff7fu;'
            if body.count(old)!=1:raise ValueError('bounded SDK mask generator changed')
            body=body.replace(old,'kc<=qr ? 0u : 0xff7fu;',1)
        return body

    def identity(self):
        parent=super().identity()
        return hashlib.sha256((parent+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
