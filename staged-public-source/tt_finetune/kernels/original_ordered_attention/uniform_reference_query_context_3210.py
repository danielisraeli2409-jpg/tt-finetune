"""Separate physical query ownership from the qualified reduction context.

Changing physical M must not ask the TTNN selector for a different K phase.
Only independent statistics/correction/dQ rows are represented here. A mixed
tail context requires explicit per-row variants; it is not silently averaged.
"""
from dataclasses import dataclass
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry

ROLES=('qk','pv','dp','dq','dk','dv')


@dataclass(frozen=True)
class UniformReferenceQueryContext(QueryChunkGeometry):
    reference_query_tokens:int=128

    def __post_init__(self):
        super().__post_init__()
        if (type(self.reference_query_tokens)is not int or self.reference_query_tokens<=0 or self.reference_query_tokens%32 or
                self.query_start!=0 or self.query_tokens!=self.tokens):
            raise ValueError('WHOLE_QUERY_CONTEXT_REQUIRES_FULL_SPAN_AND_EXPLICIT_TILED_REFERENCE_GROUP')
        if len(set(self.reference_signatures()))!=1:
            raise ValueError('COALESCING_CAPABILITY_GAP:MIXED_QUALIFIED_QUERY_K_PHASE_CONTEXTS;USE_EXISTING_QUERY_GROUPS')

    def reference_signatures(self):
        result=[]
        for start in range(0,self.tokens,self.reference_query_tokens):
            g=QueryChunkGeometry(self.batch_size,self.heads,self.tokens,self.dimension,
                causal=self.causal,window=self.window,mask_fill=self.mask_fill,
                query_tokens=min(self.reference_query_tokens,self.tokens-start),query_start=start,score_scale=self.score_scale)
            result.append(tuple(g.k_phase(role)for role in ROLES))
        return tuple(result)

    def k_phase(self,role):
        if role not in ROLES:
            raise ValueError('UNKNOWN_QUERY_REFERENCE_ROLE')
        return self.reference_signatures()[0][ROLES.index(role)]


def independent_backward(geometry,phase):
    # The inherited generator renders unused DK/DV helper constants even for
    # row correction and dQ. Supply their reference fields above, but never
    # expose a coalesced DK/DV owner through this execution factory.
    if not isinstance(geometry,UniformReferenceQueryContext) or phase not in ('row_correction','dq'):
        raise ValueError('COALESCED_QUERY_OWNER_DOES_NOT_QUALIFY_DKDV_REDUCTIONS')
    from .query_reader_invariant_L1_3111 import ReaderTransportBackward
    return ReaderTransportBackward(geometry,phase)
