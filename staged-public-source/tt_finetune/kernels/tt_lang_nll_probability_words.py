"""Raw BF16 probability relay; no exponential or reduction arithmetic.

Reuse the existing qualified NoC page-copy construction with separate storage,
NOT the rejected same-storage/independent-CB-counter alias experiment. The
caller must separately qualify its changed loss/VJP lifetime and exact words.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import inspect
import json
from pathlib import Path

import torch

from .tt_lang_program_composition import make_serialized_page_copy_bitwise


@dataclass(frozen=True)
class NLLProbabilityWordsPlan:
    rows: int
    vocabulary_size: int

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in (self.rows, self.vocabulary_size)):
            raise ValueError('probability word relay requires positive actual BF16 matrix geometry')
        if self.total_pages >= 2**32:
            raise ValueError('probability word relay exceeds its UINT32 physical page addressing')

    @property
    def shape(self):
        return self.rows, self.vocabulary_size

    @property
    def physical_shape(self):
        return (self.rows + 31)//32*32, (self.vocabulary_size + 31)//32*32

    @property
    def total_pages(self):
        rows, columns = self.physical_shape
        return rows//32 * (columns//32)

    @property
    def pages_per_core(self):
        return (self.total_pages + 109)//110

    def program(self, template):
        return make_serialized_page_copy_bitwise(template, total_pages=self.total_pages,
            column_tiles=self.pages_per_core, source_page_offset=0, tile_bytes=2048)

    def identity(self):
        from .tt_lang_owner_aligned_copy import build_tt_lang_owner_aligned_copy
        # An immutable overlay contains only changed files. Resolve unchanged
        # dependencies from their actual imported definitions, not nonexistent
        # siblings of this new overlay module. Hash bytes, never path names.
        page_copy_source = Path(inspect.getfile(make_serialized_page_copy_bitwise))
        owner_copy_source = Path(inspect.getfile(inspect.unwrap(build_tt_lang_owner_aligned_copy)))
        return hashlib.sha256(json.dumps(dict(contract='BF16_probability_raw_NoC_words_separate_destination_v1',
            geometry=vars(self), physical_shape=self.physical_shape, pages_per_core=self.pages_per_core,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            page_copy_dependency_sha256=hashlib.sha256(page_copy_source.read_bytes()).hexdigest(),
            owner_aligned_dependency_sha256=hashlib.sha256(owner_copy_source.read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_nll_probability_words(plan):
    if type(plan) is not NLLProbabilityWordsPlan:
        raise ValueError('probability word relay requires its explicit physical plan')
    from tt_torch.tt_lang import tt_lang_operation, _serialize_compiled_operation
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_owner_aligned_copy import build_tt_lang_owner_aligned_copy
    from .tt_lang_program_composition import compiled_ttl_program

    base = build_tt_lang_owner_aligned_copy(rows=plan.physical_shape[0], columns=plan.physical_shape[1])
    probe = base._ttl_program
    identity = plan.identity()

    def invoke(source, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(source, output)
        compiled = compiled_ttl_program(probe)
        template = json.loads(_serialize_compiled_operation(compiled).decode('utf-8'))
        program = plan.program(template)
        compiled.num_tensors = 2
        compiled.program_sequence = [program]
        compiled.internal_tensors = []
        return result

    operation = tt_lang_operation(operation_id='tt_finetune.experimental.public_nll_probability_words.'+identity,
        arg_roles=('in', 'out'), version_tag=identity)(invoke)

    @wraps(operation)
    def checked(source, output):
        if (source is output or not all(isinstance(value, torch.Tensor) for value in (source, output))
                or source.device.type != 'xla' or output.device != source.device
                or source.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
                or tuple(source.shape) != plan.shape or tuple(output.shape) != plan.shape):
            raise ValueError('probability word relay requires distinct matching BF16/XLA matrix arguments')
        return operation(source, output)

    checked.source_geometry_identity = identity
    checked.physical_programs = checked.public_custom_calls = 1
    checked.artifact_format = 4
    checked.safe_default = False
    checked.no_compute_unpack_pack_or_arithmetic = True
    checked.plan = plan
    return checked
