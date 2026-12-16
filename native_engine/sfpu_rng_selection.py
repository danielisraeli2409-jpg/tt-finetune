"""Compose the original pairing proof and word-qualified SFPU recognizers."""

from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
import re

from native_engine.original_optimizer_loader import original_module


def _unrolled_pair(kernels):
    """Re-establish the same paired-word proof for the unrolled producer.

    Only the recognizer receives the loop spelling. Neither image nor metadata
    is rewritten until the original SFPU pass checks its entire descriptor.
    """
    reader = kernels[0]['source']
    prefix = '#include "api/dataflow/dataflow_api.h"\n'
    if not reader.removeprefix(prefix).startswith('// Explicit ThreeFry2x32-20,'):
        return None
    geometry = re.search(r'constexpr uint32_t rows = (\d+), columns = (\d+), jobs = (\d+);', reader)
    if not geometry:
        return None
    rows, columns, jobs = map(int, geometry.groups())
    from tt_finetune.kernels import tt_lang_threefry_uniform as uniform

    # Bind the audited unrolling, including both output lanes and the counter
    # carry. A future change to the emitter must prove equivalence afresh.
    cpp = Path(uniform.__file__).with_name('cpp')
    if (sha256((cpp / 'threefry_uniform_reader.cpp').read_bytes()).hexdigest()
            != 'db5663fe2dabad99cf58d8fafff1de822ada0eb6b3ba2a2bf93c8a3bdc3727c6'
            or sha256((cpp / 'threefry_uniform_writer.cpp').read_bytes()).hexdigest()
            != '1361da4072a8266403f8b99b707396b0141eed5d807704a2a3b1b80e72115a90'):
        return None
    try:
        emitted = uniform.threefry_uniform_sources(rows=rows, columns=columns, writer_indices=(2, 1))
    except ValueError:
        return None

    def mantissa(source):
        if '(word & 0xffu) >> 1' in reader:
            return source.replace('word >> 9', '(word & 0xffu) >> 1').replace('top + 104u', 'top + 120u')
        return source

    if (reader.removeprefix(prefix) != mantissa(emitted['reader'])
            or kernels[2]['source'].removeprefix(prefix) != emitted['writer']):
        return None
    parent = original_module("prepare_sfpu_model_rng_6198").parent
    literal = mantissa((parent.S / 'tt_finetune/kernels/cpp/threefry_uniform_reader.cpp').read_text())
    for key, value in dict(ROWS=rows, COLUMNS=columns, JOBS=jobs,
                           JOBS_PER_CORE=(jobs + 109) // 110, STATE_INPUT_SLOT=0).items():
        literal = literal.replace('@' + key + '@', str(value))
    return parent.paired(literal)


def recognize(operation, *, recognize_paired=None):
    if recognize_paired is None:
        recognize_paired = original_module("prepare_sfpu_model_rng_6198").parent.recognize
    spec = recognize_paired(operation)
    if spec is not None or operation['type_type'] != 'GenericOp':
        return spec
    kernels = operation['type']['program']['kernels']
    if len(kernels) != 3:
        return None
    try:
        normalized = original_module("prepare_paired_threefry_738").paired(kernels[0]['source'])
    except AssertionError:
        # Pairing's literal geometry/coordinate preconditions were not met.
        return None
    if normalized is None:
        normalized = _unrolled_pair(kernels)
    if normalized is None:
        return None
    candidate = deepcopy(operation)
    candidate['type']['program']['kernels'][0]['source'] = normalized[0]
    return recognize_paired(candidate)


if __name__ == '__main__':
    original = original_module("prepare_sfpu_model_rng_6198")
    original.parent.recognize = partial(recognize, recognize_paired=original.parent.recognize)
    original.parent.__file__ = __file__
    original.parent.main()
