"""Bounded composition of three unchanged split-root attention adjoint programs.

Compact per-program tensor tables preserve CPP and CB bytes literally. The
row-correction destination remains an explicit sequence-linear FP32 operand;
there are no private allocations, new arithmetic, asynchronous fences or trace.
"""
import copy
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch
from tt_finetune.kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan
from tt_finetune.kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityBackwardPlan

ttl = None

CONTRACT = 'unchanged_split_root_three_phase_backward_sequence_v1'


def backward_sequence_programs(correction, key, dkdv):
    if (not isinstance(correction, FP32ProbabilityBackwardPlan)
            or not isinstance(key, SeparateKeyDQPlan)
            or not isinstance(dkdv, FP32ProbabilityBackwardPlan)
            or correction.phase != 'row_correction' or dkdv.phase != 'dkdv'
            or not correction.geometry == key.source.geometry == dkdv.geometry
            or not correction.mask_operation == key.source.mask_operation == dkdv.mask_operation):
        raise ValueError('sequence requires the same typed FP32 correction/separate-key/dKdV contract')
    from tt_finetune.kernels.tt_lang_program_composition import serialized_child_tensor_ids
    result = []
    for plan, mapping in ((correction, list(range(6)) + [7]), (key, list(range(6)) + [7, 6, 8]),
                          (dkdv, list(range(6)) + [7, 9, 10])):
        original = plan.program()
        actual = {i for kernel in original['kernels'] for i in kernel['tensor_indices']}
        assert actual == set(range(len(mapping)))
        symbolic = serialized_child_tensor_ids(original)
        if symbolic != actual:
            # The existing phase-0 writer contains preprocessor-dead dQ/dKdV
            # branches. Its independently qualified physical ABI is seven,
            # not nine tensors; retain that literal source and ABI intact.
            assert plan is correction and symbolic - actual == {7, 8}
            assert '#if 0 == 0' in original['kernels'][2]['cpp_source']
        assert original['num_tensors'] == len(mapping) and 'operand_indices' not in original
        child = copy.deepcopy(original)
        # These existing plans already use a compact dense ABI. Attach the
        # standard v4 parent binding without even normalizing CPP whitespace.
        child['operand_indices'] = mapping
        assert {k: v for k, v in child.items() if k != 'operand_indices'} == original
        result.append(child)
    return result


@lru_cache(maxsize=32)
def build_streamed_fp32_backward_sequence(correction, key, dkdv):
    children = backward_sequence_programs(correction, key, dkdv)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    last = children[0]['core_range']['end']
    grid = tuple(n + 1 for n in last)
    identity = hashlib.sha256(json.dumps(dict(
        contract=CONTRACT, correction=correction.identity(), key=key.identity(), dkdv=dkdv.identity(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()

    @ttl.operation(grid=grid)
    def probe(q, k, v, dy, mx, iv, original_key, c, dq, dk, dv):
        src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
        a = ttl.make_dataflow_buffer_like(c, shape=(1, 1))
        b = ttl.make_dataflow_buffer_like(dq, shape=(1, 1))
        e = ttl.make_dataflow_buffer_like(dk, shape=(1, 1))
        f = ttl.make_dataflow_buffer_like(dv, shape=(1, 1))

        @ttl.datamovement()
        def read():
            with src.reserve() as x:
                tx = ttl.copy(q[0:1, 0:1], x)
                tx.wait()

        @ttl.compute()
        def compute():
            with src.wait() as x:
                with a.reserve() as y:
                    y.store(x)
                with b.reserve() as y:
                    y.store(x)
                with e.reserve() as y:
                    y.store(x)
                with f.reserve() as y:
                    y.store(x)

        @ttl.datamovement()
        def write():
            with a.wait() as x:
                tx = ttl.copy(x, c[0:1, 0:1])
                tx.wait()
            with b.wait() as x:
                tx = ttl.copy(x, dq[0:1, 0:1])
                tx.wait()
            with e.wait() as x:
                tx = ttl.copy(x, dk[0:1, 0:1])
                tx.wait()
            with f.wait() as x:
                tx = ttl.copy(x, dv[0:1, 0:1])
                tx.wait()

    @tt_lang_operation(operation_id='tt_finetune.experimental.' + CONTRACT + '.' + identity,
                       arg_roles=('in',) * 7 + ('out',) * 4, version_tag=identity)
    def operation(q, k, v, dy, mx, iv, original_key, c, dq, dk, dv):
        _clear_ttl_compile_wrapper_cache(probe)
        value = probe(q, k, v, dy, mx, iv, original_key, c, dq, dk, dv)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = 11
        compiled.program_sequence = children
        compiled.internal_tensors = []
        return value

    shapes = ([correction.vector_shape] * 4 + [correction.statistics_shape] * 2
              + [key.original_key_shape, correction.statistics_shape] + [correction.vector_shape] * 3)

    @wraps(operation)
    def checked(*args):
        if (len(args) != 11 or args[0].device.type != 'xla' or any(
                t.device != args[0].device or t.dtype != torch.float32 or tuple(t.shape) != shape
                for t, shape in zip(args, shapes, strict=True))):
            raise ValueError('three-phase adjoint sequence changed its FP32 compact-key ABI')
        return operation(*args)

    checked.programs = children
    checked.source_geometry_identity = identity
    checked.physical_programs, checked.public_custom_calls = 3, 1
    checked.artifact_format, checked.safe_default, checked._ttl_program = 4, False, probe
    return checked

