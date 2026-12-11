"""Typed original-ordinal FP32 two-axis attention programs.

Reuse the unchanged flattened MMA/score/softmax/carry grammar. Replace ONLY
the stochastic-input representation with the actual ordinal CPU MT stream
and a single FP32 coefficient product. No changes to existing reference/numerical owners.
Native/component/public/model/complete peak gates are distinct and PENDING.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from functools import lru_cache

import torch
from tt_finetune.kernels import tt_lang_two_axis_flattened_mqa as parent
from tt_finetune.kernels.tt_lang_two_axis_phased_forward import dropout_fragment
from tt_finetune.kernels.tt_lang_two_axis_phased_backward import inplace_dropout
from tt_finetune.kernels.tt_lang_two_axis_typed_attention import once
from tt_finetune.runtime.dense_ordinal_probability_tiles import OrdinalProbabilityGeometry

HEADER = Path(parent.__file__).with_name('cpp')/'ordinal_probability_tile.h'


def coefficient_product(value, coefficient, output):
    # The actual lifted-input grammar is P * coefficient, not the phased
    # API's separately published P * Boolean followed by scalar multiplication.
    inplace = value == output
    release = f'cb_pop_front({value},1);cb_pop_front({coefficient},1);'
    return f'''    cb_wait_front({value},1);cb_wait_front({coefficient},1);
    unary_op_init_common({value},{output});tile_regs_acquire();
    copy_tile_to_dst_init_short({value});copy_tile({value},0,0);
    copy_tile_to_dst_init_short_with_dt({value},{coefficient});copy_tile({coefficient},0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
    tile_regs_commit();tile_regs_wait();
    {release if inplace else ''}
    cb_reserve_back({output},1);pack_reconfig_data_format({output});pack_tile(0,{output});
    tile_regs_release();cb_push_back({output},1);
    {'' if inplace else release}
'''


def specialize_reader(plan, source, *, phase=None):
    start = source.index('static inline uint32_t rotate_left(')
    end = source.index('\nvoid kernel_main()', start)
    source = source[:start]+HEADER.read_text()+'\n'+source[end:]
    if phase is None:
        start = source.index('    CircularBuffer state(25),dropout_mask(22);state.reserve_back(1);')
        end = source.index('    state.pop_front(1);', start)+len('    state.pop_front(1);')
        source = source[:start]+'    CircularBuffer ordinal_state(25),dropout_mask(22);\n'+source[end:]
    else:
        start = source.index('    // Reader-only pre-pair raw scratch.')
        marker = '    const uint64_t rng_base=uint64_t(metadata[2])|(uint64_t(metadata[3])<<32);'
        end = source.index(marker, start)+len(marker)
        source = source[:start]+f'    CircularBuffer ordinal_state({31 if phase == 0 else 18});\n'+source[end:]
        if phase:
            source = once(source, '    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<18,ckernel::PoolType::SUM,ckernel::ReduceDim::REDUCE_ROW>();', '')
    geometry = OrdinalProbabilityGeometry(plan.geometry.heads, plan.geometry.tokens,
        plan.probability, batch_size=plan.geometry.batch_size)
    pattern = r'prepare_dropout\(dropout_mask,rng_k0,rng_k1,rng_base,([^;\n]+),qi,ki\);'
    def replace(match):
        head = match.group(1)
        return (f'prepare_ordinal_probability(dropout_mask,ordinal_state,noc,rng_state,({head})*st+qi,ki,'
            f'{geometry.tokens}u,{geometry.keep_threshold}u,{geometry.gain_bits}u,{str(plan.training).lower()});')
    source, count = re.subn(pattern, replace, source)
    assert count == (2 if phase == 2 else 1)
    assert 'prepare_dropout(' not in source and 'threefry(' not in source and 'rng_k0' not in source
    return source


def identity(plan):
    return hashlib.sha256(json.dumps(dict(contract='ordinal_FP32_lifted_input_flattened_MQA_two_axis_candidate_v1',
        geometry=vars(plan.geometry), p=plan.probability, divisor=plan.divisor, training=plan.training,
        phase=getattr(plan, 'phase', 'forward'), program=plan.program(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        unchanged_parent_sha256=hashlib.sha256(Path(parent.__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class OrdinalMQAForwardPlan(parent.FlattenedMQAForwardPlan):
    training: bool = True

    def __post_init__(self):
        super().__post_init__()
        if type(self.training) is not bool:
            raise ValueError('ordinal attention needs explicit training mode')

    @property
    def seed_shape(self):
        return OrdinalProbabilityGeometry(self.geometry.heads, self.geometry.tokens,
            self.probability, batch_size=self.geometry.batch_size).metadata_shape

    def program(self):
        value = super().program()
        reader, compute = value['kernels'][:2]
        reader['cpp_source'] = specialize_reader(self, reader['cpp_source'])
        compute['cpp_source'] = once(compute['cpp_source'], dropout_fragment(13, 22, 23, 24, self.probability),
            coefficient_product(13, 22, 24))
        return value

    def identity(self):
        return identity(self)


@dataclass(frozen=True)
class OrdinalMQABackwardPlan(parent.FlattenedMQABackwardPlan):
    training: bool = True

    def __post_init__(self):
        super().__post_init__()
        if type(self.training) is not bool:
            raise ValueError('ordinal attention needs explicit training mode')

    @property
    def forward_plan(self):
        # Intermediate source-template dependency ONLY. Parent rendering uses
        # its helper boundaries; every RNG instruction is replaced below.
        # The emitted program never executes phased/ThreeFry coefficients.
        return parent.FlattenedMQAForwardPlan(self.geometry, self.qkv_dtype, self.probability, self.divisor)

    @property
    def seed_shape(self):
        return OrdinalProbabilityGeometry(self.geometry.heads, self.geometry.tokens,
            self.probability, batch_size=self.geometry.batch_size).metadata_shape

    def cbs(self):
        rows = super().cbs()
        # Row correction31 is otherwise dormant. Adjoint phases no longer
        # need the row-SUM scaler18; the saved correction is an input tensor.
        # Reuse ONE unused page, not a 33rd CB or simultaneous FIFO producer.
        rows[31 if self.phase_index == 0 else 18]['data_format'] = 'Int32'
        return rows

    def program(self):
        value = super().program()
        phase = self.phase_index
        reader, compute = value['kernels'][:2]
        reader['cpp_source'] = specialize_reader(self, reader['cpp_source'], phase=phase)
        body = compute['cpp_source']
        if phase:
            body = once(body, '    cb_wait_front(18,1);', '')
            body = once(body, '    cb_pop_front(18,1);', '')
        temporary = 27 if phase == 0 else 20
        body = once(body, inplace_dropout(24, self.dropout_mask_cb, temporary, self.probability),
            coefficient_product(24, self.dropout_mask_cb, 24))
        if phase == 2:
            body = once(body, inplace_dropout(13, self.dropout_mask_cb, temporary, self.probability),
                coefficient_product(13, self.dropout_mask_cb, 13))
        compute['cpp_source'] = body
        return value

    def identity(self):
        return identity(self)



# Share only the literal native registration mechanism; builders below retain
# explicit argument lists and validate the actual linear MT-input shape.
ttl = None
_register = parent._register


def _initialize_compiler():
    global ttl
    parent._initialize_compiler()
    ttl = parent.ttl


@lru_cache(maxsize=16)
def build_forward(plan):
    if type(plan) is not OrdinalMQAForwardPlan:
        raise ValueError('explicit flattened MQA forward plan required')
    _initialize_compiler()
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1, 1))
    def probe(q, k, v, state, out, mx, iv):
        src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
        dst = ttl.make_dataflow_buffer_like(out, shape=(1, 1))
        maxima = ttl.make_dataflow_buffer_like(mx, shape=(1, 1))
        inverses = ttl.make_dataflow_buffer_like(iv, shape=(1, 1))

        @ttl.datamovement()
        def read():
            with src.reserve() as value:
                transaction = ttl.copy(q[0:1, 0:1], value)
                transaction.wait()

        @ttl.compute()
        def compute():
            with src.wait() as value:
                with dst.reserve() as result:
                    result.store(value)
                with maxima.reserve() as result:
                    result.store(value)
                with inverses.reserve() as result:
                    result.store(value)

        @ttl.datamovement()
        def write():
            with dst.wait() as value:
                transaction = ttl.copy(value, out[0:1, 0:1])
                transaction.wait()
            with maxima.wait() as value:
                transaction = ttl.copy(value, mx[0:1, 0:1])
                transaction.wait()
            with inverses.wait() as value:
                transaction = ttl.copy(value, iv[0:1, 0:1])
                transaction.wait()

    program = plan.program()

    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(*args)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = len(args)
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result

    def entry(q, k, v, state, out, mx, iv):
        return invoke(q, k, v, state, out, mx, iv)

    shapes = [plan.vector_shape, plan.kv_shape, plan.kv_shape, plan.seed_shape,
        plan.vector_shape, plan.statistics_shape, plan.statistics_shape]
    types = [torch.float32]*3+[torch.int32]+[torch.float32]*3
    return _register(plan, probe, entry, shapes, types, ('in',)*4+('out',)*3, invoke)


@lru_cache(maxsize=32)
def build_backward(plan):
    if type(plan) is not OrdinalMQABackwardPlan:
        raise ValueError('explicit flattened MQA backward phase required')
    _initialize_compiler()
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    if plan.phase == 'row_correction':
        @ttl.operation(grid=(1, 1))
        def probe(q, k, v, dy, mx, iv, state, c):
            src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
            dst = ttl.make_dataflow_buffer_like(c, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with src.reserve() as value:
                    transaction = ttl.copy(q[0:1, 0:1], value)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with src.wait() as value:
                    with dst.reserve() as result:
                        result.store(value)

            @ttl.datamovement()
            def write():
                with dst.wait() as value:
                    transaction = ttl.copy(value, c[0:1, 0:1])
                    transaction.wait()

        def entry(q, k, v, dy, mx, iv, state, c):
            return invoke(q, k, v, dy, mx, iv, state, c)
    elif plan.phase == 'dq':
        @ttl.operation(grid=(1, 1))
        def probe(q, k, v, dy, mx, iv, state, c, dq):
            src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
            dst = ttl.make_dataflow_buffer_like(dq, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with src.reserve() as value:
                    transaction = ttl.copy(q[0:1, 0:1], value)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with src.wait() as value:
                    with dst.reserve() as result:
                        result.store(value)

            @ttl.datamovement()
            def write():
                with dst.wait() as value:
                    transaction = ttl.copy(value, dq[0:1, 0:1])
                    transaction.wait()

        def entry(q, k, v, dy, mx, iv, state, c, dq):
            return invoke(q, k, v, dy, mx, iv, state, c, dq)
    else:
        @ttl.operation(grid=(1, 1))
        def probe(q, k, v, dy, mx, iv, state, c, dk, dv):
            src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
            key = ttl.make_dataflow_buffer_like(dk, shape=(1, 1))
            value = ttl.make_dataflow_buffer_like(dv, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with src.reserve() as tile:
                    transaction = ttl.copy(q[0:1, 0:1], tile)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with src.wait() as tile:
                    with key.reserve() as result:
                        result.store(tile)
                    with value.reserve() as result:
                        result.store(tile)

            @ttl.datamovement()
            def write():
                with key.wait() as tile:
                    transaction = ttl.copy(tile, dk[0:1, 0:1])
                    transaction.wait()
                with value.wait() as tile:
                    transaction = ttl.copy(tile, dv[0:1, 0:1])
                    transaction.wait()

        def entry(q, k, v, dy, mx, iv, state, c, dk, dv):
            return invoke(q, k, v, dy, mx, iv, state, c, dk, dv)
    program = plan.program()

    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(*args)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = len(args)
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result

    shapes = [plan.vector_shape, plan.kv_shape, plan.kv_shape, plan.vector_shape,
        plan.statistics_shape, plan.statistics_shape, plan.seed_shape, plan.statistics_shape]
    types = [torch.float32]*6+[torch.int32, torch.float32]
    if plan.phase == 'dq':
        shapes.append(plan.vector_shape)
        types.append(torch.float32)
    elif plan.phase == 'dkdv':
        shapes.extend([plan.kv_shape, plan.kv_shape])
        types.extend([torch.float32]*2)
    return _register(plan, probe, entry, shapes, types, plan.arg_roles, invoke)

