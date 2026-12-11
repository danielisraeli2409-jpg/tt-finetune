"""Candidate FP32 stochastic flattened MQA with fixed32 score tiles.

Unlike grouped-head GQA, dK/dV have ONE head-major H*S reduction and one
terminal pack. Compact K/V are read directly; there is no repeated KV arena,
query-only score slice, full coefficient mask, or model-name selection here.
Reuse the established native MMA/carry, softmax and ThreeFry primitives.
Construction/HOST tests grant no native/model/physical-peak acceptance.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path
import struct

import torch

from ..runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan
from .tt_lang_two_axis_phased_forward import MixedLoopForwardPlan
from .tt_lang_two_axis_phased_backward import MixedLoopBackwardPlan
from .tt_lang_two_axis_typed_attention import once

ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class FlattenedMQAGeometry(TwoAxisEagerPlan):
    def k_phase(self, role):
        from .interleaved_matmul_contract import interleaved_matmul_k_phase
        s, d, rows = self.tokens, self.dimension, self.heads*self.tokens
        original = dict(qk=(rows, d, s), pv=(rows, s, d), dp=(rows, d, s),
            dq=(rows, s, d), dk=(d, rows, s), dv=(s, rows, d))
        if role not in original:
            raise ValueError('flattened MQA requires its literal original matmul role')
        m, k, n = original[role]
        return interleaved_matmul_k_phase(rows=m, reduction=k, columns=n)


def _check(plan):
    g = plan.geometry
    if (type(g) is not FlattenedMQAGeometry or plan.qkv_dtype != torch.float32
            or not g.causal or g.window is not None
            or g.mask_fill != torch.finfo(torch.bfloat16).min
            or isinstance(plan.divisor, bool) or not isinstance(plan.divisor, (int, float))):
        raise ValueError('flattened stochastic owner requires actual FP32 causal MQA grammar')
    # The existing scalar validator rejects nonfinite/zero/out-of-range values.
    from .tt_lang_two_axis_canonical_score import CanonicalScorePhases
    CanonicalScorePhases((('div', plan.divisor, torch.float32),), 1)


def _tensor_divide_fifo(cb, divisor):
    # The actual FP32 tensor/tensor SDK contract uses iterative binary DIV,
    # not DIV_UNARY's reciprocal metadata/MUL approximation. Both use the
    # rounded FP32 divisor literal; they differ at irrational-scale adjoints.
    bits = struct.unpack('<I', struct.pack('<f', divisor))[0]
    return f'''    cb_wait_front({cb},1);compute_kernel_hw_startup({cb},{cb});
    copy_tile_to_dst_init_short({cb});tile_regs_acquire();copy_tile({cb},0,0);
    fill_tile_init();fill_tile_bitcast(1,{bits}u);
    div_binary_tile_init();div_binary_tile(0,1,0);
    tile_regs_commit();tile_regs_wait();cb_pop_front({cb},1);cb_reserve_back({cb},1);
    pack_reconfig_data_format({cb});pack_tile(0,{cb});
    tile_regs_release();cb_push_back({cb},1);
'''


def _score_epilogue(divisor):
    # Original order: QK -> FP32 DIV -> Boolean WHERE(F32-min) -> ADD of
    # positive-zero/BF16-min mask -> softmax. Do not fold WHERE+ADD into a
    # single -inf fill: even an allowed +0 add has signed-zero semantics.
    return ('    // FLATTENED_WHERE_ADD_SCORE_BEGIN\n'
        + _tensor_divide_fifo(3, divisor) + '''
    cb_wait_front(3,1);cb_wait_front(5,1);
    compute_kernel_hw_startup(3,21);copy_tile_to_dst_init_short(3);
    tile_regs_acquire();copy_tile(3,0,0);
    copy_tile_to_dst_init_short_with_dt(3,5);copy_tile(5,0,1);
    fill_tile_init();fill_tile_bitcast(2,0xff7fffffu);
    where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
    tile_regs_commit();cb_reserve_back(21,1);tile_regs_wait();
    pack_reconfig_data_format(21);pack_tile(0,21);
    tile_regs_release();cb_push_back(21,1);cb_pop_front(3,1);
    cb_wait_front(21,1);compute_kernel_hw_startup(21,4);
    copy_tile_to_dst_init_short(21);tile_regs_acquire();copy_tile(21,0,0);
    copy_tile_to_dst_init_short_with_dt(21,5);copy_tile(5,0,1);
    fill_tile_init();fill_tile(2,0.f);fill_tile_bitcast(3,0xff7f0000u);
    where_tile_init();where_tile<DataFormat::Float32>(1,2,3,1);
    add_binary_tile_init();add_binary_tile(0,1,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);cb_pop_front(21,1);cb_pop_front(5,1);
}

''')


def _replace_score(body, divisor):
    # A rendered parent may have changed CB21 into its old saved-score CB23;
    # replace the WHOLE marked helper, not selected numerical instructions.
    start = body.index('    // FLATTENED_WHERE_ADD_SCORE_BEGIN')
    end = body.index('template <PoolType kind', start)
    return body[:start]+_score_epilogue(divisor)+body[end:]


def _score_gradient(divisor):
    root = Path(__file__).parent
    prefix = (root/'cpp/two_axis_frozen_score_gradient.cpp').read_text().split(
        '    // The observed compiled frontend eliminates', 1)[0]
    prefix = once(prefix, 'cb_pop_front(23,1);', '')
    # Softmax VJP is first published as full FP32. Boolean VJP precedes DIV,
    # while the following ADD has identity VJP. Do not borrow floor-tie VJP.
    boolean = '''    cb_wait_front(20,1);cb_wait_front(23,1);
    compute_kernel_hw_startup(20,20);copy_tile_to_dst_init_short(20);
    tile_regs_acquire();copy_tile(20,0,0);
    copy_tile_to_dst_init_short_with_dt(20,23);copy_tile(23,0,1);
    fill_tile_init();fill_tile(2,0.f);where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
    tile_regs_commit();tile_regs_wait();cb_pop_front(20,1);cb_reserve_back(20,1);
    pack_reconfig_data_format(20);pack_tile(0,20);
    tile_regs_release();cb_push_back(20,1);cb_pop_front(23,1);
'''
    transfer = '''    cb_wait_front(20,1);compute_kernel_hw_startup(20,27);
    copy_tile_to_dst_init_short(20);tile_regs_acquire();copy_tile(20,0,0);
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);cb_pop_front(20,1);
}

'''
    return prefix+boolean+_tensor_divide_fifo(20, divisor)+transfer


class _MixedMQATemplate(MixedLoopForwardPlan):
    # Only the compact MQA subclass supplies actual-B K/V address and adjoint
    # ownership. Keep the distinct unqualified phased-MHA batch path closed.
    actual_batch_owned = True


def _identity(plan):
    return hashlib.sha256(json.dumps(dict(contract='FP32_flattened_MQA_joint_head_token_two_axis_v1',
        geometry=vars(plan.geometry), divisor=plan.divisor, probability=plan.probability,
        phase=getattr(plan, 'phase', 'forward'), program=plan.program(),
        inherited_rng_and_MMA=_MixedMQATemplate(plan.geometry, torch.float32, plan.probability).identity(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class FlattenedMQAForwardPlan(_MixedMQATemplate):
    divisor: float = 1.

    def __post_init__(self):
        super().__post_init__()
        _check(self)

    @property
    def kv_shape(self):
        return self.geometry.batch_size*self.geometry.tokens, self.geometry.dimension

    def program(self):
        p = super().program()
        reader = p['kernels'][0]
        body = reader['cpp_source']
        # Compact KV are shared by heads; query/statistic/RNG addresses retain
        # the actual full head-major row. No device repeat or cast is used.
        assert body.count('(group*st+ki)*dt+d') == 2
        body = body.replace('(group*st+ki)*dt+d',
            f'((group/{self.geometry.heads}u)*st+ki)*dt+d')
        body = once(body, 'bits[i]=permitted?0u:0xff7f0000u;',
            'bits[i]=permitted?0x3f800000u:0u;')
        reader['cpp_source'] = body
        compute = p['kernels'][1]
        body = compute['cpp_source']
        start = body.index('    // Distinct actual FP32 ADD mask boundary.')
        end = body.index('template <PoolType kind', start)
        compute['cpp_source'] = body[:start]+_score_epilogue(self.divisor)+body[end:]
        compute['kernel_config']['unpack_to_dest_modes'][21] = 'Fp32'
        return p

    def identity(self):
        return _identity(self)


@dataclass(frozen=True)
class FlattenedMQABackwardPlan(MixedLoopBackwardPlan):
    divisor: float = 1.

    def __post_init__(self):
        super().__post_init__()
        _check(self)

    @property
    def forward_plan(self):
        return FlattenedMQAForwardPlan(self.geometry, self.qkv_dtype, self.probability, self.divisor)

    @property
    def kv_shape(self):
        return self.geometry.batch_size*self.geometry.tokens, self.geometry.dimension

    def program(self):
        p = super().program()
        phase, h, b = self.phase_index, self.geometry.heads, self.geometry.batch_size
        reader = p['kernels'][0]
        body = reader['cpp_source']
        body = once(body, '))?0u:0xff7f0000u;', '))?0x3f800000u:0u;')
        if phase:
            marker = f'CircularBuffer mask(5),retained_key(22),dropout_mask({self.dropout_mask_cb});'
            body = once(body, marker, marker+'\n    CircularBuffer retained_mask(23);')
            body = once(body, '                mask.reserve_back(1);',
                '                mask.reserve_back(1);retained_mask.reserve_back(1);\n'
                '                volatile tt_l1_ptr uint32_t* second=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(retained_mask.get_write_ptr());')
            body = once(body, '                    first[i]=bits;',
                '                    first[i]=bits;second[i]=bits;')
            body = once(body, '                mask.push_back(1);',
                '                mask.push_back(1);retained_mask.push_back(1);')
        if phase == 2:
            body = once(body, 'group<bh;', f'group<{b}u;')
            body = once(body, 'inner<st;', f'inner<{h}u*st;')
            body = once(body, 'const uint32_t qi=(2==2)?inner:outer;',
                'const uint32_t qi=inner%st;')
            body = once(body, 'const uint32_t qrow=group*st+qi,krow=group*st+ki;',
                f'const uint32_t qrow=(group*{h}u+inner/st)*st+qi,krow=group*st+ki;')
            body = body.replace('rng_base,group,qi,ki', f'rng_base,group*{h}u+inner/st,qi,ki')
        else:
            body = once(body, 'const uint32_t qrow=group*st+qi,krow=group*st+ki;',
                f'const uint32_t qrow=group*st+qi,krow=(group/{h}u)*st+ki;')
        reader['cpp_source'] = body
        compute = p['kernels'][1]
        body = _replace_score(compute['cpp_source'], self.divisor)
        if phase:
            start = body.index('void score_gradient() {')
            end = body.index('template <uint32_t source,uint32_t output>', start)
            body = body[:start]+_score_gradient(self.divisor)+body[end:]
        if phase == 2:
            # ONE carry across the complete head-major query reduction per
            # example. Batch is an outer matrix dimension, never a reduction.
            body = once(body, f'group<{b*h}u;', f'group<{b}u;')
            body = once(body, 'inner<st;', f'inner<{h}u*st;')
            body = body.replace('reduction_index+1==st', f'reduction_index+1=={h}u*st')
            body = once(body, 'if (inner+1==st) {cb_wait_front(21,1);',
                f'if (inner+1=={h}u*st) {{cb_wait_front(21,1);')
            writer = p['kernels'][2]
            writer['cpp_source'] = once(writer['cpp_source'],
                f'tile<{b*h}u*{self.geometry.tokens//32}u*{self.geometry.dimension//32}u;',
                f'tile<{b}u*{self.geometry.tokens//32}u*{self.geometry.dimension//32}u;')
        compute['cpp_source'] = body
        compute['kernel_config']['unpack_to_dest_modes'][21] = 'Fp32'
        compute['kernel_config']['unpack_to_dest_modes'][23] = 'Fp32'
        return p

    def identity(self):
        return _identity(self)


def _initialize_compiler():
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator


def _register(plan, probe, entry, shapes, types, roles, invoke):
    identity = plan.identity()
    operation = tt_lang_operation(
        operation_id='tt_finetune.experimental.flattened_mqa_two_axis.'+identity,
        arg_roles=roles, version_tag=identity)(entry)
    operation.programs = [plan.program()]
    operation.source_geometry_identity = identity
    operation.physical_programs = operation.public_custom_calls = 1
    operation.artifact_format, operation.safe_default = 4, False

    @wraps(operation)
    def checked(*args):
        if (len(args) != len(shapes) or args[0].device.type != 'xla' or any(
                x.device != args[0].device or x.dtype != dtype or tuple(x.shape) != shape or x.requires_grad
                for x, shape, dtype in zip(args, shapes, types, strict=True))):
            raise ValueError('flattened two-axis changed compact KV, FP32 or RNG metadata ABI')
        return operation(*args)
    return checked


@lru_cache(maxsize=16)
def build_forward(plan):
    if type(plan) is not FlattenedMQAForwardPlan:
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

    shapes = [plan.vector_shape, plan.kv_shape, plan.kv_shape, (32, 32),
        plan.vector_shape, plan.statistics_shape, plan.statistics_shape]
    types = [torch.float32]*3+[torch.int32]+[torch.float32]*3
    return _register(plan, probe, entry, shapes, types, ('in',)*4+('out',)*3, invoke)


@lru_cache(maxsize=32)
def build_backward(plan):
    if type(plan) is not FlattenedMQABackwardPlan:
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
        plan.statistics_shape, plan.statistics_shape, (32, 32), plan.statistics_shape]
    types = [torch.float32]*6+[torch.int32, torch.float32]
    if plan.phase == 'dq':
        shapes.append(plan.vector_shape)
        types.append(torch.float32)
    elif plan.phase == 'dkdv':
        shapes.extend([plan.kv_shape, plan.kv_shape])
        types.extend([torch.float32]*2)
    return _register(plan, probe, entry, shapes, types, plan.arg_roles, invoke)
