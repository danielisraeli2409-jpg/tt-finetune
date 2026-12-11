"""Literal Original-TT BF16 softcap with complete bounded two-axis FW/BW.

Component-qualified scalar/tanh/mask and literal pow/sub/mul adjoint; public
model acceptance remains source-scoped qualification, not a constructor flag.
Both attention axes are32. Preserve ordered whole-geometry MMA carries, FP32
softmax and compact statistics. No external prototype imports or reference edits.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
import math
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages
import struct

import torch

from tt_finetune.kernels import tt_lang_two_axis_bf16_score as dependency
from tt_finetune.kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from tt_finetune.kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan, PHASES
from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
from .tt_lang_two_axis_output_schedule import grid, scheduled_program
from tt_finetune.runtime.dense_softcap_attention import _require_steps

CONTRACT = 'literal_original_tt_bf16_softcap_two_axis_native_v1'
ttl = None
tt_lang_operation = None


def once(body, old, new):
    if body.count(old) != 1:
        raise ValueError('softcap two-axis sealed dependency changed: ' + old[:100])
    return body.replace(old, new, 1)


def admit(plan):
    _require_steps(plan.steps)
    if plan.geometry.mask_fill != dependency.BF16_MASK_FILL:
        raise ValueError('softcap candidate requires actual BF16 finite-min additive mask')
    # Keep immutable literals represented in the actual BF16 operator dtype.
    for op, value, _ in plan.steps:
        if op != 'tanh':
            rounded = float(torch.tensor(value, dtype=torch.bfloat16))
            if not math.isfinite(rounded) or rounded <= 0:
                raise ValueError('softcap scalar cannot be represented as finite positive BF16')


def bits(value):
    value = float(torch.tensor(value, dtype=torch.bfloat16))
    return struct.unpack('<I', struct.pack('<f', value))[0]


CAST = '''    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
'''


def unary(source, target, operation, scalar=None, *, retain=None):
    """One literal operation and its own BF16 publication, never fused phases."""
    if source == target:
        raise ValueError('softcap unary needs distinct single-producer FIFOs')
    if operation in ('mul', 'div'):
        encoded = bits(scalar)
        if operation == 'div':
            divisor = float(torch.tensor(scalar, dtype=torch.bfloat16))
            encoded = struct.unpack('<I', struct.pack('<f', 1. / divisor))[0]
        arithmetic = ('    binop_with_scalar_tile_init();'
            f'{{volatile int32_t scalar={encoded}u;{operation}_unary_tile(0,scalar);}}\n')
    elif operation == 'tanh':
        arithmetic = '    softcap_bf16_tanh_init();softcap_bf16_tanh_tile(0);\n'
    elif operation == 'power2':
        # Literal pow(2), NOT multiplication or 1-tanh*tanh substitution.
        arithmetic = ('    power_iterative_tile_init();power_iterative_tile(0,2u);\n'
            '    softcap_bf16_unary_dst_boundary(0);\n')
    elif operation == 'copy':
        arithmetic = ''
    else:
        raise ValueError('unrepresented softcap unary operation')
    reserve = '' if retain is None else f'cb_reserve_back({retain},1);'
    pack = '' if retain is None else f'pack_reconfig_data_format({retain});pack_tile(0,{retain});'
    publish = '' if retain is None else f'cb_push_back({retain},1);'
    return f'''    cb_wait_front({source},1);compute_kernel_hw_startup({source},{target});
    copy_tile_to_dst_init_short({source});tile_regs_acquire();copy_tile({source},0,0);
'''+arithmetic+('' if operation == 'copy' else CAST)+f'''    tile_regs_commit();cb_reserve_back({target},1);{reserve}tile_regs_wait();
    pack_reconfig_data_format({target});pack_tile(0,{target});{pack}
    tile_regs_release();cb_push_back({target},1);{publish}cb_pop_front({source},1);
'''


def multiply(left, right, target):
    if len({left, right, target}) != 3:
        raise ValueError('softcap product requires distinct live inputs/output')
    return f'''    cb_wait_front({left},1);cb_wait_front({right},1);
    unary_op_init_common({left},{target});tile_regs_acquire();
    copy_tile_to_dst_init_short({left});copy_tile({left},0,0);
    copy_tile_to_dst_init_short_with_dt({left},{right});copy_tile({right},0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
'''+CAST+f'''    tile_regs_commit();cb_reserve_back({target},1);tile_regs_wait();
    pack_reconfig_data_format({target});pack_tile(0,{target});
    tile_regs_release();cb_push_back({target},1);cb_pop_front({left},1);cb_pop_front({right},1);
'''


SFPU = '''#include "api/compute/eltwise_unary/binop_with_scalar.h"
// BF16 unary polynomial choice is independent of the surrounding FP32 MMA
// destination/carry mode. This candidate must be compared to actual TT words.
ALWI void softcap_bf16_tanh_init() {
    MATH(SFPU_UNARY_INIT_FN(tanh,sfpu::tanh_init,(false,false)));
}
ALWI void softcap_bf16_tanh_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE,DST_ACCUM_MODE,calculate_tanh,
        (false,false,8),idst,VectorMode::RC));
}
ALWI void softcap_bf16_power_tile(uint32_t idst,uint32_t exponent) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE,DST_ACCUM_MODE,calculate_unary_power,
        (APPROX,false,8),idst,VectorMode::RC,exponent));
}
'''


def score_prefix(plan, *, backward):
    value = ''
    source = 3
    for operation, scalar, _ in plan.steps:
        target = 21 if source == 3 else 3
        retain = 22 if backward and plan.phase != 'row_correction' and operation == 'tanh' else None
        value += unary(source, target, operation, scalar, retain=retain)
        source = target
    if source != 3:
        value += unary(source, 3, 'copy')
    return value


def score_adjoint(plan):
    value = ''
    source = 27  # The old literal FP32 softmax VJP was separately cast to BF16.
    for operation, scalar, _ in reversed(plan.steps):
        if operation == 'tanh':
            # Keep original TT upstream * (1 - output.pow(2)) in literal order.
            # CB22 is COMPUTE's saved tangent; CB23 has NO reader producer.
            value += unary(22, 23, 'power2')
            value += ONE_MINUS_POWER
            value += multiply(source, 27, 23)
            source = 23
        else:
            target = 21 if source != 21 else 23
            value += unary(source, target, operation, scalar)
            source = target
    if source != 27:
        value += unary(source, 27, 'copy')
    return value


TRUNCATION = '''#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<int Iterations> inline void calculate_softcap_bf16_unary_dst_boundary() {
    for(int i=0;i<Iterations;++i) {
        sfpi::vFloat value=sfpi::dst_reg[0];
        sfpi::vUInt bits=sfpi::as<sfpi::vUInt>(value);
        sfpi::dst_reg[0]=sfpi::as<sfpi::vFloat>(bits & 0xffff0000u);
        sfpi::dst_reg++;
    }
}
}
#endif
ALWI void softcap_bf16_unary_dst_boundary(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE,DST_ACCUM_MODE,
        calculate_softcap_bf16_unary_dst_boundary,(8),idst,VectorMode::RC));
}
'''
ONE_MINUS_POWER = '''    // Tangent22 was retired by literal scalar pow2; reuse its ONE tile.
    cb_wait_front(23,1);compute_kernel_hw_startup(23,22);
    tile_regs_acquire();fill_tile_init();fill_tile(0,1.f);
    tile_regs_commit();cb_reserve_back(22,1);tile_regs_wait();
    pack_reconfig_data_format(22);pack_tile(0,22);
    tile_regs_release();cb_push_back(22,1);
    cb_wait_front(22,1);compute_kernel_hw_startup(22,23,27);
    sub_tiles_init(22,23);tile_regs_acquire();sub_tiles(22,23,0,0,0);
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);cb_pop_front(22,1);cb_pop_front(23,1);
'''


def specialize(program, plan, *, backward):
    reader = program['kernels'][0]
    body = program['kernels'][1]['cpp_source']
    # Helpers must follow SDK declarations, not precede the initial includes.
    marker = 'namespace {\nconstexpr uint32_t st='
    helper = SFPU
    if backward:
        power_marker = 'ALWI void softcap_bf16_power_tile(uint32_t idst,uint32_t exponent) {'
        helper = once(helper, power_marker, TRUNCATION+'\n'+power_marker)
    body = once(body, marker, helper+'\n'+marker)
    marker = '    cb_wait_front(3,1);cb_wait_front(5,1);'
    body = once(body, marker, score_prefix(plan, backward=backward)+marker)
    if backward:
        r = reader['cpp_source']
        r = once(r, 'CircularBuffer mask(5),retained_mask(23),retained_key(22);', 'CircularBuffer mask(5);')
        # Remove ONLY retained K/mask production, never the correction reader.
        start = r.index(f'#if {plan.phase_index} == 1\n')
        end = r.index('#endif', start)+len('#endif')
        r = r[:start]+r[end:]
        for old in (f'#if {plan.phase_index} != 0\n                retained_mask.reserve_back(1);\n#endif',
            f'#if {plan.phase_index} != 0\n                volatile tt_l1_ptr uint16_t* second=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(retained_mask.get_write_ptr());\n#endif',
            f'#if {plan.phase_index} != 0\n                    second[i]=bits;\n#endif',
            f'#if {plan.phase_index} != 0\n                retained_mask.push_back(1);\n#endif'):
            r = once(r, old, '')
        reader['cpp_source'] = r
        # Q remains the LAST pair-epoch gate. Keep original K1 through dQ;
        # do not allocate a second retained-key FIFO just to save a tangent.
        body = once(body, '    cb_pop_front(1,capacity);',
            f'#if {plan.phase_index} != 1\n    cb_pop_front(1,capacity);\n#endif')
        start = body.index('void score_gradient() {')
        end = body.index('template <uint32_t source,uint32_t output>', start)
        gradient = body[start:end]
        gradient = once(gradient, 'cb_wait_front(23,1);', '')
        gradient = once(gradient, 'cb_pop_front(23,1);', '')
        last = gradient.rfind('}')
        gradient = gradient[:last]+score_adjoint(plan)+gradient[last:]
        body = body[:start]+gradient+body[end:]
        marker = f'#elif {plan.phase_index} == 1\n                score_gradient();cb_wait_front(22,capacity);'
        body = once(body, marker,
            f'#elif {plan.phase_index} == 1\n                score_gradient();cb_wait_front(27,1);cb_wait_front(1,capacity);')
        body = once(body, f'gradient_mma<27,22,16,17,19,{plan.geometry.k_phase("dq")},false>',
            f'gradient_mma<27,1,16,17,19,{plan.geometry.k_phase("dq")},false>')
        body = once(body, 'cb_pop_front(22,capacity);cb_pop_front(27,1);',
            'cb_pop_front(1,capacity);cb_pop_front(27,1);')
    program['kernels'][1]['cpp_source'] = body
    return program


def identity(plan):
    sdk = bundled_site_packages()/'pjrt_plugin_tt/tt-metal'
    names = ['tt_metal/hw/inc/api/compute/'+n+'.h' for n in (
        'compute_kernel_api', 'eltwise_unary/binop_with_scalar', 'eltwise_binary', 'eltwise_binary_sfpu')]
    names += ['ttnn/cpp/ttnn/operations/eltwise/unary/unary.cpp',
        'ttnn/cpp/ttnn/operations/eltwise/binary/device/binary_composite_op.cpp',
        'ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/binary_ng_program_factory.cpp',
        'ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels_ng/compute/eltwise_binary_scalar_bcast.cpp',
        'tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_unary_power.h']
    value = dict(contract=CONTRACT, geometry=vars(plan.geometry),
        steps=[(op, value, str(dtype)) for op, value, dtype in plan.steps],
        program=plan.program(), implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parent_identity=(NativeLoopBackwardPlan(plan.geometry,plan.phase).identity()
            if isinstance(plan,SoftcapBackwardPlan) else NativeLoopForwardPlan(plan.geometry).identity()),
        bf16_dependency_sha256=hashlib.sha256(Path(dependency.__file__).read_bytes()).hexdigest(),
        direct_headers={n:hashlib.sha256((sdk/n).read_bytes()).hexdigest() for n in names})
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class SoftcapForwardPlan(dependency.BF16ScoreForwardPlan):
    steps: tuple = ()

    def __post_init__(self):
        NativeLoopForwardPlan.__post_init__(self)
        admit(self)

    def program(self):
        program = specialize(dependency.BF16ScoreForwardPlan.program(self), self, backward=False)
        return scheduled_program(program, self.geometry, forward=True)

    @property
    def core_grid(self):
        return grid(self.geometry)

    def identity(self):
        return identity(self)


@dataclass(frozen=True)
class SoftcapBackwardPlan(dependency.BF16ScoreBackwardPlan):
    steps: tuple = ()

    def __post_init__(self):
        NativeLoopBackwardPlan.__post_init__(self)
        admit(self)

    def cbs(self):
        rows = dependency.BF16ScoreBackwardPlan.cbs(self)
        # K1, not22, remains alive for dQ; tangent22 is exactly one tile.
        return [dict(row, block_count=1, total_size=row['page_size'])
            if row['buffer_index'] == 22 else row for row in rows]

    def program(self):
        program = specialize(dependency.BF16ScoreBackwardPlan.program(self), self, backward=True)
        return scheduled_program(program, self.geometry, forward=False)

    @property
    def core_grid(self):
        return grid(self.geometry)

    def identity(self):
        return identity(self)


@lru_cache(maxsize=32)
def _build(plan):
    if not isinstance(plan,(SoftcapForwardPlan,SoftcapBackwardPlan)):
        raise ValueError('BF16-score native operation needs its typed plan')
    program = plan.program()
    core_grid = native_attention_core_grid(program)
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    if isinstance(plan,SoftcapForwardPlan):
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,output,maximum,inverse):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            mx=ttl.make_dataflow_buffer_like(maximum,shape=(1,1))
            iv=ttl.make_dataflow_buffer_like(inverse,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with out.reserve() as target:target.store(item)
                    with mx.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
                    with iv.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with out.wait() as item:
                    tx=ttl.copy(item,output[0:1,0:1]);tx.wait()
                with mx.wait() as item:
                    tx=ttl.copy(item,maximum[0:1,0:1]);tx.wait()
                with iv.wait() as item:
                    tx=ttl.copy(item,inverse[0:1,0:1]);tx.wait()
        roles=('in',)*3+('out',)*3;types=[torch.bfloat16]*4+[torch.float32]*2
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2
        def entry(query,key,value,output,maximum,inverse):
            return invoke(query,key,value,output,maximum,inverse)
    elif plan.phase=='row_correction':
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with out.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with out.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
    elif plan.phase=='dq':
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction,dq):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with out.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with out.wait() as item:
                    tx=ttl.copy(item,dq[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction,dk,dv):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            second=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with first.reserve() as target:target.store(item)
                    with second.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,dk[0:1,0:1]);tx.wait()
                with second.wait() as item:
                    tx=ttl.copy(item,dv[0:1,0:1]);tx.wait()
    if isinstance(plan,SoftcapBackwardPlan):
        roles=plan.arg_roles
        types=[torch.bfloat16]*4+[torch.float32]*3+[torch.bfloat16]*(len(roles)-7)
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*3+[plan.vector_shape]*(len(roles)-7)
        if plan.phase=='row_correction':
            def entry(query,key,value,dy,maximum,inverse,correction):
                return invoke(query,key,value,dy,maximum,inverse,correction)
        elif plan.phase=='dq':
            def entry(query,key,value,dy,maximum,inverse,correction,dq):
                return invoke(query,key,value,dy,maximum,inverse,correction,dq)
        else:
            def entry(query,key,value,dy,maximum,inverse,correction,dk,dv):
                return invoke(query,key,value,dy,maximum,inverse,correction,dk,dv)
    identity=plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.'+CONTRACT+'.'+identity,
        arg_roles=roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.physical_programs=operation.public_custom_calls=1
    operation.artifact_format=4;operation.safe_default=False;operation._ttl_program=probe
    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(roles) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or tuple(t.shape)!=s or t.dtype!=d
                for t,s,d in zip(args,shapes,types,strict=True))):
            raise ValueError('BF16-score operation changed actual precision/geometry/phase ABI')
        return operation(*args)
    return checked



def build_softcap(plan):
    if not isinstance(plan,(SoftcapForwardPlan,SoftcapBackwardPlan)):
        raise ValueError('two-axis softcap needs its observed typed forward/backward plan')
    return _build(plan)

