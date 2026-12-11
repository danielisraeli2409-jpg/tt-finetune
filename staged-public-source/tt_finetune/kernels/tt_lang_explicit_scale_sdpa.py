"""Owned, explicit-scale streamed SDPA descriptors (experimental).

This is NOT admission or whole-model qualification. The SDK arithmetic is
embedded unchanged; only its factory constants, accessor/address ABI and work
distribution are lowered into the owned TT-Lang artifact. Forward LSE and both
backward programs receive the SAME FP32 scale. No BF16 query pre-scaling.
Existing implicit-scale/Qwen owners are not replaced.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_program_composition import compiled_ttl_program

_SDK = Path(__file__).resolve().parents[1] / '_resources/ttml'
_OPS = 'tt-train/sources/ttml/metal/ops'
_GRID = {'start': [0, 0], 'end': [10, 9]}
_BUDGET = 1536 * 1024 - 128 * 1024
ttl = None


def _float_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


@dataclass(frozen=True)
class ExplicitScaleSDPAPlan:
    batch: int
    query_heads: int
    kv_heads: int
    sequence: int
    physical_dimension: int
    scale: float

    def __post_init__(self):
        if (any(type(v) is not int or v <= 0 for v in
                (self.batch, self.query_heads, self.kv_heads, self.sequence, self.physical_dimension))
                or self.sequence % 32 or self.physical_dimension % 32
                or self.query_heads % self.kv_heads
                or not math.isfinite(self.scale) or self.scale <= 0
                or not 0 < _float_bits(self.scale) < 0x7f800000):
            raise ValueError('explicit-scale SDPA requires tiled B/H/S/D, integral GQA, finite FP32 scale')

    @property
    def scale_bits(self):
        return _float_bits(self.scale)

    @property
    def q_shape(self):
        return self.batch * self.query_heads * self.sequence, self.physical_dimension

    @property
    def kv_shape(self):
        return self.batch * self.kv_heads * self.sequence, self.physical_dimension

    @property
    def stats_shape(self):
        return self.q_shape[0], 32

    def work(self, kind):
        st = self.sequence // 32
        heads = self.kv_heads if kind == 'kv' else self.query_heads
        rows = self.batch * heads * st
        # The bundled FW and BW factories use different balanced thresholds.
        balanced = st % 2 == 0 and (rows // 2 >= 110 if kind == 'fw' else rows > 110)
        return rows // 2 if balanced else rows, balanced


def _divisor(width, cap):
    return next(n for n in range(min(width, cap), 0, -1) if width % n == 0)


def _cb(index, pages, fp32=False):
    size = 4096 if fp32 else 2048
    return dict(buffer_index=index, data_format='Float32' if fp32 else 'BFloat16',
                page_size=size, total_size=pages * size, num_tiles=1, block_count=pages)


def _buffers(plan, kind):
    w, st = plan.physical_dimension // 32, plan.sequence // 32
    chunk = next(n for n in (4, 2, 1) if st % n == 0)
    if kind == 'fw':
        buffers = [_cb(0, 2*w), _cb(1, 2*chunk*w), _cb(2, 2*chunk*w),
                   _cb(3, 2), _cb(4, 1, True), _cb(5, 1), _cb(6, 1),
                   _cb(7, chunk, True), _cb(8, 1), _cb(9, 1),
                   *[_cb(n, 1, True) for n in (10, 11, 12)],
                   _cb(13, w, True), _cb(14, w, True), _cb(15, w)]
    elif kind == 'q':
        buffers = [*[_cb(n, 2*w) for n in range(5)], _cb(5, 2),
                   _cb(6, 2, True), _cb(7, 1, True), _cb(8, w, True),
                   *[_cb(n, 1, True) for n in (9, 10, 11, 12)],
                   _cb(13, 2*w), _cb(14, 1, True)]
    elif kind == 'kv':
        buffers = [*[_cb(n, 2*w) for n in (0, 2, 3, 4)], _cb(5, 2),
                   _cb(6, 2, True), _cb(7, 1, True), _cb(8, w, True), _cb(9, w, True),
                   *[_cb(n, 1, True) for n in (10, 11, 12, 13, 14)],
                   _cb(15, 2*w), _cb(16, 2*w)]
    else:
        raise ValueError('unknown SDPA program kind')
    if sum(cb['total_size'] for cb in buffers) > _BUDGET:
        raise ValueError('explicit-scale SDPA exceeds PROGRAM L1 CB capacity')
    return buffers


def _embed(path, provenance, seen=None):
    """Embed TT-Train helpers, keeping SDK licenses and runtime headers.

    No installed SDK files are modified. Every used helper participates in
    operation identity, preventing stale arithmetic from a descriptor cache.
    """
    seen = set() if seen is None else seen
    path = path.resolve()
    name = path.relative_to(_SDK.resolve()).as_posix()
    text = path.read_text()
    provenance[name] = hashlib.sha256(text.encode()).hexdigest()
    if name in seen:
        return '// already embedded: ' + name + '\n'
    seen.add(name)
    def include(match):
        target = match.group(1)
        if target.startswith('tt-train/'):
            resolved = _SDK / target
        elif target in ('sdpa_compute_utils.hpp', 'sdpa_bw_compute_utils.hpp'):
            resolved = path.parent / target
        else:
            return match.group(0)
        return _embed(resolved, provenance, seen)
    return re.sub(r'^#include "([^"]+)"\s*$', include,
                  text.replace('#pragma once', ''), flags=re.MULTILINE)


def _schedule_source(work):
    return f'''
// SDK x-major core indexing; common address args remain operand-local.
inline uint32_t sdpa_core() {{ return get_absolute_logical_x()*10 + get_absolute_logical_y(); }}
inline uint32_t sdpa_work_count() {{ return {work//110}u + (sdpa_core() < {work%110}u); }}
inline uint32_t sdpa_work_start() {{
    const uint32_t core=sdpa_core();
    return core*{work//110}u + (core < {work%110}u ? core : {work%110}u);
}}
'''


def _lower_source(path, *, constants, addresses, accessors, cb_count, work, defines,
                  provenance, compute=False):
    text = _embed(path, provenance)
    # Geometry/scalars become source constants; CB IDs remain original SDK IDs.
    def compile_arg(match):
        index = int(match.group(1))
        if index >= len(constants):
            raise RuntimeError('SDK SDPA compile argument ABI changed')
        return f'{constants[index]}u'
    text = re.sub(r'get_compile_time_arg_val\((\d+)\)', compile_arg, text)
    def accessor(match):
        name = match.group(1)
        if name not in accessors:
            raise RuntimeError(f'SDK SDPA accessor ABI changed: {name}')
        slot = accessors[name]
        return (f'constexpr auto {name} = TensorAccessorArgs<tensor_accessor::detail::'
                f'get_tensor_accessor_args_cta_offset<{slot},{cb_count}>(),0>();')
    text = re.sub(r'constexpr auto (\w+_args) = TensorAccessorArgs<[^;]+>\(\);', accessor, text)
    if compute:
        text, n = re.subn(r'get_arg_val<uint32_t>\(0\)', 'sdpa_work_start()', text)
        if n != 1:
            raise RuntimeError('SDK SDPA compute start ABI changed')
        text, n = re.subn(r'get_arg_val<uint32_t>\(1\)', 'sdpa_work_count()', text)
        if n != 1:
            raise RuntimeError('SDK SDPA balanced count ABI changed')
        text, n = re.subn(r'row < num_rows_per_core', 'row < sdpa_work_count()', text)
        if n != 1:
            raise RuntimeError('SDK SDPA unbalanced count ABI changed')
    else:
        # Bind addresses by semantic variable name, not positional replacement.
        pattern = r'\b(?:const )?uint32_t (\w+)\s*=\s*get_arg_val<uint32_t>\(runtime_args_counter\+\+\);'
        found = set()
        def runtime_arg(match):
            name = match.group(1)
            found.add(name)
            if name == 'start_row': value = 'sdpa_work_start()'
            elif name == 'num_rows_to_process': value = 'sdpa_work_count()'
            elif name in ('mask_addr', 'mask_address'): value = '0u'
            elif name in addresses: value = f'get_common_arg_val<uint32_t>({addresses[name]})'
            else: raise RuntimeError(f'SDK SDPA runtime argument ABI changed: {name}')
            return f'const uint32_t {name} = {value};'
        text = re.sub(pattern, runtime_arg, text)
        if not {'start_row', 'num_rows_to_process'} <= found or not set(addresses) <= found:
            raise RuntimeError('SDK SDPA address/work ABI changed')
    if 'get_arg_val<' in text or 'get_compile_time_arg_val(' in text:
        raise RuntimeError('unlowered SDK SDPA arguments')
    # Work helpers must follow API headers but precede any kernel functions.
    marker = 'void kernel_main()' if not compute else 'constexpr uint32_t num_rows_per_core'
    if text.count(marker) != 1:
        raise RuntimeError('SDK SDPA entry marker changed')
    text = text.replace(marker, _schedule_source(work) + marker, 1)
    prefix = '#define REDUCE_OP PoolType::SUM\n#define REDUCE_DIM ReduceDim::REDUCE_ROW\n'
    prefix += ''.join(f'#define {name} 1\n' for name in defines)
    return prefix + text


def explicit_scale_sdpa_program(plan, kind):
    if not isinstance(plan, ExplicitScaleSDPAPlan):
        raise ValueError('explicit-scale SDPA requires its owned plan')
    cbs = _buffers(plan, kind)
    w, st, group = plan.physical_dimension//32, plan.sequence//32, plan.query_heads//plan.kv_heads
    work, balanced = plan.work(kind)
    chunk = next(n for n in (4, 2, 1) if st % n == 0)
    maximum = (work+109)//110
    defines = ['CAUSAL_MASK'] + (['BALANCED_PARALLELISM'] if balanced else [])
    provenance = {}
    if kind == 'fw':
        base = _SDK / _OPS / 'sdpa_fw/device/kernels'
        defines.append('RETURN_INTERMEDIATES')
        compute_args = [maximum,_divisor(w,3),w,w,st,plan.scale_bits,
                        _float_bits(-1),_float_bits(1e9),chunk,_divisor(w,4)]
        reader_args, writer_args = [w,w,st,plan.query_heads,group,chunk], [w,st,plan.query_heads]
        reader_ids, writer_ids = [0,1,2], [3,4]
        reader_addresses = {'query_address':0,'key_address':1,'value_address':2}
        writer_addresses = {'output_addr':0,'intermediates_addr':1}
        reader_accessors = {'query_args':0,'key_args':1,'value_args':2,'mask_args':0}
        writer_accessors = {'output_args':0,'intermediates_args':1}
        stem, fp32_unpack = 'sdpa_fw', (13,14)
    else:
        base = _SDK / _OPS / 'sdpa_bw/device/kernels'
        # Blackhole HAL INF_BH=1.7014e38, NOT FW's pretransformed -1e9 mask.
        common = [plan.scale_bits,_float_bits(-1),_float_bits(1.7014e38)]
        writer_ids = [6,9] if kind == 'q' else [7,8]
        if kind == 'q':
            compute_args = [maximum,w,w,st,*common,_divisor(w,4)]
            reader_args, writer_args = [w,w,st,plan.query_heads,group], [w,st]
            reader_ids = [0,1,2,3,4,5]
            reader_addresses = {'grad_output_addr':0,'query_addr':1,'key_addr':2,'value_addr':3,
                                'attn_output_addr':4,'intermediates_addr':5}
            writer_addresses = {'grad_query_addr':0,'u_scaler_output_addr':1}
            reader_accessors = {'grad_output_args':0,'query_args':1,'key_args':2,'value_args':3,
                                'attn_output_args':4,'intermediates_args':5,'mask_args':0}
            writer_accessors = {'grad_query_args':0,'u_scaler_args':1}
            fp32_unpack = (8,9)
        elif kind == 'kv':
            compute_args = [maximum,_divisor(w,4),_divisor(w,4),w,w,st,group,*common]
            reader_args = [w,w,w,st,plan.query_heads,group]
            writer_args = [w,w,st,plan.query_heads,group]
            reader_ids = [0,1,2,3,5,9]
            reader_addresses = {'grad_output_addr':0,'query_addr':1,'key_addr':2,'value_addr':3,
                                'intermediates_addr':4,'u_scaler_addr':5}
            writer_addresses = {'grad_key_addr':0,'grad_value_addr':1}
            reader_accessors = {'grad_output_args':0,'query_args':1,'key_args':2,'value_args':3,
                                'intermediates_args':4,'u_scaler_args':5,'mask_args':0}
            writer_accessors = {'grad_key_args':0,'grad_value_args':1}
            fp32_unpack = (8,9)
        else:
            raise ValueError('unknown SDPA program kind')
        stem = 'sdpa_bw_'+kind
    kernels = []
    for role, args, ids, addresses, accessors in (
            ('reader',reader_args,reader_ids,reader_addresses,reader_accessors),
            ('compute',compute_args,[],{},{}),
            ('writer',writer_args,writer_ids,writer_addresses,writer_accessors)):
        compute = role == 'compute'
        source = _lower_source(base / ('compute' if compute else 'dataflow') / f'{stem}_{role}_kernel.cpp',
            constants=args, addresses=addresses,
            # Addresses are kernel-local; CTA accessor metadata is GLOBAL.
            accessors={name:ids[slot] for name,slot in accessors.items()}, cb_count=len(cbs),
            work=work, defines=defines, provenance=provenance, compute=compute)
        config = dict(type='ComputeKernelConfig',math_fidelity='HiFi4',fp32_dest_acc_en=True,
                      dst_full_sync_en=False,bfp8_pack_precise=False,math_approx_mode=False,
                      unpack_to_dest_modes=['Fp32' if n in fp32_unpack else 'Default' for n in range(32)]) if compute else dict(
                      type='ReaderKernelConfig' if role == 'reader' else 'WriterKernelConfig')
        kernels.append(dict(thread_type='compute' if compute else 'noc', cpp_source=source,
                            tensor_indices=ids,kernel_config=config))
    result = dict(format_version=1,kernels=kernels,core_range=_GRID,cb_configs=cbs,
                  num_tensors=5 if kind == 'fw' else 10,num_pipe_sync_semaphores=0)
    return result, provenance


@lru_cache(maxsize=32)
def build_tt_lang_explicit_scale_sdpa(plan, *, backward=False, expose_u=False, statistics_precision='sdk'):
    # Admission/resource/source transformation precedes runtime initialization.
    if expose_u and not backward:
        raise ValueError('u-scalar capture is backward-only')
    kinds = ('q','kv') if backward else ('fw',)
    if statistics_precision == 'sdk':
        built = [explicit_scale_sdpa_program(plan, kind) for kind in kinds]
    elif statistics_precision == 'fp32-scratch-v1':
        from .tt_lang_sdpa_fp32_statistics import fp32_statistics_sdpa_program
        built = [fp32_statistics_sdpa_program(plan,kind) for kind in kinds]
    elif statistics_precision == 'fp32-scratch-adjoint-v2':
        from .tt_lang_sdpa_fp32_adjoint import fp32_adjoint_sdpa_program
        built = [fp32_adjoint_sdpa_program(plan,kind) for kind in kinds]
    else:
        raise ValueError('unknown explicit SDPA statistics precision contract')
    programs = [item[0] for item in built]
    provenance = {k:v for _, sources in built for k,v in sources.items()}
    signature = dict(version='explicit-scale-sdpa-v1',plan=vars(plan),backward=backward,expose_u=expose_u,
                     sdk_sources=provenance,programs=programs)
    if statistics_precision != 'sdk':
        signature['statistics_precision'] = statistics_precision
    digest = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:24]
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation
    if backward:
        @ttl.operation(grid=(1,1))
        def probe(do,q,k,v,out,lse,dq,dk,dv):
            incoming = ttl.make_dataflow_buffer_like(q,shape=(1,1),block_count=1)
            outgoing = ttl.make_dataflow_buffer_like(dq,shape=(1,1),block_count=1)
            @ttl.datamovement()
            def read():
                with incoming.reserve() as value:
                    tx=ttl.copy(q[0:1,0:1],value); tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as value:
                    with outgoing.reserve() as result: result.store(value)
            @ttl.datamovement()
            def write():
                with outgoing.wait() as value:
                    tx=ttl.copy(value,dq[0:1,0:1]); tx.wait()
        roles = ('in',)*6 + ('out',)*(4 if expose_u else 3)
    else:
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,out,lse):
            incoming = ttl.make_dataflow_buffer_like(q,shape=(1,1),block_count=1)
            outgoing = ttl.make_dataflow_buffer_like(out,shape=(1,1),block_count=1)
            @ttl.datamovement()
            def read():
                with incoming.reserve() as value:
                    tx=ttl.copy(q[0:1,0:1],value); tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as value:
                    with outgoing.reserve() as result: result.store(value)
            @ttl.datamovement()
            def write():
                with outgoing.wait() as value:
                    tx=ttl.copy(value,out[0:1,0:1]); tx.wait()
        roles = ('in',)*3 + ('out',)*2

    def implementation(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(*args[:9]) if backward else probe(*args)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = len(roles)
        if backward:
            compiled.program_sequence = programs
            compiled.internal_tensors = [] if expose_u else [dict(source_operand=5,memory='clone',layout='tile',
                shape=list(plan.stats_shape),data_format='Float32')]
        else:
            compiled.serialized_program_override = programs[0]
        return result

    # Bundled decorator checks fixed positional arity at decoration time.
    if expose_u:
        def operation(do,q,k,v,out,lse,dq,dk,dv,u):
            return implementation(do,q,k,v,out,lse,dq,dk,dv,u)
    elif backward:
        def operation(do,q,k,v,out,lse,dq,dk,dv):
            return implementation(do,q,k,v,out,lse,dq,dk,dv)
    else:
        def operation(q,k,v,out,lse):
            return implementation(q,k,v,out,lse)
    operation = tt_lang_operation(operation_id=f'tt_finetune.explicit_scale_sdpa.{digest}',
        arg_roles=roles,version_tag='explicit-scale-sdpa-v1-'+digest)(operation)

    def checked(*args):
        shapes = ([plan.q_shape,plan.q_shape,plan.kv_shape,plan.kv_shape,plan.q_shape,plan.stats_shape,
                   plan.q_shape,plan.kv_shape,plan.kv_shape] if backward else
                  [plan.q_shape,plan.kv_shape,plan.kv_shape,plan.q_shape,plan.stats_shape])
        stats_index = 5 if backward else 4
        if expose_u:
            shapes.append(plan.stats_shape)
        if (len(args) != len(shapes) or args[0].device.type != 'xla'
                or any(value.device != args[0].device or tuple(value.shape) != shape
                       or value.dtype != (torch.float32 if i == stats_index or (expose_u and i==9) else torch.bfloat16)
                       for i,(value,shape) in enumerate(zip(args,shapes)))
                or len({id(value) for value in args}) != len(args)):
            raise ValueError('explicit-scale SDPA operands differ from owned distinct tiled XLA ABI')
        return operation(*args)
    checked.__dict__.update(operation.__dict__)
    checked.plan = plan
    checked.physical_programs = len(programs)
    checked.sdk_provenance = provenance
    checked._debug_program_sequence = tuple(programs)
    return checked
