"""External bounded explicit-mask SDK primal; not a production-selected owner.

Keep the actual SDK SDPA compute, BF16 intermediates and HiFi2 destination
contract. Lower its factory metadata into the existing custom-call descriptor,
and generate the observed finite causal mask directly in its bounded L1 CB.
No S*S mask operand, probability output, or internal DRAM tensor is present.
This descriptor is NOT numerical, model, or physical-allocation acceptance.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
import math
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages
import re
import struct

from .tt_lang_finite_mask_probability import FiniteCausalPattern

SDK = bundled_site_packages() / 'pjrt_plugin_tt/tt-metal'
SDPA = Path('ttnn/cpp/ttnn/operations/transformer/sdpa/device')
ttl = None
tt_lang_operation = None


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('SDK source ABI changed: ' + old[:120])
    return text.replace(old, new, 1)


def subblock(h, w, cap_h=2**32-1):
    # Literal order from sdpa_subblock_utils.hpp, destination capacity eight.
    choices = ((2,4),(4,2),(1,8),(8,1),(1,7),(7,1),(2,3),(3,2),(1,6),(6,1),
        (1,5),(5,1),(2,2),(1,4),(4,1),(1,3),(3,1),(1,2),(2,1),(1,1))
    return next((a,b) for a,b in choices if a*b <= 8 and a <= cap_h and h%a == w%b == 0)


def granularity(count, cap=8):
    return next(n for n in range(min(count,cap),0,-1) if count%n == 0)


def expanded_sdk(path, seen=None, dependencies=None):
    """Inline exact local helpers; leave SDK API/LLK includes to their compiler.

    This is source transport, not a rewrite of SDPA compute helpers. Identity
    includes every inlined source plus the factory and launch-geometry helpers.
    """
    seen = set() if seen is None else seen
    dependencies = {} if dependencies is None else dependencies
    path = Path(path).resolve()
    if path in seen:
        return ''
    seen.add(path)
    raw = path.read_bytes()
    dependencies[str(path.relative_to(SDK))] = hashlib.sha256(raw).hexdigest()
    lines = []
    for line in raw.decode().splitlines(keepends=True):
        if line.strip() == '#pragma once':
            continue
        match = re.fullmatch(r'\s*#include "([^"]+)"\s*\n?', line)
        if match:
            name = match[1]
            candidates = (path.parent/name, SDK/'ttnn'/name, SDK/name)
            target = next((p for p in candidates if p.is_file()
                and (SDK/SDPA).resolve() in p.resolve().parents), None)
            if target is not None:
                lines.append(expanded_sdk(target, seen, dependencies))
                continue
        lines.append(line)
    return ''.join(lines)


@dataclass(frozen=True)
class SDKFiniteForwardPlan:
    batch: int
    heads: int
    kv_heads: int
    tokens: int
    dimension: int
    pattern: FiniteCausalPattern
    scale: float
    query_tile: int = 32
    key_tile: int = 32
    grid: tuple = (11,10)

    def __post_init__(self):
        if (any(type(n) is not int or n <= 0 for n in
                (self.batch,self.heads,self.kv_heads,self.tokens,self.dimension))
                or self.heads % self.kv_heads or self.tokens%32 or self.dimension%32
                or not isinstance(self.pattern,FiniteCausalPattern) or self.pattern.tokens != self.tokens
                or type(self.scale) is not float or not math.isfinite(self.scale) or self.scale <= 0
                or any(type(n) is not int or n <= 0 or n > 256 or n%32
                    for n in (self.query_tile,self.key_tile))
                or self.grid != (11,10)):
            raise ValueError('unrepresented SDK finite-mask geometry/precision contract')
        if self.cb_bytes > 1408*1024:
            raise ValueError('SDK finite-mask bounded CBs exceed physical L1 admission')
        if self.batch*self.heads*(self.tokens//32)*(self.dimension//32) >= 2**32:
            raise ValueError('SDK finite-mask geometry exceeds32-bit tile addressing')

    @property
    def arg_roles(self):return ('in','in','in','out')

    @property
    def query_shape(self):return self.batch*self.heads*self.tokens,self.dimension

    @property
    def kv_shape(self):return self.batch*self.kv_heads*self.tokens,self.dimension

    @property
    def qtiles(self):return self.query_tile//32

    @property
    def ktiles(self):return self.key_tile//32

    @property
    def qchunks(self):return math.ceil(self.tokens/self.query_tile)

    @property
    def kchunks(self):return math.ceil(self.tokens/self.key_tile)

    @property
    def max_work(self):return math.ceil(self.batch*self.heads*self.qchunks/110)

    def cbs(self):
        q,k,d = self.qtiles,self.ktiles,self.dimension//32
        oh,ow = subblock(q,d,2)
        qktv_h = 2 if oh == 1 and 2*ow <= 8 and q >= 2 else oh
        pages = [q*d*(2 if self.max_work > 1 else 1),2*k*d,2*k*d,2*q*k,
            1,1,1,q*k,q*d,q*d,q,q,q,q,q,2*qktv_h*d]
        result = []
        for index,count in enumerate(pages):
            fp32 = index == 3 and self.pattern.dtype == 'float32'
            size = 4096 if fp32 else 2048
            result.append(dict(buffer_index=index,data_format='Float32' if fp32 else 'BFloat16',
                page_size=size,total_size=count*size,num_tiles=1,block_count=count))
        return result

    @property
    def cb_bytes(self):return sum(cb['total_size'] for cb in self.cbs())

    def compile_args(self, role):
        b,h,kh,st,d = self.batch,self.heads,self.kv_heads,self.tokens//32,self.dimension//32
        q,k,qn,kn = self.qtiles,self.ktiles,self.qchunks,self.kchunks
        sq,sk = q*qn,k*kn
        # No partial physical tile is admitted here; whole chunk padding remains
        # the SDK's existing generated_padding_mask contract.
        padded = int(sq != st or sk != st)
        scale, = struct.unpack('<I',struct.pack('<f',self.scale))
        qh,qw = subblock(q,k)
        oh,ow = subblock(q,d,2)
        scalar = dict(
            reader=[b,h,kh,kh,sq,sk,st,st,d,d,q,qn,k,kn,110,0,1,1,1,padded,0,0,0,0,0,0,
                qh,0,1,0,1,2,0,0],
            writer=[b,h,kh,sq,st,self.tokens,d,d,q,qn,k,kn,0x3f803f80,scale,110,0,1,padded,
                0,0,0,1,oh,0,0,0],
            compute=[b,h,kh,sk,d,d,q,qn,k,kn,d,qw,qh,q//qh,k//qw,1,k,ow,oh,q//oh,d//ow,
                1,110,0,1,padded,0,scale,0,0,1,st,0,0])
        inactive = 2**32-1
        cb = dict(reader=[0,1,2,3,inactive,inactive,inactive,inactive],
            writer=[3,4,5,inactive,15,0],
            compute=[0,1,2,3,inactive,4,5,inactive,6,15,7,8,9,10,11,12,13,14])
        return scalar[role],cb[role]

    def _source(self,role,dependencies):
        files = dict(reader='dataflow/reader_interleaved.cpp',
            writer='dataflow/writer_interleaved.cpp',compute='compute/sdpa.cpp')
        text = expanded_sdk(SDK/SDPA/'kernels'/files[role],dependencies=dependencies)
        scalar,cbs = self.compile_args(role)
        def cbarg(match):return str(cbs[int(match[1])])+'u'
        text = re.sub(r'get_compile_time_arg_val\(cb_arg_offset\s*\+\s*(\d+)\)',cbarg,text)
        def numeric(match):return str(scalar[int(match[1])])+'u'
        text = re.sub(r'get_compile_time_arg_val\((\d+)\)',numeric,text)
        accessor = dict(q_args=(0,0),k_args=(1,1),v_args=(2,2),mask_args=(0,0),
            page_table_args=(0,0),attention_sink_args=(0,0),chunk_start_idx_args=(0,0),
            out_args=(3,0),cu_window_args=(3,0))
        def tensor_args(match):
            name = match[1]
            slot,local = accessor[name]
            return ('constexpr auto '+name+' = TensorAccessorArgs<tensor_accessor::detail::'
                'get_tensor_accessor_args_cta_offset<'+str(slot)+',16>(),'+str(local)+'>();')
        text = re.sub(r'constexpr auto (\w+_args)\s*=\s*TensorAccessorArgs<[^;]+;'
            ,tensor_args,text)
        total = self.batch*self.heads*self.qchunks
        start = f'(core_id*{total//110}u+(core_id<{total%110}u?core_id:{total%110}u))'
        count = f'({total//110}u+uint32_t(core_id<{total%110}u))'
        runtime = dict(q_addr='get_common_arg_val<uint32_t>(0)',k_addr='get_common_arg_val<uint32_t>(1)',
            v_addr='get_common_arg_val<uint32_t>(2)',out_addr='get_common_arg_val<uint32_t>(0)',
            core_id='(get_absolute_logical_y()*11u+get_absolute_logical_x())',num_phases='1u',
            global_q_start=start,global_q_count=count)
        zero_args = {'mask_addr','page_table_addr','attention_sink_addr','chunk_start_idx_addr',
            'chunked_q_chunk_offset_phase_1','read_offset_phase_1','chunked_q_chunk_offset_phase_2',
            'read_offset_phase_2','is_chain_participant','is_injector','is_sink','chain_batch','chain_head',
            'prev_physical_x','prev_physical_y','next_physical_x','next_physical_y','next_core_q_chunks',
            'mcast_num_dests','mcast_sender_wait','use_chunk_start_idx_tensor',
            'chunk_start_t_in_q_chunks_phase_1','write_offset_phase_1',
            'chunk_start_t_in_q_chunks_phase_2','write_offset_phase_2',
            'cu_window_seqlens_addr','cu_window_seqlens_eles'}
        # All optional chain/chunked/windowed transport is disabled. Direct
        # DRAM Q/K/V reads and actual global-Q schedule stay unchanged.
        def runtime_arg(match):
            name = match[1]
            if name not in runtime and name not in zero_args:
                raise ValueError('unrepresented SDK runtime field: '+name)
            return name+' = '+runtime.get(name,'0u')
        text = re.sub(r'(\w+)\s*=\s*get_arg_val<uint32_t>\([^)]*\)',runtime_arg,text)
        if role == 'reader':
            old = '''noc.async_read(
                                    mask_reader,
                                    CoreLocalMem<uint32_t>(mask_write_ptr),
                                    mask_tile_bytes,
                                    {.page_id = mask_row_start + global_k_tile},
                                    {});'''
            ctype = 'uint16_t' if self.pattern.dtype == 'bfloat16' else 'uint32_t'
            zero = '0x8000u' if self.pattern.dtype == 'bfloat16' else '0x80000000u'
            floor = '0xff7fu' if self.pattern.dtype == 'bfloat16' else '0xff7fffffu'
            new = f'''// Procedural ACTUAL finite mask words, one bounded tile.
                                auto* finite_mask = reinterpret_cast<volatile tt_l1_ptr {ctype}*>(mask_write_ptr);
                                for (uint32_t fy=0;fy<2;++fy) for(uint32_t fx=0;fx<2;++fx)
                                    for(uint32_t r=0;r<16;++r) for(uint32_t c=0;c<16;++c) {{
                                        const uint32_t qr=global_q_tile*32u+fy*16u+r;
                                        const uint32_t kc=global_k_tile*32u+fx*16u+c;
                                        finite_mask[(fy*2u+fx)*256u+r*16u+c] = kc<=qr ? {zero} : {floor};
                                    }}'''
            text = once(text,old,new)
            text = once(text,'    const auto mask_reader = TensorAccessor(mask_args, mask_addr);\n','')
        if re.search(r'get_compile_time_arg_val\(|get_arg_val<',text):
            raise ValueError('unlowered SDK factory scalar/runtime argument')
        return text

    def program(self):
        dependencies = {}
        sources = {role:self._source(role,dependencies) for role in ('reader','compute','writer')}
        q,k,d = self.qtiles,self.ktiles,self.dimension//32
        defines = dict(STATS_GRANULARITY=granularity(q),SUB_EXP_GRANULARITY=granularity(k),
            MUL_BCAST_GRANULARITY=granularity(q*k),DHT_GRANULARITY=granularity(d),
            REDUCE_GRANULARITY=granularity(q,4),EXP_APPROX_MODE=1)
        prefix = ''.join('#define '+name+' '+str(value)+'\n' for name,value in defines.items())
        config = dict(type='ComputeKernelConfig',math_fidelity='HiFi2',fp32_dest_acc_en=False,
            math_approx_mode=True,packer_l1_acc=False,dst_full_sync_en=False,
            unpack_to_dest_modes=['Default']*32)
        return dict(format_version=1,num_tensors=4,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[10,9]),cb_configs=self.cbs(),kernels=[
                dict(thread_type='noc',cpp_source=sources['reader'],tensor_indices=[0,1,2],
                    kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source=prefix+sources['compute'],tensor_indices=[],kernel_config=config),
                dict(thread_type='noc',cpp_source=sources['writer'],tensor_indices=[3],
                    kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        dependencies = {}
        for role in ('reader','compute','writer'):self._source(role,dependencies)
        for name in ('sdpa_program_factory.cpp','sdpa_subblock_utils.hpp','sdpa_interleaved_cb_ids.hpp'):
            path = SDK/SDPA/name
            dependencies[str(path.relative_to(SDK))] = hashlib.sha256(path.read_bytes()).hexdigest()
        value = dict(contract='SDK_HiFi2_BF16_streaming_compute_explicit_finite_mask_two_axis_v1',
            geometry=dict(batch=self.batch,heads=self.heads,kv_heads=self.kv_heads,tokens=self.tokens,
                dimension=self.dimension,query_tile=self.query_tile,key_tile=self.key_tile,scale=self.scale),
            pattern=self.pattern.provenance(),program=self.program(),dependencies=dependencies,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=16)
def build_sdk_finite_forward(plan):
    if not isinstance(plan,SDKFiniteForwardPlan):raise ValueError('typed SDK finite-mask plan required')
    import torch
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation = ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1,1))
    def probe(q,k,v,out):
        incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
        outgoing=ttl.make_dataflow_buffer_like(out,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:tx=ttl.copy(q[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as target:target.store(value)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:tx=ttl.copy(value,out[0:1,0:1]);tx.wait()
    identity,program=plan.identity(),plan.program()
    @tt_lang_operation(operation_id='tt_finetune.experimental.sdk_finite_forward.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)
    def operation(q,k,v,out):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(q,k,v,out)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=4;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    @wraps(operation)
    def checked(q,k,v,out):
        values=(q,k,v,out)
        shapes=(plan.query_shape,plan.kv_shape,plan.kv_shape,plan.query_shape)
        if q.device.type!='xla' or any(t.device!=q.device or t.dtype!=torch.bfloat16 or tuple(t.shape)!=shape
                for t,shape in zip(values,shapes,strict=True)):
            raise ValueError('SDK finite primal changed BF16 physical vector ABI; no mask operand')
        return operation(*values)
    checked.programs=[program];checked.source_geometry_identity=identity
    checked.physical_programs=checked.public_custom_calls=1;checked.artifact_format=4
    checked.safe_default=False;checked._ttl_program=probe
    return checked
