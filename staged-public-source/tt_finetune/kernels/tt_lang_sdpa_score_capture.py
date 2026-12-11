"""Bounded diagnostic capture of the owned SDPA kernel's actual FP32 scores.

Captures SAME QK DST packs/causal stamps, not a separate matmul oracle. A third
score bank is drained before each output row, including balanced/multi-chunk
work. Capture-free/capture output/LSE bit equality must be verified on silicon.
Never public admission, native support or a replacement training contract.
The quadratic capture has an explicit diagnostic budget, NOT model capacity.
"""
from functools import lru_cache
import hashlib
import json
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan,_BUDGET,_cb
from .tt_lang_program_composition import compiled_ttl_program
from .tt_lang_sdpa_fp32_statistics import fp32_statistics_sdpa_program,_replace

_CAPTURE_BUDGET=16*1024*1024
ttl=None


def sdpa_score_capture_shape(plan):
    if not isinstance(plan,ExplicitScaleSDPAPlan):
        raise ValueError('score capture requires explicit tiled SDPA geometry')
    shape=(plan.q_shape[0],plan.sequence)
    if shape[0]*shape[1]*4>_CAPTURE_BUDGET:
        raise ValueError('diagnostic score capture budget exceeded; NOT a model capacity exclusion')
    return shape


def sdpa_score_capture_program(plan):
    sdpa_score_capture_shape(plan)
    artifact,provenance=fp32_statistics_sdpa_program(plan,'fw')
    tiles=plan.sequence//32
    chunk=next(n for n in (4,2,1) if tiles%n==0)
    artifact['cb_configs'].append(_cb(18,chunk,True))
    if sum(c['total_size'] for c in artifact['cb_configs'])>_BUDGET:
        raise ValueError('score capture exceeds diagnostic PROGRAM L1 CB budget')
    artifact['num_tensors']=6
    for kernel in artifact['kernels']:
        kernel['cpp_source']=re.sub(r'get_tensor_accessor_args_cta_offset<(\d+),17>',
            r'get_tensor_accessor_args_cta_offset<\1,18>',kernel['cpp_source'])
    compute=artifact['kernels'][1]
    source=compute['cpp_source']
    source=_replace(source,'cb_reserve_back(tt::CBIndex::c_17, Sk_chunk_t);\n        for',
        'cb_reserve_back(tt::CBIndex::c_17, Sk_chunk_t);\n        cb_reserve_back(tt::CBIndex::c_18, Sk_chunk_t);\n        for')
    source=_replace(source,'pack_tile(n, tt::CBIndex::c_17);',
        '''pack_tile(n, tt::CBIndex::c_17);
            pack_reconfig_data_format(tt::CBIndex::c_18);
            pack_tile(n, tt::CBIndex::c_18);''')
    source=_replace(source,
        'pack_tile</* out_of_order */ true>(/* dst */ 0, tt::CBIndex::c_17, /* offset */ n);',
        '''pack_tile</* out_of_order */ true>(/* dst */ 0, tt::CBIndex::c_17, /* offset */ n);
                pack_reconfig_data_format(tt::CBIndex::c_18);
                pack_tile</* out_of_order */ true>(/* dst */ 0, tt::CBIndex::c_18, /* offset */ n);''')
    source=_replace(source,'// Done with this chunk\'s K block.',
        '''// All causal stamps are complete before diagnostic publication.
        cb_push_back(tt::CBIndex::c_18, Sk_chunk_t);
        // Done with this chunk's K block.''')
    compute['cpp_source']=source
    writer=artifact['kernels'][2]
    writer['tensor_indices'].append(5)
    source=writer['cpp_source']
    prefix=f'''void kernel_main() {{
    constexpr uint32_t capture_cb=tt::CBIndex::c_18;
    const uint32_t capture_addr=get_common_arg_val<uint32_t>(2);
    constexpr auto capture_args=TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<5,18>(),0>();
    const auto capture_accessor=TensorAccessor(capture_args,capture_addr,4096);
    auto drain_score_chunks = [&](const uint32_t row) {{
        const uint32_t q_tile=row%{tiles}u;
        const uint32_t count=((q_tile+1u+{chunk-1}u)/{chunk}u)*{chunk}u;
        for (uint32_t k_tile=0; k_tile<count; k_tile+={chunk}u) {{
            cb_wait_front(capture_cb,{chunk}u);
            const uint32_t address=get_read_ptr(capture_cb);
            for (uint32_t n=0; n<{chunk}u; ++n)
                noc_async_write_page(row*{tiles}u+k_tile+n,capture_accessor,address+n*4096u);
            noc_async_write_barrier();
            cb_pop_front(capture_cb,{chunk}u);
        }}
    }};
'''
    source=_replace(source,'void kernel_main() {',prefix)
    source=_replace(source,'auto write_row = [&](const uint32_t r) {',
        'auto write_row = [&](const uint32_t r) {\n        drain_score_chunks(r);')
    source=_replace(source,'for (uint32_t r = start_row; r < end_row; r++) {',
        'for (uint32_t r = start_row; r < end_row; r++) {\n        drain_score_chunks(r);')
    writer['cpp_source']=source
    # Full resulting descriptor/source participates in the operation hash;
    # retain SDK and owned numerical helper provenance separately.
    return artifact,provenance


@lru_cache(maxsize=8)
def build_tt_lang_sdpa_score_capture(plan):
    shape=sdpa_score_capture_shape(plan)
    artifact,provenance=sdpa_score_capture_program(plan)
    signature=dict(version='sdpa-fp32-score-capture-v1',plan=vars(plan),
        diagnostic_only=True,capture_shape=shape,program=artifact,provenance=provenance)
    digest=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl=ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=(1,1))
    def probe(q,k,v,out,lse,scores):
        incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1),block_count=1)
        outgoing=ttl.make_dataflow_buffer_like(out,shape=(1,1),block_count=1)
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx=ttl.copy(q[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as result: result.store(value)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:
                tx=ttl.copy(value,out[0:1,0:1]);tx.wait()

    @tt_lang_operation(operation_id='tt_finetune.sdpa_score_capture.'+digest[:24],
        arg_roles=('in',)*3+('out',)*3,version_tag='sdpa-score-capture-v1-'+digest)
    def operation(q,k,v,out,lse,scores):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(q,k,v,out,lse,scores)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=6
        compiled.serialized_program_override=artifact
        return result

    def checked(q,k,v,out,lse,scores):
        values=(q,k,v,out,lse,scores)
        shapes=(plan.q_shape,plan.kv_shape,plan.kv_shape,plan.q_shape,plan.stats_shape,shape)
        if (q.device.type!='xla' or len({id(x) for x in values})!=6
            or any(x.device!=q.device or tuple(x.shape)!=s
                or x.dtype!=(torch.bfloat16 if i<4 else torch.float32)
                for i,(x,s) in enumerate(zip(values,shapes,strict=True)))):
            raise ValueError('score capture requires distinct matching tiled XLA operands')
        return operation(*values)
    checked.__dict__.update(operation.__dict__)
    checked.capture_shape=shape
    checked.diagnostic_only=True
    checked.sdk_provenance=provenance
    checked.artifact_sha256=digest
    checked._debug_program_sequence=(artifact,)
    return checked
