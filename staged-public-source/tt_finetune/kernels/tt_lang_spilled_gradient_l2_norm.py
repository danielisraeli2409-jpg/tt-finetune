"""Bounded native storage between the existing exact W and H norm stages.

No partial sums, new reduction tree, host norm arithmetic or changed BF16
boundary. The existing W reduction already packs FP32 row tiles; stage one
publishes those exact tiles to private DRAM, stage two streams them through
the existing complete H reduction. This is a program-capacity candidate,
not numerical or whole-model acceptance.
"""
from copy import copy
from functools import lru_cache
import hashlib
from pathlib import Path

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_program_composition import compiled_ttl_program
from .tt_lang_grouped_gradient_l2_norm import GROUPED_NORM_CB_BUDGET, norm_job_schedule

ttl=None
tt_lang_operation=None
SPILLED_NORM_CORE_COUNT=64


def spilled_norm_geometry(plan,role_indices):
    """Exact periodic role pages and FP32 row scratch, never model identities."""
    plan = norm_job_schedule(plan)
    count=len(plan.slices)//plan.layer_count
    if (not isinstance(role_indices,tuple) or not role_indices or
            any(type(i) is not int or not 0<=i<count for i in role_indices) or
            tuple(sorted(set(role_indices)))!=role_indices):
        raise ValueError('spilled norms require sorted unique actual per-layer roles')
    roles=tuple(plan.slices[i] for i in role_indices)
    heights=tuple((r.logical_shape[0]+31)//32 for r in roles)
    widths=tuple((r.logical_shape[1]+31)//32 for r in roles)
    offsets=tuple(r.page_offset for r in roles)
    if not count or len(plan.slices)!=count*plan.layer_count:
        raise ValueError('spilled norms require complete periodic logical roles')
    for layer in range(plan.layer_count):
        for i,role in zip(role_indices,roles,strict=True):
            actual=plan.slices[layer*count+i]
            if (actual.logical_shape!=role.logical_shape or
                    actual.page_offset!=role.page_offset+layer*plan.layer_gradient_pages):
                raise ValueError('spilled norms require exact layer-periodic gradient pages')
    if any(h*w<=1 for h,w in zip(heights,widths,strict=True)):
        raise ValueError('single-tile norms must retain their original direct scalar reduction')
    # Gradient2/scaler1 BF16, squareW BF16, row output2 FP32.
    w_bytes=(3+max(widths))*2048+2*4096
    # Rows2/h_scaler1 FP32, scaler/sum/norm/exponent each1 BF16.
    h_bytes=3*4096+4*2048
    if max(w_bytes,h_bytes)>GROUPED_NORM_CB_BUDGET:
        raise ValueError('one W-stage row exceeds native L1 capacity; DRAM row spool cannot split its reduction')
    starts=[]
    cursor=0
    for height in heights:
        starts.append(cursor)
        cursor+=height
    return dict(jobs=len(roles)*plan.layer_count,roles=len(roles),output_roles_per_layer=count,
        output_role_indices=role_indices,layer_count=plan.layer_count,
        page_offsets=offsets,heights=heights,widths=widths,row_offsets=tuple(starts),
        layer_page_stride=plan.layer_gradient_pages,row_layer_stride=cursor,
        row_shape=(cursor*plan.layer_count*32,32),row_bytes=cursor*plan.layer_count*4096,
        w_cb_bytes=w_bytes,h_cb_bytes=h_bytes)


def plan_grouped_norm_execution(plan, *, staged_reduction, excluded_roles=(),
                                l1_budget_bytes=GROUPED_NORM_CB_BUDGET):
    """Keep legacy scheduling when it fits; spool ONLY individually tall jobs."""
    from .tt_lang_grouped_gradient_l2_norm import plan_grouped_norm_batches,grouped_norm_cb_bytes
    if type(l1_budget_bytes) is not int or not 0 < l1_budget_bytes <= GROUPED_NORM_CB_BUDGET:
        raise ValueError("Grouped norm L1 budget must fit the existing owner ceiling")
    plan = norm_job_schedule(plan)
    count=len(plan.slices)//plan.layer_count
    if (type(excluded_roles)is not tuple or excluded_roles!=tuple(sorted(set(excluded_roles)))
            or any(type(i)is not int or not 0<=i<count for i in excluded_roles)):
        raise ValueError('excluded norms must identify actual unique independently owned roles')
    oversized=tuple(i for i,r in enumerate(plan.slices[:count]) if i not in excluded_roles and grouped_norm_cb_bytes(
        ((r.logical_shape[0]+31)//32,),((r.logical_shape[1]+31)//32,),
        staged_reduction=staged_reduction)>l1_budget_bytes)
    if not oversized:
        if excluded_roles:
            fitting=tuple(i for i in range(count)if i not in excluded_roles)
            return (plan_grouped_norm_batches(plan,staged_reduction=staged_reduction,
                jobs_per_layer_indices=fitting,l1_budget_bytes=l1_budget_bytes)
                if fitting else ()),()
        return plan_grouped_norm_batches(plan,staged_reduction=staged_reduction,
            l1_budget_bytes=l1_budget_bytes),()
    if not staged_reduction:
        raise ValueError('row spool cannot replace an unstaged scalar reduction')
    spill = spilled_norm_geometry(plan, oversized)
    if max(spill["w_cb_bytes"], spill["h_cb_bytes"]) > l1_budget_bytes:
        raise ValueError("Original row-spool stages exceed the selected L1 budget")
    fitting=tuple(i for i in range(count) if i not in oversized and i not in excluded_roles)
    batches=plan_grouped_norm_batches(plan,staged_reduction=True,jobs_per_layer_indices=fitting,
        l1_budget_bytes=l1_budget_bytes) if fitting else ()
    return batches,oversized


def spilled_norm_h_intervals(geometry):
    """One complete H job per core; never split a logical reduction.

    The standalone H program is exact for one job/core, but replaying a second
    job stalls on the qualified runtime (64-job vs66-job component controls).
    Keep disjoint global job intervals in one composed owner and one norm arena.
    This bounds execution scheduling, not accumulation or model semantics.
    """
    jobs=geometry['jobs']
    if type(jobs) is not int or jobs<=0:
        raise ValueError('spilled H scheduling requires positive actual jobs')
    return tuple((begin,min(begin+SPILLED_NORM_CORE_COUNT,jobs))
        for begin in range(0,jobs,SPILLED_NORM_CORE_COUNT))


def _compute_source(stage,*,multiply_sqrt_contract,scalar_power_contract,bf16_rounding_contract):
    """Inherit the accepted arithmetic bodies; assert their structural boundary."""
    if stage not in ('w','h') or not (multiply_sqrt_contract or scalar_power_contract):
        raise ValueError('row spool requires an explicit staged W/FP32/H norm contract')
    if multiply_sqrt_contract and scalar_power_contract:
        raise ValueError('norm arithmetic contracts are mutually exclusive')
    if bf16_rounding_contract and not multiply_sqrt_contract:
        raise ValueError('BF16 rounding requires the multiply/sqrt contract')
    source=Path(__file__).with_name('cpp').joinpath('grouped_gradient_l2_norm_compute.cpp').read_text()
    prefix,body=source.split('void kernel_main() {',1)
    def between(start,end):
        assert body.count(start)==1 and body.count(end)==1,'accepted staged norm source changed'
        return body.split(start,1)[1].split(end,1)[0]
    if stage=='w':
        squares='auto produce_squares ='+between('auto produce_squares =',
            '\n\n#if @STAGED_REDUCTION@\n        if (pages > 1)')
        row='compute_kernel_lib::reduce<'+between('                compute_kernel_lib::reduce<',
            '\n            }\n            // TTNN\'s H stage')
        math=squares+'\nfor (uint32_t row=0; row<height_tiles; ++row) {\nproduce_squares(width_tiles);\n'+row+'\n}\n'
        declarations='''constexpr uint32_t cb_gradient_id=get_compile_time_arg_val(0);
constexpr uint32_t cb_scaler_id=get_compile_time_arg_val(1);
constexpr uint32_t cb_square_id=get_compile_time_arg_val(2);
constexpr uint32_t cb_row_sum_id=get_compile_time_arg_val(3);
CircularBuffer gradient(cb_gradient_id),square(cb_square_id);
compute_kernel_hw_startup(cb_gradient_id,cb_gradient_id,cb_square_id);'''
    else:
        h='// TTNN\'s H stage'+between('// TTNN\'s H stage',
            '\n            h_scaler.pop_front(1);')+'\nh_scaler.pop_front(1);\n'
        sqrt='sum.wait_front(1);'+between('        sum.wait_front(1);',
            '\n        CircularBuffer scaler(cb_scaler_id);')
        # In the combined owner W reduction already waited for this retained
        # unit scaler. The independent H program must establish that producer
        # boundary itself before the unchanged BF16-to-FP32 scaler copy.
        math='CircularBuffer retained_scaler(cb_scaler_id);retained_scaler.wait_front(1);\n'+h+sqrt
        declarations='''constexpr uint32_t cb_row_sum_id=get_compile_time_arg_val(0);
constexpr uint32_t cb_scaler_id=get_compile_time_arg_val(1);
constexpr uint32_t cb_sum_id=get_compile_time_arg_val(2);
constexpr uint32_t cb_norm_id=get_compile_time_arg_val(3);
constexpr uint32_t cb_exponent_id=get_compile_time_arg_val(4);
constexpr uint32_t cb_h_scaler_id=get_compile_time_arg_val(5);
CircularBuffer sum(cb_sum_id),norm(cb_norm_id),exponent(cb_exponent_id);
compute_kernel_hw_startup(cb_row_sum_id,cb_row_sum_id,cb_sum_id);'''
    result=prefix+'''void kernel_main() {
constexpr uint32_t jobs=@JOBS@,roles=@ROLES@;
constexpr uint32_t heights[roles]={@HEIGHTS@},widths[roles]={@WIDTHS@};
const uint32_t node=get_absolute_logical_y()*8+get_absolute_logical_x();
'''+declarations+'''
for(uint32_t job=node;job<jobs;job+=64) {
const uint32_t height_tiles=heights[job%roles],width_tiles=widths[job%roles];
const uint32_t pages=height_tiles*width_tiles;
'''+math+'''
CircularBuffer scaler(cb_scaler_id);scaler.pop_front(1);
}
}
'''
    for marker,value in {'@STAGED_REDUCTION@':1,'@MULTIPLY_SQRT_CONTRACT@':int(multiply_sqrt_contract),
        '@SCALAR_POWER_CONTRACT@':int(scalar_power_contract),'@BF16_ROUNDING_CONTRACT@':int(bf16_rounding_contract),
        '@APPLY_SQRT@':1}.items():
        result=result.replace(marker,str(value))
    return result


def _sources(stage,geometry,**contracts):
    cpp=Path(__file__).with_name('cpp')
    sources=dict(compute=_compute_source(stage,**contracts),
        read=cpp.joinpath('spilled_gradient_l2_norm_read.cpp').read_text(),
        write=cpp.joinpath('spilled_gradient_l2_norm_write.cpp').read_text())
    substitutions={'@W_STAGE@':str(int(stage=='w')),'@CB_COUNT@':'4' if stage=='w' else '6',
        '@JOBS@':str(geometry['jobs']),'@ROLES@':str(geometry['roles']),
        '@HEIGHTS@':','.join(map(str,geometry['heights'])),'@WIDTHS@':','.join(map(str,geometry['widths'])),
        '@GRADIENT_OFFSETS@':','.join(map(str,geometry['page_offsets'])),
        '@ROW_OFFSETS@':','.join(map(str,geometry['row_offsets'])),
        '@OUTPUT_ROLES@':str(geometry['output_roles_per_layer']),
        '@OUTPUT_INDICES@':','.join(map(str,geometry['output_role_indices'])),
        '@GRADIENT_STRIDE@':str(geometry['layer_page_stride']),
        '@ROW_STRIDE@':str(geometry['row_layer_stride'])}
    for role,source in sources.items():
        for marker,value in substitutions.items():
            source=source.replace(marker,value)
        if '@' in source:
            raise RuntimeError('unresolved spilled norm native source marker')
        if 'job_interval' in geometry:
            begin,end=geometry['job_interval']
            node='const uint32_t node=get_absolute_logical_y()*8+get_absolute_logical_x();'
            assert source.count(node)==1 and source.count('job<jobs;')==1
            source=source.replace(node,
                f'const uint32_t node={begin}+get_absolute_logical_y()*8+get_absolute_logical_x();')
            source=source.replace('job<jobs;',f'job<{end};')
        sources[role]=source
    return sources


def _install(program,stage,geometry,**contracts):
    compiled=compiled_ttl_program(program)
    expected=4 if stage=='w' else 5
    if len(compiled.cb_configs)!=expected:
        raise RuntimeError('spilled norm CB descriptor contract changed')
    if stage=='w':
        compiled.cb_configs[2].block_count=max(geometry['widths'])
    else:
        h_scaler=copy(compiled.cb_configs[0])
        h_scaler.block_count=1
        h_scaler._cb_index=5
        compiled.cb_configs.append(h_scaler)
        # The compile-only typecast marks rows for full-FP32 SFPU unpack,
        # but the replaced native H body uses the accepted GMPOOL reduction.
        # Preserve its original default (TF32/FPU) input contract instead.
        import ttnn
        for config in compiled.kernel_configs:
            if not hasattr(config,'unpack_to_dest_mode'):
                continue
            while len(config.unpack_to_dest_mode)<64:
                config.unpack_to_dest_mode.append(ttnn.UnpackToDestMode.Default)
            config.unpack_to_dest_mode[0]=ttnn.UnpackToDestMode.Default
    sources=_sources(stage,geometry,**contracts)
    paths={}
    for path,thread in compiled.kernel_paths:
        path=Path(path)
        role='compute' if thread=='compute' else 'read' if 'read' in path.name else 'write' if 'write' in path.name else None
        if role is None or role in paths:
            raise RuntimeError('spilled norm native kernel roles changed')
        paths[role]=path
    if set(paths)!=set(sources):
        raise RuntimeError('spilled norm requires one reader, compute and writer')
    for role,path in paths.items():
        path.write_text(sources[role])


@lru_cache(maxsize=16)
def build_spilled_norm_stage(*,stage,plan,role_indices,multiply_sqrt_contract=False,scalar_power_contract=False,
                             bf16_rounding_contract=False,job_interval=None):
    geometry=spilled_norm_geometry(plan,role_indices)
    if job_interval is not None:
        if (stage!='h' or not isinstance(job_interval,tuple) or len(job_interval)!=2 or
                any(type(value) is not int for value in job_interval) or
                not 0<=job_interval[0]<job_interval[1]<=geometry['jobs'] or
                job_interval[1]-job_interval[0]>SPILLED_NORM_CORE_COUNT):
            raise ValueError('spilled H interval must own1..64 complete global jobs')
        if job_interval!=(0,geometry['jobs']):
            geometry={**geometry,'job_interval':job_interval}
    elif stage=='h' and geometry['jobs']>SPILLED_NORM_CORE_COUNT:
        raise ValueError('spilled H multi-job replay requires bounded native intervals')
    contracts=dict(multiply_sqrt_contract=multiply_sqrt_contract,scalar_power_contract=scalar_power_contract,
        bf16_rounding_contract=bf16_rounding_contract)
    _compute_source(stage,**contracts)  # Fail before importing a device runtime.
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    if stage=='w':
        @ttl.operation(grid='full',fp32_dest_acc_en=True)
        def program(incoming,scalars,out):
            gradient=ttl.make_dataflow_buffer_like(incoming,shape=(1,1),block_count=2)
            scaler=ttl.make_dataflow_buffer_like(scalars,shape=(1,1),block_count=1)
            square=ttl.make_dataflow_buffer_like(incoming,shape=(1,1),block_count=1)
            rows=ttl.make_dataflow_buffer_like(out,shape=(1,1),block_count=2)
            @ttl.datamovement()
            def read():
                with scaler.reserve() as v:
                    tx=ttl.copy(scalars[0:1,0:1],v);tx.wait()
                with gradient.reserve() as v:
                    tx=ttl.copy(incoming[0:1,0:1],v);tx.wait()
            @ttl.compute()
            def compute():
                with gradient.wait() as v:
                    with square.reserve() as result:result.store(v*v)
                with square.wait() as v:
                    scaler.wait().pop()
                    # Compile-only dtype bridge. _install replaces this body
                    # with the accepted W reduction's exact FP32 packing.
                    with rows.reserve() as result:result.store(ttl.math.typecast(v,torch.float32))
            @ttl.datamovement()
            def write():
                with rows.wait() as v:
                    tx=ttl.copy(v,out[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid='full',fp32_dest_acc_en=True)
        def program(incoming,scalars,out):
            rows=ttl.make_dataflow_buffer_like(incoming,shape=(1,1),block_count=2)
            scaler=ttl.make_dataflow_buffer_like(scalars,shape=(1,1),block_count=1)
            summed=ttl.make_dataflow_buffer_like(out,shape=(1,1),block_count=1)
            norm=ttl.make_dataflow_buffer_like(out,shape=(1,1),block_count=1)
            exponent=ttl.make_dataflow_buffer_like(scalars,shape=(1,1),block_count=1)
            @ttl.datamovement()
            def read():
                with scaler.reserve() as v:
                    tx=ttl.copy(scalars[0:1,0:1],v);tx.wait()
                with exponent.reserve() as v:
                    tx=ttl.copy(scalars[1:2,0:1],v);tx.wait()
                with rows.reserve() as v:
                    tx=ttl.copy(incoming[0:1,0:1],v);tx.wait()
            @ttl.compute()
            def compute():
                with rows.wait() as v:
                    # Compile-only inverse bridge; native H reduction owns the
                    # actual FP32 accumulation and BF16 result boundary.
                    with summed.reserve() as result:result.store(ttl.math.typecast(v,torch.bfloat16))
                with summed.wait() as v:
                    scaler.wait().pop();exponent.wait().pop()
                    with norm.reserve() as result:result.store(ttl.sqrt(v))
            @ttl.datamovement()
            def write():
                with norm.wait() as v:
                    tx=ttl.copy(v,out[0:1,0:1]);tx.wait()
    version='exact-row-dram-gmpool-v2' if 'job_interval' not in geometry else 'exact-row-dram-gmpool-onejob-v1'
    digest=hashlib.sha256(repr((stage,geometry,contracts,version)).encode()).hexdigest()[:16]
    @tt_lang_operation(operation_id=f'tt_finetune.spilled_norm_{stage}.{digest}',
        arg_roles=('in','in','out'),version_tag=f'exact-row-dram-{stage}-{digest}')
    def operation(incoming,scalars,out):
        _clear_ttl_compile_wrapper_cache(program)
        result=program(incoming,scalars,out)
        _install(program,stage,geometry,**contracts)
        return result
    operation._ttl_program=program
    operation.geometry=geometry
    operation.stage=stage
    operation.safe_default=False
    return operation
