"""Experimental L1-bounded output-row reuse; never changes K/reduction phases."""
import copy,math

def plan(a,b,config,*,l1_pool=1395968,reserve=131072):
    if len(a)!=2 or len(b)!=2 or a[1]!=b[1] or any(x%32 for x in a+b):
        raise ValueError('EXPERIMENTAL_TRANSPOSE_B_ALIGNED_BF16_MATRIX_REQUIRED')
    old=copy.deepcopy(config)
    if old['in0_block_w']!=1 or old['out_subblock_h']!=1 or old['fuse_batch'] or old['transpose_mcast']:
        raise ValueError('QUALIFIED_K1_NONBATCHED_ROW_SUBBLOCK_REQUIRED')
    gx,gy=(old['compute_with_storage_grid_size'][k]for k in ('x','y'))
    mt=a[0]//32;minimum=math.ceil(mt/gy)
    if math.ceil((b[0]//32)/old['per_core_n'])>gx:
        raise ValueError('GRID_N_RESOURCE_EXCLUSION')
    # Actual SDK 2D factory: double-buffered BF16 inputs, separate BF16 output
    # and FP32 partials. This is a scoped CB estimate, not total measured L1.
    for height in (4,2):
        core_m=math.ceil(minimum/height)*height
        if math.ceil(mt/core_m)>gy:continue
        cb_bytes=2*2048*(height+old['out_block_w'])+height*old['out_block_w']*(2048+4096)
        if cb_bytes+reserve>l1_pool:continue
        candidate=copy.deepcopy(old);candidate.update(per_core_m=core_m,out_block_h=height)
        assert {k for k in old if old[k]!=candidate[k]}<={'per_core_m','out_block_h'}
        return candidate,dict(status='EXPERIMENTAL_OUTPUT_ROW_REUSE_PLAN',CB_bytes_per_core=cb_bytes,
            code_workspace_reserve_bytes=reserve,allocator_L1_pool_per_core=l1_pool,
            actual_complete_L1_peak='UNKNOWN',original_K1_and_subblock_and_precision_unchanged=True,
            old_M_blocks_per_core=math.ceil(old['per_core_m']/old['out_block_h']),
            candidate_M_blocks_per_core=core_m//height,active_worker_rows=math.ceil(mt/core_m),
            performance='UNKNOWN;COMPONENT_AND_FULL_STEP_MEASUREMENTS_REQUIRED')
    raise ValueError('EXPERIMENTAL_OUTPUT_ROW_REUSE_L1_EXCLUSION')
