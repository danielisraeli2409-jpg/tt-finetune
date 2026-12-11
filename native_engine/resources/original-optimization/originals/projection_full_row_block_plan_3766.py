"""Scoped projection reuse candidate: maximize row block within actual L1."""
import copy,math
from projection_output_block_plan_3740 import plan as previous_plan

def plan(a,b,config,*,l1_pool=1395968,reserve=131072):
    previous_plan(a,b,config,l1_pool=l1_pool,reserve=reserve)
    gx,gy=(config['compute_with_storage_grid_size'][k]for k in('x','y'))
    for height in (16,8,4,2):
        core_m=math.ceil(math.ceil(a[0]/32/gy)/height)*height
        cb=2*2048*(height+config['out_block_w'])+height*config['out_block_w']*(2048+4096)
        if cb+reserve>l1_pool:continue
        new=copy.deepcopy(config);new.update(out_block_h=height,per_core_m=core_m)
        assert {k for k in config if config[k]!=new[k]}<={'per_core_m','out_block_h'}
        return new,dict(status='EXPERIMENTAL_MAXIMUM_FITTING_OUTPUT_ROW_BLOCK',CB_bytes_per_core=cb,
            code_workspace_reserve_bytes=reserve,allocator_L1_pool_per_core=l1_pool,actual_complete_L1_peak='UNKNOWN',
            original_K1_subblock_grid_column_placement_and_precision_unchanged=True,
            old_M_blocks_per_core=math.ceil(config['per_core_m']/config['out_block_h']),candidate_M_blocks_per_core=core_m//height,
            no_performance_acceptance=True)
    raise ValueError('L1_OUTPUT_ROW_BLOCK_EXCLUSION')
