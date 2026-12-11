"""Fixed-tile stages for multipass two-axis eager softmax, experimental.

Follow the actual TTNN FPU subtract / SFPU exp / FPU sum / SFPU reciprocal /
FPU normalize ordering, not an online-normalize-after-PV substitution. This
retains the eventual BF16 probability boundary before PV. A stage owns one
32x32 score tile and a compact row-stat tile, never a sequence-wide matrix.
Component and whole-model exactness must be established independently.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_streaming_row_carry import StreamingRowCarryPlan

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class TiledSoftmaxStagePlan:
    stage:str
    math_approx_mode:bool=True

    def __post_init__(self):
        if type(self.stage) is not str or self.stage not in ('exp','reciprocal','normalize') or type(self.math_approx_mode) is not bool:
            raise ValueError('tiled softmax needs an explicit exp/reciprocal/normalize stage and approximation contract')

    def program(self):
        # Reuse the already validated fixed-tile reader/writer and four-CB ABI.
        # RHS and scaler are consumed even when a stage does not use them.
        program=StreamingRowCarryPlan(1,'sum',False).program()
        prefix='''
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
void kernel_main() {
    binary_op_init_common(0,1,3);
    cb_wait_front(0,1); cb_wait_front(1,1); cb_wait_front(2,1);
'''
        if self.stage=='exp':
            body=f'''
    exp_tile_init<{int(self.math_approx_mode)}>();
    sub_bcast_cols_init_short(0,1);
    tile_regs_acquire();
    sub_tiles_bcast_cols(0,1,0,0,0);
    exp_tile<{int(self.math_approx_mode)}>(0);
'''
        elif self.stage=='normalize':
            body='''
    mul_bcast_cols_init_short(0,1);
    tile_regs_acquire();
    mul_tiles_bcast<BroadcastType::COL>(0,1,0,0,0);
'''
        else:
            # Match TTNN's reciprocal on the complete FP32 accumulated sum.
            # Its reduce packer mask publishes only column0; padding remains
            # zero, not recip(0)=Inf. No redundant reduction is performed.
            body='''
    reconfig_data_format(0,2);
    reduce_init<PoolType::SUM,ReduceDim::REDUCE_ROW>(0,2,3);
    copy_tile_to_dst_init_short(0);
    tile_regs_acquire();
    copy_tile(0,0,0);
    recip_tile_init(); recip_tile(0);
'''
        suffix='''
    tile_regs_commit(); cb_reserve_back(3,1); tile_regs_wait();
    pack_tile(0,3); tile_regs_release(); cb_push_back(3,1);
    cb_pop_front(0,1); cb_pop_front(1,1); cb_pop_front(2,1);
'''
        if self.stage=='reciprocal':suffix+='    reduce_uninit(0);\n'
        program['kernels'][1]['cpp_source']=prefix+body+suffix+'}\n'
        config=program['kernels'][1]['kernel_config']
        config['math_approx_mode']=self.math_approx_mode
        config['unpack_to_dest_modes']=['Fp32' if self.stage=='reciprocal' and i==0 else 'Default' for i in range(32)]
        return program

    def identity(self):
        spec=dict(plan=vars(self),program=self.program(),version=1,
            sdk_reduce_identity=StreamingRowCarryPlan(1,'sum',False).identity(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=8)
def build_tiled_softmax_stage(plan):
    if not isinstance(plan,TiledSoftmaxStagePlan):raise ValueError('tiled softmax requires its typed fixed-tile stage plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1,1))
    def probe(tile,statistics,output):
        incoming=ttl.make_dataflow_buffer_like(tile,shape=(1,1))
        row=ttl.make_dataflow_buffer_like(statistics,shape=(1,1))
        target=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx=ttl.copy(tile[0:1,0:1],value);tx.wait()
            with row.reserve() as value:
                tx=ttl.copy(statistics[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with row.wait() as statistic:
                    with target.reserve() as result:result.store(value+statistic)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx=ttl.copy(value,output[0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    @tt_lang_operation(operation_id='tt_finetune.tiled_softmax_stage.'+identity,
        arg_roles=('in','in','out'),version_tag='tiled-softmax-stage-v1-'+identity)
    def operation(tile,statistics,output):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(tile,statistics,output)
        compiled=compiled_ttl_program(probe)
        compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation.programs=[program];operation.output_shape=(32,32)
    operation.artifact_format=4;operation.safe_default=False
    operation.public_custom_calls=operation.physical_programs=1
    operation.source_geometry_identity=identity;operation._ttl_program=probe
    @wraps(operation)
    def checked(tile,statistics,output):
        if (tile.device.type!='xla' or any(v.dtype!=torch.float32 or v.device!=tile.device or tuple(v.shape)!=(32,32)
                for v in (tile,statistics,output))):
            raise ValueError('tiled softmax stage changed its fixed native tile/statistics ABI')
        return operation(tile,statistics,output)
    return checked
