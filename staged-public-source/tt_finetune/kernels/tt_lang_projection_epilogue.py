"""Geometry-driven fused BF16 TTNN projection epilogue.

Keep the generic binary-ng SFPU/DEST contract separate from resident numerical
owners. Three distinct BF16 PACK boundaries remain; no per-tile DEST mode change.
The complete local scaled batch resides in bounded L1. Oversized optional stages
retain the existing native literal owner; public geometry is never vetoed here.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

CPP = Path(__file__).with_name('cpp')
PROJECTION_EPILOGUE_CB_LIMIT = 1395968


def projection_epilogue_cb_bytes(rows, columns):
    jobs = rows // 32 * (columns // 32)
    return (8 + (jobs + 109) // 110) * 2048

@dataclass(frozen=True)
class ProjectionEpiloguePlan:
    rows: int
    columns: int
    scale: float

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 or n % 32 for n in (self.rows, self.columns)):
            raise ValueError('projection epilogue requires positive tiled matrix geometry')
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('projection epilogue requires positive finite scale')
        if self.cb_bytes > PROJECTION_EPILOGUE_CB_LIMIT:
            raise ValueError('optional projection epilogue local stage exceeds qualified P150a L1')

    @property
    def jobs(self): return self.rows // 32 * (self.columns // 32)
    @property
    def jobs_per_core(self): return (self.jobs + 109) // 110
    @property
    def cb_bytes(self): return projection_epilogue_cb_bytes(self.rows, self.columns)

    def program(self):
        import torch
        half = int(torch.tensor(self.scale, dtype=torch.bfloat16).view(torch.int16)) & 65535
        values = {'@LOCAL_JOBS@': self.jobs_per_core, '@TOTAL_JOBS@': self.jobs, '@SCALE_HALF@': half}
        def source(role):
            body = (CPP / ('projection_bf16_epilogue_' + role + '.cpp')).read_text()
            for key, value in values.items(): body = body.replace(key, str(value))
            if '@' in body: raise ValueError('unbound projection epilogue source marker')
            return body
        blocks = (2, 2, self.jobs_per_core, 2, 1, 1)
        return dict(format_version=1, num_tensors=3, num_pipe_sync_semaphores=0,
            core_range=dict(start=[0, 0], end=[10, 9]),
            cb_configs=[dict(buffer_index=i, data_format='BFloat16', page_size=2048,
                total_size=n*2048, num_tiles=1, block_count=n) for i, n in enumerate(blocks)],
            kernels=[dict(thread_type='noc', cpp_source=source('reader'), tensor_indices=[0, 1], kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute', cpp_source=source('compute'), tensor_indices=[], kernel_config=dict(type='ComputeKernelConfig',
                    math_fidelity='HiFi4', fp32_dest_acc_en=False, math_approx_mode=True, packer_l1_acc=False, dst_full_sync_en=False,
                    unpack_to_dest_modes=['Fp32' if i in (1, 4, 5) else 'Default' for i in range(32)])),
                dict(thread_type='noc', cpp_source=source('writer'), tensor_indices=[2], kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        return hashlib.sha256(json.dumps(dict(geometry=vars(self), program=self.program(),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()

def fuse_projection_epilogue_sequence(programs,plan,*,has_bias):
    from tt_finetune.kernels.tt_lang_program_composition import bind_serialized_child
    output=5 if has_bias else 4
    base,delta,scalar,scaled=(output+2,output+3,output+4,output+5)
    expected=[dict(operation='ttnn.full',operand_indices=[scalar],fill_value=float(plan.scale)),
        dict(operation='ttnn.multiply',operand_indices=[delta,scalar,scaled]),
        dict(operation='ttnn.add',operand_indices=[base,scaled,output])]
    starts=[i for i in range(len(programs)-2) if programs[i:i+3]==expected]
    if len(starts)!=1:raise RuntimeError('literal projection epilogue contract changed')
    index=starts[0]
    child=bind_serialized_child(plan.program(),{0:base,1:delta,2:output})
    result=[*deepcopy(programs[:index]),child,*deepcopy(programs[index+3:])]
    # The only removed private tensor IDs are the scalar and DRAM-scaled delta.
    for item in result:
        ids=item.get('operand_indices',[])
        if scalar in ids or scaled in ids:raise RuntimeError('removed epilogue private tensor still consumed')
    return result
