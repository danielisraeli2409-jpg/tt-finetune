"""Two qualified attention phases behind one actual Metal kernel_main.

Prototype only: explicit geometry, unchanged numerical phase bodies, separate
CB epochs, same output-row ownership. No Trace Replay or HOST phase callback.
DRAM statistics stay visible for later adjoints; this first region does not
claim a complete autonomous layer/step or a complete-step speed improvement.
"""
import copy
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib,json
from pathlib import Path
import torch
from tt_finetune.kernels.resident_layer_source_composer import ResidentKernelPhase,compose_resident_kernel_phases
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from .query_chunk_statistics_only_3019 import StatisticsOnlyQueryChunkForward
from .query_reader_invariant_L1_3111 import ReaderTransportBackward
from .query_chunk_boolean_mask_cache_3001 import transform as mask_cache
from .query_reader_complete_overwrite_3014 import transform as complete_overwrite
from .resident_CB_source_relocation_3155 import relocate,specialize_literal_conditionals

CONTRACT='resident_rectangular_FP32_statistics_row_correction_v5_current_reader_transport'
ttl=None
tt_lang_operation=None

@dataclass(frozen=True)
class ResidentStatisticsCorrection:
    geometry:QueryChunkGeometry

    @property
    def core_grid(self):return StatisticsOnlyQueryChunkForward(self.geometry).core_grid
    @property
    def arg_roles(self):return ('in',)*4+('out',)*4
    @property
    def shapes(self):
        p=StatisticsOnlyQueryChunkForward(self.geometry)
        return (p.vector_shape,p.key_value_shape,p.key_value_shape,p.vector_shape,
                p.vector_shape,p.statistics_shape,p.statistics_shape,p.statistics_shape)

    def compose(self):
        fp=StatisticsOnlyQueryChunkForward(self.geometry)
        forward=complete_overwrite(fp,mask_cache(fp,fp.program()))
        backward=ReaderTransportBackward(self.geometry,'row_correction').program()
        assert forward['core_range']==backward['core_range']
        assert forward['num_pipe_sync_semaphores']==backward['num_pipe_sync_semaphores']==0
        offset=(max(c['buffer_index']for c in forward['cb_configs'])//8+1)*8
        maximum=offset+max(c['buffer_index']for c in backward['cb_configs'])
        if maximum>=64:raise ValueError('RESIDENT_REGION_CB_ID_FIT_REQUIRES_DIFFERENT_PLAN')
        cbs=copy.deepcopy(forward['cb_configs'])
        for cb in backward['cb_configs']:
            cb=copy.deepcopy(cb);cb['buffer_index']+=offset;cbs.append(cb)
        assert len({c['buffer_index']for c in cbs})==len(cbs)
        count=len(cbs);kernels=[];proofs=[]
        port_maps=({0:0,1:1,2:2,3:4,4:5,5:6},{0:0,1:1,2:2,3:3,4:5,5:6,6:7})
        for index,(first,second)in enumerate(zip(forward['kernels'],backward['kernels'],strict=True)):
            assert first['thread_type']==second['thread_type']
            args=[];common_maps=[]
            for kernel,ports in zip((first,second),port_maps,strict=True):
                positions={}
                for old,tensor in enumerate(kernel['tensor_indices']):
                    mapped=ports[tensor]
                    if mapped not in args:args.append(mapped)
                    positions[old]=args.index(mapped)
                common_maps.append(positions)
            first_source,first_guards=specialize_literal_conditionals(first['cpp_source'])
            second_source,second_guards=specialize_literal_conditionals(second['cpp_source'])
            relocated,proof=relocate(second_source,offset)
            phases=[ResidentKernelPhase('statistics',first_source,
                        {i:i for i in range(len(forward['cb_configs']))},port_maps[0],common_maps[0]),
                    ResidentKernelPhase('correction',relocated,
                        {i:i+len(forward['cb_configs'])for i in range(len(backward['cb_configs']))},port_maps[1],common_maps[1])]
            source=compose_resident_kernel_phases(phases,total_cbs=count)
            source='#include "tt-metalium/circular_buffer_constants.h"\n'+source
            guard=f'\nstatic_assert(NUM_CIRCULAR_BUFFERS>{maximum}u,"resident CB index outside device architecture");\n'
            marker='void kernel_main() {';assert source.count(marker)==1;source=source.replace(marker,guard+marker)
            config=copy.deepcopy(first['kernel_config'])
            if first['thread_type']=='compute':
                a={k:v for k,v in config.items()if k!='unpack_to_dest_modes'}
                b={k:v for k,v in second['kernel_config'].items()if k!='unpack_to_dest_modes'}
                assert a==b
                modes=['Default']*64
                for cb in forward['cb_configs']:
                    i=cb['buffer_index'];modes[i]=config['unpack_to_dest_modes'][i]
                for cb in backward['cb_configs']:
                    i=cb['buffer_index'];modes[i+offset]=second['kernel_config']['unpack_to_dest_modes'][i]
                config['unpack_to_dest_modes']=modes
            kernels.append(dict(thread_type=first['thread_type'],tensor_indices=args,
                                kernel_config=config,cpp_source=source))
            proofs.append(dict(thread=index,CB_relocation=proof,literal_phase_guards=[first_guards,second_guards],common_argument_maps=common_maps,tensor_indices=args))
        program=dict(format_version=1,num_tensors=8,num_pipe_sync_semaphores=0,
            core_range=forward['core_range'],cb_configs=cbs,kernels=kernels)
        proof=dict(contract=CONTRACT,offset=offset,maximum_CB_index=maximum,
            serialized_CB_descriptor_count=count,CB_bytes_per_core=sum(c['total_size']for c in cbs),
            actual_full_L1_peak='UNKNOWN;must measure,not descriptor sum',
            independent_phase_CB_storage=True,no_CB_alias_or_empty_pointer_rebase_assumption=True,
            reader_same_query_row_partition=True,
            producer_stats_NoC_write_barrier_precedes_same_reader_correction_reads=True,
            forward_UNPACK_ACK13_kept=True,writer_forward_dead_result_NOOP=True,
            no_HOST_callback_or_submit_between_phases=True,no_Trace_Replay=True,
            original_numerical_bodies_and_K_phases_preserved=True,threads=proofs)
        return program,proof

    def program(self):return self.compose()[0]
    def identity(self):
        source=Path(__file__).resolve()
        value=dict(contract=CONTRACT,geometry=vars(self.geometry),program=self.program(),
            implementation_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            relocation_sha256=hashlib.sha256(source.with_name('resident_CB_source_relocation_3155.py').read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

@lru_cache(maxsize=16)
def build_resident_statistics_correction(plan):
    if not isinstance(plan,ResidentStatisticsCorrection):raise ValueError('typed resident region required')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=plan.core_grid)
    def probe(q,k,v,dy,unused,mx,iv,c):
        src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
        a=ttl.make_dataflow_buffer_like(unused,shape=(1,1));b=ttl.make_dataflow_buffer_like(mx,shape=(1,1))
        d=ttl.make_dataflow_buffer_like(iv,shape=(1,1));e=ttl.make_dataflow_buffer_like(c,shape=(1,1))
        @ttl.datamovement()
        def read():
            with src.reserve()as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
        @ttl.compute()
        def compute():
            with src.wait()as x:
                with a.reserve()as y:y.store(x)
                with b.reserve()as y:y.store(x)
                with d.reserve()as y:y.store(x)
                with e.reserve()as y:y.store(x)
        @ttl.datamovement()
        def write():
            with a.wait()as x:tx=ttl.copy(x,unused[0:1,0:1]);tx.wait()
            with b.wait()as x:tx=ttl.copy(x,mx[0:1,0:1]);tx.wait()
            with d.wait()as x:tx=ttl.copy(x,iv[0:1,0:1]);tx.wait()
            with e.wait()as x:tx=ttl.copy(x,c[0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args);compiled=compiled_ttl_program(probe)
        compiled.num_tensors=8;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    def entry(q,k,v,dy,unused,mx,iv,c):return invoke(q,k,v,dy,unused,mx,iv,c)
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.'+CONTRACT+'.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity;operation._ttl_program=probe
    operation.physical_programs=1;operation.public_custom_calls=1;operation.artifact_format=4;operation.safe_default=False
    @wraps(operation)
    def checked(*args):
        if len(args)!=8 or args[0].device.type!='xla'or any(t.dtype!=torch.float32 or t.device!=args[0].device or tuple(t.shape)!=s for t,s in zip(args,plan.shapes,strict=True)):
            raise ValueError('resident region changed physical F32 ABI')
        return operation(*args)
    return checked
