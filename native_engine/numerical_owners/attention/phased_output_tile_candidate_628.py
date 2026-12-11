"""Independent output-row tiles; every reduction retains its full literal loop.

Experimental component only. A forward/correction/dQ task owns a complete
query-row tile; a dK/dV task owns a complete key-row tile. No partial gradient
combination, split softmax, new arithmetic, CB, or RNG counter is introduced.
"""
from dataclasses import dataclass
import hashlib,inspect,re
from pathlib import Path
from tt_finetune.kernels import tt_lang_two_axis_phased_forward as forward
from tt_finetune.kernels import tt_lang_two_axis_phased_backward as backward
from tt_finetune.kernels.tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
from tt_finetune.kernels.tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid

def once(text,old,new):
    if text.count(old)!=1:raise ValueError('sealed output-tile schedule changed: '+old)
    return text.replace(old,new)

def output_grid(g):
    jobs=g.batch_size*g.heads*(g.tokens//32)
    width,height=BLACKHOLE_P150A_GRID
    target=min(jobs,width*height)
    _,_,x,y=min((x*y,-x,x,y)for x in range(1,width+1)for y in range(1,height+1)if x*y>=target)
    return x,y

def output_tile_program(program,g,*,is_forward):
    bh=g.batch_size*g.heads;st=g.tokens//32;dt=g.dimension//32
    x,y=output_grid(g);workers=x*y
    for kernel in program['kernels']:
        text=kernel['cpp_source']
        header='api/compute/common.h'if kernel['thread_type']=='compute'else 'api/dataflow/dataflow_api.h'
        text='#include "'+header+'"\n'+text
        text=once(text,'void kernel_main() {','void kernel_main() {\n'
                  f'    const uint32_t output_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x();')
        if is_forward and kernel['thread_type']=='compute':
            text=once(text,f'for (uint32_t job=0;job<{bh}u*st;++job) {{',
                      f'for (uint32_t job=output_worker;job<{bh}u*st;job+={workers}u) {{')
        elif is_forward and 'group=job/st,qi=job%st'in text:
            text=once(text,'for (uint32_t job=0;job<bh*st;++job) {',
                      f'for (uint32_t job=output_worker;job<bh*st;job+={workers}u) {{')
        elif kernel['thread_type']=='noc'and 'for (uint32_t tile=0;'in text:
            pattern=rf'for \(uint32_t tile=0;tile<{bh}u\*{st}u(?:\*({dt})u)?;\+\+tile\) {{'
            matches=list(re.finditer(pattern,text))
            if not matches:raise ValueError('sealed output writer loop changed')
            for match in reversed(matches):
                pages=dt if match[1]else 1
                # Keep the original loop body and global page IDs. Its former
                # closing brace closes the inner output-channel loop.
                replacement=(f'for (uint32_t output_job=output_worker;output_job<{bh*st}u;output_job+={workers}u) {{\n'
                    f'      for (uint32_t tile=output_job*{pages}u;tile<(output_job+1)*{pages}u;++tile) {{')
                opening=match.end()-1;depth=1;end=opening+1
                while depth:
                    if text[end]=='{':depth+=1
                    elif text[end]=='}':depth-=1
                    end+=1
                text=text[:match.start()]+replacement+text[opening+1:end]+'\n    }'+text[end:]
        else:
            bound='bh'if kernel['thread_type']=='noc'else f'{bh}u'
            old=f'for (uint32_t group=0;group<{bound};++group) {{\n        for (uint32_t outer=0;outer<st;++outer) {{'
            new=(f'for (uint32_t output_job=output_worker;output_job<{bh*st}u;output_job+={workers}u) {{\n'
                 f'        const uint32_t group=output_job/{st}u,outer=output_job%{st}u; {{')
            text=once(text,old,new)
        kernel['cpp_source']=text
    program['core_range']=dict(start=[0,0],end=[x-1,y-1])
    return program

class OutputTiles:
    @property
    def core_grid(self):return output_grid(self.geometry)
    def program(self):
        return output_tile_program(super().program(),self.geometry,
            is_forward=isinstance(self,forward.MixedLoopForwardPlan))
    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()

@dataclass(frozen=True)
class OutputTileMixedForwardPlan(OutputTiles,forward.MixedLoopForwardPlan):pass
@dataclass(frozen=True)
class OutputTileMixedBackwardPlan(OutputTiles,backward.MixedLoopBackwardPlan):pass

def clone_builder(module,parent_name,head_name,candidate):
    text=inspect.getsource(module.build)
    text=once(text,f'type(plan) not in ({parent_name}, {head_name})',
              f'type(plan) not in ({parent_name}, {head_name}, {candidate.__name__})')
    scope=dict(vars(module));scope[candidate.__name__]=candidate
    generated=Path(__file__).with_name('phased_output_tile_builder_632_'+('forward'if module is forward else'backward')+'.py')
    if not generated.exists():
        with generated.open('x')as f:f.write(text)
    assert generated.read_text()==text
    exec(compile(text,str(generated),'exec'),scope)
    return scope['build']

build_forward=clone_builder(forward,'MixedLoopForwardPlan','HeadParallelMixedForwardPlan',OutputTileMixedForwardPlan)
build_backward=clone_builder(backward,'MixedLoopBackwardPlan','HeadParallelMixedBackwardPlan',OutputTileMixedBackwardPlan)
