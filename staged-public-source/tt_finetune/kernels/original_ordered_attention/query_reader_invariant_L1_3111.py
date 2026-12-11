"""Reuse immutable operand pages across existing per-core FIFO epochs.

Keep Q-last-pop as the original pair completion gate. Every reserve, push,
wait/pop and NoC read barrier remains. Reuse requires the SAME source row and
actual CB write addresses. Padded capacity keeps the original path.
"""
import copy,hashlib
from pathlib import Path
from .query_reader_transport_candidate_3033 import ReaderTransportForward,ReaderTransportBackward as ExistingBackward
from .query_chunk_output_schedule_2944 import OutputQueryChunkBackward

def transform(plan,program):
    if not isinstance(plan,OutputQueryChunkBackward):return program
    if plan.row_capacity!=plan.geometry.dimension//32:return program
    if plan.geometry.batch_size*plan.geometry.heads*plan.geometry.tokens>=2**32-1:return program
    value=copy.deepcopy(program);reader=value['kernels'][0];body=reader['cpp_source']
    for name in ('q','k','dy','v'):
        assert f'noc.async_write_zeros({name},capacity*4096)'not in body,'complete overwrite precondition'
    marker='    for (uint32_t attention_output_job=attention_output_tile_worker;'
    assert body.count(marker)==1
    declaration='''    uint32_t l1_qrow=0xffffffffu,l1_krow=0xffffffffu;
    uint32_t l1_qaddr=0u,l1_dyaddr=0u,l1_kaddr=0u,l1_vaddr=0u;
    uint32_t l1_srow=0xffffffffu,l1_maddr=0u,l1_iaddr=0u;
    uint32_t l1_crow=0xffffffffu,l1_caddr=0u;
'''
    body=body.replace(marker,declaration+marker)
    marker='                for (uint32_t d=0;d<dt;++d) {'
    before='''                const uint32_t qaddr=q.get_write_ptr(),dyaddr=dy.get_write_ptr();
                const uint32_t kaddr=k.get_write_ptr(),vaddr=v.get_write_ptr();
                const bool reuse_query=(l1_qrow==qrow&&l1_qaddr==qaddr&&l1_dyaddr==dyaddr);
                const bool reuse_key=(l1_krow==krow&&l1_kaddr==kaddr&&l1_vaddr==vaddr);
'''
    assert body.count(marker)==1;body=body.replace(marker,before+marker)
    for source,buffer,reuse in [('query','q','reuse_query'),('gradient','dy','reuse_query'),('key','k','reuse_key'),('value','v','reuse_key')]:
        lines=[line for line in body.splitlines()if f'noc.async_read({source},CoreLocalMem<uint32_t>({buffer}.get_write_ptr()'in line]
        assert len(lines)==1,(source,len(lines));line=lines[0];indent=line[:len(line)-len(line.lstrip())]
        body=body.replace(line,indent+f'if (!{reuse}) '+line.lstrip())
    marker='                dy.push_back(capacity);v.push_back(capacity);'
    after=marker+'''
                l1_qrow=qrow;l1_krow=krow;l1_qaddr=qaddr;l1_dyaddr=dyaddr;l1_kaddr=kaddr;l1_vaddr=vaddr;'''
    assert body.count(marker)==1;body=body.replace(marker,after)
    marker='                maximum.reserve_back(1);inverse.reserve_back(1);'
    after=marker+'''
                const uint32_t maddr=maximum.get_write_ptr(),iaddr=inverse.get_write_ptr();
                const bool reuse_statistics=(l1_srow==qrow&&l1_maddr==maddr&&l1_iaddr==iaddr);'''
    assert body.count(marker)==1;body=body.replace(marker,after)
    for source in ('maxima','inverses'):
        lines=[line for line in body.splitlines()if f'noc.async_read({source},'in line];assert len(lines)==1
        line=lines[0];indent=line[:len(line)-len(line.lstrip())];body=body.replace(line,indent+'if (!reuse_statistics) '+line.lstrip())
    marker='                noc.async_read_barrier();maximum.push_back(1);inverse.push_back(1);'
    assert body.count(marker)==1;body=body.replace(marker,marker+'\n                l1_srow=qrow;l1_maddr=maddr;l1_iaddr=iaddr;')
    marker='                correction.reserve_back(1);'
    assert body.count(marker)==1;body=body.replace(marker,marker+'''
                const uint32_t caddr=correction.get_write_ptr();
                const bool reuse_correction=(l1_crow==qrow&&l1_caddr==caddr);''')
    lines=[line for line in body.splitlines()if'noc.async_read(corrections,'in line];assert len(lines)==1
    line=lines[0];indent=line[:len(line)-len(line.lstrip())];body=body.replace(line,indent+'if (!reuse_correction) '+line.lstrip())
    marker='                noc.async_read_barrier();correction.push_back(1);'
    assert body.count(marker)==1;body=body.replace(marker,marker+'\n                l1_crow=qrow;l1_caddr=caddr;')
    original=reader['cpp_source']
    for token in ('reserve_back(','push_back(','pop_front(','wait_front(','noc.async_read_barrier();','noc.async_read('):
        assert body.count(token)==original.count(token),token
    reader['cpp_source']=body
    assert value['kernels'][1:]==program['kernels'][1:]
    assert {k:v for k,v in value.items()if k!='kernels'}=={k:v for k,v in program.items()if k!='kernels'}
    return value

class ReaderTransportBackward(ExistingBackward):
    def program(self):return transform(self,super().program())
    def identity(self):return hashlib.sha256((super().identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
