"""Exact-generation equality for ordinary non-inplace SDK LayerNorm results.

No LayerNorm arithmetic, precision, alias or retirement behavior is changed.
Unknown tensor operands, missing raw epsilon bits and non-interleaved layouts
remain opaque. Caller-visible writes still need the existing ownership proofs.
"""
import ast,copy
from pathlib import Path
import caller_mutation_value_graph_5977 as original

def eligible(p,refs):
    bits=p.get('_exact_scalar_bits',{}).get('epsilon_float32_bits')
    if not isinstance(bits,int)or bits&0x80000000 or((bits>>23)&255)==255:return False
    if any(refs(v)for k,v in p.items()if k not in ('input','weight','bias','out')):return False
    shape=p['out']['desc']['shape']
    if len(shape)<2 or shape[-2]%32 or shape[-1]%32:return False
    ports=[p[k]for k in ('input','weight','bias')if p.get(k)is not None]
    if not ports or p['out']['global_id']in {v['global_id']for v in ports}:return False
    expected=dict(data_type='BFloat16',storage_type='Device',tile_shape=dict(x=32,y=32),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'))
    return all(v['desc']['layout']['memory_desc']==expected and v['desc']['shape']==v['desc']['local_shape']
               and v['desc']['mesh_shape']==[1,1]and v['desc']['shard_status']=='Unsharded'for v in ports+[p['out']])

source=original.source
needle="    'RepeatOp':('in',),'FullOp':(),";assert source.count(needle)==1
source=source.replace(needle,needle+"'LayerNormOp':('input',),")
needle="        if kind not in READS or 'out'not in p:";assert source.count(needle)==1
source=source.replace(needle,"""        if kind=='LayerNormOp' and not layernorm_eligible(p,refs):
            gid=p['out']['global_id'];values[gid]=digest(('unqualified_LayerNorm',scope,i,gid))
            groups[gid]={('fresh',scope,i,gid)}
            continue
"""+needle)
needle='        ports=READS[kind]';assert source.count(needle)==1
source=source.replace(needle,"        ports=tuple(k for k in ('input','weight','bias')if p.get(k)is not None)if kind=='LayerNormOp'else READS[kind]")
namespace=dict(original.namespace,layernorm_eligible=eligible)
exec(compile(source,str(Path(__file__).resolve()),'exec'),namespace)
exec(compile(original.text,str(Path(__file__).resolve()),'exec'),namespace)
graph=namespace['graph'];plan_from_generations=namespace['plan_from_generations']
def activate():
    import exact_caller_values_5967 as values
    original.graph=graph;original.plan_from_generations=plan_from_generations
    values.graph=graph
