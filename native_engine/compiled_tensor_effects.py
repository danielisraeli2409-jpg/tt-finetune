"""Original generation and mutation proofs for compiled tensor interfaces.

The shared ownership checks retain their original algebra and conservative
handling of unknown writers. The SwiGLU template is resolved from the kernel
package so a compiler worker can validate the descriptor outside the checkout.
"""

import hashlib
from pathlib import Path
import re



def digest(x):return hashlib.sha256(repr(x).encode()).hexdigest()


def tensor_ids(x):
    if isinstance(x,dict):
        if 'global_id' in x and 'desc' in x:return [x['global_id']]
        return [n for v in x.values() for n in tensor_ids(v)]
    if isinstance(x,list):return [n for v in x for n in tensor_ids(v)]
    return []


VIEW={'ReshapeOp','PermuteOp','SliceOp','ConcatenateHeadsOp','RepeatOp'}


FRESH={'EmptyOp','FullOp','MatmulOp','LinearOp','ReductionOp','EltwiseBinaryOp',
 'EltwiseUnaryOp','EltwiseTernaryWhereOp','EltwiseBinaryCompositeScalarOp',
 'RMSNormOp','LayerNormOp','ConcatOp','PadOp'}


def outputs(op):
    p=op['type']
    if isinstance(p.get('out'),dict) and 'desc' in p['out']:return [p['out']]
    if isinstance(p.get('outputs'),list):return [r for r in p['outputs'] if 'desc' in r]
    return []


def generic_key(op):
    p=op['type']
    return digest((p['program'],[x['desc']for x in p['io_tensors']]))


def summarize(program,known):
    origins={r['global_id']:{('arg',j)}for j,r in enumerate(program['inputs'])}
    descriptors={r['global_id']:r['desc']for r in program['inputs']}
    writes=set();opaque=[];snapshots={}
    for i,op in enumerate(program['operations']):
        p=op['type'];kind=op['type_type'];out=outputs(op);outids={r['global_id']for r in out}
        if kind in ('GetDeviceOp','DeallocateOp'):
            if kind=='DeallocateOp':assert not p['force']
            continue
        if kind=='GenericOp':
            ids=[x['global_id']for x in p['io_tensors']]
            assert all(g in origins for g in ids)
            contract=known.get(generic_key(op))
            ports=contract['writes']if contract else range(len(ids))
            writes.update(t for j in ports for t in origins[ids[j]])
            if contract is None:opaque.append(dict(operation=i,kind=kind))
            continue
        if not out:continue
        incoming=[g for g in tensor_ids(p)if g not in outids]
        assert all(g in origins for g in incoming),(kind,incoming)
        parents=set().union(*(origins[g]for g in incoming))if incoming else set()
        optional=p.get('optional_output_tensor')
        if optional is not None:
            assert kind in ('MatmulOp','LinearOp')
            destination=optional['global_id'];assert destination in origins
            writes.update(origins[destination])
        for r in out:
            gid=r['global_id'];fresh={('fresh',i,gid)}
            if optional is not None:value=set(origins[destination])
            elif kind=='LoadCachedOp':
                assert not p['inputs'];value={('constant',p['program_hash'],gid)}
            elif kind in VIEW:value=parents|fresh
            elif kind in ('ToLayoutOp','TypecastOp'):
                old=descriptors[p['in']['global_id']]['layout']['memory_desc'];new=r['desc']['layout']['memory_desc']
                value=fresh if any(old.get(k)!=new.get(k)for k in('data_type','storage_type','tile_shape'))else parents|fresh
            elif kind in FRESH or kind in {'NamedFullOp','ArangeOp','EltwiseBinaryCompositeOp','RepeatInterleaveOp','RotaryEmbeddingOp','ScaledDotProductAttentionOp'}:
                value=fresh
            else:
                value=parents|fresh;writes.update(parents);opaque.append(dict(operation=i,kind=kind))
            origins[gid]=value;descriptors[gid]=r['desc']
    return dict(origins=origins,writes=writes,opaque=opaque,results=[origins[r['global_id']]for r in program['outputs']])


def instantiate(tokens,args,scope):
    result=set()
    for t in tokens:
        if t[0]=='arg':result.update(args[t[1]])
        elif t[0]=='constant':result.add(t)
        else:result.add((scope,*t))
    return result


def swiglu_contract(op):
    """Source-bound deterministic, disjoint input/output DMA roles.

    This deliberately does NOT claim a complete physical writer. Idempotent
    reuse requires the same existing destination and its unchanged post-write
    generation, so even unwritten padding is already the correct generation.
    """
    p=op['type'];ks=p['program']['kernels']
    if len(ks)!=3 or len(p['io_tensors'])!=4:return None
    reader,compute,writer=(k['source']for k in ks)
    if not compute.startswith('// Exact compiled-graph SwiGLU backward for product = silu(gate) * up.'):
        return None
    from tt_finetune.kernels import tt_lang_swiglu
    from tt_finetune.kernels.tt_lang_swiglu import _exact_bf16_multiply_source,_full_fp32_binary_source
    source=Path(tt_lang_swiglu.__file__).with_name('cpp')/'swiglu_backward_exact_compute.cpp'
    template=source.read_text()
    constants={name:int(re.search(r'constexpr uint32_t '+name+r'\s*=\s*(\d+)',compute)[1])
               for name in ('total_jobs','jobs_per_node','grid_cols')}
    matched=False
    for exact in (False,True):
        for unpack in (False,True):
            candidate=template
            if exact:candidate=_exact_bf16_multiply_source(candidate)
            if unpack:candidate=_full_fp32_binary_source(candidate)
            for marker,key in (('TOTAL_JOBS','total_jobs'),('JOBS_PER_NODE','jobs_per_node'),('GRID_COLS','grid_cols')):
                candidate=candidate.replace('@'+marker+'@',str(constants[key]))
            if candidate==compute:matched=True
    if not matched:return None
    ports=lambda s:set(map(int,re.findall(r'get_tensor_accessor_args_cta_offset<\s*(\d+)\s*,',s)))
    if ports(reader)!={0,1,2}or ports(writer)!={3}or ports(compute):return None
    if any(x in reader for x in ('async_write','semaphore','atomic','get_wall_clock')):return None
    if any(x in writer for x in ('async_read','semaphore','atomic','get_wall_clock','noc_async_')):return None
    if p['program'].get('semaphores'):return None
    return dict(reads=[0,1,2],writes=[3],source_bound_deterministic=True,
                same_physical_destination_and_unchanged_generation_required=True,
                full_physical_write_claim=False)
