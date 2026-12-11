"""Exact value numbering across nearby backward module boundaries.

No arithmetic rewrite. Optional matmul destinations are full overwrites, not
operands. Repeated source-identical deterministic SwiGLU writes can be elided
only when their existing destination generation remains unchanged. Unknown
Generic owners conservatively invalidate every possibly aliased IO value.
"""
import collections,copy,hashlib,json,re
from functools import lru_cache
from pathlib import Path
from modular_shared_value_analysis_002 import stable,digest,tensor_ids

R=Path(__file__).resolve().parent
S=R/'source560-phased-head-schedule-001/source-qualified-001'

READS={
    'ToLayoutOp':('in',),'TypecastOp':('in',),'SliceOp':('in',),
    'ReshapeOp':('in',),'PermuteOp':('in',),'MatmulOp':('a','b'),
    'ReductionOp':('in',),'EltwiseBinaryOp':('lhs','rhs'),
    'EltwiseUnaryOp':('in',),'EltwiseTernaryWhereOp':('first','second','third'),
    'RepeatOp':('in',),'FullOp':(),
}
MAY_ALIAS={'ToLayoutOp','TypecastOp','SliceOp','ReshapeOp','PermuteOp'}


def refs(value):
    if isinstance(value,dict):
        if 'global_id'in value and 'desc'in value:return [value]
        return sum((refs(v)for v in value.values()),[])
    if isinstance(value,list):return sum((refs(v)for v in value),[])
    return []


def swiglu_contract(op):
    """Source-bound deterministic, disjoint input/output DMA roles.

    This deliberately does NOT claim a complete physical writer. Idempotent
    reuse requires the same existing destination and its unchanged post-write
    generation, so even unwritten padding is already the correct generation.
    """
    p=op['type'];ks=p['program']['kernels']
    if len(ks)!=3 or len(p['io_tensors'])!=4:return None
    reader,compute,writer=(k['source']for k in ks)
    source=S/'tt_finetune/kernels/cpp/swiglu_backward_exact_compute.cpp'
    if not compute.startswith('// Exact compiled-graph SwiGLU backward for product = silu(gate) * up.'):
        return None
    from tt_finetune.kernels.tt_lang_swiglu import _exact_bf16_multiply_source,_full_fp32_binary_source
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


@lru_cache(maxsize=1)
def historical_dma_contracts():
    from decoder_retention_effects_4068 import qualified_contracts
    return qualified_contracts()


def ordinary_dma_roles(op):
    from decoder_retention_effects_4068 import generic_key
    known=historical_dma_contracts().get(generic_key(op))
    if known:return known
    p=op['type'];ks=p['program']['kernels']
    if len(ks)!=3:return None
    r,c,w=(k['source']for k in ks)
    if not r.startswith('// Exact resident RMSNorm-backward reader for one 32-token row per core.'):
        return None
    # This is a readonly/mutation-role certificate, not an arithmetic CSE
    # certificate. Reader and writer must be literal existing SDK templates.
    for name,actual in (('rmsnorm_backward_reader.cpp',r),('rmsnorm_backward_writer.cpp',w)):
        template=(S/'tt_finetune/kernels/cpp'/name).read_text()
        pattern='';position=0;seen=set()
        for match in re.finditer(r'@([A-Z0-9_]+)@',template):
            pattern+=re.escape(template[position:match.start()]);key=match[1]
            pattern+=f'(?P={key})'if key in seen else f'(?P<{key}>[0-9A-Za-z_]+)'
            seen.add(key);position=match.end()
        pattern+=re.escape(template[position:])
        if re.fullmatch(pattern,actual)is None:return None
    ports=lambda s:set(map(int,re.findall(r'get_tensor_accessor_args_cta_offset<\s*(\d+)\s*,',s)))
    reads,writes=ports(r),ports(w)
    if reads&writes or ports(c) or len(writes)!=1:return None
    return dict(reads=sorted(reads),writes=sorted(writes),source_literal_RMS_backward_DMA_only=True)


def graph(root,bound_cells,scope,*,overrides=None,prior_generic=None):
    assert len(root['inputs'])==len(bound_cells)
    values={};groups={};descriptors={};root_cells={};definitions={};by_signature={};eligible={};op_outputs={};dependencies={}
    known_generic={}if prior_generic is None else dict(prior_generic)
    generic_elisions={};mutation_log=[]
    for ref,cell in zip(root['inputs'],bound_cells,strict=True):
        gid=ref['global_id'];descriptors[gid]=ref['desc'];root_cells[gid]=cell
        values[gid]=(overrides or {}).get(cell,digest(('root',cell,stable(ref['desc']))))
        groups[gid]={('root',cell)}
    def invalidate(group,at,reason,except_ids=()):
        for gid,aliases in list(groups.items()):
            if gid not in except_ids and aliases&group:
                values[gid]=digest(('unknown_mutated_alias',scope,at,gid,reason))
    for i,op in enumerate(root['operations']):
        p=op['type'];kind=op['type_type']
        for ref in refs(p):descriptors[ref['global_id']]=ref['desc']
        if kind in ('GetDeviceOp','DeallocateOp'):
            if kind=='DeallocateOp':assert not p['force']
            continue
        if kind=='EmptyOp':
            gid=p['out']['global_id'];values[gid]=digest(('uninitialized',scope,i,gid));groups[gid]={('fresh',scope,i,gid)}
            definitions[gid]=i;op_outputs[i]=[gid];dependencies[gid]=[]
            continue
        if kind=='GenericOp':
            contract=swiglu_contract(op)
            if contract is None:
                roles=ordinary_dma_roles(op)
                if roles:
                    io=[r['global_id']for r in p['io_tensors']]
                    for port in roles['writes']:
                        gid=io[port]
                        group=groups.get(gid,{('opaque',scope,i,gid)})
                        invalidate(group,i,'qualified_DMA_output_only')
                        groups[gid]=group;values[gid]=digest(('opaque_DMA_result',scope,i,gid))
                    continue
                touched=set().union(*(groups.get(g,{('unknown',scope,i,g)})for g in tensor_ids(p)))
                invalidate(touched,i,'opaque_Generic_MAY_WRITE')
                for gid in tensor_ids(p):
                    if gid not in values:values[gid]=digest(('opaque',scope,i,gid));groups[gid]={('opaque',scope,i,gid)}
                continue
            io=[r['global_id']for r in p['io_tensors']];out=io[3]
            if not all(g in values for g in io):continue
            # Require a caller-visible, source-identical destination. No
            # readonly/alias credit is granted to a fresh private destination.
            if out not in root_cells:
                invalidate(groups[out],i,'unrepresented_private_Generic_destination');continue
            ds=[values[io[j]]for j in contract['reads']]
            key=digest(('literal_idempotent_Generic',stable(p['program']),stable(p.get('additional_args',[])),
                        tuple(ds),root_cells[out],stable(descriptors[out])))
            old=known_generic.get(key)
            if old and values[out]==old['post_generation']:
                generic_elisions[i]=dict(prior=old,key=key,contract=contract)
                sig=old['post_generation']
            else:
                sig=digest(('post_Generic_overlay',key,values[out]))
                known_generic[key]=dict(post_generation=sig,operation=i,scope=scope,output_cell=root_cells[out],
                                        input_signatures=ds,contract=contract)
            invalidate(groups[out],i,'literal_Generic_output',except_ids=[out])
            values[out]=sig;definitions[out]=i;op_outputs[i]=[out];dependencies[out]=io[:3]
            mutation_log.append(dict(operation=i,kind=kind,destination=out,cell=root_cells[out]))
            continue
        if kind not in READS or 'out'not in p:
            out=p.get('out')
            if isinstance(out,dict)and'desc'in out:
                gid=out['global_id'];values[gid]=digest(('unqualified',scope,i,gid));groups[gid]={('fresh',scope,i,gid)}
            continue
        ports=READS[kind]
        if any(k not in p or p[k]['global_id']not in values for k in ports):continue
        gid=p['out']['global_id'];deps=[p[k]['global_id']for k in ports]
        attrs={k:v for k,v in p.items()if k not in (*ports,'out','optional_output_tensor')}
        sig=digest((kind,tuple(values[g]for g in deps),stable(attrs),stable(p['out']['desc'])))
        optional=p.get('optional_output_tensor')
        if optional is not None:
            assert kind=='MatmulOp' and optional['global_id']in values
            dest=optional['global_id'];assert descriptors[dest]==p['out']['desc']
            group=set(groups[dest]);invalidate(group,i,'full_optional_matmul_overwrite',except_ids=[dest,gid])
            values[dest]=sig;definitions[dest]=i;dependencies[dest]=deps
            groups[gid]=group;values[dest]=sig
            mutation_log.append(dict(operation=i,kind=kind,destination=dest,cell=root_cells.get(dest)))
            op_outputs[i]=[dest,gid]
        else:
            group={('fresh',scope,i,gid)}
            if kind in MAY_ALIAS:group.update(g for d in deps for g in groups[d])
            groups[gid]=group;op_outputs[i]=[gid]
        values[gid]=sig;definitions[gid]=i;dependencies[gid]=deps
        eligible[i]=dict(kind=kind,signature=sig)
        # Prefer the actual operation result over its optional destination
        # alias; both IDs have the same complete physical descriptor.
        by_signature.setdefault(sig,[]).extend(reversed(op_outputs[i]))
    live={sig:[g for g in ids if values.get(g)==sig]for sig,ids in by_signature.items()}
    return dict(values=values,groups=groups,descriptors=descriptors,root_cells=root_cells,
                definitions=definitions,by_signature={k:v for k,v in live.items()if v},
                eligible=eligible,op_outputs=op_outputs,dependencies=dependencies,
                generic_ledger=known_generic,generic_elisions=generic_elisions,mutation_log=mutation_log)


def plan(producer,consumer,producer_inputs,consumer_inputs):
    a=graph(producer,producer_inputs,'producer')
    post={cell:a['values'][gid]for gid,cell in a['root_cells'].items()}
    b=graph(consumer,consumer_inputs,'consumer',overrides=post,prior_generic=a['generic_ledger'])
    common={gid:a['by_signature'][sig][0]for gid,sig in b['values'].items()
            if gid in b['definitions']and b['definitions'][gid]in b['eligible']and sig in a['by_signature']}
    matched={b['definitions'][g]for g in common}
    matched={i for i in matched if all(g in common for g in b['op_outputs'][i])}
    common={g:v for g,v in common.items()if b['definitions'][g]in matched}
    generic=set(b['generic_elisions'])
    matched|=generic
    frontier=set()
    for i,op in enumerate(consumer['operations']):
        if i in matched or op['type_type']=='DeallocateOp':continue
        frontier.update(set(tensor_ids(op['type']))&set(common))
    frontier.update({r['global_id']for r in consumer['outputs']}&set(common))
    # Existing caller destinations already carry the idempotent Generic result;
    # their input interface remains untouched and needs no extra import.
    frontier-=set(b['root_cells'])
    drop=set(matched)
    definitions_removed=set(common)-frontier
    for i,op in enumerate(consumer['operations']):
        if op['type_type']=='EmptyOp' and op['type']['out']['global_id']in common:drop.add(i)
        if op['type_type']=='DeallocateOp'and op['type']['in']['global_id']in definitions_removed:drop.add(i)
    exports={common[g]for g in frontier}
    producer_drop=[i for i,op in enumerate(producer['operations'])
                   if op['type_type']=='DeallocateOp'and op['type']['in']['global_id']in exports]
    seams=[]
    for gid in sorted(frontier):
        other=common[gid];assert b['descriptors'][gid]==a['descriptors'][other]
        seams.append(dict(producer_value=other,consumer_value=gid,descriptor=a['descriptors'][other],
                          signature=a['values'][other],producer_definition=a['definitions'][other],consumer_definition=b['definitions'][gid]))
    return dict(status='SOURCE_BOUND_SHARED_BACKWARD_VALUE_PROPOSAL;GENERATION_AND_LIFETIME_PROOF_REQUIRED',
                producer_exports=sorted(exports),consumer_imports=sorted(frontier),seams=seams,
                producer_drop_ops=producer_drop,consumer_drop_ops=sorted(drop),
                elided_numeric_operations=collections.Counter(consumer['operations'][i]['type_type']for i in matched),
                repeated_Generic_ops={i:v for i,v in b['generic_elisions'].items()},
                source_post_root_generations=post,source_root_mutations=a['mutation_log'],
                full_step_correctness_or_safe_execution_permission=False)
