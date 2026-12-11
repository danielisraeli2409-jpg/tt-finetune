"""Literal full-writer/effect certificates for two existing pure primitives.

No kernel/source rewriting and no claim of input/output value identity. Exact
programs and descriptors stay in the value signature, preserving their actual
BF16 rounding. Unknown/stateful/partial/allocator-tail owners stay unproved.
"""
import copy,hashlib,json,math
from pathlib import Path
from full_word_value_contracts_5964 import contract as parent_contract
R=Path(__file__).resolve().parent
TEMPLATES=R/'modular-compiled-training-20261028-001/SOURCE_PURE_TILED_WRITER_TEMPLATES10629.json'
EXPECTED='c0eb2686dc9762f18b637d7d6dcae6d7315e542392f5e8b7ab94f2b67f864fa0'
assert hashlib.sha256(TEMPLATES.read_bytes()).hexdigest()==EXPECTED
SPECS=json.loads(TEMPLATES.read_text())['templates']

def extension(op):
    if op['type_type']!='GenericOp':return None
    p=op['type'];program=p['program'];kernels=program['kernels'];io=p['io_tensors']
    if len(kernels)!=3 or len(io)not in (2,3)or p.get('additional_args')or p.get('additional_args_type')or program.get('semaphores'):return None
    descriptors=[x['desc']for x in io]
    for d in descriptors:
        s=d['shape'];mem=d['layout']['memory_desc']
        if(len(s)<2 or s!=d['local_shape']or any(type(n)is not int or n<=0 for n in s)
           or s[-1]%32 or s[-2]%32 or d['mesh_shape']!=[1,1]or d['shard_status']!='Unsharded'
           or mem!=dict(data_type='BFloat16',memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'),storage_type='Device',tile_shape=dict(x=32,y=32))):return None
    shapes=[d['shape']for d in descriptors]
    if len({math.prod(s)for s in shapes})!=1 or len({s[-1]for s in shapes})!=1:return None
    jobs=math.prod(shapes[-1])//1024
    # Otherwise allocated bank tails may not be written by this tile domain.
    if jobs%8:return None
    grid=kernels[0]['core_ranges'];ranges=grid['core_ranges']
    if len(ranges)!=1 or ranges[0]['start_coord']!=dict(x=0,y=0):return None
    gx=ranges[0]['end_coord']['x']+1;gy=ranges[0]['end_coord']['y']+1
    if not(1<=gx<=11 and 1<=gy<=10):return None
    per=(jobs+gx*gy-1)//(gx*gy)
    values=dict(JOBS=jobs,PER=per,WIDTH_TILES=shapes[-1][-1]//32,GRID_X=gx,DIM=shapes[-1][-1])
    for spec in SPECS:
        if len(io)!=spec['output_port']+1:continue
        expected=copy.deepcopy(spec['static_program_ABI'])
        for k in expected['kernels']:k['core_ranges']=grid
        for c in expected['cbs']:c['core_range']=grid
        stripped=copy.deepcopy(program)
        actual_sources=[k.pop('source')for k in stripped['kernels']]
        if stripped!=expected:continue
        generated=[]
        for source in spec['sources']:
            if spec['kind']=='BF16_TYPED_HEAD_COPY':source=source.replace('*11+','*@GRID_X@+')
            for key,value in values.items():source=source.replace('@'+key+'@',str(value))
            generated.append(source)
        if generated!=actual_sources:continue
        assigned=[n*per+i for n in range(gx*gy)for i in range(per)if n*per+i<jobs]
        assert sorted(assigned)==list(range(jobs))and len(set(assigned))==jobs
        return dict(owner='SOURCE_LITERAL_PURE_'+spec['kind'],reads=spec['read_ports'],writes=[spec['output_port']],
            unused_ports=[],output_port=spec['output_port'],output_tiles=jobs,
            source_bound_deterministic_full_physical_write=True,
            no_allocator_alias_or_readonly_permission=True,not_value_identity_claim=True,
            templates=dict(path=str(TEMPLATES),sha256=EXPECTED),
            source_hashes=[hashlib.sha256(s.encode()).hexdigest()for s in actual_sources])
    return None

def contract(op):
    return parent_contract(op)or extension(op)

def activate():
    """Install before importing the existing analysis graph, process-local only."""
    import full_word_value_contracts_5964 as parent
    parent.contract=contract
