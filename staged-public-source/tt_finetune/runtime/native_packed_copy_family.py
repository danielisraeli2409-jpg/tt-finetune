"""Fixed original BF16 contiguous packed/arena tile-copy program family.

The actual source factory, full closure, typed ports and every serialized
program table are checked. This is no copy/class shortcut or numerical engine.
"""
from contextlib import redirect_stdout,redirect_stderr
from copy import deepcopy
from functools import lru_cache
import json,os,tempfile
from pathlib import Path

from .native_owner_families import canonical,fail,implementation_descriptor,sha
from .native_source555_projection_family import _normalized_implementation
from .native_source555_children_family import _isolated_function,_no_client,sdk_metadata_dependencies
from .native_used_owner_census import artifact_programs

FAMILY='ORIGINAL_BF16_CONTIGUOUS_ARENA_PAGE_COPY_PROGRAM_TABLES_V1'
MODULE='tt_finetune.kernels.tt_lang_arena_page_copy'
_LOGS={}

def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _literal(impl,function,name):
    rows=[r['value']for r in impl['closure_literals']if r['function']==function and r['name']==name]
    if len(rows)!=1:raise ValueError('Missing/ambiguous original copy closure '+name)
    return rows[0]

def packed_copy_constructor(record):
    impl=record['implementation'];ports=record['observation']['ports'];attrs=record['observation']['attributes']
    functions={r['qualname']for r in impl['functions']if r['module']==MODULE}
    builders=[name for name in('build_tt_lang_linear_packed_page_copy','build_tt_lang_arena_page_copy')
              if name+'.<locals>.operation'in functions]
    if len(builders)!=1:raise ValueError('Actual copy must select exactly one original source builder')
    builder=builders[0];function=builder+'.<locals>._program'
    if (len(ports)!=2 or any(set(p)-{'shape','dtype','wrapper_identity'}for p in ports)
            or any(p['dtype']!='bf16'or len(p['shape'])!=2
                or any(type(v)is not int or v<=0 or v%32 for v in p['shape'])for p in ports)):
        raise ValueError('Original contiguous copy requires two actual tile-aligned BF16 matrix ports')
    source_shape,out=ports[0]['shape'],ports[1]['shape'];rows,columns=out
    offset=_literal(impl,function,'source_page_offset')
    if type(offset)is not int or offset<0:raise ValueError('Actual source page offset changed')
    linear=builder=='build_tt_lang_linear_packed_page_copy'
    if source_shape[1]!=(32 if linear else columns):raise ValueError('Actual source page addressing stride changed')
    tiles=rows//32*(columns//32);source_tiles=source_shape[0]//32*(source_shape[1]//32)
    if offset+tiles>source_tiles:raise ValueError('Original copy source page interval exceeds its actual tensor')
    expected=dict(column_tiles=columns//32,total_tiles=tiles,worker_count=110,jobs_per_worker=(tiles+109)//110)
    if any(_literal(impl,function,k)!=v for k,v in expected.items()):raise ValueError('Actual distributed tile copy geometry changed')
    if _literal(impl,function,'grid')!=[11,10]:raise ValueError('Original copy worker placement changed')
    roles=['in','out']
    if(record['arg_roles']!=roles or attrs.get('arg_roles')!='in,out'
            or attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
            or attrs.get('shard_spec','')!=''or set(attrs)-{'kernel_id','version_tag','arg_roles','shard_spec'}):
        raise ValueError('Actual complete copy identity, roles or sharding changed')
    return builder,dict(rows=rows,columns=columns,source_page_offset=offset)

def _factory(builder,p):
    from ..kernels.tt_lang_arena_page_copy import build_tt_lang_linear_packed_page_copy,build_tt_lang_arena_page_copy
    if builder=='build_tt_lang_linear_packed_page_copy':return build_tt_lang_linear_packed_page_copy(**p)
    if builder=='build_tt_lang_arena_page_copy':return build_tt_lang_arena_page_copy(**p)
    raise ValueError('Unknown original copy builder')

@lru_cache(maxsize=128)
def _render(builder,parameters,port_metadata):
    memory={l.split(':',1)[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()}
    if memory['MemAvailable']<10*1024**3:raise RuntimeError('Copy metadata requires10GiB HOST headroom')
    _no_client()
    from tt_torch import tt_lang as sdk
    operation=_factory(builder,json.loads(parameters));entry=operation._tt_lang_operation_entry
    private=sdk.OperationEntry(operation_id=entry.operation_id,version_tag=entry.version_tag,
        arg_roles=entry.arg_roles,impl=_isolated_function(entry.impl))
    ports=json.loads(port_metadata)
    args=sdk._make_deviceless_ttnn_args([p['shape']for p in ports],[p['dtype']for p in ports],['']*len(ports))
    before=dict(sdk._RESOLVED_ARTIFACT_CACHE)
    with tempfile.NamedTemporaryFile(mode='w+',prefix='tt-finetune-copy-family-',suffix='.log',delete=False)as log:
        try:
            with redirect_stdout(log),redirect_stderr(log):
                result=json.loads(sdk._serialize_compiled_operation(sdk._drive_ttl_compile(private,args)))
        except Exception as error:
            raise RuntimeError('Original copy metadata failed; detailed log '+log.name)from error
        finally:
            log.flush();os.fsync(log.fileno());_LOGS[(builder,parameters,port_metadata)]=dict(path=log.name,sha256=sha(log.name))
    if sdk._RESOLVED_ARTIFACT_CACHE!=before:raise RuntimeError('Metadata review mutated original Source resolver cache')
    _no_client();return result

def verify_packed_copy_program(record,rule,*,current_source_files):
    if(rule.get('family')!=FAMILY or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        _pending('Original contiguous BF16 page copy requires its reviewed source/table family')
    if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies():_pending('Original copy SDK compiler/serializer changed')
    seals=rule.get('implementation_sources',{})
    if(not seals or any(current_source_files.get(k)!=v for k,v in seals.items())
            or any(seals.get(k)!=v for k,v in record['implementation']['source_files'].items())):
        _pending('Original copy generator/SDK/helper dependency changed')
    builder,p=packed_copy_constructor(record);operation=_factory(builder,p);entry=operation._tt_lang_operation_entry
    if entry.operation_id!=record['operation_id']or entry.version_tag!=record['version_tag']:
        raise ValueError('Original copy actual constructor and Source identity differ')
    import tt_finetune
    expected=implementation_descriptor(entry,Path(tt_finetune.__file__).resolve().parent)
    if canonical(_normalized_implementation(expected))!=canonical(_normalized_implementation(record['implementation'])):
        raise ValueError('Actual complete source copy closure changed')
    artifact=record['artifact']
    if sha(artifact['path'])!=artifact['sha256']:raise ValueError('Actual copy program artifact changed')
    actual=json.loads(Path(artifact['path']).read_text());ports=record['observation']['ports'];metadata=actual.pop('operand_metadata',None)
    if(not isinstance(metadata,dict)or set(metadata)!={'shapes','dtypes','layouts','mesh_shape','arg_roles','shard_spec'}
            or metadata['shapes']!=[x['shape']for x in ports]or metadata['dtypes']!=['bf16','bf16']
            or metadata['arg_roles']!='in,out'or metadata['mesh_shape']!=[1,1]or metadata['shard_spec']not in(None,'')
            or len(metadata['layouts'])!=2):raise ValueError('Actual complete copy typed operand metadata changed')
    for port,layout in zip(ports,metadata['layouts'],strict=True):
        r,c=port['shape'];exact=('#ttnn.ttnn_layout<(d0, d1) -> (d0, d1), <1x1>, memref<'
            +str(r//32)+'x'+str(c//32)+'x!ttcore.tile<32x32, bf16>, #ttnn.buffer_type<dram>>, <interleaved>>')
        if layout not in('',exact):raise ValueError('Original contiguous copy tile/DRAM/interleaved layout changed')
    parameters=canonical(p).decode();port_meta=canonical([dict(shape=r['shape'],dtype=r['dtype'])for r in ports]).decode()
    rebuilt=_render(builder,parameters,port_meta)
    if canonical(actual)!=canonical(rebuilt):raise ValueError('Actual complete original copy CPP/CB/core/config/tensor tables changed')
    programs=artifact_programs(actual,[dict(shape=p['shape'],dtype='BFloat16',memory='DRAM')for p in ports])
    return dict(family=FAMILY,source_module=MODULE,actual_operation_id=record['operation_id'],builder=builder,
        constructor_parameters=p,actual_GenericOp_programs=len(programs),
        full_actual_source_factory_tables_and_typed_ports_verified=True,
        metadata_compile_log=deepcopy(_LOGS[(builder,parameters,port_meta)]),
        Original_Source224_and555_copy_math_unchanged=True,
        source_native_transport_NOT_independent_reference=True,
        physical_alias_capacity_completion_fullstate_and_lifecycle_guards_still_required=True)
