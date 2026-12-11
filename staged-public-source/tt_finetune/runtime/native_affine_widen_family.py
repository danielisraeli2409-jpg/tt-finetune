"""Source552 exact typed BF16-word to FP32 widening, not arbitrary bitcopy.

Source552 independently qualifies this unchanged reader/writer in both norm
forward and VJP. Rebuild only its existing device-less metadata tables.
"""
from copy import deepcopy
import json
from pathlib import Path

from .native_owner_families import canonical,fail,implementation_descriptor,sha
from .native_source555_projection_family import _normalized_implementation
from .native_source555_children_family import (_factory,_render_original,_RENDER_LOGS,sdk_metadata_dependencies)
from .native_used_owner_census import artifact_programs

FAMILY='ORIGINAL_SOURCE552_BF16_WORD_TO_FP32_WIDEN_TABLES_V1'
MODULE='tt_finetune.kernels.tt_lang_bf16_widen'
SOURCES=('kernels/tt_lang_bf16_widen.py','kernels/cpp/bf16_widen_reader.cpp','kernels/cpp/bf16_widen_writer.cpp',
    'kernels/tt_lang_adamw.py','kernels/tt_lang_frozen_linear_lora.py')


def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)


def widen_constructor(record):
    ports=record['observation']['ports'];attrs=record['observation']['attributes']
    if(len(ports)!=2 or any(set(p)-{'shape','dtype','wrapper_identity'}for p in ports)
        or [p['dtype']for p in ports]!=['bf16','f32']or ports[0]['shape']!=ports[1]['shape']
        or len(ports[0]['shape'])!=2 or any(type(v)is not int or v<=0 or v%32 for v in ports[0]['shape'])
        or record['arg_roles']!=['in','out']or attrs.get('arg_roles')!='in,out'
        or attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
        or attrs.get('shard_spec','')!=''or set(attrs)-{'kernel_id','version_tag','arg_roles','shard_spec'}):
        raise ValueError('Source word widen requires exact BF16->FP32 identical tiled matrix ports/roles')
    functions={r['qualname']for r in record['implementation']['functions']if r['module']==MODULE}
    if functions!={'build_bf16_widen.<locals>._program','build_bf16_widen.<locals>.operation'}:
        raise ValueError('Actual source word-widen factory/function roster changed')
    return dict(zip(('rows','columns'),ports[0]['shape'],strict=True))


def verify_affine_word_widen(record,rule,*,current_source_files,owners):
    if(rule.get('family')!=FAMILY or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
        or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
        or rule.get('Source_transport_is_independent_numerical_reference')is not False
        or rule.get('source552_actual_forward_and_backward_widen_CPP_qualified')is not True):
        _pending('Original Source552 word-widen helper requires its independent scoped family review')
    p=widen_constructor(record)
    from .native_compiled_affine_child_family import NORM,compiled_affine_norm_relation
    parents=[]
    for owner in owners:
        if(owner.get('module'),owner.get('qualname'))!=NORM:continue
        relation=compiled_affine_norm_relation(owner)
        if(relation['rows'],relation['hidden'])==(p['rows'],p['columns']):parents.append(relation)
    if not parents:_pending('Source552 word-widen has no actual typed compiled-affine caller domain')
    child=_verify_word_widen_tables(record,rule,current_source_files=current_source_files)
    return dict(child,family=FAMILY,actual_compiled_affine_typed_domains=parents,
        source552_independent_forward_VJP_authority_reused=True)


def affine_word_widen_context_present(record,owners):
    """Select only an actual relevant affine owner; malformed candidates fail later."""
    from .native_compiled_affine_child_family import NORM
    p=widen_constructor(record)
    for owner in owners:
        if(owner.get('module'),owner.get('qualname'))!=NORM:continue
        metadata=owner.get('actual_compiled_affine_norm')
        if not isinstance(metadata,dict)or 'rows'not in metadata or 'width'not in metadata:return True
        if(metadata['rows'],metadata['width'])==(p['rows'],p['columns']):return True
    return False


def _verify_word_widen_tables(record,rule,*,current_source_files):
    """Common strict original factory/closure/SDK/CPP table validator only.

    Both callers must separately prove their own reviewed actual typed norm
    domain. This routine supplies no affine/RMS source or parent authority.
    """
    if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies():
        _pending('Original word-widen SDK compiler/serializer changed')
    seals=rule.get('implementation_sources',{})
    if(not all(k in seals for k in SOURCES)or any(current_source_files.get(k)!=v for k,v in seals.items())
        or any(seals.get(k)!=v for k,v in record['implementation']['source_files'].items())):
        _pending('Original word-widen Python/CPP/SDK/helper source changed')
    p=widen_constructor(record)
    operation=_factory(MODULE,p);entry=operation._tt_lang_operation_entry
    if(entry.operation_id!=record['operation_id']or entry.version_tag!=record['version_tag']):
        raise ValueError('Actual word-widen Source factory identity differs')
    import tt_finetune
    expected=implementation_descriptor(entry,Path(tt_finetune.__file__).resolve().parent)
    if canonical(_normalized_implementation(expected))!=canonical(_normalized_implementation(record['implementation'])):
        raise ValueError('Actual complete word-widen source closure differs')
    item=record['artifact']
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual word-widen program artifact changed')
    actual=json.loads(Path(item['path']).read_text());metadata=actual.pop('operand_metadata',None);ports=record['observation']['ports']
    if(not isinstance(metadata,dict)or set(metadata)!={'shapes','dtypes','layouts','mesh_shape','arg_roles','shard_spec'}
        or metadata['shapes']!=[r['shape']for r in ports]or metadata['dtypes']!=['bf16','f32']
        or metadata['arg_roles']!='in,out'or metadata['mesh_shape']!=[1,1]or metadata['shard_spec']not in(None,'')
        or len(metadata['layouts'])!=2):raise ValueError('Actual word-widen typed operand metadata changed')
    for port,layout in zip(ports,metadata['layouts'],strict=True):
        rows,columns=port['shape'];exact=('#ttnn.ttnn_layout<(d0, d1) -> (d0, d1), <1x1>, memref<'
            +str(rows//32)+'x'+str(columns//32)+'x!ttcore.tile<32x32, '+port['dtype']
            +'>, #ttnn.buffer_type<dram>>, <interleaved>>')
        if layout not in('',exact):raise ValueError('Actual word-widen layout is not original tiled/interleaved DRAM')
    params=canonical(p).decode();port_metadata=canonical([dict(shape=v['shape'],dtype=v['dtype'])for v in ports]).decode()
    rebuilt=_render_original(MODULE,params,port_metadata)
    if canonical(actual)!=canonical(rebuilt):raise ValueError('Actual whole word-widen CPP/CB/core/config/port tables differ')
    programs=artifact_programs(actual,[dict(shape=v['shape'],dtype=dt,memory='DRAM')for v,dt in zip(ports,('BFloat16','Float32'),strict=True)])
    if not record.get('used_generic_indices'):
        raise ValueError('Constructed word-widen helper is not actual used GenericOp evidence')
    return dict(source_module=MODULE,actual_operation_id=record['operation_id'],constructor_parameters=p,
        actual_GenericOp_programs=len(programs),full_actual_source_factory_tables_and_typed_ports_verified=True,
        word_contract='FP32_word=BF16_unsigned_word<<16; source immutable; no SFPU conversion',
        arbitrary_FP32_copy_or_SFPU_bitidentity_NOT_granted=True,
        metadata_compile_log=deepcopy(_RENDER_LOGS[(MODULE,params,port_metadata)]),
        actual_Source_Native_fullstate_RNG_ownership_capacity_completion_and_installed_gates_still_required=True)
