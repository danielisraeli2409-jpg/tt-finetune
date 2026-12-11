"""Explicit isolated SDK descriptor repair provenance; production default off."""
from pathlib import Path
import ctypes,hashlib,json,os
ENV='TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR'
CONTRACT='EXPERIMENTAL_EMBEDDING_BACKWARD_PHYSICAL_INITIALIZER_DESCRIPTOR_V1'
SYMBOL='_ZN4ttnn4prim32EmbeddingBackwardDeviceOperation17create_descriptorERKNS0_23EmbeddingBackwardParamsERKNS0_23EmbeddingBackwardInputsERN2tt8tt_metal6TensorE'

def _pin(item):
    path=Path(item['path']).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise ValueError('Isolated SDK descriptor repair dependency changed: '+str(path))
    return path

def load(identity):
    path=_pin(identity)
    if path.stat().st_size>4*1024*1024:raise ValueError('SDK descriptor repair manifest unexpectedly large')
    value=json.loads(path.read_text())
    packaged='_packaged_relocation'in value
    if packaged:
        from .native_packaged_repairs import read_relocated_document
        value=read_relocated_document(value)
        if value['_packaged_relocation']['kind']!='embedding_backward_descriptor':
            raise ValueError('Packaged SDK descriptor repair has the wrong artifact kind')
    if(value.get('contract')!=CONTRACT or value.get('exported_symbol')!=SYMBOL
            or value.get('default_enabled')is not False or value.get('numerical_acceptance')is not False
            or value.get('original_reader_compute_kernels_unchanged')is not True
            or value.get('logical_parameter_and_gradient_shapes_unchanged')is not True
            or value.get('fresh_process_and_disclosed_independent_Source_required')is not True):
        raise ValueError('Unqualified SDK descriptor override has no exact explicit repair contract')
    _pin(value['dso'])
    if not packaged:_pin(value['compiler'])
    for item in value['sdk_files'].values():_pin(item)
    if not packaged:
        for item in value['sources'].values():_pin(item)
    if packaged:
        from .native_packaged_repairs import original_build_provenance
        build_authority=original_build_provenance(value)
    else:build_authority=value
    if(build_authority.get('all_actual_header_dependencies_pinned_before_and_after_build')is not True
            or not build_authority.get('actual_header_dependency_sha256')):
        raise ValueError('SDK descriptor repair lacks its actual typed ABI/header identity')
    if not packaged:
        for path,sha in value['actual_header_dependency_sha256'].items():_pin(dict(path=path,sha256=sha))
    return value

def requested_identity(environment=None):
    environment=os.environ if environment is None else environment
    from .native_qualified_sdk_repairs import descriptor_from_environment
    automatic=descriptor_from_environment(environment)
    raw=environment.get(ENV)
    if raw is None:return automatic
    if automatic is not None:raise ValueError('Explicit and qualified SDK repair identities are ambiguous')
    if environment.get('TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE')!='1':
        raise ValueError('SDK descriptor repair remains an explicit unqualified integration candidate')
    identity=json.loads(raw)
    if set(identity)!={'path','sha256'}:raise ValueError('SDK repair requires a pinned manifest identity')
    load(identity);return identity

def closure(identity):
    value=load(identity);result={identity['path']:identity['sha256']}
    if '_packaged_relocation'in value:
        from .native_packaged_repairs import relocation_closure
        result.update(relocation_closure(value));return result
    rows=(value['dso'],value['compiler'],*value['sdk_files'].values(),*value['sources'].values(),
        *[dict(path=path,sha256=sha)for path,sha in value['actual_header_dependency_sha256'].items()])
    for row in rows:
        if row['path']in result and result[row['path']]!=row['sha256']:raise ValueError('Conflicting SDK repair dependency')
        result[row['path']]=row['sha256']
    return result

def preload(base,identity):
    value=load(identity);candidate=value['dso']['path']
    if any(c in candidate for c in ': \t\n'):raise ValueError('SDK repair preload path is not an unambiguous ELF path')
    if not base or candidate in base.split(':'):raise ValueError('SDK repair preload base missing or duplicated')
    return candidate+':'+base

def verify_binding(identity,*,require_calls):
    value=load(identity);library=_pin(value['dso'])
    paths={Path(line.split()[-1]).resolve()for line in Path('/proc/self/maps').read_text().splitlines()
        if len(line.split())>=6 and line.split()[-1].startswith('/')}
    sdk=Path(value['sdk_files']['lib64/_ttnncpp.so']['path']).resolve()
    if library not in paths or {p for p in paths if p.name==sdk.name}!={sdk}:raise RuntimeError('SDK repair or exact original TTNN payload is not actually mapped')
    handle=ctypes.CDLL(str(library),mode=os.RTLD_NOW|os.RTLD_LOCAL)
    contract=handle.tt_finetune_embedding_bw_repair_contract;contract.argtypes=[];contract.restype=ctypes.c_char_p
    check=handle.tt_finetune_embedding_bw_repair_binding;check.argtypes=[];check.restype=ctypes.c_int
    if contract().decode()!=CONTRACT or check()!=1:raise RuntimeError('Actual SDK descriptor symbol did not bind to the isolated repair')
    snapshot=handle.tt_finetune_embedding_bw_repair_snapshot;snapshot.argtypes=[ctypes.POINTER(ctypes.c_uint64),ctypes.c_uint64];snapshot.restype=ctypes.c_uint64
    needed=snapshot(None,0)
    if needed<4 or needed>260:raise RuntimeError('SDK repair counter extent differs')
    words=(ctypes.c_uint64*needed)();actual=snapshot(words,needed)
    if actual!=needed or words[0]!=0x4542575245504149 or words[1]!=1 or needed!=4+4*words[3]:raise RuntimeError('SDK repair counter ABI differs')
    rows=[dict(logical_rows=words[4+i*4],padded_rows=words[5+i*4],initialized_row_tiles=words[6+i*4],descriptor_calls=words[7+i*4])for i in range(words[3])]
    if sum(row['descriptor_calls']for row in rows)!=words[2]or any(row['padded_rows']%32 or row['padded_rows']<row['logical_rows']or row['initialized_row_tiles']*32!=row['padded_rows']for row in rows):
        raise RuntimeError('Actual SDK repair count does not cover physical output tiles')
    if require_calls and words[2]==0:raise RuntimeError('SDK descriptor repair was loaded but never actually invoked')
    return dict(contract=CONTRACT,repair_manifest=identity,actual_dso=value['dso'],original_SDK_TTNN=value['sdk_files']['lib64/_ttnncpp.so'],
        global_symbol_binds_to_exact_repair_DSO=True,actual_descriptor_calls=words[2],geometries=rows,
        source_qualifier='DISCLOSED_SDK_PHYSICAL_OUTPUT_INITIALIZATION_REPAIR',
        numerical_or_physical_acceptance=False)
