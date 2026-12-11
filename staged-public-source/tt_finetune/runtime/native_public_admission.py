"""Scoped reviewed Native admission, separate from installation and experiments.

The installed package's hash-sealed index is the trust anchor. No environment,
cache hit, Source transport receipt or capability bit can activate an authority.
Source transport is a REQUIRED new-instance proof, not an independent oracle.
This module does not execute a kernel, open hardware or alter process globals.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path,PurePosixPath

INDEX='TT_NATIVE_REVIEWED_PUBLIC_AUTHORITY_INDEX_V1'
AUTHORITY='TT_NATIVE_REVIEWED_PUBLIC_AUTHORITY_V1'
PREPARATION='TT_NATIVE_REVIEWED_PREPARATION_ADMISSION_V1'
BINDING='TT_NATIVE_REVIEWED_EXACT_REQUEST_ADMISSION_V1'
QUALIFIED='QUALIFIED_PUBLIC_NATIVE_EXECUTION'
_ACTIVE=ContextVar('tt_reviewed_native_preparation',default=None)
_VERIFY_DEPTH=ContextVar('tt_reviewed_binding_depth',default=0)


class NativeAdmissionError(RuntimeError):
    def __init__(self,status,detail):
        self.status,self.detail=status,detail
        super().__init__(status+': '+detail)


def _fail(status,detail):raise NativeAdmissionError(status,detail)
def _canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def _id(value):return hashlib.sha256(_canonical(value)).hexdigest()
def _sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def _pin(path):return dict(path=str(Path(path).absolute()),sha256=_sha(path))
def _package():return Path(__file__).resolve().parents[1]
def _source_fingerprint(files):
    return _id(dict(schema='PORTABLE_PACKAGE_SOURCE_SHA256_V1',files=files))


def _relative(package,item):
    name=item.get('path');relative=PurePosixPath(name)if isinstance(name,str)else PurePosixPath('/')
    if (not name or relative.is_absolute()or any(p in('.','..')for p in relative.parts)or'\\'in name):
        _fail('NATIVE_AUTHORITY_INVALID','Authority resources must be package-relative')
    path=package.joinpath(*relative.parts)
    actual=path.resolve(strict=True)
    if not actual.is_relative_to(package)or _sha(actual)!=item.get('sha256'):
        _fail('NATIVE_AUTHORITY_CHANGED','Authority/evidence escaped its package or changed bytes')
    return actual


def required_capabilities(request,args):
    """Public semantics, no model-name table or checkpoint allowlist."""
    train=request['training'];adapter=request['adapter'];data=request['data']
    dtype=str(train['dtype']).removeprefix('torch.')
    required={'training.device_owned_steps_v1','input.bounded_source_windows_v1',
        'adapter.'+adapter.get('adapter_type','lora'),'precision.'+dtype,
        'storage.'+train.get('memory_mode','auto')}
    for name in data.get('native_input_requirements',()):required.add('input.'+name)
    if train.get('gradient_accumulation_steps',1)>1:required.add('training.accumulation')
    if train.get('gradient_checkpointing'):required.add('training.checkpointing')
    if adapter.get('modules_to_save'):required.add('training.full_modules')
    if adapter.get('lora_dropout',0):required.add('training.lora_dropout')
    if adapter.get('use_dora'):required.add('training.dora')
    if adapter.get('lora_plus_lr_ratio')is not None:required.add('training.lora_plus')
    if adapter.get('bias','none')!='none':required.add('training.bias')
    if request.get('source_observation_profile'):required.add('diagnostics.first_gradient')
    if request.get('automatic_sdk_repair_policy')is not None:required.add('repairs.qualified_sdk_policy')
    if train.get('eval_strategy','none')!='none'or train.get('eval_on_start')or train.get('eval_on_end'):
        required.add('training.evaluation')
    for name in ('optimizer_layout','optimizer_packing_strategy','execution_graph_layout'):
        required.add(name+'.'+str(train[name]))
    if train.get('experimental_fx_fusion'):required.add('frontend.fx_fusion')
    if getattr(args,'runtime_mode','isolated')=='persistent':required.add('runtime.persistent')
    if getattr(args,'auto_tune',False)or getattr(args,'auto_tune_qualification_oracle',False):required.add('runtime.qualified_autotune')
    if getattr(args,'auto_smoke',False):required.add('runtime.fresh_smoke')
    if getattr(args,'profile_device_memory',False):required.add('diagnostics.memory_observations')
    if train.get('save_strategy','none')!='none':required.add('training.periodic_checkpoints')
    return sorted(required)


@dataclass(frozen=True)
class ReviewedNativeAuthority:
    package:Path
    index:dict
    identity:dict
    document:dict

    def verify_source(self,files,source_manifest):
        if (_source_fingerprint(files)!=self.document['execution_source_fingerprint']
                or source_manifest!=self.document['runtime_source_manifest_sha256']):
            _fail('NATIVE_AUTHORITY_SOURCE_MISMATCH','Current source/SDK closure differs from reviewed authority')

    def require_capabilities(self,request,args):
        if request.get('experimental_sdk_descriptor_repair')or request.get('experimental_source_compiler_statistics_ownership'):
            _fail('NATIVE_PUBLIC_EXPERIMENTAL_REPAIR_NOT_REVIEWED','Ordinary admission needs the independently accepted automatic repair policy')
        policy=request.get('automatic_sdk_repair_policy')
        if policy is not None and policy!=self.document.get('qualified_sdk_repair_policy_identity'):
            _fail('NATIVE_AUTHORITY_REPAIR_POLICY_MISMATCH','Automatic SDK repair policy differs from reviewed Native authority')
        required=required_capabilities(request,args)
        missing=set(required)-set(self.document['capabilities'])
        if missing:_fail('NATIVE_PUBLIC_CAPABILITY_PENDING','Unreviewed semantic capabilities: '+', '.join(sorted(missing)))
        return required

    def runtime_admission(self,*,runtime,compiler,source_manifest,build_receipt=None,source=None):
        if compiler['sha256']!=self.document['HOST_compiler_sha256']:
            _fail('NATIVE_QUALIFIED_COMPILER_REVIEW_PENDING','This HOST compiler is outside the reviewed construction scope; this is not unsupported hardware')
        if source_manifest!=self.document['runtime_source_manifest_sha256']:
            _fail('NATIVE_AUTHORITY_RUNTIME_MISMATCH','Runtime source/SDK differs from reviewed authority')
        construction=self.document.get('runtime_construction',{})
        mode=construction.get('mode','EXACT_REVIEWED_ELF_V1')
        proof=None
        if mode=='REVIEWED_SOURCE_SDK_COMPILER_RECIPE_WITH_INSTANCE_PROOF_V1':
            if source is None:
                from .native_runtime_artifact import NativeRuntimeSource
                source=NativeRuntimeSource.packaged()
            if not isinstance(build_receipt,dict)or _sha(build_receipt['path'])!=build_receipt.get('sha256'):
                _fail('NATIVE_RUNTIME_BUILD_RECEIPT_REQUIRED','Local Native construction needs its immutable actual build receipt')
            saved=json.loads(Path(build_receipt['path']).read_text())
            if (saved.get('runtime')!=runtime or saved.get('compiler',{}).get('sha256')!=compiler['sha256']
                    or saved.get('source',{}).get('manifest_sha256')!=source_manifest
                    or _sha(runtime['path'])!=runtime['sha256']):
                _fail('NATIVE_AUTHORITY_RUNTIME_MISMATCH','Actual local ELF/build receipt differs from source/SDK/compiler binding')
            if runtime['sha256']in construction.get('exact_elf_fastpath_sha256',[]):
                proof=dict(mode='EXACT_REVIEWED_ELF_REUSE',runtime_build_receipt=deepcopy(build_receipt))
            else:
                from .native_runtime_build_recipe import verify_build_recipe
                result=verify_build_recipe(saved.get('build_recipe',{}),source=source,compiler=saved['compiler'],
                    source_manifest=source_manifest,expected_sha256=construction['normalized_recipe_sha256'])
                proof=dict(mode='EXACT_NORMALIZED_SOURCE_SDK_COMPILER_RECIPE',runtime_build_receipt=deepcopy(build_receipt),recipe=result)
        elif mode=='EXACT_REVIEWED_ELF_V1':
            if runtime['sha256']!=self.document['runtime_elf_sha256']:
                _fail('NATIVE_AUTHORITY_RUNTIME_MISMATCH','ELF differs from the explicitly reviewed exact fastpath')
        else:_fail('NATIVE_AUTHORITY_INVALID','Unknown reviewed runtime construction contract')
        return dict(contract=PREPARATION,authority=self.identity,
            execution_source_fingerprint=self.document['execution_source_fingerprint'],
            runtime_source_manifest_sha256=source_manifest,runtime_elf_sha256=runtime['sha256'],
            HOST_compiler_sha256=compiler['sha256'],runtime_construction=proof,
            review_scope=self.document['review_scope'],independent_OriginalTT_FULL_claimed=False)


def read_authority(*,package=None):
    package=(Path(package)if package is not None else _package()).resolve(strict=True)
    path=package/'_resources/native_runtime/public_authorities/INDEX.json'
    if not path.is_file():_fail('NATIVE_PUBLIC_AUTHORITY_MISSING','No reviewed Native authority is installed')
    index=json.loads(path.read_text())
    if index.get('schema')!=INDEX:_fail('NATIVE_AUTHORITY_INVALID','Unknown reviewed Native authority index')
    if index.get('state')=='PENDING_FINAL_PROOFS':
        _fail('NATIVE_PUBLIC_AUTHORITY_PENDING',index.get('reason','Required final proofs are pending'))
    if index.get('state')!='REVIEWED_SCOPED_NATIVE':_fail('NATIVE_AUTHORITY_INVALID','Unknown authority state')
    authority_path=_relative(package,index['authority']);doc=json.loads(authority_path.read_text())
    if (doc.get('schema')!=AUTHORITY or doc.get('state')!='REVIEWED_SCOPED_NATIVE'
            or not isinstance(doc.get('capabilities'),list)or not doc['capabilities']
            or not isinstance(doc.get('owner_contracts'),list)or not doc['owner_contracts']
            or not isinstance(doc.get('review_scope'),str)or not doc['review_scope']
            or doc.get('Source_transport_is_independent_numerical_reference')is not False
            or doc.get('OriginalTT_FULL_acceptance')is not False
            or doc.get('whole_execution_peak_claimed')is not False):
        _fail('NATIVE_AUTHORITY_INVALID','Authority must state its exact limited acceptance scope')
    gates=doc.get('reviewed_gates',{})
    for name,kind in [('numerical_owners','INDEPENDENT_NUMERICAL_OWNER_REVIEW'),
                      ('physical_execution','ACTUAL_MEMORY_OWNERSHIP_COMPLETION_REVIEW'),
                      ('installed','ACTUAL_OUTSIDE_CHECKOUT_PUBLIC_ROUTE_REVIEW')]:
        gate=gates.get(name,{})
        if (gate.get('status')!='ACCEPTED_SCOPED'or gate.get('authority_kind')!=kind
                or not gate.get('scope')or not gate.get('evidence')):
            _fail('NATIVE_AUTHORITY_INCOMPLETE','Missing separate '+name+' reviewed authority')
        for item in gate['evidence']:_relative(package,item)
    identity=dict(index_sha256=_sha(path),authority_path=index['authority']['path'],authority_sha256=index['authority']['sha256'])
    return ReviewedNativeAuthority(package,index,identity,doc)


def _current(authority):
    from .native_compiler import source_identity
    from .native_runtime_artifact import NativeRuntimeSource
    source=NativeRuntimeSource.packaged()
    authority.verify_source(source_identity(),_sha(source.bundle/'manifest.json'))
    return authority


def ordinary_request_policy(request,args):
    """Pure policy identity; missing authority does not break CPU inspection."""
    if getattr(args,'backend',None)=='blackhole_xla':return None  # Explicit numerical reference override.
    if os.environ.get('TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE')=='1':return None
    try:authority=read_authority()
    except NativeAdmissionError as error:
        if error.status in('NATIVE_PUBLIC_AUTHORITY_MISSING','NATIVE_PUBLIC_AUTHORITY_PENDING'):return None
        raise
    from .native_launch import candidate_allowed
    if candidate_allowed(args):return None  # Preserve all explicit experiment identities.
    authority=_current(authority)
    authority.require_capabilities(request,args)
    return dict(contract=AUTHORITY,authority=authority.identity)


def require_ordinary_authority(request,args):
    authority=_current(read_authority())
    required=authority.require_capabilities(request,args)
    expected=dict(contract=AUTHORITY,authority=authority.identity)
    if request.get('reviewed_native_public_policy')!=expected:
        _fail('NATIVE_AUTHORITY_REQUEST_MISMATCH','Ordinary cold request lacks its exact reviewed policy identity')
    return authority


def can_stage_ordinary_source(model,args,data_config):
    from ..native_public import request_contract
    request=request_contract(model,args,data_config)
    if 'reviewed_native_public_policy'not in request:return False
    require_ordinary_authority(request,args)
    return True


@contextmanager
def reviewed_preparation(authority,request,*,runtime,compiler,source_manifest,build_receipt=None):
    admission=authority.runtime_admission(runtime=runtime,compiler=compiler,source_manifest=source_manifest,build_receipt=build_receipt)
    token=_ACTIVE.set((authority,deepcopy(request),admission))
    try:yield admission
    finally:_ACTIVE.reset(token)


def current_preparation_identity():
    active=_ACTIVE.get()
    if active is None:return None
    _,request,admission=active
    return dict(admission=deepcopy(admission),public_request_sha256=_id(request))


def verify_reviewed_capture(capture,*,request,admission,source_files):
    root=Path(capture['source_result']['path']).parent
    source=json.loads((root/'request.json').read_text())
    expected=dict(admission=admission,public_request_sha256=_id(request))
    if (source.get('reviewed_native_preparation_admission')!=expected
            or source.get('package_sources')!=source_files
            or source.get('source_sha256')!=_source_fingerprint(source_files)):
        from .native_capture_compatibility import verify_metadata_successor
        verify_metadata_successor(source,request=request,admission=admission,source_files=source_files)
    return _pin(root/'request.json')


def preparation_capability(capability):
    active=_ACTIVE.get()
    if active is None:return False
    authority,_,_=active
    if capability not in authority.document['capabilities']:
        _fail('NATIVE_PUBLIC_CAPABILITY_PENDING','Unreviewed Source capability: '+capability)
    return True


def verify_runtime_admission(admission,*,runtime,source_manifest,package=None):
    authority=read_authority(package=package)
    if package is None:authority=_current(authority)
    expected=authority.runtime_admission(runtime=runtime,
        compiler=dict(sha256=admission.get('HOST_compiler_sha256')),source_manifest=source_manifest,
        build_receipt=(admission.get('runtime_construction')or{}).get('runtime_build_receipt'))
    if admission!=expected:_fail('NATIVE_AUTHORITY_CHANGED','Native preparation admission changed')
    return authority


def observed_owner_contracts(capture):
    """Read ONLY actual Source-exported owner declarations; never guess names."""
    root=Path(capture['source_result']['path']).parent
    contracts=[]
    for name in ('EVOLVING_INPUT.json','SOURCE_NUMERICAL_POLICY.json','ORDINAL_INPUTS.json',
                 'STATE_LAYOUT.json'):
        path=root/name
        if not path.is_file():continue
        value=json.loads(path.read_text())
        if name=='SOURCE_NUMERICAL_POLICY.json':value=value['requested']
        if name=='STATE_LAYOUT.json':
            value=value.get('source_typed_optimizer_lanes',value)
            contract=(value.get('schema')or value.get('source_state_precision_contract')
                or value.get('optimizer_metadata',value.get('common_optimizer_metadata',{})).get('format'))
        else:contract=value.get('contract',value.get('schema'))
        if not isinstance(contract,str)or not contract:
            _fail('NATIVE_OWNER_AUTHORITY_MISSING','Actual Source omitted its '+name+' owner contract')
        contracts.append(dict(contract=contract,document=_pin(path)))
    if capture.get('frozen_storage_profile')is not None:
        item=capture['frozen_storage_profile'];path=Path(item['path'])
        if _sha(path)!=item['sha256']:_fail('NATIVE_OWNER_AUTHORITY_CHANGED','Actual BFP storage owner document changed')
        value=json.loads(path.read_text());contract=value.get('contract')
        if not isinstance(contract,str):_fail('NATIVE_OWNER_AUTHORITY_MISSING','Actual BFP owner omitted its contract')
        contracts.append(dict(contract=contract,document=_pin(path)))
    if not contracts:_fail('NATIVE_OWNER_AUTHORITY_MISSING','No actual Source owner declarations')
    return contracts


def verify_observed_owners(authority,capture):
    # These exact table checks use the SDK's device-less compiler. Keep its
    # native dependencies and imports out of the ordinary API process.
    from .native_owner_metadata import verify_isolated
    return verify_isolated(authority,capture)


def _verify_observed_owners_in_process(authority,capture):
    owners=observed_owner_contracts(capture)
    from .native_compiler import source_identity
    from .native_capture_owner_families import verify_capture_owner_families
    closure=verify_capture_owner_families(authority,capture,source_files=source_identity())
    # ABI names remain useful transport provenance; the actual source/precision/
    # primitive-family closure above is the numerical admission authority.
    return [*owners,dict(contract='REVIEWED_GENERIC_BF16_SOURCE_OWNER_CLOSURE_V1',review=closure)]


def promote_exact_binding(manifest,*,proof,authority,owner_observations):
    """After real verify_source_transport ONLY; does not promote its oracle scope."""
    authority.verify_source(manifest['source_files'],manifest['runtime_build']['source_manifest_sha256'])
    expected_admission=authority.runtime_admission(runtime=manifest['runtime'],compiler=manifest['runtime_build']['compiler'],source_manifest=manifest['runtime_build']['source_manifest_sha256'],build_receipt=manifest.get('runtime_build_receipt'))
    if manifest.get('reviewed_preparation_admission')!=expected_admission:
        _fail('NATIVE_AUTHORITY_CHANGED','Promotion lacks its exact reviewed runtime preparation')
    if manifest.get('status')not in('INTEGRATION_CANDIDATE',QUALIFIED):
        _fail('NATIVE_AUTHORITY_INVALID','Only a verified Native preparation or safe data derivative can be reviewed')
    value=json.loads(Path(proof['path']).read_text())
    execution=value.get('execution',{})
    if (_sha(proof['path'])!=proof['sha256']or value.get('status')!='SOURCE_TO_NATIVE_COMPILER_TRANSPORT_EXACT'
            or type(value.get('evolving_steps'))is not int or value['evolving_steps']<2
            or value['evolving_steps']!=manifest['compilation_capture']['discarded_preparation_updates']
            or value.get('all_losses_signed_words_exact')is not True
            or type(value.get('all_physical_terminal_bytes_exact'))is not int or value['all_physical_terminal_bytes_exact']<=0
            or value.get('signed_zero_and_padding_included')is not True
            or execution.get('actual_executor')not in('native_device_owned','native_bounded_resident_regions')
            or execution.get('fallback')is not None
            or execution.get('HOST_numerical_submissions_during_device_execution')!=0
            or execution.get('all_evolving_updates_complete')is not True
            or value.get('independent_Original_TT_STRICT5_FULL_or_clean_performance_acceptance')is not False):
        _fail('NATIVE_INSTANCE_QUALIFICATION_FAILED','Missing actual exact instance transport/complete-state proof')
    actual_program=execution.get('program',{})
    if (execution.get('runtime')!=manifest['runtime']or not actual_program
            or _sha(actual_program['path'])!=actual_program.get('sha256')
            or actual_program.get('template')!=manifest['template']):
        _fail('NATIVE_INSTANCE_QUALIFICATION_FAILED','Instance proof is not bound to this exact runtime/program template')
    verified_binding=Path(execution.get('binding','/'))
    verified_manifest=json.loads(verified_binding.read_text())
    verify_reviewed_capture(manifest['compilation_capture'],request=verified_manifest['request'],
        admission=manifest['reviewed_preparation_admission'],source_files=manifest['source_files'])
    if verified_manifest.get('request')!=manifest.get('request'):
        _validate_data_derivation(manifest)
    for key in('runtime','template','state_layout','source_files','inputs','compilation_capture'):
        if verified_manifest.get(key)!=manifest.get(key):
            _fail('NATIVE_INSTANCE_QUALIFICATION_FAILED','Instance proof verified a different '+key)
    if owner_observations!=verify_observed_owners(authority,manifest['compilation_capture']):
        _fail('NATIVE_OWNER_AUTHORITY_CHANGED','Actual owner roster changed after Source preparation')
    from .native_capture_owner_families import verify_prepared_source_numerics
    numerical_continuity=verify_prepared_source_numerics(manifest)
    result=deepcopy(manifest)
    result['status']=QUALIFIED
    result['source_transport_validation']=deepcopy(proof)
    result['reviewed_public_admission']=dict(contract=BINDING,
        authority=deepcopy(authority.identity),request_sha256=_id(result['request']),
        execution_source_fingerprint=_source_fingerprint(result['source_files']),
        runtime_elf_sha256=result['runtime']['sha256'],
        runtime_source_manifest_sha256=result['runtime_build']['source_manifest_sha256'],
        template_sha256=result['template']['sha256'],state_layout_sha256=result['state_layout']['sha256'],
        data_preparation_derivation=deepcopy(result.get('data_preparation_reuse')),
        actual_source_owner_observations=owner_observations,instance_source_transport=deepcopy(proof),
        actual_source_numerical_payload_continuity=numerical_continuity,
        independent_numerical_owner_review='SEPARATE_INSTALLED_AUTHORITY_NOT_SOURCE_TRANSPORT',
        physical_and_installed_review='SEPARATE_INSTALLED_AUTHORITY',
        physical_instance_scope='ACTUAL_EXISTING_ALLOCATION_CAPACITY_GUARDS_COMPLETION_AND_OWNER_SAMPLES;EXACT_PEAK_UNKNOWN',
        OriginalTT_FULL_claimed=False,whole_execution_peak_claimed=False)
    return result


def _verify_reviewed_binding(manifest,*,package=None):
    authority=read_authority(package=package)
    if manifest.get('request',{}).get('reviewed_native_public_policy')!=dict(contract=AUTHORITY,authority=authority.identity):
        _fail('NATIVE_AUTHORITY_REQUEST_MISMATCH','Reviewed request selected a different installed authority')
    admission=manifest.get('reviewed_preparation_admission')
    if not isinstance(admission,dict):_fail('NATIVE_AUTHORITY_INCOMPLETE','Reviewed binding lacks runtime preparation authority')
    if manifest['runtime_build']['compiler']['sha256']!=admission.get('HOST_compiler_sha256'):
        _fail('NATIVE_AUTHORITY_RUNTIME_MISMATCH','Binding compiler differs from reviewed preparation')
    construction=admission.get('runtime_construction')
    if construction is not None and construction.get('runtime_build_receipt')!=manifest.get('runtime_build_receipt'):
        _fail('NATIVE_AUTHORITY_CHANGED','Binding replaced its actual reviewed local build receipt')
    verify_runtime_admission(admission,runtime=manifest['runtime'],source_manifest=manifest['runtime_build']['source_manifest_sha256'],package=package)
    authority.verify_source(manifest['source_files'],manifest['runtime_build']['source_manifest_sha256'])
    _current(authority)if package is None else None
    owners=verify_observed_owners(authority,manifest['compilation_capture'])
    if manifest['status']==QUALIFIED:
        receipt=manifest.get('reviewed_public_admission')
        expected=promote_exact_binding({**manifest,'status':'INTEGRATION_CANDIDATE'},proof=manifest['source_transport_validation'],authority=authority,owner_observations=owners)['reviewed_public_admission']
        if receipt!=expected:_fail('NATIVE_AUTHORITY_CHANGED','Reviewed exact-request binding receipt changed')
    elif manifest['status']=='INTEGRATION_CANDIDATE':
        verify_reviewed_capture(manifest['compilation_capture'],request=manifest['request'],
            admission=admission,source_files=manifest['source_files'])
    else:
        _fail('NATIVE_AUTHORITY_INVALID','Unknown reviewed preparation state')
    return admission


def verify_launch_admission(manifest,args):
    """Apply lifecycle capabilities to actual launch args, outside step execution."""
    request=manifest['request'];actual=args.to_dict()
    for name,expected in request['training'].items():
        if name in actual and actual[name]!=expected:
            _fail('NATIVE_AUTHORITY_REQUEST_MISMATCH','Actual reviewed launch changed training field: '+name)
    if bool(getattr(args,'audit_training_state',False))!=bool(request.get('source_observation_profile')):
        _fail('NATIVE_AUTHORITY_REQUEST_MISMATCH','Actual Source observation request differs from reviewed binding')
    return require_ordinary_authority(request,args)


def verify_reviewed_binding(manifest,*,package=None):
    depth=_VERIFY_DEPTH.get()
    if depth>=16:_fail('NATIVE_AUTHORITY_INVALID','Reviewed data derivation chain exceeds its bounded depth')
    token=_VERIFY_DEPTH.set(depth+1)
    try:return _verify_reviewed_binding(manifest,package=package)
    finally:_VERIFY_DEPTH.reset(token)


def _validate_data_derivation(manifest):
    from .native_data_binding import rebind_data
    reuse=manifest.get('data_preparation_reuse',{})
    if reuse.get('contract')!='UNCHANGED_NUMERICAL_PROGRAM_WITH_TYPED_DYNAMIC_DATA_V1':
        _fail('NATIVE_INSTANCE_QUALIFICATION_FAILED','Instance verified a different request without a typed-data derivation')
    origin=reuse.get('origin',{})
    if _sha(origin['path'])!=origin.get('sha256'):
        _fail('NATIVE_AUTHORITY_CHANGED','Reviewed data origin changed')
    original=json.loads(Path(origin['path']).read_text())
    if original.get('status')!=QUALIFIED:
        _fail('NATIVE_AUTHORITY_INVALID','Data derivation cannot promote an experimental origin')
    verify_reviewed_binding(original)
    expected=rebind_data(original,manifest['request'],origin=origin)
    if expected is None:_fail('NATIVE_AUTHORITY_REQUEST_MISMATCH','Data derivation changes the numerical request')
    for key in('request','data_preparation_reuse','runtime','template','state_layout','source_files','inputs','compilation_capture','reviewed_preparation_admission'):
        if expected.get(key)!=manifest.get(key):
            _fail('NATIVE_AUTHORITY_CHANGED','Reviewed typed-data derivation changed '+key)


def refresh_rebound_reviewed_binding(manifest):
    """Reuse the existing safe CPU-data rebinder without another Source run."""
    _validate_data_derivation(manifest)
    authority=_current(read_authority())
    return promote_exact_binding(manifest,proof=manifest['source_transport_validation'],
        authority=authority,owner_observations=verify_observed_owners(authority,manifest['compilation_capture']))
