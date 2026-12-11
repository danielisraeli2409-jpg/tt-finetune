"""Qualified source semantics -> existing Source/Native repair loaders.

Cold preparation only. No numerical dispatch, environment-global mutation,
DSO loading, new backend or qualification inferred from registry presence.
"""
from pathlib import Path
import hashlib,json,os

FIELD='source_qualified_sdk_repairs'
ENV='TT_FINETUNE_SOURCE_QUALIFIED_SDK_REPAIRS'
SCHEMA='QUALIFIED_SOURCE_SEMANTIC_SDK_REPAIR_BINDING_V1'
POLICY='SOURCE_PINNED_ACCEPTED_SDK_REPAIR_POLICY_V1'


def _package():return Path(__file__).resolve().parents[1]
def _sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def _pin(item):
    path=Path(item['path']).resolve(strict=True)
    if _sha(path)!=item['sha256']:raise ValueError('Qualified SDK repair input changed')
    return path

def policy_identity(*,package_root=None):
    """Deterministic pre-cache policy; actual selection waits for real preflight."""
    from .native_sdk_repair_selection import _ACCEPTED_AUTHORITIES,_read_authority
    root=Path(package_root or _package()).resolve(strict=True)
    from .native_embedding_rebuild_candidate import active_authorities
    accepted=[];candidate=None
    for identity in active_authorities(_ACCEPTED_AUTHORITIES):
        value=_read_authority(identity,package_root=root)
        if not value['automatic_activation_pending']:
            item=dict(authority_sha256=value['qualification_authority_sha256'],
                kind=value['kind'],repair_dso_sha256=value['repair_dso_sha256'],SDK_SHA256=value['SDK_SHA256'])
            if value.get('experimental_qualification_only'):
                candidate=item
            else:
                accepted.append(item)
    policy=dict(schema=POLICY,accepted_authorities=accepted)
    if candidate is not None:policy['experimental_qualification_candidate']=candidate
    from .native_portable_elf_derivation import identity
    policy['portable_derivation']=identity(root)
    return policy if accepted or candidate is not None else None


def _verify_repair(kind,identity,selection):
    if kind=='embedding_backward_descriptor':
        from .native_sdk_descriptor_repair import load
        value=load(identity);dso=value['dso']
        sdk={name:item['sha256']for name,item in value['sdk_files'].items()}
    elif kind=='compiler_statistics_local':
        from .dense_compiler_statistics_ownership import read_compiler_statistics_ownership_manifest
        value=read_compiler_statistics_ownership_manifest(identity['path'],expected_sha256=identity['sha256'])
        dso=value['pass'];sdk={'compiler':value['compiler']['sha256']}
    else:raise ValueError('Unknown qualified SDK repair semantic kind')
    if any(row['repair_dso_sha256']!=dso['sha256']or row['SDK_SHA256']!=sdk for row in selection):
        raise ValueError('Materialized repair differs from independently qualified DSO/SDK')
    return value


def require_complete_source_scope(document):
    """No silently omitted owner/caller signature before automatic repair.

    This is preparation evidence validation, never model/physical admission or
    a new numerical predicate. Explicit historical controls bypass automatic
    materialization at their existing separate source-capture call boundary.
    """
    topology=document['topology']
    unresolved=topology.get('unresolved_callables',())
    if unresolved:
        raise ValueError('MISSING_ACTUAL_REQUIRED_SDK_REPAIR_CALLABLE_SCOPE: '+json.dumps(unresolved,sort_keys=True))
    observation=document.get('typed_source_norm_owner_observation')
    if observation is None:
        if topology.get('layer_norms'):
            raise ValueError('MISSING_ACTUAL_REQUIRED_TYPED_SOURCE_NORM_SCOPE')
        return
    if (not isinstance(observation,dict)
            or observation.get('contract')!='ACTUAL_SOURCE_TYPED_META_NORM_OWNERS_V1'
            or observation.get('owners')!=document.get('typed_source_norm_owners',[])):
        raise ValueError('Actual Source typed norm evidence differs from its selected owner roster')
    if observation.get('unresolved')or observation.get('status')=='MISSING_ACTUAL_TYPED_SOURCE_OBSERVATION':
        raise ValueError('MISSING_ACTUAL_REQUIRED_TYPED_SOURCE_NORM_SCOPE: '+json.dumps(observation.get('unresolved',()),sort_keys=True))


def prepare_source_repairs(observation,*,directory,package_root=None,sdk_root=None):
    """Materialize only final qualified real-topology selections, before frontend."""
    from .native_sdk_repair_selection import select_qualified_repairs
    from .native_packaged_repairs import _resolved,_publish_relocation
    root=Path(package_root or _package()).resolve(strict=True)
    document=json.loads(_pin(observation).read_text());require_complete_source_scope(document);topology=document['topology']
    owners=document.get('typed_source_norm_owners',())
    selection=select_qualified_repairs(topology,norm_owner_reports=owners,package_root=root)
    if selection['pending']:
        # Never silently reach an original underinitializing descriptor or
        # unqualified mutable-stat owner when a real repair is required.
        raise ValueError('UNQUALIFIED_REQUIRED_SDK_REPAIR_DOMAIN: '+json.dumps(selection['pending'],sort_keys=True))
    if not selection['selected']:return None
    chosen={row['kind']for row in selection['selected']}
    if any(row['kind']in chosen for row in selection['pending']):
        raise ValueError('A global SDK repair cannot cover unqualified affected source semantics')
    policy=policy_identity(package_root=root)
    if policy is None:raise ValueError('Selected SDK repair lacks its final source-pinned policy')
    if sdk_root is None:
        from .._runtime_bootstrap import bundled_site_packages
        sdk_root=bundled_site_packages()/'pjrt_plugin_tt'
    sdk=Path(sdk_root).resolve(strict=True);directory=Path(directory)
    repairs={}
    for kind in sorted(chosen):
        candidate=_resolved(kind,package=root,sdk=sdk)
        # Reuse exact immutable registry/proof bytes, WITHOUT treating their
        # experimental flags as qualification or changing their declarations.
        identity=_publish_relocation(candidate,cache_root=directory/'materialized')
        _verify_repair(kind,identity,[row for row in selection['selected']if row['kind']==kind])
        repairs[kind]=identity
    binding=dict(schema=SCHEMA,policy=policy,observation=observation,selection=selection,repairs=repairs,
        source_callable_or_precision_changed=False,per_operation_HOST_work=False,
        owned_BF16_normalization_owner_preserved=True)
    from ..text_data.core import atomic_file
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/'BINDING.json'
    with atomic_file(target,overwrite=False)as stream:json.dump(binding,stream,indent=2);stream.write('\n')
    identity=dict(path=str(target.resolve()),sha256=_sha(target))
    validate(identity,package_root=root)
    return identity


def validate(identity,*,package_root=None):
    from .native_sdk_repair_selection import select_qualified_repairs
    value=json.loads(_pin(identity).read_text());root=Path(package_root or _package()).resolve(strict=True)
    current_policy=policy_identity(package_root=root)
    if(value.get('schema')!=SCHEMA or value.get('source_callable_or_precision_changed')is not False
            or value.get('per_operation_HOST_work')is not False or value.get('owned_BF16_normalization_owner_preserved')is not True
            or value.get('policy')!=current_policy):
        raise ValueError('Qualified repair binding differs from accepted policy/owner contracts: '
            +json.dumps(dict(integration_mode=os.environ.get('TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE'),
                policy_matches=value.get('policy')==current_policy,
                recorded_candidate=(value.get('policy') or {}).get('experimental_qualification_candidate'),
                current_candidate=(current_policy or {}).get('experimental_qualification_candidate'),
                schema_matches=value.get('schema')==SCHEMA,
                source_owner_unchanged=value.get('source_callable_or_precision_changed')is False,
                host_work_absent=value.get('per_operation_HOST_work')is False,
                bf16_owner_preserved=value.get('owned_BF16_normalization_owner_preserved')is True),sort_keys=True))
    original=json.loads(_pin(value['observation']).read_text());require_complete_source_scope(original)
    expected=select_qualified_repairs(original['topology'],
        norm_owner_reports=original.get('typed_source_norm_owners',()),package_root=root)
    kinds={row['kind']for row in expected['selected']}
    if(not kinds or expected!=value['selection']or set(value['repairs'])!=kinds
            or any(row['kind']in kinds for row in expected['pending'])):
        raise ValueError('Qualified repair binding changed actual typed source requirements')
    for kind,item in value['repairs'].items():
        _verify_repair(kind,item,[row for row in expected['selected']if row['kind']==kind])
    return value


def files(identity):
    from .native_sdk_repair_selection import _ACCEPTED_AUTHORITIES,_read_authority
    value=validate(identity);result={identity['path']:identity['sha256'],
        value['observation']['path']:value['observation']['sha256']}
    root=_package()
    from .native_embedding_rebuild_candidate import active_authorities
    for row in active_authorities(_ACCEPTED_AUTHORITIES):
        authority=_read_authority(row,package_root=root)
        if authority['qualification_authority_sha256']in{
                item['qualification_authority_sha256']for item in value['selection']['selected']}:
            result[str(root/row[0])]=row[1]
            result.update({str(root/item['path']):item['sha256']for item in authority['evidence'].values()})
            for domain in authority['domains']:
                proof=domain.get('structural_physical_proof')
                if proof is not None:
                    result[str(root/proof['path'])]=proof['sha256']
                    structural=json.loads((root/proof['path']).read_text())
                    referenced=([structural['wide_evidence']]if 'wide_evidence'in structural else structural['source_component_evidence'])
                    for item in referenced:result[str(root/item['path'])]=item['sha256']
    for kind,item in value['repairs'].items():
        if kind=='embedding_backward_descriptor':
            from .native_sdk_descriptor_repair import closure
            result.update(closure(item))
        else:
            from .dense_compiler_statistics_bootstrap import _request,source_compiler_statistics_files
            result.update(source_compiler_statistics_files(_request(item['path'],item['sha256'])))
    return result


def verify_binding_repairs(manifest,request=None):
    """Single verifier for Source, Native binding and reviewed-admission consumer."""
    identity=manifest.get(FIELD)
    if identity is None:return None
    value=validate(identity);request=manifest.get('request',manifest)if request is None else request
    if request.get('automatic_sdk_repair_policy')!=value['policy']:
        raise ValueError('Selected source repairs differ from pre-cache request policy')
    capture=manifest.get('compilation_capture')
    if capture is not None and capture.get(FIELD)!=identity:
        raise ValueError('Native binding differs from actual Source repair capture')
    template=manifest.get('template')
    if template is not None:
        program=json.loads(_pin(template).read_text())
        if program.get(FIELD)!=identity:raise ValueError('Native numerical program lost Source repair identity')
    return value


def verify_worker_environment(container,environment=None):
    environment=os.environ if environment is None else environment
    expected=container.get(FIELD);raw=environment.get(ENV)
    actual=None if raw is None else json.loads(raw)
    if actual!=expected:raise ValueError('Worker qualified repair binding differs from actual Source/Native authority')
    if expected is not None:verify_binding_repairs(container)


def descriptor_for_container(container):
    value=verify_binding_repairs(container)
    return value['repairs'].get('embedding_backward_descriptor')if value else None


def compiler_request(identity):
    value=validate(identity);item=value['repairs'].get('compiler_statistics_local')
    if item is None:return None
    from .dense_compiler_statistics_bootstrap import _request
    return _request(item['path'],item['sha256'])



def preserve_explicit_rebuild_worker_mode(environment, *, policy=None):
    """Carry an explicit, validated integration opt-in across a worker boundary.

    Never infer permission from an untrusted child binding or enable it during
    ordinary public execution. The worker still validates every authority pin,
    real topology, repair identity, and numerical owner contract itself.
    """
    from .native_embedding_rebuild_candidate import CANDIDATE, enabled
    if not enabled():
        return environment
    from .native_portable_release_policy import release_admitted
    if release_admitted():
        environment.pop('TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE', None)
        return environment
    expected = policy_identity() if policy is None else policy
    candidate = (expected or {}).get('experimental_qualification_candidate')
    if not candidate or candidate.get('authority_sha256') != CANDIDATE[1]:
        raise ValueError('Explicit rebuilt repair worker lacks the source-pinned candidate policy')
    environment['TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE'] = '1'
    return environment


def configure_child_environment(environment,identity):
    """Modify ONLY the caller-owned child dictionary, never os.environ."""
    value=validate(identity)
    if environment.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR'):
        raise ValueError('Explicit candidate and automatic qualified repairs cannot ambiguously mix')
    environment[ENV]=json.dumps(identity,sort_keys=True)
    preserve_explicit_rebuild_worker_mode(environment, policy=value['policy'])
    if 'compiler_statistics_local'in value['repairs']:
        from .dense_compiler_statistics_bootstrap import configure_source_compiler_statistics_environment
        configure_source_compiler_statistics_environment(environment,compiler_request(identity))
    return environment


def descriptor_from_environment(environment=None):
    environment=os.environ if environment is None else environment
    raw=environment.get(ENV)
    if raw is None:return None
    value=validate(json.loads(raw));return value['repairs'].get('embedding_backward_descriptor')


def runtime_compatibility(manifest):
    identity=descriptor_for_container(manifest)
    if identity is None:identity=manifest.get('request',{}).get('experimental_sdk_descriptor_repair')
    automatic=manifest.get(FIELD)
    if identity is None:return dict(automatic_binding=automatic)if automatic is not None else None
    from .native_sdk_descriptor_repair import load
    value=load(identity)
    return dict(dso_sha256=value['dso']['sha256'],SDK_SHA256={key:row['sha256']for key,row in value['sdk_files'].items()},
        automatic_binding=automatic,explicit_manifest=identity if automatic is None else None)
