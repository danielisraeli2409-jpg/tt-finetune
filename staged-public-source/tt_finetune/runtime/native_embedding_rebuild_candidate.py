"""Test-only, source-pinned selection of the rebuilt embedding DSO.

The historical authority is validated, never relabelled. The candidate covers
only the existing 8x128 BF16 compact-row fixture and is NOT an accepted authority.
"""
import json
import os
from pathlib import Path

CANDIDATE = ('_resources/sdk_repairs/embedding_backward_descriptor/37e034097ea7a165f8e2cf8ad1dc1ee2b530e2734e38ebc1260c947458033e31/qualification-candidate.json', 'dfccc5a693e5539325240db83e40b3055c9f3a9312b994ff139f7ecac2a67b7b')
HISTORICAL = ('_resources/sdk_repairs/qualifications/embedding_backward_descriptor-authority.json', 'b628997696a939e3613b554bbe05572bc358bede3b458f2af5313bd8a89a6b47')
KIND = 'embedding_backward_descriptor'


def enabled():
    return os.environ.get('TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE') == '1'


def active_authorities(historical):
    from .native_portable_elf_derivation import document
    document()
    if historical[0] != HISTORICAL:
        raise ValueError('Historical embedding qualification changed')
    from .native_portable_release_policy import active_authorities as release_authorities
    return release_authorities()


def read_candidate(identity, *, package_root):
    from .native_sdk_repair_selection import _read_authority, _sha
    from .native_portable_release_policy import release_admitted
    if identity != CANDIDATE or (not enabled() and not release_admitted(package_root)):
        raise ValueError('Rebuilt embedding candidate needs explicit integration mode')
    root = Path(package_root).resolve(strict=True)

    def pinned(name, digest):
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or _sha(path) != digest:
            raise ValueError('Rebuilt embedding qualification input changed: ' + name)
        return path

    manifest = json.loads(pinned(*CANDIDATE).read_text())
    if (manifest['schema'] != 'TTF_EXPLICIT_EMBEDDING_REBUILD_QUALIFICATION_V1'
            or manifest['status'] != 'PENDING_INTEGRATED_TRAINING'
            or manifest['automatic_activation'] is not False
            or tuple(manifest['historical_authority'][key] for key in ('path','sha256')) != HISTORICAL):
        raise ValueError('Invalid explicit qualification manifest')
    historical = _read_authority(HISTORICAL, package_root=root)
    if historical['repair_dso_sha256'] != manifest['original_dso_sha256']:
        raise ValueError('Wrong historical descriptor identity')
    evidence = {name:dict(path=name,sha256=digest)
                for name,digest in manifest['evidence_pins'].items()}
    for item in evidence.values():
        pinned(item['path'],item['sha256'])
    row = json.loads(pinned('_resources/sdk_repairs/REGISTRY.json',
        manifest['evidence_pins']['_resources/sdk_repairs/REGISTRY.json']).read_text())['repairs'][KIND]
    build = json.loads(pinned(row['original_manifest']['path'],row['original_manifest']['sha256']).read_text())
    candidate = manifest['candidate_dso_sha256']
    if (row['runtime']['dso']['sha256'] != candidate or build['dso']['sha256'] != candidate
            or row['default_enabled'] is not False or row['acceptance'] != 'EXPERIMENTAL_NOT_ACCEPTED'
            or build['numerical_acceptance'] is not False or build['physical_acceptance'] is not False
            or build['all_actual_header_dependencies_pinned_before_and_after_build'] is not True
            or {k:v['sha256'] for k,v in row['sdk_files'].items()} != historical['SDK_SHA256']
            or {k:v['sha256'] for k,v in build['sdk_files'].items()} != historical['SDK_SHA256']):
        raise ValueError('Candidate differs from verified rebuild or exact SDK')
    component_name = str(Path(CANDIDATE[0]).parent/'component-evidence.json')
    component = json.loads(pinned(component_name,manifest['evidence_pins'][component_name]).read_text())
    if (component['original_dso_sha256'] != manifest['original_dso_sha256']
            or component['rebuilt_dso_sha256'] != candidate
            or component['source_native_full_training_qualified'] is not False
            or len(component['original']) != 3 or component['original'] != component['rebuilt']):
        raise ValueError('Missing exact component equivalence evidence')
    # A bounded fixture test, not an extension of the old parametric proof.
    domain = next(d for d in historical['domains'] if d['semantic'] == manifest['semantic'])
    if manifest['fixture_shape'] != [8,128] or manifest['source_dtype'] != domain['source_dtype']:
        raise ValueError('Unexpected qualification geometry')
    from .native_portable_elf_derivation import derived_hash, identity
    actual_dso = derived_hash(root, "engine/tt_finetune/" + row["runtime"]["dso"]["path"], candidate)
    actual_sdk = {key: derived_hash(root, "sdk/site-packages/pjrt_plugin_tt/" + item["path"], item["sha256"])
                  for key,item in row["sdk_files"].items()}
    return dict(kind=KIND, repair_dso_sha256=actual_dso, SDK_SHA256=actual_sdk,
        portable_derivation=identity(root), historical_candidate_dso_sha256=candidate,
        domains=[dict(semantic=domain['semantic'],source_dtype=domain['source_dtype'],
            shapes=[manifest['fixture_shape']],semantics=domain['semantics'])],
        evidence=evidence, qualification_authority_sha256=CANDIDATE[1],
        automatic_activation_pending=False, acceptance='EXPLICIT_REBUILD_QUALIFICATION_ONLY',
        experimental_qualification_only=True)
