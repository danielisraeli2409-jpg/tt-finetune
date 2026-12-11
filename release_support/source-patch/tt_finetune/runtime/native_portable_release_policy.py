"""Bounded release policy derived from pinned, already completed regression receipts.
No historical qualification document is rewritten and no candidate flags are set.
"""
import hashlib
import json
from pathlib import Path

RELEASES = {'embedding_backward_descriptor': ('_resources/sdk_repairs/qualifications/portable-embedding_backward_descriptor.json', 'f518d473687acf89bd9e201222ed31bd344882c64a6bbb06db7fd47b32104c81'), 'compiler_statistics_local': ('_resources/sdk_repairs/qualifications/portable-compiler_statistics_local.json', 'bc0ccf71f41256c8795114d7164e6875d5832e93785bc659125e9a396765b34b')}
DERIVATION_SHA = '312f65ef806a03ef5b1a16f9e1cc7631a3277bf1302eb01177ef9575bf9eea41'


def _root(package=None):
    return Path(package or Path(__file__).resolve().parents[1]).resolve(strict=True)


def _load(identity, package=None):
    root = _root(package)
    name, expected = identity
    if identity not in RELEASES.values():
        raise ValueError('Unknown bounded portable release authority')
    path = (root / name).resolve(strict=True)
    raw = path.read_bytes()
    if not path.is_relative_to(root) or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Portable release evidence changed')
    d = json.loads(raw)
    if (d['schema'] != 'TTF_BOUNDED_PORTABLE_RELEASE_V1'
            or d['derivation_sha256'] != DERIVATION_SHA
            or d['full_historical_domain_transferred'] is not False
            or d['manylinux_certified'] is not False):
        raise ValueError('Portable release scope changed')
    return d


def release_admitted(package=None):
    root = _root(package)
    prior = root / "_resources/portable-elf-derivation-predecessor.json"
    successor = root / "_resources/portable-elf-derivation.json"
    if (hashlib.sha256(prior.read_bytes()).hexdigest() != DERIVATION_SHA
            or hashlib.sha256(successor.read_bytes()).hexdigest() != 'dfe4b71d12b4b7e44f2792a83e9e87fead6ab7eaa8896eaac2a9f36078183a89'):
        raise ValueError("Bounded release SFPI successor identity changed")
    for item in RELEASES.values():
        _load(item, package)
    return True


def compiler_admitted(package=None):
    d = _load(RELEASES['compiler_statistics_local'], package)
    if d['scope'] != 'LAYER_NORM_COMPILER_COMPONENT_ONLY' or d['tensors'] != 20 or d['compared_bytes'] != 535808:
        raise ValueError('Compiler scope differs from regression evidence')
    return True


def active_authorities(package=None):
    release_admitted(package)
    return tuple(RELEASES.values())


def read_authority(identity, *, package_root):
    d = _load(identity, package_root)
    from .native_sdk_repair_selection import _read_authority
    from .native_portable_elf_derivation import derived_hash, identity as derivation_identity
    root = _root(package_root)
    kind = d['kind']
    evidence = {'portable_regression': dict(path=identity[0], sha256=identity[1])}
    if kind == 'embedding_backward_descriptor':
        from .native_embedding_rebuild_candidate import CANDIDATE, read_candidate
        old = read_candidate(CANDIDATE, package_root=root)
        if (d['scope'] != 'COMPACT_TOKEN_ROWS_DIRECT_NATIVE_8X128_BF16'
                or d['physical_bytes_exact'] != 49152 or d['losses_exact'] != 5
                or d['positive_descriptor_calls'] < 1 or d['exports_exact'] is not True
                or d['repair_dso_sha256'] != old['repair_dso_sha256']):
            raise ValueError('Embedding bounded evidence differs')
        # Preserve all candidate and historical pins. Do not extend its domain.
        evidence.update(old['evidence'])
        domains = old['domains']
        sdk = old['SDK_SHA256']
        repair = old['repair_dso_sha256']
    elif kind == 'compiler_statistics_local':
        compiler_admitted(root)
        historical = [tuple(x) for x in d['historical_authorities']]
        old = [_read_authority(x, package_root=root) for x in historical]
        from .native_sdk_repair_selection import _matches
        for a in old:
            for k, item in a['evidence'].items():
                evidence[item['path']] = item
            for domain in a['domains']:
                proof = domain.get('structural_physical_proof')
                if proof:
                    evidence[proof['path']] = proof
        registry = json.loads((root/'_resources/sdk_repairs/REGISTRY.json').read_text())['repairs'][kind]
        p = registry['runtime']['pass']
        c = registry['runtime']['compiler']
        repair = derived_hash(root, 'engine/tt_finetune/'+p['path'], p['sha256'])
        sdk = {'compiler': derived_hash(root, 'sdk/site-packages/pjrt_plugin_tt/'+c['path'], c['sha256'])}
        if (repair != d['repair_dso_sha256'] or sdk['compiler'] != d['compiler_sha256']
                or any(a['repair_dso_sha256'] != p['sha256'] or a['SDK_SHA256']['compiler'] != c['sha256'] for a in old)):
            raise ValueError('Portable compiler identity differs')
        domains=[]
        for profile in d['profiles']:
            req = dict(kind=kind, semantic='ORIGINAL_HIGHLEVEL_NN_LAYERNORM_PRIVATE_STATISTICS_V1',
                source_dtype=profile['dtype'], shape=profile['shape'],
                affine_dtypes={'weight': profile['affine'], 'bias': profile['affine']},
                semantics={'epsilon':1e-5, 'normalized_shape':[profile['shape'][-1]]})
            if not any(_matches(req, domain) for a in old for domain in a['domains']):
                raise ValueError('Compiler regression falls outside historical scope')
            domains.append(dict(semantic=req['semantic'],source_dtype=req['source_dtype'],
                shapes=[req['shape']],affine_dtypes=req['affine_dtypes'],semantics=req['semantics']))
    else:
        raise ValueError('Unknown repair kind')
    return dict(kind=kind, repair_dso_sha256=repair, SDK_SHA256=sdk,
        domains=domains, evidence=evidence, portable_derivation=derivation_identity(root),
        qualification_authority_sha256=identity[1], automatic_activation_pending=False,
        acceptance='BOUNDED_PORTABLE_REGRESSION_ADMISSION', experimental_qualification_only=False)
