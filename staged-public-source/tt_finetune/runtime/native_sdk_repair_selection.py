"""Semantic repair requirements and separately pinned qualification authorities.

Metadata only: never loads an ELF, sets environment flags or changes a numerical
owner. The existing packaged registry describes bytes, not qualification. The
catalogue pins real repaired numerical scopes; cold installed gates stay explicit.
"""
from pathlib import Path
import hashlib
import json
import re

TOPOLOGY = "ACTUAL_SOURCE_TOPOLOGY_SDK_REPAIR_REQUIREMENTS_V1"
AUTHORITY = "QUALIFIED_NATIVE_SDK_REPAIR_AUTHORITY_V1"
# Real repaired numerical scopes, pinned independently of experimental registry.
# Pending cold-installed gates prevent automatic activation.
_ACCEPTED_AUTHORITIES = (('_resources/sdk_repairs/qualifications/embedding_backward_descriptor-authority.json', 'b628997696a939e3613b554bbe05572bc358bede3b458f2af5313bd8a89a6b47'), ('_resources/sdk_repairs/qualifications/compiler_statistics_local-authority.json', 'e818dc8ca71bd1d35bbbe5aeab467de1eee3b974d5f2c357132006a21572aef0'), ('_resources/sdk_repairs/qualifications/compiler_statistics_local-fp32-authority.json', 'cec0ef81e83485574658167f99733093fdb238421ef118cf0f545866f1d8b72c'))


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dtype(value):
    if not isinstance(value,str) or not re.fullmatch(r"torch\.[a-z0-9_]+",value):
        raise ValueError("Repair selection needs the effective source dtype contract")
    return value


def observe_topology(model, *, source_loader_dtype):
    """Observe real active Parameters; meta-constructor dtype is not authority.

    source_loader_dtype is the original hf_models loader/finalization config.
    It describes base/module roots, NOT adapter FP32 lanes or norm input dtype.
    No model construction, cast, parameter replacement or data read is needed.
    """
    from torch import nn
    from blacksmith.models.torch.huggingface.hf_models import TrainableTailEmbedding
    from .dense_source_modules import active_source_module, source_layer_norm
    source_loader_dtype = _dtype(str(source_loader_dtype))
    names = {id(value): name for name, value in model.named_parameters()}
    embeddings, norms, unresolved, seen = [], [], [], set()

    def visit(module, path):
        try:
            selected = active_source_module(module)
        except ValueError as error:
            unresolved.append(dict(callsite=path, reason=str(error)))
            return
        source = selected.module
        if id(source) in seen:
            return
        seen.add(id(source))
        weight, contract, semantics = None, None, None
        if type(source) is nn.Embedding and source.weight.requires_grad:
            if ("forward" in source.__dict__ or source._forward_hooks or source._forward_pre_hooks
                    or getattr(source.forward, "__func__", None) is not nn.Embedding.forward):
                unresolved.append(dict(callsite=path,reason="MODIFIED_EMBEDDING_CALLABLE_NEEDS_ACTUAL_OPERATOR_REPORT"))
                return
            if source.sparse:
                unresolved.append(dict(callsite=path,reason="SPARSE_EMBEDDING_VJP_IS_NOT_DENSE_BACKWARD_REPAIR_DOMAIN"))
                return
            weight, contract = source.weight, "ORIGINAL_NN_EMBEDDING_DENSE_WEIGHT_VJP_V1"
            semantics=dict(padding_idx=source.padding_idx,scale_grad_by_freq=source.scale_grad_by_freq,sparse=False)
        elif type(source) is TrainableTailEmbedding and source.new_delta.requires_grad:
            if ("forward" in source.__dict__ or source._forward_hooks or source._forward_pre_hooks
                    or getattr(source.forward, "__func__", None) is not TrainableTailEmbedding.forward):
                unresolved.append(dict(callsite=path,reason="MODIFIED_COMPACT_INPUT_CALLABLE_NEEDS_ACTUAL_OPERATOR_REPORT"))
                return
            weight, contract = source.new_delta, "ORIGINAL_COMPACT_INPUT_DELTA_EMBEDDING_VJP_V1"
            semantics=dict(padding_idx=None,scale_grad_by_freq=False,sparse=False)
        if weight is not None:
            if id(weight) not in names or weight.ndim != 2:
                raise ValueError("Embedding VJP has no actual global parameter/shape authority")
            rows, width = map(int, weight.shape)
            selected_owner = None
            if source_loader_dtype == 'torch.float32':
                from .dense_trainable_bridge import requires_dense_module_state
                if not requires_dense_module_state(model):
                    unresolved.append(dict(callsite=path,reason='FP32_EMBEDDING_NEEDS_ACTUAL_SELECTED_MODULE_REPLAY_OWNER'))
                else:
                    from .dense_fp32_embedding import embedding_execution_contract
                    import torch
                    selected_owner = dict(owner='trainable_module_replay',
                        contract=embedding_execution_contract(torch.float32,owner='trainable_module_replay'),
                        authority='ACTUAL_CANONICAL_TRAINABLE_ROSTER_AND_SOURCE_MODULE_PREFIX_REPLAY_V1',
                        numerical_and_physical_acceptance=False)
            embeddings.append(dict(callsite=path, parameter_name=names[id(weight)],
                contract=contract, semantics=semantics, logical_rows=rows, width=width, padded_rows=((rows+31)//32)*32,
                effective_parameter_dtype=source_loader_dtype,
                dtype_authority="ORIGINAL_BASE_MODULE_SOURCE_LOADER_DTYPE_V1",
                constructor_parameter_dtype=str(weight.dtype),
                physical_initializer_repair_required=bool(rows % 32),
                selected_source_embedding_owner=selected_owner))
        try:
            norm = source_layer_norm(source)
        except ValueError:
            norm = None
            unresolved.append(dict(callsite=path,reason="MODIFIED_LAYERNORM_CALLABLE_NEEDS_ACTUAL_OPERATOR_REPORT"))
        if norm is not None:
            affine = {name: names[id(value)] for name, value in source.named_parameters(recurse=False)}
            norms.append(dict(callsite=path, contract="ORIGINAL_HIGHLEVEL_NN_LAYERNORM_V1",
                normalized_shape=list(source.normalized_shape), epsilon=source.eps, affine_parameters=affine,
                effective_affine_dtype=source_loader_dtype if affine else None,
                effective_input_dtype=None,
                input_dtype_authority="REQUIRES_ACTUAL_TYPED_SOURCE_OWNER_REPORT",
                automatic_compiler_repair_selected=False))
        if selected.wrapper is not None:
            prefix = path + ".modules_to_save." + selected.active_adapter
        else:
            prefix = path
        for name, child in source.named_children():
            visit(child, prefix + "." + name if prefix else name)

    visit(model, "")
    return dict(schema=TOPOLOGY, effective_source_loader_dtype=source_loader_dtype,
        embedding_weight_vjps=embeddings, layer_norms=norms, unresolved_callables=unresolved,
        source_model_mutated=False, numerical_or_physical_acceptance=False)


def requirements(report, *, norm_owner_reports=()):
    """Norm decisions use actual typed owner provenance, never meta dtype guesses."""
    if report.get("schema") != TOPOLOGY:
        raise ValueError("SDK repair selection requires the actual source topology report")
    result = []
    for row in report["embedding_weight_vjps"]:
        if row["physical_initializer_repair_required"]:
            owner=row.get('selected_source_embedding_owner')
            if owner is not None:
                from .dense_fp32_embedding import embedding_execution_contract
                import torch
                expected=embedding_execution_contract(torch.float32,owner='trainable_module_replay')
                if (row['effective_parameter_dtype'] != 'torch.float32'
                        or owner.get('owner') != 'trainable_module_replay'
                        or owner.get('contract') != expected
                        or owner.get('authority') != 'ACTUAL_CANONICAL_TRAINABLE_ROSTER_AND_SOURCE_MODULE_PREFIX_REPLAY_V1'):
                    raise ValueError('Embedding repair report differs from actual typed execution owner')
                # This is a real distinct FP32 gather/VJP owner, not the SDK
                # BF16/BF8 embedding_bw descriptor. Its independent numerical
                # and physical qualification is separate, never granted here.
                continue
            result.append(dict(kind="embedding_backward_descriptor", semantic=row["contract"],
                source_dtype=_dtype(row["effective_parameter_dtype"]), shape=[row["logical_rows"],row["width"]],
                parameter_name=row["parameter_name"], callsite=row["callsite"],semantics=row["semantics"]))
    paths = {row["callsite"]:row for row in report["layer_norms"]}
    seen = set()
    for owner in norm_owner_reports:
        path = owner["callsite"]
        key=(path,tuple(owner.get("input_shape",())),owner.get("input_dtype"))
        if path not in paths or key in seen:
            raise ValueError("Norm typed report is not a unique actual source callsite/geometry")
        seen.add(key)
        if owner.get("contract") != "actual_source_TT_trainable_LayerNorm_same_generation_remat_v1":
            raise ValueError("Norm selection needs the actual qualified owner contract")
        _dtype(owner["input_dtype"])
        if owner.get("forward_owner") == "source_literal_norm_private_statistics":
            # Preserve accepted private-BF16 mathematics and all its old evidence.
            continue
        if owner.get("forward_owner") != "original_highlevel_F.layer_norm":
            raise ValueError("Unknown norm owner cannot silently acquire a compiler repair")
        affine_dtypes=owner.get("affine_dtypes")
        if (not isinstance(affine_dtypes,dict)
                or set(affine_dtypes)!=set(paths[path]["affine_parameters"])
                or any(_dtype(value)!=value for value in affine_dtypes.values())):
            raise ValueError("High-level norm selection needs actual Source affine dtypes")
        result.append(dict(kind="compiler_statistics_local", semantic="ORIGINAL_HIGHLEVEL_NN_LAYERNORM_PRIVATE_STATISTICS_V1",
            source_dtype=owner["input_dtype"], shape=list(owner["input_shape"]), callsite=path,
            affine_dtypes=affine_dtypes,semantics=dict(epsilon=paths[path]["epsilon"],normalized_shape=paths[path]["normalized_shape"])))
    return tuple(result)


def _read_authority(identity, *, package_root):
    """The identity is pinned in source, never accepted from user/registry flags."""
    from .native_portable_release_policy import RELEASES, read_authority as read_portable
    if identity in RELEASES.values():
        return read_portable(identity, package_root=package_root)
    from .native_embedding_rebuild_candidate import CANDIDATE, read_candidate
    if identity == CANDIDATE:
        return read_candidate(identity, package_root=package_root)
    root = Path(package_root).resolve(strict=True)
    name, expected = identity
    if (not isinstance(name,str) or Path(name).is_absolute() or ".." in Path(name).parts
            or not isinstance(expected,str) or not re.fullmatch("[0-9a-f]{64}",expected)):
        raise ValueError("Qualification authority needs an owned relative path and exact source-pinned SHA")
    path = (root/name).resolve(strict=True)
    if not path.is_relative_to(root) or _sha(path) != expected:
        raise ValueError("SDK repair qualification authority changed")
    value = json.loads(path.read_text())
    if (value.get("schema") != AUTHORITY or value.get("acceptance") not in ("ACCEPTED_FOR_DECLARED_SEMANTIC_DOMAIN","NUMERICAL_SCOPE_ACCEPTED_COLD_INSTALLED_PENDING")
            or value.get("registry_presence_is_qualification") is not False
            or value.get("old_14150_dX_failure_waived") is not False
            or value.get("kind") not in ("embedding_backward_descriptor","compiler_statistics_local")):
        raise ValueError("SDK repair authority must explicitly preserve independent qualification boundaries")
    if not re.fullmatch("[0-9a-f]{64}",value.get("repair_dso_sha256","")) or not value.get("SDK_SHA256"):
        raise ValueError("SDK repair authority lacks exact implementation identities")
    if any(not isinstance(name,str) or not re.fullmatch("[0-9a-f]{64}",sha)
           for name,sha in value["SDK_SHA256"].items()):
        raise ValueError("SDK repair authority contains an invalid exact SDK identity")
    repair_only=value.get('qualification_layer')=='SDK_COMPILER_OWNERSHIP_REPAIR_ONLY'
    required = ({'original_source_precision_math','physical_ownership_padding',
        'cold_relocated_host_loader','cold_installed_loader_abi'}if repair_only else
        {"numerical_source_native","physical_ownership_padding","cold_relocated_host_loader","cold_installed_source_native"})
    evidence = value.get("evidence",{})
    pending_installed=value['acceptance']=='NUMERICAL_SCOPE_ACCEPTED_COLD_INSTALLED_PENDING'
    expected_pending={'cold_installed_source_native'}if pending_installed else set()
    if (set(evidence) != required
            or any(evidence[key]!={'pending':True}for key in expected_pending)):
        raise ValueError("SDK repair authority omits its actual cold-installed pending gate")
    checked_evidence={key:item for key,item in evidence.items()if key not in expected_pending}
    if any(not re.fullmatch("[0-9a-f]{64}",item.get("sha256",""))
            or item.get("accepted_scope") != key for key,item in checked_evidence.items()):
        raise ValueError("SDK repair authority lacks distinct final numerical/physical/installed-loader evidence")
    # Evidence paths remain package-relative; no legacy dev tree dependency.
    for item in checked_evidence.values():
        evidence_path = (root/item["path"]).resolve(strict=True)
        if not evidence_path.is_relative_to(root) or _sha(evidence_path) != item["sha256"]:
            raise ValueError("SDK repair qualification evidence changed or escaped package")
    for domain in value.get("domains", ()):
        geometry=domain.get("geometry_contract")
        if geometry is None:continue
        from .native_embedding_repair_domain import CONTRACT as EMBEDDING,validate_static_proof as validate_embedding
        from .native_norm_repair_domain import CONTRACT as NORMALIZATION,validate_static_proof as validate_norm
        if geometry==EMBEDDING and value['kind']=='embedding_backward_descriptor':
            validate_domain=validate_embedding
        elif geometry==NORMALIZATION and value['kind']=='compiler_statistics_local':
            validate_domain=validate_norm
            if (value.get('qualification_layer')!='SDK_COMPILER_OWNERSHIP_REPAIR_ONLY'
                    or value.get('Native_full_model_acceptance')is not False
                    or value.get('new_FP32_composed_cold_acceptance')is not False
                    or value.get('Native_mathematical_owner_gate_is_separate')is not True):
                raise ValueError('Compiler ownership repair cannot imply Native model/installed-composed acceptance')
        else:raise ValueError("Unknown parameterized repair geometry domain")
        proof = domain.get("structural_physical_proof", {})
        proof_path = (root/proof.get("path", "")).resolve(strict=True)
        if (not proof_path.is_relative_to(root) or not proof_path.is_file()
                or _sha(proof_path) != proof.get("sha256")):
            raise ValueError("Parameterized SDK repair proof changed or escaped package")
        structural = validate_domain(json.loads(proof_path.read_text()))
        referenced=([structural['wide_evidence']]if geometry==EMBEDDING else structural['source_component_evidence'])
        for item in referenced:
            checked=(root/item.get('path','')).resolve(strict=True)
            if (not checked.is_relative_to(root)or not checked.is_file()or _sha(checked)!=item.get('sha256')):
                raise ValueError('Parameterized repair physical/source component evidence changed')
    if not value.get("domains"):
        raise ValueError("SDK repair authority must state a bounded semantic domain")
    return dict(value, qualification_authority_sha256=expected,automatic_activation_pending=pending_installed)


def _matches(requirement, domain):
    if domain.get("geometry_contract") is not None:
        from .native_embedding_repair_domain import CONTRACT as EMBEDDING,matches as embedding_matches
        from .native_norm_repair_domain import CONTRACT as NORMALIZATION,matches as norm_matches
        if domain['geometry_contract']==EMBEDDING:return embedding_matches(requirement,domain)
        if domain['geometry_contract']==NORMALIZATION:return norm_matches(requirement,domain)
        return False
    return (requirement["semantic"] == domain.get("semantic")
        and requirement["source_dtype"] == domain.get("source_dtype")
        and requirement["shape"] in domain.get("shapes",[])
        and requirement["semantics"] == domain.get("semantics")
        and (requirement["kind"] != "compiler_statistics_local"
             or requirement["affine_dtypes"] == domain.get("affine_dtypes")))


def _select(requirements_, *, package_root, authorities):
    """Internal pure selector; tests may inject SYNTHETIC metadata authorities."""
    authorities = tuple(_read_authority(item,package_root=package_root)for item in authorities)
    selected, pending = [], []
    for requirement in requirements_:
        matches = [authority for authority in authorities
            if authority["kind"] == requirement["kind"]
            and any(_matches(requirement,domain)for domain in authority["domains"])]
        if len(matches) > 1:
            raise ValueError("Multiple qualification authorities cover one actual repair semantic")
        if not matches:
            pending.append(dict(requirement, reason="NO_SOURCE_PINNED_FINAL_QUALIFICATION_FOR_ACTUAL_DOMAIN"))
        elif matches[0]['automatic_activation_pending']:
            pending.append(dict(requirement,reason="REAL_REPAIRED_NUMERICAL_SCOPE_COLD_INSTALLED_GATE_PENDING",
                qualification_authority_sha256=matches[0]['qualification_authority_sha256']))
        else:
            authority = matches[0]
            selected.append(dict(requirement, repair_dso_sha256=authority["repair_dso_sha256"],
                SDK_SHA256=authority["SDK_SHA256"], qualification_authority_sha256=authority["qualification_authority_sha256"]))
            if authority.get('experimental_qualification_only'):
                selected[-1]['experimental_qualification_only'] = True
    return dict(schema="SOURCE_SEMANTIC_SDK_REPAIR_SELECTION_V1",selected=selected,pending=pending,
        registry_presence_used_as_qualification=False,load_or_numerical_owner_changed=False)


def select_qualified_repairs(report, *, norm_owner_reports=(), package_root=None):
    from .native_embedding_rebuild_candidate import active_authorities
    wanted = requirements(report,norm_owner_reports=norm_owner_reports)
    return _select(wanted,package_root=package_root or Path(__file__).resolve().parents[1],
        authorities=active_authorities(_ACCEPTED_AUTHORITIES))
