"""Cold preparation for the existing generic Native execution engine.

Capture and lowering happen once, under the ordinary ownership protocol.
Fresh user training starts from the original initialized state after the
discarded preparation updates. This is not another numerical backend.
"""
from __future__ import annotations

from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
import uuid

from tt_finetune.runtime.native_input_tape import digest


def pin(path):
    return dict(path=str(path), sha256=digest(path))


def _qualify_counter_for_current_source(plan,metadata,*,runtime,args,profile,lease):
    from tt_finetune.runtime.native_counter_qualification import qualify_source_counter
    return qualify_source_counter(plan,metadata,runtime=runtime,args=args,profile=profile,lease=lease)


def source_identity():
    from tt_finetune._distribution_policy import EXCLUDED_PRECISION_PATHS
    package = Path(__import__("tt_finetune").__file__).resolve().parent.parent
    files = [path
            for name in ("tt_finetune", "blackhole_training", "blacksmith")
            for path in (package / name).rglob("*.py") if "_runtime" not in path.parts]
    # Numerical C++/header bytes are compiler inputs too. Python wrappers
    # alone cannot invalidate a binding after an in-place kernel edit.
    files += [path for path in (package/'tt_finetune/kernels').rglob('*')
              if path.is_file() and path.suffix in {'.cpp','.c','.h','.hpp','.ttm','.mlir'}]
    for name in ("native_compiler", "ttml", "native_rng"):
        files += [path for path in (package / "tt_finetune/_resources" / name).rglob("*")
                  if path.is_file() and "__pycache__" not in path.parts]
    # These exact four preserved experimental modules are not distributed.
    # Shared internal FP32 helpers, compiler sources/headers and policy itself
    # remain numerical inputs; no precision substring or wildcard exemption.
    result={"package:" + str(path.relative_to(package)): digest(path) for path in files
            if path.relative_to(package).as_posix() not in EXCLUDED_PRECISION_PATHS}
    canonical_root = Path(__file__).resolve().parent
    result.update({"native_engine:" + str(path.relative_to(canonical_root)): digest(path)
                   for path in canonical_root.rglob("*")
                   if path.is_file() and "__pycache__" not in path.parts})
    from tt_finetune.runtime.native_sdk_owner_dependencies import sdk_python_dependency_seals
    result.update(sdk_python_dependency_seals())
    return result



def source_fingerprint(files=None):
    """Identical package bytes retain checkpoint identity after relocation."""
    import hashlib
    files=source_identity() if files is None else files
    from tt_finetune.runtime.native_sdk_owner_dependencies import PREFIX,REVIEWED_PYTHON_PATHS
    sdk_names={PREFIX+name for name in REVIEWED_PYTHON_PATHS}
    if any(not key.startswith(("package:", "native_engine:"))and key not in sdk_names for key in files):
        raise ValueError("Portable source identity requires package-relative or qualified SDK file names")
    document=dict(schema="PORTABLE_PACKAGE_SOURCE_SHA256_V1",files=files)
    return hashlib.sha256(json.dumps(document,sort_keys=True,separators=(",", ":")).encode()).hexdigest()

def input_closure(program, *, _preparation_ancestor=False):
    from .original_optimizer_loader import original_scope

    resources = program.get("original_optimizer_resources")
    with original_scope(resources):
        result = _input_closure(program, _preparation_ancestor=_preparation_ancestor)
    if resources is not None:
        result[resources["path"]] = resources["sha256"]
    return result


def _input_closure(program, *, _preparation_ancestor=False):
    """Only actual runtime dependencies; historical receipt paths are provenance."""
    from tt_finetune.runtime.native_literal_constants import literal_input_closure
    from .final_domain_preparation import PROOF as FINAL_DOMAIN, prelaunch_dependencies as final_domain_inputs
    from .interface_owner_retirement import EARLY_RETIREMENT, EARLY_STOCK, prelaunch_dependencies
    from .original_bounded_state_transfer import (
        POLICY as BOUNDED_PHI, SELECTION as BOUNDED_PHI_SELECTION,
        bind_invocation as bind_bounded_phi, verify_prepared_policy,
    )
    from .original_large_upload_lifetimes import PROOF_KEY as LARGE_UPLOAD_PROOF
    from .original_frozen_lookup import PROOF as FROZEN_LOOKUP_PROOF
    from .original_literal_pool import PROOF as LITERAL_POOL
    from .original_backward_mask_cache import BOUNDED_PROOF, proof_dependencies as bounded_reader_dependencies
    from .original_batched_publication import PROOF as PUBLICATION, proof_dependencies as publication_dependencies
    from .bf16_loss_layout import PROOF as LOSS_LAYOUT, proof_dependencies as loss_layout_dependencies
    from .bf16_shared_slice_layout import PROOF as SHARED_SLICE, proof_dependencies as shared_slice_dependencies
    from .original_ordinal_dataflow import DIRECT_PROOF as ORDINAL_PROOF, verify_direct as verify_ordinal
    from .attention_output_applicability import DIRECT_PROOF as TILES_PROOF, verify_schedule

    from .direct_static_tile import PROOF as STATIC_TILE_PROOF, verify as verify_tile
    from .original_rms_row_replicas import PROOF as RMS_PROOF, verify as verify_RMS

    result = literal_input_closure(program)
    numerical_parent = verify_RMS(program, dependencies=result) if RMS_PROOF in program else program
    if STATIC_TILE_PROOF in numerical_parent:
        numerical_parent = verify_tile(numerical_parent, dependencies=result)
    from .source_prefix_initialization import (
        EPOCH_CAPACITY_PREFIX_PROOF, FROZEN_PREFIX_PROOF, GENERATED_STARTUP,
        epoch_capacity_prefix_dependencies, verify_epoch_capacity_prefix, verify_ordinary_generated_startup,
    )

    if GENERATED_STARTUP in numerical_parent:
        # Later epoch prefixes replace some generated startup uploads. Replay
        # their existing inverse before checking the original owner census.
        if EPOCH_CAPACITY_PREFIX_PROOF in numerical_parent:
            numerical_parent = verify_epoch_capacity_prefix(numerical_parent)
        numerical_parent = verify_ordinary_generated_startup(numerical_parent, dependencies=result)
    if ORDINAL_PROOF in numerical_parent:
        verify_ordinal(numerical_parent, dependencies=result)
    if TILES_PROOF in numerical_parent:
        verify_schedule(numerical_parent, numerical_parent[TILES_PROOF], dependencies=result)
    if LOSS_LAYOUT in program:
        result.update(loss_layout_dependencies(program))
    if SHARED_SLICE in program:
        result.update(shared_slice_dependencies(program))
    if PUBLICATION in program:
        result.update(publication_dependencies(program))
    if BOUNDED_PROOF in program:
        result.update(bounded_reader_dependencies(program))
    if FINAL_DOMAIN in program:
        for item in final_domain_inputs(program):
            if pin(item["path"]) != item:
                raise ValueError("Original final-domain preparation dependency changed")
            result[item["path"]] = item["sha256"]
    if BOUNDED_PHI in program:
        result.update(verify_prepared_policy(program))
    elif BOUNDED_PHI_SELECTION in program:
        result.update(verify_prepared_policy(bind_bounded_phi(program)))
    if FROZEN_LOOKUP_PROOF in program:
        item = program[FROZEN_LOOKUP_PROOF]
        if pin(item["path"]) != item:
            raise ValueError("Original frozen lookup selection dependency changed")
        selector = json.loads(Path(item["path"]).read_text())["selector"]
        if pin(selector["path"]) != selector:
            raise ValueError("Original frozen lookup selector changed")
        result.update({entry["path"]: entry["sha256"] for entry in (item, selector)})
    if LARGE_UPLOAD_PROOF in program:
        item = program[LARGE_UPLOAD_PROOF]
        if pin(item["path"]) != item:
            raise ValueError("Original large-upload lifetime dependency changed")
        result[item["path"]] = item["sha256"]
    if EARLY_STOCK in program:
        item = program[EARLY_STOCK]
        if pin(item["path"]) != item:
            raise ValueError("Original pre-link stock preparation dependency changed")
        result[item["path"]] = item["sha256"]
    if "original_prelaunch_state_transfer" in program:
        item = program["original_prelaunch_state_transfer"]["authority"]
        if pin(item["path"]) != item:
            raise ValueError("Original retained state-transfer authority changed")
        result[item["path"]] = item["sha256"]
    if "original_prelaunch_physical_small_L1_frontier" in program:
        from .private_l1_preparation import original_guarded_frontier_dependencies

        for item in original_guarded_frontier_dependencies(program):
            if pin(item["path"]) != item:
                raise ValueError("Original Small-L1 frontier dependency changed")
            result[item["path"]] = item["sha256"]
    if "original_direct_dense_prefix" in program:
        item = program["original_direct_dense_prefix"]
        if pin(item["path"]) != item:
            raise ValueError("Original dense prefix selection changed")
        proof = json.loads(Path(item["path"]).read_text())
        builds = [build[key] for build in proof.get("builds", ()) for key in ("image", "metadata")]
        replay = proof.get("original_dense_replay_memory")
        replay_dependencies = () if replay is None else (replay,)
        streamed_dependencies = proof.get("streamed", {}).get("dependencies", ())
        for dependency in (item, proof["observation"], *proof["source"], *builds,
                           *replay_dependencies, *streamed_dependencies):
            if pin(dependency["path"]) != dependency:
                raise ValueError("Original dense prefix dependency changed")
            result[dependency["path"]] = dependency["sha256"]
    if "original_prelaunch_source_prefix" in program:
        item = program["original_prelaunch_source_prefix"]
        if pin(item["path"]) != item:
            raise ValueError("Original prelaunch source prefix proof changed")
        result[item["path"]] = item["sha256"]
    if FROZEN_PREFIX_PROOF in program:
        item = program[FROZEN_PREFIX_PROOF]
        if pin(item["path"]) != item:
            raise ValueError("Original frozen prefix proof changed")
        authority = json.loads(Path(item["path"]).read_text())["authority"]
        if pin(authority["path"]) != authority:
            raise ValueError("Original frozen prefix authority changed")
        result.update({dependency["path"]: dependency["sha256"] for dependency in (item, authority)})
    if EPOCH_CAPACITY_PREFIX_PROOF in program:
        _, dependencies = epoch_capacity_prefix_dependencies(program)
        result.update({item["path"]: item["sha256"] for item in dependencies})
    from .preparation_lifetimes import (
        DIRECT_FROZEN_RECORDED_OWNERS, FROZEN_RECORDED_OWNERS, PAGED_RECORDED_OWNERS,
    )
    owner_proof = program.get(PAGED_RECORDED_OWNERS, program.get(
        FROZEN_RECORDED_OWNERS, program.get(DIRECT_FROZEN_RECORDED_OWNERS)))
    if owner_proof is not None:
        item = owner_proof
        if pin(item["path"]) != item:
            raise ValueError("Original recorded owner proof changed")
        proof = json.loads(Path(item["path"]).read_text())
        dependencies = [item, proof["source_phase_plan"], *proof["sources"]]
        if "frozen_source_result" in proof:
            dependencies.append(proof["frozen_source_result"])
        dependencies.extend(proof.get("direct_contracts", ()))
        for dependency in dependencies:
            if pin(dependency["path"]) != dependency:
                raise ValueError("Original recorded owner preparation dependency changed")
            result[dependency["path"]] = dependency["sha256"]
    if LITERAL_POOL in program:
        for name in ("writer", "original", "source"):
            item = program[LITERAL_POOL][name]
            result[item["path"]] = item["sha256"]
    startup = program.get('HOST_literal_storage_recipe', {}).get('exact_current_source_proof')
    if startup is not None:
        if pin(startup['path']) != startup:
            raise ValueError('Original startup literal storage proof changed')
        verifier = json.loads(Path(startup['path']).read_text())['original_proof']
        if pin(verifier['path']) != verifier:
            raise ValueError('Original startup literal verifier changed')
        result.update({item['path']: item['sha256'] for item in (startup, verifier)})
    if any(key in program for key in ('original_head_loss_owned_region', 'original_head_loss_owned_regions')):
        from .original_head_loss_owner import recipes_for_program

        for binding, _ in recipes_for_program(program):
            item = binding['recipe']
            result[item['path']] = item['sha256']
    for key in (EARLY_RETIREMENT, "original_prelaunch_resource_retirement"):
        if key not in program:
            continue
        for item in prelaunch_dependencies(program, key=key):
            if pin(item["path"]) != item:
                raise ValueError("Original prelaunch retirement dependency changed")
            result[item["path"]] = item["sha256"]
    if 'original_update_workspace_proof' in program:
        from .update_workspace import original_update_workspace_lineage
        _, dependencies = original_update_workspace_lineage(program)
        for item in dependencies:
            if digest(item['path']) != item['sha256']:
                raise ValueError('Original optimizer workspace input artifact changed')
            result[item['path']] = item['sha256']
    for receipt in program.get('original_finite_reset_owner_retirement', ()):
        source = receipt['source']
        if digest(source['path']) != source['sha256']:
            raise ValueError('Original finite reset retirement planner changed')
        result[source['path']] = source['sha256']
    if 'original_epoch_disjoint_reset_policy_proof' in program:
        item = program['original_epoch_disjoint_reset_policy_proof']
        if digest(item['path']) != item['sha256']:
            raise ValueError('Original epoch-reuse policy dependency changed')
        proof = json.loads(Path(item['path']).read_text())
        for pinned in (item, proof['planner'], proof.get('historical_authority')):
            if pinned is None:
                continue
            if digest(pinned['path']) != pinned['sha256']:
                raise ValueError('Original epoch-reuse policy dependency changed')
            result[pinned['path']] = pinned['sha256']
    if {'original_static_upload_prefix_proof', 'original_static_tile_transport_proof'} & program.keys():
        from .preparation_lifetimes import (
            original_static_tile_ancestors, original_static_tile_proof_dependencies,
        )
        _, _, pinned = original_static_tile_proof_dependencies(program)
        for change, rewriter, schema in original_static_tile_ancestors(program).values():
            pinned.extend([change['original']['image'], change['original']['metadata'], rewriter, schema])
        for item in pinned:
            if digest(item['path']) != item['sha256']:
                raise ValueError('Static Tile32 input artifact changed')
            result[item['path']] = item['sha256']
    composition=program.get('original_optimization_composition')
    if composition is not None:
        if digest(composition['path'])!=composition['sha256']:
            raise ValueError('Original optimization composition changed')
        result[composition['path']]=composition['sha256']
        selection=json.loads(Path(composition['path']).read_text())
        if 'original_packed_window_transport' in program and ORDINAL_PROOF not in program:
            receipt, = [row['result'] for row in selection['selections']
                         if row['pass_name']=='original_packed_window_before_layout']
            result[receipt['path']]=receipt['sha256']
        for name in ('input','output'):
            item=selection[name]
            if digest(item['path'])!=item['sha256']:
                raise ValueError('Original optimization binding changed')
            result[item['path']]=item['sha256']
            parent=json.loads(Path(item['path']).read_text())['program']
            if digest(parent['path'])!=parent['sha256']:
                raise ValueError('Original optimization program changed')
            result[parent['path']]=parent['sha256']
            if name=='input':
                before=json.loads(Path(parent['path']).read_text())
                if 'original_optimization_composition'in before:
                    raise ValueError('Cyclic original optimization inputs')
                result.update(input_closure(before,_preparation_ancestor=True))
        for item in selection['implementation_sources']:
            if digest(item['path'])!=item['sha256']:
                raise ValueError('Original optimization source changed')
            result[item['path']]=item['sha256']
    from .normalization import (
        DIRECT_PRIVATE_PREFIX, POSTLINK_PRIVATE_PREFIX, verify_direct_private_prefix,
        verify_postlink_private_prefix,
    )
    from .original_direct_paged import BINDING as PAGED_BINDING, verified_recording
    if PAGED_BINDING in program:
        verified_recording(program, require_literal_link=False)
        paged_binding = program[PAGED_BINDING]
        paged = json.loads(Path(paged_binding["path"]).read_text())
        for item in (paged_binding, paged["original_catalog"], paged["schema"], paged["decoder"], paged["normalization"],
                     *paged["normalized_variants"]):
            result[item["path"]] = item["sha256"]
    if DIRECT_PRIVATE_PREFIX in program:
        if POSTLINK_PRIVATE_PREFIX in program:
            _, dependencies = verify_postlink_private_prefix(numerical_parent)
        elif _preparation_ancestor:
            dependencies = verify_direct_private_prefix(program)
        else:
            normalized = json.loads(Path(selection['input']['path']).read_text())['program']
            dependencies = verify_direct_private_prefix(
                json.loads(Path(normalized['path']).read_text()), linked=numerical_parent)
        result.update((item['path'], item['sha256']) for item in dependencies)
    for row in program["modules"]:
        for key in ("image", "metadata"):
            item = row[key]
            result[item["path"]] = item["sha256"]
    for row in program.get("experimental_device_prefix_initializers", {}).get("modules", ()):
        for key in ("image", "metadata"):
            item = row[key]
            if digest(item["path"]) != item["sha256"]:
                raise ValueError("Original compact initializer image or metadata changed")
            result[item["path"]] = item["sha256"]
    for variant in program.get('qualified_kernel_variants',[]):
        for name in('source_image','source_metadata','selected_image','selected_metadata','resource_manifest'):
            item=variant.get(name)
            if item is not None:result[item['path']]=item['sha256']
    if 'source_sdk_descriptor_repair' in program:
        from tt_finetune.runtime.native_sdk_descriptor_repair import closure
        result.update(closure(program['source_sdk_descriptor_repair']))
    if 'source_qualified_sdk_repairs'in program:
        from tt_finetune.runtime.native_qualified_sdk_repairs import files
        result.update(files(program['source_qualified_sdk_repairs']))
    scalar = program["scalar_module"]
    owner = program.get("experimental_owned_forward")
    if owner is None:
        if (not _preparation_ancestor or "direct_physical_boundaries" not in program
                or "device_schedule" in program):
            raise ValueError("Native plan lacks its bound forward ownership")
    else:
        phase = owner["phase_plan"]
        result[phase["path"]] = phase["sha256"]
    for item in (program["CPU_initializer_source"],
                 scalar["qualified_component"], scalar["definition"]["reusable_variant"]["binary"],
                 scalar["definition"]["reusable_variant"]["metadata"]):
        result[item["path"]] = item["sha256"]
    if 'source_evolving_module_input'in program:
        from tt_finetune.runtime.native_module_inputs import validate_document
        item=program['source_evolving_module_input']['binding']
        if digest(item['path'])!=item['sha256']:raise ValueError('Actual source module input binding changed')
        validate_document(json.loads(Path(item['path']).read_text()))
        result[item['path']]=item['sha256']
        if 'experimental_device_frozen_lookup'in program:
            raise ValueError('Evolving module input cannot also bind a frozen lookup')
    else:
        item=program['experimental_device_frozen_lookup']['binding']
        result[item['path']]=item['sha256']
        lookup=json.loads(Path(item['path']).read_text())
        result[lookup['matrix_storage']['path']]=lookup['matrix_storage']['sha256']
    if 'source_first_gradient_observation'in program:
        item=program['source_first_gradient_observation']['source_observation']
        if digest(item['path'])!=item['sha256']:raise ValueError('First gradient source observation changed')
        result[item['path']]=item['sha256']
    if 'source_device_input_prelude'in program:
        item=program['source_device_input_prelude']['source_producer'];result[item['path']]=item['sha256']
        for row in program['source_device_input_prelude'].get('bodies',{}).values():
            item=row.get('position_producer')
            if item is not None:result[item['path']]=item['sha256']
    if 'experimental_adaptive_L1_workspace' in program:
        item=program['experimental_adaptive_L1_workspace']['source_resource_report']
        result[item['path']]=item['sha256']
    from .source_prefix_initialization import DIRECT_PAGED_PREFIX_PROOF, verify_direct_paged_prefix

    if DIRECT_PAGED_PREFIX_PROOF in program:
        result.update((item["path"], item["sha256"]) for item in verify_direct_paged_prefix(program))
    from .original_paged_layout_reuse import PROOF as PAGED_LAYOUT_REUSE, proof_dependencies

    if PAGED_LAYOUT_REUSE in program:
        result.update((item["path"], item["sha256"]) for item in proof_dependencies(program))
    if not _preparation_ancestor and 'direct_placement_scope' in program:
        from .preparation_lifetimes import PAGED_RECORDED_OWNERS, verify_original_recorded_observer_ownership
        from .preparation_lifetimes import decode_direct_lifetimes

        if PAGED_RECORDED_OWNERS in program:
            identity = program[PAGED_RECORDED_OWNERS]
            if pin(identity["path"]) != identity:
                raise ValueError("Original Direct paged observer proof changed")
            proof = json.loads(Path(identity["path"]).read_text())
            before = dict(program, owner_completion_retirement={"points": []})
            verify_original_recorded_observer_ownership(decode_direct_lifetimes(program), before)
            for item in (identity, *proof["sources"], proof["source_phase_plan"]):
                result[item["path"]] = item["sha256"]
    if not _preparation_ancestor and program.get('source_HOST_creation_lowering', {}).get('original_paged_recorded_Full'):
        from .private_l1_preparation import paged_workspace_dependencies
        for item in paged_workspace_dependencies(program):
            result[item['path']] = item['sha256']
    if 'optimizer_data_inputs'in program:
        item=program['optimizer_data_inputs'];result[item['path']]=item['sha256']
    if 'original_splitmix_inputs' in program:
        from tt_finetune.runtime.native_splitmix_inputs import DIRECT_CONTRACT, verify_direct_program

        binding = program['original_splitmix_inputs']
        if binding['contract'] == DIRECT_CONTRACT:
            verify_direct_program(program)
        else:
            item=binding['source_result']
            result[item['path']]=item['sha256']
    if 'original_dependency_pressure_proof' in program:
        item = program['original_dependency_pressure_proof']
        if pin(item['path']) != item:
            raise ValueError('Original dependency-pressure proof changed')
        proof = json.loads(Path(item['path']).read_text())
        for evidence in (item, proof['source'], proof['historical_authority']):
            if pin(evidence['path']) != evidence:
                raise ValueError('Original dependency-pressure evidence changed')
            result[evidence['path']] = evidence['sha256']
    if 'original_layered_owner_retirement' in program:
        item=program['original_layered_owner_retirement']
        result[item['path']]=item['sha256']
        authority=json.loads(Path(item['path']).read_text())['original']
        result.update({row['path']:row['sha256'] for row in authority.values()})
    if 'ordinal_inputs'in program:
        item=program['ordinal_inputs'];result[item['path']]=item['sha256']
        producer=program.get('experimental_device_original_ordinal_rng')
        if producer is None:
            if not _preparation_ancestor:
                raise ValueError('Final Native program lacks its qualified ordinal device producer')
            # An optimization's input is provenance, never an executable final
            # program. Its final-layout producer is collected by the outer call.
        else:
            for item in (producer['kernel'],producer['state_page_kernel'],producer['source_port_layout_proof'],
                         *producer['component_authorities']):
                result[item['path']]=item['sha256']
            for item in producer.get('source_replay_documents',()):
                if digest(item['path'])!=item['sha256']:
                    raise ValueError('Original ordinal replay source dependency changed')
                result[item['path']]=item['sha256']
    if 'experimental_position_inputs' in program:
        item=program['experimental_position_inputs'];result[item['path']]=item['sha256']
        owner=json.loads(Path(item['path']).read_text())
        for binding in owner['bindings']:
            item=binding['matrix'];result[item['path']]=item['sha256']
    if 'terminal_evaluation'in program:
        from .direct_evaluation import TERMINAL_CONTRACT, verify_terminal_evaluation

        if program['terminal_evaluation']['contract'] == TERMINAL_CONTRACT:
            item = verify_terminal_evaluation(program)
            result[item['path']] = item['sha256']
        for frame in program['terminal_evaluation']['frames']:
            item=frame.get('input_tape')
            if item is not None:result[item['path']]=item['sha256']
    if 'evaluation_schedule'in program:
        for event in program['evaluation_schedule']['events']:
            for frame in event['frames']:
                item=frame.get('input_tape')
                if item is not None:result[item['path']]=item['sha256']
    if 'source_optimizer_state_contract'in program:
        item=program['source_optimizer_state_contract']['source_layout'];result[item['path']]=item['sha256']
    if 'source_compiler_statistics_ownership'in program:
        item=program['source_compiler_statistics_ownership'];result[item['path']]=item['sha256']
        if digest(item['path'])!=item['sha256']:
            raise ValueError('Source compiler statistics provenance changed')
        from tt_finetune.runtime.dense_compiler_statistics_bootstrap import source_compiler_statistics_files
        authority=json.loads(Path(item['path']).read_text())['request']
        result.update(source_compiler_statistics_files(authority))
    if 'source_frozen_parameters'in program:
        item=program['source_frozen_parameters'];result[item['path']]=item['sha256']
    return result


from .assembly import AdditionalSourceObservations, lower_capture


def prepare_compiler_runtime(args, *, capture=True, portable=False):
    """Build or open the original shared compiler tools and runtime."""
    from tt_finetune.runtime.native_compiler_tools import prepare_tools
    from tt_finetune.runtime.native_prebuilt import load_packaged_components
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    from tt_finetune.runtime.native_runtime_build import prepare_runtime
    from tt_finetune.runtime.native_runtime_build_recipe import identity, normalized_recipe
    from .memory_policy import runtime_capabilities

    native = NativeRuntimeSource.packaged()
    source = native.verify()
    manifest_sha = source["manifest_sha256"]
    packaged = load_packaged_components(native, source) if not capture and not portable else None
    if packaged is None:
        tools = prepare_tools(args, capture=capture, portable=portable)
        compiler_name = shutil.which("g++")
        if compiler_name is None:
            raise RuntimeError("Native development HOST build requires g++")
        compiler = Path(compiler_name).resolve(strict=True)
        spec = dict(source_manifest_sha256=manifest_sha,
                    compiler=dict(path=str(compiler), sha256=digest(compiler)))
        spec["reviewed_build_recipe_sha256"] = identity(normalized_recipe(native, spec["compiler"], manifest_sha))
        runtime, build = prepare_runtime(spec, args, portable=portable)
    else:
        tools, spec, runtime, build = packaged
    if digest(runtime["path"]) != runtime["sha256"]:
        raise ValueError("Native runtime changed before input capability selection")
    contract = dict(schema="VERIFIED_NATIVE_INPUT_WINDOW_CAPABILITY_V1", source_manifest_sha256=manifest_sha,
        runtime=runtime, runtime_capabilities=runtime_capabilities(native.manifest(), manifest_sha),
        candidate_admitted=True, production_default_changed=False)
    return tools, native, spec, runtime, build, contract


def compile_binding(model, args, data_config, *, prepared_data, tokenizer, measured_clip_frontier=None,
                    source_steps=None):
    from .deferred_phi_reservation import RETAINED_STATE_TRANSFER
    from .optimization_continuity import verify_retirement_failure_template
    from .source_mcast_retry import CONTROL_KEY
    from tt_finetune.native_public import NativePublicBinding, request_contract
    from .training import binding_directory
    from tt_finetune.runtime.native_launch import cache_root, launch_profile, candidate_allowed, card_lease, worker_environment, supervise, launch_training
    from tt_finetune.runtime.native_source_capture import capture_source
    from tt_finetune.runtime.native_prepared_data import native_geometry_envelope
    from tt_finetune.runtime.native_adapter_geometry import adapter_rank

    profile = launch_profile(args)
    if profile is None:
        raise RuntimeError("Cold Native compilation requires its reviewed runtime installation")
    root = cache_root(args) / "native"
    destination = binding_directory(model, args, data_config, root=root, profile=profile)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "binding.json"
    with (destination / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            return target
        from tt_finetune.runtime.native_persistent import retire_idle_native_services
        retire_idle_native_services(profile)
        started = time.monotonic()
        frozen_request=json.loads(json.dumps(request_contract(model,args,data_config),default=str))
        work = root / "compilations" / uuid.uuid4().hex
        work.mkdir(parents=True)
        sources = source_identity()
        (work / "SOURCE.json").write_text(json.dumps(sources, indent=2) + "\n")
        tools, native, spec, runtime, build, runtime_contract = prepare_compiler_runtime(args)
        from .memory_policy import (
            IncompatibleCompiledMemoryScope, checked_staged_command_scope,
            select_staged_command_pressure, staged_command_scope_cache,
        )
        print(f"tt-finetune | preparing Native program for {model.name_or_path} (first use)", flush=True)
        try:
            with card_lease(profile) as lease:
                lane, descriptors, paths = lease
                allocator_preflight = None
                allocator_seconds = 0.0

                def acquire_allocator_observation():
                    nonlocal allocator_preflight, allocator_seconds
                    if allocator_preflight is None:
                        from .probe import observe_for_fit

                        before_probe = time.monotonic()
                        allocator_preflight = observe_for_fit(profile=profile, lane=lane,
                            descriptors=descriptors, paths=paths, runtime=runtime,
                            directory=work / "original-allocator-preflight")
                        allocator_seconds += time.monotonic() - before_probe
                    return allocator_preflight

                staged_command_cache = (staged_command_scope_cache(destination, args=args,
                    data_plan=prepared_data.fingerprint, lane=lane, runtime=runtime)
                    if not frozen_request["data"].get("native_resume_identity") else None)
                if staged_command_cache is not None:
                    cache_file, cache_scope = staged_command_cache
                    if cache_file.is_file():
                        try:
                            saved = checked_staged_command_scope(json.loads(cache_file.read_text()), cache_scope)
                        except (OSError, KeyError, TypeError, ValueError):
                            saved = None
                        if saved is not None:
                            program, scope = saved
                            observation = acquire_allocator_observation()
                            select_staged_command_pressure(program, scope=scope, runtime=runtime,
                                runtime_contract=runtime_contract, observation=observation, directory=work)
                            del program, saved
                while True:
                    previous_probe_seconds = allocator_seconds
                    phase_started = time.monotonic()
                    capture = capture_source(model, args, data_config, prepared_data, tokenizer,
                        job=work / "capture", tools=tools, runtime=runtime, lane=lane,
                        descriptors=descriptors, paths=paths, profile=profile, source_steps=source_steps,
                        observe_allocator=acquire_allocator_observation,
                        measured_clip_frontier=measured_clip_frontier,
                        **(dict(prepared_evaluation=data_config._native_evaluation_plan)
                           if getattr(data_config,'_native_evaluation_plan',None)is not None else{}),
                        **(dict(evaluation_events=True)if getattr(data_config,'_native_evaluation_events',False)else{}))
                    phases = dict(source_seconds=(time.monotonic() - phase_started
                                                  - (allocator_seconds - previous_probe_seconds)),
                                  pre_source_allocator_seconds=allocator_seconds,
                                  source_reused=(work / "capture/SOURCE_REUSE.json").is_file())
                    phase_started = time.monotonic()
                    observed = json.loads(Path(capture["lineage"]["path"]).read_text())
                    images = [pin(work / "capture/binaries" / row["filename"])
                              for row in observed["immutable_binaries"]]
                    del observed
                    metadata_job = work / "metadata-worker"
                    metadata_job.mkdir()
                    metadata_request = metadata_job / "request.json"
                    metadata_request.write_text(json.dumps(dict(helper=tools["helpers"]["metadata"],
                        images=images, output=str(work / "metadata")), indent=2) + "\n")
                    dummy = SimpleNamespace(manifest=dict(runtime=runtime, status="INTEGRATION_CANDIDATE"))
                    environment = worker_environment(dummy, lane, profile, job=metadata_job)
                    environment.pop("LD_PRELOAD", None)
                    environment.update(PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0", USE_TORCH_XLA="0")
                    if supervise([sys.executable, "-B", "-m", "tt_finetune.native_compiler_metadata", str(metadata_request)],
                        environment=environment, descriptors=descriptors, job=metadata_job, lane=lane, profile=profile):
                        raise RuntimeError("Native module metadata extraction failed; inspect " + str(metadata_job / "runtime.log"))
                    metadata = json.loads((work / "metadata/index.json").read_text())
                    phases['metadata_seconds'] = time.monotonic()-phase_started
                    source_request = json.loads((work / "capture/request.json").read_text())
                    source_result = json.loads(Path(capture["source_result"]["path"]).read_text())
                    numerical_cache = dict(cache=root / "numerical-preparation",
                        source_files=sources, compile_options=dict(
                            requested=source_request["native_compile_options"],
                            used=source_result.get("streamed_compile_policy", {}).get("options")))
                    phase_started = time.monotonic()
                    try:
                        template, plan = lower_capture(capture, model=model, args=args, tools=tools,
                            runtime=runtime, directory=work / "lowered", metadata=metadata,
                            geometry_envelope={key:value for key,value in native_geometry_envelope(
                                prepared_data,rank=adapter_rank(model)).items()if key!='R'},
                            logical_sequence_ceiling=prepared_data.max_seq_length,runtime_contract=runtime_contract,
                            numerical_cache=numerical_cache, allocator_preflight=allocator_preflight,
                            preparation_execution=dict(profile=profile,lane=lane,
                                descriptors=descriptors,paths=paths),
                            counter_qualifier=lambda current_plan,current_metadata: _qualify_counter_for_current_source(
                                current_plan,current_metadata,runtime=runtime,args=args,profile=profile,lease=lease))
                    except IncompatibleCompiledMemoryScope as planning_error:
                        phases["lowering_and_planning_seconds"] = time.monotonic() - phase_started
                        if (work / "lowered/ORIGINAL_PRELAUNCH_CAPACITY_CONFLICT.json").is_file():
                            planning_error.source_request = pin(work / "capture/request.json")
                        conflict = work / "lowered/ORIGINAL_COMMAND_SCOPE_CONFLICT.json"
                        if staged_command_cache is not None and conflict.is_file():
                            pending = cache_file.with_suffix(".pending")
                            pending.write_text(json.dumps(dict(identity=cache_scope, conflict=pin(conflict)),
                                                         indent=2) + "\n")
                            pending.replace(cache_file)
                        raise
                    except AdditionalSourceObservations as needed:
                        source_steps = needed.next_steps
                        retry = root / "compilations" / uuid.uuid4().hex
                        retry.mkdir()
                        (retry / "SOURCE.json").write_text((work / "SOURCE.json").read_text())
                        (work / "SOURCE_SCHEDULE_RETRY.json").write_text(json.dumps(dict(
                            exact_observed_proof=needed.proof,
                            steps_for_two_complete_cycles=needed.required_steps,
                            next_capture_steps=source_steps,
                            next_attempt=str(retry),
                            previous_capture_preserved=True), indent=2) + "\n")
                        print(f"tt-finetune | extending preparation to {source_steps} Source observations "
                              "for the detected update cycle", flush=True)
                        work = retry
                    else:
                        phases['lowering_and_planning_seconds'] = time.monotonic()-phase_started
                        phases['numerical_optimization'] = json.loads((
                            work / "lowered/original-optimizations/NUMERICAL_PREPARATION.json").read_text())
                        (work / "PREPARATION_PHASES.json").write_text(
                            json.dumps(phases, indent=2) + "\n")
                        break
                program = json.loads(template.read_text())
                manifest = dict(schema="tt-finetune-public-native-binding-v1", status="INTEGRATION_CANDIDATE",
                    request=frozen_request,
                    source_preparation_reuse_only=profile.get("source_reuse_only") is True,
                    runtime=runtime, runtime_build=spec, runtime_build_receipt=build,
                    execution_scope=program["device_schedule"]["mode"],
                    template=pin(template), state_layout=capture["state_layout"], source_files=sources,
                    inputs=input_closure(program), trace_replay_allowed=False,
                    resolved_model=capture["checkpoint"], initial_optimizer_step=capture.get("initial_optimizer_step",0),
                    resume_identity=capture.get("resume_identity"),
                    planned_optimizer_steps=capture.get('planned_optimizer_steps',args.max_steps or 5),
                    input_semantics=(dict(attention_mask='explicit',capabilities=[
                        'attention_mask_v1','compact_attention_context_v1','block_causal_segments_v1'])
                        if 'attention_context'in frames_roles(program) else dict(attention_mask="right_padding_causal")),
                    compilation_capture=capture, preparation_updates_are_user_progress=False)
                lifetime_review = template.parent / "PREPARATION_LIFETIMES.json"
                if lifetime_review.is_file():
                    item = pin(lifetime_review)
                    manifest["original_preparation_lifetime_proof"] = item
                    manifest["inputs"][item["path"]] = item["sha256"]
                memory_review = pin(template.parent / "MEMORY_EXECUTION_SELECTION.json")
                manifest["original_memory_execution_selection"] = memory_review
                manifest["inputs"][memory_review["path"]] = memory_review["sha256"]
                selection = json.loads(Path(memory_review["path"]).read_text())
                observation = selection["observed_pre_model"]
                if observation is not None:
                    if pin(observation["path"]) != observation:
                        raise ValueError("Original allocation observation changed after memory selection")
                    manifest["inputs"][observation["path"]] = observation["sha256"]
                staged_pressure = selection["exact_original_staged_pressure"]
                if staged_pressure is not None:
                    for key in ("observation", "legacy_template"):
                        item = staged_pressure[key]
                        if pin(item["path"]) != item:
                            raise ValueError("Original staged command-pressure evidence changed")
                        manifest["inputs"][item["path"]] = item["sha256"]
                source_reuse = work / "capture/SOURCE_REUSE.json"
                if source_reuse.is_file():
                    manifest["source_capture_reuse"] = pin(source_reuse)
                if capture.get('source_qualified_sdk_repairs')is not None:
                    manifest['source_qualified_sdk_repairs']=capture['source_qualified_sdk_repairs']
                if capture.get('frozen_storage_profile')is not None:
                    item=capture['frozen_storage_profile']
                    if digest(item['path'])!=item['sha256']:raise ValueError('Source BFP storage profile changed')
                    manifest['inputs'][item['path']]=item['sha256']
                encoding_receipt = work / "metadata/nonfinite-reports.json"
                if encoding_receipt.is_file():
                    raw_reports = [row["raw_report"] for row in json.loads(encoding_receipt.read_text())]
                    manifest["metadata_encoding_provenance"] = dict(
                        receipt=pin(encoding_receipt), raw_reports=raw_reports,
                        numerical_images_modified=False)
                    for item in (manifest["metadata_encoding_provenance"]["receipt"], *raw_reports):
                        if digest(item["path"]) != item["sha256"]:
                            raise ValueError("Native metadata encoding provenance changed")
                        manifest["inputs"][item["path"]] = item["sha256"]
                if 'bounded_input_transport'in program['device_schedule']:
                    manifest['bounded_input_transport']=program['device_schedule']['bounded_input_transport']
                if 'position_ids' in frames_roles(program):
                    manifest['input_semantics'].setdefault('capabilities',[]).append('dynamic_position_ids_v1')
                from tt_finetune.runtime.native_capture_tape import write_capture_tape
                probe=write_capture_tape(work/"capture/batches.pt",program,manifest["input_semantics"],directory=work/"probe-inputs")
                transport_plan = _source_loss_contract(plan)
                del plan
                def verify_candidate(draft, output):
                    with draft.open('x') as stream:
                        json.dump(manifest, stream, indent=2)
                        stream.write('\n')
                    binding = NativePublicBinding(draft, manifest, allow_candidate=True)
                    verification_args = replace(args, output_dir=str(output),
                        max_steps=manifest['planned_optimizer_steps'], save_optimizer_state=True)
                    backend = SimpleNamespace(model=model, args=verification_args)
                    return launch_training(backend, binding=binding, prepared_data=prepared_data,
                        tokenizer=tokenizer, resume=(capture.get('resume_identity') or {}).get('checkpoint', {}).get('path', False),
                        stop_after=None, inherited_lease=lease, preparation=True, prepared_tape=probe)

                def workspace_conflict(verification, receipt):
                    from .memory_policy import IncompatibleCompiledMemoryScope

                    receipt["source_request"] = pin(work / "capture/request.json")
                    with (verification / "ORIGINAL_EXECUTION_SCOPE_CONFLICT.json").open("x") as stream:
                        json.dump(receipt, stream, indent=2)
                        stream.write("\n")
                    return IncompatibleCompiledMemoryScope(
                        "The original workspace placement check declined this execution scope",
                        source_request=receipt["source_request"])

                from tt_finetune.errors import TTCompileError, TTOutOfMemoryError, TTRuntimeError
                verification = work / 'verification'
                draft = work / 'candidate-binding.json'
                retry_kind = None
                dense_parent = None
                interval_attempt = 0
                capacity_attempt = 0
                metadata_attempt = 0
                interval_failure_phases = set()
                dependency_retry_applied = False
                next_refinement = {
                    'dense': 'dense-refined',
                    'dense-refined': 'dense-refined-2',
                    'dense-refined-2': 'dense-refined-3',
                }
                while True:
                    attempt_started = time.monotonic()
                    # The separate worker independently verifies the same pinned
                    # plan. Keep only its identity during that verification.
                    source_control = program.get(CONTROL_KEY)
                    del program
                    try:
                        result = verify_candidate(draft, verification)
                        phases.setdefault("physical_attempts", []).append(dict(
                            directory=str(verification), seconds=time.monotonic()-attempt_started,
                            status="device_returned"))
                        break
                    except (TTCompileError, TTRuntimeError, TTOutOfMemoryError) as error:
                        phases.setdefault("physical_attempts", []).append(dict(
                            directory=str(verification), seconds=time.monotonic()-attempt_started,
                            status=type(error).__name__))
                        report = verification / 'execution/native_program_metrics.json'
                        words = report.with_name('NATIVE_STEP_WORDS.bin')
                        if not report.is_file() or not words.is_file() or words.stat().st_size:
                            raise
                        from .ownership import original_dense_retirement_retry, original_pressure_retirement_retry
                        failure = json.loads(report.read_text())
                        verify_retirement_failure_template(failure, manifest['template'])
                        program = _read_retirement_template(manifest['template'])
                        from .memory_policy import arena_capacity_receipt, original_workspace_handoff

                        worker_log = getattr(error, 'preparation_worker_log', None)
                        pre_command_decline = failure.get("status") == "PRE_EXECUTION_WORKSPACE_DECLINED"
                        capacity = arena_capacity_receipt(failure)
                        if capacity is not None:
                            (verification / 'MEMORY_CAPACITY.json').write_text(
                                json.dumps(capacity, indent=2) + "\n")
                        retry = None
                        metadata_retry = (retry_kind == 'warm-forward' or retry_kind is not None
                                          and retry_kind.startswith('metadata-allocation-'))
                        from .ownership import warm_forward_allocator_boundary, original_warm_forward_retirement_retry
                        if failure.get("status") == "PRE_EXECUTION_COMMAND_DECLINED":
                            if "original_paged_native_commands_v1" in runtime_contract["runtime_capabilities"]:
                                raise
                            admission = original_workspace_handoff(failure=failure, report=report, words=words,
                                worker_log=worker_log, template=manifest["template"], runtime=runtime, lane=lane)
                            if admission is None:
                                raise
                            phases["physical_attempts"][-1]["status"] = "pre_execution_command_declined"
                            raise workspace_conflict(verification, admission) from error
                        elif pre_command_decline:
                            admission = original_workspace_handoff(failure=failure, report=report, words=words,
                                worker_log=worker_log, template=manifest["template"], runtime=runtime, lane=lane)
                            if admission is None:
                                raise
                            phases["physical_attempts"][-1]["status"] = "pre_execution_workspace_declined"
                            if retry_kind is None:
                                from .source_prefix_initialization import original_source_prefix_retry

                                retry = original_source_prefix_retry(program, failure, work / 'original-source-prefix',
                                                                    workspace_handoff=admission)
                            if retry is None:
                                raise workspace_conflict(verification, admission) from error
                            retry_kind = 'source-prefix'
                        elif capacity is not None and capacity.get("memory_domain") == "L1":
                            from .memory_policy import original_routed_l1_retirement, original_routed_l1_retry

                            retry = original_routed_l1_retry(program, capacity, attempt=retry_kind, words=words)
                            if retry is not None:
                                retry_kind = 'routed-l1'
                            elif retry_kind in ('routed-l1', 'routed-l1-dense'):
                                retry = original_routed_l1_retirement(program, failure, capacity)
                                if retry is not None:
                                    if retry_kind == 'routed-l1':
                                        dense_parent = manifest['template']
                                        retry_kind = 'routed-l1-dense'
                                    else:
                                        retry_kind = 'routed-l1-dense-refined'
                            if retry is None:
                                raise
                        elif isinstance(error, TTRuntimeError) and failure.get('error') == 'private L1 root conflicts with known whole-program CB frontier':
                            from .zero_request_l1_retry import original_zero_request_l1_retry
                            retry = original_zero_request_l1_retry(program, failure, worker_log, work/'original-small-l1')
                            if retry is not None:
                                retry_kind = 'small-l1'
                            elif (measured_clip_frontier is None and not profile.get("source_reuse_only")
                                  and profile.get("native_clip_l1_frontier") is None):
                                from tt_finetune.runtime.native_clip_l1_capacity import observed_source_clipping_replan

                                replan = observed_source_clipping_replan(
                                    program, failure, worker_log=worker_log, report=report, words=words,
                                    runtime=runtime, directory=verification)
                                if replan is not None:
                                    raise replan from error
                        elif isinstance(error, TTOutOfMemoryError) and warm_forward_allocator_boundary(program, failure, worker_log):
                            # The stock forward check precedes the routed
                            # training arena. Keep the original stock lifetime
                            # table there when its owner simulation validates.
                            retry = original_warm_forward_retirement_retry(program, failure, worker_log)
                            if retry is not None:
                                retry_kind = 'warm-forward'
                            elif retry_kind is None:
                                retry = original_pressure_retirement_retry(program, failure)
                                if retry is not None:
                                    retry_kind = 'pressure'
                            if retry is None:
                                raise
                        elif retry_kind is None and isinstance(error, TTOutOfMemoryError):
                            from .source_prefix_initialization import original_source_prefix_retry
                            retry_kind = 'source-prefix'
                            retry = original_source_prefix_retry(program, failure, work / 'original-source-prefix')
                            if retry is None:
                                retry_kind = 'pressure'
                                retry = original_pressure_retirement_retry(program, failure)
                                if retry is None and program['owner_completion_retirement']['points']:
                                    retry = original_pressure_retirement_retry(
                                        program, failure, interval_bytes=256 << 20)
                        elif (retry_kind == 'pressure' or metadata_retry) and isinstance(error, TTOutOfMemoryError):
                            from .source_prefix_initialization import original_source_prefix_retry

                            prefix_stage = 'original-source-prefix'
                            if metadata_retry:
                                prefix_stage += f'-after-metadata-{metadata_attempt}'
                            retry = original_source_prefix_retry(program, failure, work / prefix_stage)
                            if retry is not None:
                                retry_kind = 'source-prefix'
                        elif retry_kind == 'source-prefix' and isinstance(error, TTOutOfMemoryError):
                            from .source_prefix_initialization import (
                                original_source_prefix_retry, preserve_expanded_source_prefix,
                                source_prefix_expansion_parent,
                            )
                            expanded = source_prefix_expansion_parent(program, failure)
                            if expanded is not None:
                                parent, earlier = expanded
                                placement = original_source_prefix_retry(
                                    parent, failure, work / 'original-expanded-source-prefix')
                                if placement is not None:
                                    retry = preserve_expanded_source_prefix(program, earlier, *placement)
                                    if retry is not None:
                                        retry_kind = 'source-prefix-expanded'
                        elif ((retry_kind in (None, 'source-prefix', 'source-prefix-expanded', 'final-domain') or metadata_retry)
                              and isinstance(error, TTRuntimeError)):
                            if (retry_kind is None and RETAINED_STATE_TRANSFER in program
                                    and 'experimental_zero_request_sharded_small_L1_guards' in program):
                                from .interface_owner_retirement import original_interface_retirement_retry

                                # This plan already has the original deferred policy and Small-L1
                                # guards that the measured recovery path installs after launch.
                                retry = original_interface_retirement_retry(program, failure)
                                if retry is not None:
                                    retry_kind = 'interface-debt'
                            elif retry_kind in ('source-prefix', 'source-prefix-expanded'):
                                from .deferred_phi_reservation import original_deferred_phi_retry

                                # Preserve the original ordering when eager snapshots
                                # cover the measured arena shortfall.
                                retry = original_deferred_phi_retry(program, failure, worker_log)
                                if retry is not None:
                                    retry_kind = 'deferred-phi'
                            if retry is None:
                                retry_kind = 'dense'
                                retry = original_dense_retirement_retry(program, failure)
                                if retry is not None:
                                    dense_parent = manifest['template']
                                else:
                                    from .ownership import original_pre_backward_retirement_retry
                                    retry_kind = 'pre-backward'
                                    retry = original_pre_backward_retirement_retry(program, failure)
                                    if retry is None:
                                        from .ownership import original_capacity_dependency_retirement_retry
                                        retry = original_capacity_dependency_retirement_retry(program, failure)
                                        if retry is not None:
                                            retry_kind = 'capacity-dependency'
                        elif retry_kind == 'pre-backward' and isinstance(error, TTRuntimeError):
                            retry_kind = 'pressure-followup'
                            retry = original_pressure_retirement_retry(program, failure)
                        elif (retry_kind in next_refinement and dense_parent is not None
                              and isinstance(error, TTRuntimeError)):
                            from .ownership import refine_original_dense_retirement
                            retry_kind = next_refinement[retry_kind]
                            retry = refine_original_dense_retirement(_read_retirement_template(dense_parent), program, failure,
                                tighten_interval=retry_kind == 'dense-refined-3')
                        if (retry is None and isinstance(error, TTOutOfMemoryError)
                                and (retry_kind in ('pressure', 'source-prefix', 'source-prefix-expanded') or metadata_retry)):
                            from .ownership import original_metadata_allocator_retirement_retry

                            retry = original_metadata_allocator_retirement_retry(
                                program, failure, repeated_template=manifest['template'])
                            if retry is not None:
                                metadata_attempt += 1
                                retry_kind = f'metadata-allocation-{metadata_attempt}'
                        if (retry is None and retry_kind is not None and retry_kind.startswith('workspace-interval-')
                                and isinstance(error, TTRuntimeError)):
                            from .interval_workspace import original_capacity_retirement_retry
                            parent = None if dense_parent is None else _read_retirement_template(dense_parent)
                            retry = original_capacity_retirement_retry(parent, program, failure)
                            del parent
                            if retry is not None:
                                if dense_parent is None:
                                    dense_parent = manifest['template']
                                capacity_attempt += 1
                                retry_kind = f'dense-capacity-{capacity_attempt}'
                        if (retry is None and retry_kind is not None
                                and retry_kind.startswith('workspace-interval-')
                                and isinstance(error, TTRuntimeError)):
                            from .interval_workspace import original_interval_interface_retirement_retry

                            retry = original_interval_interface_retirement_retry(program, failure)
                            if retry is not None:
                                retry_kind = 'interval-interface-debt'
                        if (retry is None and not dependency_retry_applied
                                and retry_kind is not None and retry_kind.startswith('workspace-interval-')
                                and failure.get('phase') in interval_failure_phases
                                and isinstance(error, TTRuntimeError)):
                            from .interval_workspace import original_fragmentation_retirement_retry
                            retry = original_fragmentation_retirement_retry(program, failure)
                            if retry is not None:
                                retry_kind = 'dependency-fragmentation'
                                dependency_retry_applied = True
                        if retry is None and isinstance(error, (TTCompileError, TTRuntimeError)):
                            # The SDK cache-miss stack can be classified as a
                            # compile error. The actual recording report owns
                            # admission to the original preparation retry.
                            from .final_domain_preparation import original_final_domain_preparation

                            retry = original_final_domain_preparation(
                                program, failure,
                                source_mcast_control=frozen_request.get(CONTROL_KEY))
                            if retry is not None:
                                retry_kind = 'final-domain'
                        if retry is None and isinstance(error, TTRuntimeError):
                            from .deferred_phi_reservation import original_deferred_phi_retry

                            retry = original_deferred_phi_retry(program, failure, worker_log)
                            if retry is not None:
                                retry_kind = 'deferred-phi'
                        from .deferred_phi_reservation import uses_original_deferred_phi
                        if (retry is None and retry_kind in ('deferred-phi', 'small-l1')
                                and isinstance(error, TTRuntimeError) and uses_original_deferred_phi(program)):
                            from .ownership import original_capacity_dependency_retirement_retry
                            from .interface_owner_retirement import original_interface_retirement_retry

                            retry = original_interface_retirement_retry(program, failure)
                            if retry is not None:
                                retry_kind = 'interface-debt'
                            else:
                                retry = original_capacity_dependency_retirement_retry(program, failure)
                                if retry is not None:
                                    retry_kind = 'capacity-dependency'
                        if (retry is None and retry_kind == 'deferred-phi'
                                and isinstance(error, TTRuntimeError)
                                and capacity is not None and capacity["kind"] == "total_capacity"):
                            # Deferred state transfer can make the real DRAM
                            # arena larger without changing decoder completion
                            # lifetimes. Apply the original owner policy to
                            # the new physical failure before declining it.
                            retry = original_dense_retirement_retry(program, failure)
                            if retry is not None:
                                retry_kind = 'dense'
                                dense_parent = manifest['template']
                        if (retry is None and retry_kind is not None
                                and retry_kind.startswith('dense-capacity-')
                                and isinstance(error, TTRuntimeError)
                                and capacity is not None and capacity["kind"] == "fragmentation"):
                            from .deferred_phi_reservation import original_deferred_phi_retry

                            # A lifetime change invalidated the earlier offsets.
                            # Check the original state-owner policy before packing
                            # that prefix again in the still-constrained arena.
                            retry = original_deferred_phi_retry(program, failure, worker_log, fragmented=True)
                            if retry is not None:
                                retry_kind = 'deferred-phi'
                        if (retry is None and isinstance(error, TTRuntimeError)
                                and (capacity is None or capacity["kind"] != "total_capacity")):
                            from .interval_workspace import original_interval_workspace_retry
                            retry = original_interval_workspace_retry(
                                program, failure, work / f"workspace-interval-{interval_attempt + 1}",
                            )
                            if retry is not None:
                                interval_attempt += 1
                                retry_kind = f'workspace-interval-{interval_attempt}'
                                interval_failure_phases.add(failure['phase'])
                            else:
                                from .deferred_phi_reservation import original_deferred_phi_retry

                                # Existing layouts could not place the next request. Use
                                # the original deferred owners only with actual eager reservations.
                                retry = original_deferred_phi_retry(program, failure, worker_log, fragmented=True)
                                if retry is not None:
                                    retry_kind = 'deferred-phi'
                        if retry is None:
                            workspace = original_workspace_handoff(failure=failure, report=report, words=words,
                                worker_log=worker_log, template=manifest["template"], runtime=runtime,
                                lane=lane, capacity=capacity)
                            if workspace is not None:
                                raise workspace_conflict(verification, workspace) from error
                            raise
                        program, proof = retry
                        del retry
                        receipt = work / f'ORIGINAL_{retry_kind.upper()}_RETIREMENT_RETRY.json'
                        with receipt.open('x') as stream:
                            json.dump(proof, stream, indent=2)
                            stream.write('\n')
                        retry_inputs = dict(prior_template=pin(template), failed_prelaunch_report=pin(report),
                                            empty_observation_stream=pin(words), pass_receipt=pin(receipt))
                        program[f'original_{retry_kind}_retirement_retry'] = retry_inputs
                        for item in (*retry_inputs.values(), proof['source']):
                            manifest['inputs'][item['path']] = item['sha256']
                        handoff = proof.get('workspace_handoff')
                        if handoff is not None:
                            for name in ('worker_log', 'supervision'):
                                item = handoff[name]
                                manifest['inputs'][item['path']] = item['sha256']
                        for item in proof.get('workspace_dependencies', ()):
                            manifest['inputs'][item['path']] = item['sha256']
                        if retry_kind in ('source-prefix', 'source-prefix-expanded'):
                            manifest['inputs'].update(input_closure(program))
                            for item in proof['original_implementation_sources']:
                                manifest['inputs'][item['path']] = item['sha256']
                        elif proof.get('source_mcast_control'):
                            manifest['inputs'].update(input_closure(program))
                        template = Path(template).with_name(f'PROGRAM_{retry_kind.upper()}_RETIREMENT.json')
                        with template.open('x') as stream:
                            json.dump(program, stream, indent=2)
                            stream.write('\n')
                        manifest['template'] = pin(template)
                        if retry_kind.startswith('workspace-interval-'):
                            policy = 'DRAM lifetime-interval placement'
                        elif retry_kind == 'source-prefix':
                            policy = 'compact device initialization'
                        elif retry_kind == 'source-prefix-expanded':
                            policy = 'expanded compact device initialization'
                        elif retry_kind == 'final-domain':
                            policy = 'final-domain compile/load-only preparation'
                        elif retry_kind == 'small-l1':
                            policy = 'Small-L1 guards for the observed zero-request profile'
                        elif retry_kind == 'routed-l1':
                            policy = 'adaptive normal-L1 reservation for the routed workspace'
                        elif retry_kind in ('routed-l1-dense', 'routed-l1-dense-refined'):
                            policy = 'dense owner completion for the routed L1 workspace'
                        elif retry_kind == 'deferred-phi':
                            policy = 'deferred state-transfer snapshot allocation'
                        elif retry_kind in ('interface-debt', 'interval-interface-debt'):
                            policy = 'typed interface-debt retirement with the observed arena capacity'
                        else:
                            policy = f'{retry_kind} owner retirement'
                        print(f'tt-finetune | retrying preparation with original {policy}', flush=True)
                        draft = work / f'candidate-binding-{retry_kind}-retirement.json'
                        verification = work / f'verification-{retry_kind}-retirement'
                        del proof
                if frozen_request.get(CONTROL_KEY) != source_control:
                    raise ValueError("Source Matmul control did not reach its observed retry boundary")
                phase_started = time.monotonic()
                proof = verify_source_transport(work, transport_plan, result)
                phases["source_transport_verification_seconds"] = time.monotonic()-phase_started
            if source_identity() != sources:
                raise ValueError("Native compiler source changed during preparation")
            if json.loads(json.dumps(request_contract(model,args,data_config),default=str))!=frozen_request:
                raise ValueError("Native training request or checkpoint files changed during preparation")
            manifest["source_transport_validation"] = proof
            manifest['status']='COMPILED_NATIVE_EXECUTION'
            NativePublicBinding(target,manifest).verify()
            manifest["cold_preparation_seconds"] = time.monotonic() - started
            phases["total_preparation_seconds"] = manifest["cold_preparation_seconds"]
            (work / "PREPARATION_PHASES.json").write_text(json.dumps(phases, indent=2) + "\n")
            temporary = destination / (".binding-" + uuid.uuid4().hex)
            with temporary.open("x") as stream:
                json.dump(manifest, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, target)
                fd = os.open(destination, os.O_DIRECTORY | os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                temporary.unlink()
            print(f"tt-finetune | Native program ready | {manifest['cold_preparation_seconds']:.1f}s preparation", flush=True)
            return target
        except BaseException as error:
            if "phases" in locals():
                phases.update(total_preparation_seconds=time.monotonic()-started,
                              terminal_error=type(error).__name__)
                (work / "PREPARATION_PHASES.json").write_text(json.dumps(phases, indent=2) + "\n")
            (work / "FAILURE.json").write_text(json.dumps(dict(
                error=type(error).__name__ + ": " + str(error),
                elapsed_seconds=time.monotonic() - started,
                binding_published=False, all_failed_artifacts_preserved=True), indent=2) + "\n")
            raise


def _read_retirement_template(identity):
    path = Path(identity["path"])
    if digest(path) != identity["sha256"]:
        raise ValueError("Native retirement retry template changed")
    return json.loads(path.read_text())


def frames_roles(program):
    return {port['role']for port in program['ports']}


def verify_completed_binding(manifest):
    """Verify a completed compiler transport result, regardless of API origin.

    This preserves the existing exact output and program-identity checks. It
    does not consult capability lists, owner catalogues or approval ancestry.
    """
    proof=manifest.get('source_transport_validation')
    if not isinstance(proof,dict)or digest(proof['path'])!=proof.get('sha256'):
        raise ValueError('Completed Native compilation lacks its immutable transport result')
    value=json.loads(Path(proof['path']).read_text());execution=value.get('execution',{})
    capture=manifest['compilation_capture'];steps=capture['discarded_preparation_updates']
    paged = execution.get("verified_paged_execution", {})
    submissions = execution.get("HOST_numerical_submissions_during_device_execution")
    if manifest.get("execution_scope") == "bounded_resident_regions":
        host_scope_ok = (
            execution.get("actual_executor") == "native_bounded_resident_regions"
            and execution.get("complete_step_one_launch") is False
            and paged.get("mode") == "bounded_resident_regions"
            and paged.get("full_step_resident") is False
            and paged.get("numerical_tensors_retained_until_completion") is True
            and paged.get("no_HOST_numerical_submissions_inside_each_region") is True
            and type(submissions) is int and 0 < submissions == paged.get("region_launches")
            == paged.get("region_completions") == paged.get("command_loads")
            and 0 < paged.get("command_allocations", 0) == paged.get("command_retirements") <= submissions
        )
    else:
        host_scope_ok = submissions == 0 and (
            manifest.get("execution_scope") is None
            or execution.get("actual_executor") == "native_device_owned")
    if(value.get('status')!='SOURCE_TO_NATIVE_COMPILER_TRANSPORT_EXACT'
        or type(steps)is not int or steps<2 or value.get('evolving_steps')!=steps
        or value.get('all_losses_signed_words_exact')is not True
        or type(value.get('all_physical_terminal_bytes_exact'))is not int
        or value['all_physical_terminal_bytes_exact']<=0
        or value.get('signed_zero_and_padding_included')is not True
        or execution.get('actual_executor')not in('native_device_owned','native_bounded_resident_regions')
        or execution.get('fallback')is not None
        or not host_scope_ok
        or execution.get('all_evolving_updates_complete')is not True):
        raise ValueError('Native compiler transport/state/completion proof is incomplete')
    program=execution.get('program',{})
    if(execution.get('runtime')!=manifest['runtime']or program.get('template')!=manifest['template']
        or digest(program['path'])!=program.get('sha256')):
        raise ValueError('Native compiler proof verified a different runtime/program')
    verified=json.loads(Path(execution['binding']).read_text())
    for key in('runtime','template','state_layout','source_files','inputs','compilation_capture',
               'execution_scope','original_memory_execution_selection'):
        if verified.get(key)!=manifest.get(key):
            raise ValueError('Native compiler proof verified a different '+key)
    from tt_finetune.runtime.native_data_binding import numerical_request
    if numerical_request(verified['request'])!=numerical_request(manifest['request']):
        raise ValueError('Native compiler proof has a different numerical training request')
    # Literal images and their exact transformation remain a compiler invariant.
    # Numerical-owner registry membership is deliberately not consulted.
    from .structural import verify_source_numerical_payloads
    lineage=capture['lineage'];template=manifest['template']
    if digest(lineage['path'])!=lineage['sha256']or digest(template['path'])!=template['sha256']:
        raise ValueError('Native compiler source lineage or template changed')
    verify_source_numerical_payloads(json.loads(Path(template['path']).read_text()),
        json.loads(Path(lineage['path']).read_text()),capture_root=Path(lineage['path']).parent)


def _source_loss_contract(plan):
    calls = {call for step in plan["steps"]
             for call in step.get("loss_readback_calls", [step["loss_readback_call"]])}
    return dict(steps=plan["steps"], initial_optimizer_step=plan.get("initial_optimizer_step", 0),
                HOST_boundary_word_file=plan["HOST_boundary_word_file"],
                events=[row for row in plan["events"] if row["call_id"] in calls])


def verify_source_transport(work, plan, result):
    """Exact compiler-transport check, deliberately not Original-TT STRICT5."""
    import torch

    work = Path(work)
    metrics = json.loads(Path(result.metrics_path).read_text())
    count=len(plan["steps"])
    if (metrics.get("invocation_steps")!=count or metrics.get("optimizer_step")!=plan.get("initial_optimizer_step",0)+count
            or len(metrics["train_losses"])!=count):
        raise ValueError("Native compiler verification did not complete its actual probe updates")
    source = torch.load(work / "capture/train/checkpoints/final_model.pth", map_location="cpu", weights_only=False)
    actual = torch.load(metrics["checkpoint"], map_location="cpu", weights_only=False)
    from tt_finetune.runtime.native_transport_state import transport_state_arenas, physical_sample_arena, physical_sample_spans
    arenas = transport_state_arenas(source, actual, metrics['physical_state'])
    events = {row["call_id"]: row for row in plan["events"]}
    actual_words = Path(metrics["native_runtime_report"]).parent / "NATIVE_STEP_WORDS.bin"
    report = json.loads(Path(metrics["native_runtime_report"]).read_text())
    with Path(plan["HOST_boundary_word_file"]).open("rb") as original, actual_words.open("rb") as native:
        from tt_finetune.runtime.native_loss_ledger import observations
        boundaries=report['boundary_checks']
        if len(boundaries)!=len(plan['steps']):raise ValueError('Native loss update count differs from Source')
        for step,row in zip(plan['steps'],boundaries,strict=True):
            calls=step.get('loss_readback_calls',[step['loss_readback_call']])
            actual=observations(row,step=step['step'])
            if len(calls)!=len(actual):raise ValueError('Native did not preserve every Source microbatch loss')
            for call,item in zip(calls,actual,strict=True):
                payload,=events[call]['host_payloads']
                if (payload['shape']!=[] or (payload['data_type_enum'],payload['itemsize'],payload['bytes'])!=
                        (item['data_type_enum'],item['itemsize'],item['bytes'])):
                    raise ValueError('Native microbatch loss changed its original scalar ABI')
                original.seek(payload['offset']);expected_words=original.read(payload['bytes']);observed_words=native.read(payload['bytes'])
                if len(expected_words)!=payload['bytes']or len(observed_words)!=payload['bytes']or expected_words!=observed_words:
                    raise ValueError('Cold Native compiler changed signed scalar loss words')
        # The established file ABI appends bounded BEFORE/AFTER ownership
        # samples after the loss ledger. Consume exactly those declared
        # records, and cross-check their AFTER words against the independently
        # exported complete physical state instead of dropping trailing data.
        sampled = set()
        for sample in report["physical_optimizer_samples"]:
            arena = physical_sample_arena(sample, arenas)
            state_words, expected = arena['path'], arena['value']
            sampled.add(arena.get('lane', 0))
            with state_words.open("rb") as full:
                spans = physical_sample_spans(sample, arena_bytes=state_words.stat().st_size,
                                               itemsize=expected.element_size())
                size = sample["sample_bytes_each_generation"]
                if len(native.read(size)) != size:
                    raise ValueError("Cold Native BEFORE ownership sample is truncated")
                after = native.read(size)
                expected_words = []
                for offset,span_bytes in spans:
                    full.seek(offset)
                    expected_words.append(full.read(span_bytes))
                if after != b"".join(expected_words):
                    raise ValueError("Cold Native AFTER sample differs from full physical export")
        if len(arenas)>1 and sampled != {arena['lane'] for arena in arenas}:
            raise ValueError('Cold Native ownership samples omit an original precision lane')
        if native.read(1):
            raise ValueError("Cold Native compiler exported undeclared diagnostic records")
    proof = dict(status="SOURCE_TO_NATIVE_COMPILER_TRANSPORT_EXACT", evolving_steps=count,
        all_losses_signed_words_exact=True,
        all_physical_terminal_bytes_exact=sum(arena['value'].numel()*arena['value'].element_size() for arena in arenas),
        signed_zero_and_padding_included=True, execution=metrics["execution"],
        independent_Original_TT_STRICT5_FULL_or_clean_performance_acceptance=False)
    path = work / "SOURCE_TRANSPORT.json"
    path.write_text(json.dumps(proof, indent=2) + "\n")
    return pin(path)
