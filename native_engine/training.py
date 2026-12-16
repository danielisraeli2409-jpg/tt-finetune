"""Public-trainer plumbing for a prepared generic Native execution artifact.

No numerical algorithm or model-name routing lives here. The compiler owns the
template's architecture, geometry, trainables, optimizer and input semantics.
This module handles its public request identity, real data, results and export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


DIRECT_BINDING_STATUS = "COMPILED_DIRECT_NATIVE_EXECUTION"


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_path(path):
    if path.startswith("native_engine:"):
        relative = Path(path.removeprefix("native_engine:"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Native source identity escapes its canonical package")
        return Path(__file__).resolve().parent / relative
    if path.startswith('@qualified_sdk/'):
        from tt_finetune.runtime.native_sdk_owner_dependencies import source_dependency_path
        return source_dependency_path(path)
    if path.startswith("package:"):
        relative = Path(path.removeprefix("package:"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Native source identity escapes its installed package")
        return Path(__import__("tt_finetune").__file__).resolve().parent.parent / relative
    return Path(path)


def request_contract(model, args, data_config):
    """Cache identity, not model-name-based implementation selection."""
    training = args.to_dict()
    for name in ("output_dir", "run_name", "logging_steps", "verbose", "compile_cache_dir",
                 "profile_device_memory", "profile_product_boundaries",
                 "audit_training_state", "auto_smoke", "smoke_steps",
                 "runtime_mode", "save_optimizer_state",
                 "auto_tune", "auto_tune_warmup_steps", "auto_tune_measurement_steps",
                 "auto_tune_max_candidates", "auto_tune_qualification_oracle"):
        training.pop(name, None)
    if args.lr_scheduler_type == "constant" and args.warmup_steps == 0 and args.warmup_ratio == 0:
        training.pop("max_steps", None)
        training.pop("num_train_epochs", None)
    data = data_config.to_dict()
    data.pop("formatting_func", None)  # Its explicit formatting_id owns identity.
    requirements=getattr(data_config,"_native_input_requirements",())
    if requirements:
        data["native_input_requirements"]=list(requirements)
    evaluation=getattr(data_config,'_native_evaluation_descriptor',None)
    if evaluation is not None:data['native_evaluation_descriptor']=evaluation
    cadence=getattr(data_config,'_native_geometry_cadence',None)
    if cadence is not None:data['native_geometry_cadence']=cadence
    update_cadence=getattr(data_config,'_native_update_cadence',None)
    if update_cadence is not None:data['native_update_cadence']=update_cadence
    resume=getattr(data_config,"_native_resume_identity",None)
    if resume is not None:data["native_resume_identity"]=resume
    result = dict(
        model=dict(name_or_path=model.name_or_path, revision=model.revision,
                   dtype=model.dtype, max_seq_length=model.max_seq_length,
                   trust_remote_code=model.trust_remote_code,
                   attn_implementation=model.attn_implementation,
                   initial_adapter_path=model.adapter_path,
                   initial_adapter_name=model.adapter_name),
        adapter=asdict(model.adapter_config), training=training, data=data,
    )
    # The original literal-region ABI is configured once per worker process.
    if getattr(args, 'runtime_mode', 'isolated') == 'persistent':
        result['native_process_scope'] = 'persistent'
    if getattr(args,'audit_training_state',False):
        result['source_observation_profile']='EXPLICIT_FIRST_PRECLIP_SOURCE_BOUNDARY_V1'
    if os.environ.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR'):
        from tt_finetune.runtime.native_sdk_descriptor_repair import requested_identity
        result['experimental_sdk_descriptor_repair']=requested_identity()
    from .source_mcast_retry import CONTROL_KEY, requested_control
    control = requested_control()
    if control is not None:
        result[CONTROL_KEY] = control
    if getattr(model.adapter_config,"adapter_type",None)=="token_rows":
        from tt_finetune.runtime.native_token_rows import token_contract
        contract=token_contract(model.adapter_config.token_contract_path)
        if contract["sha256"]!=model.adapter_config.token_contract_sha256:
            raise ValueError("Token-row boundary contract changed after public preparation")
        result["model"]["token_row_contract"]=contract
    from tt_finetune.runtime.native_checkpoint_identity import local_checkpoint_files,selected_adapter_identity
    selected=selected_adapter_identity(model)
    if selected is not None:result["model"]["selected_adapter_identity"]=selected
    local = local_checkpoint_files(model)
    if local:
        result["model"]["local_checkpoint_files"] = local
    from tt_finetune.runtime.dense_compiler_statistics_bootstrap import (
        source_compiler_statistics_request_from_environment,
        source_compiler_statistics_cache_identity)
    compiler_ownership=source_compiler_statistics_request_from_environment()
    if compiler_ownership is not None:
        result["experimental_source_compiler_statistics_ownership"]=source_compiler_statistics_cache_identity(compiler_ownership)
    from tt_finetune.runtime.native_qualified_sdk_repairs import policy_identity
    automatic_policy=policy_identity()
    if automatic_policy is not None:result['automatic_sdk_repair_policy']=automatic_policy
    return result


def request_id(model, args, data_config):
    from tt_finetune.runtime.native_compiler import source_identity
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    identity = dict(request=request_contract(model, args, data_config),
                    execution_source=source_identity(),
                    runtime_source_manifest=_digest(NativeRuntimeSource.packaged().bundle / "manifest.json"))
    data = json.dumps(identity, sort_keys=True,
                      separators=(",", ":"), default=str).encode()
    return hashlib.sha256(data).hexdigest()


def native_cache_inventory(args):
    """Inspect the same artifact roots used by ordinary Native preparation."""
    from .launch import cache_root
    from tt_finetune.runtime.autotuner import ExecutionProfileCache

    root = cache_root(args).resolve() / "native"
    compilations = root / "compilations"
    bindings = (*root.glob("*/binding.json"), *compilations.glob("*/binding.json"),
                *compilations.glob("*/retained-binding.json"))
    measured = ExecutionProfileCache(root / "autotune-profiles.json").describe()
    return dict(
        **measured,
        cache_root=str(root),
        cache_kind="native_execution_artifacts",
        prepared_requests=[str(path) for path in sorted(bindings) if path.is_file()],
        numerical_graphs=[str(path) for path in sorted((root / "direct-numerical-graphs").glob("*.json"))
                          if path.is_file()],
        optimized_logical_programs=[str(path) for path in sorted((root / "direct-linked-programs").glob("*.json"))
                                    if path.is_file()],
        runtime_builds=[str(path) for path in sorted((root / "runtimes").glob("*/build.json")) if path.is_file()],
        executable_persistence={
            "cross_process_deserialization": False,
            "same_process_reuse": True,
            "reason": "Native runtime instances are process-owned. Cached compiler artifacts are revalidated before use.",
        },
        artifact_listing_is_not_integrity_or_hardware_acceptance=True,
        training_state_reused=False,
    )


@dataclass
class PreparedNativeExecution:
    """Public call adapter, not another numerical backend or model loader."""

    model: object
    args: object
    binding: object
    prepared_data: object
    tokenizer: object
    prepared_evaluation: object = None
    data_config: object = None

    def train(self, resume=False, stop_after=None):
        if self.args.auto_tune:
            from tt_finetune.runtime.native_autotune import train_with_native_autotune
            return train_with_native_autotune(self,binding=self.binding,prepared_data=self.prepared_data,
                tokenizer=self.tokenizer,data_config=self.data_config,resume=resume,stop_after=stop_after)
        return train_from_backend(self, binding=self.binding,
                                  prepared_data=self.prepared_data, tokenizer=self.tokenizer,
                                  resume=resume, stop_after=stop_after)

    def preflight(self):
        self.binding.verify()
        return dict(selected_path="native_device_owned", fallback=None,
                    binding=str(self.binding.path), status=self.binding.manifest["status"],
                    hardware_execution_observed=False)

    def smoke(self, steps):
        from tt_finetune.runtime.native_smoke import run_native_smoke
        return run_native_smoke(self, binding=self.binding,
                                prepared_data=self.prepared_data, tokenizer=self.tokenizer,
                                steps=steps)

    def compile_profile(self):
        if self.args.auto_tune or self.args.auto_tune_qualification_oracle:
            from tt_finetune.runtime.native_autotune import run_native_autotune
            resume=(self.binding.manifest.get('resume_identity')or{}).get('checkpoint',{}).get('path',False)
            selection=run_native_autotune(self,binding=self.binding,prepared_data=self.prepared_data,
                tokenizer=self.tokenizer,data_config=self.data_config,resume=resume)
            return dict(selection.profile,profile_path=str(selection.profile_path))
        self.binding.verify()
        return dict(status="native_prepared_artifact_ready", binding=str(self.binding.path),
                    numerical_program=self.binding.manifest["template"],
                    runtime=self.binding.manifest["runtime"],
                    runtime_build=self.binding.manifest.get("runtime_build_receipt"),
                    compilation_scope="EXISTING_NUMERICAL_PROGRAM_AND_PREPARED_NATIVE_RUNTIME",
                    numerical_qualification=self.binding.manifest["status"],
                    hardware_execution_observed=False, training_state_reused=False)

    def profile_cache_inventory(self):
        return native_cache_inventory(self.args)


@dataclass(frozen=True)
class NativePublicBinding:
    path: Path
    manifest: dict
    allow_candidate: bool = False

    def verify_runtime(self):
        """Check the runtime and its provenance before loading the SDK."""
        manifest = self.manifest
        if manifest.get("schema") != "tt-finetune-public-native-binding-v1":
            raise ValueError("Native public artifact contract differs")
        status = manifest.get("status")
        if status == "INTEGRATION_CANDIDATE":
            if (not self.allow_candidate
                    and os.environ.get("TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE") != "1"):
                raise ValueError("Experimental Native integration is not admitted for ordinary training")
        elif status == DIRECT_BINDING_STATUS:
            if (manifest.get("source_free_preparation") is not True
                    or type(manifest.get("source_optimizer_updates")) is not int
                    or manifest["source_optimizer_updates"] != 0
                    or "compilation_capture" in manifest
                    or "experimental_sdk_descriptor_repair" in manifest.get("request", {})
                    or manifest.get("execution_scope") not in
                       ("full_step_resident", "bounded_resident_regions")):
                raise ValueError("Direct Native binding requires fresh compiler provenance")
        elif status not in ("COMPILED_NATIVE_EXECUTION", "QUALIFIED_PUBLIC_NATIVE_EXECUTION"):
            raise ValueError("Native binding is not a completed compiler artifact")
        if manifest.get("trace_replay_allowed") is not False:
            raise ValueError("Unsafe Trace Replay cannot enter public Native execution")
        runtime = manifest["runtime"]
        if _digest(runtime["path"]) != runtime["sha256"]:
            raise ValueError("Native prepared artifact changed: " + runtime["path"])
        if "runtime_build" in manifest:
            from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
            source = NativeRuntimeSource.packaged()
            if _digest(source.bundle / "manifest.json") != manifest["runtime_build"]["source_manifest_sha256"]:
                raise ValueError("Prepared Native runtime source manifest changed")
            receipt = manifest["runtime_build_receipt"]
            if _digest(receipt["path"]) != receipt["sha256"]:
                raise ValueError("Prepared Native runtime build receipt changed")
            if manifest["runtime_build"].get("packaged_host_build") is True:
                from tt_finetune.runtime.native_prebuilt import package_manifest, pinned_asset

                packaged, installed_receipt = package_manifest(source, source.verify())
                if (receipt != installed_receipt or manifest["runtime_build"] != packaged["runtime_build"]
                        or runtime != pinned_asset(packaged, "unified_native.so")):
                    raise ValueError("Native binding differs from its packaged HOST runtime")
                return
            build = json.loads(Path(receipt["path"]).read_text())
            if build["runtime"] != manifest["runtime"] or build["compiler"] != manifest["runtime_build"]["compiler"]:
                raise ValueError("Prepared Native runtime differs from its actual compiler output")
            recipe=manifest['runtime_build'].get('reviewed_build_recipe_sha256')
            if recipe is not None:
                from tt_finetune.runtime.native_runtime_build_recipe import verify_build_recipe
                verify_build_recipe(build['build_recipe'],source=source,compiler=build['compiler'],
                    source_manifest=manifest['runtime_build']['source_manifest_sha256'],expected_sha256=recipe)

    def verify(self):
        self.verify_runtime()
        manifest = self.manifest
        status = manifest["status"]
        if status in ("COMPILED_NATIVE_EXECUTION", "QUALIFIED_PUBLIC_NATIVE_EXECUTION"):
            from tt_finetune.runtime.native_compiler import verify_completed_binding
            verify_completed_binding(manifest)
        for identity in (manifest["template"], manifest["state_layout"]):
            if _digest(identity["path"]) != identity["sha256"]:
                raise ValueError("Native prepared artifact changed: " + identity["path"])
        for path, digest in manifest["source_files"].items():
            if _digest(source_path(path)) != digest:
                raise ValueError("Native public source binding changed: " + path)
        for path, digest in manifest["inputs"].items():
            if _digest(path) != digest:
                raise ValueError("Native numerical input artifact changed: " + path)
        program = json.loads(Path(manifest["template"]["path"]).read_text())
        from .original_optimizer_loader import original_scope

        with original_scope(program.get("original_optimizer_resources")):
            return self._verify_program(program, status)

    def _verify_program(self, program, status):
        manifest = self.manifest
        from .final_domain_preparation import PROOF as FINAL_DOMAIN_PROOF, verify_prelaunch as verify_final_domain
        from .source_mcast_retry import CONTROL_KEY
        from .interface_owner_retirement import EARLY_RETIREMENT, verify_prelaunch_retirement
        from .original_large_upload_lifetimes import PROOF_KEY as LARGE_UPLOAD_PROOF, verify as verify_large_upload
        from .original_literal_pool import PROOF as LITERAL_POOL_PROOF
        from .preparation_lifetimes import DIRECT_FROZEN_RECORDED_OWNERS, verify_direct_frozen_recorded_ownership
        control = program.get(CONTROL_KEY)
        if control is not None and (control != manifest["request"].get(CONTROL_KEY)
                                    or not program.get("original_final-domain_retirement_retry")):
            raise ValueError("Source Matmul control is not bound to this Native compilation")
        resource_retirement = "original_prelaunch_resource_retirement" in program
        direct = (manifest.get("source_free_preparation") is True
                  and manifest.get("source_optimizer_updates") == 0
                  and "direct_placement_scope" in program
                  and "compilation_capture" not in manifest
                  and "source_compilation_capture" not in program)
        if status == DIRECT_BINDING_STATUS and (not direct or
                program.get("device_schedule", {}).get("mode") != manifest["execution_scope"]):
            raise ValueError("Direct Native binding does not match its compiled execution scope")
        if direct and manifest["request"]["training"].get("gradient_checkpointing"):
            from tt_finetune.runtime.native_checkpointing import REQUEST_CONTRACT

            policy = program.get("native_gradient_checkpointing", {})
            if (policy.get("contract") != REQUEST_CONTRACT or policy.get("requested") is not True
                    or policy.get("framework_checkpointing") is not False
                    or policy.get("status") != "bound_existing_native_owner"):
                raise ValueError("Direct program lacks its bound Native checkpointing owner")
        direct_retirement = resource_retirement and direct
        direct_final_domain = FINAL_DOMAIN_PROOF in program and direct
        direct_large_upload = LARGE_UPLOAD_PROOF in program and direct
        retirement_input = program
        if direct_retirement or direct_final_domain or direct_large_upload or DIRECT_FROZEN_RECORDED_OWNERS in program:
            from .direct_static_tile import PROOF as STATIC_TILE_PROOF, verify as verify_tile
            from .original_rms_row_replicas import PROOF as RMS_PROOF, verify as verify_RMS

            # These passes run after retirement planning. Validate their exact
            # projections before replaying the earlier resource proofs.
            if RMS_PROOF in retirement_input:
                retirement_input = verify_RMS(retirement_input)
            if STATIC_TILE_PROOF in retirement_input:
                retirement_input = verify_tile(retirement_input)
        if DIRECT_FROZEN_RECORDED_OWNERS in retirement_input:
            if not direct:
                raise ValueError("Original direct recorded ownership requires the fresh compiler")
            retirement_input = verify_direct_frozen_recorded_ownership(retirement_input)
        if direct_large_upload:
            retirement_input = verify_large_upload(retirement_input)
        if direct_final_domain:
            retirement_input = verify_final_domain(retirement_input)
        if direct_retirement:
            verify_prelaunch_retirement(retirement_input)
        from .original_ordinal_dataflow import DIRECT_CONTRACT as ORDINAL_CONTRACT, DIRECT_PROOF as ORDINAL_PROOF

        direct_variants = False
        if direct and ("original_direct_paged_binding" in program or ORDINAL_PROOF in program):
            from .original_direct_paged import COMPOSITION as PAGED_COMPOSITION
            from .planning import verify_direct_attention_images, verify_direct_placement

            phase = program["experimental_owned_forward"]["phase_plan"]
            if _digest(phase["path"]) != phase["sha256"]:
                raise ValueError("Direct paged variant phase plan changed")
            phases = json.loads(Path(phase["path"]).read_text())["phase_partitions"]
            blocks = {name: program["blocks"][name] for name in phases}
            digest = verify_direct_placement(program, phases, blocks)
            proof = verify_direct_attention_images(program, digest)
            if ORDINAL_PROOF in program:
                if proof is None or proof["contract"] != ORDINAL_CONTRACT:
                    raise ValueError("Direct ordinal variants lack their original compiler proof")
            elif (proof is None or proof["contract"] != PAGED_COMPOSITION
                    or program["device_schedule"]["mode"] != "bounded_resident_regions"):
                raise ValueError("Direct paged variants lack their compiled and physical proof")
            direct_variants = True
        if status in (DIRECT_BINDING_STATUS, "INTEGRATION_CANDIDATE") and (
                (program.get('qualified_kernel_variants') and not direct_variants)
                or control is not None or EARLY_RETIREMENT in program or (resource_retirement and not direct_retirement)
                or 'original_prelaunch_source_prefix' in program
                or (LARGE_UPLOAD_PROOF in program and not direct_large_upload)
                or LITERAL_POOL_PROOF in program
                or (FINAL_DOMAIN_PROOF in program and not direct_final_domain)
                or 'original_prelaunch_state_transfer' in program):
            if status == DIRECT_BINDING_STATUS:
                raise ValueError("Direct Native plan contains transformations requiring Source provenance")
            from tt_finetune.runtime.native_compiler_ir import verify_source_numerical_payloads
            lineage=manifest['compilation_capture']['lineage']
            if _digest(lineage['path'])!=lineage['sha256']:
                raise ValueError('Native kernel selection source lineage changed')
            verify_source_numerical_payloads(program,json.loads(Path(lineage['path']).read_text()),
                capture_root=Path(lineage['path']).parent)
        input_policy=manifest.get('bounded_input_transport')
        scheduled_input_policy=program.get('device_schedule',{}).get('bounded_input_transport')
        if input_policy is not None or scheduled_input_policy is not None:
            from tt_finetune.runtime.execution_planner import bounded_input_policy
            from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
            source=NativeRuntimeSource.packaged()
            # Full dependency verification above belongs to cold preparation;
            # each launch re-pins the source manifest and actual runtime bytes.
            if 'runtime_build'not in manifest:
                raise ValueError('Bounded input transport needs an actual runtime build receipt')
            source_sha=_digest(source.bundle/'manifest.json')
            if source_sha!=manifest['runtime_build']['source_manifest_sha256']:
                raise ValueError('Bounded input transport source identity changed')
            expected=bounded_input_policy(dict(schema='VERIFIED_NATIVE_INPUT_WINDOW_CAPABILITY_V1',
                source_manifest_sha256=source_sha,runtime=manifest['runtime'],
                runtime_capabilities=source.manifest().get('runtime_capabilities',[]),
                production_default_changed=False),manifest['runtime'])
            # Historical approval/selection labels are provenance. The actual
            # input ABI, window, runtime and source identities must still agree.
            def physical_policy(value):
                return None if value is None else {k:v for k,v in value.items()
                    if k not in ('selection','reviewed_admission')}
            if (expected is None or input_policy!=scheduled_input_policy
                    or physical_policy(input_policy)!=physical_policy(expected)):
                raise ValueError('Bounded input transport is not bound to the actual source/runtime capability')
        from tt_finetune.runtime.native_qualified_sdk_repairs import verify_binding_repairs
        verify_binding_repairs(manifest)
        request = manifest["request"]
        for path, expected in request["model"].get("local_checkpoint_files", {}).items():
            if _digest(path) != expected:
                raise ValueError("Native local checkpoint changed: " + path)
        from tt_finetune.runtime.native_resume import validate_resume
        resume=validate_resume(request["data"].get("native_resume_identity"))
        if manifest.get("resume_identity")!=resume or manifest.get("initial_optimizer_step",0)!=(resume["initial_optimizer_step"]if resume else 0):
            raise ValueError("Native binding and checkpoint initialization differ")
        if resume is not None and (program.get("resume_identity")!=resume or program.get("initial_optimizer_step")!=resume["initial_optimizer_step"]):
            raise ValueError("Native numerical program is not initialized from the selected checkpoint")
        if direct and resume is not None:
            from tt_finetune.runtime.native_state_dtype import source_state_precision
            from .direct_inputs import optimizer_microbatch_prefix, update_window_counts

            layout = json.loads(Path(manifest["state_layout"]["path"]).read_text())
            owner = program["direct_optimizer_resume"]
            ia3 = request["adapter"]["adapter_type"] == "ia3"
            ordinal = request["adapter"].get("lora_dropout", 0.0) > 0
            fp32_state = ia3 or ordinal
            rng_state = layout["optimizer_metadata"].get("dense_dropout_state")
            if (ordinal != ("ordinal_inputs" in program) or ordinal != (rng_state is not None)
                    or (dict(rng_state, microstep=resume["initial_micro_step"]) if ordinal else None)
                    != resume["dropout_state"]):
                raise ValueError("Direct checkpoint differs from the compiled dropout owner or clock")
            accumulation = request["training"]["gradient_accumulation_steps"]
            counts = update_window_counts(request["data"].get("native_update_cadence"),
                accumulation, program["geometry"],
                finite_horizon=manifest["planned_optimizer_steps"]) if accumulation > 1 else (1,)
            if (not counts or resume["initial_micro_step"] !=
                    optimizer_microbatch_prefix(counts, resume["initial_optimizer_step"])
                    or accumulation > 1 and owner.get("absolute_window_counts") != list(counts)):
                raise ValueError("Direct checkpoint does not match the request's actual optimizer windows")
            if (owner["native_packed_resume_digest"] != resume["native_packed_resume_digest"]
                    or layout["optimizer_metadata"]["native_packed_resume_digest"] != owner["native_packed_resume_digest"]):
                raise ValueError("Direct checkpoint differs from the compiler-verified packed state identity")
            if "source_typed_optimizer_lanes" in layout:
                from tt_finetune.runtime.native_plural_terminal import source_state_contract, typed_manifest

                lanes = typed_manifest(layout)
                state_layout = dict(schema=lanes["schema"], source_identity=lanes["source_identity"],
                                    terminal_layout_sha256=lanes["sha256"])
                contract = source_state_contract(layout, manifest["state_layout"]["path"])
                fields = ("lane", "tensor_key", "dtype", "shape")
                if (resume.get("typed_optimizer_layout") != state_layout
                        or program.get("source_optimizer_state_contract") != contract
                        or [{key: lane[key] for key in fields} for lane in lanes["lanes"]] !=
                           [{key: lane[key] for key in fields} for lane in resume["physical_optimizer_lanes"]]):
                    raise ValueError("Direct checkpoint precision lanes differ from the compiled state")
            else:
                precision = source_state_precision(layout)
                if (layout["physical_optimizer_shape"] != resume["physical_optimizer_shape"]
                        or resume["physical_optimizer_dtype"] != ("FP32" if fp32_state else "BF16")
                        or precision["dtype"] != ("torch.float32" if fp32_state else "torch.bfloat16")
                        or fp32_state and program.get("source_optimizer_state_contract") != dict(
                            precision, source_layout=manifest["state_layout"])):
                    raise ValueError("Direct checkpoint precision differs from the compiled state")
        selected=request["model"].get("selected_adapter_identity")
        if selected is not None:
            from tt_finetune.runtime.native_checkpoint_identity import verify_selected_adapter_identity

            verify_selected_adapter_identity(selected)
        actual_model = program.get("model", {})
        if (actual_model.get("repo") != request["model"]["name_or_path"]
                or request["model"]["revision"] is not None
                and actual_model.get("revision") != request["model"]["revision"]):
            raise ValueError("Native numerical template has a different checkpoint identity")
        verify_request_geometry(program, request)
        if direct and program.get("gradient_accumulation_steps", 1) != request["training"]["gradient_accumulation_steps"]:
            raise ValueError("Direct optimizer window differs from the requested accumulation")
        return program



def verify_request_geometry(program, request):
    """Distinguish requested logical context from explicitly ignored tile storage."""
    from tt_finetune.runtime.physical_geometry import physical_sequence_envelope
    adapter=request['adapter']
    rank=None if adapter.get('adapter_type','lora')in('ia3','token_rows')else adapter.get('r')
    from tt_finetune.runtime.native_adapter_geometry import validate_rank
    validate_rank(rank,program.get('adapter_geometry'))
    expected = dict(B=request['training']['per_device_train_batch_size'], R=rank)
    logical = request['data'].get('max_seq_length') or request['training'].get('max_seq_length')
    physical = program.get('input_geometry')
    if physical is not None:
        multiple = request['data'].get('pad_to_multiple_of', 1)
        if type(multiple) is not int or multiple < 1 or type(logical) is not int or logical < 2:
            raise ValueError('Native logical/physical input geometry is invalid')
        envelope = physical_sequence_envelope(logical, multiple)
        frames = physical.get('actual_source_frames')
        if (physical.get('logical_sequence_ceiling') != logical
                or physical.get('collation_padding_multiple', multiple) != multiple
                or physical.get('physical_sequence_ceiling') != envelope
                or physical.get('padding_is_not_supervised_context') is not True
                or not isinstance(frames, list) or not frames or any(
                    not isinstance(shape, list) or len(shape) != 2
                    or any(type(n) is not int for n in shape)
                    or not 0 < shape[0] <= expected['B'] or not 0 < shape[1] <= envelope
                    for shape in frames)):
            raise ValueError('Native numerical template has a different logical/physical geometry')
        expected['S'] = envelope
    elif logical is not None:
        expected['S'] = logical
    if any(program['geometry'].get(key) != value for key, value in expected.items()):
        raise ValueError('Native numerical template has a different actual geometry')


def binding_directory(model, args, data_config, *, root, profile):
    """Keep reference-only preparation out of the ordinary Fit binding cache."""
    identity = request_id(model, args, data_config)
    if (profile or {}).get("source_reuse_only") is True:
        identity = "reference-" + identity
    return root / identity


def binding_matches_preparation(manifest, profile):
    reference_binding = manifest.get("source_preparation_reuse_only") is True
    reference_request = (profile or {}).get("source_reuse_only") is True
    return reference_binding == reference_request


def find_binding(model, args, data_config, *, prepared_data=None, tokenizer=None):
    """Find an exact prepared request; a cache miss is not semantic rejection."""
    from tt_finetune.runtime.native_launch import cache_root, candidate_allowed, launch_profile
    profile = launch_profile(args)
    root = cache_root(args) / "native"
    path = binding_directory(model, args, data_config, root=root, profile=profile) / "binding.json"
    if not path.is_file():
        # Normal requests compile from their own model/data/configuration.
        # Historical complete-program catalog entries are comparison evidence,
        # never an implementation of automatic model preparation.
        if prepared_data is None or profile is None:
            return None
        from .bindings import compile_binding
        from tt_finetune.runtime.native_clip_l1_capacity import SourceClippingReplan

        try:
            path = compile_binding(model, args, data_config,
                                   prepared_data=prepared_data, tokenizer=tokenizer)
        except SourceClippingReplan as replan:
            # The first worker and its leases are closed. Reapply the same
            # checked source policy once to its original owner arguments.
            path = compile_binding(model, args, data_config, prepared_data=prepared_data,
                                   tokenizer=tokenizer, measured_clip_frontier=replan.witness,
                                   source_steps=replan.source_steps)
    manifest = json.loads(path.read_text())
    if not binding_matches_preparation(manifest, profile):
        raise ValueError("Native cache entry belongs to a different preparation policy")
    if (manifest.get("status") == "INTEGRATION_CANDIDATE"
            and not candidate_allowed(args)):
        raise ValueError('An unfinished experimental artifact cannot replace a completed Native compilation')
    expected = json.loads(json.dumps(request_contract(model, args, data_config), default=str))
    if manifest.get("request") != expected:
        raise ValueError("Native cache entry does not represent this exact request")
    binding = NativePublicBinding(path, manifest, allow_candidate=candidate_allowed(args))
    binding.verify()
    return binding


def _export(model, tokenizer, checkpoint, output, log, *, resolved_model=None, dtype=None):
    """Use the existing standard PEFT exporter in an isolated CPU process."""
    adapter = model.adapter_config
    if adapter.adapter_type=="token_rows":
        from tt_finetune.runtime.native_token_rows import export_row_checkpoint
        return export_row_checkpoint(checkpoint=checkpoint,output=output,foundation=resolved_model or model.name_or_path,
            config=adapter,tokenizer=tokenizer)
    targets = adapter.target_modules
    targets = [targets] if isinstance(targets, str) else list(targets)
    script = Path(__import__("tt_finetune").__file__).resolve().parent.parent / "blackhole_training" / "export_peft_adapter.py"
    command = [sys.executable, str(script), "--base-model", str(resolved_model or model.name_or_path),
               "--metadata-base-model", model.name_or_path, "--checkpoint", str(checkpoint),
               "--output", str(output), "--targets", *targets,
               "--adapter-type", adapter.adapter_type]
    precision=str(model.dtype if dtype is None else dtype).removeprefix('torch.')
    if precision in('fp32','float32'):
        command += ["--dtype","float32"]
    if model.revision:
        command += ["--model-revision", model.revision]
    if model.trust_remote_code:
        command += ["--trust-remote-code"]
    if model.attn_implementation:
        command += ["--attn-implementation", model.attn_implementation]
    if tokenizer is not None:
        settings = tokenizer.worker_loading_settings()
        command += ["--tokenizer-name-or-path", settings["tokenizer_name_or_path"],
                    "--tokenizer-trust-remote-code", str(settings["tokenizer_trust_remote_code"]).lower(),
                    "--tokenizer-use-fast", str(settings["tokenizer_use_fast"]).lower()]
        if settings["tokenizer_revision"]:
            command += ["--tokenizer-revision", settings["tokenizer_revision"]]
    if adapter.adapter_type == "lora":
        command += ["--rank", str(adapter.r), "--alpha", str(adapter.lora_alpha),
                    "--dropout", str(adapter.lora_dropout), "--bias", adapter.bias,
                    "--init-weights", json.dumps(adapter.init_lora_weights)]
        if adapter.use_rslora:
            command += ["--use-rslora"]
        if adapter.use_dora:
            command += ["--use-dora"]
        if adapter.lora_plus_lr_ratio is not None:
            command += ["--lora-plus-lr-ratio", str(adapter.lora_plus_lr_ratio)]
    else:
        feedforward = adapter.feedforward_modules
        command += ["--feedforward-modules", *([feedforward] if isinstance(feedforward, str) else feedforward),
                    "--init-ia3-weights", json.dumps(adapter.init_ia3_weights)]
    if adapter.modules_to_save:
        modules = adapter.modules_to_save
        command += ["--modules-to-save", *([modules] if isinstance(modules, str) else modules)]
    if adapter.layers_to_transform is not None:
        command += ["--layers-to-transform", *map(str, adapter.layers_to_transform)]
    if adapter.layers_pattern:
        command += ["--layers-pattern", adapter.layers_pattern]
    environment = os.environ.copy()
    environment.update(PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0", USE_TORCH_XLA="0")
    environment.pop("LD_PRELOAD", None)
    with Path(log).open("x") as stream:
        subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, close_fds=True)
    if not (Path(output) / "adapter_config.json").is_file():
        raise ValueError("Native training did not produce its standard PEFT export")



def completed_input_io_observations(report):
    """Expose input-I/O scope without overclaiming whole-invocation autonomy.

    Legacy runtime booleans describe the retained numerical command stream.
    The bounded-input runtime additionally supplies actual completed windows;
    their HOST ready/upload/completion boundaries must remain visible.
    """
    ring=report.get('input_window_transport',{})
    if not ring.get('enabled'):return {}
    launches=ring.get('launches');receipts=ring.get('receipts')
    if (type(launches)is not int or launches<1 or not isinstance(receipts,list)
            or len(receipts)!=launches):
        raise ValueError('Completed Native input I/O window receipts differ from actual launches')
    post_initial=max(0,launches-1)
    numerical=report['HOST_hardware_workload_submissions_during_execution']
    checkpoints=report.get('HOST_checkpoint_IO_callbacks',0)
    if any(type(value)is not int or value<0 for value in (numerical,checkpoints)):
        raise ValueError('Completed Native HOST participation observations must be exact counts')
    return dict(HOST_submissions=numerical+checkpoints+post_initial,
        HOST_submissions_scope='NUMERICAL_REGION_SUBMISSIONS_PLUS_CHECKPOINT_CALLBACKS_PLUS_POST_INITIAL_INPUT_READY_PUBLICATIONS',
        HOST_input_IO_windows=launches,HOST_input_IO_callbacks=post_initial,
        HOST_input_IO_boundaries_after_initial_launch=post_initial,
        invocation_launch_scope='DEVICE_OWNED_WINDOWS_WITH_EXPLICIT_COMPLETED_INPUT_IO',
        input_transport='BOUNDED_SOURCE_TYPED_INPUT_IO_V1',
        unrestricted_streaming=False,
        no_interstep_HOST_decisions=bool(report.get('no_interstep_HOST_decisions'))and post_initial==0,
        whole_invocation_device_owned_without_HOST_IO=(
            report.get('complete_step_one_launch')is True and numerical==0 and checkpoints==0 and post_initial==0),
        device_owned_between_explicit_input_IO=ring.get('device_owned_between_explicit_input_IO',False),
        input_IO_is_not_numerical_operation_dispatch=True)

def _verify_worker_runtime_preload(manifest, *, recording=None):
    """Require the exact runtime and its explicitly authorized dependencies."""
    expected = manifest["runtime"]["path"]
    if recording is not None:
        from .deferred_sdk import verify_group, verify_mapped
        from .worker import loaded_file_paths
        build = verify_group(recording["receipts"])["physical"]
        if build["runtime"] != recording["runtime"]:
            raise ValueError("Deferred physical build changed before admission")
        verify_mapped(build, loaded_file_paths())
        expected = build["runtime"]["path"]
    from tt_finetune.runtime.native_qualified_sdk_repairs import descriptor_for_container,verify_worker_environment
    verify_worker_environment(manifest)
    repair = descriptor_for_container(manifest) or manifest.get('request', {}).get('experimental_sdk_descriptor_repair')
    if repair is None:
        if os.environ.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR'):
            raise ValueError('Undeclared Native SDK descriptor repair cannot alter a saved Source authority')
    else:
        from tt_finetune.runtime.native_sdk_descriptor_repair import requested_identity, verify_binding, preload
        if requested_identity() != repair:
            raise ValueError('Actual Native SDK repair differs from source-bound request')
        verify_binding(repair, require_calls=False)
        expected = preload(expected, repair)
    from .cq_progress_preload import diagnostic_preload
    expected, _ = diagnostic_preload(expected, manifest["status"], os.environ)
    if os.environ.get("LD_PRELOAD") != expected:
        raise RuntimeError("Native worker must preload its exact runtime before SDK initialization")
    return build["sdk_libraries"] if recording is not None else None


def execute_prepared_training(*, binding, model, args, prepared_data, tokenizer,
                              steps, output, device, lease_descriptors, lease_paths,
                              runtime_environment=None,evaluation_inputs=None):
    """Execute within the existing isolated, supervised, leased device worker.

    Public callers use SFTTrainer. They do not load a DSO, manage a lease or
    provide these implementation details. Normal API selection is wired at the
    existing direct-backend boundary; this function adds no training engine.
    """
    import ctypes
    import torch

    from tt_finetune.runtime.native_completed_state import completed_state, save_checkpoint
    from tt_finetune.runtime.native_prepared_data import NativeDataContract
    from tt_finetune.runtime.native_training_program import prepare_training_program
    from .launch import launch_profile
    from .runtime import run_prepared_native_program

    started = time.perf_counter()
    binding.verify()
    binding_verified_ns = time.monotonic_ns()
    manifest = binding.manifest
    required = runtime_environment or manifest.get("required_environment", {})
    for name, expected in required.items():
        if os.environ.get(name) != expected:
            raise RuntimeError("Prepared Native worker runtime environment changed: " + name)
    worker_context=json.loads(os.environ.get('TT_FINETUNE_NATIVE_WORKER_CONTEXT','{}'))
    recording = worker_context.get("recording_request")
    sdk_contract = _verify_worker_runtime_preload(manifest, recording=recording)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    from tt_finetune.runtime.native_optional_diagnostics import enable_native_memory_reports
    memory_capture=enable_native_memory_reports(getattr(args,'profile_device_memory',False),output=output,
        runtime_mode=getattr(args,'runtime_mode','isolated'))
    audit_metrics={}
    progress=None
    preparation_clocks = worker_context.get('source_free_worker_clocks')
    if preparation_clocks is not None:
        preparation_clocks["worker_binding_verified"] = binding_verified_ns
    real_training = 'discarded_preparation_updates' not in worker_context
    observe_prelaunch_allocations = worker_context.get("observe_prelaunch_allocations") is True
    if observe_prelaunch_allocations and (not real_training
            or manifest.get("source_free_preparation") is not True
            or manifest.get("source_optimizer_updates") != 0
            or evaluation_inputs is not None):
        raise ValueError("Allocation observation requires a fresh Source-free invocation")
    requested_updates = steps if real_training else manifest['planned_optimizer_steps']
    finite_isolated_tape = (requested_updates == 24
                            and manifest.get('initial_optimizer_step', 0) == 0
                            and args.save_strategy == 'none' and args.eval_strategy == 'none'
                            and not getattr(args, 'audit_training_state', False)
                            and not args.profile_device_memory)
    isolated_24_updates = real_training and finite_isolated_tape
    bounded = manifest.get("execution_scope") == "bounded_resident_regions"
    benchmark_host_cpu = (3 if isolated_24_updates and not args.profile_product_boundaries
                          and not bounded else None)
    if real_training and benchmark_host_cpu is None and not observe_prelaunch_allocations:
        from tt_finetune.runtime.native_progress import progress_configuration
        progress=progress_configuration(output=output,initial=manifest.get('initial_optimizer_step',0),
            steps=steps,total=args.max_steps or manifest['planned_optimizer_steps'],logging_steps=args.logging_steps)
    from .planning import input_window_for_invocation
    input_metadata = getattr(prepared_data, 'metadata', None)
    original_ordinal = (input_metadata or {}).get('original_prelaunch_ordinal')
    # Verify the same input transport selected for the requested execution.
    # The saved Source prefix still bounds the compiler probe's update count.
    # The paged runtime already has HOST boundaries between completed regions.
    # Give its compiler probe and user invocation the same bounded input owners.
    input_policy = manifest.get('bounded_input_transport')
    if original_ordinal is not None or (finite_isolated_tape and not bounded):
        input_window_size = None
    elif bounded and input_policy is not None:
        input_window_size = input_policy['window_size']
    else:
        input_window_size = input_window_for_invocation(input_policy, steps=steps)
    retry = worker_context.get("observed_workspace_retry")
    runtime_contract = None
    if manifest.get("runtime_build") is not None:
        from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
        from .memory_policy import runtime_capabilities

        source = NativeRuntimeSource.packaged()
        source_manifest = source.manifest()
        from .stock_metadata_workspace import RESHAPE_CACHE_LIBRARIES

        runtime_contract = dict(runtime=manifest["runtime"], candidate_admitted=True,
            runtime_capabilities=runtime_capabilities(source_manifest,
                manifest["runtime_build"]["source_manifest_sha256"]),
            sdk_libraries={row["path"]: row["sha256"] for row in source_manifest["files"]
                if row["root"] == "runtime_root" and row["path"] in RESHAPE_CACHE_LIBRARIES})
        if recording is not None:
            runtime_contract.update(runtime=recording["runtime"], sdk_libraries=sdk_contract)
    program_identity = prepare_training_program(
        manifest["template"], steps=steps, output=output / "PROGRAM.json",
        committed_progress=progress,
        profile_phases=args.profile_product_boundaries,
        evaluation_inputs=evaluation_inputs,
        training_input_metadata=input_metadata,
        input_window_size=input_window_size,
        audit_initial_state=getattr(args,'audit_training_state',False),
        audit_first_gradient=getattr(args,'audit_training_state',False),
        benchmark_host_cpu=benchmark_host_cpu,
        compiler_probe_steps=worker_context.get('discarded_preparation_updates'),
        observed_workspace_retry=retry,
        frozen_lookup_profile=launch_profile(args),
        direct_training_only_smoke=worker_context.get("direct_training_only_smoke", False),
        runtime_contract=runtime_contract,
    )
    if preparation_clocks is not None:
        preparation_clocks["worker_invocation_program_prepared"] = time.monotonic_ns()
    approved = None
    runtime = manifest["runtime"]
    if recording is not None:
        from .recording_preparation import prepare_recording
        from tt_finetune.runtime.native_input_tape import NativeInputTape
        from tt_finetune.runtime.native_runtime_artifact import require_inherited_native_lease
        require_inherited_native_lease(lease_descriptors, lease_paths)
        if (not real_training or runtime_contract is None or retry is not None
                or not isinstance(prepared_data, NativeInputTape)
                or prepared_data.metadata != NativeInputTape(recording["inputs"]).metadata):
            raise ValueError("Deferred recording requires the invocation's verified finite tape")
        runtime = recording["runtime"]
        program_identity, approved = prepare_recording(
            directory=output / "recording", receipts=recording["receipts"], lane_root=recording["lane_root"],
            inputs=recording["inputs"], program=program_identity, steps=steps,
            input_semantics=manifest["input_semantics"], request_sha256=recording["request_sha256"])
        binding.verify()
        if prepared_data.metadata != NativeInputTape(recording["inputs"]).metadata:
            raise ValueError("Prepared input data changed during resource admission")
        if preparation_clocks is not None:
            preparation_clocks["worker_recording_verified"] = time.monotonic_ns()
    program = json.loads(Path(program_identity["path"]).read_text())
    contract = NativeDataContract.from_program(program, **manifest["input_semantics"])
    # This declared port remains for the literal numerical input ABI. The
    # device gather now binds the provider's ACTUAL IDs before launch. No
    # placeholder HOST embedding value is read or used as a model activation.
    from tt_finetune.runtime.native_input_tape import NativeInputTape, auxiliary_input_preparer
    isolated_tape = isinstance(prepared_data, NativeInputTape)
    prepare_auxiliary=auxiliary_input_preparer(program,contract)
    library = ctypes.CDLL(runtime["path"], mode=os.RTLD_NOW | os.RTLD_LOCAL)
    checkpoint_publisher=None
    if 'checkpoint_schedule'in program:
        from tt_finetune.runtime.native_checkpoint_policy import CheckpointPublisher
        checkpoint_publisher=CheckpointPublisher(directory=output,
            metadata=prepared_data.metadata,schedule=program['checkpoint_schedule'],
            layout=json.loads(Path(manifest['state_layout']['path']).read_text()),args=args,
            execution=dict(actual_executor='native_checkpoint_io_boundary',fallback=None,
                           binding=str(binding.path),runtime=runtime,program=program_identity,
                           numerical_acceptance=manifest['status']))
    with prepared_data.native_inputs(contract, steps=steps,
                                    auxiliary_inputs=prepare_auxiliary) as inputs:
        if isolated_tape:
            # The tape has opened and validated its physical frames. Its
            # provider owns those frames and has no callback to this plan.
            # The runtime independently loads and verifies the same identity.
            del program, prepare_auxiliary
        from .compiler_environment import parent_only_runtime_preload
        with parent_only_runtime_preload(library, runtime,
                receipt=output / 'COMPILER_CHILD_ENVIRONMENT.json'):
            if preparation_clocks is not None:
                preparation_clocks["worker_native_boundary_entered"] = time.monotonic_ns()
            result = run_prepared_native_program(
                library=library, runtime_identity=runtime, program_identity=program_identity,
                provider=inputs.provider, data_inputs=inputs, device=device,
                output_dir=output / "execution", lease_descriptors=lease_descriptors,
                lease_paths=lease_paths,
                checkpoint_publisher=checkpoint_publisher,
                approved_recording=approved, recording_libraries=sdk_contract,
                observe_prelaunch_allocations=observe_prelaunch_allocations,
            )

        if observe_prelaunch_allocations:
            return result

        if isolated_tape:
            payload = Path(program_identity["path"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != program_identity["sha256"]:
                raise ValueError("Native plan changed before completed-state verification")
            program = json.loads(payload)
            del payload
        layout = json.loads(Path(manifest["state_layout"]["path"]).read_text())
        state, losses, state_identity = completed_state(output / "execution", result,layout=layout,program=program)
        data_state = inputs.state_dict()
        token_counts = inputs.completed_token_counts()
        initial_step = manifest.get("initial_optimizer_step", 0)
        final_step = initial_step + steps
        checkpoint = output / "checkpoints" / "final_model.pth"
        execution = dict(actual_executor="native_device_owned" if result["complete_step_one_launch"]
                         else "native_bounded_resident_regions", fallback=None,
                         binding=str(binding.path), runtime=runtime,
                         program=program_identity, numerical_acceptance=manifest["status"],
                         complete_step_one_launch=result["complete_step_one_launch"],
                         HOST_submissions=(result["HOST_hardware_workload_submissions_during_execution"]
                             +result.get('HOST_checkpoint_IO_callbacks',0)),
                         HOST_numerical_submissions_during_device_execution=result["HOST_hardware_workload_submissions_during_execution"],
                         HOST_checkpoint_IO_callbacks=result.get('HOST_checkpoint_IO_callbacks',0),
                         HOST_ready_publications=result.get('HOST_launches'),
                         autonomy_scope=result.get('autonomy_scope','ORIGINAL_SCHEDULE'),
                         no_interstep_HOST_decisions=result.get('no_interstep_HOST_decisions'),
                         all_evolving_updates_complete=True,
                         selected_adapter=manifest["request"]["model"].get("selected_adapter_identity"))
        execution.update(completed_input_io_observations(result))
        if approved is not None:
            execution["approved_recording"] = approved
            execution["recording_placement"] = result["recording_placement"]
        if program.get("device_schedule", {}).get("command_storage_policy") == "HOST_STAGED_SINGLE_REGION_COMMANDS":
            from .memory_policy import paged_execution_receipt

            execution["verified_paged_execution"] = paged_execution_receipt(result)
        from tt_finetune.runtime.native_loss_ledger import checkpoint_microstep
        completed_microstep=checkpoint_microstep(data_state,optimizer_step=final_step)
        checkpoint_payload=save_checkpoint(checkpoint, optimizer_state=state, layout=layout, step=final_step,
                        epoch=data_state["cursor"]["epoch"],
                        save_optimizer_state=args.save_optimizer_state,
                        trainer_state=dict(prepared_data=data_state, micro_step=completed_microstep,
                                           batch_in_epoch=data_state["cursor"]["batch_cursor"],
                                           resident_optimizer_step=final_step),
                        execution=execution)
        if getattr(args,'audit_training_state',False):
            from tt_finetune.runtime.native_optional_diagnostics import completed_native_state_audit
            audit_metrics=completed_native_state_audit(state=state,payload=checkpoint_payload,
                checkpoint=checkpoint,program=program,state_identity=state_identity,
                initial_state_directory=output / "execution")
        # The checkpoint writer already made this payload. Do not retain its
        # additional state copies during the separate standard PEFT export.
        del checkpoint_payload, state
    if approved is not None:
        # The complete workspace history is durable in native_program_metrics.
        # It has been verified and no evaluation or exporter consumes it.
        # Avoid holding the SDK's allocation history and decoded module graph
        # while the isolated PEFT exporter opens the base weights.
        result.pop("physical_workspace", None)
        if "terminal_evaluation" not in program and "evaluation_schedule" not in program:
            program = {k: program[k] for k in ("native_gradient_checkpointing",) if k in program}
        from .deferred_sdk import release_preparation_heap
        release_preparation_heap()
    if real_training:
        adapter_directory = "token_rows" if model.adapter_config.adapter_type == "token_rows" else "peft_adapter"
        _export(model, tokenizer, checkpoint, output / adapter_directory, output / "export.log",
                resolved_model=manifest.get("resolved_model"), dtype=args.dtype)
    metrics = dict(status="completed", execution=execution, train_losses=losses,
                   optimizer_state_saved=args.save_optimizer_state,
                   optimizer_step=final_step, invocation_steps=steps,
                   prepared_data_state=data_state, physical_state=state_identity,
                   device_closed=result["device_closed"], checkpoint=str(checkpoint),
                   native_runtime_report=str(output / "execution/native_program_metrics.json"),
                   total_job_seconds=time.perf_counter() - started,
                   new_FULL_or_STRICT5_acceptance=False, clean_performance_acceptance=False)
    metrics.update(audit_metrics)
    if "native_gradient_checkpointing" in program:
        metrics["native_gradient_checkpointing"] = program["native_gradient_checkpointing"]
    if preparation_clocks is not None:
        metrics["source_free_worker_clocks"] = preparation_clocks
    if progress is not None:
        metrics['committed_training_progress']=result.get('committed_training_progress',{
            'enabled':False,'status':'NOT_OBSERVED_BY_SELECTED_RUNTIME'})
    if memory_capture is not None:
        from tt_finetune.runtime.native_optional_diagnostics import completed_native_memory_report
        metrics.setdefault('memory_accounting',{})['device_allocator']=completed_native_memory_report(
            memory_capture,result,runtime_report=metrics['native_runtime_report'])
    if checkpoint_publisher is not None:
        metrics['checkpoint_events']=checkpoint_publisher.published
        metrics['retained_periodic_checkpoints']=checkpoint_publisher.retained
    if 'terminal_evaluation'in program:
        from tt_finetune.runtime.native_evaluation import (
            completed_evaluation, completed_evaluation_events, verify_evaluation_tape,
        )
        inputs=verify_evaluation_tape(evaluation_inputs,program)
        evaluation = program["terminal_evaluation"]
        if "events" in evaluation:
            from .direct_evaluation import evaluation_recordings

            recordings = evaluation_recordings(evaluation)
            events = []
            for event in evaluation["events"]:
                recording = recordings[event.get("entry_body", evaluation["entry_body"])]
                frames = [dict(row, supervised_tokens=actual["supervised_tokens"])
                          for row, actual in zip(recording["frames"], evaluation["frames"], strict=True)]
                events.append(dict(event, frames=frames))
            expected = {"events": events}
            evaluated = completed_evaluation_events(output / "execution", result, expected)
        else:
            final = completed_evaluation(output/'execution',result)
            if final is None:raise ValueError('Native training omitted its requested held-out evaluation')
            evaluated = [dict(final, step=final_step, reason="end")]
        for event in evaluated:
            event.update(prepared_data_plan=inputs.get("prepared_data_plan"),
                         discarded_compiler_probe=inputs.get("discarded_compiler_probe", False))
        metrics["evaluation_events"] = evaluated
        if evaluated[-1]["step"] == final_step:
            metrics["final_validation_loss"] = evaluated[-1]["loss"]
    if 'evaluation_schedule'in program:
        from tt_finetune.runtime.native_evaluation import completed_evaluation_events,verify_evaluation_tape
        inputs=verify_evaluation_tape(evaluation_inputs,program)
        evaluated=completed_evaluation_events(output/'execution',result,program['evaluation_schedule'])
        for event in evaluated:
            event.update(prepared_data_plan=inputs.get('prepared_data_plan'),
                         discarded_compiler_probe=inputs.get('discarded_compiler_probe',False))
        metrics['evaluation_events']=evaluated
        if evaluated and evaluated[-1]['step']==final_step:metrics['final_validation_loss']=evaluated[-1]['loss']
    phase_rows = (result.get("device_phase_envelopes") or {}).get("steps", [])
    durations = [row.get("step_marker_envelope_ms", row.get("milliseconds")) for row in phase_rows]
    if (len(durations) == steps and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in durations)):
        metrics["step_seconds"] = [value / 1000 for value in durations]
        metrics["step_timing_scope"] = "DEVICE_FULL_STEP_BOUNDARY_ENVELOPES;DIAGNOSTIC_MARKERS_INCLUDED"
    mean = result.get("mean_ms_per_training_step_NOT_clean_benchmark")
    metrics.update(token_counts)
    if isinstance(mean, (int, float)) and mean > 0:
        metrics["diagnostic_mean_step_ms"] = mean
        metrics["diagnostic_useful_tokens_per_second"] = token_counts["useful_tokens"] / (steps * mean / 1000)
        metrics["diagnostic_physical_tokens_per_second"] = token_counts["physical_tokens"] / (steps * mean / 1000)
    with (output / "training_metrics.json").open("x") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")
    return metrics


def invocation_steps(backend, binding, stop_after, prepared_data=None):
    initial = binding.manifest.get("initial_optimizer_step", 0)
    maximum = backend.args.max_steps
    if maximum is None and prepared_data is not None:
        from tt_finetune.training_control import planned_optimizer_steps
        def batches(epoch):
            with prepared_data.batches(epoch=epoch) as cursor:
                return sum(1 for _ in cursor)
        maximum = planned_optimizer_steps(
            num_epochs=backend.args.num_train_epochs,
            accumulation=backend.args.gradient_accumulation_steps, max_steps=None,
            batches_per_epoch=0, epoch_batch_count=batches)
    if maximum is None:
        maximum = binding.manifest["planned_optimizer_steps"]
    if stop_after is not None:
        maximum = min(maximum, initial + stop_after)
    steps = maximum - initial
    if steps <= 0:
        raise ValueError("Native invocation has no remaining optimizer updates")
    return initial, maximum, steps


def train_from_backend(backend, *, binding, prepared_data, tokenizer, resume, stop_after):
    """Launch the existing Native program automatically, or enter its worker."""
    if not os.environ.get("TT_FINETUNE_NATIVE_WORKER_CONTEXT"):
        from tt_finetune.runtime.native_smoke import train_with_native_smoke
        return train_with_native_smoke(backend, binding=binding, prepared_data=prepared_data,
                                       tokenizer=tokenizer, resume=resume, stop_after=stop_after)
    context = json.loads(os.environ["TT_FINETUNE_NATIVE_WORKER_CONTEXT"])
    # The worker verifies the runtime before SDK load. Full binding verification
    # still runs before device execution in execute_prepared_training.
    initial = binding.manifest.get("initial_optimizer_step", 0)
    requested_resume = context.get("resume_checkpoint")
    if bool(resume) != bool(requested_resume):
        raise ValueError("Native compiler request and actual checkpoint generation differ")
    if resume and (str(resume) != str(requested_resume) or initial <= 0):
        raise ValueError("Native resume requires its actual compiled saved-state binding")
    initial, maximum, steps = invocation_steps(backend, binding, stop_after)
    if 'discarded_preparation_updates' in context:
        from tt_finetune.runtime.native_source_schedule import discarded_probe_steps
        steps=discarded_probe_steps(binding,prepared_data,preparation=True,
            resume=resume,stop_after=stop_after,declared=context['discarded_preparation_updates'])
        maximum=initial+steps
    output = Path(backend.args.output_dir).expanduser().absolute()
    metrics = execute_prepared_training(
        binding=binding, model=backend.model, args=backend.args,
        prepared_data=prepared_data, tokenizer=tokenizer,
        steps=steps, output=output, device=context["device"],
        lease_descriptors=context["lease_descriptors"], lease_paths=context["lease_paths"],
        runtime_environment=context.get("runtime_environment"),
        evaluation_inputs=context.get('evaluation_inputs'),
    )
    if context.get("observe_prelaunch_allocations") is True:
        return metrics
    return _result(backend, binding, metrics, initial=initial, maximum=maximum,
                   log_path=context["log_path"])


def _result(backend, binding, metrics, *, initial, maximum, log_path, write_reports=True,
            show_progress=True,result_output=None,show_training_progress=None):
    from blackhole_training import TTTrainResult
    output = Path(result_output if result_output is not None else backend.args.output_dir).expanduser().absolute()
    artifact_report = output / "NATIVE_ARTIFACTS.md"
    preflight = output / "NATIVE_BINDING.json"
    if write_reports:
        with artifact_report.open("x") as stream:
            stream.write("# Native training artifacts\n\n"
                         f"Execution: {metrics['execution']['actual_executor']}.\n\n"
                         f"Binding: `{binding.path}`.\n\n"
                         "Not new STRICT5/FULL or clean performance acceptance.\n")
        with preflight.open("x") as stream:
            json.dump(binding.manifest, stream, indent=2)
            stream.write("\n")
    from tt_finetune._terminal import current
    display = current()
    timings = metrics.get("step_seconds", [])
    if show_training_progress is None:show_training_progress=show_progress
    for step, loss in enumerate(metrics["train_losses"], initial + 1):
        if show_training_progress and (step % backend.args.logging_steps == 0 or step == maximum):
            elapsed = timings[step - initial - 1] if timings else None
            if display is not None:
                display.update(step, maximum, loss, elapsed)
                continue
            text = f"tt-finetune step {step}/{maximum} | loss {loss:.6f}"
            if elapsed is not None:
                text += f" | {elapsed * 1000:.1f}ms"
            print(text + " | Native", flush=True)
    if show_progress:
        for event in metrics.get('evaluation_events',()):
            if display is not None:
                display.eval(event["step"], event["loss"], event.get("seconds"))
                continue
            print(f"tt-finetune eval | step {event['step']} | loss {event['loss']:.6f} | "
                  f"{event['supervised_tokens']} targets | Native",flush=True)
    return TTTrainResult(
        run_name=backend.args.run_name or output.name, base_model=backend.model.name_or_path,
        output_dir=output, adapter_dir=output / ("token_rows"if backend.model.adapter_config.adapter_type=="token_rows"else"peft_adapter"),
        metrics_path=output / "training_metrics.json", artifact_report=artifact_report,
        run_log=Path(log_path), preflight_report=preflight,
        artifacts=dict(checkpoint=metrics["checkpoint"], execution="Native integration candidate"),
    )
