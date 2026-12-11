"""Keep original planner evidence bound to its exact runtime source."""

from hashlib import sha256
import json


DIRECT_PAGED_CAPABILITY = "direct_original_paged_fixed_owners_v1"


_CORE = "native_paged_commands_core13407.cpp"
_SETTER = b"    tt_owned_phase_workspace_set_offset_plan(offsets.dump().c_str());\n"
# Historical Fit215 publishes the already measured arena and rethrows the
# original setter failure. It does not change the successfully recorded path.
_SETTER_WITH_WITNESS = (
    b"    try{tt_owned_phase_workspace_set_offset_plan(offsets.dump().c_str());}\n"
    b'    catch(...){std::cerr<<"OWNED_SEGMENT_RESERVATIONS "<<tt_owned_phase_workspace_summary()<<"\\n";throw;}\n'
)

# This exact verified runtime adds optional reset, lookup and allocation
# contracts. Its ordinary Tile32 reset, phi transfer, and completion ABI
# is compatible with the retained preparation recorded by the old runtime.
_RETAINED_PREPARATION_MANIFEST = "e48d4959af2c243840f2626d6da42eb92a2175e02b37222e3079a404f8cd647a"
_RETAINED_COMPATIBLE_MANIFEST = "c956ea60690ef62a5588db3fcc1a73df771f95aaa30629d7c4c8df85e91c71b6"


def matches_retained_preparation_runtime(program, runtime_contract, qualified_manifest_sha256):
    """Use original retained preparation only with the unchanged runtime ABI."""
    if matches_original_runtime(runtime_contract, qualified_manifest_sha256):
        return True
    if (qualified_manifest_sha256 != _RETAINED_PREPARATION_MANIFEST
            or (runtime_contract or {}).get("candidate_admitted") is not True):
        return False
    schedule = program["variant_schedule"]
    mode = program.get("device_schedule", {}).get("mode")
    epoch = program.get("experimental_epoch_disjoint_reset_targets", {})
    adaptive = program.get("experimental_adaptive_L1_workspace", {})
    retained = bool(
        program["trace_replay"] is False and program.get("initial_optimizer_step", 0) == 0
        and mode in (None, "full_step_resident")
        and not schedule["startup"] and len(schedule["cycle"]) == 1
        and schedule["cycle"][0]["dynamic_scalar"]
        and not epoch.get("original_row_major_reset_transport")
        and not adaptive.get("minimum_routed_L1_bytes_per_core")
        and not any(key in program for key in (
            "experimental_compact_source_identity_resets", "experimental_finite_frozen_lookup",
            "experimental_report_final_domain_allocations", "geometry_variants",
            "input_window_variants", "source_execution_variants", "terminal_evaluation",
            "evaluation_schedule", "checkpoint_schedule"))
    )
    return retained and _matches_preparation_scope(program, runtime_contract)


def _avoids_dram_matmul_cb_selector(program):
    # The added selector can only change a stock Matmul/Linear factory for
    # F32 x BF16 -> F32. Check the signed executable metadata, including the
    # same auxiliary modules the runtime loads for counters and initializers.
    # Unknown schema, ops or descriptors cannot certify non-applicability.
    from hashlib import file_digest
    from pathlib import Path

    schema = "ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d"
    examined_non_matmul_ops = {
        "ArangeOp", "ConcatOp", "ConcatenateHeadsOp", "DeallocateOp", "EltwiseBinaryOp",
        "EltwiseBinaryCompositeOp", "EltwiseBinaryCompositeScalarOp", "EltwiseTernaryWhereOp",
        "EltwiseUnaryOp", "EmptyOp", "FullOp", "GenericOp", "GetDeviceOp", "LoadCachedOp",
        "NamedFullOp", "PadOp", "PermuteOp", "ReductionOp", "RepeatInterleaveOp", "RepeatOp",
        "ReshapeOp", "RMSNormOp", "RotaryEmbeddingOp", "ScaledDotProductAttentionOp",
        "SliceOp", "ToLayoutOp", "TransposeOp", "TypecastOp",
    }

    def metadata_without_candidates(row):
        image, metadata = row["image"], row["metadata"]
        with Path(image["path"]).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != image["sha256"]:
                return False
        payload = Path(metadata["path"]).read_bytes()
        if sha256(payload).hexdigest() != metadata["sha256"]:
            return False
        document = json.loads(payload)
        if document["schema_hash"] != schema or not document["programs"]:
            return False
        for function in document["programs"]:
            for operation in function["operations"]:
                kind = operation["type_type"]
                args = operation["type"]
                if not isinstance(args, dict):
                    return False
                if kind in examined_non_matmul_ops:
                    if (kind == "EltwiseBinaryCompositeOp" and args.get("type") != "Pow"
                            or kind == "EltwiseBinaryCompositeScalarOp" and args.get("type") != "PowScalar"):
                        return False
                    continue
                if kind not in ("MatmulOp", "LinearOp"):
                    return False
                dtype = []
                for port in ("a", "b", "out"):
                    desc = args[port]["desc"]
                    shape = desc["shape"]
                    if not shape or not all(type(d) is int and d > 0 for d in shape):
                        return False
                    value = desc["layout"]["memory_desc"]["data_type"]
                    if value not in ("Float32", "BFloat16"):
                        return False
                    dtype.append(value)
                # A stock factory may infer the output dtype before its final
                # layout conversion. Disqualify any mixed operands regardless.
                if dtype[:2] == ["Float32", "BFloat16"]:
                    return False
        return True

    try:
        binary_rows = list(program["modules"])
        if not binary_rows:
            return False
        scalar = program["scalar_module"]["definition"]["reusable_variant"]
        binary_rows.append(dict(image=scalar["binary"], metadata=scalar["metadata"]))
        prefix = program.get("experimental_device_prefix_initializers")
        if prefix is not None:
            binary_rows.extend(prefix["modules"])
        binary_rows.extend(row["source_module"] for row in program["initializers"].values()
                           if "source_module" in row)
        unique = {(row["image"]["path"], row["metadata"]["path"], row["image"]["sha256"],
                   row["metadata"]["sha256"]): row for row in binary_rows}
        return all(metadata_without_candidates(row) for row in unique.values())
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _manifest_row(row):
    # Preserve all unrelated manifest bytes and its recorded file ordering.
    return b"\n".join(b"    " + line for line in json.dumps(row, indent=2, sort_keys=True).encode().splitlines())


def matches_original_runtime(runtime_contract, qualified_manifest_sha256):
    """Check exact identity, or undo only the original offset witness publisher."""
    actual = (runtime_contract or {}).get("source_manifest_sha256")
    if not isinstance(actual, str) or not actual:
        return False
    if actual == qualified_manifest_sha256:
        return True

    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    source = NativeRuntimeSource.packaged()
    manifest = (source.bundle / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != actual:
        return False
    rows = [row for row in json.loads(manifest)["files"]
            if row["root"] == "native_source" and row["path"] == _CORE]
    if len(rows) != 1:
        return False
    row = rows[0]
    core = source._file(row).read_bytes()
    if (len(core) != row["bytes"] or sha256(core).hexdigest() != row["sha256"]
            or core.count(_SETTER_WITH_WITNESS) != 1 or _SETTER in core):
        return False
    original = core.replace(_SETTER_WITH_WITNESS, _SETTER, 1)
    entry = _manifest_row(row)
    if manifest.count(entry) != 1:
        return False
    original_entry = _manifest_row(dict(row, bytes=len(original), sha256=sha256(original).hexdigest()))
    original_manifest = manifest.replace(entry, original_entry, 1)
    return sha256(original_manifest).hexdigest() == qualified_manifest_sha256


def _matches_preparation_scope(program, runtime_contract):
    """Check reviewed physical additions within the caller's original scope."""
    if (runtime_contract or {}).get("candidate_admitted") is not True:
        return False
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    source = NativeRuntimeSource.packaged()
    manifest = (source.bundle / "manifest.json").read_bytes()
    identity = sha256(manifest).hexdigest()
    if identity != runtime_contract.get("source_manifest_sha256"):
        return False
    if identity == _RETAINED_COMPATIBLE_MANIFEST:
        return True
    matmul_cb_manifest = "6f7ca50b36ccfbddf2c796e4b568edea6a569ab869a4a4d1d77de369424eea15"
    dense_reset_manifest = "89ba60d3f640337694e2dc579af840b0fdb54af8fbe49b1aff18a48abb94c0fa"
    if identity not in (matmul_cb_manifest, dense_reset_manifest):
        # This version adds only the pre-allocation command check to the
        # reviewed dense-reset core. A fitting Full seal and every bounded
        # seal still call the original SDK allocator. A rejected Full seal
        # retires its descriptor without a training submission.
        command_core = dict(path=_CORE, root="native_source", bytes=468919,
                            sha256="b0890a4ffec44223ee7d9f7b2470b8bfcd3b15fd42eb602a718feefcc8d17bd9")
        entry = _manifest_row(command_core)
        if manifest.count(entry) != 1:
            return False
        payload = source._file(command_core).read_bytes()
        if len(payload) != command_core["bytes"] or sha256(payload).hexdigest() != command_core["sha256"]:
            return False
        prior = _manifest_row(dict(command_core, bytes=463815,
                                  sha256="04e0595942d1d893e74fa8c9e81826e44034bb98eeae124ca30a66d9a11df033"))
        if sha256(manifest.replace(entry, prior, 1)).hexdigest() != dense_reset_manifest:
            return False
    return _avoids_dram_matmul_cb_selector(program)


def matches_recorded_paged_runtime(program, runtime_contract, recording):
    """Keep compatible runtime reuse inside the signed recorded paging scope."""
    from pathlib import Path

    from .structural import pin
    from .original_staged_command_pressure import PAGED

    if recording is None or (runtime_contract or {}).get("candidate_admitted") is not True:
        return False
    authority = recording["runtime_source_manifest_sha256"]
    capabilities = runtime_contract.get("runtime_capabilities", ())
    if PAGED in capabilities and matches_original_runtime(runtime_contract, authority):
        return True

    if "original_direct_paged_binding" in program:
        from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

        from .original_direct_paged import verify_direct_paged_binding

        source = NativeRuntimeSource.packaged()
        manifest = (source.bundle / "manifest.json").read_bytes()
        runtime = runtime_contract.get("runtime") or {}
        if (DIRECT_PAGED_CAPABILITY not in capabilities
                or DIRECT_PAGED_CAPABILITY not in json.loads(manifest)["runtime_capabilities"]
                or sha256(manifest).hexdigest() != runtime_contract.get("source_manifest_sha256")
                or "bounded_source_input_windows_v1" not in capabilities
                or not runtime.get("path") or runtime.get("sha256") != pin(runtime["path"])["sha256"]
                or program.get("device_schedule", {}).get("mode") not in (None, "bounded_resident_regions")
                or program.get("trace_replay") is not False or program.get("initial_optimizer_step", 0) != 0
                or program["variant_schedule"]["startup"] or len(program["variant_schedule"]["cycle"]) != 1
                or any(key in program for key in (
                    "geometry_variants", "input_window_variants", "source_execution_variants",
                    "evaluation_schedule", "terminal_evaluation", "checkpoint_schedule",
                    "experimental_epoch_disjoint_reset_targets", "experimental_compact_source_identity_resets"))):
            return False
        proof = verify_direct_paged_binding(program)
        return proof["historical_recording"]["runtime_source_manifest_sha256"] == authority

    # The reviewed candidate preserves the original paged SDK command,
    # ownership and completion ABI. No general paging capability is granted.
    original = "96cc905aed4b9b2382d17279d1e26e84c8b102b21d39b2f027143358f51ad84c"
    if (authority != original
            or program.get("device_schedule", {}).get("mode") not in (None, "bounded_resident_regions")
            or "bounded_source_input_windows_v1" not in capabilities
            or program.get("trace_replay") is not False
            or program.get("initial_optimizer_step", 0) != 0
            or any(key in program for key in (
                "geometry_variants", "input_window_variants", "source_execution_variants",
                "evaluation_schedule", "terminal_evaluation", "checkpoint_schedule",
                "experimental_epoch_disjoint_reset_targets", "experimental_compact_source_identity_resets",
                "experimental_finite_frozen_lookup", "experimental_report_final_domain_allocations"))
            or program.get("experimental_adaptive_L1_workspace", {}).get("minimum_routed_L1_bytes_per_core")):
        return False

    # Reuse the existing typed authority. The literal owner and ordered
    # instruction/image rosters still reproduce through their original checks.
    catalog = Path(__file__).with_name("resources") / "normalization" / "original-v3-contracts.json"
    scopes = json.loads(catalog.read_text())["original_complete_normalization_scopes"]
    signature = {key: value for key, value in recording.items() if key != "site"}
    matched = any(scope["geometry"] == program["geometry"]
                  and scope.get("original_paged_recorded_Full") == signature for scope in scopes)
    return matched and _matches_preparation_scope(program, runtime_contract)
