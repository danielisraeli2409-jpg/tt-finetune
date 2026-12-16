"""Reuse the original optimizer output independently of Fit's physical binding."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import time

from .structural import pin, read


# These wrappers run outside the numerical worker. Their effects on that worker
# are represented by its complete input and compile options. A worker that
# actually imported one is ineligible for the relocation below.
_PHYSICAL_HANDOFF = frozenset({
    "native_engine:assembly.py", "native_engine:bindings.py",
    "native_engine:bind_paged_main_plan13404.py",
    "native_engine:memory_policy.py", "native_engine:numerical_preparation.py",
    "native_engine:original_backward_mask_cache.py",
    "native_engine:original_bounded_state_transfer.py",
    "native_engine:original_frozen_lookup.py",
    "native_engine:original_staged_command_pressure.py",
    "native_engine:source_prefix_initialization.py",
    "native_engine:source_prefix_metadata_cache13100.py",
    "native_engine:training.py",
    "native_engine:worker.py",
    "native_engine:resources/original-bounded-state-transfer.json",
    "native_engine:resources/original_command_storage.json",
    "native_engine:resources/original-staged-command-pressure.json",
    "package:tt_finetune/runtime/native_kernel_variants.py",
    "package:tt_finetune/runtime/native_training_program.py",
})


def _physical_handoff(key):
    return key in _PHYSICAL_HANDOFF or key.startswith(
        "native_engine:resources/original-bounded-source-prefix/")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _verified(item):
    if pin(item["path"]) != item:
        raise ValueError("Numerical preparation dependency changed: " + item["path"])
    return read(item["path"])


_LOCAL_PROOF_ROOTS = frozenset({
    "ABI_variant_proofs", "original_program", "experimental_qualified_scalar_constant_placement",
    "scalar_module", "modules",
})


def _program_identity(program, *, compilation=None):
    """Normalize artifact paths while preserving Source and external dependencies."""
    relocated = {}

    def local_artifact(identity):
        location = Path(identity["path"]).resolve(strict=True)
        key = location, identity["sha256"]
        if key in relocated:
            if relocated[key] is None:
                raise ValueError("Cyclic compiler artifact ancestry")
            return relocated[key]
        if pin(location)["sha256"] != identity["sha256"]:
            raise ValueError("Relocated numerical artifact changed: " + str(location))
        relocated[key] = None
        verified = (_digest(project(read(location), local_proof=True))
                    if location.suffix == ".json" else identity["sha256"])
        relocated[key] = verified
        return verified

    def project(value, fields=(), *, scalar=False, local_proof=False):
        if isinstance(value, list):
            return [project(row, (*fields, "[]"), scalar=scalar, local_proof=local_proof)
                    for row in value]
        if not isinstance(value, dict):
            return value
        identity = {"path", "sha256"} <= value.keys()
        root = fields[0] if fields else None
        if compilation is not None:
            local_proof = (local_proof or root in _LOCAL_PROOF_ROOTS
                           or (root == "initializers" and fields[-1] in ("literal_module_proof", "source_module"))
                           or (root == "source_HOST_creation_lowering" and fields[-1] == "source_module"))
            if identity and local_proof:
                location = Path(value["path"]).absolute()
                if (location.is_relative_to(compilation / "lowered")
                        or location.is_relative_to(compilation / "metadata")):
                    actual = location.resolve(strict=True)
                    if not (actual.is_relative_to(compilation / "lowered")
                            or actual.is_relative_to(compilation / "metadata")):
                        raise ValueError("Numerical preparation artifact left its compiler directory")
                    content = {key: project(item, (*fields, key), local_proof=True)
                               for key, item in value.items() if key not in ("path", "sha256")}
                    return dict(content, sha256=local_artifact(value))
                # Preserve the exact pins to recorded Source and historical
                # qualification outside this invocation's generated files.
                return value
        module = fields in (("modules", "[]", "metadata"), ("modules", "[]", "image"))
        lookup = fields == ("experimental_device_frozen_lookup", "binding")
        phase = fields == ("experimental_owned_forward", "phase_plan")
        counter = fields and fields[0] == "scalar_module"
        stable_creator_metadata = (
            len(fields) == 6 and fields[0] == "source_HOST_creation_lowering"
            and fields[2:] == ("protected_cached_HOST_creation_sites", "[]", "source_module", "metadata")
        )
        if identity and (module or lookup or phase or counter or stable_creator_metadata or scalar):
            content = dict(value)
            path = content.pop("path")
            if pin(path)["sha256"] != content["sha256"]:
                raise ValueError("Relocated numerical artifact changed: " + path)
            if fields == ("scalar_module", "qualified_component") or (scalar and fields[-1:] == ("module",)):
                # The counter component and its definition are sealed JSON
                # documents whose own fields contain relocated artifact pins.
                content["sha256"] = _digest(project(read(path), ("counter_definition",), scalar=True))
            return content
        return {k: project(v, (*fields, k), scalar=scalar, local_proof=local_proof)
                for k, v in value.items()}

    return _digest(project(program))


def contract(program, *, source_files, runtime, metadata_helper, compile_options, isolated_runtime,
             compilation):
    return dict(schema="NATIVE_NUMERICAL_PREPARATION_V2",
                input=_program_identity(program, compilation=compilation),
                compiler_options=compile_options, runtime_sha256=runtime["sha256"],
                metadata_helper_sha256=metadata_helper["sha256"], isolated_runtime=isolated_runtime,
                sources={key: value for key, value in source_files.items() if not _physical_handoff(key)})


def _check_worker_dependencies(selection):
    for item in selection["implementation_sources"]:
        path = Path(item["path"])
        native = next((p for p in path.parents if p.name == "native_engine"), None)
        if native is not None and _physical_handoff(f"native_engine:{path.relative_to(native).as_posix()}"):
            return False
        package = next((p for p in path.parents if p.name == "tt_finetune"), None)
        if package is not None and _physical_handoff(f"package:{path.relative_to(package.parent).as_posix()}"):
            return False
        if pin(path)["sha256"] != item["sha256"]:
            raise ValueError("Original numerical implementation changed: " + str(path))
    for row in selection["commands"]:
        for field in ("source", "proof_runner"):
            if field in row and pin(row[field]["path"]) != row[field]:
                raise ValueError("Original numerical command dependency changed")
    return True


@contextmanager
def _entry(cache, key):
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / (key + ".lock")).open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        yield cache / (key + ".json")


def _existing_receipt(selection_pin, selection):
    """Find the original independent replay for these exact, pinned artifacts."""
    from . import optimization_continuity as verifier

    before = _verified(selection["input"])["program"]
    after = _verified(selection["output"])["program"]
    key = hashlib.sha256(verifier._canonical(dict(
        input=before["sha256"], output=after["sha256"], selection=selection_pin["sha256"],
        verifier=pin(verifier.__file__)["sha256"], implementations=selection["implementation_sources"]
    )).encode()).hexdigest()
    return Path(selection_pin["path"]).parent / "continuity" / (key + ".json")


def _reuse(entry, current_contract):
    record = read(entry)
    if record["contract"] != current_contract:
        raise ValueError("Numerical preparation cache identity changed")
    original = _verified(record["input"])
    compilation = Path(record["input"]["path"]).resolve(strict=True).parents[2]
    if _program_identity(original, compilation=compilation) != current_contract["input"]:
        raise ValueError("Numerical preparation cache input changed")
    result = _verified(record["output"])
    selection_pin = result["original_optimization_composition"]
    selection = _verified(selection_pin)
    if not _check_worker_dependencies(selection):
        return None, "worker_depends_on_physical_handoff"
    if not _existing_receipt(selection_pin, selection).is_file():
        return None, "independent_composition_receipt_missing"
    # The original numerical composition verifier still hashes the artifacts
    # and checks the existing receipt. Every physical delta is verified later
    # by the same verifier on the complete candidate.
    from . import optimization_continuity as verifier

    # Validate the independent replay of the optimizer output. The full
    # verifier also checks later physical overlays, such as stock retirement.
    # They belong to the new invocation and are verified again before launch.
    receipt = _existing_receipt(selection_pin, selection)
    proof = read(receipt)
    expected = hashlib.sha256(verifier._projection(result).encode()).hexdigest()
    if (proof.get("identity") != receipt.stem or proof.get("selection") != selection_pin
            or proof.get("exact_original_runtime_program") is not True
            or proof.get("projection_sha256") != expected
            or proof.get("module_count") != len(result["modules"])):
        raise ValueError("Independent original numerical composition receipt changed")
    return result, "verified_original_numerical_composition"


def _publish(entry, identity, source, output):
    record = dict(contract=identity, input=pin(source), output=pin(output))
    pending = entry.with_suffix(".pending")
    pending.write_text(json.dumps(record, sort_keys=True) + "\n")
    pending.replace(entry)


def prepare(program, *, directory, cache, source_files, runtime, metadata_helper,
            compile_options, isolated_runtime, preparation_execution):
    from .optimization import optimize_original_program

    started = time.monotonic()
    identity = contract(program, source_files=source_files, runtime=runtime,
                        metadata_helper=metadata_helper, compile_options=compile_options,
                        isolated_runtime=isolated_runtime, compilation=directory.parent.parent.resolve())
    key = _digest(identity)
    with _entry(cache, key) as entry:
        result, reason = (None, "no_matching_numerical_identity")
        if entry.is_file():
            try:
                result, reason = _reuse(entry, identity)
            except FileNotFoundError:
                result, reason = None, "previous_artifact_unavailable"
        hit = result is not None
        if not hit:
            result = optimize_original_program(program, directory=directory, runtime=runtime,
                metadata_helper=metadata_helper, isolated_runtime=isolated_runtime,
                preparation_execution=preparation_execution)
            output = directory / "passes/OUTPUT.json"
            source = directory / "INPUT.json"
            if source.is_file() and output.is_file():
                _publish(entry, identity, source, output)
        else:
            directory.mkdir()
        (directory / "NUMERICAL_PREPARATION.json").write_text(json.dumps(dict(
            identity=key, cache_hit=hit, reason=reason, seconds=time.monotonic()-started,
            numerical_only=True, physical_validation_required=True), indent=2) + "\n")
    return result


def _read_direct_link(entry, contract):
    from .direct_graph_cache import _artifact_dependencies
    from .planning import verify_direct_attention_images, verify_direct_placement

    record = read(entry)
    if (record["contract"] != contract
            or _program_identity(_verified(record["input"])) != contract["input"]):
        raise ValueError("Cached direct link input does not match the current compiler request")
    program = _verified(record["output"])
    # Keep the original image, ownership and composition checks before fresh
    # physical placement. The input tape and physical plans are never cached here.
    pins = {}
    _artifact_dependencies(program, pins)
    composition = program.get("original_optimization_composition")
    if composition is not None:
        selection = _verified(composition)
        _artifact_dependencies(selection, pins)
        for name in ("input", "output"):
            binding = _verified(selection[name])
            _artifact_dependencies(binding, pins)
    for path, digest in pins.items():
        if pin(path)["sha256"] != digest:
            raise ValueError("Cached direct link dependency changed: " + path)
    owner = program["experimental_owned_forward"]
    phases = read(owner["phase_plan"]["path"])["phase_partitions"]
    digest = verify_direct_placement(program, phases, {name: program["blocks"][name] for name in phases})
    verify_direct_attention_images(program, digest)
    return program


def prepare_direct(program, recurrence, *, directory, steps, tools, profile, cache, phase_timings,
                   allow_original_paged=False, compiler_descriptor=None):
    """Cache the typed Source-free link with the same atomic preparation store."""
    from functools import partial

    from tt_finetune.text_data.core import atomic_file
    from .direct_placement import link_direct_program

    link = partial(link_direct_program, program, recurrence, directory=directory, steps=steps,
                   tools=tools, profile=profile, phase_timings=phase_timings,
                   allow_original_paged=allow_original_paged, compiler_descriptor=compiler_descriptor)
    if cache is None:
        phase_timings.update(optimized_program_cache_hit=False,
                             optimized_program_cache_reason="external_model_code")
        return link()

    started = time.monotonic()
    graph = dict(cache["contract"])
    # Retention can alter numerical owners. That effect is already represented
    # by the complete typed compiler input rather than the available-byte count.
    graph.pop("retention_allocator")
    from . import attention_rng_row_indices, sfpu_attention_mask_selection

    identity = dict(schema="DIRECT_OPTIMIZED_LOGICAL_PROGRAM_V2", graph=graph,
                    input=_program_identity(program), block_order=list(program["blocks"]),
                    recurrence=recurrence, steps=steps, tools=tools,
                    fp32_stochastic_mask_link=pin(sfpu_attention_mask_selection.__file__)["sha256"],
                    fp32_stochastic_mask_indices=pin(attention_rng_row_indices.__file__)["sha256"])
    if allow_original_paged:
        identity["allow_original_paged"] = True
    root = directory / "optimized-logical"
    with _entry(Path(cache["path"]).with_name("direct-linked-programs"), _digest(identity)) as entry:
        result, reason = None, "no_matching_numerical_identity"
        if entry.is_file():
            try:
                result, reason = _read_direct_link(entry, identity), "verified_optimized_logical_program"
            except FileNotFoundError:
                reason = "previous_artifact_unavailable"
        phase_timings.update(optimized_program_cache_hit=result is not None,
                             optimized_program_cache_reason=reason,
                             optimized_program_cache_lookup_seconds=time.monotonic() - started)
        if result is not None:
            return result
        source, output = root / "INPUT.json", root / "OUTPUT.json"
        started = time.monotonic()
        with atomic_file(source, overwrite=False) as stream:
            json.dump(program, stream, separators=(",", ":"), allow_nan=False)
        input_seconds = time.monotonic() - started
        result = link()
        started = time.monotonic()
        with atomic_file(output, overwrite=False) as stream:
            json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        _publish(entry, identity, source, output)
        phase_timings["optimized_program_cache_publish_seconds"] = input_seconds + time.monotonic() - started
        return result
