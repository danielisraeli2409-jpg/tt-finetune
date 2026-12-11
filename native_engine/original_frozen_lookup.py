"""Bind the original 12763 read-only frozen matrix owner to finite Fit."""

import hashlib
import json
import os
from pathlib import Path
import sys

from .original_optimizer_loader import original_module, original_scope
from .structural import pin, read

PROOF = "original_frozen_lookup_sharing"
POLICY = "experimental_shared_frozen_lookup_table"
FROZEN = "experimental_device_frozen_lookup"
INITIALIZED_OWNER = "direct_initialized_tiled_frozen_owner"
DIRECT_CAPABILITY = "original_direct_initialized_frozen_lookup_v1"
FIRST_UPLOAD_CAPABILITY = "original_direct_prestaged_frozen_lookup_v1"
FIRST_UPLOAD_POLICY = "original_direct_prestaged_frozen_lookup"


def write_binding(path, *, geometry, steps, shape, matrix, byte_offset=0, source_gather_checked=False):
    """Write the original device lookup manifest for an exact BF16 table slice."""
    vocab, width = shape
    manifest = dict(input_producer_contract="original_frozen_lookup_four_port_v1",
        expected_output_layout=dict(dtype="BF16"), geometry=geometry, steps=steps,
        BF16_weight_slice=dict(rows=vocab, columns=width, bytes=vocab * width * 2,
            logical_row_bytes=width * 2, byte_offset=byte_offset, row_major=True),
        all_prepared_gather_bytes_equal_original_input_authority=source_gather_checked,
        matrix_storage=matrix,
        matrix_conversion="EXACT_EXISTING_lookup_tensor_TO_BFLOAT16_AT_PREPARATION",
        original_checkpoint_unchanged=True)
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return dict(contract="RAW_NORMALIZED_TOKEN_IDS_TO_FROZEN_BF16_LOOKUP_V1", binding=pin(path))


def _owner_graph(program):
    # The original census reads these typed execution and value tables. Output
    # observations, allocator cuts and the invocation's step count can differ.
    fields = (FROZEN, "blocks", "initializers", "layouts", "modules", "variant_schedule")
    return hashlib.sha256(json.dumps(
        {key: program[key] for key in fields}, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()


def _has_original_matrix_upload(program, lookup):
    matrix = lookup["matrix_storage"]
    slots = {
        op["outputs"][0] for op in program["blocks"]["initialization"]
        if op["kind"] in ("create_owned_host", "create_borrowed_host")
        and program["initializers"][op["initializer"]].get("sha256") == matrix["sha256"]
        and op["bytes"] == lookup["BF16_weight_slice"]["bytes"]
    }
    layouts = {row["label"]: row for row in program["layouts"]}
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    for op in program["blocks"]["first"]:
        if op["kind"] == "submit":
            slots.difference_update(op["inputs"])
            slots.difference_update(op["outputs"])
        if not slots:
            return False
        if op["kind"] != "toLayout" or op["retain_option"] != 1 or not slots.intersection(op["inputs"]):
            continue
        port = layouts[op["layout"]]
        metadata = modules[port["binary_id"]]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Original frozen matrix input layout changed")
        description = read(metadata["path"])["programs"][port["program"]]["inputs"][port["port"]]["desc"]
        memory = description["layout"]["memory_desc"]
        if (memory["tile_shape"] == {"x": 32, "y": 32}
                and memory["storage_type"] == "Device" and memory["data_type"] == "BFloat16"
                and memory.get("memory_config") == {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"}):
            return True
    return False


def direct_lookup_upload(program, lookup):
    """Resolve the same immutable packed slice at its original upload boundary."""
    if ('direct_placement_scope' not in program
            or lookup['matrix_storage'] != program['CPU_initializer_source']):
        return None
    matrix = lookup['BF16_weight_slice']
    extent, offset = matrix['bytes'], matrix['byte_offset']
    shape = [matrix['rows'], matrix['columns']]
    if (type(offset) is not int or offset < 0 or extent != shape[0] * shape[1] * 2
            or matrix['logical_row_bytes'] != shape[1] * 2):
        return None
    blocks = program['blocks']
    sequence = blocks['initialization']
    creators = {}
    for op in sequence:
        if (op['kind'] not in ('create_owned_host', 'create_borrowed_host') or op['inputs']
                or len(op['outputs']) != 1 or op.get('dynamic_role') is not None
                or op.get('data_type_enum') != 2 or op.get('itemsize') != 2
                or op.get('shape') != shape or op.get('stride') != [shape[1], 1]
                or op['bytes'] != extent):
            continue
        recipe = program['initializers'][op['initializer']]
        if (recipe['kind'] == 'CPU_creator_segment' and recipe['bytes'] == extent
                and recipe['offset'] == offset
                and recipe['origin'] == 'ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS'):
            creators[op['outputs'][0]] = op
    layouts = {row['label']: row for row in program['layouts']}
    modules = {row['image']['binary_id']: row['metadata'] for row in program['modules']}
    matches = []
    stages = ('initialization', 'first') if program.get(FIRST_UPLOAD_POLICY) is True else ('initialization',)
    for block in stages:
        for index, op in enumerate(blocks[block]):
            if (op['kind'] != 'toLayout' or op['retain_option'] != 1
                    or len(op['inputs']) != 1 or len(op['outputs']) != 1 or op['inputs'][0] not in creators):
                continue
            layout = layouts[op['layout']]
            metadata = modules[layout['binary_id']]
            if pin(metadata['path']) != metadata:
                raise ValueError("Original frozen matrix layout changed")
            desc = read(metadata['path'])['programs'][layout['program']]['inputs'][layout['port']]['desc']
            memory = desc['layout']['memory_desc']
            if (desc['shape'] == desc['local_shape'] == shape and desc['mesh_shape'] == [1, 1]
                    and desc['shard_status'] == 'Unsharded' and memory == dict(
                        tile_shape=dict(x=32, y=32), storage_type='Device', data_type='BFloat16',
                        memory_config=dict(buffer_type='DRAM', tensor_memory_layout='Interleaved'))):
                matches.append((block, index, op, creators[op['inputs'][0]], desc))
    if len(matches) != 1:
        return None
    block, index, op, creator, desc = matches[0]
    device, = op['outputs']
    host, = creator['outputs']
    writers = [(block, site) for block, operations in program['blocks'].items()
               for site, event in enumerate(operations) if device in event['outputs']]
    if (writers != [(block, index)] or device not in program['completion_keep_cells']['first']
            or any(device not in row['completion_keep_cells'] for row in program['variant_schedule']['cycle'])
            or any(host in event['inputs'] and event != op
                   for operations in program['blocks'].values() for event in operations)
            or any({host, device} & {binding.get('source'), binding['destination']}
                   for row in program['variant_schedule']['cycle']
                   for field in ('entry_bindings', 'bindings', 'final_bindings') for binding in row[field])):
        return None
    if block == 'first':
        first = blocks['first']
        if (any(device in event['inputs'] for event in sequence)
                or any(device in event['inputs'] for event in first[:index])
                or not any(device in event['inputs'] and event['kind'] == 'submit' for event in first[index + 1:])):
            return None
    return block, index, op, creator, desc


def prepare(program, *, directory, source_root, profile, runtime_contract=None):
    """Run the original writer proof before publishing a selectable binding."""
    schedule = program["device_schedule"]
    supports_sharing = (schedule["mode"] == "full_step_resident"
                        or (schedule["mode"] == "bounded_resident_regions"
                            and schedule.get("command_storage_policy") ==
                                "HOST_STAGED_SINGLE_REGION_COMMANDS"))
    if (FROZEN not in program or program.get("trace_replay") is not False
            or program.get("no_physical_alias_or_readonly_credit") is not True
            or program["schema"] != "experimental_compact_training_program_variants_v3"
            or not supports_sharing
            or program.get("initial_optimizer_step", 0) != 0
            or program["variant_schedule"]["startup"] or len(program["variant_schedule"]["cycle"]) != 1
            or any(key in program for key in ("geometry_variants", "input_window_variants",
                   "source_execution_variants", "evaluation_schedule", "terminal_evaluation",
                   "experimental_epoch_disjoint_reset_targets", "experimental_compiled_workspace_offsets",
                   "source_evolving_module_input", POLICY))):
        return program
    lookup_pin = program[FROZEN]["binding"]
    if pin(lookup_pin["path"]) != lookup_pin:
        raise ValueError("Original lookup input proof changed")
    lookup = read(lookup_pin["path"])
    matrix = lookup["BF16_weight_slice"]
    if (matrix.get("row_major") is not True or matrix["rows"] % 32
            or matrix["columns"] % 32 or matrix["bytes"] % (8 * 2048)):
        return program
    if 'direct_placement_scope' in program:
        capabilities = (runtime_contract or {}).get('runtime_capabilities', ())
        site = direct_lookup_upload(program, lookup)
        if (DIRECT_CAPABILITY not in capabilities or site is None
                or (site[0] == 'first' and FIRST_UPLOAD_CAPABILITY not in capabilities)):
            return program
    elif (lookup.get("all_prepared_gather_bytes_equal_original_input_authority") is not True
            or matrix["byte_offset"] != 0 or not _has_original_matrix_upload(program, lookup)):
        return program
    from .launch import supervise

    directory.mkdir()
    parent = directory / "INPUT.json"
    parent.write_text(json.dumps(program, indent=2) + "\n")
    environment = dict(os.environ)
    for name in ("LD_PRELOAD", "TT_VISIBLE_DEVICES", "TT_METAL_VISIBLE_DEVICES"):
        environment.pop(name, None)
    roots = [str(Path(__file__).resolve().parents[1])]
    if "original_optimizer_resources" not in program:
        roots.append(str(source_root))
    roots.append(environment.get("PYTHONPATH", ""))
    environment.update(
        PYTHONPATH=os.pathsep.join(root for root in roots if root), PYTHONSAFEPATH="1",
        PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0", USE_TORCH_XLA="0",
        XLA_REGISTER_INSTALLED_PLUGINS="0",
    )
    proof = directory / "ORIGINAL_FROZEN_LOOKUP.json"
    status = supervise(
        [sys.executable, "-B", "-m", __name__, str(parent), str(proof)],
        environment=environment, descriptors=(), job=directory, lane=None, profile=profile,
    )
    if status:
        raise RuntimeError(f"Original frozen lookup proof failed. See {directory / 'runtime.log'}")
    if not proof.is_file():
        return program
    return dict(program, **{PROOF: pin(proof)})


def _recorded_workspace_sharing(template, program):
    from .interval_workspace import fixed_workspace_plan
    from .optimization_continuity import _retry_keys, verify_retirement_failure_template

    placement = fixed_workspace_plan(program["experimental_compiled_workspace_offsets"])
    snapshot = placement.get("source_snapshot")
    if snapshot is None:
        return None
    for name in reversed(_retry_keys(template)):
        retry = template[name]
        report = retry["failed_prelaunch_report"]
        if pin(report["path"]) != report:
            raise ValueError("Original workspace observation changed")
        failure = read(report["path"])
        if failure.get("allocator_failure_snapshot") != snapshot:
            continue
        verify_retirement_failure_template(failure, retry["prior_template"])
        invocation = failure["prepared_program_worker"]["program"]
        if (failure["status"] != "FAILED" or failure["device_close_failure_owners_quarantined"]
                or pin(snapshot["path"]) != snapshot
                or pin(invocation["path"])["sha256"] != invocation["sha256"]):
            raise ValueError("Original placement lost its exact measured invocation")
        measured = read(invocation["path"])
        if POLICY not in measured:
            return None
        proof = measured[PROOF]
        if pin(proof["path"]) != proof:
            raise ValueError("Original measured frozen lookup proof changed")
        recorded = read(proof["path"])
        if (recorded["owner_graph_sha256"] != _owner_graph(program)
                or recorded["owner_graph_sha256"] != _owner_graph(measured)
                or recorded["policy"] != measured[POLICY]):
            raise ValueError("Original fixed workspace observed a different shared frozen owner")
        return proof, recorded
    return None


def bind_invocation(template, program, *, directory=None, profile=None):
    """Install the original exception after normal I/O and state planning."""
    if (PROOF not in template or any(key in program for key in (
            "checkpoint_schedule", "evaluation_schedule", "terminal_evaluation"))):
        return
    measured_sharing = None
    if "experimental_compiled_workspace_offsets" in program:
        # Fixed offsets keep the allocator context that was actually measured.
        # Plans without a matching shared-owner observation keep the old scope.
        measured_sharing = _recorded_workspace_sharing(template, program)
        if measured_sharing is None:
            return
    ring = program.get("public_input_transport")
    if ring is not None:
        recording = template.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
        if recording is None:
            return
        schedule = program["device_schedule"]
        admitted = schedule.get("bounded_input_transport", {})
        if (schedule["mode"] != "bounded_resident_regions"
                or schedule.get("command_storage_policy") != "HOST_STAGED_SINGLE_REGION_COMMANDS"
                or ring["contract"] != "BOUNDED_SOURCE_TYPED_INPUT_IO_V1"
                or admitted.get("contract") != ring["contract"]
                or admitted.get("window_size") != ring["window_size"]
                or ring.get("explicit_completed_update_input_IO") is not True
                or ring.get("original_source_and_RNG_unchanged") is not True):
            raise ValueError("Original paged frozen lookup needs the selected input window contract")
        # The runtime verifies exact warm input words after rebinding the
        # gather to the shared matrix. Window refills only update input owners.
    proof = template[PROOF]
    if pin(proof["path"]) != proof:
        raise ValueError("Original frozen lookup selection changed")
    recorded = read(proof["path"])
    if measured_sharing is not None:
        proof, observed = measured_sharing
        if observed["policy"] != recorded["policy"] or observed["selector"] != recorded["selector"]:
            raise ValueError("Original fixed workspace selected a different frozen lookup policy")
        program[PROOF] = proof
        recorded = observed
    owner_graph = _owner_graph(program)
    if recorded["owner_graph_sha256"] != owner_graph:
        from .optimization_continuity import _retry_keys, _verify_retirement_retries

        # Physical preparation can change the typed owner graph. Reuse the
        # original writer census on that exact graph after proving its lineage.
        if directory is None or owner_graph != _owner_graph(template) or not _retry_keys(template):
            raise ValueError("Original frozen lookup selection belongs to a different owner graph")
        ancestor = _verify_retirement_retries(template, template["original_optimization_composition"])
        if _owner_graph(ancestor) != recorded["owner_graph_sha256"]:
            raise ValueError("Original frozen lookup selection does not belong to the retry ancestor")
        selector = recorded["selector"]
        if pin(selector["path"]) != selector:
            raise ValueError("Original frozen lookup selector changed")
        selected = prepare({key: value for key, value in program.items() if key != PROOF},
                           directory=directory, source_root=Path(selector["path"]).parent,
                           profile=profile or {})
        if PROOF not in selected:
            raise ValueError("Original frozen lookup writer proof did not survive physical preparation")
        proof = selected[PROOF]
        checked = read(proof["path"])
        if (checked["owner_graph_sha256"] != owner_graph or checked["policy"] != recorded["policy"]
                or checked["selector"] != selector):
            raise ValueError("Original frozen lookup changed after physical preparation")
        program[PROOF] = proof
        recorded = checked
    program[POLICY] = recorded["policy"]
    program["no_physical_alias_or_readonly_credit"] = False


def verify_physical_sharing(program, result):
    """Use the original shared-memory run's physical receipt checks."""
    if PROOF not in program or POLICY not in program:
        return
    shared = result["shared_source_exact_frozen_lookup"]
    if (shared["enabled"] is not True or shared["actual_released_physical_bytes"] <= 0
            or shared["actual_original_first_input_bytes_exact"] <= 0
            or shared["shared_owner_retained_until_lookup_destruction"] is not True
            or shared["training_HOST_work_or_numerical_math_added"] is not False):
        raise ValueError("Original frozen lookup sharing did not prove its actual physical extent and words")
    for field in ("source_cpu_cell", "source_device_cell", "source_words_sha256"):
        if shared[field] != program[POLICY][field]:
            raise ValueError("Actual frozen lookup shared a different original owner")


def _exact_slice_digest(storage, *, offset, extent):
    remaining = extent
    digest = hashlib.sha256()
    with Path(storage['path']).open('rb') as stream:
        stream.seek(offset)
        while remaining:
            data = stream.read(min(remaining, 4 << 20))
            if not data:
                raise ValueError("Original initialized frozen lookup CPU slice is truncated")
            digest.update(data)
            remaining -= len(data)
    return digest.hexdigest()


def _run_direct_initialized(original, output):
    analysis = original_module("plan_readonly_constant_staging12760")
    literal = original_module("literal_aligned_CPU_values11771")

    lookup_pin = original[FROZEN]['binding']
    if pin(lookup_pin['path']) != lookup_pin:
        raise ValueError("Original initialized lookup input changed")
    lookup = read(lookup_pin['path'])
    site = direct_lookup_upload(original, lookup)
    if site is None:
        return
    block, index, op, creator, descriptor = site
    storage = lookup['matrix_storage']
    if pin(storage['path']) != storage:
        raise ValueError("Original initialized lookup CPU backing changed")
    matrix = lookup['BF16_weight_slice']
    words = _exact_slice_digest(storage, offset=matrix['byte_offset'], extent=matrix['bytes'])
    if words != original['initializers'][creator['initializer']]['sha256']:
        raise ValueError("Original frozen lookup and initialized raw words differ")
    # The existing writer census traces initialization and all actual step
    # bodies, but only reports conversions in their numerical bodies. Give it
    # one unused observation of the same typed immutable literal. The actual
    # initialization conversion and every original write remain in the proof.
    observed_cell, = op['outputs']
    event_index = index
    view = original
    if block == 'initialization':
        observed_cell = max(original['cell_labels']) + 1
        observed = dict(op, outputs=[observed_cell])
        view = dict(original, blocks={**original['blocks'], 'first': [observed, *original['blocks']['first']]})
        event_index = 0
    report = analysis.census(view)
    literal_key = analysis.digest(literal.aligned_literal_key(original, creator))
    matching = [row for row in report['all_readonly_conversions']
                if row['block'] == 'first' and row['event'] == event_index and row['output_cell'] == observed_cell
                and row['literal_words_key'] == literal_key and row['descriptor'] == descriptor]
    if len(matching) != 1:
        return
    placement = dict(conversion_event=index, matrix_storage=storage,
                     byte_offset=matrix['byte_offset'], bytes=matrix['bytes'])
    if block == 'first':
        placement['conversion_block'] = block
    policy = dict(contract='SOURCE_EXACT_READONLY_FROZEN_TILED_LOOKUP_V1',
        source_device_cell=op['outputs'][0], source_cpu_cell=op['inputs'][0],
        source_initializer=creator['initializer'], source_words_sha256=words,
        all_unknown_writes_remain_conservative=True, original_numerical_operations_unchanged=True,
        **{INITIALIZED_OWNER: placement})
    with output.open("x") as stream:
        json.dump(dict(owner_graph_sha256=_owner_graph(original), policy=policy,
                       matched_source=matching[0], selector=pin(analysis.census.__code__.co_filename)),
                  stream, indent=2)
        stream.write("\n")


def _run_original(parent, output):
    if not __debug__:
        raise RuntimeError("Original frozen lookup proof requires Python assertions")
    identity = pin(parent)
    original = read(parent)
    for module in original["modules"]:
        metadata = module["metadata"]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Original frozen lookup writer metadata changed")
    if 'direct_placement_scope' in original:
        with original_scope(original.get("original_optimizer_resources")):
            _run_direct_initialized(original, output)
        if pin(parent) != identity:
            raise ValueError("Original initialized lookup proof input changed")
        return
    from prepare_shared_frozen_lookup_binding12763 import candidate

    try:
        result, match, lookup = candidate({"program": identity})
    except AssertionError as error:
        if (len(error.args) == 1 and isinstance(error.args[0], tuple)
                and error.args[0][0] == "NO_UNIQUE_SOURCE_EXACT_READONLY_FROZEN_MATRIX"):
            return
        raise
    site = match["conversion"]
    if site["retain_option"] != 1 or site["source_cell"] in {
            cell for op in original["blocks"]["first"][:site["event"]] if op["kind"] == "submit"
            for cell in op["inputs"] + op["outputs"]}:
        return
    policy = result.pop(POLICY)
    result["no_physical_alias_or_readonly_credit"] = original["no_physical_alias_or_readonly_credit"]
    if result != original or pin(parent) != identity or lookup != original[FROZEN]["binding"]:
        raise ValueError("Original frozen lookup proof changed unrelated ownership or execution")
    with output.open("x") as stream:
        json.dump(dict(owner_graph_sha256=_owner_graph(original), policy=policy, matched_source=match,
                       selector=pin(Path(candidate.__code__.co_filename).resolve())), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    _run_original(*(Path(path).resolve() for path in sys.argv[1:]))
