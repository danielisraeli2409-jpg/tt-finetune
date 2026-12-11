"""Bind original paged attention to a verified fresh compiler schedule."""

from .original_optimizer_loader import original_module

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from .structural import pin, read


BINDING = "original_direct_paged_binding"
COMPOSITION = "DIRECT_ORIGINAL_PAGED_COMPOSITION_V1"
RECORDING = "original_paged_recorded_Full"
PASSED = ("original_paged_rectangular_output_rows", "original_paged_forward_mask_cache")
CATALOG = Path(__file__).resolve().parent / "resources/normalization/original-v3-contracts.json"
KNOWN_SCOPE = {
    "eac2a756fb49da45ef321d9f13b8bdc03cdcd241d65b2e5e3a1fae0a8dfe1587": {
        "metadata": "2942b77effe29e5ee7cbed044b6b99d4776f5fd2eda4653d8523ed36cbdf1e18",
        "complete_FlatBuffer": "80416e607273f416a3d0562e33769fbb5d4fb1881dfc810d5c279ff982fd7ca1",
        "historical_dram_unreserved_end": 4276519680,
        "consumer_ports": "bd85bdfc17dbe089566a33f7d581d8f3fef71dc6ad8f80555350ddfbfec288b1",
        "attention_rosters": dict(zip(PASSED, (
            "f7cb2ec7c535a6a185510531bfad80a534abf4c247eeb3a44bdea1ea7f0e9471",
            "552fe018c4abb47121cd77704222453651ba527681798ab75cd59f264bdb05c4"), strict=True)),
    },
}


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _metadata(value):
    if isinstance(value, dict):
        return {key: _metadata(item) for key, item in value.items() if key not in ("debug_info", "loc_info")}
    return [_metadata(item) for item in value] if isinstance(value, list) else value


def selected_scope(program, recurrence, *, steps):
    """Use the original complete cohort against verified Direct witnesses."""
    from .normalization import qualified_private_input_policy

    if (program.get("original_finite_streamed_reset_horizon") is not True
            or recurrence["prefix"] != 1 or recurrence["period"] != 1
            or recurrence["symbolic_updates"] < recurrence["prefix"] + 3 * recurrence["period"]
            or recurrence["verified_operand_joins"] <= 0):
        return set(), None
    selected, scope = qualified_private_input_policy(
        program, steps=steps, initial_optimizer_step=0, source_observations=recurrence["symbolic_updates"])
    if scope is None or scope.get(RECORDING, {}).get("image_sha256") not in KNOWN_SCOPE:
        return set(), None
    return selected, scope[RECORDING]


def _alias_pointer(raw):
    def u32(index):
        return struct.unpack_from("<I", raw, index)[0]

    def field(table, slot):
        vtable = table - struct.unpack_from("<i", raw, table)[0]
        return table + struct.unpack_from("<H", raw, vtable + slot)[0]

    def offset(index):
        return index + u32(index)

    root = offset(4)
    body = offset(offset(field(root, 14)) + 4)
    outputs = offset(field(body, 8))
    ops = offset(field(body, 10))
    creator = offset(field(offset(ops + 8), 6))
    tensor = offset(field(creator, 18))
    if u32(outputs) != 2 or tensor != offset(outputs+4) or tensor != offset(outputs+8):
        raise ValueError("Original paged creator lost its single aliased output")
    return tensor


def _consumer_ports(program, module, expected):
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    layouts = {row["label"]: row for row in program["layouts"]}
    documents = {}
    first, cycle = "first", program["variant_schedule"]["cycle"][0]["block"]
    for name in (first, cycle):
        owners, consumers = {}, defaultdict(list)
        instructions = program["blocks"][name]
        for index, operation in enumerate(instructions):
            if operation.get("binary_id") != module["image"]["binary_id"] or operation["kind"] != "submit":
                continue
            if (operation["program"] != 0 or operation["inputs"] or len(operation["outputs"]) != 2
                    or len(set(operation["outputs"])) != 1 or operation["outputs"][0] in owners):
                raise ValueError("Original paged creator changed its actual owner topology")
            owners[operation["outputs"][0]] = index
        for index, operation in enumerate(instructions):
            if any(index != owners[cell] for cell in set(operation["outputs"]) & owners.keys()):
                raise ValueError("Original paged creator has another writer")
            for cell in set(operation["inputs"]) & owners.keys():
                if index <= owners[cell] or operation["kind"] != "toLayout" or operation["retain_option"] != 1:
                    raise ValueError("Original paged creator changed its actual consumer")
                layout = layouts[operation["layout"]]
                item = modules[layout["binary_id"]]
                key = item["path"], item["sha256"]
                if key not in documents:
                    if pin(item["path"]) != item:
                        raise ValueError("Original paged consumer metadata changed")
                    documents[key] = read(item["path"])
                consumers[cell].append(documents[key]["programs"][layout["program"]]["inputs"][layout["port"]]["desc"])
        if _digest([consumers[cell] for cell in owners]) != expected:
            raise ValueError("Original paged creator did not reproduce every typed consumer")


def _decode(image, tool, schema, directory):
    subprocess.run([tool, "--json", "--strict-json", "--defaults-json", "--size-prefixed",
                    "-o", directory, schema, "--", image], check=True, capture_output=True)
    return read(Path(directory) / Path(image).with_suffix(".json").name)


def _decoded_payload(image, tool, schema):
    with TemporaryDirectory() as scratch:
        decoded = _decode(image, tool, schema, scratch)
    del decoded["mlir"]["source"]
    for operation in decoded["programs"][0]["operations"]:
        del operation["debug_info"], operation["loc_info"]
    return decoded


def _leased_system_descriptor(descriptor, tool):
    from re import findall
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    raw = Path(descriptor["path"]).read_bytes()
    if sha256(raw).hexdigest() != descriptor["sha256"]:
        raise ValueError("Original paged compiler system descriptor changed")
    source = NativeRuntimeSource.packaged()
    header, = (row for row in source.manifest()["files"]
               if row["path"].endswith("/system_desc_bfbs_generated.h"))
    content = source._file(header).read_bytes()
    if len(content) != header["bytes"] or sha256(content).hexdigest() != header["sha256"]:
        raise ValueError("Original paged system descriptor schema changed")
    array = content.decode().split("static const uint8_t bfbsData[", 1)[1].split("};", 1)[0]
    length, data = array.split("] = {", 1)
    schema_bytes = bytes(int(value, 16) for value in findall(r"0x[0-9a-fA-F]{2}", data))
    if len(schema_bytes) != int(length) or schema_bytes[4:8] != b"BFBS":
        raise ValueError("Invalid packaged paged system descriptor schema")
    with TemporaryDirectory() as scratch:
        schema = Path(scratch) / "system_desc.bfbs"
        schema.write_bytes(schema_bytes)
        data = Path(scratch) / "leased.ttsys"
        data.write_bytes(raw)
        return _decode(data, tool, schema, scratch)["system_desc"]


def _check_creator_payload(image, tool, schema, expected, compiler_descriptor):
    payload = _decoded_payload(image, tool, schema)
    if _digest(payload) == expected["complete_FlatBuffer"]:
        return None
    if compiler_descriptor is None:
        raise ValueError("Original paged creator did not reproduce its complete raw numerical payload")
    system = payload["system_desc"]
    if system != _leased_system_descriptor(compiler_descriptor, tool):
        raise ValueError("Original paged creator disagrees with the leased compiler system descriptor")
    chip, = system["chip_descs"]
    endpoint = chip["dram_unreserved_end"]
    if not chip["dram_unreserved_base"] < endpoint <= chip["dram_channel_size"]:
        raise ValueError("Original paged creator has an invalid compiled DRAM endpoint")
    # Compare the existing signed payload with its historical endpoint. The
    # real FlatBuffer and the live allocator budgets stay intact.
    chip["dram_unreserved_end"] = expected["historical_dram_unreserved_end"]
    if _digest(payload) != expected["complete_FlatBuffer"]:
        raise ValueError("Original paged creator did not reproduce its complete raw numerical payload")
    return {"descriptor": compiler_descriptor, "dram_unreserved_end": endpoint}


def qualify_creator(program, historical, *, directory, normalization, compiler_descriptor=None):
    """Verify the actual raw creator, preserving independent original identity."""
    from .normalization import resources, save
    from tt_finetune.runtime.native_literal_constants import source_creator_census

    expected = KNOWN_SCOPE[historical["image_sha256"]]
    sites = source_creator_census(program)["unprotected_record_HOST_creation_sites"]
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    matches = []
    for site in sites:
        if site["kind"] != "FullOp" or site["program"] != 0 or site["operation"] != historical["operation"]:
            continue
        module = modules[site["binary"]]
        item = module["metadata"]
        if pin(item["path"]) != item:
            raise ValueError("Original paged creator metadata changed")
        if _digest(_metadata(read(item["path"]))) == expected["metadata"]:
            matches.append((site, module))
    if len(matches) != 1:
        raise ValueError("Expected exactly one qualified paged creator")
    site, module = matches[0]
    image = module["image"]
    raw = Path(image["path"]).read_bytes()
    if sha256(raw).hexdigest() != image["sha256"]:
        raise ValueError("Original paged creator executable changed")
    directory.mkdir()
    root, tools, _ = resources(directory)
    tool, schema = pin(tools / "flatc"), pin(root / "schema.bfbs")
    compiled_dram = _check_creator_payload(image["path"], tool["path"], schema["path"],
                                           expected, compiler_descriptor)
    _consumer_ports(program, module, expected["consumer_ports"])
    proof = dict(historical_recording=historical, actual_site=site, actual_module=module,
                 signed_payload=expected["complete_FlatBuffer"], shared_output_table_offset=_alias_pointer(raw),
                 original_catalog=pin(CATALOG), schema=schema, decoder=tool,
                 normalization=pin(normalization), normalized_variants=program["ABI_variant_proofs"])
    if compiled_dram is not None:
        proof["compiled_dram"] = compiled_dram
    result = directory/"DIRECT_PAGED_CREATOR.json"
    save(result, proof)
    return dict(historical, image_sha256=image["sha256"]), pin(result)


def verified_recording(program, *, require_literal_link=True):
    """Return the original record only when the actual Direct binding still holds."""
    from tt_finetune.runtime.native_literal_constants import source_creator_census

    item = program[BINDING]
    if pin(item["path"]) != item:
        raise ValueError("Original paged creator proof changed")
    proof = read(item["path"])
    historical = proof["historical_recording"]
    expected = KNOWN_SCOPE[historical["image_sha256"]]
    scopes = read(CATALOG)["original_complete_normalization_scopes"]
    files = read(CATALOG.with_name("manifest.json"))["files"]
    if (proof["original_catalog"] != pin(CATALOG) or pin(proof["schema"]["path"]) != proof["schema"]
            or proof["schema"]["sha256"] != files["schema.bfbs"]["sha256"]
            or pin(proof["decoder"]["path"]) != proof["decoder"]
            or proof["decoder"]["sha256"] != files["flatc"]["sha256"]
            or pin(proof["normalization"]["path"]) != proof["normalization"]
            or proof["normalized_variants"] != program["ABI_variant_proofs"]
            or any(pin(item["path"]) != item for item in proof["normalized_variants"])
            or proof["signed_payload"] != expected["complete_FlatBuffer"]
            or not any(row["geometry"] == program["geometry"] and row.get(RECORDING) == historical for row in scopes)):
        raise ValueError("Original paged capability scope changed")
    site, module = proof["actual_site"], proof["actual_module"]
    image = module["image"]
    actual = [row for row in program["modules"] if row["image"]["binary_id"] == site["binary"]]
    raw = Path(image["path"]).read_bytes()
    metadata = module["metadata"]
    if (actual != [module] or sha256(raw).hexdigest() != image["sha256"] or pin(metadata["path"]) != metadata
            or _digest(_metadata(read(metadata["path"]))) != expected["metadata"]
            or _alias_pointer(raw) != proof["shared_output_table_offset"]):
        raise ValueError("Original paged actual creator proof changed")
    if require_literal_link:
        expected_marker = dict(historical, image_sha256=image["sha256"], site=site)
        if (program["source_HOST_creation_lowering"][RECORDING] != expected_marker
                or source_creator_census(program)["unprotected_record_HOST_creation_sites"] != [site]):
            raise ValueError("Original paged creator is not the sole retained literal site")
        compiled_dram = proof.get("compiled_dram")
        if _check_creator_payload(image["path"], proof["decoder"]["path"], proof["schema"]["path"],
                                  expected, (compiled_dram or {}).get("descriptor")) != compiled_dram:
            raise ValueError("Original paged creator's pinned decoder did not reproduce its payload")
        _consumer_ports(program, module, expected["consumer_ports"])
    return historical


def verify_direct_paged_binding(program):
    """Return the complete independently validated compiler-side receipt."""
    verified_recording(program)
    return read(program[BINDING]["path"])


def verify_attention_roster(name, changes, historical):
    """Check exact signed before/after module semantics, independently of raw locations."""
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    semantics = original_module('prepare_packed_window_candidate_663').semantics

    pairs = []
    for match in changes:
        modules = []
        for field in ("original", "candidate"):
            module = match[field]
            image, metadata = module["image"], module["metadata"]
            if pin(image["path"])["sha256"] != image["sha256"] or pin(metadata["path"]) != metadata:
                raise ValueError("Original paged attention executable or descriptor changed")
            modules.append(semantics(read(metadata["path"])))
        pairs.append(_digest(signed_json(modules)))
    if _digest(signed_json(sorted(pairs))) != KNOWN_SCOPE[historical["image_sha256"]]["attention_rosters"][name]:
        raise ValueError("Original paged attention changed its qualified semantic roster: " + name)


def verify_composition(program, record):
    """Verify original transforms and their fresh sealed ancestry."""
    from .normalization import verify_prefix
    from .optimization import checked_reference

    historical = verified_recording(program, require_literal_link=False)
    pass_names = tuple(row["pass_name"] for row in record["selections"])
    if (pass_names != PASSED or program.get("experimental_attention_output_rows") is not True
            or program.get("attention_output_rows_contract") != "RECTANGULAR_COMPLETE_OUTPUT_ROWS_UNCHANGED_ORDER_V1"):
        raise ValueError("Original paged attention composition changed order or placement contract")
    parent = read(checked_reference(read(checked_reference(record["input"])["path"])["program"])["path"])
    if (parent.get(BINDING) != program[BINDING]
            or verified_recording(parent) != historical or
            parent["direct_placement_scope"] != program["direct_placement_scope"]):
        raise ValueError("Original paged composition lost its fresh phase/creator inputs")
    normalization = read(read(parent[BINDING]["path"])["normalization"]["path"])
    if (normalization["status"] != "ORIGINAL_NORMALIZED_PREPARATION_HOST_READY;NATIVE_TRAINING_PENDING"
            or normalization["parent"] != parent["original_program"]):
        raise ValueError("Original paged normalization lost its exact typed ancestor")
    before = read(checked_reference(normalization["parent"])["path"])
    raw = {module["image"]["binary_id"]: module for module in before["modules"]}
    variants = {read(item["path"])["variant"]["sha256"]: item for item in parent["ABI_variant_proofs"]}
    normalized = {int(binary): ports for binary, ports in normalization["selected_ports_by_binary"].items()}
    relocated = {recipe["source_module"]["image"]["binary_id"]: recipe["source_module"]
                 for recipe in parent["initializers"].values() if "literal_module_proof" in recipe}
    verified, groups = set(), set()
    for module in parent["modules"]:
        binary = module["image"]["binary_id"]
        if binary not in normalized:
            continue
        # The literal linker may produce a wrapper whose exact input is the
        # normalized image. Verification resolves that wrapper separately.
        original_variant = module if module["image"]["sha256"] in variants else relocated.get(binary)
        if original_variant is None or original_variant["image"]["sha256"] not in variants:
            raise ValueError("Original paged logical module lost its exact normalized image")
        item = variants[original_variant["image"]["sha256"]]
        key = item["sha256"], raw[binary]["image"]["path"], raw[binary]["metadata"]["sha256"], tuple(normalized[binary])
        if key not in groups:
            if ([row["port"] for row in read(item["path"])["selected_ports"]] != normalized[binary]
                    or verify_prefix(original_variant, item) != raw[binary]):
                raise ValueError("Original paged logical module failed its normalized image proof")
            groups.add(key)
        verified.add(binary)
    if verified != normalized.keys():
        raise ValueError("Original paged logical plan dropped a qualified normalized instance")
    first_input = read(record["input"]["path"])["program"]
    for index, row in enumerate(record["selections"]):
        report = read(checked_reference(row["result"])["path"])
        if index == 0:
            if (report["parent_run"] != record["input"]
                    or report["all_instructions_bindings_initializers_and_retirement_points_unchanged"] is not True
                    or report["no_numerical_operation_or_order_change"] is not True):
                raise ValueError("Original paged rectangular proof changed")
            key = "changed"
        else:
            if (report["original_program"] != first_input
                    or report["all_non_module_plan_bytes_identical"] is not True
                    or report["module_inverse_exact"] is not True):
                raise ValueError("Original paged mask proof changed")
            key = "changes"
        verify_attention_roster(row["pass_name"], report[key], historical)
        first_input = checked_reference(report["program"])
    if read(checked_reference(record["output"])["path"])["program"] != first_input:
        raise ValueError("Original paged composition changed its final program")
    return True
