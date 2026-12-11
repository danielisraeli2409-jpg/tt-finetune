"""Prove fixed startup ports and recurrent completion variants of phased input dropout."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def _tensor_ids(value):
    if isinstance(value, list):
        for item in value:
            yield from _tensor_ids(item)
    elif isinstance(value, dict):
        if "global_id" in value:
            yield value["global_id"]
        else:
            for item in value.values():
                yield from _tensor_ids(item)


def _program(region, cache):
    module = region["module"]
    path = Path(module["metadata"]["path"])
    key = (str(path), module["metadata"]["sha256"], region["interface"]["program_index"])
    if key not in cache:
        data = path.read_bytes()
        if sha256(data).hexdigest() != key[1]:
            raise ValueError("Phased recurrence compiler metadata changed")
        program = json.loads(data)["programs"][key[2]]
        if program["private"]:
            raise ValueError("Phased input marker selected a private program")
        cache[key] = program
    return cache[key]


def _producer_uses(program):
    uses = defaultdict(list)
    for op in program["operations"]:
        for key, argument in op["type"].items():
            for value in set(_tensor_ids(argument)):
                uses[value].append((op["type_type"], key, op["type"]))
    return uses


def _published_bias(region, program, output, initializer, recipes, producer_uses=None):
    ports = region["interface"]["port_bindings"]
    def port(direction, role):
        selected, = [p for p in ports[direction] if region[direction][p["name"]] == role]
        if selected["logical_dtype"] != "torch.float32" or selected["descriptor"]["layout"]["memory_desc"]["data_type"] != "Float32":
            raise ValueError("A completed frozen projection changed FP32 precision")
        return selected
    source, result = port("inputs", initializer), port("outputs", output)
    recipe = recipes[initializer]
    if (recipe.get("kind") != "streamed_initializer"
            or recipe.get("literal_initializer_role") != "dense.fp32_rank.bias"
            or recipe.get("dtype") != "torch.float32" or len(recipe["shape"]) != 1
            or source["descriptor"]["shape"] != recipe["shape"]
            or result["descriptor"]["shape"] != [1, *recipe["shape"]]):
        raise ValueError("Completed frozen projection lacks its exact initializer")
    uses = _producer_uses(program) if producer_uses is None else producer_uses
    def consumers(global_id, expected):
        retained = []
        for kind, key, args in uses[global_id]:
            if kind == "DeallocateOp" and key == "in" and args.get("force") is False:
                continue
            retained.append((kind, key, args))
        if Counter((kind, key) for kind, key, _ in retained) != Counter(expected):
            raise ValueError("A completed frozen view has an extra producer, writer, or alias")
        return {kind: args for kind, _, args in retained}
    layout = consumers(source["global_id"], [("ToLayoutOp", "in")])["ToLayoutOp"]
    middle = layout["out"]
    if middle["desc"]["layout"]["memory_desc"]["data_type"] != "Float32":
        raise ValueError("Completed frozen FP32 layout has changed precision")
    reshape = consumers(middle["global_id"], [("ToLayoutOp", "out"), ("ReshapeOp", "in")])["ReshapeOp"]
    if reshape["out"]["global_id"] != result["global_id"]:
        raise ValueError("Output is not the original initializer's FP32 layout/view")
    consumers(result["global_id"], [("ReshapeOp", "out")])


def _read_only_bias(program, port):
    aliases = {port}
    seen = False
    for operation in program["operations"]:
        args, kind = operation["type"], operation["type_type"]
        used = {key for key, value in args.items() if aliases.intersection(_tensor_ids(value))}
        if not used:
            continue
        if kind in ("ReshapeOp", "ToLayoutOp") and used == {"in"}:
            aliases.add(args["out"]["global_id"])
        elif kind == "DeallocateOp" and used == {"in"} and args.get("force") is False:
            continue
        elif kind == "LinearOp" and used == {"bias"}:
            seen = True
        else:
            raise ValueError("A compiled operation may mutate or publish a frozen startup bias")
    if not seen or any(p["global_id"] in aliases for p in program["outputs"]):
        raise ValueError("The compiled reader changed the frozen bias owner")


def original_phased_seed_advances(clock):
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_CONTRACT, controller_from_identity

    if clock["contract"] != DIRECT_CONTRACT:
        raise ValueError("Input completion requires the original phased ThreeFry clock")
    site = controller_from_identity(clock["identity"]).frame().plan.sites[0]
    if site.api != "functional_dropout" or clock["port_sites"][0] != site.identity:
        raise ValueError("Input completion does not match the first functional ThreeFry site")
    return len(site.bounded_uniform_shapes()) - 1


def prove_phased_input_rows(regions, updates, initializer_recipes, markers, seed_advances):
    """Validate only compiler-selected fixed producers; the normal recurrence proof checks every region."""
    if not markers:
        return frozenset()
    if len(markers) != len(updates):
        raise ValueError("Missing symbolic phased input marker")
    frozen = markers[0]["frozen_outputs"]
    if not frozen or len(set(frozen.values())) != len(frozen):
        raise ValueError("Invalid completed frozen projection inventory")
    programs = {}
    checked = set()
    site = markers[0]["site"]
    for index, (marker, update) in enumerate(zip(markers, updates, strict=True)):
        if (marker["generation"] != index + 1 or marker["site"] != site
                or (index and marker["frozen_outputs"])):
            raise ValueError("Phased input completion owner or generation changed")
        region_name = marker["region"]
        region = regions[region_name]
        local = marker["local_advances"]
        ordinals = [update["regions"].index(name) for name in (*local, region_name)]
        if (len(local) != seed_advances or sorted(set(ordinals)) != ordinals or region["interface"]["training_phase"] != "forward"
                or list(region["outputs"].values()) != marker["outputs"]):
            raise ValueError("Phased input marker changed its original order or output bindings")
        if index == 0:
            program = _program(region, programs)
            producer_uses = _producer_uses(program)
            for role, initializer in frozen.items():
                _published_bias(region, program, role, initializer, initializer_recipes, producer_uses)
        for local_name in local:
            actual = regions[local_name]["interface"]
            outputs = actual["port_bindings"]["outputs"]
            if (actual["training_phase"] != "forward" or len(outputs) != 1
                    or outputs[0]["logical_dtype"] != "torch.int32"
                    or outputs[0]["descriptor"]["shape"] != [32, 32]):
                raise ValueError("Phased completion lost the original advancing seed")
        read = set()
        for n, name in enumerate(update["regions"]):
            reader = regions[name]
            for port in reader["interface"]["port_bindings"]["inputs"]:
                value = reader["inputs"][port["name"]]
                if value not in frozen:
                    continue
                if index == 0 and n <= ordinals[-1]:
                    raise ValueError("Frozen startup value was read before its actual publication")
                read.add(value)
                key = (reader["module"]["metadata"]["sha256"], reader["interface"]["program_index"], port["global_id"])
                if key not in checked:
                    _read_only_bias(_program(reader, programs), port["global_id"])
                    checked.add(key)
        if read != frozen.keys():
            raise ValueError("Not every fixed startup bias is read by this update")
    return frozenset(frozen)


def verified_phased_period(recurrence, markers, regions):
    """Permit the observed transition only for distinct, proven phased input marker programs."""
    prefix, period = recurrence["prefix"], recurrence["period"]
    if (not markers or period != 2 or prefix not in (1, 2)
            or len(markers) != recurrence["symbolic_updates"]
            or len(markers) < prefix + 3 * period
            or len(recurrence["variants"]) != period):
        return False
    signatures = []
    for marker in markers:
        region = regions[marker["region"]]
        signatures.append((region["module"]["image"]["sha256"], region["module"]["metadata"]["sha256"],
                           region["interface"]["program_index"]))
    for phase, variant in enumerate(recurrence["variants"]):
        rows = signatures[prefix + phase::period]
        if variant["validated_generations"] != len(rows) or len(rows) < 3 or len(set(rows)) != 1:
            return False
    return signatures[prefix] != signatures[prefix + 1]

PHASED_COMPLETION_CAPABILITY = "direct_fixed_phased_input_completion_v1"
PHASED_COMPLETION_CONTRACT = "fixed_geometry_phased_input_completion_v1"


def compiled_marker_proof(recurrence, markers, regions, seed_advances):
    """Bind the selected, normalized compiler images to the exact update bodies."""
    def descriptor(name):
        region = regions[name]
        image = region["module"]["image"]
        return dict(binary_id=image["binary_id"], image_sha256=image["sha256"],
                    program=region["interface"]["program_index"])

    prefix, period = recurrence["prefix"], recurrence["period"]
    names = ["first", *(f"startup_{n}" for n in range(2, prefix + 1)),
             *(f"cycle_{phase}" for phase in range(period))]
    bodies = {}
    for name, marker in zip(names,markers[:len(names)],strict=True):
        info = descriptor(marker["region"])
        bodies[name] = dict(marker_binary_id=info["binary_id"], marker_image_sha256=info["image_sha256"],
                            marker_program=info["program"], marker_outputs=len(marker["outputs"]),
                            seed_advances=[descriptor(r) for r in marker["local_advances"]])
    return dict(contract=PHASED_COMPLETION_CONTRACT, gradient_accumulation_steps=1, prefix=prefix,
                period=period, symbolic_updates=recurrence["symbolic_updates"],
                verified_operand_joins=recurrence["verified_operand_joins"], bodies=bodies,
                seed_advances_per_body=seed_advances,
                cycle_witnesses=[variant["validated_generations"] for variant in recurrence["variants"]],
                fixed_startup_biases=len(markers[0]["frozen_outputs"]))


def verify_runtime_markers(program, blocks, phases, digest):
    scope = program["direct_placement_scope"]
    proof = program["direct_phased_input_completion"]
    clock = program["original_compiled_threefry_inputs"]
    expected_advances = original_phased_seed_advances(clock)
    prefix, period = scope["prefix"], scope["period"]
    names = ["first", *(f"startup_{n}" for n in range(2,prefix+1)), "cycle_0","cycle_1"]
    if (proof["contract"] != PHASED_COMPLETION_CONTRACT or PHASED_COMPLETION_CAPABILITY not in program["required_runtime_capabilities"]
            or scope.get("phased_input_completion_sha256") != digest(proof)
            or proof["gradient_accumulation_steps"] != 1 or prefix not in (1,2) or period != 2
            or (proof["prefix"],proof["period"]) != (prefix,period)
            or proof["verified_operand_joins"] != scope["verified_operand_joins"] or not proof["verified_operand_joins"]
            or proof["symbolic_updates"] != scope["observed_symbolic_updates"]
            or len(proof["cycle_witnesses"]) != period or min(proof["cycle_witnesses"]) < 3
            or sum(proof["cycle_witnesses"]) + prefix != proof["symbolic_updates"]
            or type(proof["fixed_startup_biases"]) is not int or proof["fixed_startup_biases"] <= 0
            or set(proof["bodies"]) != set(names) or blocks.keys() != proof["bodies"].keys()
            or any(k in program for k in ("input_window_variants","checkpoint_schedule","geometry_variants","evaluation_schedule"))
            or proof.get("seed_advances_per_body", expected_advances) != expected_advances):
        raise ValueError("Phased input proof differs from its compiler, RNG or fixed G1 cadence")
    images={m["image"]["binary_id"]:m["image"]["sha256"] for m in program["modules"]}
    cycles=[]
    for name in names:
        b=proof["bodies"][name]
        forward, = [row for row in phases[name] if row["phase"]=="forward"]
        submits=[op for op in blocks[name][forward["start_event"]:forward["end_event_exclusive"]] if op["kind"]=="submit"]
        mi,mp=b["marker_binary_id"],b["marker_program"]
        matches=[i for i,op in enumerate(submits) if (op["binary_id"],op["program"])==(mi,mp)]
        seeds=b["seed_advances"]
        if (len(matches)!=1 or len(seeds)!=expected_advances or images.get(mi)!=b["marker_image_sha256"]
                or len(submits[matches[0]]["outputs"])!=b["marker_outputs"] or matches[0]<len(seeds)):
            raise ValueError("Phased forward marker binary or outputs differ from the compiler")
        for op,expected in zip(submits[matches[0]-len(seeds):matches[0]],seeds,strict=True):
            if ((op["binary_id"],op["program"],images.get(op["binary_id"]))!=
                    (expected["binary_id"],expected["program"],expected["image_sha256"])
                    or len(op["outputs"])!=1):
                raise ValueError("Phased seed advance differs from the compiler or moved across a submit")
        if name.startswith("cycle_"):
            cycles.append((b["marker_image_sha256"],mp))
    if cycles[0]==cycles[1]:
        raise ValueError("Phased cycle has identical marker images")


def bind_relocated_markers(original, linked):
    """Use only the existing literal linker's exact source-preserving descendant."""
    from .structural import pin, read

    proof = linked["direct_phased_input_completion"]
    before = {m["image"]["binary_id"]:m for m in original["modules"]}
    after = {m["image"]["binary_id"]:m for m in linked["modules"]}
    receipts = {}
    for recipe in linked["initializers"].values():
        module = recipe.get("source_module")
        receipt = recipe.get("literal_module_proof")
        if module is not None and receipt is not None:
            key = module["image"]["binary_id"]
            if receipts.setdefault(key,(module,receipt)) != (module,receipt):
                raise ValueError("Phased input linker reported two relocation identities")
    replacements = {}
    def rebound(number, digest):
        if number in replacements:
            prior, new = replacements[number]
            if digest != prior:
                raise ValueError("Conflicting phased binary identities")
            return new
        old, new = before[number], after[number]
        if old["image"]["sha256"] != digest:
            raise ValueError("Phased input binary changed before the literal linker")
        if new == old:
            return digest
        source, identity = receipts[number]
        if source != old or pin(identity["path"]) != identity or new["image"]["binary_id"] != number:
            raise ValueError("Phased input module lacks the original linker's relocation proof")
        attestation = read(identity["path"])
        binary = Path(new["image"]["path"]).read_bytes()
        offset = attestation["source_payload_offset"]
        if (attestation["original_image"] != old["image"] or attestation["original_metadata"] != old["metadata"]
                or attestation["retained_noncreation_operations_and_all_original_payload_exact"] is not True
                or attestation["all_original_payload_bytes_preserved"] is not True
                or not attestation["creations"] or type(offset) is not int or offset <= 0
                or sha256(binary).hexdigest() != new["image"]["sha256"]
                or sha256(binary[offset:]).hexdigest() != digest or pin(new["metadata"]["path"]) != new["metadata"]):
            raise ValueError("Phased module lost its full original binary or checked relocation")
        replacements[number]=digest,new["image"]["sha256"]
        return new["image"]["sha256"]
    for body in proof["bodies"].values():
        body["marker_image_sha256"] = rebound(body["marker_binary_id"],body["marker_image_sha256"])
        for seed in body["seed_advances"]:
            seed["image_sha256"] = rebound(seed["binary_id"],seed["image_sha256"])
