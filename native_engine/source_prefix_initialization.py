"""Bind the original compact device initializers to the typed Source graph."""

from copy import deepcopy
from hashlib import sha256
import inspect
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from .structural import pin, read

PREFIX_POLICY = "experimental_device_prefix_initializers"
PREFIX_EVENT = "experimental_device_prefix_initializer"
PAD_PREFIX = "EXACT_DIRECT_FIRST_USE_TAGGED_ZERO_TAIL_NATIVE_PAD_V1"
DYNAMIC_PREFIX = "EXACT_SOURCE_DEFINED_DYNAMIC_PREFIX_DEVICE_INITIALIZATION_V3"
MIXED_PREFIX = "EXACT_TYPED_WORKSPACE_AND_DYNAMIC_SOURCE_PREFIX_V1"
SOURCE_PREFIX_AUTHORITY = Path(__file__).parent / "resources/original-source-prefix/AUTHORITY.json"
DIRECT_PREFIX_COMPONENTS = SOURCE_PREFIX_AUTHORITY.with_name("DIRECT_COMPONENT_AUTHORITY.json")
BOUNDED_PREFIX_AUTHORITY = Path(__file__).parent / "resources/original-bounded-source-prefix/AUTHORITY.json"
FROZEN_PREFIX_AUTHORITY = Path(__file__).parent / "resources/original-frozen-source-prefix/AUTHORITY.json"
DIRECT_STREAMED_PASS = "original_streamed_scratch_prefix"
SOURCE_PREFIX_PROOF = "original_prelaunch_source_prefix"
FROZEN_PREFIX_PROOF = "original_frozen_prelaunch_source_prefix"
EPOCH_CAPACITY_PREFIX_PROOF = "original_prelaunch_epoch_capacity_prefix"
EPOCH_RESET_TARGETS = "experimental_epoch_disjoint_reset_targets"
GENERATED_STARTUP = "original_direct_generated_streamed_startup"


def _workspace_prefix_only(program):
    policy = program.get(PREFIX_POLICY, {})
    if policy.get("contract") != PAD_PREFIX:
        return False
    modules = {row["binary_id"] for row in policy["modules"]}
    matched = set()
    for block in program["blocks"].values():
        for event in block:
            tag = event.get(PREFIX_EVENT)
            if tag is None:
                continue
            recipe = program["initializers"][tag["initializer"]]
            if recipe["kind"] != "compiler_zero_workspace_v1" or tag["binary_id"] not in modules:
                return False
            matched.add(tag["binary_id"])
    return bool(matched) and matched == modules


def compact_source_modules(program):
    policy = program[PREFIX_POLICY]
    if policy["contract"] == MIXED_PREFIX:
        return [row for row in policy["modules"] if row["role"] == "dynamic_source"]
    return policy["modules"]


def _original_generated_startup_prefix(program, uses, creator_uses, input_descriptor):
    """Recover the first-step identity from the actual recurring typed owner."""
    from .direct_initializers import DirectInitializerStore, tensor_bytes
    from tt_finetune.runtime.streamed_layer import streamed_destination_tag
    import torch

    variants = program["variant_schedule"]
    pairs = {}
    if len(variants["cycle"]) == 1 and not variants["startup"]:
        steps = program["experimental_owned_forward"]["training_steps"]
        events = program["blocks"][variants["cycle"][0]["block"]]
        for factory, conversion in zip(events, events[1:]):
            key = factory.get("initializer")
            if (key is None or creator_uses[key] != 1
                    or factory["kind"] not in ("create_owned_host", "create_borrowed_host")
                    or len(factory["outputs"]) != 1 or uses[factory["outputs"][0]] != 1
                    or conversion["kind"] != "toLayout" or conversion["inputs"] != factory["outputs"]
                    or conversion["retain_option"] != 1 or PREFIX_EVENT in conversion):
                continue
            row = program["initializers"][key]
            if row["kind"] != "source_defined_streamed_identity_v1" or row["runtime_step_origin"] != 2:
                continue
            layer, namespace = row["layer"], row["namespace"]
            serial, stride = row["serial_at_origin"], row["serial_stride_per_step"]
            if (row["offset"] != 0 or row["origin"] != "ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"
                    or not all(type(value) is int for value in (layer, namespace, serial, stride))
                    or not (0 <= layer < 1 << 17 and 0 <= namespace < 1 << 17 and 0 < stride < serial
                            and serial + max(0, steps - 2) * stride < 1 << 32)
                    or any(row[field] != factory[field] for field in ("bytes", "data_type_enum", "itemsize"))):
                continue
            identity = layer, namespace, serial - stride
            pairs[identity] = None if identity in pairs else (row, factory, conversion)

    store = DirectInitializerStore(None)
    paired = set()

    def bind(factory, event, tag, raw, recipe):
        identity = tag["layer"], tag["namespace"], tag["serial"]
        match = pairs.get(identity)
        if match is None or identity in paired or creator_uses[factory["initializer"]] != 1:
            return None
        steady, steady_factory, steady_event = match
        fields = ("shape", "stride", "bytes", "data_type_enum", "itemsize")
        if (any(factory[field] != steady_factory[field] for field in fields)
                or input_descriptor(event) != input_descriptor(steady_event)):
            return None
        dtype = torch.bfloat16 if factory["data_type_enum"] == 2 else torch.float32
        expected = bytes(tensor_bytes(torch.tensor(streamed_destination_tag(*identity), dtype=dtype)))
        if raw != expected or store.prefix(raw, factory["bytes"]) != recipe:
            raise ValueError("Original streamed startup initializer changed its signed words or digest")
        paired.add(identity)
        return dict(steady, runtime_step_origin=1, serial_at_origin=identity[-1], sha256=recipe["sha256"])

    return bind, [pin(inspect.getfile(streamed_destination_tag)), pin(inspect.getfile(DirectInitializerStore))]


def _ordinary_generated_startup_recipes(program):
    """Match literal first-step words to the original recurring reset writer."""
    from collections import Counter
    from functools import cache

    from .structural import initializer_role

    blocks = program["blocks"]
    uses = Counter(cell for events in blocks.values() for op in events for cell in op["inputs"])
    creators = Counter(op["initializer"] for events in blocks.values() for op in events if "initializer" in op)
    schedule = program["variant_schedule"]
    for row in schedule["startup"] + schedule["cycle"]:
        uses.update(binding["source"] for key in ("entry_bindings", "bindings", "final_bindings")
                    for binding in row[key] if binding["kind"] == "cell")
    uses.update(binding["source"] for binding in schedule["startup_final_bindings"]
                if binding["kind"] == "cell")
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    layouts = {row["label"]: row for row in program["layouts"]}

    @cache
    def metadata(binary):
        identity = modules[binary]
        if pin(identity["path"]) != identity:
            raise ValueError("Original streamed startup input metadata changed")
        return read(identity["path"])["programs"]

    def descriptor(op):
        layout = layouts[op["layout"]]
        return metadata(layout["binary_id"])[layout["program"]]["inputs"][layout["port"]]["desc"]

    bind, sources = _original_generated_startup_prefix(program, uses, creators, descriptor)
    initializers = program["initializers"]
    selected = {}
    for creator, op in zip(blocks["first"], blocks["first"][1:]):
        key = creator.get("initializer")
        if (key is None or creator["kind"] not in ("create_owned_host", "create_borrowed_host")
                or creator["inputs"] or len(creator["outputs"]) != 1 or op["kind"] != "toLayout"
                or creator["outputs"] != op["inputs"] or uses[creator["outputs"][0]] != 1
                or op["retain_option"] != 1 or PREFIX_EVENT in op
                or creator["data_type_enum"] not in (0, 2)):
            continue
        literal = initializers[key]
        if literal["kind"] != "original_literal_prefix_zero_tail_v1":
            continue
        raw = bytes(literal["literal_prefix"])
        if len(raw) != 11 * creator["itemsize"]:
            continue
        try:
            tag = initializer_role(creator, raw)
        except AssertionError:
            continue
        if tag["role"] != "STREAMED_DESTINATION_IDENTITY_TAG_V1":
            continue
        generated = bind(creator, op, tag, raw, literal)
        if generated is not None:
            selected[key] = generated
    return selected, sources


def prepare_ordinary_generated_startup(program, *, directory):
    """Make existing generated reset pairs available without a compact prefix."""
    selected, sources = _ordinary_generated_startup_recipes(program)
    if not selected:
        return program
    directory.mkdir()
    literals = {key: program["initializers"][key] for key in selected}
    proof = directory / "ORIGINAL_GENERATED_STARTUP.json"
    with proof.open("x") as stream:
        json.dump(dict(literals=literals, sources=sources,
                       previous_padded_reset_policy=program.get("experimental_compact_padded_identity_resets")),
                  stream, indent=2)
        stream.write("\n")
    return dict(program, initializers={**program["initializers"], **selected},
                experimental_compact_padded_identity_resets=True, **{GENERATED_STARTUP: pin(proof)})


def verify_ordinary_generated_startup(program, *, dependencies=None):
    """Recover literal ingress while replaying all exact initializer checks."""
    from .optimization import checked_reference

    identity = program[GENERATED_STARTUP]
    report = read(checked_reference(identity)["path"])
    literals = report["literals"]
    original = dict(program, initializers={**program["initializers"], **literals})
    del original[GENERATED_STARTUP]
    previous = report["previous_padded_reset_policy"]
    if previous is None:
        del original["experimental_compact_padded_identity_resets"]
    else:
        original["experimental_compact_padded_identity_resets"] = previous
    selected, sources = _ordinary_generated_startup_recipes(original)
    if (not selected or set(literals) != set(selected) or sources != report["sources"]
            or any(program["initializers"][key] != value for key, value in selected.items())
            or program["experimental_compact_padded_identity_resets"] is not True):
        raise ValueError("Original generated startup changed the verified word or owner contract")
    if dependencies is not None:
        dependencies.update((item["path"], item["sha256"]) for item in (identity, *sources))
    return original


def bind_direct_streamed_prefixes(program, *, directory, require_generated_startup=False):
    """Use the original compact transport for exact compiler-owned scratch tags."""
    from collections import Counter
    from functools import cache
    from .source_prefix_metadata_cache13100 import candidate
    from .structural import initializer_role

    if PREFIX_POLICY in program and not _workspace_prefix_only(program):
        raise ValueError("Direct streamed scratch requires the original workspace prefix registry")
    authority = read(SOURCE_PREFIX_AUTHORITY)
    catalog = {(tuple(entry["shape"]), entry["dtype"]): entry for entry in authority["modules"]}
    components = read(DIRECT_PREFIX_COMPONENTS)
    original_pin = pin(SOURCE_PREFIX_AUTHORITY)
    components_pin = pin(DIRECT_PREFIX_COMPONENTS)
    if (components["schema"] != authority["schema"]
            or components["base_authority_sha256"] != original_pin["sha256"]):
        raise ValueError("Original Direct prefix component authority changed")
    for entry in components["modules"]:
        key = tuple(entry["shape"]), entry["dtype"]
        if key in catalog:
            raise ValueError("Original Direct prefix component replaces an existing authority")
        catalog[key] = entry
    modules = {entry["image"]["binary_id"]: entry["metadata"] for entry in program["modules"]}
    layouts = {entry["label"]: entry for entry in program["layouts"]}
    initializers = dict(program["initializers"])
    startup = {"first", *(row["block"] for row in program["variant_schedule"]["startup"])}
    names = startup | {row["block"] for row in program["variant_schedule"]["cycle"]}
    sites, builds, pairs, recipes = {}, {}, {}, {}
    ordinary_startup = []
    uses = Counter(cell for events in program["blocks"].values() for event in events for cell in event["inputs"])
    for row in program["variant_schedule"]["startup"] + program["variant_schedule"]["cycle"]:
        uses.update(binding["source"] for key in ("entry_bindings", "bindings", "final_bindings")
                    for binding in row[key] if binding["kind"] == "cell")
    uses.update(binding["source"] for binding in program["variant_schedule"]["startup_final_bindings"]
                if binding["kind"] == "cell")
    ordinary_reset_targets = program.get("original_finite_streamed_reset_horizon", False)

    @cache
    def descriptors(binary):
        identity = modules[binary]
        if pin(identity["path"]) != identity:
            raise ValueError("Direct scratch input layout metadata changed")
        return read(identity["path"])["programs"]

    def input_descriptor(event):
        layout = layouts[event["layout"]]
        return descriptors(layout["binary_id"])[layout["program"]]["inputs"][layout["port"]]["desc"]

    startup_proof = []
    if require_generated_startup:
        creator_uses = Counter(event["initializer"] for events in program["blocks"].values()
                               for event in events if "initializer" in event)
        startup_recipe, startup_proof = _original_generated_startup_prefix(
            program, uses, creator_uses, input_descriptor)

    @cache
    def original_output(geometry):
        return read(builds[geometry]["metadata"]["path"])["programs"][0]["outputs"][0]["desc"]

    for name, events in program["blocks"].items():
        if name not in names:
            continue
        for index, (factory, event) in enumerate(zip(events, events[1:]), 1):
            if (factory["kind"] not in ("create_owned_host", "create_borrowed_host")
                    or event["kind"] != "toLayout" or factory["outputs"] != event["inputs"]
                    or len(factory["outputs"]) != 1 or uses[factory["outputs"][0]] != 1
                    or event["retain_option"] != 1 or "initializer" not in factory
                    or PREFIX_EVENT in event):
                continue
            compact = authority["lower_source_bytes"] <= factory["bytes"] <= authority["upper_source_bytes"]
            if not compact and not (require_generated_startup and ordinary_reset_targets):
                continue
            key = factory["initializer"]
            recipe = initializers[key]
            fixed = recipe["kind"] == "original_literal_prefix_zero_tail_v1"
            if fixed:
                if name not in startup or factory["data_type_enum"] not in (0, 2):
                    continue
                words = bytes(recipe["literal_prefix"])
                if len(words) != recipe["literal_prefix_bytes"] or len(words) != 11 * factory["itemsize"]:
                    continue
                try:
                    tag = initializer_role(factory, words)
                except AssertionError:
                    continue
                if tag["role"] != "STREAMED_DESTINATION_IDENTITY_TAG_V1":
                    continue
            elif recipe["kind"] != "source_defined_streamed_identity_v1" or name in startup:
                continue
            desc = input_descriptor(event)
            shape = tuple(factory["shape"])
            dtype = {0: "Float32", 2: "BFloat16"}.get(factory["data_type_enum"])
            geometry = shape, dtype
            compact = compact and geometry in catalog
            if compact and geometry not in builds:
                entry = dict(catalog[geometry])
                for field in ("image", "metadata"):
                    value = entry[field]
                    path = SOURCE_PREFIX_AUTHORITY.parent / value["path"]
                    entry[field] = dict(value, path=str(path))
                    if pin(path) != entry[field]:
                        raise ValueError("Original compact scratch initializer changed")
                builds[geometry] = entry
            compact = compact and desc == original_output(geometry)
            if fixed and require_generated_startup and (compact or ordinary_reset_targets):
                generated = startup_recipe(factory, event, tag, words, recipe)
                if generated is None:
                    continue
                initializers[key] = recipe = generated
                if not compact:
                    ordinary_startup.append((name, index))
            if not compact:
                continue
            borrowed = dict(factory, kind="create_borrowed_host")
            sites[name, len(pairs.get(name, ())) + 1] = index, borrowed
            pairs.setdefault(name, []).extend((borrowed, event))
            recipes[key] = dict(recipe, kind="source_defined_streamed_identity_v1")
            if fixed and not require_generated_startup:
                initializers[key] = dict(recipe, source_defined_recurrent_prefix=True,
                    source_protocol="STREAMED_DESTINATION_IDENTITY_TAG_V1",
                    literal_prefix=list(words.ljust(64, b"\0")), literal_prefix_bytes=64,
                    data_type_enum=factory["data_type_enum"], itemsize=factory["itemsize"],
                    source_layer=tag["layer"])
    if not sites:
        return program, None
    bound, selected = candidate(dict(blocks=pairs, layouts=program["layouts"],
        modules=program["modules"], initializers=recipes), list(builds.values()), authority["lower_source_bytes"])
    if len(selected) != len(sites):
        raise ValueError("The original compact binder changed the direct scratch cohort")
    result = _attach_direct_streamed_prefixes(
        dict(program, initializers=initializers), builds.values(), bound, selected, sites)
    report = Path(directory) / "DIRECT_STREAMED_PREFIX.json"
    with report.open("x") as stream:
        json.dump(dict(selected_sites=len(sites), fixed_sites=sum(name in startup for name, _ in sites),
            original_upload_bytes=sum(factory["bytes"] for _, factory in sites.values()),
            qualification_scope="EXACT_ORIGINAL_TAG_BYTES_AND_TYPED_DEVICE_PORTS",
            generated_startup_recipes=require_generated_startup,
            ordinary_generated_startup_sites=sorted(ordinary_startup),
            implementation_dependencies=[original_pin, components_pin, pin(__file__), *startup_proof]), stream, indent=2)
        stream.write("\n")
    return result, pin(report)


def _attach_direct_streamed_prefixes(program, builds, bound, selected, sites):
    """Install typed ports from the original linker in the existing registry."""
    previous = program.get(PREFIX_POLICY, {})
    previous_modules = previous.get("modules", [])
    if previous.get("contract") == PAD_PREFIX:
        previous_modules = [dict(module, role="compiler_workspace") for module in previous_modules]
    workspace = any(module.get("role") == "compiler_workspace" for module in previous_modules)
    registry = bound[PREFIX_POLICY]
    original_ids = {row["image"]["binary_id"] for row in program["modules"]}
    occupied = original_ids | {row["binary_id"] for row in previous_modules}
    metadata = {row["image"]["sha256"]: row["metadata"] for row in builds}
    ids = {}
    for module in registry["modules"]:
        binary = module["binary_id"]
        while binary in occupied:
            binary += 1
        if binary >= 1 << 64:
            raise ValueError("No available original Native prefix identifier")
        occupied.add(binary)
        ids[module["binary_id"]] = binary
        module.update(binary_id=binary, role="dynamic_source", metadata=metadata[module["image"]["sha256"]])
    blocks = {name: list(events) for name, events in program["blocks"].items()}
    for row in selected:
        name = row["block"]
        index, factory = sites[name, row["event"]]
        annotation = dict(row["annotation"], factory=factory, binary_id=ids[row["annotation"]["binary_id"]])
        blocks[name][index - 1] = factory
        blocks[name][index] = dict(blocks[name][index], **{PREFIX_EVENT: annotation})
        row["event"] = index
    policy = dict(registry, contract=MIXED_PREFIX if workspace else DYNAMIC_PREFIX,
                  modules=[*previous_modules, *registry["modules"]])
    return dict(program, blocks=blocks, **{PREFIX_POLICY: policy})


def _direct_epoch_capacity_sites(program, threshold, *, stock_steps=None):
    """Find exact adjacent HOST creators for paired and independent reset owners."""
    policy = program[EPOCH_RESET_TARGETS]
    blocks = program["blocks"]
    initializers = program["initializers"]
    from collections import Counter

    uses = Counter(cell for events in blocks.values() for event in events for cell in event["inputs"])
    schedule = program["variant_schedule"]
    for body in schedule["startup"] + schedule["cycle"]:
        uses.update(row["source"] for key in ("entry_bindings", "bindings", "final_bindings")
                    for row in body[key] if row["kind"] == "cell")
    uses.update(row["source"] for row in schedule["startup_final_bindings"] if row["kind"] == "cell")
    creators = Counter(event["initializer"] for events in blocks.values() for event in events if "initializer" in event)
    def exact_site(name, index, expected_bytes):
        factory, conversion = blocks[name][index - 1:index + 1]
        shape = factory.get("shape", ())
        dtype = {(0, 4): "Float32", (2, 2): "BFloat16"}.get(
            (factory.get("data_type_enum"), factory.get("itemsize")))
        recipe = initializers.get(factory.get("initializer"), {})
        if (factory["kind"] not in ("create_owned_host", "create_borrowed_host")
                or factory.get("dynamic_role") is not None or "initializer" not in factory
                or creators[factory["initializer"]] != 1
                or "evaluation" in factory or "evaluation" in conversion
                or conversion["kind"] != "toLayout" or PREFIX_EVENT in conversion
                or len(factory["outputs"]) != 1 or uses[factory["outputs"][0]] != 1
                or factory["outputs"] != conversion["inputs"] or conversion["retain_option"] != 1
                or dtype is None or len(shape) != 2 or any(side < 32 or side % 32 for side in shape)
                or factory["stride"] != [shape[1], 1]
                or prod(shape) * factory["itemsize"] != expected_bytes or factory["bytes"] != expected_bytes
                or expected_bytes < threshold or recipe.get("kind") != "source_defined_streamed_identity_v1"):
            return None
        return name, index, factory, (tuple(shape), dtype)

    cycle = policy["cycle_block"]
    for pair in policy["pairs"]:
        first = exact_site("first", pair["first_event"], pair["bytes"])
        recurring = exact_site(cycle, pair["cycle_event"], pair["bytes"])
        if first is not None and recurring is not None and first[3] == recurring[3]:
            yield (first, recurring)
    if stock_steps is not None:
        from .initialized_dram import retained_stock_streamed_reset_dram

        # These are independent physical owners. Preserve the original device
        # output and replace only the retained dormant uploads with tag tiles.
        stock = retained_stock_streamed_reset_dram(program, banks=8, steps=stock_steps, include_sites=True)
        if stock is not None:
            for block, key in (("first", "first"), (cycle, "recurring")):
                for index in stock[key]["sites"]:
                    site = exact_site(block, index, blocks[block][index - 1]["bytes"])
                    if site is not None:
                        yield (site,)


def _bind_direct_epoch_capacity_prefix(program, builds, threshold, *, stock_steps=None):
    """Extend the original compact registry, keeping all previously bound ports."""
    from collections import defaultdict
    from functools import cache
    from .source_prefix_metadata_cache13100 import candidate

    layouts = {entry["label"]: entry for entry in program["layouts"]}
    modules = {entry["image"]["binary_id"]: entry["metadata"] for entry in program["modules"]}
    outputs = {(tuple(row["shape"]), row["dtype"]): read(row["metadata"]["path"])["programs"][0]["outputs"][0]["desc"]
               for row in builds}

    @cache
    def ports(binary):
        item = modules[binary]
        if pin(item["path"]) != item:
            raise ValueError("Original epoch prefix input metadata changed")
        return read(item["path"])["programs"]

    def target(name, index):
        layout = layouts[program["blocks"][name][index]["layout"]]
        return ports(layout["binary_id"])[layout["program"]]["inputs"][layout["port"]]["desc"]

    pairs = defaultdict(list)
    original_sites = {}
    rejected = []
    for sites in _direct_epoch_capacity_sites(program, threshold, stock_steps=stock_steps):
        expected = outputs[sites[0][3]]
        if any(target(name, index) != expected for name, index, _, _ in sites):
            rejected.extend([name, index] for name, index, _, _ in sites)
            continue
        for name, index, factory, _ in sites:
            # The existing Direct streamed binder uses a borrowed HOST view
            # for this single-use, exact first-read vertex.
            borrowed = dict(factory, kind="create_borrowed_host")
            original_sites[name, len(pairs[name]) + 1] = index, borrowed
            pairs[name].extend((borrowed, program["blocks"][name][index]))
    if not pairs:
        return None, [], rejected
    scoped = {**program, "blocks": dict(pairs)}
    scoped.pop(PREFIX_POLICY, None)
    linked, sites = candidate(scoped, builds, threshold)
    if len(sites) != len(original_sites):
        raise ValueError("Original epoch prefix changed its typed first-read cohort")
    from .planning import _ordered_blocks_identity

    result = _attach_direct_streamed_prefixes(program, builds, linked, sites, original_sites)
    phases = result["direct_physical_boundaries"]["phase_partitions"]
    result["direct_placement_scope"] = dict(program["direct_placement_scope"],
        ordered_blocks_sha256=_ordered_blocks_identity({name: result["blocks"][name] for name in phases}))
    return result, sites, rejected


def _bind_epoch_capacity_prefix(program, builds, threshold, *, stock_steps=None):
    from .preparation_lifetimes import IncompatibleEpochResetOwners, prefix_epoch_reset_targets

    direct_streamed = ("direct_placement_scope" in program
                       and program[EPOCH_RESET_TARGETS].get("original_row_major_reset_transport") is True)
    if direct_streamed:
        candidate, selected, rejected = _bind_direct_epoch_capacity_prefix(
            program, builds, threshold, stock_steps=stock_steps)
    else:
        candidate, selected, rejected = bind_compact_prefixes(program, builds, threshold, cached_reader=True)
    if candidate is None:
        return None
    if not direct_streamed:
        metadata = {row["image"]["sha256"]: row["metadata"] for row in builds}
        for module in compact_source_modules(candidate):
            module["metadata"] = metadata[module["image"]["sha256"]]
    try:
        remaining, projection = prefix_epoch_reset_targets(candidate, program[EPOCH_RESET_TARGETS])
    except IncompatibleEpochResetOwners:
        return None
    if projection is None and stock_steps is None:
        return None
    candidate[EPOCH_RESET_TARGETS] = remaining
    if not direct_streamed and "direct_placement_scope" in program:
        # Dense reset owners retain their HOST factory kind. Only the typed
        # prefix annotation changes the ordered-block fingerprint.
        from .planning import _ordered_blocks_identity, verify_direct_placement
        phases = program["direct_physical_boundaries"]["phase_partitions"]
        verify_direct_placement(program, phases, {k: program["blocks"][k] for k in phases})
        blocks = {k: candidate["blocks"][k] for k in phases}
        candidate["direct_placement_scope"] = dict(program["direct_placement_scope"],
                                                   ordered_blocks_sha256=_ordered_blocks_identity(blocks))
        verify_direct_placement(candidate, phases, blocks)
    if "direct_placement_scope" in program and "direct_original_attention_composition" in program:
        # A prepared invocation also carries the verified composition handed
        # to the controller. Keep that binding in sync with the block proof.
        linked = program["direct_original_attention_composition"]
        if linked["ordered_blocks_sha256"] != program["direct_placement_scope"]["ordered_blocks_sha256"]:
            raise ValueError("Stale direct composition before compact initialization")
        candidate["direct_original_attention_composition"] = dict(
            linked, ordered_blocks_sha256=candidate["direct_placement_scope"]["ordered_blocks_sha256"])
    return candidate, [[row["block"], row["event"]] for row in selected], rejected, projection


def prepare_epoch_capacity_prefix(program, *, runtime_contract, observation, original_capacity, directory):
    """Try the original compact initialization before rejecting a proved reset deficit."""
    capabilities = (runtime_contract or {}).get("runtime_capabilities", ())
    direct_streamed = ("direct_placement_scope" in program
                       and program[EPOCH_RESET_TARGETS].get("original_row_major_reset_transport") is True)
    if (not __debug__ or program.get("trace_replay") is not False
            or len(program["variant_schedule"]["cycle"]) != 1
            or program["variant_schedule"]["startup"]
            or "original_physical_epoch_disjoint_reset_target_reuse_v2" not in capabilities
            or "original_typed_compact_prefix_v3" not in capabilities
            or "experimental_adaptive_L1_workspace" not in program
            or PREFIX_POLICY in program and not _workspace_prefix_only(program)
               and not (direct_streamed and program[PREFIX_POLICY]["contract"] in (MIXED_PREFIX, DYNAMIC_PREFIX))
            or direct_streamed and "source_optimizer_state_contract" in program):
        return None
    # Use the original retained-source threshold. The typed layout and
    # disjoint reset proofs, not the checkpoint, choose the affected sites.
    authority = pin(SOURCE_PREFIX_AUTHORITY)
    threshold = read(authority["path"])["lower_source_bytes"]
    stock = original_capacity.get("retained_stock_streamed_resets")
    stock_steps = stock["invocation_steps"] if direct_streamed and stock is not None else None
    shapes = sorted({sites[0][3] for sites in _direct_epoch_capacity_sites(
                         program, threshold, stock_steps=stock_steps)}
                    if direct_streamed else _first_use_shapes(program, threshold))
    if not shapes:
        return None

    from .prepare_source_prefix_modules12621 import emit
    from .source_prefix_metadata_cache13100 import original as binder
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    directory = Path(directory) / "original-overcapacity-reset-prefix"
    directory.mkdir()
    builds = [emit(list(shape), dtype, directory / str(index))
              for index, (shape, dtype) in enumerate(shapes)]
    bound = _bind_epoch_capacity_prefix(program, builds, threshold, stock_steps=stock_steps)
    if bound is None:
        return None
    candidate, selected, rejected, projected = bound
    l1_key = "experimental_adaptive_L1_workspace"
    previous_l1 = program[l1_key]
    candidate[l1_key] = {**previous_l1, **prepare_l1_policy(candidate, directory)}
    proof = directory / "RESET_PREFIX.json"
    proof.write_text(json.dumps(dict(
        original_authority=authority, source_implementation=[pin(inspect.getfile(emit)), pin(binder.__file__)],
        threshold_bytes=threshold, builds=builds, original_capacity=original_capacity, observation=observation,
        selected_sites=selected, rejected_layouts=rejected, epoch_reset_projection=projected,
        **({"stock_reset_invocation_steps": stock_steps} if stock_steps is not None else {}),
        previous_registry=program.get(PREFIX_POLICY), previous_epoch_targets=program[EPOCH_RESET_TARGETS],
        **({"previous_creator_kinds": [program["blocks"][name][index - 1]["kind"]
                                      for name, index in selected]} if direct_streamed else {}),
        **({"previous_direct_scope": program["direct_placement_scope"]} if "direct_placement_scope" in program else {}),
        previous_l1_policy=previous_l1, l1_policy=candidate[l1_key],
        physical_fit_verified=False), indent=2) + "\n")
    return dict(candidate, **{EPOCH_CAPACITY_PREFIX_PROOF: pin(proof)})


def epoch_capacity_prefix_dependencies(program):
    item = program[EPOCH_CAPACITY_PREFIX_PROOF]
    if pin(item["path"]) != item:
        raise ValueError("Original overcapacity prefix proof changed")
    proof = read(item["path"])
    dependencies = [item, proof["original_authority"], proof["observation"],
                    proof["l1_policy"]["source_resource_report"],
                    proof["previous_l1_policy"]["source_resource_report"], *proof["source_implementation"]]
    dependencies.extend(build[key] for build in proof["builds"] for key in ("image", "metadata"))
    if any(pin(row["path"]) != row for row in dependencies):
        raise ValueError("Original overcapacity prefix dependency changed")
    return proof, dependencies


def verify_epoch_capacity_prefix(program):
    """Reverse the original prefix operation and independently replay its ports."""
    proof, _ = epoch_capacity_prefix_dependencies(program)
    authority = proof["original_authority"]
    if (authority["sha256"] != pin(SOURCE_PREFIX_AUTHORITY)["sha256"]
            or proof["threshold_bytes"] != read(authority["path"])["lower_source_bytes"]):
        raise ValueError("Original overcapacity prefix policy changed")
    from .prepare_source_prefix_modules12621 import emit
    from .source_prefix_metadata_cache13100 import original as binder
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    if proof["source_implementation"] != [pin(inspect.getfile(emit)), pin(binder.__file__)]:
        raise ValueError("Original overcapacity prefix implementation changed")
    l1_key = "experimental_adaptive_L1_workspace"
    before = deepcopy(program)
    identity = before.pop(EPOCH_CAPACITY_PREFIX_PROOF)
    before[l1_key] = proof["previous_l1_policy"]
    before[EPOCH_RESET_TARGETS] = proof["previous_epoch_targets"]
    if proof["previous_registry"] is None:
        del before[PREFIX_POLICY]
    else:
        before[PREFIX_POLICY] = proof["previous_registry"]
    sites = proof["selected_sites"]
    kinds = proof.get("previous_creator_kinds")
    if "direct_placement_scope" in program:
        before["direct_placement_scope"] = proof["previous_direct_scope"]
        if "direct_original_attention_composition" in before:
            linked = before["direct_original_attention_composition"]
            if linked["ordered_blocks_sha256"] != program["direct_placement_scope"]["ordered_blocks_sha256"]:
                raise ValueError("Stale compact initialization composition")
            before["direct_original_attention_composition"] = dict(
                linked, ordered_blocks_sha256=before["direct_placement_scope"]["ordered_blocks_sha256"])
    if kinds is not None:
        if len(kinds) != len(sites):
            raise ValueError("Original epoch prefix creator roster changed")
    for position, (block, index) in enumerate(sites):
        del before["blocks"][block][index][PREFIX_EVENT]
        if kinds is not None:
            kind = kinds[position]
            if kind not in ("create_owned_host", "create_borrowed_host"):
                raise ValueError("Invalid original epoch prefix source creator")
            before["blocks"][block][index - 1]["kind"] = kind
    stock_steps = proof.get("stock_reset_invocation_steps")
    if (stock_steps is not None
            and stock_steps != proof["original_capacity"]["retained_stock_streamed_resets"]["invocation_steps"]):
        raise ValueError("Original compact reset proof changed its invocation scope")
    bound = _bind_epoch_capacity_prefix(before, proof["builds"], proof["threshold_bytes"], stock_steps=stock_steps)
    if bound is None:
        raise ValueError("Original overcapacity prefix no longer accepts the prepared graph")
    candidate, selected, rejected, projected = bound
    expected = proof["l1_policy"]["source_resource_report"]
    with TemporaryDirectory() as directory:
        resource_policy = prepare_l1_policy(candidate, directory)
    if resource_policy["source_resource_report"]["sha256"] != expected["sha256"]:
        raise ValueError("Original overcapacity prefix changed its L1 resource plan")
    resource_policy["source_resource_report"] = expected
    candidate[l1_key] = {**before[l1_key], **resource_policy}
    candidate[EPOCH_CAPACITY_PREFIX_PROOF] = identity
    if (candidate != program or selected != proof["selected_sites"] or rejected != proof["rejected_layouts"]
            or projected != proof["epoch_reset_projection"]):
        raise ValueError("Original overcapacity prefix did not reproduce the prepared graph")
    return before


def _first_use_sites(program, threshold):
    recipes = program["initializers"]
    for block, events in program["blocks"].items():
        creators, seen = {}, set()
        for index, event in enumerate(events):
            if event["kind"] == "toLayout" and len(event["inputs"]) == 1:
                label = event["inputs"][0]
                factory = creators.get(label)
                if factory is not None and label not in seen and factory["bytes"] >= threshold:
                    recipe = recipes[factory["initializer"]]
                    if recipe["kind"] in ("source_defined_dense_identity_v1",
                                         "source_defined_streamed_identity_v1"):
                        yield block, index, factory
            seen.update(event["inputs"])
            for label in event["outputs"]:
                creators.pop(label, None)
                seen.discard(label)
                if event["kind"] == "create_borrowed_host" and "dynamic_role" not in event:
                    creators[label] = event


def _first_use_shapes(program, threshold):
    shapes = set()
    for _, _, factory in _first_use_sites(program, threshold):
        dtype = {0: "Float32", 2: "BFloat16"}.get(factory["data_type_enum"])
        shape = tuple(factory["shape"])
        if dtype is None or len(shape) not in (2, 3, 4) or shape[-1] < 32:
            return set()
        shapes.add((shape, dtype))
    return shapes


def _exact_prefix_binding(program, builds, threshold, *, cached_reader=False):
    """Use the original first-use binder only where its entire output ABI matches."""
    from .prepare_dynamic_source_prefix_binding12630 import candidate

    if cached_reader:
        from .source_prefix_metadata_cache13100 import candidate

    outputs = {(tuple(m["shape"]), m["dtype"]):
               read(m["metadata"]["path"])["programs"][0]["outputs"][0]["desc"] for m in builds}
    if len(outputs) != len(builds):
        raise ValueError("Duplicate original initializer module geometry")
    layouts = {row["label"]: row for row in program["layouts"]}
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    descriptors = {}
    accepted, rejected = {}, []
    for block, index, creator in _first_use_sites(program, threshold):
        event = program["blocks"][block][index]
        layout = layouts[event["layout"]]
        item = modules[layout["binary_id"]]
        if item["path"] not in descriptors:
            if pin(item["path"]) != item:
                raise ValueError("Original input layout metadata changed")
            descriptors[item["path"]] = [[port["desc"] for port in p["inputs"]]
                                         for p in read(item["path"])["programs"]]
        original = descriptors[item["path"]][layout["program"]][layout["port"]]
        dtype = {0: "Float32", 2: "BFloat16"}[creator["data_type_enum"]]
        key = tuple(creator["shape"]), dtype
        if key not in outputs:
            raise ValueError("Missing original initializer module geometry")
        if original == outputs[key]:
            accepted.setdefault(block, []).append((index, creator))
        else:
            rejected.append(dict(block=block, event=index, source_call=event.get("source_call"),
                                 layout=event["layout"]))
    if not accepted:
        return None, [], rejected
    if not rejected:
        prepared, selected = candidate(program, builds, threshold)
        return prepared, selected, rejected

    # The original binder rechecks each unmodified creator, recipe and conversion
    # in first-use order. Its resulting annotations belong to those original sites.
    pairs = {block: [event for index, creator in sites
                     for event in (creator, program["blocks"][block][index])]
             for block, sites in accepted.items()}
    scope = dict(blocks=pairs, layouts=program["layouts"], modules=program["modules"],
                 initializers=program["initializers"])
    bound, selected = candidate(scope, builds, threshold)
    prepared = deepcopy(program)
    policy_key = "experimental_device_prefix_initializers"
    assert policy_key not in prepared
    prepared[policy_key] = bound[policy_key]
    assert len(selected) == sum(len(sites) for sites in accepted.values())
    for row in selected:
        block, local = row["block"], row["event"]
        assert local % 2 == 1
        index, creator = accepted[block][local // 2]
        assert row["original_creator"] == creator
        event = prepared["blocks"][block][index]
        assert "experimental_device_prefix_initializer" not in event
        event["experimental_device_prefix_initializer"] = row["annotation"]
        assert event == bound["blocks"][block][local]
        row["event"] = index
    # Invert the full graph in addition to the original binder's selected graph.
    inverse = deepcopy(prepared)
    inverse.pop(policy_key)
    for row in selected:
        annotation = inverse["blocks"][row["block"]][row["event"]].pop("experimental_device_prefix_initializer")
        assert annotation == row["annotation"]
    assert inverse == program
    return prepared, selected, rejected


def bind_compact_prefixes(program, builds, threshold, *, cached_reader=False):
    if PREFIX_POLICY not in program:
        return _exact_prefix_binding(program, builds, threshold, cached_reader=cached_reader)
    if not _workspace_prefix_only(program):
        raise ValueError("Existing prefix modules are not exclusively compiler workspace")

    # The original binder expects to own an empty registry. Run its exact
    # ABI and first-use proof on a view, then restore the independent PadOps.
    view = deepcopy(program)
    workspace = view.pop(PREFIX_POLICY)
    for block in view["blocks"].values():
        for event in block:
            event.pop(PREFIX_EVENT, None)
    bound, selected, rejected = _exact_prefix_binding(view, builds, threshold, cached_reader=cached_reader)
    if bound is None:
        return bound, selected, rejected

    used = {row["image"]["binary_id"] for row in program["modules"]}
    old_modules = [dict(row, role="compiler_workspace") for row in workspace["modules"]]
    used.update(row["binary_id"] for row in old_modules)
    new_modules = []
    ids = {}
    next_id = max(row["binary_id"] for row in old_modules) + 1
    for row in bound[PREFIX_POLICY]["modules"]:
        while next_id in used:
            next_id += 1
        if next_id >= 1 << 64:
            raise ValueError("No available original Native prefix identifier")
        ids[row["binary_id"]] = next_id
        new_modules.append(dict(row, binary_id=next_id, role="dynamic_source"))
        used.add(next_id)
    for name, operations in bound["blocks"].items():
        for event, original in zip(operations, program["blocks"][name], strict=True):
            tag = event.get(PREFIX_EVENT)
            old = original.get(PREFIX_EVENT)
            if tag is not None and old is not None:
                raise ValueError("Source prefix would overwrite an existing compiler workspace")
            if old is not None:
                event[PREFIX_EVENT] = deepcopy(old)
            if tag is not None:
                tag["binary_id"] = ids[tag["binary_id"]]
    # The original binder's selected tags can be shared with its output graph
    # or copied independently when some converted descriptors were rejected.
    for row in selected:
        row["annotation"] = bound["blocks"][row["block"]][row["event"]][PREFIX_EVENT]
    bound[PREFIX_POLICY] = dict(workspace, contract=MIXED_PREFIX, modules=old_modules + new_modules)
    return bound, selected, rejected


def _direct_dense_prefix_cohort(program):
    """Scope the original binder to the bodies staged before command recording."""
    variants = program["variant_schedule"]
    repetitions = {"first": 1, **{row["block"]: 2 for row in variants["cycle"]},
                   **{row["block"]: 1 for row in variants["startup"]}}
    block_order = sorted(repetitions)
    # The one-time bootstrap uses a separate genuine-completion policy.
    # Do not charge those owners to recurrent staging or compact them here.
    return dict(program, blocks={name: program["blocks"][name] for name in block_order}), repetitions


def _bind_direct_dense_cohort(program, cohort, builds, threshold):
    candidate, selected, rejected = bind_compact_prefixes(cohort, builds, threshold, cached_reader=True)
    if candidate is not None:
        candidate["blocks"] = {**program["blocks"], **candidate["blocks"]}
    return candidate, selected, rejected


def _direct_dense_prefix_threshold(program, replay_memory):
    if replay_memory is None:
        return 4 << 20
    from tt_finetune.runtime.dense_joint_checkpoint_lifetime import JOINT_INPUT_REPLAY_SCHEDULE
    from tt_finetune.runtime.dense_scaled_rms_memory import CONTRACT

    if pin(replay_memory["path"]) != replay_memory:
        raise ValueError("Original dense replay memory proof changed")
    replay = read(replay_memory["path"])
    geometry = program["geometry"]
    estimated = replay["estimated_device_bytes"]
    budget = replay["budget_bytes"]
    overlapping = replay["original_full_checkpoint_estimated_device_bytes"]
    if (replay["contract"] != CONTRACT
            or replay["replay_checkpoint_schedule"] != JOINT_INPUT_REPLAY_SCHEDULE
            or replay["physical_batch_size"] != geometry["B"]
            or replay["physical_sequence_buckets"] != [geometry["S"]]
            or replay["actual_completed_layer_cache_retirement"] is not True
            or replay["maximum_live_expanded_checkpoint_layers"] != 1
            or replay["inputs_are_original_joint_NOT_reported_SDK"] is not True
            or replay["device_budget_unchanged"] is not True
            or not all(type(value) is int for value in (estimated, budget, overlapping))
            or not 0 < estimated <= budget < overlapping):
        raise ValueError("Original dense replay memory proof is incompatible")
    return 1 << 20


def _direct_dense_prefix_sites(program, cohort, replay_memory, *, repetitions=None,
                               capacity=None, retained_bytes=0):
    threshold = _direct_dense_prefix_threshold(program, replay_memory)
    sites = list(_first_use_sites(cohort, threshold))
    if replay_memory is None and capacity is not None:
        staged = sum(repetitions[name] * factory["bytes"] for name, _, factory in sites)
        remaining = (capacity["command_budget_bytes"] - capacity["aligned_command_bytes"]
                     - retained_bytes)
        if staged > remaining:
            # The original compact reset tier can also use the current typed
            # staging cohort. Its choice does not require a past failed upload.
            smaller = list(_first_use_sites(cohort, 1 << 20))
            if len(smaller) > len(sites):
                threshold, sites = 1 << 20, smaller
            frozen = _direct_frozen_prefix_tier(program, cohort)
            if frozen is not None:
                threshold, sites = frozen
    if threshold < 4 << 20 and any(
            factory["data_type_enum"] not in (0, 2) or len(factory["shape"]) not in (2, 3, 4)
            or factory["shape"][-1] < 32
            or program["initializers"][factory["initializer"]]["kind"] != "source_defined_dense_identity_v1"
            for _, _, factory in sites):
        # Retain the established tier when a smaller upload is outside the
        # original dense prefix compiler's ABI.
        threshold = 4 << 20
        sites = list(_first_use_sites(cohort, threshold))
    return threshold, sites


def _direct_frozen_prefix_tier(program, cohort):
    """Select the original compact prefix tier for typed loss compaction."""
    from .bf16_loss_layout import PROOF as TILED_LOSS
    from .normalization import POSTLINK_PRIVATE_PREFIX, original_loss_compaction_prefix_ports

    dependency = program.get(TILED_LOSS)
    if dependency is not None:
        if pin(dependency["path"]) != dependency:
            raise ValueError("Original tiled loss handoff changed before compact staging")
        receipt = read(dependency["path"])
        owners = {row["proof"]["linker"]["owner"] for row in receipt["changes"]}
        if "projection_to_compaction" not in owners:
            return None
    elif (not program.get(POSTLINK_PRIVATE_PREFIX, {}).get("original_loss_compaction_ports")
          and not original_loss_compaction_prefix_ports(program)):
        return None
    authority = read(FROZEN_PREFIX_AUTHORITY)
    threshold = authority["lower_source_bytes"]
    # The original emitter accepts typed shapes within the qualified size
    # range. The binder matches the complete output descriptor at each site.
    if not _first_use_shapes(cohort, threshold):
        return None
    sites = list(_first_use_sites(cohort, threshold))
    if any(factory["bytes"] > authority["upper_source_bytes"] for _, _, factory in sites):
        return None
    return threshold, sites


def _matches_cached_prefix_reader(identity, expected):
    if identity["sha256"] == expected:
        return True
    # The packaged reader scopes the original binder import to this package.
    # Verify the complete original reader after reversing only that import.
    source = Path(identity["path"]).read_bytes()
    packaged = b"\nfrom . import prepare_dynamic_source_prefix_binding12630 as original\n"
    historical = b"\nimport prepare_dynamic_source_prefix_binding12630 as original\n"
    return (sha256(source).hexdigest() == identity["sha256"]
            and source.count(packaged) == 1
            and sha256(source.replace(packaged, historical, 1)).hexdigest() == expected)


def _restore_direct_streamed_cohort(program):
    """Compact exact streamed owners alongside the already bound dense owners."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from functools import cache
    import torch
    from tt_finetune.runtime.streamed_layer import streamed_destination_tag
    from . import direct_initializers, source_prefix_metadata_cache13100 as original_binder
    from .structural import initializer_role

    variants = program["variant_schedule"]
    if variants["startup"] or len(variants["cycle"]) != 1:
        return program, None
    policy = program[PREFIX_POLICY]
    if policy["contract"] != DYNAMIC_PREFIX:
        return program, None

    authority = read(BOUNDED_PREFIX_AUTHORITY)
    dependencies = [pin(BOUNDED_PREFIX_AUTHORITY), pin(__file__),
                    pin(original_binder.__file__), pin(original_binder.original.__file__),
                    pin(direct_initializers.__file__), pin(inspect.getfile(streamed_destination_tag)),
                    pin(inspect.getfile(initializer_role))]
    if (authority["schema"] != "ORIGINAL_SOURCE_EXACT_PREPARED_PREFIX_MODULES_V1"
            or not _matches_cached_prefix_reader(dependencies[2], authority["cached_descriptor_reader"])
            or dependencies[3]["sha256"] != authority["original_binder"]):
        raise ValueError("Original streamed scratch transport authority changed")
    catalog = {(tuple(row["shape"]), row["dtype"]): row for row in authority["modules"]}
    layouts = {row["label"]: row for row in program["layouts"]}
    module_rows = {row["image"]["binary_id"]: row for row in program["modules"]}
    initializers = program["initializers"]
    uses = Counter(cell for events in program["blocks"].values() for event in events for cell in event["inputs"])
    uses.update(row["source"] for block in variants["cycle"]
                for key in ("entry_bindings", "bindings", "final_bindings")
                for row in block[key] if row["kind"] == "cell")
    uses.update(row["source"] for row in variants["startup_final_bindings"] if row["kind"] == "cell")
    creator_uses = Counter(event["initializer"] for events in program["blocks"].values()
                           for event in events if "initializer" in event)
    cycle = variants["cycle"][0]["block"]

    def owner_sites(block):
        events = program["blocks"][block]
        for index, (factory, conversion) in enumerate(zip(events, events[1:]), 1):
            if (factory["kind"] in ("create_owned_host", "create_borrowed_host")
                    and "initializer" in factory and len(factory["outputs"]) == 1
                    and uses[factory["outputs"][0]] == 1 and creator_uses[factory["initializer"]] == 1
                    and conversion["kind"] == "toLayout" and conversion["inputs"] == factory["outputs"]
                    and conversion["retain_option"] == 1 and PREFIX_EVENT not in conversion):
                yield index, factory, conversion

    def factory_abi(factory):
        return tuple(factory["shape"]), tuple(factory["stride"]), factory["data_type_enum"], factory["itemsize"], factory["bytes"]

    steps = program["experimental_owned_forward"]["training_steps"]
    recurring = {}
    for _, factory, _ in owner_sites(cycle):
        row = initializers[factory["initializer"]]
        if row["kind"] != "source_defined_streamed_identity_v1" or row["runtime_step_origin"] != 2:
            continue
        layer, space = row["layer"], row["namespace"]
        stride, serial = row["serial_stride_per_step"], row["serial_at_origin"]
        if not (0 <= layer < 1 << 17 and 0 <= space < 1 << 17 and 0 < stride < serial
                and serial + max(0, steps - 2) * stride < 1 << 32):
            continue
        key = layer, space, serial - stride
        recurring[key] = None if key in recurring else (row, factory_abi(factory), factory["initializer"])

    pairs, selected_sites, recipes = {}, {}, {}
    paired_recurring = set()
    startup_literals = []
    port_dependencies = {}
    builds = {}

    @cache
    def metadata(binary):
        module = module_rows[binary]
        for dep in (module["image"], module["metadata"]):
            if pin(dep["path"]) != {key: value for key, value in dep.items() if key != "binary_id"}:
                raise ValueError("Original streamed scratch consumer changed")
        return read(module["metadata"]["path"])["programs"]

    @cache
    def prefix_module(key):
        row = dict(catalog[key])
        for field in ("image", "metadata"):
            dep = row[field]
            path = BOUNDED_PREFIX_AUTHORITY.parent / dep["path"]
            row[field] = dict(dep, path=str(path))
            if pin(path) != row[field]:
                raise ValueError("Original streamed scratch prefix module changed")
        desc = read(row["metadata"]["path"])["programs"][0]["outputs"][0]["desc"]
        return row, desc

    for name in ("first", cycle):
        for index, factory, event in owner_sites(name):
            init = factory["initializer"]
            row = initializers[init]
            shape, stride, type_enum, itemsize, length = factory_abi(factory)
            dtype = {(0, 4): "Float32", (2, 2): "BFloat16"}.get((type_enum, itemsize))
            if (not authority["lower_source_bytes"] <= length <= authority["upper_source_bytes"]
                    or (shape, dtype) not in catalog
                    or stride != tuple(prod(shape[d+1:]) for d in range(len(shape)))
                    or prod(shape) * itemsize != length
                    or row["bytes"] != length or row["offset"] != 0
                    or row["origin"] != "ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"):
                continue
            if name == "first":
                if row["kind"] != "original_literal_prefix_zero_tail_v1":
                    continue
                raw = bytes(row["literal_prefix"])
                if len(raw) != row["literal_prefix_bytes"] or len(raw) != 11 * itemsize:
                    continue
                try:
                    tag = initializer_role(factory, raw)
                except AssertionError:
                    continue
                if tag["role"] != "STREAMED_DESTINATION_IDENTITY_TAG_V1":
                    continue
                match = recurring.get((tag["layer"], tag["namespace"], tag["serial"]))
                if match is None or match[1] != factory_abi(factory):
                    continue
                steady, _, paired_key = match
                tag_words = streamed_destination_tag(tag["layer"], tag["namespace"], tag["serial"])
                torch_dtype = torch.float32 if dtype == "Float32" else torch.bfloat16
                exact = bytes(direct_initializers.tensor_bytes(torch.tensor(tag_words, dtype=torch_dtype)))
                if raw != exact:
                    continue
                original_literal = row
                row = dict(steady, runtime_step_origin=1, serial_at_origin=tag["serial"],
                           sha256=row["sha256"])
            elif init not in paired_recurring:
                continue
            if row["data_type_enum"] != type_enum or row["itemsize"] != itemsize:
                continue
            if name == "first":
                paired_recurring.add(paired_key)

            layout = layouts[event["layout"]]
            module, original_desc = prefix_module((shape, dtype))
            binary = layout["binary_id"]
            desc = metadata(binary)[layout["program"]]["inputs"][layout["port"]]["desc"]
            if desc != original_desc:
                continue
            if name == "first":
                startup_literals.append((raw, length, original_literal))
            builds[(shape, dtype)] = module
            port_dependencies[binary] = [
                {key: value for key, value in dep.items() if key != "binary_id"}
                for dep in (module_rows[binary]["image"], module_rows[binary]["metadata"])]
            borrowed = dict(factory, kind="create_borrowed_host")
            local = pairs.setdefault(name, [])
            selected_sites[name, len(local) + 1] = index, borrowed
            local.extend((borrowed, event))
            recipes[init] = row

    if not selected_sites:
        return program, None
    store = direct_initializers.DirectInitializerStore(None)

    def verify_literal(item):
        raw, length, original_literal = item
        if store.prefix(raw, length) != original_literal:
            raise ValueError("Original streamed scratch initializer bytes or digest changed")

    with ThreadPoolExecutor(max_workers=4) as hashing:
        for _ in hashing.map(verify_literal, startup_literals):
            pass
    bound, selected = original_binder.candidate(dict(blocks=pairs, layouts=program["layouts"],
        modules=program["modules"], initializers=recipes), list(builds.values()),
        authority["lower_source_bytes"])
    if len(selected) != len(selected_sites):
        raise ValueError("Original streamed scratch binder changed its exact typed cohort")

    extra_modules = bound[PREFIX_POLICY]["modules"]
    used = set(module_rows) | {row["binary_id"] for row in policy["modules"]}
    ids = {}
    metadata_by_image = {row["image"]["sha256"]: row["metadata"] for row in builds.values()}
    for entry in extra_modules:
        previous = entry["binary_id"]
        while entry["binary_id"] in used:
            entry["binary_id"] += 1
        used.add(entry["binary_id"])
        ids[previous] = entry["binary_id"]
        entry["metadata"] = metadata_by_image[entry["image"]["sha256"]]

    blocks = {name: list(events) for name, events in program["blocks"].items()}
    for row in selected:
        name = row["block"]
        index, factory = selected_sites[name, row["event"]]
        annotation = dict(row["annotation"], binary_id=ids[row["annotation"]["binary_id"]])
        blocks[name][index - 1] = factory
        blocks[name][index] = dict(blocks[name][index], **{PREFIX_EVENT: annotation})

    result = dict(program, blocks=blocks, initializers={**initializers, **recipes},
                  **{PREFIX_POLICY: dict(policy, modules=policy["modules"] + extra_modules)})
    proof = dict(count=len(selected), sites_sha256=sha256(json.dumps(
        sorted((name, index) for (name, _), (index, _) in selected_sites.items()),
        separators=(",", ":")).encode()).hexdigest(),
        original_HOST_logical_bytes=sum(row["logical_HOST_source_bytes"] for row in selected),
        dependencies=[*dependencies, *(dep for group in port_dependencies.values() for dep in group),
                      *(row[key] for row in builds.values() for key in ("image", "metadata"))])
    return result, proof


DIRECT_PAGED_PREFIX_PROOF = "original_direct_paged_prefix"


def _bind_original_direct_paged_prefix(program):
    """Compose the original dense and streamed owners for the bounded typed graph."""
    from .direct_placement import bind_optimized_phases

    recording = program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
    schedule = program["variant_schedule"]
    if ("direct_placement_scope" not in program or recording is None or program.get("trace_replay") is not False
            or "device_schedule" in program or PREFIX_POLICY in program or EPOCH_RESET_TARGETS in program
            or schedule["startup"] or [row["block"] for row in schedule["cycle"]] != ["cycle_0"]
            or set(program["blocks"]) != {"initialization", "first", "cycle_0", "finalization"}):
        return None
    authority = read(BOUNDED_PREFIX_AUTHORITY)
    if (authority["schema"] != "ORIGINAL_SOURCE_EXACT_PREPARED_PREFIX_MODULES_V1"
            or recording["runtime_source_manifest_sha256"] != authority["qualified_runtime_source_manifest_sha256"]):
        return None
    threshold = authority["lower_source_bytes"]
    shapes = _first_use_shapes(program, threshold)
    builds = []
    for module in authority["modules"]:
        if (tuple(module["shape"]), module["dtype"]) not in shapes:
            continue
        selected = dict(module)
        for kind in ("image", "metadata"):
            item = module[kind]
            identity = dict(item, path=str(BOUNDED_PREFIX_AUTHORITY.parent / item["path"]))
            if pin(identity["path"]) != identity:
                raise ValueError("Original paged prefix module changed")
            selected[kind] = identity
        builds.append(selected)
    if not builds or len(shapes) != len(builds):
        return None
    dense, selected, rejected = bind_compact_prefixes(program, builds, threshold, cached_reader=True)
    if dense is None or not selected or rejected:
        return None
    by_sha = {item["image"]["sha256"]: item["metadata"] for item in builds}
    for module in dense[PREFIX_POLICY]["modules"]:
        module["metadata"] = by_sha[module["image"]["sha256"]]
    result, streamed = _restore_direct_streamed_cohort(dense)
    if streamed is None:
        return None
    cohort = []
    for block, events in result["blocks"].items():
        for op in events:
            if PREFIX_EVENT in op:
                creator = op[PREFIX_EVENT]["factory"]
                entry = creator["shape"], creator["data_type_enum"], creator["bytes"]
                cohort.append((block, *entry))
                if block == "cycle_0":
                    # The original receipt included a compatibility copy of
                    # the recurring body. Do not give it a runtime owner.
                    cohort.append(("body", *entry))
    digest = sha256(json.dumps(sorted(cohort), separators=(",", ":")).encode()).hexdigest()
    if digest != authority["original_paged_prefix_cohort_sha256"]:
        return None
    result = bind_optimized_phases(program, result)
    return result, dict(authority=pin(BOUNDED_PREFIX_AUTHORITY), dense_sites=len(selected),
                        dense_modules=builds, streamed=streamed, original_cohort_sha256=digest)


def prepare_direct_paged_prefix(program, *, directory):
    """Bind the original typed compact ports before device schedule selection."""
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    bound = _bind_original_direct_paged_prefix(program)
    if bound is None:
        raise ValueError("Original paged compact prefix did not prove the complete typed owner cohort")
    result, proof = bound
    directory.mkdir()
    parent, review = directory / "INPUT.json", directory / "PROOF.json"
    with parent.open("x") as stream:
        json.dump(program, stream, separators=(",", ":"))
    with review.open("x") as stream:
        json.dump(dict(proof, parent=pin(parent)), stream, indent=2)
    # Include the selected compact initializer programs in the base that the
    # later Reader rewrite compares against its own resource census.
    result["experimental_adaptive_L1_workspace"] = prepare_l1_policy(result, directory)
    return dict(result, **{DIRECT_PAGED_PREFIX_PROOF: pin(review)})


def _verified_direct_paged_prefix(program):
    """Replay the paged compact prefix proof from immutable compiled inputs."""
    receipt = program[DIRECT_PAGED_PREFIX_PROOF]
    if pin(receipt["path"]) != receipt:
        raise ValueError("Original direct paged prefix receipt changed")
    proof = read(receipt["path"])
    parent = proof["parent"]
    if pin(parent["path"]) != parent:
        raise ValueError("Original direct paged prefix input changed")
    source = read(parent["path"])
    bound = _bind_original_direct_paged_prefix(source)
    if bound is None:
        raise ValueError("Original direct paged prefix no longer proves its typed owner cohort")
    selected, actual = bound
    fields = ("blocks", "initializers", "layouts", "ports", "variant_schedule", PREFIX_POLICY,
              "direct_placement_scope", "direct_physical_boundaries")
    if (dict(actual, parent=parent) != proof
            or any(selected[key] != program[key] for key in fields)):
        raise ValueError("Original direct paged prefix proof differs from the invocation")
    dependencies = [receipt, parent, proof["authority"], *proof["streamed"]["dependencies"]]
    dependencies.extend(item[key] for item in proof["dense_modules"] for key in ("image", "metadata"))
    return source, tuple({item["path"]: item for item in dependencies}.values())


def verify_direct_paged_prefix(program):
    """Return the complete compact prefix dependency closure."""
    return _verified_direct_paged_prefix(program)[1]


def original_direct_paged_composition_input(program):
    """Verify physical Reader replacements before reopening the logical seal."""
    from .original_backward_mask_cache import (
        BOUNDED_PROOF, SELECTION_OWNER, proof_dependencies as mask_dependencies,
    )
    from .original_batched_publication import PROOF, OWNER, proof_dependencies as publication_dependencies
    from tt_finetune.runtime.native_kernel_variants import verify_qualified_kernel_variant

    source, _ = _verified_direct_paged_prefix(program)
    stable = ("completion_keep_cells", "original_optimization_composition", "original_direct_paged_binding",
              "source_HOST_creation_lowering", "numerical_images_modified",
              "no_physical_alias_or_readonly_credit", "attention_output_rows_contract",
              "experimental_attention_output_rows", "original_head_loss_owned_region",
              "original_head_loss_owned_regions")
    if (DIRECT_PAGED_PREFIX_PROOF in source
            or any(source.get(key) != program.get(key) for key in stable)
            or program["experimental_owned_forward"]["phase_plan"]
                != source["experimental_owned_forward"]["phase_plan"]):
        raise ValueError("Original paged physical preparation changed its logical compiler inputs")
    original_variants = source.get("qualified_kernel_variants", ())
    variants = program.get("qualified_kernel_variants", ())
    physical = variants[len(original_variants):]
    transforms = {PROOF: (OWNER, publication_dependencies), BOUNDED_PROOF: (SELECTION_OWNER, mask_dependencies)}
    active = {owner for key, (owner, _) in transforms.items() if key in program}
    if (tuple(variants[:len(original_variants)]) != tuple(original_variants)
            or {row.get("selection_owner") for row in physical} != active
            or active != {OWNER, SELECTION_OWNER}):
        raise ValueError("Original paged physical preparation lacks the original Reader passes")
    for _, verify in transforms.values():
        verify(program)
    replacements = {row["binary_id"]: row for row in physical}
    if len(replacements) != len(physical) or len(source["modules"]) != len(program["modules"]):
        raise ValueError("Original paged physical preparation changed its module identities")
    for logical, current in zip(source["modules"], program["modules"], strict=True):
        binary = logical["image"]["binary_id"]
        variant = replacements.pop(binary, None)
        if variant is None:
            if current != logical:
                raise ValueError("Original paged physical preparation has an unproved module replacement")
        else:
            if (variant["source_image"] != logical["image"]
                    or variant["source_metadata"] != logical["metadata"]
                    or current["image"]["binary_id"] != binary):
                raise ValueError("Original paged Reader replacement changed its exact logical parent")
            verify_qualified_kernel_variant(current, logical["image"]["path"], variant)
    if replacements:
        raise ValueError("Original paged physical preparation contains unused Reader proofs")
    return source


def _dense_prefix_retained_initial_dram(program):
    from .memory_policy import retained_initial_state_floor, retained_static_upload_bytes

    state = retained_initial_state_floor(program)
    return dict(static_upload_bytes=retained_static_upload_bytes(program),
                optimizer_state_bytes=state["bytes"] if state else 0)


def prepare_direct_dense_prefixes(program, *, observation, runtime_contract, directory, replay_memory=None):
    """Use the original device prefix initializer for a dense staging deficit."""
    from .memory_policy import pre_model_command_capacity
    from .planning import (
        DIRECT_DENSE_PREFIX_COMPOSITIONS, _ordered_blocks_identity,
        verify_direct_attention_images, verify_direct_placement,
    )
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    if (not __debug__
            or PREFIX_POLICY in program or program.get("trace_replay") is not False
            or "original_typed_compact_prefix_v3" not in runtime_contract["runtime_capabilities"]):
        return program
    cohort, repetitions = _direct_dense_prefix_cohort(program)
    scope = program["direct_placement_scope"]
    phases = program["direct_physical_boundaries"]["phase_partitions"]
    blocks = {name: program["blocks"][name] for name in phases}
    digest = verify_direct_placement(program, phases, blocks)
    capacity = pre_model_command_capacity(program, observation)
    if capacity is None or not capacity["full_command_possible"]:
        return program
    retained = _dense_prefix_retained_initial_dram(program)
    retained_bytes = sum(retained.values())
    threshold, sites = _direct_dense_prefix_sites(program, cohort, replay_memory,
        repetitions=repetitions, capacity=capacity, retained_bytes=retained_bytes)
    if not sites or any(program["initializers"][factory["initializer"]]["kind"]
                        != "source_defined_dense_identity_v1" for _, _, factory in sites):
        return program
    staged_bytes = sum(repetitions[name] * factory["bytes"] for name, _, factory in sites)
    post_command = capacity["command_budget_bytes"] - capacity["aligned_command_bytes"]
    if staged_bytes + retained_bytes <= post_command:
        return program
    if program.get("numerical_images_modified") is not False:
        if "original_optimization_composition" not in program:
            return program
        proof = verify_direct_attention_images(program, digest)
        # These links preserve the caller-owned staging conversions. The
        # compact binder rechecks the final typed destination after linking.
        if proof["contract"] not in DIRECT_DENSE_PREFIX_COMPOSITIONS:
            return program
    shapes = sorted(_first_use_shapes(cohort, threshold))
    if not shapes:
        return program

    from .prepare_source_prefix_modules12621 import emit
    from . import source_prefix_metadata_cache13100 as binder

    out = directory / "original-dense-prefix"
    out.mkdir()
    builds = [emit(list(shape), dtype, out / str(index)) for index, (shape, dtype) in enumerate(shapes)]
    # The linker assigns initializer IDs in the sorted cohort order, which
    # stays stable when the whole program is round-tripped through JSON.
    candidate, selected, rejected = _bind_direct_dense_cohort(program, cohort, builds, threshold)
    if candidate is None:
        return program
    metadata = {row["image"]["sha256"]: row["metadata"] for row in builds}
    for prefix in compact_source_modules(candidate):
        prefix["metadata"] = metadata[prefix["image"]["sha256"]]
    candidate, streamed = _restore_direct_streamed_cohort(candidate)
    candidate["experimental_adaptive_L1_workspace"] = prepare_l1_policy(candidate, out)
    candidate["direct_placement_scope"] = dict(scope, ordered_blocks_sha256=_ordered_blocks_identity(
        {name: candidate["blocks"][name] for name in phases}))
    verify_direct_placement(candidate, phases, {name: candidate["blocks"][name] for name in phases})
    sources = [pin(inspect.getfile(emit)), pin(binder.__file__), pin(binder.original.__file__)]
    if threshold < 1 << 20:
        sources.append(pin(FROZEN_PREFIX_AUTHORITY))
    proof = out / "ORIGINAL_DENSE_PREFIX.json"
    with proof.open("x") as stream:
        json.dump(dict(source=sources,
            observation=observation, command_capacity=capacity, threshold_bytes=threshold,
            builds=builds, training_staging_blocks=list(cohort["blocks"]),
            original_dense_replay_memory=replay_memory,
            staged_literal_bytes_before_prefix=staged_bytes, retained_initial_DRAM=retained,
            selected=[[row["block"], row["event"]] for row in selected],
            rejected_layouts=rejected, physical_fit_verified=False,
            **({"original_command_pressure_selects_tier": True} if threshold == 1 << 20 and replay_memory is None else {}),
            **({"streamed": streamed} if streamed is not None else {})), stream, indent=2)
        stream.write("\n")
    return dict(candidate, original_direct_dense_prefix=pin(proof))


def verify_direct_dense_prefixes(program, linked):
    """Reproduce the physical annotation on the sealed optimized instructions."""
    identity = program["original_direct_dense_prefix"]
    if pin(identity["path"]) != identity:
        raise ValueError("Original dense prefix receipt changed")
    proof = read(identity["path"])
    for item in (proof["observation"], *proof["source"]):
        if pin(item["path"]) != item:
            raise ValueError("Original dense prefix authority changed")
    builds = proof["builds"]
    metadata = {}
    for build in builds:
        if any(pin(build[key]["path"]) != build[key] for key in ("metadata", "image")):
            raise ValueError("Original dense prefix module changed")
        metadata[build["image"]["sha256"]] = build["metadata"]
    if "training_staging_blocks" in proof:
        cohort, repetitions = _direct_dense_prefix_cohort(linked)
        capacity = None
        retained_bytes = 0
        if "retained_initial_DRAM" in proof or proof.get("original_command_pressure_selects_tier") is True:
            from .memory_policy import pre_model_command_capacity

            capacity = pre_model_command_capacity(linked, proof["observation"])
            if capacity is None or not capacity["full_command_possible"] or capacity != proof["command_capacity"]:
                raise ValueError("Original dense prefix command pressure changed")
        if "retained_initial_DRAM" in proof:
            retained = _dense_prefix_retained_initial_dram(linked)
            if retained != proof["retained_initial_DRAM"]:
                raise ValueError("Original dense prefix initialized DRAM requirements changed")
            retained_bytes = sum(retained.values())
        threshold, sites = _direct_dense_prefix_sites(linked, cohort, proof.get("original_dense_replay_memory"),
            repetitions=repetitions, capacity=capacity, retained_bytes=retained_bytes)
        if proof["threshold_bytes"] != threshold:
            raise ValueError("Original dense prefix memory threshold changed")
        if proof["training_staging_blocks"] != list(cohort["blocks"]):
            raise ValueError("Original dense prefix staging scope changed")
        staged_bytes = sum(repetitions[name] * factory["bytes"] for name, _, factory in sites)
        if staged_bytes != proof["staged_literal_bytes_before_prefix"]:
            raise ValueError("Original dense prefix staging bytes changed")
        if "retained_initial_DRAM" in proof and (
                staged_bytes + retained_bytes <= capacity["command_budget_bytes"] - capacity["aligned_command_bytes"]):
            raise ValueError("Original dense prefix staging pressure did not reproduce")
        expected, selected, rejected = _bind_direct_dense_cohort(
            linked, cohort, builds, proof["threshold_bytes"])
    else:
        if "block_order" in proof:
            block_order = sorted(linked["blocks"])
            if proof["block_order"] != block_order:
                raise ValueError("Original dense prefix block identity changed")
            linked = dict(linked, blocks={name: linked["blocks"][name] for name in block_order})
        expected, selected, rejected = bind_compact_prefixes(
            linked, builds, proof["threshold_bytes"], cached_reader=True)
    if (expected is None or rejected != proof["rejected_layouts"]
            or [[row["block"], row["event"]] for row in selected] != proof["selected"]):
        raise ValueError("Original dense prefix selection did not reproduce")
    for module in compact_source_modules(expected):
        module["metadata"] = metadata[module["image"]["sha256"]]
    if "streamed" in proof:
        expected, streamed = _restore_direct_streamed_cohort(expected)
        if streamed != proof["streamed"]:
            raise ValueError("Original streamed scratch prefix receipt did not reproduce")
    if any(program[field] != expected[field] for field in ("blocks", "initializers", PREFIX_POLICY)):
        raise ValueError("Original dense prefix annotation changed the sealed compiler output")
    return expected


def _matches_source_upload(program, phase, requested_bytes, *, padded=False):
    """Bind an early to_device allocation to the exact original HOST factory."""
    block, marker, call = phase.removeprefix("prelaunch_input_staging_").rpartition("_source_")
    if not marker or not call.isdecimal():
        return False
    events = program["blocks"].get(block, ())
    for index, event in enumerate(events):
        if event["kind"] != "toLayout" or event.get("source_call") != int(call):
            continue
        source, = event["inputs"]
        for producer in reversed(events[:index]):
            if source not in producer["outputs"]:
                continue
            initializer = program["initializers"].get(producer.get("initializer"), {})
            size = producer.get("bytes")
            if padded:
                shape = producer.get("shape", ())
                if not 2 <= len(shape) <= 4 or producer.get("data_type_enum") not in (0, 2):
                    return False
                tile_rows = (shape[-2] + 31) // 32
                tile_columns = (shape[-1] + 31) // 32
                size = prod(shape[:-2]) * tile_rows * tile_columns * 1024 * producer["itemsize"]
                if size <= producer.get("bytes", 0):
                    return False
            return (producer["kind"] == "create_borrowed_host"
                    and "dynamic_role" not in producer
                    and size == requested_bytes
                    and initializer.get("kind") in ("source_defined_dense_identity_v1",
                                                     "source_defined_streamed_identity_v1"))
    return False


def source_staging_origin(program, phase, error, requested_bytes):
    """Identify the actual captured conversion that failed during staging."""
    if "TilizeDeviceOperation::create_output_tensors" in error:
        return "tilize"
    if ("TilizeWithValPaddingDeviceOperation::create_output_tensors" in error
            and _matches_source_upload(program, phase, requested_bytes, padded=True)):
        return "padded_tilize"
    if ("enqueue_write_tensor" in error
            and _matches_source_upload(program, phase, requested_bytes)):
        return "original_source_to_device"
    return None


def _precommand_source_prefix_boundary(program, failure):
    from .memory_policy import verified_workspace_admission

    capacity = failure.get("workspace_admission") or {}
    if (capacity.get("stage") != "BEFORE_COMMAND_PLACEHOLDER"
            or not str(failure.get("phase", "")).startswith("prelaunch_input_staging_")
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program.get("trace_replay") is not False
            or "experimental_adaptive_L1_workspace" not in program
            or PREFIX_POLICY in program and not _workspace_prefix_only(program)):
        return None
    capacity = verified_workspace_admission(failure, program)
    if not capacity["command_placeholder_possible"]:
        # The original command-staging guard reports the same contiguous
        # allocation constraint before MeshBuffer::create can hit it.
        if "eager_snapshot_owners" in capacity:
            raise ValueError("Pre-command shortage cannot include an eager snapshot pool")
        return capacity, "command_reservation_after_original_staging", 32768
    if (capacity["free_per_bank"] - capacity["command_placeholder_bytes"] // capacity["banks"]
            <= capacity["required_strictly_more_than_per_bank"]):
        return None
    # Use the archived 4 MiB recipe when the first-use cohort is identical.
    # The initializer and lifetime validators still check every selected port.
    threshold = 4 << 20
    sites = sorted((block, index, factory["source_call"], factory["bytes"], factory["shape"],
                    factory["data_type_enum"], program["blocks"][block][index]["source_call"],
                    program["initializers"][factory["initializer"]]["kind"])
                   for block, index, factory in _first_use_sites(program, threshold))
    digest = sha256(json.dumps(sites, separators=(",", ":")).encode()).hexdigest()
    if digest != "18fde769e6cba7180eaab652934c86842f8adb7c901635cd007e47bc970f4aac":
        return None
    return capacity, "verified_precommand_fragmentation", threshold


def compact_initialization_boundary(program, failure):
    """Resolve the original compact retry trigger for planning and verification."""
    from tt_finetune.memory import parse_tt_oom_boundary

    phase = failure.get("phase")
    error = failure.get("error")
    if failure.get("status") == "PRE_EXECUTION_WORKSPACE_DECLINED":
        if failure.get("device_close_failure_owners_quarantined") is not False:
            return None
        return _precommand_source_prefix_boundary(program, failure)
    command_reservation = phase == "prelaunch_command_storage_reservation"
    if (not isinstance(phase, str)
            or not (phase.startswith("prelaunch_input_staging_") or command_reservation)
            or failure.get("status") != "FAILED"
            or failure.get("device_close_failure_owners_quarantined") is not False
            or not isinstance(error, str)
            or "experimental_adaptive_L1_workspace" not in program
            or PREFIX_POLICY in program and not _workspace_prefix_only(program)
            or program.get("trace_replay") is not False):
        return None
    boundary = parse_tt_oom_boundary(error)
    if not boundary or boundary["bank_count"] <= 0:
        return None
    requested_per_bank = boundary["request"] // boundary["bank_count"]
    if requested_per_bank <= 0 or requested_per_bank <= boundary["largest"]:
        return None
    if command_reservation:
        # This reservation follows all original input staging. Compact only
        # the existing exact-layout source initializers. Keep both the command
        # hole and the allocator safety reserve at their original sizes.
        command_bound = program["experimental_owned_forward"]["command_storage_bound_bytes"]
        alignment = boundary["bank_count"] * 4096
        aligned_command_bound = (command_bound + alignment - 1) // alignment * alignment
        if boundary["request"] != aligned_command_bound or "MeshBuffer::create" not in error:
            return None
        origin = "command_reservation_after_original_staging"
        threshold = 32768
    else:
        if "LayoutConverter::handleHostInputLayoutNoTypecast" not in error:
            return None
        origin = source_staging_origin(program, phase, error, boundary["request"])
        if origin is None:
            return None
        threshold = max(32768, 1 << (requested_per_bank.bit_length() - 1))
    return boundary, origin, threshold


def compose_scoped_prefix_retirement(program, boundary, origin):
    """Carry the original dependency cuts into a compatible compact staging plan."""
    if (program["schema"] != "experimental_compact_native_device_template_scopes_v1"
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program["owner_completion_retirement"]["points"]
            or origin not in ("tilize", "padded_tilize", "original_source_to_device")
            or boundary["request"] > boundary["free_aggregate_bytes"]):
        return program, None
    from .ownership import original_pressure_retirement_retry

    result = original_pressure_retirement_retry(program)
    return result if result is not None else (program, None)


def original_source_prefix_retry(program, failure, directory, *, workspace_handoff=None):
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    trigger = compact_initialization_boundary(program, failure)
    if trigger is None:
        return None
    boundary, origin, measured_threshold = trigger
    if (failure.get("status") == "PRE_EXECUTION_WORKSPACE_DECLINED"
            and (workspace_handoff or {}).get("workspace_capacity") != boundary):
        raise ValueError("Original compact initialization requires the closed workspace handoff")
    threshold, retained = source_prefix_threshold(program, measured_threshold)
    phase = failure["phase"]
    shapes = _first_use_shapes(program, threshold)
    if not shapes:
        return None

    program, pressure = compose_scoped_prefix_retirement(program, boundary, origin)

    # The original compiler tools own code generation, first-use bindings,
    # exact layout matching, and the inverse check of the numerical graph.
    from . import prepare_dynamic_source_prefix_binding12630 as original_binding
    from . import prepare_source_prefix_modules12621 as original_factory

    directory.mkdir()
    builds = []
    for shape, dtype in sorted(shapes):
        name = dtype + "-" + "x".join(map(str, shape))
        builds.append(original_factory.emit(list(shape), dtype, directory / name))
    prepared, selected, rejected = bind_compact_prefixes(program, builds, threshold)
    if not selected:
        (directory / "REJECTED_ABI.json").write_text(json.dumps(dict(
            reason="EXACT_ORIGINAL_SOURCE_LAYOUT_DESCRIPTOR_REQUIRED")) + "\n")
        return None

    modules = {row["image"]["sha256"]: row for row in builds}
    dynamic_modules = compact_source_modules(prepared)
    for row in dynamic_modules:
        row["metadata"] = modules[row["image"]["sha256"]]["metadata"]
    from .preparation_lifetimes import IncompatibleEpochResetOwners, prefix_epoch_reset_targets

    epoch_key = "experimental_epoch_disjoint_reset_targets"
    try:
        effective, epoch_projection = prefix_epoch_reset_targets(prepared, program.get(epoch_key))
    except IncompatibleEpochResetOwners as error:
        (directory / "INCOMPATIBLE_EPOCH_RESET_OWNERS.json").write_text(json.dumps(dict(reason=str(error))) + "\n")
        return None
    if epoch_projection is not None:
        prepared[epoch_key] = effective
    prior_l1 = program["experimental_adaptive_L1_workspace"]
    new_l1 = prepare_l1_policy(prepared, directory)
    # Preserve every previously installed device guard in the original policy.
    prepared["experimental_adaptive_L1_workspace"] = {**prior_l1, **new_l1}
    sources = [pin(inspect.getfile(module)) for module in (original_binding, original_factory)]
    receipt = dict(source=pin(__file__), original_implementation_sources=sources,
                   failed_phase=phase, actual_bank_boundary=boundary, threshold_bytes=threshold,
                   staging_allocation_origin=origin, measured_threshold_bytes=measured_threshold,
                   original_retained_decoder_prefix_authority=retained,
                   selected_source_calls=[dict(block=row["block"], event=row["event"],
                                               source_call=row["original_creator"]["source_call"])
                                          for row in selected],
                   original_large_upload_requested_bytes=sum(
                       row["logical_HOST_source_bytes"] for row in selected),
                   prelaunch_physical_DRAM_savings_measured=False,
                   original_numerical_images_and_lifetimes_unchanged=True,
                   complete_source_and_physical_qualification_required=True)
    if pressure is not None:
        sources.append(pressure["source"])
        receipt["original_dependency_pressure_before_compact_placement"] = pressure
    if workspace_handoff is not None:
        receipt["workspace_handoff"] = workspace_handoff
    if epoch_projection is not None:
        receipt["prefix_epoch_reset_projection"] = epoch_projection
    if rejected:
        used = {row["image"]["sha256"] for row in dynamic_modules}
        unused = [row for row in builds if row["image"]["sha256"] not in used]
        receipt["incompatible_source_conversions"] = rejected
        receipt["unselected_prefix_modules"] = unused
        receipt["workspace_dependencies"] = [row[key] for row in unused for key in ("image", "metadata")]
    return prepared, receipt


EARLIER_SOURCE_PREFIX = "original_source-prefix_retirement_retry"


def source_prefix_expansion_parent(compact, failure):
    """Rebind the original cohort when a later staged upload needs it."""
    earlier = compact.get(EARLIER_SOURCE_PREFIX)
    phase = failure.get("phase")
    if earlier is None or not isinstance(phase, str) or not phase.startswith("prelaunch_input_staging_"):
        return None
    parent_item, receipt_item = earlier["prior_template"], earlier["pass_receipt"]
    if pin(parent_item["path"]) != parent_item or pin(receipt_item["path"]) != receipt_item:
        raise ValueError("Earlier original compact cohort changed")
    parent, receipt = read(parent_item["path"]), read(receipt_item["path"])
    boundary = compact_initialization_boundary(parent, failure)
    if boundary is None:
        return None
    banks, origin, measured_floor = boundary
    floor, _ = source_prefix_threshold(parent, measured_floor)
    if floor >= receipt["threshold_bytes"]:
        return None
    if not _matches_source_upload(parent, phase, banks["request"], padded=origin == "padded_tilize"):
        return None
    return parent, receipt


def preserve_expanded_source_prefix(compact, earlier, candidate, receipt):
    """Keep the first placement in the verified lineage and rebuild its registry."""
    fields = ("block", "event", "source_call")

    def roster(proof):
        return {tuple(row[name] for name in fields) for row in proof["selected_source_calls"]}

    sites = roster(receipt)
    block, _, call = receipt["failed_phase"].removeprefix("prelaunch_input_staging_").rpartition("_source_")
    if not roster(earlier) < sites or not any(
            site_block == block and candidate["blocks"][site_block][event]["source_call"] == int(call)
            for site_block, event, _ in sites):
        return None
    return dict(candidate, **{EARLIER_SOURCE_PREFIX: compact[EARLIER_SOURCE_PREFIX]}), receipt


def original_retained_decoder_scope(program):
    """Verify the original schedule used by the compact owner selection."""
    from .original_decoder_retention import PASS_NAME

    selection = program.get("original_optimization_composition")
    if selection is None or program.get("trace_replay") is not False:
        return None
    if pin(selection["path"]) != selection:
        raise ValueError("Original retained decoder selection changed")
    original = next((row["result"] for row in read(selection["path"])["selections"]
                     if row["pass_name"] == PASS_NAME), None)
    if original is None:
        return None
    if pin(original["path"]) != original:
        raise ValueError("Original retained decoder evidence changed")
    proof = read(original["path"])
    if (proof["contract"] != "SOURCE_EXACT_ORIGINAL_MEASURED_DECODER_RETENTION"
            or not all(row["all_declared_inputs_and_retained_generations_live"] for row in proof["lifetimes"])):
        raise ValueError("Original direct staging requires the verified retained generations")

    return original


def source_prefix_threshold(program, measured_threshold):
    """Keep the original one-MiB first-use cohort on the retained schedule."""
    retained = original_retained_decoder_scope(program)
    if retained is None:
        return measured_threshold, None
    return min(measured_threshold, 1 << 20), retained


def _bind_original_prelaunch_source_prefix(program, retained, *, authority_path, command_failure=None,
                                          original_recording=None, frozen_owners=None):
    from . import prepare_dynamic_source_prefix_binding12630 as original
    from .preparation_lifetimes import IncompatibleEpochResetOwners, prefix_epoch_reset_targets

    authority_path = Path(authority_path)
    authority = read(authority_path)
    threshold = authority["lower_source_bytes"]
    if (authority["schema"] != "ORIGINAL_SOURCE_EXACT_PREPARED_PREFIX_MODULES_V1"
            or pin(original.__file__)["sha256"] != authority["original_binder"]):
        raise ValueError("Original compact initializer authority changed")
    if PREFIX_POLICY in program and not _workspace_prefix_only(program):
        return None
    cached = command_failure is not None or original_recording is not None or frozen_owners is not None
    if cached:
        from . import source_prefix_metadata_cache13100 as cached_reader

        if command_failure is not None:
            if command_failure["sha256"] != authority["staged_command_failure_sha256"]:
                return None
            if pin(command_failure["path"]) != command_failure:
                raise ValueError("Original cached prefix command evidence changed")
        if (not _matches_cached_prefix_reader(pin(cached_reader.__file__), authority["cached_descriptor_reader"])
                or pin(cached_reader.original.__file__)["sha256"] != authority["original_binder"]):
            raise ValueError("Original cached prefix authority changed")
    builds = authority["modules"]
    declared = {(tuple(row["shape"]), row["dtype"]) for row in builds}
    if declared != _first_use_shapes(program, threshold):
        return None
    if any(factory["bytes"] > authority["upper_source_bytes"]
           for _, _, factory in _first_use_sites(program, threshold)):
        return None
    resolved = []
    for row in builds:
        entry = dict(row)
        for key in ("image", "metadata"):
            item = dict(row[key], path=str(authority_path.parent / row[key]["path"]))
            if pin(item["path"]) != item:
                raise ValueError("Original signed compact initializer module changed")
            entry[key] = item
        resolved.append(entry)
    candidate, selected, rejected = bind_compact_prefixes(
        program, resolved, threshold, cached_reader=cached)
    expected_rejections = [] if original_recording is not None else authority.get("preserved_incompatible_sites", [])
    if candidate is None or rejected != expected_rejections:
        return None
    if original_recording is not None or frozen_owners is not None:
        # The original scope uses the entire typed cohort. Source call IDs can
        # be relocated with an otherwise identical preparation capture.
        cohort = sorted((row["block"], row["original_creator"]["shape"],
                         row["original_creator"]["data_type_enum"], row["logical_HOST_source_bytes"])
                        for row in selected)
        digest = sha256(json.dumps(cohort, separators=(",", ":")).encode()).hexdigest()
        key = "original_paged_prefix_cohort_sha256" if frozen_owners is None else "original_frozen_prefix_cohort_sha256"
        if digest != authority[key]:
            return None
    if command_failure is not None:
        qualified = {(row["block"], program["blocks"][row["block"]][row["event"]]["source_call"])
                     for row in selected}
        if not all((row["block"], row["source_call"]) in qualified
                   for row in authority["required_original_sites"]):
            return None
    metadata = {row["image"]["sha256"]: row["metadata"] for row in resolved}
    for row in compact_source_modules(candidate):
        row["metadata"] = metadata[row["image"]["sha256"]]
    try:
        effective, projection = prefix_epoch_reset_targets(candidate, program.get(EPOCH_RESET_TARGETS))
    except IncompatibleEpochResetOwners:
        return None
    if projection is not None:
        candidate[EPOCH_RESET_TARGETS] = effective
    proof = dict(authority=pin(authority_path), retained_decoder=retained,
                 previous_registry=program.get(PREFIX_POLICY),
                 previous_epoch_targets=program.get(EPOCH_RESET_TARGETS),
                 selected_sites=[[row["block"], row["event"]] for row in selected],
                 epoch_reset_projection=projection)
    if command_failure is not None:
        proof["staged_command_failure"] = command_failure
    if original_recording is not None:
        proof["original_paged_recorded_Full"] = original_recording
    if frozen_owners is not None:
        proof["frozen_owners"] = frozen_owners
    return candidate, proof


def prepare_original_frozen_source_prefix(program, *, runtime_contract, directory):
    """Reuse the exact dynamic initializer cohort for the recorded frozen owner."""
    from .preparation_lifetimes import FROZEN_RECORDED_OWNERS
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    owners = program.get(FROZEN_RECORDED_OWNERS)
    if (owners is None or program["device_schedule"]["mode"] != "full_step_resident"
            or "original_typed_compact_prefix_v3" not in (runtime_contract or {}).get("runtime_capabilities", ())
            or "experimental_adaptive_L1_workspace" not in program):
        return program
    bound = _bind_original_prelaunch_source_prefix(program, None,
        authority_path=FROZEN_PREFIX_AUTHORITY, frozen_owners=owners)
    if bound is None:
        return program
    candidate, proof = bound
    resource_directory = directory / "original-frozen-source-prefix"
    resource_directory.mkdir()
    key = "experimental_adaptive_L1_workspace"
    previous_l1 = program[key]
    revised_l1 = {**previous_l1, **prepare_l1_policy(candidate, resource_directory)}
    candidate[key] = revised_l1
    proof.update(previous_l1=previous_l1, selected_l1=revised_l1)
    path = resource_directory / "PREFIX.json"
    with path.open("x") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
    return dict(candidate, **{FROZEN_PREFIX_PROOF: pin(path)})


def verify_original_frozen_source_prefix(program):
    from .preparation_lifetimes import FROZEN_RECORDED_OWNERS
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    identity = program[FROZEN_PREFIX_PROOF]
    if pin(identity["path"]) != identity:
        raise ValueError("Original frozen prefix proof changed")
    proof = read(identity["path"])
    owners = proof["frozen_owners"]
    if (proof["authority"] != pin(FROZEN_PREFIX_AUTHORITY)
            or owners != program[FROZEN_RECORDED_OWNERS] or pin(owners["path"]) != owners
            or program["device_schedule"]["mode"] != "full_step_resident"):
        raise ValueError("Original frozen prefix authority changed")
    before = _without_original_source_prefix(program, proof, FROZEN_PREFIX_PROOF)
    key = "experimental_adaptive_L1_workspace"
    before[key] = proof["previous_l1"]
    bound = _bind_original_prelaunch_source_prefix(before, None,
        authority_path=FROZEN_PREFIX_AUTHORITY, frozen_owners=owners)
    if bound is None:
        raise ValueError("Original frozen prefix cannot reproduce its plan")
    candidate, regenerated = bound
    with TemporaryDirectory() as directory:
        policy = prepare_l1_policy(candidate, directory)
    wanted = proof["selected_l1"]["source_resource_report"]
    if (pin(wanted["path"]) != wanted
            or wanted["sha256"] != policy["source_resource_report"]["sha256"]):
        raise ValueError("Original frozen prefix L1 resource plan changed")
    policy["source_resource_report"] = wanted
    candidate[key] = {**before[key], **policy}
    regenerated.update(previous_l1=before[key], selected_l1=candidate[key])
    if (json.dumps(regenerated, sort_keys=True) != json.dumps(proof, sort_keys=True)
            or dict(candidate, **{FROZEN_PREFIX_PROOF: identity}) != program):
        raise ValueError("Original frozen prefix did not reproduce the sealed plan")
    return before


def _without_original_source_prefix(program, proof, field):
    before = deepcopy(program)
    del before[field]
    for block, event in proof["selected_sites"]:
        del before["blocks"][block][event][PREFIX_EVENT]
    for key, old in ((PREFIX_POLICY, proof["previous_registry"]),
                     (EPOCH_RESET_TARGETS, proof["previous_epoch_targets"])):
        if old is None:
            before.pop(key, None)
        else:
            before[key] = old
    return before


def prepare_original_source_prefix(program, *, runtime_contract, directory, recorded_staged_pressure=None):
    from .original_runtime_authority import (
        matches_original_runtime, matches_recorded_paged_runtime, matches_retained_preparation_runtime,
    )

    retained = original_retained_decoder_scope(program)
    original_recording = program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
    authority = SOURCE_PREFIX_AUTHORITY
    command_failure = None
    if original_recording is not None:
        if retained is not None:
            raise ValueError("Original paged and full-step prefix ownership cannot be composed")
        authority = BOUNDED_PREFIX_AUTHORITY
    elif retained is None:
        if recorded_staged_pressure is None:
            return program
        authority = BOUNDED_PREFIX_AUTHORITY
        command_failure = recorded_staged_pressure["observation"]
    qualified_runtime = read(authority)["qualified_runtime_source_manifest_sha256"]
    if original_recording is not None:
        if (original_recording["runtime_source_manifest_sha256"] != qualified_runtime
                or not matches_recorded_paged_runtime(program, runtime_contract, original_recording)):
            raise ValueError("Original paged source prefix runtime changed")
    elif retained is not None:
        if not matches_retained_preparation_runtime(program, runtime_contract, qualified_runtime):
            return program
    elif not matches_original_runtime(runtime_contract, qualified_runtime):
        return program
    bound = _bind_original_prelaunch_source_prefix(
        program, retained, authority_path=authority, command_failure=command_failure,
        original_recording=original_recording)
    if bound is None:
        if original_recording is not None:
            raise ValueError("Original paged source prefix owner cohort did not reproduce")
        return program
    candidate, proof = bound
    path = directory / "ORIGINAL_PRELAUNCH_SOURCE_PREFIX.json"
    with path.open("x") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
    candidate[SOURCE_PREFIX_PROOF] = pin(path)
    return candidate


def verify_original_source_prefix(program):
    identity = program[SOURCE_PREFIX_PROOF]
    if pin(identity["path"]) != identity:
        raise ValueError("Original prelaunch source prefix proof changed")
    proof = read(identity["path"])
    authority = proof["authority"]
    command_failure = proof.get("staged_command_failure")
    original_recording = proof.get("original_paged_recorded_Full")
    bounded = command_failure is not None or original_recording is not None
    expected = BOUNDED_PREFIX_AUTHORITY if bounded else SOURCE_PREFIX_AUTHORITY
    if (pin(authority["path"]) != authority
            or authority["sha256"] != pin(expected)["sha256"]):
        raise ValueError("Original compact initializer authority changed")
    retained = original_retained_decoder_scope(program)
    if (retained != proof["retained_decoder"] or (retained is None) != bounded
            or original_recording != program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
            or bounded and (
                program["device_schedule"]["mode"] != "bounded_resident_regions"
                or program["device_schedule"].get("command_storage_policy") != "HOST_STAGED_SINGLE_REGION_COMMANDS")):
        raise ValueError("Original source prefix execution scope changed")
    before = _without_original_source_prefix(program, proof, SOURCE_PREFIX_PROOF)
    replay = _bind_original_prelaunch_source_prefix(
        before, retained, authority_path=authority["path"], command_failure=command_failure,
        original_recording=original_recording)
    if replay is None:
        raise ValueError("Original compact initializer no longer accepts its prelaunch graph")
    candidate, regenerated = replay
    if (json.dumps(regenerated, sort_keys=True) != json.dumps(proof, sort_keys=True)
            or dict(candidate, **{SOURCE_PREFIX_PROOF: identity}) != program):
        raise ValueError("Original compact initializer did not reproduce the sealed plan")
    return before
