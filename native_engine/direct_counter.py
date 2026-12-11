"""Bind fixed-LR scalar math from compiler-declared AdamW value edges."""

from hashlib import sha256
import inspect
from pathlib import Path
import struct

from .structural import pin, read


SCALAR_FIELDS = ("denominator_scale", "scaled_epsilon")


def prepare_optimizer_completion_anchor(directory):
    """Use the existing packaged layout anchor for AdamW inside the update body."""
    from tt_finetune.runtime.native_counter_resource import prepare_completion_anchor
    from tt_finetune.runtime.native_optimizer_inputs import CONTRACT

    component = prepare_completion_anchor(directory)
    return dict(definition=read(read(component)["module"]["path"]),
                qualified_component=pin(component), contract=CONTRACT,
                identical_full_executed_image_present_in_current_source=False,
                archived_component_purpose="PRIVATE_COMPLETION_ANCHOR_LAYOUT_ONLY")


def counter_compiler_options(regions, updates, options, *, initial_step=0):
    """Keep the original constant-evaluation scope for recurrent scalar images."""
    if options.get("enable_const_eval") is not False:
        return {}
    evolving = updates if initial_step else updates[1:]
    values = {update["update_inputs"][field] for update in evolving for field in SCALAR_FIELDS
              if field in update["update_inputs"]}
    scope = {name: value for name, value in options.items() if name != "enable_const_eval"}
    return {name: scope for name, (_, interface) in regions.items()
            if interface["training_phase"] == "initialize"
            and any(port["name"] in values for port in interface["outputs"])}


def describe_direct_counter(regions, updates, initializer_recipes, *, initial_step=0):
    """Describe the original reusable counter and decay page from fresh graphs."""
    from tt_finetune.runtime import resident_training_ops as math_owner
    from tt_finetune.runtime.native_compiler_ir import strip
    from tt_finetune.runtime.native_counter_qualification import counter_definition, unit_slice_counter
    from tt_finetune.runtime.native_literal_constants import source_creator_census

    outputs = {}
    training = {name for update in updates for name in update["regions"]}
    for name, region in regions.items():
        if name in training:
            continue
        for port in region["interface"]["port_bindings"]["outputs"]:
            role = region["outputs"][port["name"]]
            if role in outputs:
                raise ValueError("A scalar value has multiple compiler producers")
            outputs[role] = name, port["position"]

    rows = []
    canonical = None
    original_vector = None
    scalar_regions = []
    decay_roles = [update["update_inputs"]["decay"] for update in updates]
    decay = [initializer_recipes[role] for role in decay_roles]
    if (not decay or any(recipe["kind"] != "streamed_initializer"
                        or recipe.get("literal_initializer_role") != "optimizer.scalar_tile"
                        or recipe["dtype"] != "torch.bfloat16" or recipe["shape"] != [32, 32]
                        or recipe["sha256"] != decay[0]["sha256"] for recipe in decay)):
        raise ValueError("Fixed packed AdamW has no invariant BF16 decay page")

    for update in updates if initial_step else updates[1:]:
        inputs = update["update_inputs"]
        roles = [outputs[inputs[field]] for field in SCALAR_FIELDS]
        region_name = roles[0][0]
        if roles != [(region_name, 0), (region_name, 1)]:
            raise ValueError("AdamW scalars changed their actual compiled producer or port order")
        scalar_regions.append(region_name)
        region = regions[region_name]
        binary, metadata = (region["module"][key] for key in ("image", "metadata"))
        if pin(binary["path"])["sha256"] != binary["sha256"] or pin(metadata["path"]) != metadata:
            raise ValueError("Fresh scalar module or port metadata changed")
        document = read(metadata["path"])
        index = region["interface"]["program_index"]
        slot = unit_slice_counter(document, index)
        absolute = initial_step + update["step"]
        if slot != absolute - 1:
            raise ValueError("AdamW scalar did not read its declared previous optimizer step")
        census = source_creator_census(dict(modules=[region["module"]],
            blocks={"cycle": [dict(kind="submit", binary_id=binary["binary_id"], program=index)]}))
        if census["unprotected_record_HOST_creation_sites"]:
            raise ValueError("Recurrent AdamW scalar image needs a verified prelaunch literal owner")
        port, = region["interface"]["port_bindings"]["inputs"]
        value = region["inputs"][port["name"]]
        recipe = initializer_recipes.get(value, {})
        if port.get("logical_dtype") != "torch.float32" or port["descriptor"]["shape"] != recipe.get("shape"):
            raise ValueError("AdamW counter-vector extent differs from the compiler input")
        if original_vector is not None and value != original_vector:
            raise ValueError("AdamW counter variants do not share their original input")
        original_vector = value
        normalized = strip(document, normalize_slice=True)
        if canonical is None:
            canonical = normalized
        if normalized != canonical:
            raise ValueError("Fresh scalar specializations differ beyond the unit counter slice")
        rows.append(dict(step=absolute, binary=binary, program=index, slice_index=slot,
                         metadata=metadata))

    recipe = initializer_recipes.get(original_vector, {})
    if (recipe.get("kind") != "streamed_initializer"
            or recipe.get("literal_initializer_role") != "optimizer.previous_steps"
            or recipe["dtype"] != "torch.float32" or len(recipe["shape"]) != 1
            or not 2 <= recipe["shape"][0] <= 1048576):
        raise ValueError("Fixed packed AdamW has no exact FP32 counter-vector producer")
    count, = recipe["shape"]
    vector = list(range(count))
    if sha256(struct.pack(f"<{count}f", *vector)).hexdigest() != recipe["sha256"]:
        raise ValueError("Fresh scalar counter vector has changed its original words")
    creator = dict(kind="create_borrowed_host", shape=[count], stride=[1], itemsize=4,
                   data_type_enum=0, bytes=count * 4)
    producer = pin(inspect.getfile(math_owner))
    definition = counter_definition(rows, canonical, vector, creator, 1, producer_sha=producer["sha256"],
                                    origin=dict(contract="DIRECT_COMPILED_COUNTER_V1", producer=producer))
    # The compiler's first scalar region remains an explicit startup owner.
    return dict(definition=definition, scalar_regions=scalar_regions[1:] if initial_step else scalar_regions,
                decay_roles=decay_roles,
                decay_sha256=decay[0]["sha256"])


def bind_qualified_counter(counter, *, receipt, qualification_key):
    """Admit the counter only from the original component's full hardware receipt."""
    from tt_finetune.runtime.native_counter_qualification import validate_resource

    description = counter["definition"]
    images = {variant["binary"]["sha256"] for variant in description["original_schedule_variants"]}
    validate_resource(receipt, expected_key=qualification_key, captured_images=images)
    root = Path(receipt["path"]).parent
    definition = read(root / "definition.json")
    if (definition["reusable_variant"]["binary"]["sha256"] != description["reusable_variant"]["binary"]["sha256"]
            or definition["source_contract"] != description["source_contract"]
            or definition["normalized_source_semantics_sha256"] != description["normalized_source_semantics_sha256"]
            or definition["HOST_counter_vector"] != description["HOST_counter_vector"]
            or definition["reusable_counter_slot"] != description["reusable_counter_slot"]
            or definition["reusable_variant"]["program"] != description["reusable_variant"]["program"]
            or definition["reusable_variant"]["metadata"]["sha256"]
                != description["reusable_variant"]["metadata"]["sha256"]):
        raise ValueError("Qualified scalar component differs from the fresh compiler contract")
    return dict(counter, module=dict(definition=definition, qualified_component=pin(root / "component.json"),
                                    contract="QUALIFIED_FIXED_COUNTER_SCALARS_V1",
                                    identical_full_compiled_image_present_in_current_request=True))
