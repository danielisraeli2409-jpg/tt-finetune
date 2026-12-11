"""Bind full-span Resident inputs using the original caller-generation proof."""

from native_engine.original_optimizer_loader import original_globals, original_module, run_original_main

from collections import defaultdict
from contextlib import contextmanager
from inspect import getsource
from pathlib import Path
import re
import sys

from native_engine.attention_statistics_rematerialization import checked
from native_engine.optimization import pin, read, save


_ACCESSOR = re.compile(
    r"\b(\w+)\s*=\s*TensorAccessor\(TensorAccessorArgs<tensor_accessor::detail::"
    r"get_tensor_accessor_args_cta_offset<\s*(\d+)\s*,\s*\d+\s*>\(\)\s*,\s*"
    r"(\d+)\s*>\(\)\s*,\s*get_common_arg_val<uint32_t>\((\d+)\)\s*,\s*4096\s*\)\s*;"
)


def _write_ports(kernel, port_count):
    # These are the regenerated literal query kernels from the existing
    # component linkers. Every external address must resolve to a typed port.
    relocation = original_module("resident_CB_source_relocation_3155")

    source = kernel["source"]
    if kernel["config_type"] == "ComputeKernelConfig":
        if re.search(r"TensorAccessor|async_write\s*\(|get_noc_addr|get_common_arg_val", relocation.code_mask(source)):
            raise ValueError("Attention compute acquired an external write address")
        return set()
    if kernel["config_type"] not in ("ReaderKernelConfig", "WriterKernelConfig"):
        raise ValueError("Unexpected attention dataflow thread ABI")
    text = relocation.code_mask(relocation.specialize_literal_conditionals(source)[0])
    declarations = list(_ACCESSOR.finditer(text))
    if len(declarations) != len(re.findall(r"\bTensorAccessor\s*\(", text)):
        raise ValueError("Unrecognized literal attention tensor accessor")
    accessors = {}
    arguments = kernel["common_rt_args"]["args"]
    for declaration in declarations:
        name, operand, slot, address_slot = declaration.groups()
        operand, slot, address_slot = int(operand), int(slot), int(address_slot)
        expected = dict(arg_type="KernelArgBufferAddressOfTensor", arg=dict(operand_index=operand))
        if (slot != address_slot or slot >= len(arguments) or operand >= port_count
                or arguments[slot] != expected or accessors.setdefault(name, operand) != operand):
            raise ValueError("Literal attention accessor disagrees with its compiled address")
    if re.search(r"\b(?:noc_async_write\w*|get_noc_addr\w*|get_common_arg_addr\w*|noc_inline_dw_write\w*)\b", text):
        raise ValueError("Unrecognized literal attention external write")
    methods = set(re.findall(r"\.((?:async_)?\w*write\w*)\s*(?:<|\()", text))
    if methods - {"async_write", "async_write_barrier", "async_write_zeros", "write_zeros_l1_barrier", "get_write_ptr"}:
        raise ValueError("Unrecognized literal attention write method")
    writes = set()
    for call in re.finditer(r"\.async_write\s*\(", text):
        arguments_at = relocation.parts(text, call.end(), relocation.closing(text, call.end() - 1))
        if len(arguments_at) != 5:
            raise ValueError("Unrecognized literal attention NoC write")
        target = text[slice(*arguments_at[1])].strip()
        if target not in accessors:
            raise ValueError("Literal attention write has an undeclared destination")
        writes.add(accessors[target])
    for call in re.finditer(r"\.async_write_zeros\s*\(", text):
        target = re.match(r"\s*(\w+)\s*,", text[call.end():])
        if (target is None or target[1] in accessors
                or not re.search(rf"\bCircularBuffer[^;]*\b{target[1]}\s*\(", text)):
            raise ValueError("Attention zero fill is outside its private circular buffer")
    return writes


def _roles(document):
    generic_key = original_module('decoder_retention_effects_4068').generic_key

    root, = document["programs"]
    generic, = [item for item in root["operations"] if item["type_type"] == "GenericOp"]
    if root["private"] or any(item["type_type"] != "GenericOp" and
            (item["type_type"] != "DeallocateOp" or item["type"]["force"])
            for item in root["operations"]):
        raise ValueError("Original attention write proof needs a public literal component")
    data = generic["type"]
    kernels = data["program"]["kernels"]
    if (data["additional_args"] or data["additional_args_type"]
            or [kernel["config_type"] for kernel in kernels] != ["ReaderKernelConfig", "ComputeKernelConfig", "WriterKernelConfig"]
            or any(kernel["source_type"] != "SOURCE_CODE" for kernel in kernels)
            or any(set(cb) != {"core_range", "formats", "total_size"} for cb in data["program"]["cbs"])):
        raise ValueError("Original attention write proof needs private CB storage")
    tensors = data["io_tensors"]
    writes = set().union(*(_write_ports(kernel, len(tensors)) for kernel in kernels))
    if not writes or {tensors[i]["global_id"] for i in writes} - {item["global_id"] for item in root["outputs"]}:
        raise ValueError("Original attention wrote outside its declared output ports")
    return generic_key(generic), dict(reads=list(range(len(tensors))), writes=sorted(writes), unused_ports=[])


@contextmanager
def _bind_effects(contracts):
    caller = original_module('caller_value_generations_5927')
    from .cached_destination_census import immutable_caller_metadata, opaque_cached_destinations

    original = caller.qualified_contracts
    known = original()
    if any(key in known and known[key] != value for key, value in contracts.items()):
        raise ValueError("Current literal attention conflicts with its original write contract")
    caller.qualified_contracts = lambda: dict(known, **contracts)
    try:
        with immutable_caller_metadata(), opaque_cached_destinations():
            yield
    finally:
        caller.qualified_contracts = original


def prove(program, pair_run, output):
    original = original_module("prepare_outer_layout_generation_reuse10914")
    exact_docs, guard = original.exact_docs, original.guard
    full_inputs = original_module("whole_query_statistics_linker_3240").full_inputs
    from .outer_layout_proof import indexed_guard

    parents = read(pair_run)
    pairs = read(checked(parents["resident_pair_review"]))
    if pairs["program"] != parents["program"]:
        raise ValueError("Resident layout proof needs the exact original paired graph")
    rows = read(checked(parents["attention_output_rows_review"]))["changed"]
    families = {item["region_id"]: item for item in pairs["families"]}
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    images = defaultdict(list)
    for binary, module in modules.items():
        image = module["image"]
        images[image["path"], image["sha256"], module["metadata"]["sha256"]].append(binary)
    representatives = [modules[ids[0]] for ids in images.values()]
    for module in representatives:
        checked({key: module["image"][key] for key in ("path", "sha256")})
        checked(module["metadata"])
    documents = exact_docs(dict(modules=representatives))
    for ids in images.values():
        documents.update((binary, documents[ids[0]]) for binary in ids[1:])
    contracts = dict(_roles(documents[binary]) for binary in (
        *families, *(row["binary_id"] for row in rows if row["phase"] in ("dq", "dkdv"))))

    candidates = []
    for block, instructions in program["blocks"].items():
        definitions = {}
        conversions = {}
        for index, instruction in enumerate(instructions):
            family = families.get(instruction.get("binary_id"))
            if instruction["kind"] == "submit" and family is not None:
                common, _, _ = full_inputs(instruction, family["region_ports"], family["geometry"],
                                           definitions, modules, documents)
                for cell in common:
                    producer, conversion = definitions[cell]
                    if conversion["kind"] != "toLayout":
                        continue
                    source, = conversion["inputs"]
                    key = source, conversion["layout"], conversion["retain_option"]
                    first, original = conversions.setdefault(key, (producer, cell))
                    if first != producer:
                        candidates.append(dict(block=block, producer_event=first, consumer_event=producer,
                            producer_cell=original, consumer_input=source, consumer_output=cell,
                            retain_option=conversion["retain_option"]))
            definitions.update((cell, (index, instruction)) for cell in instruction["outputs"])

    if len(candidates) != len({(edge["block"], edge["consumer_event"]) for edge in candidates}):
        raise ValueError("Original attention layout proof found ambiguous consumers")
    if candidates:
        checked_guard = indexed_guard(guard)
        with _bind_effects(contracts):
            positive = checked_guard(program, documents, candidates)
            negative = checked_guard(program, documents, candidates[:1], True)
        expected = {(edge["block"], edge["consumer_event"]) for edge in candidates}
        observed = {(row["block"], row["event"]) for row in positive["checks"] if row["same_original_value"]}
        if (positive["rejected_producer_keys"] or observed != expected
                or not negative["injected"] or not negative["rejected_producer_keys"]):
            raise ValueError("Original full-span attention layout generations did not pass the write proof")
    else:
        positive, negative = {}, {}
    save(output, dict(pair_run=pin(pair_run), edges=candidates, guard=positive,
        injected_write_control=negative, original_write_guard=pin(sys.modules[guard.__module__].__file__),
        physical_alias_credit=False))
    return output


_LINKERS = {
    "prepare_whole_query_statistics_3239.py": "whole_query_statistics_linker_3240",
    "prepare_resident_kv_training_3282.py": "resident_kv_training_linker_3281",
    "prepare_whole_dq_training_3309.py": "whole_dq_training_linker_3308",
}


def verify_literal_image_family(variants, modules):
    """Bind byte-identical independent instances of one original subgraph."""
    identities = set()
    for variant in variants:
        original = variant["original"]
        binary = original["image"]["binary_id"]
        if modules[binary] != original:
            raise ValueError("Resident dQ input image changed after KV linking")
        identities.add((original["image"]["sha256"], original["metadata"]["sha256"]))
    if len(identities) != 1:
        raise ValueError("Resident dQ inputs differ from a single literal ABI family")


def main():
    driver, proof, *arguments = sys.argv[1:]
    if Path("/dev/tenstorrent").exists():
        raise RuntimeError("Original Resident layout linking requires the offline preparation namespace")
    module = original_module(_LINKERS[Path(driver).name])
    receipt = read(proof)
    if receipt["physical_alias_credit"] is not False:
        raise ValueError("Resident layout proof must not grant physical alias credit")
    checked(receipt["pair_run"])
    edges = {edge["consumer_output"]: edge for edge in receipt["edges"]}
    if len(edges) != len(receipt["edges"]):
        raise ValueError("Resident layout proof repeats an output cell")
    if edges and (receipt["guard"]["rejected_producer_keys"]
                 or any(not row["same_original_value"] for row in receipt["guard"]["checks"])
                 or not receipt["injected_write_control"]["rejected_producer_keys"]):
        raise ValueError("Resident layout generations were not protected by the original writer proof")
    full_inputs = module.full_inputs

    def resolve(instruction, abi, geometry, definitions, modules, metadata):
        common, preparations, logical = full_inputs(instruction, abi, geometry, definitions, modules, metadata)
        owners = []
        for cell in common:
            edge = edges.get(cell)
            if edge is not None:
                _, repeated = definitions[cell]
                _, first = definitions[edge["producer_cell"]]
                if (first["kind"] != "toLayout" or repeated["kind"] != "toLayout"
                        or first["layout"] != repeated["layout"]
                        or first["retain_option"] != repeated["retain_option"]
                        or first["retain_option"] != edge["retain_option"]
                        or first["inputs"] != repeated["inputs"]
                        or first["inputs"] != [edge["consumer_input"]]):
                    raise ValueError("Resident full-span layout edge changed between original passes")
                cell = edge["producer_cell"]
            owners.append(cell)
        return owners, preparations, logical

    module.full_inputs = resolve
    source = getsource(module.link)
    legacy = "exits={'first':set(p['completion_keep_cells']['first']),'body':set(p['completion_keep_cells']['body'])}"
    if source.count(legacy) != 1:
        raise ValueError("Original Resident linker completion interface changed")
    variants = "exits={b:set(p['completion_keep_cells'][b]) for b in ('first','body') if b in p['blocks']}"
    exec(compile(source.replace(legacy, variants), module.__file__, "exec"), vars(module))
    sys.argv = [driver, *arguments]
    if Path(driver).name != "prepare_whole_dq_training_3309.py":
        run_original_main(driver)
        return
    source = Path(driver).read_text()
    for before, after in (
        ("assert len(view_rewrites)==1,'LITERAL_QUERY_DERIVATIVE_RESHAPE_REQUIRED'",
         "verify_literal_image_family(view_rewrites.values(),modules)"),
        ("update_rows=list(kv_review['updates'].values());assert len(update_rows)==1",
         "update_rows=list(kv_review['updates'].values());verify_literal_image_family(update_rows,modules)"),
        ("assert len(tails)==1,'EXACT_QUERY_CONCAT_AND_GQA_TAIL_REQUIRED'",
         "verify_literal_image_family(tails.values(),modules)"),
    ):
        if source.count(before) != 1:
            raise ValueError("Original dQ subgraph extraction interface changed")
        source = source.replace(before, after)
    exec(compile(source, driver, "exec"),
         dict(__name__="__main__", __file__=driver, verify_literal_image_family=verify_literal_image_family,
              **original_globals(driver)))


if __name__ == "__main__":
    main()
