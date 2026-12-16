"""Prepare the original SplitMix inputs for a finite Native launch."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import re


CONTRACT = "ORIGINAL_SPLITMIX_RESIDUAL_MASK_PORTS_V1"
DIRECT_CONTRACT = "DIRECT_SPLITMIX_RESIDUAL_MASK_PORTS_V1"
BATCHED_CLOCK = "optimizer-step-projected-postnorm-batched-no-accumulation-v1"
PREFIX = "splitmix_mask_"
PROBABILITY_PREFIX = "splitmix_probability_"
DIRECT_PREFIXES = (PREFIX, PROBABILITY_PREFIX)
_TILE_ROWS = 32
_DIRECT_BINDER = ContextVar("direct_splitmix_input_binder", default=None)
_METADATA_SPEC = dict(shape=[32, 32], stride=[32, 1], itemsize=4, data_type_enum=12, bytes=4096)


@contextmanager
def direct_splitmix_mask_scope(bind, *, bind_metadata=None):
    """Declare live stochastic inputs without generating symbolic RNG words."""
    from .segmented_resident_engine import building_symbolic_streamed_graph

    if not building_symbolic_streamed_graph() or _DIRECT_BINDER.get() is not None:
        raise ValueError("SplitMix input binding requires the isolated symbolic compiler")
    token = _DIRECT_BINDER.set((bind, bind_metadata))
    try:
        yield
    finally:
        _DIRECT_BINDER.reset(token)


def symbolic_splitmix_mask(frame, site, *, full_shape, row_start, rows):
    bindings = _DIRECT_BINDER.get()
    if bindings is None:
        return None
    return bindings[0](frame, site, full_shape=full_shape, row_start=row_start, rows=rows)


def symbolic_splitmix_metadata(frame, site, geometry, *, row_start, column_start):
    bindings = _DIRECT_BINDER.get()
    if bindings is None:
        return None
    bind = bindings[1]
    if bind is None:
        raise ValueError("Symbolic SplitMix probability metadata has no declared input owner")
    return bind(frame, site, geometry, row_start=row_start, column_start=column_start)


def _sites(identity, *, batch_size=1):
    from .dense_dropout import DenseDropoutSite, RNG_CONTRACT

    clock = "optimizer-step-b1-no-accumulation-v1" if batch_size == 1 else BATCHED_CLOCK
    if (identity["rng_contract"] != RNG_CONTRACT or identity["microstep_contract"] != clock
            or batch_size != 1 and identity.get("physical_batch_size") != batch_size):
        raise ValueError("Original SplitMix mask transport requires the witnessed RNG clock")
    sites = tuple(DenseDropoutSite(row["identity"], row["probability"])
                  for row in identity["sites"])
    names = {site.identity for site in sites}
    if (not sites or len(names) != len(sites)
            or [site.provenance() for site in sites] != identity["sites"]):
        raise ValueError("Original SplitMix dropout identities or BF16 scale words changed")
    return sites


def _consumers(events):
    uses = {}
    for event in events:
        if event["kind"] == "getLayout":
            continue
        for index, wrapper in enumerate(event["inputs"]):
            uses.setdefault(wrapper, []).append((event, index))
    return uses


def _verify_consumer(creator, site, shape, uses, images, metadata, cache):
    """Bind a raw matching mask only to the original product's mask port."""
    wrapper, = creator["outputs"]
    convert, = uses.get(wrapper, ())
    conversion, _ = convert
    if (conversion["kind"] != "toLayout" or conversion["inputs"] != [wrapper]
            or conversion["call_id"] <= creator["call_id"]):
        raise ValueError("Original SplitMix mask conversion changed")
    converted, = conversion["outputs"]
    consumer, = uses.get(converted, ())
    submit, port = consumer
    if (submit["kind"] != "submit" or port != 1
            or submit["call_id"] <= conversion["call_id"]):
        raise ValueError("Original SplitMix mask is not the original product operand")
    binary = images[submit["binary_id"]]
    _verify_product(binary, metadata[binary], submit["program"], port, site, shape, cache)


def _verify_product(binary, metadata, index, port, site, shape, cache):
    """Use the original kernel/port verification for either compiler frontend."""
    from ..kernels.tt_lang_bf16_dropout_boundary import dropout_boundary_sources

    identity = (binary, metadata["sha256"], index, port, site.keep_scale_word, shape)
    if identity in cache:
        return
    raw = Path(metadata["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError("Original dropout product descriptor changed")
    program = json.loads(raw)["programs"][index]
    kernels_ops = [op for op in program["operations"] if op["type_type"] == "GenericOp"]
    if (len(kernels_ops) != 1 or len(program["inputs"]) != 3
            or any(item["desc"]["shape"] != list(shape) for item in program["inputs"])):
        raise ValueError("Original dropout product has a different argument ABI")
    operation, = kernels_ops
    mask_global_id = program["inputs"][port]["global_id"]
    for op in program["operations"][:program["operations"].index(operation)]:
        if op["type_type"] == "ToLayoutOp" and op["type"]["in"]["global_id"] == mask_global_id:
            mask_global_id = op["type"]["out"]["global_id"]
    if operation["type"]["io_tensors"][1]["global_id"] != mask_global_id:
        raise ValueError("Original dropout descriptor changed the BF16 mask port")
    kernels = {k["config_type"]: k for k in operation["type"]["program"]["kernels"]}
    reader = kernels["ReaderKernelConfig"]
    writer = kernels["WriterKernelConfig"]
    slots = tuple(arg["arg"]["operand_index"] for arg in reader["common_rt_args"]["args"])
    sources = dropout_boundary_sources(rows=shape[0], columns=shape[1],
        keep_scale_word=site.keep_scale_word, reader_operand_indices=slots)
    if (reader["source"] != sources["reader"] or writer["source"] != sources["writer"]
            or kernels["ComputeKernelConfig"]["source"].strip() != "void kernel_main() {}"):
        raise ValueError("Dropout mask would feed a different numerical implementation")
    cache.add(identity)


def source_fields(plan, windows, markers, *, metadata):
    """Prove every observed mask against the original producer and consumer."""
    import torch

    from .dense_dropout import DenseDropoutFrame, RNG_CONTRACT

    source = Path(plan["original_capture"]["path"]).parent / "SOURCE_RESULT.json"
    if not source.is_file():
        return None
    raw = source.read_bytes()
    metrics = json.loads(raw)
    identity = (metrics.get("execution", {}).get("resident", {})
                .get("packing_audit", {}).get("dense_native_dropout"))
    if not identity or identity.get("rng_contract") != RNG_CONTRACT:
        return None
    geometry = plan["geometry"]
    sequence = geometry["S"]
    # A projected embedding can be narrower than a residual stream.
    # The Source architecture and product ABI both bind the residual width.
    width = metrics["architecture"]["architecture"]["hidden_size"]
    if (geometry["B"] != 1 or metrics["batch_size"] != 1
            or metrics["gradient_accumulation_steps"] != 1
            or type(width) is not int or width <= 0 or width % _TILE_ROWS or sequence % _TILE_ROWS
            or identity["physical_sequence_buckets"] != [sequence]
            or any(window.divisor != 1 for window in windows)
            or any(key in plan for key in ("terminal_evaluation", "source_evaluations"))):
        raise ValueError("Original SplitMix tape needs its observed full-width B1/G1 training geometry")
    sites = _sites(identity)
    frame_shape = (sequence, width)
    mask_shape = (_TILE_ROWS, width)
    extent = _TILE_ROWS * width * 2
    uses = _consumers(plan["events"])
    images = {row["binary_id"]: row["sha256"] for row in plan["binaries"]}
    captured = {}
    expected_order = None
    cached_consumers = set()
    initial = plan.get("initial_optimizer_step", 0)
    with Path(plan["HOST_boundary_word_file"]).open("rb") as stream:
        for window in windows:
            step = window.update
            frame = DenseDropoutFrame(identity["seed"], initial + step - 1)
            masks = {}
            for site_index, site in enumerate(sites):
                for start in range(0, sequence, _TILE_ROWS):
                    mask = frame.binary_mask(site, full_shape=frame_shape, row_start=start,
                                             rows=_TILE_ROWS).view(torch.uint8)
                    data = mask.numpy().tobytes()
                    key = hashlib.sha256(data).hexdigest()
                    if key in masks:
                        raise ValueError("Original SplitMix sites have ambiguous mask words")
                    masks[key] = (site_index, start, data)
            first = markers[f"step{step}_input_prepare_begin"]
            end = markers[f"step{step}_optimizer_begin"]
            order = []
            rows = []
            for event in plan["events"]:
                if not (first <= event["call_id"] < end
                        and event["kind"] in ("create_owned_host", "create_borrowed_host")
                        and event["shape"] == list(mask_shape) and event["data_type_enum"] == 2):
                    continue
                payload, = event["host_payloads"]
                if (payload["role"] != "HOST_CREATOR_ARGUMENTS" or payload["bytes"] != extent
                        or payload["itemsize"] != 2 or payload["stride"] != [width, 1]
                        or payload["shape"] != list(mask_shape) or payload["data_type_enum"] != 2):
                    raise ValueError("Original SplitMix candidate changed its typed source payload")
                stream.seek(payload["offset"])
                data = stream.read(extent)
                key = hashlib.sha256(data).hexdigest()
                matching = masks.get(key)
                if matching is None:
                    continue  # Unrecognized creators still face the ordinary strict binder.
                site_index, start, expected = matching
                if data != expected:
                    raise ValueError("Original SplitMix mask words differ")
                _verify_consumer(event, sites[site_index], mask_shape, uses, images,
                                 metadata, cached_consumers)
                rows.append(dict(role=f"{PREFIX}{len(rows):06d}",
                    creator_call=event["call_id"], wrapper=event["outputs"][0],
                    shape=list(mask_shape), stride=[width, 1], bytes=extent,
                    itemsize=2, data_type_enum=2, expected_HOST_bytes_sha256=key))
                order.append([site_index, start])
            covered = len(Counter(map(tuple, order)))
            if covered != len(masks):
                raise ValueError(f"Original SplitMix capture covered {covered}/{len(masks)} site slices at update {step}")
            if expected_order is None:
                expected_order = order
            elif order != expected_order:
                raise ValueError("Original SplitMix source changed the observed consumer order")
            captured[step] = rows
    if not expected_order:
        raise ValueError("Original SplitMix program has no verified input bindings")
    sha = hashlib.sha256(raw).hexdigest()
    plan["original_splitmix_inputs"] = dict(contract=CONTRACT, identity=identity,
        source_result=dict(path=str(source), sha256=sha), matrix_shape=list(frame_shape),
        ordered_site_slices=expected_order, source_updates=len(captured),
        bytes_per_update=len(expected_order) * extent, original_source_words_verified=True,
        generated_during_prelaunch=True, input_tape_uses_saved_mask_as_value=False)
    return captured


def direct_splitmix_port_specs(document):
    """Return the ordered input ABI shared by lowering, verification and the tape."""
    _, width = document["matrix_shape"]
    mask = dict(shape=[32, width], stride=[width, 1], itemsize=2, data_type_enum=2, bytes=64*width)
    return {
        **{f"{PREFIX}{index:06d}": mask for index in range(len(document["ordered_site_slices"]))},
        **{f"{PROBABILITY_PREFIX}{index:06d}": _METADATA_SPEC
           for index in range(len(document.get("ordered_probability_metadata", ())))},
    }


def _direct_shape(identity, order, geometry, width, probability=()):
    from .dense_splitmix_dropout_tiles import SplitMixTileGeometry

    batch, sequence = geometry["B"], geometry["S"]
    if (type(batch) is not int or batch<=0 or identity["physical_sequence_buckets"] != [sequence]
            or type(sequence) is not int or sequence <= 0 or sequence % _TILE_ROWS
            or type(width) is not int or width <= 0 or width % _TILE_ROWS):
        raise ValueError("Direct SplitMix requires its original full-width tiled geometry")
    sites = _sites(identity, batch_size=batch)
    matrix_rows = batch * sequence
    starts = range(0, matrix_rows, _TILE_ROWS)
    probability_sites = set()
    for index, rows, columns in probability:
        tile = SplitMixTileGeometry((rows, columns))
        tile.require_origin(0, 0)
        if (batch != 1 or type(index) is not int or not 0 <= index < len(sites)
                or index in probability_sites or columns != sequence or rows % sequence):
            raise ValueError("Direct SplitMix probability metadata changed its canonical attention geometry")
        probability_sites.add(index)
    expected = {(index, start) for index in range(len(sites))
                if index not in probability_sites for start in starts}
    observed = set()
    for index, start in order:
        if type(index) is not int or type(start) is not int:
            raise ValueError("Direct SplitMix slice identifiers must be actual integers")
        observed.add((index, start))
    if observed != expected:
        raise ValueError("Direct SplitMix is missing an original site or row slice")
    if batch != 1:
        # The sequential post-norm chain consumes each complete residual mask
        # in forward site order, then its adjoints in reverse site order.
        forward = range(len(sites))
        expected_order = [(index, start) for sites_in_phase in (forward,reversed(forward))
                          for index in sites_in_phase for start in starts]
        if list(map(tuple, order)) != expected_order:
            raise ValueError("Direct batched SplitMix changed post-norm forward/adjoint mask order")
    return sites, (_TILE_ROWS, width), matrix_rows


def _verify_probability_input(binary, metadata, index, port, rows, cache):
    """Prove the Int32 tile is consumed by the canonical probability reader."""
    key = (binary, metadata["sha256"], index, port, rows)
    if key in cache:
        return
    raw = Path(metadata["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError("Canonical probability metadata descriptor changed")
    program = json.loads(raw)["programs"][index]
    original = program["inputs"][port]
    if (original["desc"]["shape"] != _METADATA_SPEC["shape"]
            or original["desc"]["layout"]["memory_desc"]["data_type"] != "Int32"):
        raise ValueError("Canonical probability metadata changed its compiled geometry or ABI")
    current = original["global_id"]
    readers = 0
    for op in program["operations"]:
        if op["type_type"] == "ToLayoutOp" and op["type"]["in"]["global_id"] == current:
            current = op["type"]["out"]["global_id"]
        if op["type_type"] != "GenericOp":
            continue
        io = op["type"]["io_tensors"]
        for kernel in op["type"]["program"]["kernels"]:
            if kernel["config_type"] != "ReaderKernelConfig":
                continue
            source = kernel["source"]
            match = re.search(
                r"probability_metadata=TensorAccessor\(TensorAccessorArgs<"
                r"tensor_accessor::detail::get_tensor_accessor_args_cta_offset<(\d+),\s*\d+>\(\),(\d+)>"
                r"\(\),get_common_arg_val<uint32_t>\(\2\),4096\);", source)
            if match is None or "canonical_probability_state(" not in source:
                continue
            operand, slot = map(int, match.groups())
            args = kernel["common_rt_args"]["args"]
            if (0 <= operand < len(io) and 0 <= slot < len(args)
                    and args[slot]["arg"].get("operand_index") == operand
                    and io[operand]["global_id"] == current
                    and io[0]["desc"]["shape"][0] == rows):
                readers += 1
    if readers != 1:
        raise ValueError("SplitMix metadata is not the canonical probability reader operand")
    cache.add(key)


def _frame_roles(fields, accumulation):
    from .native_update_contract import split_microbatch_role
    labels = [index for index, field in map(split_microbatch_role, fields) if field == "labels"]
    if not 1 <= len(labels) <= accumulation or labels != list(range(len(labels))):
        raise ValueError("SplitMix requires ordered labels for each real microbatch")
    return range(len(labels))


def verify_direct_splitmix_inputs(identity, order, geometry, width, *, compiled, updates,
                                  probability=(), accumulation=1):
    """Prove stochastic consumers using current compiler bindings."""
    sites, shape, matrix_rows = _direct_shape(identity, order, geometry, width, probability)
    names = [f"{PREFIX}{index:06d}" for index in range(len(order))]
    metadata_names = [f"{PROBABILITY_PREFIX}{index:06d}" for index in range(len(probability))]
    cache, metadata_cache = set(), set()
    if not updates:
        raise ValueError("Direct SplitMix proof needs its compiled update bodies")
    for update in updates:
        fields = update["update_inputs"]
        from .native_update_contract import microbatch_role, split_microbatch_role
        frames = _frame_roles(fields, accumulation)
        masks = {microbatch_role(frame, name): site for frame in frames
                 for name, (site, _) in zip(names, order, strict=True)}
        metadata = {microbatch_role(frame, name): rows for frame in frames
                    for name, (_, rows, _) in zip(metadata_names, probability, strict=True)}
        for prefix, ports in ((PREFIX, masks), (PROBABILITY_PREFIX, metadata)):
            if [key for key in fields if split_microbatch_role(key)[1].startswith(prefix)] != list(ports):
                raise ValueError("Direct SplitMix changed the ordered compiler inputs")
        roles = {fields[name]: site for name, site in masks.items()}
        probability_roles = {fields[name]: rows for name, rows in metadata.items()}
        if (len(roles) != len(masks) or len(probability_roles) != len(metadata)
                or roles.keys() & probability_roles.keys()):
            raise ValueError("Direct SplitMix stochastic inputs overlap")
        seen, metadata_seen = set(), set()
        for region_name in update["regions"]:
            region = compiled[region_name]
            interface = region["interface"]
            for binding in interface["port_bindings"]["inputs"]:
                value = region["inputs"][binding["name"]]
                if value in probability_roles:
                    if (binding["logical_dtype"] != "torch.int32"
                            or binding["descriptor"]["shape"] != _METADATA_SPEC["shape"]):
                        raise ValueError("Direct SplitMix probability metadata is not an Int32 tile")
                    module = region["module"]
                    _verify_probability_input(module["image"]["sha256"], module["metadata"],
                        interface["program_index"], binding["position"], probability_roles[value], metadata_cache)
                    metadata_seen.add(value)
                if value not in roles:
                    continue
                if value in seen:
                    raise ValueError("Direct SplitMix port has more than one compiled consumer")
                seen.add(value)
                site_index = roles[value]
                if (binding["logical_dtype"] != "torch.bfloat16"
                        or binding["descriptor"]["shape"] != list(shape)):
                    raise ValueError("Direct SplitMix compiled mask changed its BF16 matrix ABI")
                module = region["module"]
                _verify_product(module["image"]["sha256"], module["metadata"],
                    interface["program_index"], binding["position"], sites[site_index], shape, cache)
        if seen != roles.keys():
            raise ValueError("Direct SplitMix port did not feed its exact compiled consumer")
        if metadata_seen != probability_roles.keys():
            raise ValueError("Direct SplitMix metadata has no verified compiled consumer")
    document = dict(contract=DIRECT_CONTRACT, identity=identity, matrix_shape=[matrix_rows, width],
                    ordered_site_slices=[list(row) for row in order],
                    bytes_per_update=len(names) * shape[0] * shape[1] * 2 + len(probability)*_METADATA_SPEC["bytes"],
                    verified_compiled_updates=len(updates), generated_during_prelaunch=True,
                    input_tape_uses_saved_mask_as_value=False)
    if accumulation > 1:
        document.update(accumulation=accumulation, frame_clock="completed_microbatches",
                        bytes_per_frame=document.pop("bytes_per_update"))
    if probability:
        document["ordered_probability_metadata"] = [list(row) for row in probability]
    return document


def _frame_bytes(document, maximum):
    if maximum == 1 and "accumulation" not in document:
        return document["bytes_per_update"]
    if (type(maximum) is not int or maximum <= 1 or document.get("accumulation") != maximum
            or document.get("frame_clock") != "completed_microbatches" or "bytes_per_update" in document):
        raise ValueError("SplitMix clock changed from its verified update windows")
    return document["bytes_per_frame"]


def verify_direct_program(program):
    """Recheck the actual compiled stochastic ports after planning and linking."""
    document = program["original_splitmix_inputs"]
    order = document["ordered_site_slices"]
    probability = document.get("ordered_probability_metadata", ())
    matrix_rows, width = document["matrix_shape"]
    sites, shape, expected_rows = _direct_shape(
        document["identity"], order, program["geometry"], width, probability)
    specs = direct_splitmix_port_specs(document)
    from .native_update_contract import microbatch_role, split_microbatch_role
    maximum = program.get("gradient_accumulation_steps", 1)
    if (matrix_rows != expected_rows or _frame_bytes(document, maximum) != sum(spec["bytes"] for spec in specs.values())
            or type(document["verified_compiled_updates"]) is not int
            or document["verified_compiled_updates"] < 2):
        raise ValueError("A direct SplitMix program lost its compiled proof")
    def base(role):
        return split_microbatch_role(role)[1]

    ports = program["ports"]
    frames = _frame_roles((p["role"] for p in ports), maximum)
    if [p for p in ports if base(p["role"]).startswith(DIRECT_PREFIXES)] != [
            dict(role=microbatch_role(i, name), **spec) for i in frames for name, spec in specs.items()]:
        raise ValueError("A direct SplitMix program changed its declared stochastic ports")
    variant = program.get("variant_schedule")
    blocks = ["first", "body"] if variant is None else [
        "first", *(item["block"] for scope in ("startup", "cycle") for item in variant[scope])]
    images = {row["image"]["binary_id"]: row["image"]["binary_id"] for row in program["modules"]}
    metadata = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    cache, metadata_cache = set(), set()
    for name in blocks:
        operations = program["blocks"][name]
        dynamic = [op["dynamic_role"] for op in operations if op.get("dynamic_role")]
        frames = _frame_roles(dynamic, maximum)
        events = [dict(op, call_id=index) for index, op in enumerate(operations)
                  if op["kind"] in ("toLayout", "submit") or base(op.get("dynamic_role", "")).startswith(DIRECT_PREFIXES)]
        creators = {op["dynamic_role"]: op for op in events if base(op.get("dynamic_role", "")).startswith(DIRECT_PREFIXES)}
        for prefix in DIRECT_PREFIXES:
            if [op["dynamic_role"] for op in events if base(op.get("dynamic_role", "")).startswith(prefix)] != [
                    microbatch_role(i, role) for i in frames for role in specs if role.startswith(prefix)]:
                raise ValueError("A direct SplitMix body changed the order or multiplicity of its input creators")
        uses = _consumers(events)
        for role, op in creators.items():
            if (op["kind"] not in ("create_borrowed_host", "create_owned_host")
                    or op["inputs"] or len(op["outputs"]) != 1
                    or any(op[key] != value for key, value in specs[base(role)].items())):
                raise ValueError("A direct SplitMix body changed the physical stochastic creator")
        for op, (index, _) in zip((op for role, op in creators.items() if base(role).startswith(PREFIX)),
                                   (x for _ in frames for x in order), strict=True):
            _verify_consumer(op, sites[index], shape, uses, images, metadata, cache)
        for op, (_, rows, _) in zip((op for role, op in creators.items() if base(role).startswith(PROBABILITY_PREFIX)),
                                  (x for _ in frames for x in probability), strict=True):
            wrapper, = op["outputs"]
            pending = [(op["call_id"], wrapper)]
            verified_readers = 0
            while pending:
                previous, wrapper = pending.pop()
                consumers = uses.get(wrapper, ())
                if not consumers:
                    raise ValueError("A direct SplitMix metadata owner has no reader")
                for consumer, port in consumers:
                    if consumer["call_id"] <= previous:
                        raise ValueError("A direct SplitMix metadata reader precedes its producer")
                    if consumer["kind"] == "toLayout":
                        converted, = consumer["outputs"]
                        pending.append((consumer["call_id"], converted))
                    elif consumer["kind"] == "submit":
                        binary = images[consumer["binary_id"]]
                        _verify_probability_input(binary, metadata[binary], consumer["program"],
                                                  port, rows, metadata_cache)
                        verified_readers += 1
            if not verified_readers:
                raise ValueError("A direct SplitMix metadata owner did not reach its compiled reader")


def attach_auxiliary(program, ordinary):
    """Reuse the original generator once per source slice, before device launch."""
    maximum = program.get("gradient_accumulation_steps", 1)
    document = program.get("original_splitmix_inputs")
    if document is None:
        return ordinary
    from .dense_dropout import DenseDropoutFrame
    from .dense_splitmix_dropout_tiles import SplitMixTileGeometry
    from .native_input_tape import digest

    identity = document["identity"]
    matrix_rows, width = matrix_shape = tuple(document["matrix_shape"])
    order = document["ordered_site_slices"]
    probability = document.get("ordered_probability_metadata", ())
    batch, sequence = program["geometry"]["B"], program["geometry"]["S"]
    specs = direct_splitmix_port_specs(document)
    if document["contract"] == DIRECT_CONTRACT:
        sites, _, expected_rows = _direct_shape(identity, order, program["geometry"], width, probability)
        if (type(document["verified_compiled_updates"]) is not int
                or document["verified_compiled_updates"] <= 0
                or matrix_rows != expected_rows
                or _frame_bytes(document, maximum) != sum(spec["bytes"] for spec in specs.values())):
            raise ValueError("Direct SplitMix changed its compiled input proof")
    else:
        item = document["source_result"]
        if (document["contract"] != CONTRACT or maximum != 1 or not document["original_source_words_verified"]
                or digest(item["path"]) != item["sha256"] or batch != 1 or sequence != matrix_rows
                or probability):
            raise ValueError("Original SplitMix source proof changed")
        sites = _sites(identity)
    if (identity["physical_sequence_buckets"] != [sequence]
            or not specs or any(not (0 <= index < len(sites) and 0 <= start < matrix_rows
                                     and start % _TILE_ROWS == 0) for index, start in order)):
        raise ValueError("Original SplitMix runtime geometry or ports changed")
    port_abi = {
        role: (spec["data_type_enum"], spec["itemsize"], tuple(spec["shape"]),
               tuple(spec["stride"]), spec["bytes"]) for role, spec in specs.items()
    }
    probability_tiles = tuple((index, SplitMixTileGeometry((rows, columns)))
                              for index, rows, columns in probability)

    def for_microbatch(batch, active, *, optimizer_update, microbatch_index, completed_microbatches):
        if (type(optimizer_update) is not int or optimizer_update < 0 or type(microbatch_index) is not int
                or not 0 <= microbatch_index < maximum or type(completed_microbatches) is not int
                or not optimizer_update <= completed_microbatches - microbatch_index <= optimizer_update * maximum):
            raise ValueError("Original SplitMix tape requires its actual microbatch clock")
        if program["geometry"]["B"] != 1 and (active.batch_size,active.sequence_length)!=(
                program["geometry"]["B"],sequence):
            raise ValueError("Direct batched SplitMix tape geometry changed")
        ports = {name: (dtype, width_bytes, tuple(shape), tuple(stride), size)
                 for name, dtype, width_bytes, shape, stride, size in active.ports
                 if name.startswith(DIRECT_PREFIXES)}
        if ports != port_abi:
            raise ValueError("Original SplitMix runtime stochastic ABI changed")
        if hasattr(ordinary, "for_update"):
            values = dict(ordinary.for_update(batch, active, optimizer_update=optimizer_update,
                                             microbatch_index=microbatch_index))
        else:
            values = dict(ordinary.for_contract(batch, active)
                          if hasattr(ordinary, "for_contract") else ordinary(batch))
        if ports.keys() & values.keys():
            raise ValueError("Two producers own an original SplitMix port")
        frame = DenseDropoutFrame(identity["seed"], completed_microbatches)
        cache = {}
        for ordinal, (index, start) in enumerate(order):
            role = f"{PREFIX}{ordinal:06d}"
            key = (index, start)
            if key not in cache:
                cache[key] = frame.binary_mask(sites[index], full_shape=matrix_shape,
                                               row_start=start, rows=_TILE_ROWS)
            values[role] = cache[key]
        for ordinal, (index, geometry) in enumerate(probability_tiles):
            role = f"{PROBABILITY_PREFIX}{ordinal:06d}"
            values[role] = geometry.metadata(frame, sites[index], row_start=0, column_start=0)
        return values

    def prepare(batch):
        raise ValueError("Original SplitMix tape requires its exact update clock")

    if maximum > 1:
        prepare.for_microbatch = for_microbatch
    else:
        def for_update(batch, active, *, optimizer_update, microbatch_index):
            return for_microbatch(batch, active, optimizer_update=optimizer_update,
                                  microbatch_index=microbatch_index, completed_microbatches=optimizer_update)
        prepare.for_update = for_update
    return prepare
