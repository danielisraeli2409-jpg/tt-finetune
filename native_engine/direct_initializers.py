"""Bind fresh CPU tensor owners to the existing Native initialization ABI."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import isfinite, prod
from pathlib import Path

import torch

from .bounded_initialization import _prefix_sha256
from .direct_regions import original_bool_initializer_layout
from .liveness import backward
from .structural import pin


_TYPES = {
    "torch.float32": (torch.float32, "Float32", 0, 4),
    "torch.bfloat16": (torch.bfloat16, "BFloat16", 2, 2),
    "torch.int32": (torch.int32, "Int32", 12, 4),
    "torch.int64": (torch.int64, "Int64", 14, 8),
    "torch.bool": (torch.bool, "Bool", 18, 1),
}
_ORIGIN = "ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"
_ZEROS = bytes(4 << 20)


def tensor_bytes(tensor):
    return memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())


def _checked_signed_words(raw, bounds):
    if len(raw) % 8:
        raise ValueError("Incomplete Int64 initializer word")
    if raw:
        low, high = torch.aminmax(torch.frombuffer(bytearray(raw), dtype=torch.int64))
        if not bounds[0] <= int(low) <= int(high) <= bounds[1]:
            raise ValueError("Stored initializer exceeds its checked Int32 range")


def original_dense_seed_identity(words, *, dtype, shape):
    from .structural import initializer_role

    if dtype not in ("torch.bfloat16", "torch.float32"):
        raise ValueError("Original dense destination requires BF16 or FP32")
    _, _, type_enum, itemsize = _TYPES[dtype]
    if len(words) != 12 * itemsize or prod(shape) < 12:
        raise ValueError("Original dense destination requires its complete identity prefix")
    tag = initializer_role({"data_type_enum": type_enum}, words)
    if tag["role"] != "DENSE_DESTINATION_IDENTITY_V1":
        raise ValueError("Original dense destination identity changed")
    return dict(namespace=tag["namespace"], serial=tag["serial"])


def _literal_prefix_receipt(prefix, size):
    if not 0 < size <= 16 << 30 or not 0 < len(prefix) <= min(64, size):
        raise ValueError("Direct initializer exceeds the Native creator's byte extent")
    return dict(bytes=size, sha256=_prefix_sha256(prefix, size, _ZEROS), offset=0,
                kind="original_literal_prefix_zero_tail_v1", origin=_ORIGIN,
                literal_prefix=list(prefix), literal_prefix_bytes=len(prefix))


def _seed_prefix_receipts(recipes):
    roles, prefixes, sizes = [], [], []
    for role, recipe in recipes.items():
        if recipe["kind"] != "streamed_seed":
            continue
        prefix = recipe["prefix"]
        dtype, _, _, itemsize = _TYPES[recipe["dtype"]]
        elements = prod(recipe["shape"])
        if (not all(type(value) in (int, float) and isfinite(value) for value in prefix)
                or len(prefix) > elements):
            raise ValueError(f"Invalid tagged seed {role}")
        roles.append(role)
        prefixes.append(bytes(tensor_bytes(torch.tensor(prefix or [0.0], dtype=dtype))))
        sizes.append(elements * itemsize)
    if sum(sizes) < 256 << 20:
        return dict(zip(roles, map(_literal_prefix_receipt, prefixes, sizes), strict=True))
    # The payloads are independent byte strings. Hash their exact zero tails
    # concurrently without materializing them or merging any tensor owners.
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(roles, pool.map(_literal_prefix_receipt, prefixes, sizes), strict=True))


class DirectInitializerStore:
    """Write the original Native host-word backing without capturing training."""

    def __init__(self, stream):
        self.stream = stream
        self.offsets = {}

    def literal(self, tensor):
        if tensor.device.type != "cpu":
            raise ValueError("Direct initializers require CPU input words")
        raw = tensor_bytes(tensor)
        checksum = sha256(raw).hexdigest()
        size = len(raw)
        if not 0 < size <= 16 << 30:
            raise ValueError("Direct initializer exceeds the Native creator's byte extent")
        if size <= 64:
            return self.prefix(bytes(raw), size)
        key = size, checksum
        if key not in self.offsets:
            pad = -self.stream.tell() % 64
            self.stream.write(bytes(pad))
            self.offsets[key] = self.stream.tell()
            if self.stream.write(raw) != size:
                raise OSError("Short write to Native initializer backing")
        # Identical bytes may share a file slice. Every creator still gets
        # independent mutable backing through the runtime's original ABI.
        return dict(bytes=size, sha256=checksum, offset=self.offsets[key],
                    kind="CPU_creator_segment", origin=_ORIGIN)

    def prefix(self, prefix, size):
        return _literal_prefix_receipt(prefix, size)


def _creator_spec(external):
    desc = external["descriptor"]
    shape = list(external["shape"])
    dtype, physical_dtype, type_enum, itemsize = _TYPES[external["dtype"]]
    if external.get("signed_input_range") is not None:
        if dtype != torch.int64 or external["signed_input_range"] != [-2**31, 2**31 - 1]:
            raise ValueError("Invalid checked integer creator narrowing")
        physical_dtype = "Int32"
    if external.get("bool_creator_layout") is True:
        if dtype != torch.bool or not original_bool_initializer_layout(desc):
            raise ValueError("Invalid original Bool creator layout")
        physical_dtype = "BFloat16"
    memory = desc["layout"]["memory_desc"]
    if (desc["shape"] != shape or desc["mesh_shape"] != [1, 1]
            or desc["local_shape"] != shape or desc["shard_status"] != "Unsharded"
            or memory["storage_type"] != "Device" or memory["data_type"] != physical_dtype
            or any(type(extent) is not int or extent <= 0 or extent >= 2**32 for extent in shape)):
        raise ValueError("Unsupported Native initializer descriptor")
    size = prod(shape) * itemsize
    if size > 16 << 30:
        raise ValueError("Direct initializer exceeds the Native creator's byte extent")
    stride = [prod(shape[index + 1:]) for index in range(len(shape))]
    return dtype, dict(shape=shape, stride=stride, itemsize=itemsize,
                       data_type_enum=type_enum, bytes=size)


def native_recurring_seed(recipe, seed, *, spec, origin_step, original_sha256, period=1, phase=0):
    from .direct_recurrence import _seed_protocol

    layer, namespace, serial = _seed_protocol(recipe)
    if ((layer, namespace, serial) != (seed["layer"], seed["namespace"], seed["serial_at_origin"])
            or seed["dtype"] != recipe["dtype"] or seed["shape"] != spec["shape"]
            or seed["runtime_step_period"] != period or seed["serial_stride_per_period"] <= 0
            or seed["runtime_step_origin"] != origin_step):
        raise ValueError("Recurring streamed seed differs from the original creator")
    metadata = dict(origin=_ORIGIN, offset=0,
                bytes=spec["bytes"], sha256=original_sha256,
                layer=layer, namespace=namespace, serial_at_origin=serial,
                runtime_step_origin=origin_step,
                data_type_enum=spec["data_type_enum"], itemsize=spec["itemsize"])
    if period > 1:
        return dict(metadata, kind="source_defined_periodic_streamed_identity_v1",
                    runtime_step_period=period, source_body_phase=phase,
                    serial_stride_per_period=seed["serial_stride_per_period"])
    return dict(metadata, kind="source_defined_streamed_identity_v1",
                serial_stride_per_step=seed["serial_stride_per_period"])


def bind_original_literal_abi(row, spec):
    """Select the original initializer for an exact invariant FP32 unit."""
    word = b"\x00\x00\x80\x3f"
    if (row["kind"] == "original_literal_prefix_zero_tail_v1" and spec["data_type_enum"] == 0
            and spec["itemsize"] == spec["bytes"] == row["bytes"] == row["literal_prefix_bytes"] == 4
            and row["literal_prefix"] == list(word) and row["sha256"] == sha256(word).hexdigest()):
        return {key: value for key, value in dict(row, kind="invariant_original_FP32_unit").items()
                if key not in ("literal_prefix", "literal_prefix_bytes")}
    return row


def attach_direct_initialization(fragment, *, initializer_recipes, tensors, output,
                                 update_owners=(), recurrent_seeds=None, frame_roles=None, recurrent_period=1):
    """Attach fixed and update-local creators to a fresh Native fragment.

    Literal rows were written by the same store as this initializer backing.
    Distinct cells are retained even when the backing bytes are identical.
    Each update-local owner has exactly one typed creator in its own body.
    """
    output = Path(output).resolve(strict=True)
    external = fragment["external_cells"]
    frame_roles = {} if frame_roles is None else frame_roles
    provided = tensors.keys() | initializer_recipes.keys() | frame_roles.keys()
    if (provided != external.keys()
            or tensors.keys() & initializer_recipes.keys()
            or frame_roles.keys() & (tensors.keys() | initializer_recipes.keys())):
        raise ValueError("Direct initializer producers do not cover the external frontier exactly"
                         f" (missing={sorted(external.keys() - provided)[:8]},"
                         f" extra={sorted(provided - external.keys())[:8]})")
    owners = {}
    for index, roles in enumerate(update_owners):
        for role in roles:
            if role not in external or role in owners:
                raise ValueError("An update initializer must have one external owner and one body")
            owners[role] = index
    if frame_roles.keys() - owners.keys():
        raise ValueError("A live input must belong to a single training body")
    recurrent_seeds = {} if recurrent_seeds is None else recurrent_seeds
    cycle_start = len(update_owners) - recurrent_period
    if any(owners.get(role, -1) < cycle_start
           or initializer_recipes.get(role, {}).get("kind") != "streamed_seed"
           for role in recurrent_seeds):
        raise ValueError("Recurring seed must be owned by the recurring body")
    targets = {int(cell): tuple(port) for cell, port in fragment["external_layouts"].items()}
    if targets.keys() != {value["cell"] for value in external.values()}:
        raise ValueError("A placed initializer lacks an exact input layout exemplar")
    labels = fragment["cell_labels"].copy()
    layouts = fragment["layouts"].copy()
    layout_ids = {(row["binary_id"], row["program"], row["port"]): row["label"] for row in layouts}
    next_layout = max(layout_ids.values(), default=-1) + 1
    initializers = {}
    instructions = []
    per_update = [[] for _ in update_owners]
    seed_prefixes = _seed_prefix_receipts(initializer_recipes)
    with output.open("r+b") as stream:
        stream.seek(0, 2)
        extent = stream.tell()
        store = DirectInitializerStore(stream)
        checked = {}
        for role, external_value in external.items():
            dtype, spec = _creator_spec(external_value)
            bool_layout = external_value.get("bool_creator_layout") is True
            if bool_layout and initializer_recipes.get(role, {}).get("kind") != "streamed_initializer":
                raise ValueError("Original Bool layout requires a frozen initializer")
            if role in frame_roles:
                creator_source = dict(dynamic_role=frame_roles[role])
            elif role in tensors:
                value = tensors[role]
                if value.dtype != dtype or list(value.shape) != spec["shape"] or value.device.type != "cpu":
                    raise ValueError(f"Fresh input {role} changed its initializer ABI")
                if external_value.get("signed_input_range") is not None:
                    minimum, maximum = torch.aminmax(value)
                    if int(minimum) < -2**31 or int(maximum) > 2**31 - 1:
                        raise ValueError(f"Fresh input {role} exceeds checked Int32 range")
                row = store.literal(value)
            else:
                recipe = initializer_recipes[role]
                if recipe["dtype"] != str(dtype) or recipe["shape"] != spec["shape"]:
                    raise ValueError(f"Initializer recipe {role} changed its tensor contract")
                if "signed_input_range" in external_value:
                    minimum, maximum = external_value["signed_input_range"]
                    observed = recipe.get("observed_signed_range")
                    if (observed is None or len(observed) != 2
                            or any(type(value) is not int for value in observed)
                            or not minimum <= observed[0] <= observed[1] <= maximum):
                        raise ValueError(f"Fixed initializer {role} exceeds its checked integer input range")
                if recipe["kind"] == "streamed_seed":
                    row = seed_prefixes[role]
                    if "dense_seed_identity" in recipe:
                        identity = original_dense_seed_identity(bytes(row["literal_prefix"]),
                            dtype=recipe["dtype"], shape=spec["shape"])
                        if identity != recipe["dense_seed_identity"] or role in recurrent_seeds:
                            raise ValueError("Original dense destination seed changed between compilation and binding")
                        row = dict(kind="source_defined_dense_identity_v1", origin=row["origin"],
                            offset=0, sha256=row["sha256"], bytes=row["bytes"], **identity,
                            data_type_enum=spec["data_type_enum"], itemsize=spec["itemsize"])
                    elif role in recurrent_seeds:
                        owner = owners[role]
                        row = native_recurring_seed(recipe, recurrent_seeds[role], spec=spec,
                            origin_step=owner + 1, original_sha256=row["sha256"], period=recurrent_period,
                            phase=owner - cycle_start)
                elif recipe["kind"] == "streamed_initializer":
                    row = recipe["native"]
                    if row["bytes"] != spec["bytes"] or row["origin"] != _ORIGIN:
                        raise ValueError(f"Literal initializer {role} has an invalid backing extent")
                    if row["kind"] == "CPU_creator_segment":
                        offset, length = row["offset"], row["bytes"]
                        if type(offset) is not int or not 0 <= offset <= extent - length or offset % 64:
                            raise ValueError(f"Literal initializer {role} has an invalid backing offset")
                        bounds = external_value.get("signed_input_range")
                        key = offset, length, row["sha256"], tuple(bounds or ()), bool_layout
                        if key not in checked:
                            stream.seek(offset)
                            digest = sha256()
                            positive_zero_words = True
                            for chunk in range(0, length, len(_ZEROS)):
                                raw = stream.read(min(len(_ZEROS), length - chunk))
                                digest.update(raw)
                                if positive_zero_words:
                                    positive_zero_words = not any(raw[:64]) and raw.count(0) == len(raw)
                                if bounds is not None:
                                    _checked_signed_words(raw, bounds)
                                if bool_layout and max(raw, default=0) > 1:
                                    raise ValueError(f"Literal initializer {role} has non-Boolean words")
                            stream.seek(0, 2)
                            if digest.hexdigest() != row["sha256"]:
                                raise ValueError(f"Literal initializer {role} has changed bytes")
                            checked[key] = positive_zero_words
                        if (role in owners and checked[key]
                                and "fixed_lookup_source" not in recipe):
                            # The original runtime gives each zero recipe its
                            # own private backing through the borrowed creator.
                            row = dict(row, kind="zero")
                    elif row["kind"] != "original_literal_prefix_zero_tail_v1" or row != store.prefix(
                            bytes(row["literal_prefix"]), row["bytes"]):
                        raise ValueError(f"Literal initializer {role} has an invalid prefix")
                    elif "signed_input_range" in external_value:
                        prefix = bytes(row["literal_prefix"])
                        raw = prefix.ljust((len(prefix) + 7) // 8 * 8, b"\0")
                        _checked_signed_words(raw, external_value["signed_input_range"])
                    elif bool_layout and max(row["literal_prefix"]) > 1:
                        raise ValueError(f"Literal initializer {role} has non-Boolean words")
                else:
                    raise ValueError(f"Unrecognized initializer recipe for {role}")
            creator = len(labels)
            labels.append(creator)
            cell = external_value["cell"]
            key = targets[cell]
            if key not in layout_ids:
                layout_ids[key] = next_layout
                layouts.append(dict(label=next_layout, binary_id=key[0], program=key[1], port=key[2]))
                next_layout += 1
            if role not in frame_roles:
                source_producer = initializer_recipes.get(role, {}).get("fixed_lookup_source")
                if source_producer is not None:
                    protocol = "OBSERVED_FROZEN_TABLE_FIXED_INDICES_V1"
                    if (row["kind"] != "CPU_creator_segment"
                            or source_producer["source_kind"] != protocol
                            or source_producer["source_table"] != recipe["literal_initializer_role"]
                            or not all(source_producer.get(key) is True for key in (
                                "frozen_table", "token_value_independent_indices", "source_edge_plan_reused"))
                            or (spec["data_type_enum"], spec["itemsize"]) != (2, 2)
                            or any(source_producer[key] != spec[key]
                                   for key in ("shape", "bytes", "data_type_enum", "itemsize"))
                            or source_producer["sha256"] != row["sha256"]):
                        raise ValueError("Fixed lookup initializer differs from its original frozen producer")
                    row = dict(row, kind="source_observed_frozen_lookup_v1",
                               source_protocol=protocol, source_producer=source_producer,
                               **{key: spec[key] for key in ("shape", "data_type_enum", "itemsize")})
                initializers[role] = bind_original_literal_abi(row, spec)
                creator_source = dict(initializer=role)
            target = per_update[owners[role]] if role in owners else instructions
            factory = ("create_borrowed_host" if role not in frame_roles
                       and row["kind"] in (
                           "source_defined_dense_identity_v1", "source_observed_frozen_lookup_v1", "zero")
                       else "create_owned_host")
            target.extend([
                dict(kind=factory, inputs=[], outputs=[creator], **creator_source, **spec),
                dict(kind="toLayout", inputs=[creator], outputs=[cell], layout=layout_ids[key], retain_option=1),
            ])
    if backward([*instructions, *(op for body in per_update for op in body)], fragment["first_live_in"]):
        raise ValueError("Native initialization leaves missing graph owners")
    return dict(fragment, CPU_initializer_source=pin(output), initializers=initializers,
                layouts=layouts, cell_labels=labels,
                update_creators=per_update,
                blocks=dict(fragment["blocks"], initialization=instructions))
