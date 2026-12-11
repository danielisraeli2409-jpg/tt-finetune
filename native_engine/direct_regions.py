"""Bind compile-only outputs to explicit graph tensor roles.

This compiler frontend exposes actual compiled layouts and producer roles
to Native planning. It infers no aliasing or allocation from a logical edge.
"""

import io
import json
import os
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import MappingProxyType


def open_compile_only_client(plugin):
    """Use the pinned PJRT compiler inside an isolated HOST compiler worker."""
    descriptor = os.environ.get("TT_COMPILE_ONLY_SYSTEM_DESC")
    if descriptor is None or not Path(descriptor).is_file():
        raise ValueError("Offline region compilation requires its hardware descriptor")
    from jaxlib import xla_client

    xla_client.load_pjrt_plugin_dynamically("tt", str(plugin))
    xla_client.initialize_pjrt_plugin("tt")
    return xla_client.make_c_api_client("tt")


def _stablehlo_identity(graph):
    if isinstance(graph, bytes):
        return sha256(graph).hexdigest(), len(graph)
    digest = sha256()
    size = 0
    # Hash diagnostic input without holding a second, fully encoded graph.
    for start in range(0, len(graph), 65536):
        chunk = graph[start:start + 65536].encode("utf-8")
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def compile_region_image(client, graph, *, compiler_options, observe=None):
    """Emit one region with the SDK's normal compiler and no tensor execution."""
    from jaxlib import xla_client
    from ttxla_tools.serialization import parse_executable

    options = xla_client.CompileOptions()
    options.env_option_overrides = list(compiler_options.items())
    if observe is not None:
        digest, size = _stablehlo_identity(graph)
        observe("compile_and_load_begin", stablehlo_sha256=digest, stablehlo_bytes=size,
                compiler_options=dict(compiler_options))
    # On this SDK, loading in compile-only mode prepares a serializable
    # executable solely on the HOST.
    executable = client.compile_and_load(graph, client.devices(), options)
    if observe is not None:
        observe("serialize_executable_begin")
    with io.BytesIO(client.serialize_executable(executable)) as serialized:
        if observe is not None:
            observe("ttser_extract_begin", envelope_bytes=serialized.getbuffer().nbytes)
        ttir, ttnn, image = parse_executable(serialized)
    if observe is not None:
        observe("ttser_extract_end", ttir_characters=len(ttir), ttnn_characters=len(ttnn), image_bytes=len(image))
    if b"TTNN" not in image[:16] or "ttnn." not in ttnn:
        raise ValueError("The SDK did not emit a TTNN training region")
    return image


class DirectRegionCompiler:
    """Reuse exact StableHLO images within one isolated compiler invocation."""

    @classmethod
    def for_training(cls, client, *, geometry, descriptor, checkpoint=None, weight_map=None):
        from .compile_context import original_native_options

        options = original_native_options(checkpoint, geometry=geometry, source_descriptor=descriptor,
                                          source_weight_map=weight_map)
        return cls(client, compiler_options=options)

    def __init__(self, client, *, compiler_options):
        self.client = client
        self.options = MappingProxyType(dict(compiler_options))
        self._registry = None
        self._images = {}

    def compile(self, graph, *, compiler_options=None, observe=None):
        from tt_torch.tt_lang import iter_registered_operations

        # A graph references TT-Lang implementations by versioned operation
        # IDs. A replaced registration must not inherit cached image bytes.
        registry = tuple((entry.operation_id, entry.version_tag, entry.arg_roles, entry.impl)
                         for entry in iter_registered_operations())
        if registry != self._registry:
            self._images.clear()
            self._registry = registry
        options = self.options if compiler_options is None else compiler_options
        key = graph, tuple(sorted(options.items()))
        if key in self._images:
            return self._images[key], True
        image = compile_region_image(self.client, graph, compiler_options=options, observe=observe)
        self._images[key] = image
        return image, False

    def compile_regions(self, regions, *, directory, metadata_helper, checked_i32_inputs=(),
                        fixed_bool_inputs=(), options_by_region=None, observe=None):
        """Persist immutable images and extract metadata once per binary payload."""
        from tt_finetune.native_compiler_metadata import extract

        directory = Path(directory).resolve(strict=True)
        image_dir = directory / "images"
        image_dir.mkdir()
        checked_i32_inputs = set(checked_i32_inputs)
        fixed_bool_inputs = set(fixed_bool_inputs)
        options_by_region = {} if options_by_region is None else options_by_region
        images = {}
        image_digests = {}
        ordered = []
        hits = 0
        compile_seconds = 0
        started = monotonic()
        for binary_id, (name, (graph, interface)) in enumerate(regions.items(), 1):
            before = monotonic()
            region_observer = None if observe is None else partial(
                observe, region=name, region_ordinal=binary_id, training_phase=interface.get("training_phase"))
            image, reused = self.compile(graph, compiler_options=options_by_region.get(name), observe=region_observer)
            compile_seconds += monotonic() - before
            hits += reused
            digest = image_digests.get(image)
            if digest is None:
                digest = sha256(image).hexdigest()
                image_digests[image] = digest
            new_image = digest not in images
            if new_image:
                path = image_dir / (digest + ".ttnn")
                with path.open("xb") as stream:
                    if stream.write(image) != len(image):
                        raise OSError("Short write to a Native compiler image")
                images[digest] = dict(path=str(path), sha256=digest)
            if region_observer is not None:
                region_observer("image_resolved", image_sha256=digest, image_bytes=len(image),
                                reused_compilation=reused, persisted_image=new_image)
            # Sharing bytes never coalesces runtime binary or workspace owners.
            ordered.append((name, interface, dict(images[digest], binary_id=binary_id)))
        image_seconds = monotonic() - started

        started = monotonic()
        metadata_dir = directory / "metadata"
        request = directory / "metadata-request.json"
        with request.open("x", encoding="utf-8") as stream:
            json.dump(dict(helper=metadata_helper, images=list(images.values()), output=str(metadata_dir)), stream)
        if observe is not None:
            observe("metadata_begin", unique_image_payloads=len(images))
        extract(request)
        if observe is not None:
            observe("metadata_end")
        pins = json.loads((metadata_dir / "index.json").read_text())
        metadata_seconds = monotonic() - started

        started = monotonic()
        interfaces = {}
        for digest, pin in pins.items():
            raw = Path(pin["path"]).read_bytes()
            if sha256(raw).hexdigest() != pin["sha256"]:
                raise ValueError("Native compiler metadata changed before binding graph roles")
            document = json.loads(raw)
            (index, public), = [(index, program) for index, program in enumerate(document["programs"])
                                if not program["private"]]
            interfaces[digest] = document["schema_hash"], index, public
        compiled = {}
        for name, interface, image in ordered:
            schema, index, program = interfaces[image["sha256"]]
            checked = checked_i32_inputs.intersection(row["name"] for row in interface["inputs"])
            ports = bind_compiled_ports(interface, program, checked_i32_inputs=checked,
                                        fixed_bool_inputs=fixed_bool_inputs)
            compiled[name] = dict(module=dict(image=image, metadata=pins[image["sha256"]]),
                                  interface=dict(interface, image_sha256=image["sha256"],
                                                 schema_hash=schema, program_index=index, port_bindings=ports),
                                  inputs={row["name"]: row["name"] for row in ports["inputs"]},
                                  outputs={row["name"]: row["name"] for row in ports["outputs"]})
        if observe is not None:
            observe("port_binding_end")
        return compiled, dict(compiler_requests=len(ordered), compiler_invocations=len(ordered) - hits,
                              compiler_image_hits=hits, unique_image_payloads=len(images),
                              compiler_seconds=compile_seconds, image_stage_seconds=image_seconds,
                              metadata_seconds=metadata_seconds, port_binding_seconds=monotonic() - started)


def original_bool_initializer_layout(descriptor):
    """Recognize the original Bool creator to DRAM row BF16 upload."""
    memory = descriptor["layout"]["memory_desc"]
    return (memory["data_type"] == "BFloat16" and memory["storage_type"] == "Device"
            and memory["tile_shape"] == {"x": 1, "y": 1}
            and memory["memory_config"] == {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"})


def bind_compiled_ports(declared, compiled, *, checked_i32_inputs=(), fixed_bool_inputs=()):
    """Join named graph values to the TTNN image by verified ordinal and ABI."""
    data_types = {
        "torch.bfloat16": "BFloat16", "torch.float32": "Float32",
        "torch.int32": "Int32", "torch.int64": "Int64", "torch.bool": "Bool",
    }
    bindings = {}
    checked_i32_inputs = set(checked_i32_inputs)
    for direction in ("inputs", "outputs"):
        seen_ids = {}
        bindings[direction] = []
        for position, (port, physical) in enumerate(zip(declared[direction], compiled[direction], strict=True)):
            global_id = physical["global_id"]
            desc = physical["desc"]
            if type(global_id) is not int or global_id < 0:
                raise ValueError(f"Invalid compiled tensor identity for {port['name']}")
            physical_dtype = desc["layout"]["memory_desc"]["data_type"]
            if tuple(port["shape"]) != tuple(desc["shape"]):
                raise ValueError(f"Compiled shape changed for {port['name']}")
            binding = {"name": port["name"], "position": position,
                       "global_id": global_id, "logical_dtype": port["dtype"], "descriptor": desc}
            compact = port.get("compact_row_checkpoint")
            if compact is not None:
                expected = {"torch.int64": "Int32", "torch.bool": "BFloat16"}.get(port["dtype"])
                low, high = compact["bounds"]
                if (expected is None or physical_dtype != expected or compact["storage"] != expected
                        or low != 0 or type(high) is not int or not 0 <= high < 2**31
                        or port["dtype"] == "torch.bool" and high != 1):
                    raise ValueError(f"Original compact row checkpoint {port['name']} changed its storage contract")
                binding["compact_row_checkpoint"] = compact
            elif physical_dtype != data_types[port["dtype"]]:
                if (direction == "inputs" and port["name"] in checked_i32_inputs
                        and port["dtype"] == "torch.int64" and physical_dtype == "Int32"):
                    binding["signed_input_range"] = [-2**31, 2**31 - 1]
                elif (direction == "inputs" and port["name"] in fixed_bool_inputs
                        and port["dtype"] == "torch.bool" and original_bool_initializer_layout(desc)):
                    binding["bool_creator_layout"] = True
                else:
                    raise ValueError(f"Compiled {direction} type changed for {port['name']}: "
                                     f"{port['dtype']} lowered to {physical_dtype}")
            if global_id in seen_ids:
                original = seen_ids[global_id]
                if (direction != "outputs" or original["descriptor"] != desc
                        or original["logical_dtype"] != binding["logical_dtype"]):
                    raise ValueError(f"Invalid repeated compiled tensor identity for {port['name']}")
                # Preserve the executable's full return arity and declare the
                # identity without granting physical allocation or alias credit.
                binding["repeated_output_position"] = original["position"]
            else:
                seen_ids[global_id] = binding
            bindings[direction].append(binding)
    return bindings


def bind_compiled_edge(producer, output, consumer, input_):
    """Describe a dependency without granting unproven storage aliasing."""
    source, = [port for port in producer["port_bindings"]["outputs"] if port["name"] == output]
    target, = [port for port in consumer["port_bindings"]["inputs"] if port["name"] == input_]
    transport = layout_transport_required(source, target, edge=f"{output} to {input_}")
    return {
        "producer": {"image_sha256": producer["image_sha256"], "program": producer["program_index"],
                     "port": source},
        "consumer": {"image_sha256": consumer["image_sha256"], "program": consumer["program_index"],
                     "port": target},
        "requires_layout_transport": transport,
    }


def layout_transport_required(source, target, *, edge):
    """Compare physical ports, including any checked input narrowing contract."""
    origin, destination = source["descriptor"], target["descriptor"]
    for key in ("shape", "local_shape", "mesh_shape", "shard_status"):
        if origin.get(key) != destination.get(key):
            raise ValueError(f"Geometry changed on compiled edge {edge}")
    origin_memory = origin["layout"]["memory_desc"]
    destination_memory = destination["layout"]["memory_desc"]
    if (source["logical_dtype"] != target["logical_dtype"]
            or origin_memory["data_type"] != destination_memory["data_type"]
            or source.get("signed_input_range") != target.get("signed_input_range")
            or source.get("bool_creator_layout") != target.get("bool_creator_layout")
            or source.get("compact_row_checkpoint") != target.get("compact_row_checkpoint")):
        raise ValueError(f"Compiled edge {edge} needs an explicit typed conversion")
    return origin["layout"] != destination["layout"]


def bind_ordered_regions(regions, *, external_values, state_carry=()):
    """Bind a declared update body in its original order, including loop edges.

    Each region maps its compiled ports to logical values. External values
    describe the logical shape and dtype promised by initializer, data or
    state owners upstream. The physical planner decides how to realize them.
    """
    producers = {}
    external_uses = {}
    dependencies = []
    for name, region in regions.items():
        interface = region["interface"]
        input_ports = {port["name"]: port for port in interface["port_bindings"]["inputs"]}
        for direction in ("inputs", "outputs"):
            ports = {port["name"] for port in interface["port_bindings"][direction]}
            if ports != region[direction].keys():
                raise ValueError(f"{name} has a missing or extra {direction} dependency")
        for port, value in region["inputs"].items():
            if value in external_values:
                declared = external_values[value]
                compiled = input_ports[port]
                if (tuple(declared["shape"]) != tuple(compiled["descriptor"]["shape"])
                        or declared["dtype"] != compiled["logical_dtype"]
                        or declared.get("bool_creator_layout") != compiled.get("bool_creator_layout")):
                    raise ValueError(f"{name}.{port} differs from external tensor contract {value}")
                external_uses.setdefault(value, []).append((name, port))
                continue
            if value not in producers:
                raise ValueError(f"{name}.{port} reads {value} before its producer")
            owner, output = producers[value]
            dependencies.append({
                "value": value,
                "producer_region": owner,
                "consumer_region": name,
                **bind_compiled_edge(regions[owner]["interface"], output, interface, port),
            })
        for port, value in region["outputs"].items():
            if value in external_values or value in producers:
                raise ValueError(f"Multiple producers for logical value {value}")
            producers[value] = (name, port)

    state_edges = []
    destinations = set()
    for next_value, previous_value in state_carry:
        if (next_value not in producers or previous_value not in external_uses
                or previous_value in destinations):
            raise ValueError(f"Unbound or repeated recurring state {previous_value}")
        destinations.add(previous_value)
        owner, output = producers[next_value]
        for consumer, port in external_uses[previous_value]:
            state_edges.append({
                "previous_value": previous_value,
                "next_value": next_value,
                "producer_region": owner,
                "consumer_region": consumer,
                **bind_compiled_edge(regions[owner]["interface"], output,
                                     regions[consumer]["interface"], port),
            })
    return {"dependencies": dependencies, "external_uses": external_uses, "state_carry": state_edges}


class DirectRegionTrace:
    """Associate StableHLO argument order with declared input owners."""

    def __init__(self):
        self._started = monotonic()
        self.stablehlo_seconds = 0.0
        self.port_discovery_seconds = 0.0
        self._inputs = {}
        self._roles = {}
        self._current_wrapper_roles = {}
        self._graph_texts = {}
        self.destination_rebindings = None

    def input(self, name, shape, dtype):
        import torch_xla
        from torch_xla.core.xla_builder import create_placeholder_tensor

        if name in self._inputs:
            raise ValueError(f"Duplicate direct region input {name}")
        value = create_placeholder_tensor(shape, dtype)
        self._inputs[name] = (tuple(shape), str(dtype))
        self._roles[torch_xla._XLAC._xla_get_tensor_id(value)] = name
        return value

    def is_input(self, value):
        import torch_xla
        from tt_finetune.runtime.segmented_resident_engine import _is_single_device_data_root

        return (self._wrapper_role(torch_xla._XLAC._xla_get_tensor_id(value)) is not None
                and _is_single_device_data_root(torch_xla._XLAC._get_xla_tensors_text([value])))

    def input_name(self, value):
        import torch_xla

        tensor_id = torch_xla._XLAC._xla_get_tensor_id(value)
        role = self._wrapper_role(tensor_id)
        if role is None:
            raise KeyError(tensor_id)
        return role

    def _wrapper_role(self, tensor_id):
        return self._current_wrapper_roles.get(tensor_id, self._roles.get(tensor_id))

    def publish_output(self, name, value, *, preserve_wrapper=False):
        """Seal a region result and retain a wrapper when the owner needs it."""
        import torch_xla

        xla = torch_xla._XLAC
        previous_id = xla._xla_get_tensor_id(value)
        previous_role = self._wrapper_role(previous_id)
        was_input = previous_role is not None
        if was_input and self.destination_rebindings is not None:
            self.destination_rebindings[name] = previous_role
        leaf = self.input(name, value.shape, value.dtype)
        if was_input or preserve_wrapper:
            # TT-Lang writes to caller-owned destinations. A replay owner can
            # likewise require the same completed Python tensor at the head.
            xla._replace_xla_tensor(value, leaf)
            current_id = xla._xla_get_tensor_id(value)
            if current_id == previous_id:
                self._roles[current_id] = name
            if self._roles.get(current_id) != name or not self.is_input(value):
                raise ValueError("Mutated region output lost its sealed XLA binding")
        return value if preserve_wrapper else leaf

    def finish(self, outputs, *, optional_inputs=(), region_boundary=False):
        import torch_xla
        from torch_xla.core.xla_model import get_stablehlo

        roots = list(outputs.values())
        started = monotonic()
        graph = get_stablehlo(roots)
        if region_boundary:
            # The compiler already keys images by exact StableHLO text.
            # Keep every region's distinct roles and share immutable text.
            graph = self._graph_texts.setdefault(graph, graph)
        ports_started = monotonic()
        self.stablehlo_seconds += ports_started - started
        input_ids, _ = torch_xla._XLAC._get_tensors_xla_device_data_node(roots)
        ports = set(input_ids)
        if len(ports) != len(input_ids) or not ports <= self._roles.keys():
            raise ValueError("Direct training region changed the declared input owners")
        names = [self._roles[port] for port in input_ids]
        unused = set()
        if not region_boundary:
            unused = self._inputs.keys() - set(names)
            missing = unused - set(optional_inputs)
            if missing:
                raise ValueError(f"Direct training region dropped required inputs: {sorted(missing)}")
        now = monotonic()
        self.port_discovery_seconds += now - ports_started
        elapsed, self._started = now - self._started, now
        return graph, {
            "graph_seconds": elapsed,
            "unused_inputs": sorted(unused),
            "inputs": [
                {"name": name, "shape": self._inputs[name][0], "dtype": self._inputs[name][1]}
                for name in names
            ],
            "outputs": [
                {"name": name, "shape": tuple(value.shape), "dtype": str(value.dtype)}
                for name, value in outputs.items()
            ],
        }


def trace_region(inputs, expression, *, optional_inputs=()):
    trace = DirectRegionTrace()
    values = {name: trace.input(name, shape, dtype) for name, (shape, dtype) in inputs.items()}
    return trace.finish(expression(values), optional_inputs=optional_inputs)
