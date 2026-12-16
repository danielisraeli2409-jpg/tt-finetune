"""Bind fresh prepared data to the original compiled causal input ports."""

from hashlib import sha256
from pathlib import Path

import torch

from tt_finetune.runtime.native_update_contract import microbatch_role, split_microbatch_role

from .direct_initializers import _creator_spec, attach_direct_initialization, tensor_bytes
from .original_frozen_lookup import FROZEN, write_binding
from .structural import pin, read


def update_window_counts(cadence, accumulation, geometry, *, finite_horizon=None):
    """Read the actual optimizer cadence without changing physical B/S."""
    if (cadence is None or cadence.get("contract") != "OBSERVED_OPTIMIZER_UPDATE_CADENCE_V1"
            or cadence.get("scope") not in ("observed_period", "finite_prefix") or not cadence.get("windows")):
        return ()
    counts = []
    shape = [geometry["B"], geometry["S"]]
    for window in cadence["windows"]:
        count = window["divisor"]
        if type(count) is not int or not 1 <= count <= accumulation or window["geometries"] != [shape] * count:
            return ()
        counts.append(count)
    # An exact one- or two-update request may bind its entire finite input
    # prefix. Any longer changing invocation needs an observed recurring tape.
    if (cadence["scope"] == "finite_prefix" and len(set(counts)) != 1
            and not (len(counts) == finite_horizon and len(counts) <= 2)):
        return ()
    return tuple(counts)


def bind_update_cadence(config, cadence, accumulation, geometry, horizon):
    """Admit one numerical invocation for each frame of the observed windows."""
    if config.gradient_accumulation_steps != accumulation:
        raise ValueError("Numerical owner and prepared accumulation policy differ")
    if accumulation == 1:
        return (1,)
    windows = update_window_counts(cadence, accumulation, geometry, finite_horizon=horizon)
    if not windows:
        raise ValueError("Direct accumulation needs proven optimizer windows for the invocation")
    config._tt_native_accumulation_candidate = True
    return windows


def optimizer_microbatch_prefix(counts, updates):
    """Count the observed microbatches preceding an absolute optimizer boundary."""
    periods, tail = divmod(updates, len(counts))
    return periods * sum(counts) + sum(counts[:tail])


def _lookup_storage(weight, initialization, directory):
    raw = tensor_bytes(weight)
    digest = sha256(raw).hexdigest()
    matrix = initialization["CPU_initializer_source"]
    for row in initialization["initializers"].values():
        if (row["kind"] == "CPU_creator_segment"
                and row["bytes"] == len(raw) and row["sha256"] == digest):
            # The descriptor carries the exact byte slice. HOST storage
            # sharing grants no device alias or shared allocation credit.
            return matrix, row["offset"]
    path = directory / "LOOKUP_BF16.bin"
    with path.open("xb") as stream:
        if stream.write(raw) != len(raw):
            raise OSError("Short write to the frozen embedding table")
    return pin(path), 0


def bind_training_frames(fragment, *, updates, update_owners, recurrent_seeds,
                         initializer_recipes, tensors, backing, embedding, geometry, steps,
                         head_role="lm_head_weight", sequence_geometry=None, optimizer_schedule=None,
                         accumulation=1, recurrent_period=1, ordinal_controller=None, module_input=None,
                         threefry_inputs=None, splitmix_inputs=None):
    """Use the actual embedding owner with fixed B/S and implicit positions."""
    frozen_lookup = module_input is None
    if frozen_lookup != (head_role is not None):
        raise ValueError("Direct input must bind its actual frozen or evolving causal owner")
    weight = embedding.weight
    batch, sequence = geometry["B"], geometry["S"]
    if (weight.device.type != "cpu" or weight.dtype != torch.bfloat16 or weight.ndim != 2
            or frozen_lookup and (weight.requires_grad or not weight.is_contiguous())):
        raise ValueError("Direct input requires its observed CPU embedding geometry and BF16 storage")
    vocab, hidden = weight.shape
    loss_head = fragment["external_cells"][head_role]["shape"] if frozen_lookup else [vocab, hidden]
    if not (0 < vocab < 2**31 and hidden >= 32 and hidden % 32 == 0
            and len(loss_head) == 2 and 0 < loss_head[0] < 2**31 and loss_head[1] == hidden
            and batch > 0 and sequence >= 2 and batch * sequence % 32 == 0
            and 0 < steps <= 2**24 and batch * sequence * steps * accumulation < 2**32):
        raise ValueError("Direct lookup geometry exceeds the original Native device ABI")
    integer = dict(shape=[batch, sequence], stride=[sequence, 1],
                   itemsize=8, data_type_enum=14, bytes=batch * sequence * 8)
    wire_specs = {
        "input_ids": dict(integer, value_range=[0, vocab - 1]),
        "attention_mask": integer,
    }
    ordinal_sites = {}
    if ordinal_controller is not None:
        from tt_finetune.runtime.native_ordinal_inputs import direct_ordinal_sites

        ordinal_sites = direct_ordinal_sites(ordinal_controller, geometry)
    from tt_finetune.runtime.native_splitmix_inputs import DIRECT_PREFIXES, direct_splitmix_port_specs
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_PROMOTED_PROBABILITY_CONTRACT,DIRECT_ROLE_PREFIX

    splitmix_ports = {}
    if splitmix_inputs is not None:
        if (splitmix_inputs.get("accumulation", 1) != accumulation
                or threefry_inputs is not None or ordinal_controller is not None):
            raise ValueError("Direct SplitMix needs its own verified microbatch clock")
        splitmix_ports = direct_splitmix_port_specs(splitmix_inputs)
    threefry_ports = ()
    if threefry_inputs is not None:
        from tt_finetune.runtime.native_threefry_inputs import DIRECT_FRAME_CONTRACTS
        if accumulation != 1 and threefry_inputs["contract"] not in DIRECT_FRAME_CONTRACTS:
            raise ValueError("Direct ThreeFry accumulation needs a verified frame clock")
        if threefry_inputs["contract"] == DIRECT_PROMOTED_PROBABILITY_CONTRACT and (
                not ordinal_sites or threefry_inputs["identity"]["model_seed"] != ordinal_controller["seed"]
                or any(value["semantic"] != "ORIGINAL_ORDINAL_FP32_COEFFICIENTS"
                       for value in ordinal_sites.values())):
            raise ValueError("Promoted probability and lifted module dropouts require their own site rosters and same seed")
        threefry_ports = tuple(f"{DIRECT_ROLE_PREFIX}{index:06d}"
                              for index in range(len(threefry_inputs["port_sites"])))
    frame_roles = {}
    body_owners = []
    body_counts = []
    input_field = "initial_hidden" if frozen_lookup else "input_ids"
    input_role = "token_lookup_rows" if frozen_lookup else "input_ids"
    compact_role = "attention_context"
    compact = any(split_microbatch_role(role)[1] == compact_role
                  for update in updates for role in update["update_inputs"])
    compact_spec = dict(shape=[batch * sequence, 32], stride=[32, 1], itemsize=4,
                        data_type_enum=0, bytes=batch * sequence * 32 * 4)
    for update, owners in zip(updates, update_owners, strict=True):
        fields = update["update_inputs"]
        body = list(owners)
        micros = {input_field: set(), "labels": set()}
        if compact:
            micros[compact_role] = set()
        for role, name in fields.items():
            micro, field = split_microbatch_role(role)
            if field not in micros:
                continue
            micros[field].add(micro)
            wire_role = microbatch_role(micro, input_role if field == input_field else field)
            external = fragment["external_cells"][name]
            _, spec = _creator_spec(external)
            memory = external["descriptor"]["layout"]["memory_desc"]
            if name in frame_roles or name in body:
                raise ValueError("Training body cannot share a mutable Native frame owner")
            if field == "initial_hidden":
                if (spec["shape"] != [batch, sequence, hidden] or spec["data_type_enum"] != 2
                        or memory.get("memory_config") != {
                            "buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"}
                        or memory.get("tile_shape") not in ({"x": 1, "y": 1}, {"x": 32, "y": 32})):
                    raise ValueError("Compiled hidden input does not accept the original device lookup layout")
            elif field == compact_role:
                if spec != compact_spec:
                    raise ValueError("Compiled attention needs its actual FP32 per-token context ABI")
            elif spec != integer or external.get("signed_input_range") != [-2**31, 2**31 - 1]:
                raise ValueError("Compiled loss does not accept checked Int64 labels")
            else:
                spec = dict(spec, value_range=[0, vocab - 1] if field == "input_ids" else [-100, loss_head[0] - 1])
            if wire_specs.setdefault(wire_role, spec) != spec:
                raise ValueError("Native update changes its fixed ordered input ABI")
            frame_roles[name] = wire_role
            body.append(name)
        if optimizer_schedule is not None:
            from tt_finetune.runtime.native_optimizer_inputs import ROLES, field_identity, source_values

            previous = optimizer_schedule["initial"] + update["step"] - 1
            rates = optimizer_schedule["learning_rates"]
            # The compiler checks symbolic prototypes beyond a short request.
            # Only the ABI matters here. The runtime tape still requires the
            # actual absolute step to be inside the original rate schedule.
            values = source_values(previous, rates[min(previous, len(rates) - 1)])
            for role in ROLES:
                spec = {key: value for key, value in field_identity(role, values[role]).items()
                        if key not in ("role", "sha256")}
                if wire_specs.setdefault(role, spec) != spec:
                    raise ValueError("Scheduled AdamW changes the exact ordered input ABI")
                if previous == 0 and role == "optimizer_previous_step" and role not in fields:
                    continue  # The original initial AdamW body uses a literal zero counter.
                name = fields[role]
                _, compiled_spec = _creator_spec(fragment["external_cells"][name])
                if compiled_spec != spec or name in frame_roles or name in body:
                    raise ValueError("Scheduled AdamW changes the compiled FP32 optimizer port")
                frame_roles[name] = role
                body.append(name)
        count = len(micros[input_field])
        expected = set(range(count))
        if not 1 <= count <= accumulation or any(ports != expected for ports in micros.values()):
            raise ValueError("Native update needs its actual ordered data ports for every microbatch")
        expected_ordinal = {microbatch_role(micro, role): site for micro in range(count)
                            for role, site in ordinal_sites.items()}
        if {role for role in fields if split_microbatch_role(role)[1].startswith("ordinal_site_")} != expected_ordinal.keys():
            raise ValueError("Native update needs every actual ordered dropout coefficient")
        for role, site in expected_ordinal.items():
            name = fields[role]
            _, spec = _creator_spec(fragment["external_cells"][name])
            if (name in frame_roles or name in body or any(spec[key] != site[key]
                    for key in ("shape", "data_type_enum", "itemsize"))
                    or wire_specs.setdefault(role, spec) != spec):
                raise ValueError("Native compiled dropout coefficient changes its typed port")
            frame_roles[name] = role
            body.append(name)
        expected_rng = tuple(microbatch_role(micro, role) for micro in range(count) for role in threefry_ports)
        if tuple(role for role in fields if split_microbatch_role(role)[1].startswith(DIRECT_ROLE_PREFIX)) != expected_rng:
            raise ValueError("Direct update changed the ordered ThreeFry input ports")
        for role in expected_rng:
            name = fields[role]
            _, spec = _creator_spec(fragment["external_cells"][name])
            if (name in frame_roles or name in body or spec != dict(
                    shape=[32, 32], stride=[32, 1], itemsize=4, data_type_enum=12, bytes=4096)
                    or wire_specs.setdefault(role, spec) != spec):
                raise ValueError("Direct update changed a typed ThreeFry input tile")
            frame_roles[name] = role
            body.append(name)
        expected_splitmix = {microbatch_role(micro, role): value for micro in range(count)
                             for role, value in splitmix_ports.items()}
        for prefix in DIRECT_PREFIXES:
            if ([role for role in fields if split_microbatch_role(role)[1].startswith(prefix)] !=
                    [role for role in expected_splitmix if split_microbatch_role(role)[1].startswith(prefix)]):
                raise ValueError("Direct update changed the ordered SplitMix stochastic ports")
        for role, expected in expected_splitmix.items():
            name = fields[role]
            _, spec = _creator_spec(fragment["external_cells"][name])
            if (name in frame_roles or name in body or spec != expected
                    or wire_specs.setdefault(role, spec) != spec):
                raise ValueError("Direct update changed a typed SplitMix stochastic tile")
            frame_roles[name] = role
            body.append(name)
        body_owners.append(body)
        body_counts.append(count)

    if not body_owners:
        raise ValueError("Direct lookup needs at least one training body")
    prepared = attach_direct_initialization(
        fragment, initializer_recipes=initializer_recipes, tensors=tensors, output=backing,
        update_owners=body_owners, recurrent_seeds=recurrent_seeds, frame_roles=frame_roles,
        recurrent_period=recurrent_period,
    )
    labels = prepared["cell_labels"]
    cell = max(labels) + 1
    for update, creators, count in zip(updates, prepared["update_creators"], body_counts, strict=True):
        for micro in range(count):
            for role in (("input_ids", "attention_mask") if frozen_lookup else ("attention_mask",)):
                labels.append(cell)
                creators.append(dict(kind="create_owned_host", inputs=[], outputs=[cell],
                                     dynamic_role=microbatch_role(micro, role), **integer))
                cell += 1
        if (optimizer_schedule is not None and update["step"] == 1
                and "optimizer_previous_step" not in update["update_inputs"]):
            # The input tape still carries its original first FP32 counter
            # field. Stage the typed HOST owner without a device consumer:
            # the first compiled AdamW body uses its literal zero.
            role = "optimizer_previous_step"
            labels.append(cell)
            creators.append(dict(kind="create_borrowed_host", inputs=[], outputs=[cell],
                                 dynamic_role=role, **wire_specs[role]))
            cell += 1
    directory = Path(backing).resolve(strict=True).parent
    if frozen_lookup:
        matrix, offset = _lookup_storage(weight, prepared, directory)
        prepared[FROZEN] = write_binding(directory / "LOOKUP.json", geometry=geometry, steps=steps,
                                        shape=weight.shape, matrix=matrix, byte_offset=offset)
    else:
        from tt_finetune.runtime.native_module_inputs import validate_document
        from tt_finetune.text_data.core import write_json

        document = validate_document(module_input)
        if document["hidden_shape"] != [batch, sequence, hidden] or "runtime_position_port" in document:
            raise ValueError("Direct module input needs its observed fixed causal geometry and positions")
        path = directory / "EVOLVING_INPUT.json"
        write_json(path, document, overwrite=False)
        prepared["source_evolving_module_input"] = dict(contract=document["contract"], binding=pin(path),
            original_ID_conversion_and_module_math_preserved=True, generated_lookup_sources=False,
            HOST_lookup_or_cached_hidden_input=False)
    prepared["geometry"] = dict(geometry)
    training_ports = ("input_ids", "attention_mask", "labels")
    if compact:
        training_ports += (compact_role,)
    if frozen_lookup:
        training_ports = ("token_lookup_rows", *training_ports)
    port_order = training_ports
    maximum = max(body_counts)
    for micro in range(1, maximum):
        wire_specs[microbatch_role(micro, "input_ids")] = wire_specs["input_ids"]
        wire_specs[microbatch_role(micro, "attention_mask")] = integer
    if optimizer_schedule is not None:
        from tt_finetune.runtime.native_optimizer_inputs import CONTRACT, ROLES
        from tt_finetune.text_data.core import write_json

        path = directory / "OPTIMIZER_INPUTS.json"
        write_json(path, dict(contract=CONTRACT, learning_rates=optimizer_schedule["learning_rates"]),
                   overwrite=False)
        prepared["optimizer_data_inputs"] = pin(path)
        port_order += ROLES
    if ordinal_sites:
        from tt_finetune.runtime.native_ordinal_inputs import DIRECT_INPUTS
        from tt_finetune.text_data.core import write_json

        path = directory / "ORDINAL_INPUTS.json"
        write_json(path, dict(schema=DIRECT_INPUTS, controller=ordinal_controller, geometry=geometry), overwrite=False)
        prepared["ordinal_inputs"] = pin(path)
        port_order += tuple(ordinal_sites)
    if threefry_ports:
        prepared["original_compiled_threefry_inputs"] = threefry_inputs
        port_order += threefry_ports
    if splitmix_ports:
        prepared["original_splitmix_inputs"] = splitmix_inputs
        port_order += tuple(splitmix_ports)
    port_order += tuple(microbatch_role(micro, role) for micro in range(1, maximum)
                        for role in (*training_ports, *ordinal_sites, *threefry_ports, *splitmix_ports))
    prepared["ports"] = [dict(role=role, **wire_specs[role]) for role in port_order]
    if accumulation > 1:
        prepared["gradient_accumulation_steps"] = accumulation
        counts = list(dict.fromkeys(body_counts))
        prepared["input_window_variants"] = [
            dict(microbatch_geometries=[dict(geometry) for _ in range(count)],
                 ports=[port for port in prepared["ports"] if split_microbatch_role(port["role"])[0] < count])
            for count in counts
        ]
        slots = {count: index for index, count in enumerate(counts)}
        prepared["update_window_slots"] = [slots[count] for count in body_counts]
        if frozen_lookup:
            prepared[FROZEN]["input_groups"] = [dict(microbatch=micro, input_role=microbatch_role(micro, "input_ids"),
                generated_role=microbatch_role(micro, "token_lookup_rows")) for micro in range(maximum)]
    # The original causal owners use zero-based positions. Right padding
    # cannot affect any earlier causal target and PreparedData checks that
    # every padded loss label is ignored before publishing an input frame.
    from tt_finetune.runtime.physical_geometry import SequenceGeometry

    sequence_geometry = sequence_geometry or SequenceGeometry(sequence)
    if sequence_geometry.physical_sequence_length != sequence:
        raise ValueError("Direct tape differs from the prepared physical tile envelope")
    if compact:
        prepared["input_semantics"] = dict(attention_mask="right_padding_causal",
                                           capabilities=["compact_attention_context_v1"])
    else:
        prepared["input_semantics"] = dict(
            attention_mask="right_padding_causal" if sequence_geometry.padding else "all_tokens", capabilities=[])
    return prepared


def bind_lookup_horizon(fragment, *, directory, geometry, steps):
    """Regenerate the invocation-specific lookup descriptor on a graph hit."""
    if FROZEN not in fragment:
        return fragment
    source = fragment[FROZEN]["binding"]
    if pin(source["path"]) != source:
        raise ValueError("Cached direct lookup descriptor changed")
    lookup = read(source["path"])
    if (lookup["geometry"] != geometry or not 0 < steps <= 2**24
            or geometry["B"] * geometry["S"] * steps * fragment.get("gradient_accumulation_steps", 1) >= 2**32):
        raise ValueError("Direct lookup horizon exceeds the existing compiled layout")
    shape = lookup["BF16_weight_slice"]
    binding = write_binding(
        directory / "LOOKUP.json", geometry=geometry, steps=steps,
        shape=(shape["rows"], shape["columns"]), matrix=lookup["matrix_storage"],
        byte_offset=shape["byte_offset"])
    return dict(fragment, **{FROZEN: dict(fragment[FROZEN], **binding)})
