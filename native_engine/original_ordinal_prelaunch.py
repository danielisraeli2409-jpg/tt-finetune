"""Bind the original typed ordinal input provider for finite performance trials."""

import json
from hashlib import sha256
from pathlib import Path

from tt_finetune.runtime.native_input_tape import digest


def _ordinal_recipe_hash(ports):
    contract = []
    for port in sorted(ports, key=lambda port: port["ordinal"]):
        keys = ["input_role", "original_site", "ordinal", "config_seed", "row_major", "semantic"]
        if port["semantic"] == "LINEAR_ACTIVATION_COEFFICIENT":
            keys.extend(("rows", "columns", "keep_threshold", "gain_bits"))
        elif port["semantic"] == "ATTENTION_PROBABILITY_MT_STATE_PAGES":
            keys.extend(("tokens", "pages"))
        else:
            return None
        recipe = {key: port[key] for key in keys}
        if isinstance(recipe["original_site"], dict):
            recipe["original_site"] = recipe["original_site"]["path"]
        contract.append(recipe)
    return sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def qualified_original_device_scope(geometry, body_ports):
    resource = Path(__file__).with_name("resources") / "original-device-ordinal-scopes.json"
    for scope in json.loads(resource.read_text()):
        if geometry != scope["geometry"] or set(body_ports) != set(scope["blocks"]):
            continue
        if all(len(body) == scope["sites"]
               and all(port["microbatch_index"] == 0 for port in body)
               and _ordinal_recipe_hash(body) == scope["recipe_sha256"]
               for body in body_ports.values()):
            return scope
    return None


def _original_device_schedule_owns_rng(program, producer):
    scope = qualified_original_device_scope(program["geometry"], producer["body_ports"])
    return scope is not None and all(producer[key]["sha256"] == scope[key]
                                     for key in ("kernel", "state_page_kernel"))


def _qualified_writer_owns_rng(program):
    variants = program.get('qualified_kernel_variants', ())
    for variant in variants:
        metadata = variant['selected_metadata']
        if digest(metadata['path']) != metadata['sha256']:
            raise ValueError('Qualified ordinal writer descriptor changed')
        document = json.loads(Path(metadata['path']).read_text())
        for root in document['programs']:
            for operation in root['operations']:
                if operation['type_type'] != 'GenericOp':
                    continue
                for kernel in operation['type']['program']['kernels']:
                    if (kernel['config_type'] == 'WriterKernelConfig'
                            and 'OrdinalProbabilityCursor' in kernel['source']
                            and 'prepare_ordinal_probability(' in kernel['source']):
                        return True
    return False


def selection(program, *, steps, save_strategy):
    """The original qualification covered a fixed B1/G1 input tape."""
    producer = program.get("experimental_device_original_ordinal_rng")
    if (producer is None or steps != 24 or save_strategy != "none"
            or program["geometry"]["B"] != 1
            or any(program.get(key) for key in (
                "resume_identity", "evaluation_schedule", "terminal_evaluation",
                "geometry_variants", "input_window_variants", "source_execution_variants",
            ))
            or producer["clock"]["initial_completed_microsteps"] != 0
            or producer.get("source_replay_documents")):
        return None
    # Keep original device RNG ownership where its program contract is qualified.
    if (_original_device_schedule_owns_rng(program, producer)
            or _qualified_writer_owns_rng(program)):
        return None
    source = program["ordinal_inputs"]
    if producer["clock"]["source_inputs"] != source:
        raise ValueError("Ordinal preview lost its witnessed Source inputs")
    from tt_finetune.runtime.native_ordinal_inputs import DIRECT_INPUTS

    if digest(source["path"]) != source["sha256"]:
        raise ValueError("Ordinal preview input identity changed")
    if json.loads(Path(source["path"]).read_bytes()).get("schema") == DIRECT_INPUTS:
        return None  # Direct graphs keep the established device-side producer.
    if any(row["microbatch_index"] != 0 for rows in producer["body_ports"].values()
           for row in rows):
        return None
    import modular_ordinal_tiled_HOST_provider_250 as original

    providers = (Path(original.__file__).resolve(), Path(original.previous.__file__).resolve())
    return dict(contract="ORIGINAL_TYPED_ORDINAL_INPUTS_PREPARED_BEFORE_LAUNCH_V1",
                source_inputs=source, updates=steps,
                provider_sources=[dict(path=str(path), sha256=digest(path)) for path in providers])


def auxiliary_factory(program, contract, receipt):
    """Prepare the actual user input bytes with the existing original producer."""
    import torch
    from modular_ordinal_tiled_HOST_provider_250 import OrdinalTiledHostInputs
    from tt_finetune.runtime.native_input_tape import auxiliary_input_preparer
    from tt_finetune.runtime.native_ordinal_inputs import observed_source_values

    source = receipt["source_inputs"]
    if digest(source["path"]) != source["sha256"]:
        raise ValueError("Ordinal input receipt changed before preparation")
    if any(digest(item["path"]) != item["sha256"] for item in receipt["provider_sources"]):
        raise ValueError("Original ordinal provider source changed before preparation")
    document = json.loads(Path(source["path"]).read_text())
    frames = document["frames"]
    first = frames[0]
    identity, sequence = first["controller"], first["actual_S"]
    if any(frame["controller"] != identity or frame["actual_S"] != sequence
           or frame["actual_B"] != 1 or frame["micro"] != 0
           or frame["absolute_completed_microsteps"] != clock
           for clock, frame in enumerate(frames)):
        raise ValueError("Original prelaunch ordinal inputs require fixed, consecutive Source frames")
    observed = tuple(
        dict(site, role=("probability" if typed["semantic"] ==
                         "ATTENTION_PROBABILITY_MT_STATE_PAGES" else "coefficient"))
        for site, typed in zip(identity["buckets"][str(sequence)], first["sites"], strict=True)
    )
    ordinary = dict(program)
    ordinary.pop("ordinal_inputs")
    ordinary_auxiliary = auxiliary_input_preparer(ordinary, contract)

    def prepare(batch, active, *, optimizer_update, microbatch_index):
        if (microbatch_index != 0 or type(optimizer_update) is not int
                or not 0 <= optimizer_update < receipt["updates"]):
            raise ValueError("Ordinal preview clock differs from the actual data update")
        preview = OrdinalTiledHostInputs(identity, sequence=sequence, observed_sites=observed)
        preview.controller.set_microstep(optimizer_update)
        preview.completed = optimizer_update
        frame = preview.prepare(optimizer_update + 1)
        if optimizer_update < len(frames):
            for (_, expected), actual in zip(observed_source_values(frames[optimizer_update]),
                                             frame.values, strict=True):
                if not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)):
                    raise ValueError("Original typed ordinal input differs from the fresh Source words")
        if preview.controller.microstep != optimizer_update:
            raise ValueError("Preparing ordinal inputs advanced the preview clock")
        if hasattr(ordinary_auxiliary, "for_update"):
            values = ordinary_auxiliary.for_update(
                batch, active, optimizer_update=optimizer_update, microbatch_index=0)
        elif hasattr(ordinary_auxiliary, "for_contract"):
            values = ordinary_auxiliary.for_contract(batch, active)
        else:
            values = ordinary_auxiliary(batch)
        values = dict(values)
        values.update(zip(frame.roles, frame.values, strict=True))
        return values

    prepare.for_update = prepare
    return prepare
