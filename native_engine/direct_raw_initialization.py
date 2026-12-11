"""Bind the original RAW GQA frozen producers under the direct compiler's existing lease."""

from dataclasses import replace
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

from .structural import pin, read


def _frozen_words(tensor):
    from .direct_initializers import tensor_bytes

    if tensor is None:
        return None
    return bytes(tensor_bytes(tensor))


def _decode_words(value, *, extent):
    import torch

    if value is None:
        return None
    words = bytes.fromhex(value["words"])
    if len(words) != extent or sha256(words).hexdigest() != value["sha256"]:
        raise ValueError("Original RAW affine initializer changed its exact BF16 words")
    return torch.frombuffer(bytearray(words), dtype=torch.bfloat16)


def _seal_words(tensor):
    words = _frozen_words(tensor)
    return None if words is None else dict(words=words.hex(), sha256=sha256(words).hexdigest())


def _prefix_reserve(callers):
    # Same original frozen prefix reserve. Only one admitted norm is live.
    return max(64 * ((caller.hidden_width + 31) // 32 * 32)
               * (caller.norm_node_index + 4) for caller in callers)


def materialize_raw_gqa_for_graph(model, canonical, previous, profile, *, compile_options,
                                  memory_admission, checkpoint, job):
    """Pass the observed producers to the leased worker without opening XLA."""
    from tt_finetune.runtime.compiled_bf16_rotary_materialization import (
        requires_tt_rotary_materialization, rotary_materialization_reserve,
    )
    from tt_finetune.runtime.dense_raw_frozen_affine import PreparedFrozenAffine, _hash
    from tt_finetune.runtime.dense_raw_gqa_memory import raw_gqa_frozen_initialization_admission
    from tt_finetune.runtime.dense_two_axis_raw_gqa_attention import raw_gqa_frozen_prefix_geometry_matches
    from tt_finetune.runtime.execution_runtime import _rotary_owner
    from tt_finetune.runtime.physical_memory_policy import estimated_memory_rejected
    from .direct_rotary import _producer_identity, request_frozen_rotary, materialized_rotary_tables

    descriptor = canonical.architecture
    sequence, = profile.physical_sequence_buckets
    if not requires_tt_rotary_materialization(compile_options):
        # The shared dense initializer already owns CPU-folded constants.
        return None
    if (not profile.compact_gqa_geometry or not profile.compiled_gqa_adjoint
            or not raw_gqa_frozen_prefix_geometry_matches(
                descriptor, batch_size=profile.batch_size, sequence_length=sequence)
            or profile.prepared_forward_affines):
        raise ValueError("Direct RAW GQA requires its original compact TT-prepared frozen producers")
    profile.validate(canonical, sequence)
    estimate, budget = raw_gqa_frozen_initialization_admission(canonical, profile, memory_admission)
    norms = [canonical.final_norm, *(norm for layer in canonical.layers
                                    for norm in (layer.input_norm, layer.post_norm))]
    reserve_rotary = rotary_materialization_reserve(head_dimension=descriptor.rope.rotary_dimension,
        hidden_features=descriptor.hidden_size, sequence_buckets=(sequence,))
    reserve_affine = _prefix_reserve([norm.native_caller for norm in norms])
    if estimated_memory_rejected(max(estimate, reserve_rotary, reserve_affine), budget):
        raise MemoryError("RAW frozen initializers exceed their unchanged guarded DRAM estimate")
    producers = [dict(path=norm.path, caller_sha256=norm.native_caller.sha256,
                      operands=[_seal_words(norm.weight), _seal_words(norm.bias)]) for norm in norms]
    rotary = _rotary_owner(model, canonical.mapping.decoder_path)
    request = dict(checkpoint=pin(Path(checkpoint) / "config.json"),
        geometry=dict(B=profile.batch_size, R=model._tt_architecture_report.plan.rank, S=sequence),
        descriptor=descriptor.to_dict(), options=compile_options, producer=_producer_identity(rotary),
        raw_gqa_inputs=dict(norms=producers, estimated_packed_peak_bytes=estimate, guarded_bytes=budget,
                            rotary_reserve=reserve_rotary, affine_reserve=reserve_affine))
    result = request_frozen_rotary(request, job)
    values = materialized_rotary_tables(result, sequence, descriptor.rope.rotary_dimension)
    prepared = []
    for norm, expected, returned in zip(norms, producers, result["affines"], strict=True):
        if (returned["path"], returned["caller_sha256"]) != (expected["path"], expected["caller_sha256"]):
            raise ValueError("Original leased RAW affine changed its caller lineage")
        raw = (norm.weight, norm.bias)
        effective = tuple(_decode_words(value, extent=descriptor.hidden_size * 2)
                          for value in returned["effective"])
        item = PreparedFrozenAffine(norm.native_caller.sha256, *raw, tuple(map(_hash, raw)),
                                    *effective, tuple(map(_hash, effective)))
        item.validate(norm.native_caller, *raw)
        if item.provenance() != returned["provenance"]:
            raise ValueError("Original leased RAW affine result was not the sealed device prefix")
        prepared.append((norm.path, item))
    updated = replace(profile, prepared_forward_affines=tuple(prepared))
    updated.validate(canonical, sequence)

    def tables(requested):
        if requested == 32 and requested != sequence:
            return previous(requested)  # This is the original tiny HOST observation.
        if requested != sequence:
            raise ValueError("RAW GQA requested an unobserved physical rotary bucket")
        return values
    tables.compiled_frozen_rotary_provenance = result["provenance"]
    return tables, updated, dict(
        dense_raw_frozen_rotary_factory=result["provenance"],
        dense_raw_frozen_affine_initialization=dict(
            prepared_norms=[dict(path=path, **item.provenance()) for path, item in prepared],
            source_derived_startup_reserve_bytes=reserve_affine),
        direct_raw_frozen_initialization=dict(
            leased_original_device_initializers=True, original_actual_packed_peak_bytes=estimate,
            unchanged_guarded_bytes=budget, rotary_reserve_bytes=reserve_rotary,
            affine_reserve_bytes=reserve_affine, source_optimizer_updates=0))


def materialize_on_device(path, invocation, *, authority, request, model, descriptor, mapping, sdk):
    """Compute only original frozen constants in the already leased worker."""
    import torch
    import torch_xla
    from tt_finetune.runtime.compiled_bf16_rotary_materialization import (
        compiled_bf16_tt_rotary_provider, requires_tt_rotary_materialization, rotary_materialization_reserve,
    )
    from tt_finetune.runtime.dense_batch_geometry import compiled_raw_affine_gqa_batch_topology
    from tt_finetune.runtime.dense_native_layer_norm_caller import observe_native_layer_norm_caller
    from tt_finetune.runtime.dense_raw_frozen_affine import prepare_tt_frozen_affine
    from tt_finetune.runtime.dense_raw_promoted_affine_norm import unit_offset_affine_caller
    from tt_finetune.runtime.dense_two_axis_raw_gqa_attention import raw_gqa_frozen_prefix_geometry_matches
    from tt_finetune.runtime.execution_runtime import _rotary_owner
    from tt_finetune.text_data.core import write_json
    from .compile_context import original_native_options
    from .direct_rotary import _producer_identity, cpu_rotary_tables, verify_rotary_lane
    from .probe import read_allocator_observation

    geometry, inputs = request["geometry"], request["raw_gqa_inputs"]
    checkpoint = Path(request["checkpoint"]["path"]).parent
    options = original_native_options(checkpoint, geometry=geometry, source_descriptor=request["descriptor"],
                                      source_weight_map=mapping.to_dict())
    reference = request["descriptor"]
    if (options != request["options"] or not requires_tt_rotary_materialization(options)
            or not compiled_raw_affine_gqa_batch_topology(descriptor)
            or not raw_gqa_frozen_prefix_geometry_matches(
                descriptor, batch_size=geometry["B"], sequence_length=geometry["S"])
            or any(getattr(descriptor, name) != reference[name] for name in (
                   "layer_count", "hidden_size", "head_dimension", "attention_heads", "kv_heads"))
            or descriptor.rope.rotary_dimension != reference["rope"]["rotary_dimension"]):
        raise ValueError("RAW GQA frozen preparation lost its original compiler/geometry contract")
    paths = [mapping.final_norm_path, *(name for layer in mapping.layers
             for name in (layer.input_norm_path, layer.post_attention_norm_path))]
    if None in paths or len(set(paths)) != len(paths):
        raise ValueError("Original RAW GQA requires distinct actual affine callers")
    callers = []
    norms = []
    for name, row in zip(paths, inputs["norms"], strict=True):
        if row["path"] != name and not row["path"].endswith("." + name):
            raise ValueError("Leased RAW affine does not match the actual model's ordered norm caller")
        module = model.get_submodule(name).requires_grad_(False).to(dtype=torch.bfloat16)
        caller = observe_native_layer_norm_caller(module, hidden_width=descriptor.hidden_size)
        if caller.sha256 != row["caller_sha256"] or not unit_offset_affine_caller(caller):
            raise ValueError("Leased RAW affine caller differs from the observed original unit-offset prefix")
        callers.append(caller)
        weight, bias = tuple(_decode_words(item, extent=descriptor.hidden_size * 2)
                             for item in row["operands"])
        norms.append(SimpleNamespace(native_caller=caller, weight=weight, bias=bias))
    raw_rotary = _rotary_owner(model, mapping.decoder_path)
    rotary = type(raw_rotary)(model.config, device=torch.device("cpu")).to(dtype=torch.bfloat16)
    if _producer_identity(rotary) != request["producer"]:
        raise ValueError("RAW GQA frozen rotary constructor differs from the actual loaded producer")
    sequence, width = geometry["S"], descriptor.rope.rotary_dimension
    reserve_rotary = rotary_materialization_reserve(head_dimension=width,
        hidden_features=descriptor.hidden_size, sequence_buckets=(sequence,))
    reserve_affine = _prefix_reserve(callers)
    memory = read_allocator_observation(invocation["allocator"])
    lane = invocation["lane"]
    if (memory["device_identity"][0] != lane["bdf"]
            or (reserve_rotary, reserve_affine) != (inputs["rotary_reserve"], inputs["affine_reserve"])
            or max(reserve_rotary, reserve_affine, inputs["estimated_packed_peak_bytes"]) > inputs["guarded_bytes"]
            or max(reserve_rotary, reserve_affine) >
               memory["bank_count"] * memory["largest_free_block_bytes"] - (1 << 30)):
        raise ValueError("Original RAW GQA frozen initialization exceeds its leased guarded resources")
    torch_xla.set_custom_compile_options({key: value for key, value in options.items() if key != "enable_trace"})
    device = torch_xla.device()
    tables = compiled_bf16_tt_rotary_provider(rotary,
        partial(cpu_rotary_tables, rotary, hidden_features=descriptor.hidden_size),
        device=device, head_dimension=width, hidden_features=descriptor.hidden_size,
        sequence_buckets=(sequence,))
    affines = []
    for row, norm in zip(inputs["norms"], norms, strict=True):
        prepared = prepare_tt_frozen_affine(norm, device=device)
        affines.append(dict(path=row["path"], caller_sha256=norm.native_caller.sha256,
            effective=[_seal_words(prepared.effective_weight), _seal_words(prepared.effective_bias)],
            provenance=prepared.provenance()))
    verify_rotary_lane(sdk, lane)
    artifacts = {}
    for role, tensor in zip(("cosine", "sine"), tables(sequence), strict=True):
        output = path.parent / (role + ".bin")
        with output.open("xb") as stream:
            stream.write(_frozen_words(tensor))
        artifacts[role] = pin(output)
    write_json(path.parent / "RESULT.json", dict(request=authority, tables=artifacts, affines=affines,
        provenance=tables.compiled_frozen_rotary_provenance, producer=_producer_identity(rotary),
        guarded_reserve_bytes=max(reserve_rotary, reserve_affine), source_optimizer_updates=0), overwrite=False)
