"""Materialize the original frozen rotary owner before direct training preparation."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .structural import pin, read


def original_streamed_plan(descriptor, geometry, *, bounded_loss=False, batched_logits=False):
    from tt_finetune.runtime.execution_planner import plan_execution
    from tt_finetune.runtime.streamed_compiled_replay import original_attention_family_for_plan

    plan = plan_execution(descriptor, rank=geometry["R"], batch_size=geometry["B"],
                          sequence_length=geometry["S"])
    if plan.selection("attention").implementation == "native_streamed_causal":
        # The fixed native GQA adjoint owns a single sequence. The
        # planner also advertises the original safe adjoint for a true
        # batch. Bind that choice before both loss and replay admission.
        if bounded_loss or (batched_logits and geometry["B"] > 1
                and plan.selection("attention").fallback == "safe_streamed_causal"):
            from tt_finetune.runtime.native_source_policy import bounded_loss_reference_backend

            backend = bounded_loss_reference_backend(plan, "auto", prefer_original_safe=True)
            return plan, original_attention_family_for_plan(plan, requested_backend=backend)
        # The existing fixed streamed owner keeps its own GQA admission.
        return plan, None
    return plan, original_attention_family_for_plan(plan)


def bounded_batched_streamed_loss(descriptor, geometry):
    """Select the original BF16 loss owner from the measured workload shape."""
    if geometry["B"] <= 1:
        return None
    from tt_finetune.runtime.native_source_policy import original_bounded_loss_candidate

    return original_bounded_loss_candidate(((geometry["B"], geometry["S"]),),
        descriptor.vocabulary_size, descriptor.hidden_size)


def cpu_rotary_tables(rotary, sequence, *, hidden_features):
    import torch

    with torch.no_grad():
        return tuple(value.detach().contiguous() for value in rotary(
            torch.zeros((1, sequence, hidden_features), dtype=torch.bfloat16),
            torch.arange(sequence).reshape(1, -1)))


def _producer_identity(rotary):
    from .direct_initializers import tensor_bytes

    return dict(module=type(rotary).__module__ + "." + type(rotary).__qualname__,
                inverse_frequency_sha256=sha256(tensor_bytes(rotary.inv_freq)).hexdigest())


def materialize_for_graph(rotary, *, checkpoint, geometry, descriptor, options, job, plain_batched=False):
    """Bind the graph to freshly computed TT constants under its owning lease."""
    request = dict(checkpoint=pin(Path(checkpoint) / "config.json"), geometry=geometry,
                   descriptor=descriptor.to_dict(), options=options, producer=_producer_identity(rotary))
    if plain_batched:
        request["plain_batched"] = True
    result = request_frozen_rotary(request, job)
    return materialized_rotary_tables(result, geometry["S"], descriptor.head_dimension)


def materialize_centered_for_graph(rotary, *, descriptor, tokens, batch_size, table_dtype,
                                   observation, checkpoint, rank, options, job):
    """Request actual tables from the existing supervised frozen producer worker."""
    request = dict(checkpoint=pin(Path(checkpoint) / "config.json"), descriptor=descriptor.to_dict(),
        geometry=dict(B=batch_size, R=rank, S=tokens), options=options, producer=_producer_identity(rotary),
        centered_frozen=dict(table_dtype=str(table_dtype), observation=observation))
    result = request_frozen_rotary(request, job)
    if (result["source_optimizer_updates"] != 0
            or result["provenance"]["table_dtype"] != str(table_dtype)
            or result["provenance"]["observation"] != read(job / "ROTARY_REQUEST.json")["centered_frozen"]["observation"]):
        raise ValueError("Frozen centered worker changed observed producer or returned unqualified tables")
    return materialized_rotary_tables(result, tokens, descriptor.head_dimension, dtype=table_dtype)


def materialize_affine_gated_for_graph(rotary, *, descriptor, tokens, batch_size,
                                       checkpoint, rank, options, job):
    request = dict(checkpoint=pin(Path(checkpoint) / "config.json"), descriptor=descriptor.to_dict(),
        geometry=dict(B=batch_size, R=rank, S=tokens), options=options,
        producer=_producer_identity(rotary), affine_gated_partial=True)
    result = request_frozen_rotary(request, job)
    if result["source_optimizer_updates"] != 0 or result["provenance"]["contract"] != "affine_gated_partial_rope":
        raise ValueError("Leased affine rotary preparation changed the frozen initializer contract")
    return materialized_rotary_tables(result, tokens, descriptor.rope.rotary_dimension)


def materialize_fp32_for_graph(rotary, previous, *, descriptor, sequence_buckets, batch_size,
                               compile_options, checkpoint, rank, region_options, job):
    import torch
    from tt_finetune.runtime.compiled_fp32_rotary_materialization import fp32_rotary_provider_from_tables

    sequence, = sequence_buckets
    request = dict(checkpoint=pin(Path(checkpoint) / "config.json"),
        geometry=dict(B=batch_size, R=rank, S=sequence), descriptor=descriptor.to_dict(),
        options=region_options, dense_fp32_options=compile_options, producer=_producer_identity(rotary))
    result = request_frozen_rotary(request, job)
    provenance = result["provenance"]
    if (result["source_optimizer_updates"] != 0
            or provenance["contract"] != "original_TT_actual_module_FP32_rotary_materialization_v1"
            or provenance["compiler_options"] != region_options
            or provenance["physical_sequence_buckets"] != [sequence]):
        raise ValueError("Leased FP32 rotary preparation changed the selected frozen producer contract")
    values = materialized_rotary_tables(result, sequence, descriptor.head_dimension, dtype=torch.float32)
    return fp32_rotary_provider_from_tables(previous, {sequence: values}, provenance)


def materialize_four_norm_for_graph(rotary, previous, *, descriptor, sequence_buckets, batch_size,
                                    compile_options, checkpoint, rank, job):
    """Use the original admitted TT table producer outside compile-only tracing."""
    from tt_finetune.runtime.dense_compiled_rotary import validate_compiled_bf16_rotary

    _, buckets = validate_compiled_bf16_rotary(rotary, previous,
        head_dimension=descriptor.rope.rotary_dimension, sequence_buckets=sequence_buckets)
    sequence, = buckets
    request = dict(checkpoint=pin(Path(checkpoint) / "config.json"),
        geometry=dict(B=batch_size, R=rank, S=sequence), descriptor=descriptor.to_dict(),
        options=compile_options, producer=_producer_identity(rotary), four_norm=True)
    result = request_frozen_rotary(request, job)
    if (result["source_optimizer_updates"] != 0 or
            result["provenance"]["contract"] != "original_TT_actual_module_BF16_rotary_materialization_v1"):
        raise ValueError("Leased rotary preparation changed its original BF16 initializer contract")
    values = materialized_rotary_tables(result, sequence, descriptor.rope.rotary_dimension)

    def tables(requested):
        if type(requested) is not int or requested != sequence:
            raise ValueError("Four-boundary TT rotary requested outside its actual physical bucket")
        return values

    tables.compiled_frozen_rotary_provenance = result["provenance"]
    return tables


def request_frozen_rotary(request, job):
    from time import monotonic, sleep
    from tt_finetune.text_data.core import write_json

    path = job / "ROTARY_REQUEST.json"
    write_json(path, request, overwrite=False)
    receipt = job / "rotary" / "RESULT.json"
    failure = job / "ROTARY_FAILURE.json"
    deadline = monotonic() + 180
    while not receipt.is_file():
        if failure.is_file():
            raise RuntimeError(read(failure)["error"])
        if monotonic() >= deadline:
            raise TimeoutError("Leased frozen rotary materialization did not finish")
        sleep(.1)
    result = read(receipt)
    if result["request"] != pin(path) or result["producer"] != request["producer"]:
        raise ValueError("Frozen rotary result differs from the actual model's producer")
    return result


def materialized_rotary_tables(result, sequence, width, *, dtype=None):
    import torch

    dtype = torch.bfloat16 if dtype is None else dtype
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Frozen rotary table precision is not represented")
    size = sequence * width * (torch.finfo(dtype).bits // 8)
    values = []
    for role in ("cosine", "sine"):
        item = result["tables"][role]
        words = Path(item["path"]).read_bytes()
        if (len(words) != size or sha256(words).hexdigest() != item["sha256"]
                or item["sha256"] != result["provenance"]["frozen_table_hashes"][str(sequence)][role]):
            raise ValueError("Frozen rotary table changed before graph binding")
        values.append(torch.frombuffer(bytearray(words), dtype=dtype).reshape(1, sequence, width))
    return tuple(values)


def prepare_rotary(request, *, profile, lease, allocator, job):
    """Use the stock SDK on the same leased card as the training request."""
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    from tt_finetune.text_data.core import write_json
    from .launch import device_idle, guarded_worker_environment, supervise

    lane, descriptors, paths = lease
    directory = job / "rotary"
    directory.mkdir()
    payload = directory / "REQUEST.json"
    write_json(payload, dict(
        request=pin(request), allocator=allocator, lane=lane, lease_descriptors=descriptors,
        lease_paths=paths, SDK=NativeRuntimeSource.packaged().verify()), overwrite=False)
    environment = guarded_worker_environment(lane, profile, job=directory)
    environment.pop("TT_COMPILE_ONLY_SYSTEM_DESC", None)
    environment.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", USE_TORCH_XLA="1")
    device_idle(lane["device"])
    code = supervise([sys.executable, "-B", "-m", __name__, str(payload)], environment=environment,
                     descriptors=descriptors, job=directory, lane=lane, profile=profile)
    if code:
        raise RuntimeError(f"Leased frozen rotary materialization failed. See {directory / 'runtime.log'}")
    device_idle(lane["device"])


def _four_norm_rotary_options(checkpoint, descriptor, mapping, request):
    from tt_finetune.runtime.compiled_bf16_rotary_materialization import requires_tt_rotary_materialization
    from tt_finetune.runtime.dense_batch_geometry import compiled_four_norm_geometry
    from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

    from .compile_context import original_four_boundary_compile_inputs, original_native_options

    geometry = request["geometry"]
    observed = request["descriptor"]
    worker_options = streamed_compile_policy(physical_sequences=(geometry["S"],),
        batch_size=geometry["B"], vocabulary_size=descriptor.vocabulary_size)["options"]
    # The compile worker observed the loaded, frozen four-norm block. The
    # initializer's meta model only identifies the checkpoint and rotary ports.
    fields = ("hidden_size", "head_dimension", "vocabulary_size", "layer_count")
    if (observed["block_norm_placement"] != "pre_post_norm" or not compiled_four_norm_geometry(descriptor)
            or any(getattr(descriptor, field) != observed[field] for field in fields)
            or descriptor.rope.rotary_dimension != observed["rope"]["rotary_dimension"]
            or not original_four_boundary_compile_inputs(checkpoint)
            or not requires_tt_rotary_materialization(worker_options)
            or worker_options != request["options"]):
        raise ValueError("Frozen rotary does not represent the original four-boundary initialization policy")
    return dict(original_native_options(checkpoint, geometry=geometry, source_descriptor=observed,
        source_weight_map=mapping.to_dict()), **worker_options)


def _materialize(path):
    from functools import partial
    from tt_finetune._runtime_bootstrap import activate_bundled_runtime

    activate_bundled_runtime()
    import torch
    import torch_xla
    from transformers import AutoConfig, AutoModelForCausalLM
    from tt_finetune.architecture import describe_model
    from tt_finetune.runtime.compiled_bf16_rotary_materialization import (
        compiled_bf16_tt_rotary_provider, requires_tt_rotary_materialization, rotary_materialization_reserve,
    )
    from tt_finetune.runtime.execution_runtime import _rotary_owner
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource, require_inherited_native_lease
    from .compile_context import original_native_options, source_compile_context
    from .probe import read_allocator_observation
    invocation = read(path)
    require_inherited_native_lease(invocation["lease_descriptors"], invocation["lease_paths"])
    lane = invocation["lane"]
    sdk = NativeRuntimeSource.packaged()
    if (os.environ.get("TT_VISIBLE_DEVICES") != lane["bdf"]
            or os.environ.get("TT_COMPILE_ONLY_SYSTEM_DESC") or sdk.verify() != invocation["SDK"]):
        raise ValueError("Frozen rotary must use its exact physical lane and SDK")
    authority = invocation["request"]
    request = read(authority["path"])
    checkpoint = Path(request["checkpoint"]["path"]).parent
    if pin(authority["path"]) != authority or pin(checkpoint / "config.json") != request["checkpoint"]:
        raise ValueError("Frozen rotary source configuration changed")

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    descriptor, mapping = describe_model(model, dtype="bfloat16")
    geometry = request["geometry"]
    if "dense_fp32_options" in request:
        from tt_finetune.runtime.compiled_fp32_rotary_materialization import materialize_fp32_tt_rotary_tables

        observed = request["descriptor"]
        fields = ("hidden_size", "head_dimension", "layer_count", "vocabulary_size")
        if (not requires_tt_rotary_materialization(request["dense_fp32_options"])
                or any(getattr(descriptor, field) != observed[field] for field in fields)
                or not descriptor.rope.uses_rope
                or descriptor.rope.rotary_dimension != observed["rope"]["rotary_dimension"]
                or descriptor.rope.rotary_dimension != descriptor.head_dimension):
            raise ValueError("Leased FP32 rotary differs from the loaded physical producer contract")
        original = _rotary_owner(model, mapping.decoder_path)
        rotary = type(original)(config, device=torch.device("cpu")).to(dtype=torch.bfloat16)
        if _producer_identity(rotary) != request["producer"]:
            raise ValueError("FP32 rotary constructor differs from the actual loaded producer")
        sequence = geometry["S"]
        reserve = rotary_materialization_reserve(head_dimension=descriptor.head_dimension,
            hidden_features=descriptor.hidden_size, sequence_buckets=(sequence,))
        memory = read_allocator_observation(invocation["allocator"])
        if (memory["device_identity"][0] != lane["bdf"]
                or reserve > memory["bank_count"] * memory["largest_free_block_bytes"] - (1 << 30)):
            raise ValueError("FP32 rotary exceeds the leased allocator's guarded capacity")
        options = request["options"]
        torch_xla.set_custom_compile_options(options)
        tables, provenance = materialize_fp32_tt_rotary_tables(rotary, device=torch_xla.device(),
            head_dimension=descriptor.head_dimension, hidden_features=descriptor.hidden_size,
            sequence_buckets=(sequence,))
        verify_rotary_lane(sdk, lane)
        _write_rotary_tables(path.parent, authority, request["producer"], reserve, tables[sequence],
            dict(provenance, compiler_options=options))
        return
    if request.get("affine_gated_partial") is True:
        _materialize_affine_gated(path, invocation, authority, request, model, descriptor, mapping, sdk)
        return
    if "centered_frozen" in request:
        _materialize_centered(path, invocation, authority, request, model, descriptor, mapping, sdk)
        return
    if "raw_gqa_inputs" in request:
        from .direct_raw_initialization import materialize_on_device

        materialize_on_device(path, invocation, authority=authority, request=request,
                              model=model, descriptor=descriptor, mapping=mapping, sdk=sdk)
        return
    if request.get("four_norm") is True:
        options = _four_norm_rotary_options(checkpoint, descriptor, mapping, request)
    else:
        bounded_loss = bounded_batched_streamed_loss(descriptor, geometry)
        _, family = original_streamed_plan(descriptor, geometry, bounded_loss=bounded_loss is not None)
        if bounded_loss is None:
            options = original_native_options(checkpoint, geometry=geometry, source_descriptor=request["descriptor"])
        else:
            # The original compiler context merges the bounded training options
            # into the physical-bucket scope before materializing these tables.
            options, _ = source_compile_context(checkpoint, geometry,
                source_policy={"original_batched_loss_candidate": bounded_loss},
                source_descriptor=request["descriptor"], source_weight_map=mapping.to_dict())
        from tt_finetune.runtime.native_execution_policy import compile_options
        from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

        worker_policy = streamed_compile_policy(physical_sequences=(geometry["S"],),
            batch_size=geometry["B"], vocabulary_size=descriptor.vocabulary_size)
        rotary_options = compile_options(worker_policy["options"], config)
        plain_batched = request.get("plain_batched", False)
        if (family != "safe_streamed" or not requires_tt_rotary_materialization(rotary_options)
                or options != request["options"] or
                (plain_batched != (geometry["B"] > 1 and bounded_loss is None))):
            raise ValueError("Frozen rotary does not represent the original selected initialization policy")
    original = _rotary_owner(model, mapping.decoder_path)
    rotary = type(original)(config, device=torch.device("cpu")).to(dtype=torch.bfloat16)
    if _producer_identity(rotary) != request["producer"]:
        raise ValueError("Frozen rotary constructor differs from the loaded checkpoint model")
    sequence = geometry["S"]
    reserve = rotary_materialization_reserve(head_dimension=descriptor.head_dimension,
        hidden_features=descriptor.hidden_size, sequence_buckets=(sequence,))
    memory = read_allocator_observation(invocation["allocator"])
    if (memory["device_identity"][0] != lane["bdf"]
            or reserve > memory["bank_count"] * memory["largest_free_block_bytes"] - (1 << 30)):
        raise ValueError("Frozen rotary initialization exceeds the leased allocator's guarded capacity")

    torch_xla.set_custom_compile_options({key: value for key, value in options.items() if key != "enable_trace"})
    tables = compiled_bf16_tt_rotary_provider(rotary,
        partial(cpu_rotary_tables, rotary, hidden_features=descriptor.hidden_size),
        device=torch_xla.device(), head_dimension=descriptor.head_dimension,
        hidden_features=descriptor.hidden_size, sequence_buckets=(sequence,))
    verify_rotary_lane(sdk, lane)
    _write_rotary_tables(path.parent, authority, _producer_identity(rotary), reserve,
        tables(sequence), tables.compiled_frozen_rotary_provenance)


def _write_rotary_tables(directory, authority, producer, reserve, tables, provenance):
    from tt_finetune.text_data.core import write_json
    from .direct_initializers import tensor_bytes

    artifacts = {}
    for role, tensor in zip(("cosine", "sine"), tables, strict=True):
        output = directory / (role + ".bin")
        with output.open("xb") as stream:
            stream.write(tensor_bytes(tensor))
        artifacts[role] = pin(output)
    write_json(directory / "RESULT.json", dict(request=authority, tables=artifacts,
        provenance=provenance, producer=producer,
        guarded_reserve_bytes=reserve, source_optimizer_updates=0), overwrite=False)


def _materialize_centered(path, invocation, authority, request, model, descriptor, mapping, sdk):
    from functools import partial

    import torch
    import torch_xla
    from tt_finetune.runtime.compiled_bf16_rotary_materialization import rotary_materialization_reserve
    from tt_finetune.runtime.dense_centered_frozen_position import (
        _compile_actual_frozen_module, observe_frozen_centered_producer,
    )
    from tt_finetune.runtime.execution_runtime import _rotary_owner
    from tt_finetune.text_data.core import write_json
    from .compile_context import original_native_options
    from .direct_initializers import tensor_bytes
    from .probe import read_allocator_observation

    geometry, contract = request["geometry"], request["centered_frozen"]
    options = original_native_options(Path(request["checkpoint"]["path"]).parent, geometry=geometry,
        source_descriptor=request["descriptor"], source_weight_map=mapping.to_dict())
    fields = ("block_norm_placement", "norm_kind", "hidden_size", "layer_count", "head_dimension",
              "attention_heads", "kv_heads", "qkv_projection_layout", "mlp_kind", "gate_up_layout")
    table_dtypes = {str(dtype): dtype for dtype in (torch.bfloat16, torch.float32)}
    dtype = table_dtypes.get(contract["table_dtype"])
    if (dtype is None or options != request["options"] or descriptor.rope.rotary_dimension != descriptor.head_dimension
            or any(getattr(descriptor, field) != request["descriptor"][field] for field in fields)):
        raise ValueError("Frozen centered options or the actual model owners changed")
    original = _rotary_owner(model, mapping.decoder_path)
    rotary = type(original)(model.config, device=torch.device("cpu")).to(dtype=torch.bfloat16)
    if _producer_identity(rotary) != request["producer"]:
        raise ValueError("Frozen centered constructor differs from the observed original producer")

    sequence, width, batch = geometry["S"], descriptor.head_dimension, geometry["B"]
    _, _, observation = observe_frozen_centered_producer(
        rotary, partial(cpu_rotary_tables, rotary, hidden_features=descriptor.hidden_size),
        tokens=sequence, hidden_features=descriptor.hidden_size, dimension=width)
    if json.loads(json.dumps(observation)) != contract["observation"]:
        raise ValueError("Frozen centered interleaved producer differs from the observed loaded model")
    reserve = batch * rotary_materialization_reserve(head_dimension=width, hidden_features=descriptor.hidden_size,
                                                     sequence_buckets=(sequence,))
    lane = invocation["lane"]
    memory = read_allocator_observation(invocation["allocator"])
    if (memory["device_identity"][0] != lane["bdf"]
            or reserve > memory["bank_count"] * memory["largest_free_block_bytes"] - (1 << 30)):
        raise ValueError("Frozen centered initialization exceeds the guarded capacity of its actual lane")

    torch_xla.set_custom_compile_options(options)
    tables = _compile_actual_frozen_module(rotary, tokens=sequence, hidden_features=descriptor.hidden_size,
        device=torch_xla.device(), batch_size=batch, table_dtype=dtype)
    if any(table.dtype != dtype or tuple(table.shape) != (1, sequence, width) or not bool(table.isfinite().all())
           for table in tables):
        raise ValueError("Original centered table compiler changed the observed output ABI")
    verify_rotary_lane(sdk, lane)
    artifacts = {}
    for role, table in zip(("cosine", "sine"), tables, strict=True):
        output = path.parent / (role + ".bin")
        with output.open("xb") as stream:
            stream.write(tensor_bytes(table))
        artifacts[role] = pin(output)
    provenance = dict(table_dtype=str(dtype), observation=contract["observation"],
        compiler_options=options, frozen_table_hashes={str(sequence): {role: row["sha256"]
            for role, row in artifacts.items()}})
    write_json(path.parent / "RESULT.json", dict(request=authority, tables=artifacts, provenance=provenance,
        producer=_producer_identity(rotary), guarded_reserve_bytes=reserve, source_optimizer_updates=0),
        overwrite=False)


def _materialize_affine_gated(path, invocation, authority, request, model, descriptor, mapping, sdk):
    import math

    import torch
    import torch_xla
    from tt_finetune.runtime.compiled_bf16_rotary_materialization import rotary_materialization_reserve
    from tt_finetune.runtime.dense_affine_gated_profile import (
        affine_gated_topology, compile_affine_gated_rotary_tables,
    )
    from tt_finetune.runtime.dense_two_axis_affine_gated_attention import POLICY_ENV, affine_gated_sequence_matches
    from tt_finetune.runtime.execution_runtime import _rotary_owner
    from tt_finetune.runtime.public_attention_memory_policy import OWNER_POLICY_DEFAULTS
    from tt_finetune.text_data.core import write_json

    from .compile_context import original_native_options, uses_outer_options_for_affine_frozen_position
    from .direct_initializers import tensor_bytes
    from .probe import read_allocator_observation

    geometry, observed = request["geometry"], request["descriptor"]
    options = original_native_options(Path(request["checkpoint"]["path"]).parent, geometry=geometry,
        source_descriptor=observed, source_weight_map=mapping.to_dict())
    tokens, width = geometry["S"], descriptor.rope.rotary_dimension
    fields = ("hidden_size", "head_dimension", "layer_count", "attention_heads", "kv_heads", "rope")
    actual = descriptor.to_dict()
    if (options != request["options"] or not affine_gated_topology(descriptor)
            or not affine_gated_sequence_matches((tokens,), batch_size=geometry["B"],
                                                 policy=OWNER_POLICY_DEFAULTS[POLICY_ENV]) or
            any(json.loads(json.dumps(actual[field])) != observed[field] for field in fields)):
        raise ValueError("Frozen affine rotary differs from the loaded model's compiler scope")
    original = _rotary_owner(model, mapping.decoder_path)
    rotary = type(original)(model.config, device=torch.device("cpu")).to(dtype=torch.bfloat16)
    if _producer_identity(rotary) != request["producer"]:
        raise ValueError("Frozen affine rotary constructor differs from the actual model")
    physical = math.lcm((descriptor.head_dimension + 31) // 32 * 32, width)
    reserve = rotary_materialization_reserve(head_dimension=physical,
        hidden_features=descriptor.hidden_size, sequence_buckets=(tokens,))
    lane = invocation["lane"]
    memory = read_allocator_observation(invocation["allocator"])
    if (memory["device_identity"][0] != lane["bdf"]
            or reserve > memory["bank_count"] * memory["largest_free_block_bytes"] - (1 << 30)):
        raise ValueError("Frozen affine rotary exceeds the guarded capacity of its actual lane")
    if not uses_outer_options_for_affine_frozen_position(observed):
        # The original padded affine producer inherits the SDK's CPU-fold default.
        options.pop("enable_const_eval_on_cpu", None)
    torch_xla.set_custom_compile_options(options)
    hidden = torch.zeros((1, tokens, descriptor.hidden_size), dtype=torch.bfloat16)
    tables = compile_affine_gated_rotary_tables(rotary, hidden, descriptor=descriptor,
        device=torch_xla.device())
    if (len(tables) != 2 or any(table.dtype != torch.bfloat16 or table.shape != (1, tokens, physical)
            or not bool(table.isfinite().all()) for table in tables)
            or _producer_identity(rotary) != request["producer"]):
        raise ValueError("Original affine rotary compiler changed the frozen table ABI or producer")
    verify_rotary_lane(sdk, lane)
    artifacts = {}
    for role, value in zip(("cosine", "sine"), tables, strict=True):
        output = path.parent / (role + ".bin")
        with output.open("xb") as stream:
            stream.write(tensor_bytes(value[..., :width].contiguous()))
        artifacts[role] = pin(output)
    provenance = dict(contract="affine_gated_partial_rope", compiler_options=options,
        frozen_table_hashes={str(tokens): {role: artifact["sha256"] for role, artifact in artifacts.items()}})
    write_json(path.parent / "RESULT.json", dict(request=authority, tables=artifacts,
        provenance=provenance, producer=_producer_identity(rotary), guarded_reserve_bytes=reserve,
        source_optimizer_updates=0), overwrite=False)


def verify_rotary_lane(sdk, lane):
    from .worker import loaded_file_paths

    plugin = (sdk.runtime_root / "pjrt_plugin_tt.so").resolve(strict=True)
    devices = set()
    for fd in Path("/proc/self/fd").iterdir():
        try:
            value = os.readlink(fd)
        except FileNotFoundError:
            continue
        if value.startswith("/dev/tenstorrent/"):
            devices.add(value)
    if str(plugin) not in loaded_file_paths() or devices != {lane["device"]}:
        raise ValueError("Frozen rotary executed outside its verified runtime lane")


if __name__ == "__main__":
    _materialize(Path(sys.argv[1]))
