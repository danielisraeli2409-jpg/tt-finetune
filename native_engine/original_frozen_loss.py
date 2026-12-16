"""Select the original completed frozen-head lifetime owners."""

from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
import json
from pathlib import Path

from .optimization import pin


_OWNER_HASHES = {
    "frozen_completed_cache_lifetime12309":
        "f3e6960ee998271d987b74566b8e98958069e27fcae549a0db05a590dfad0a06",
    "frozen_existing_lifetime_nll12342":
        "d37298f3754c72981a6246ea1224f0c905d2c9a6bc189b5e34ba4447404e119d",
}


def owner_sources(*, symbolic=False):
    if symbolic:
        from .numerical_owners import frozen_completed_cache_lifetime, frozen_saved_head_nll

        return [pin(owner.__file__) for owner in (frozen_completed_cache_lifetime, frozen_saved_head_nll)]

    sources = []
    for name, expected in _OWNER_HASHES.items():
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"Original frozen loss owner is unavailable: {name}")
        source = pin(spec.origin)
        if source["sha256"] != expected:
            raise RuntimeError(f"Original frozen loss owner changed: {name}")
        sources.append(source)
    return sources


def loss_pressure(config, geometry, *, source_norm_kind=None, source_descriptor=None):
    if (geometry is None or geometry["B"] <= 1 or geometry["S"] % 32
            or getattr(config, "gradient_accumulation_steps", 1) != 1):
        return None
    if source_norm_kind is not None:
        from tt_finetune.runtime.dense_compiled_frozen_profile import FROZEN_AFFINE_NORM_KIND

        if source_norm_kind != FROZEN_AFFINE_NORM_KIND:
            return None
    checkpoint = Path(config.model_name) / "config.json"
    if not checkpoint.is_file():
        return None
    vocabulary = json.loads(checkpoint.read_text()).get("vocab_size")
    if type(vocabulary) is not int or vocabulary <= 0 or vocabulary % 32:
        return None

    from tt_finetune.runtime.memory_planner import P150A_ALLOCATABLE_DRAM_BYTES
    from tt_finetune.runtime.physical_memory_policy import planning_capacity_bytes
    from tt_finetune.runtime.public_logits_loss_memory import PublicLogitsLossWorkspace

    workspace = PublicLogitsLossWorkspace(geometry["B"], geometry["S"], vocabulary)
    ordinary = workspace.persistent_bytes + 7 * workspace.plane_bytes
    capacity = planning_capacity_bytes(P150A_ALLOCATABLE_DRAM_BYTES)
    pressure = dict(ordinary_loss_reservation_bytes=ordinary, planning_capacity_bytes=capacity)
    if ordinary > capacity:
        return pressure

    # Original wide frozen execution also limits the compiler's shifted
    # constant footprint. Loss fitting on its own does not establish that
    # the ordinary compiler can place the complete affine training graph.
    descriptor = source_descriptor or {}
    if (descriptor.get("norm_kind") != "layer_norm"
            or descriptor.get("block_norm_placement") != "sequential_pre_norm"
            or descriptor.get("qkv_projection_layout") != "fused_linear"
            or descriptor.get("attention_kind") != "mha"
            or descriptor.get("mlp_kind") != "ordinary"
            or descriptor.get("attention_qk_norm") is not None
            or descriptor.get("dtype") != "bfloat16"
            or set(descriptor.get("lora_roles", ())) != {"qkv", "o", "mlp_up", "mlp_down"}
            or config.adapter_type != "lora" or config.lora_modules_to_save):
        return None
    from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

    streamed = streamed_compile_policy(physical_sequences=(geometry["S"],),
        batch_size=geometry["B"], vocabulary_size=vocabulary)
    if streamed["options"].get("enable_const_eval_on_cpu") is not False:
        return None
    return dict(pressure, original_wide_frozen_compiler_options=dict(
        streamed["options"], enable_const_eval=False, enable_trace=False,
        **{"experimental-enable-dram-space-saving-optimization": True}))


@contextmanager
def original_frozen_loss_scope(config, geometry, *, source_norm_kind=None, source_descriptor=None,
                               symbolic=False):
    pressure = loss_pressure(config, geometry, source_norm_kind=source_norm_kind,
                             source_descriptor=source_descriptor)
    # A compiler-wide shifted constant and an oversized device workspace
    # are independent reasons for considering the compact loss. In the
    # former case only an actual FP32 head election can select that owner.
    if pressure is None:
        yield None
        return
    optional = pressure["ordinary_loss_reservation_bytes"] <= pressure["planning_capacity_bytes"]
    if optional and (not symbolic or "original_wide_frozen_compiler_options" not in pressure):
        yield None
        return

    sources = owner_sources(symbolic=symbolic)
    if symbolic:
        from .numerical_owners.frozen_completed_cache_lifetime import completed_frozen_cache_lifetime
        from .numerical_owners.frozen_saved_head_nll import saved_frozen_head_nll
    else:
        from frozen_completed_cache_lifetime12309 import completed_frozen_cache_lifetime
        from frozen_existing_lifetime_nll12342 import saved_frozen_head_nll

    # The original contexts bind only the existing compact frozen affine
    # executor. Its saved-head, pending generation and cache guards select
    # the actual owner. Other numerical paths keep their existing owners.
    lifetime = nullcontext() if optional else completed_frozen_cache_lifetime()
    binding = saved_frozen_head_nll(elect=True) if optional else saved_frozen_head_nll()
    with lifetime, binding as owner:
        result = dict(pressure, sources=sources, actual_frozen_owner_selected=False)
        yield result
        if optional:
            result["compiler_head_callers"] = owner["selection"].get("callers")
        memory = owner["selection"].get("memory")
        if memory is not None:
            result.update(actual_frozen_owner_selected=True, contract=owner["contract"],
                          selected_reservation_bytes=memory["estimated_device_bytes"])
