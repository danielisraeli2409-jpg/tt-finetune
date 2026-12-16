"""Explicit experimental admission for the existing streamed training engine."""
from dataclasses import replace
import os

from tt_finetune.architecture import describe_model,grouped_lora_target_geometry
from tt_finetune.runtime.execution_planner import LoRATargetGeometry,PrimitiveSelection,plan_execution
from tt_finetune.runtime.execution_runtime import public_resident_admission,PublicResidentAdmission
from .architecture_runtime import ArchitectureInstallReport


STREAMED_IMPLEMENTATION = "streamed_native_experimental"


def plan_streamed_public_candidate(model,config,*,declines=None):
    """Return a candidate report/admission, or leave the existing path intact.

    No checkpoint identity is inspected. Default/auto admission is unchanged;
    this is the existing explicitly requested native_experimental backend.
    """
    def decline(reason):
        if declines is not None:
            declines.append(("streamed", reason))
        return None

    if getattr(config,"lora_backend","auto") != "native_experimental":
        return decline("the request did not select native_experimental")
    if getattr(config,"adapter_type","lora") != "lora":
        return decline("the packed streamed stack requires LoRA")
    from tt_finetune.runtime.training_dropout import config_has_training_dropout
    if config_has_training_dropout(model.config):
        return decline("configured training dropout requires a different numerical owner")
    descriptor,mapping = describe_model(model,dtype="bfloat16")
    # The explicit Original-TT replay here owns RMS semantics. LayerNorm
    # belongs to the existing dense semantic selector, never this RMS owner.
    if os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto')=='original_tt' and descriptor.norm_kind!='rms_norm':
        return decline(f"original TT packed replay requires RMSNorm, observed {descriptor.norm_kind}")
    if (descriptor.moe is not None or descriptor.layer_geometries or descriptor.qkv_projection_layout != "separate"
        or descriptor.norm_kind not in ("rms_norm","layer_norm") or descriptor.block_norm_placement != "sequential_pre_norm"
        or descriptor.mlp_kind != "swiglu" or descriptor.mlp_activation != "silu"
        or descriptor.gate_up_layout != "separate" or not descriptor.final_norm
        or not descriptor.causal or not descriptor.decoder_only
        or descriptor.attention_window is not None or descriptor.local_attention_layers
        or descriptor.embedding_scale != 1.0 or descriptor.embedding_dimension != descriptor.hidden_size
        or not descriptor.rope.uses_rope or not 0 < descriptor.rope.rotary_dimension <= descriptor.head_dimension
        or descriptor.rope.rotary_dimension % 2
        or descriptor.biases.output or descriptor.biases.mlp_input or descriptor.biases.mlp_output
        or len({descriptor.biases.query,descriptor.biases.key,descriptor.biases.value}) != 1
        or descriptor.attention_qk_norm not in (None,"rms_norm")
        or any(v % 32 for v in (descriptor.hidden_size,descriptor.intermediate_size,descriptor.head_dimension))
        or isinstance(config.lora_r,bool) or int(config.lora_r) <= 0 or int(config.batch_size) <= 0
        or (int(config.batch_size) != 1
            and os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto') != 'original_tt')):
        return decline(f"loaded stack is outside homogeneous streamed admission: "
                       f"{descriptor.block_norm_placement}, {descriptor.norm_kind}, "
                       f"{descriptor.qkv_projection_layout} QKV, {descriptor.gate_up_layout} gate/up, "
                       f"{descriptor.mlp_kind}/{descriptor.mlp_activation}, "
                       f"head width {descriptor.head_dimension}, B{config.batch_size}")
    if descriptor.rope.rotary_dimension != descriptor.head_dimension:
        from tt_finetune.runtime.dense_position import observes_split_half_pairing
        if any(not observes_split_half_pairing(model.get_submodule(layer.attention_path),
                   rotary_dimension=descriptor.rope.rotary_dimension) for layer in mapping.layers):
            return decline("partial rotary pairing is unproved on one or more actual attention callers")
    # A helper existing in forward globals does not establish that every
    # actual layer consumes it. Observe NoPE versus split-half RoPE before
    # selecting the public candidate; unknown positional consumers fail closed.
    from tt_finetune.runtime.streamed_position_observation import observe_streamed_model_positions
    try:
        observe_streamed_model_positions(model,mapping,head_dimension=descriptor.head_dimension,
            rotary_dimension=descriptor.rope.rotary_dimension)
    except (ValueError, KeyError, TypeError, NotImplementedError) as error:
        return decline(f"loaded positional consumer rejected: {type(error).__name__}: {error}")
    selected = tuple(item.path for item in mapping.lora_targets
                     if hasattr(model.get_submodule(item.path),"lora_A"))
    # Match the actual active adapter, not just the requested planner rank.
    # Logical rank is positive; physical padding and actual geometry/resources
    # determine admission. Each candidate still requires public qualification.
    from tt_finetune.runtime.packed_state import _active_adapter
    for path in selected:
        projection = model.get_submodule(path)
        try:
            adapter = _active_adapter(projection)
            # The packed projection ABI only binds A and B. A DoRA vector
            # must reach the dense expression owner before stack selection.
            if bool(getattr(projection, "use_dora", {}).get(adapter, False)):
                return decline(f"active adapter at {path} requires a DoRA magnitude vector")
            if (projection.lora_A[adapter].weight.shape[0] != int(config.lora_r)
                or projection.lora_B[adapter].weight.shape[1] != int(config.lora_r)):
                return decline(f"active adapter at {path} does not match the requested rank")
        except (AttributeError, KeyError, ValueError, TypeError) as error:
            return decline(f"active adapter at {path} rejected: {type(error).__name__}: {error}")
    geometry = grouped_lora_target_geometry(mapping,selected_paths=selected)
    active_counts={role:instances for role,_,_,instances in geometry}
    if (not active_counts or not set(active_counts)<={"q","k","v","o","gate","up","down"}
            or any(not 1<=count<=descriptor.layer_count for count in active_counts.values())):
        return decline(f"loaded active projection roles do not match packed ownership: {active_counts}")
    requested_layers=getattr(config,'lora_layers_to_transform',None)
    if requested_layers not in (None,()):
        observed_layers={layer.index for layer in mapping.layers
                         if any(p.path in selected for p in layer.projections)}
        if (any(type(i)is not int or not 0<=i<descriptor.layer_count for i in requested_layers)
                or len(set(requested_layers))!=len(requested_layers)or set(requested_layers)!=observed_layers):
            return decline("the loaded adapter layer roster differs from the requested layer targets")
    from tt_finetune.runtime.physical_geometry import SequenceGeometry

    plan = plan_execution(descriptor,rank=int(config.lora_r),batch_size=int(config.batch_size),
        sequence_length=int(config.max_length),lora_targets=tuple(LoRATargetGeometry(*g) for g in geometry),
        sequence_padding_multiple=SequenceGeometry.from_training_config(config).pad_to_multiple_of)
    plan.require_admitted()
    selection = PrimitiveSelection("transformer_stack",STREAMED_IMPLEMENTATION,
        "public_qualification_pending",None,
        "explicit native candidate; bounded streamed attention with canonical packed optimizer state")
    plan = replace(plan,selected_stack_backend="resident_exact",safe_fallback=False,
        selections=tuple(selection if s.primitive == "transformer_stack" else s for s in plan.selections),
        admission_reason=selection.reason)
    admission = public_resident_admission(config,plan,observed_layer_targets=True)
    if not admission.admitted:
        return decline(admission.reason)
    admission = PublicResidentAdmission(True,"resident_exact",selection.reason)
    report = ArchitectureInstallReport(descriptor,mapping,plan,selected,(),None,None,
                                       "resident_exact",None)
    return report,admission
