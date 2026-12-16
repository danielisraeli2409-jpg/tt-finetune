"""Frame-bound native SDPA for deterministic pre-norm decoder layers.

The loaded module owns the projection, position, norm, residual and MLP expressions.
Only the observed SDPA is replaced by the paired TT primal and adjoint. The ordinary
dense chain owns layer boundaries, current LoRA pages, gradient packing and AdamW.
"""
from dataclasses import replace
from types import SimpleNamespace

import torch

from .dense_masked_module_sdpa import MaskedModuleGeometry, explicit_frame_semantics
from .dense_windowed_module_sdpa import _WindowedModulePort, verify_window_frame


def plan_frame_layers(model, config, physical):
    from ..architecture import grouped_lora_target_geometry
    from ..integration.architecture_runtime import ArchitectureInstallReport
    from ..integration.dense_public import DENSE_STREAMED_IMPLEMENTATION
    from .dense_executor import validate_dense_plan
    from .dense_state import collect_dense_state, bind_dense_trainable_plan
    from .execution_planner import LoRATargetGeometry, PrimitiveSelection, plan_execution
    from .execution_runtime import public_resident_admission
    from .physical_geometry import SequenceGeometry

    canonical = collect_dense_state(model)
    d = canonical.architecture
    geometry = SequenceGeometry.from_training_config(config)
    spec = explicit_frame_semantics(model.config, d)
    if (not spec or spec != physical["explicit_mask"] or model.config._attn_implementation != "sdpa"
            or physical["batch_size"] != config.batch_size or config.adapter_type != 'lora'
            or canonical.global_projections or not d.final_norm
            or any(p.logical_rank != config.lora_r or p.lora_dropout_source_module is not None
                   for p in canonical.projections)):
        raise ValueError("Loaded deterministic SDPA stack differs from its physical candidate")
    if spec == "boolean_causal":
        from .dense_batch_geometry import mixed_parallel_topology
        if not mixed_parallel_topology(canonical):
            raise ValueError("Partial rotary frame requires the observed shared-norm parallel block")
    selected = tuple(p.path for p in canonical.projections)
    targets = grouped_lora_target_geometry(canonical.mapping, selected_paths=selected)
    plan = plan_execution(d, rank=config.lora_r, batch_size=config.batch_size, sequence_length=config.max_length,
        lora_targets=tuple(LoRATargetGeometry(*t) for t in targets),
        sequence_padding_multiple=geometry.pad_to_multiple_of)
    plan = bind_dense_trainable_plan(canonical, plan)
    plan.require_admitted()
    validate_dense_plan(canonical, plan)
    stack = PrimitiveSelection("transformer_stack", DENSE_STREAMED_IMPLEMENTATION,
        "public_qualification_pending", None, "Native layer checkpoints with explicit SDPA frames")
    attention = PrimitiveSelection("attention", "original_tt_explicit_mask_sdpa",
        "component_qualified_public_pending", None, spec)
    plan = replace(plan, selected_stack_backend="resident_exact", safe_fallback=False,
        selections=tuple({"attention": attention, "transformer_stack": stack}.get(i.primitive, i)
                         for i in plan.selections), admission_reason=stack.reason)
    admission = public_resident_admission(config, plan)
    if not admission.admitted:
        raise ValueError(admission.reason)
    # Frame admission returns before the normal architecture installer.
    # Both passes call the loaded decoder, so apply its selected norm here.
    from ..integration.stable_layer_norm import _install_planned_normalization
    _install_planned_normalization(model, plan)
    model._tt_native_frame_layers = dict(physical)
    return ArchitectureInstallReport(d, canonical.mapping, plan, selected, (), None, None, "resident_exact", None), admission


def frame_inputs(model, state, keys, spec):
    """Observe the actual model-produced mask and positional data, independent of token values."""
    from .dense_frozen_block_inputs import observe_dense_frozen_block_inputs
    additive = spec == "additive_per_head"
    args = ("attention_mask", "alibi" if additive else "position_embeddings")
    b, s = keys.shape
    plan = observe_dense_frozen_block_inputs(model, state, tokens=s, batch_size=b,
        attention_mask=keys, observed_arguments=args)
    if len({bindings for _, bindings in plan.bindings}) != 1:
        raise ValueError("A heterogeneous mask/position stack requires per-layer frame generations")
    values = {name: plan.argument(0, name, attention_mask=keys) for name in args}
    mask = values["attention_mask"]
    d = state.architecture
    if additive:
        if (mask.dtype != torch.bfloat16 or tuple(mask.shape) != (b, d.attention_heads, s, s)
                or not torch.isfinite(mask).all() or values["alibi"] is None):
            raise ValueError("Expected the full finite BF16 head-specific bias and original ALiBi argument")
    else:
        verify_window_frame(mask, keys, window=d.attention_window or s)
        if any(t.dtype != torch.bfloat16 or t.shape != (1, s, d.rope.rotary_dimension)
               for t in values["position_embeddings"]):
            raise ValueError("The explicit frame requires both observed BF16 split position tensors")
    return plan, values


class FrameOwner:
    def __init__(self, model, packed, device):
        from .dense_projection import DenseDestinations
        self.model, self.packed, self.device = model, packed, device
        self.selection = model._tt_native_frame_layers
        self.spec = self.selection["explicit_mask"]
        shape, d = packed.shape, packed.canonical.architecture
        if (device.type != "xla" or self.selection["physical_sequences"] != [shape.sequence_length]
                or shape.batch_size != self.selection["batch_size"]):
            raise ValueError("Frame owner lost its native batch or physical sequence")
        # The original caller explicitly repeats compact KV before invoking SDPA.
        # Retain both that operation and its actual backward reduction in the module.
        self.geometry = MaskedModuleGeometry(shape.batch_size, d.attention_heads, d.attention_heads,
            shape.sequence_length, d.head_dimension, d.attention_heads if self.spec == "additive_per_head" else 1, "mha")
        self.scale = (None if self.spec == "additive_per_head" else
                      model.config.attention_multiplier if self.spec == "boolean_scaled" else d.head_dimension ** -0.5)
        self.destinations = DenseDestinations(device, namespace=1)
        self.inputs = None
        self.history = []
        self.layers = ()

    def bind_layers(self, boundary):
        if self.layers:
            raise RuntimeError("Frame layers cannot be bound to a second chain")
        self.boundary = boundary
        self.layers = tuple(FrameLayer(self, mapping) for mapping in self.packed.canonical.mapping.layers)
        names = [k for layer in self.layers for k in layer.names]
        if len(set(names)) != len(names) or set(names) != set(self.packed.canonical.parameter_order):
            raise ValueError("Layer LoRA bindings do not own the complete optimizer roster exactly once")
        return self.layers

    def prepare(self, mask):
        if self.inputs is not None or any(layer.pending is not None for layer in self.layers):
            raise RuntimeError("Cannot change a physical mask during its forward/backward generation")
        if tuple(mask.shape) != (self.geometry.batch, self.geometry.tokens):
            raise ValueError("The actual input frame is outside the admitted bucket")
        plan, values = frame_inputs(self.model, self.packed.canonical, mask, self.spec)
        def stage(x):
            if isinstance(x, tuple):
                return tuple(stage(item) for item in x)
            return x.to(self.device, copy=True)
        self.inputs = {k: stage(v) for k,v in values.items()}
        self.versions = tuple((x, x._version) for v in self.inputs.values()
                              for x in (v if isinstance(v, tuple) else (v,)))
        self.history.append((plan.frame_mask_sha256, tuple(h for h,_ in plan.tables)))

    def current(self):
        if self.inputs is None or any(x._version != v for x,v in self.versions):
            raise RuntimeError("Stale or mutated SDPA frame")
        return self.inputs


class FrameLayer:
    """Use the original frozen decoder and current trainables for one local device VJP."""
    def __init__(self, frames, mapping):
        self.frames, self.index = frames, mapping.index
        self.module = frames.model.get_submodule(mapping.path)
        self.names = {}
        self.frozen = {}
        for name, value in self.module.named_parameters():
            if value.requires_grad:
                self.names[mapping.path+"."+name] = name
            else:
                self.frozen[name] = value.detach().to(frames.device)
        for name, value in self.module.named_buffers():
            self.frozen[name] = value.detach().to(frames.device)
        self.pending = self.params = None

    def refresh(self, logical):
        if self.pending is not None:
            raise RuntimeError("Unconsumed decoder checkpoint")
        self.params = tuple(logical[k] for k in self.names)

    def rebind(self, boundary, values=()):
        if not values:
            self.params = boundary(self.params)
            return ()
        result = boundary(values)
        if self.pending is None and self.index == 0:
            self.frames.inputs = self.frames.versions = None
        return result

    def _call(self, hidden, parameters):
        frames = self.frames
        inputs = frames.current()
        geo = frames.geometry
        mode = _WindowedModulePort(mask=inputs["attention_mask"], geometry=geo, scale=frames.scale,
            destinations=frames.destinations, prefix="frame.attention")
        state = dict(self.frozen)
        state.update(zip(self.names.values(), parameters, strict=True))
        with mode:
            value = torch.func.functional_call(self.module, state,
                (hidden.reshape(geo.batch, geo.tokens, -1),), dict(inputs, use_cache=False), strict=True)
        if not mode.called:
            raise RuntimeError("The original block did not consume the observed SDPA frame")
        if isinstance(value, tuple):
            value = value[0]
        if value.dtype != hidden.dtype or value.device != hidden.device:
            raise RuntimeError("Unexpected promotion or HOST output in native decoder")
        return value.reshape_as(hidden)

    def forward(self, hidden, *, save_backward):
        if not save_backward or self.pending is not None or self.params is None:
            raise RuntimeError("Expected one training invocation for the current decoder generation")
        self.pending = (hidden, self.frames.current())
        return self._call(hidden, self.params)

    @torch.enable_grad()
    def backward(self, gradient):
        hidden, inputs = self.pending
        if inputs is not self.frames.current():
            raise RuntimeError("Frame changed during local rematerialization")
        operands = tuple(x.detach().requires_grad_(True) for x in (hidden, *self.params))
        result = self._call(operands[0], operands[1:])
        derivatives = torch.autograd.grad(result, operands, gradient)
        self.pending = self.params = None
        return derivatives[0], dict(zip(self.names, derivatives[1:], strict=True))


def build_frame_executor(model, canonical, *, plan, device, decoder_path, buckets, initial, cache_root,
                         runtime_source_hash):
    from .dense_buckets import BucketedDenseTrainingEngine
    from .dense_causal_edges import dense_bucketed_causal_host_edges
    from .dense_executor import validate_dense_plan, dense_input_semantics_provenance
    from .dense_packed_state import pack_dense_adapters
    from .dense_promoted_executor import _state_packing_audit
    from .dense_scalar_causal_edges import observe_dense_head_output
    from .dense_sequential_rms_state import bind_sequential_rms_state
    from .descriptor_cache import resolve_descriptor_bundle
    from .execution_planner import ResidentQualification
    from .execution_runtime import ResidentCausalLMExecutor, _bundle_sha256
    from .packed_update_memory import dense_packed_update_workspace

    if tuple(buckets) != (initial,) or decoder_path != canonical.mapping.decoder_path:
        raise ValueError("The original frame binding needs one physical bucket and the mapped decoder")
    d = canonical.architecture
    output = None
    if d.norm_kind == "rms_norm":
        canonical, _ = bind_sequential_rms_state(model, canonical)
        output = observe_dense_head_output(model, canonical)
    validate_dense_plan(canonical, plan)
    host = dense_bucketed_causal_host_edges(canonical, model, sequence_buckets=buckets,
        initial_sequence=initial, batch_size=plan.batch_size, output_contract=output)
    packed = pack_dense_adapters(canonical, sequence_length=initial, batch_size=plan.batch_size)
    from .streamed_memory import verify_dense_gradient_window
    verify_dense_gradient_window(model, packed)
    params = dict(model.named_parameters())
    logical = packed.logical_state()
    if set(logical) != set(canonical.parameter_order) or not all(torch.equal(
            value.contiguous().view(torch.uint8), params[name].detach().contiguous().view(torch.uint8))
            for name, value in logical.items()):
        raise RuntimeError("Adapter pack changed the actual parameter words")
    frames = FrameOwner(model, packed, device)
    update = dense_packed_update_workspace(packed)
    reservation = update.provenance()
    workspace = frames.geometry.visible_workspace(bank_count=reservation["interleaved_DRAM_banks"],
        alignment_bytes=reservation["interleaved_DRAM_alignment_bytes"])
    # The chain keeps one input per layer. One frame and one set of attention
    # destinations survive local VJPs. Never count those buffers once per layer.
    visible = sum(n for k,n in workspace.items() if k.endswith("_bytes") and type(n) is int)
    total = plan.estimated_device_bytes + visible + reservation["known_owner_reserve_bytes"]
    total += getattr(model, "_tt_native_dense_gradient_window", {}).get("reserve_bytes", 0)
    if total > frames.selection["guarded_dram_bytes"]:
        raise ValueError(f"Frame/optimizer resource estimate {total} exceeds the admitted DRAM budget")
    geometry = SimpleNamespace(admitted=True, optimizer_state_rows=packed.trainable_pages.shape[0],
        optimizer_gradient_prefix_pages=packed.gradient_plan.scratch_pages,
        optimizer_gradient_pages=packed.gradient_plan.gradient_pages)
    descriptor = resolve_descriptor_bundle(cache_root, geometry, generate=True)
    sequence_geometry = plan.sequence_geometry
    model._tt_layer_frame_owner = frames
    try:
        engine = BucketedDenseTrainingEngine(packed, model=model, descriptor_bundle=descriptor,
            device=device, sequence_buckets=buckets, max_seq_length=sequence_geometry.physical_sequence_length)
    finally:
        del model._tt_layer_frame_owner
    engine.attention_frames = frames
    edges = host.to(device)
    if sequence_geometry.padding:
        engine.logical_sequence_ceiling = sequence_geometry.logical_sequence_length
        engine.sequence_padding_multiple = sequence_geometry.pad_to_multiple_of
    qualification = ResidentQualification(semantic_fingerprint=d.semantic_fingerprint,
        rank=plan.rank, batch_size=plan.batch_size, sequence_length=plan.sequence_length,
        target_signature=tuple(sorted((target.role, target.instances) for target in plan.lora_targets)),
        contract="dense_native_public_qualification_pending", source_bundle=__name__,
        descriptor_bundle=str(descriptor), physical_sequence_length=initial)
    audit = dict(contract="logical_peft_to_dense_pages_byte_exact", all_exact=True, exact_tensors=len(logical),
        total_tensors=len(logical), dense_adapter_abi=packed.abi_version, **_state_packing_audit(packed),
        **(dict(logical_physical_sequence=sequence_geometry.to_dict()) if sequence_geometry.padding else {}),
        dense_projection_scales=[(p.path, p.lora_scale) for p in canonical.projections],
        global_norm_parameter_order=list(packed.norm_parameter_order),
        global_norm_scalar_order=list(packed.global_norm_scalar_order()),
        dense_numerical_contract=dict(contract="native_explicit_frame_sdpa_v1", semantics=frames.spec,
            score_scale=frames.scale, window=d.attention_window, geometry=vars(frames.geometry)),
        dense_attention_geometry=dict(backward_owner="native_explicit_mask_physical_heads",
            logical_head_dimension=d.head_dimension, physical_head_dimension=d.head_dimension,
            query_heads=d.attention_heads, kv_heads=d.kv_heads, visible_workspace=workspace,
            estimated_with_packed_update_bytes=total, physical_peak_measured=False),
        dense_packed_update_workspace=update.bind_owner(engine.update_engine),
        dense_input_semantics=dense_input_semantics_provenance(host))
    return ResidentCausalLMExecutor(plan=plan, qualification=qualification, packed=packed, edges=edges,
        engine=engine, model=model, packing_audit=audit, source_bundle_sha256=runtime_source_hash,
        descriptor_bundle_sha256=_bundle_sha256(descriptor), runtime_source_hash=runtime_source_hash)
