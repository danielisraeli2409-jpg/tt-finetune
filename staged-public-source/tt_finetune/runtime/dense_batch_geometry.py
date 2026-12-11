"""True-batch admission for represented owners, never checkpoint dispatch."""


def compiled_branch_batch_candidate(canonical, batch_size):
    """Typed flat-QK RMS branch MHA; attention policy is checked separately.

    Admission describes construction only. It does not establish exactness,
    physical capacity, dropout, GQA, or the distinct safe-streamed contract.
    """
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    from .dense_rms_norm_caller import DenseRMSNormCaller
    d = canonical.architecture
    if (d.block_norm_placement != 'branch_post_norm' or d.norm_kind != 'rms_norm'
            or d.attention_qk_norm != 'rms_norm' or d.mlp_kind != 'swiglu'
            or d.mlp_activation != 'silu' or d.gate_up_layout != 'separate'
            or d.head_dimension != 128 or d.attention_heads != d.kv_heads
            or not d.rope.uses_rope or d.rope.rotary_dimension != d.head_dimension
            or d.moe is not None or d.local_attention_layers or d.attention_window is not None
            or canonical.global_projections or canonical.lm_head_bias is not None or not canonical.layers):
        return False
    norms = [canonical.final_norm]
    for layer in canonical.layers:
        if {p.role for p in layer.projections} != {'q','k','v','o','gate','up','down'}:
            return False
        norms.extend((layer.input_norm, layer.post_norm, layer.query_norm, layer.key_norm))
    return all(norm is not None and isinstance(norm.native_caller, DenseRMSNormCaller) for norm in norms)


def compiled_dense_batch_candidate(canonical, batch_size, *, allow_frozen_candidate=True,
                                   allow_phased_candidate=True):
    # Packing needs structural geometry. Public execution must additionally
    # establish the frozen-score callable before choosing this new branch.
    return (compiled_module_qk_batch_candidate(canonical, batch_size)
        or compiled_affine_batch_candidate(canonical, batch_size)
        or compiled_stochastic_prenorm_batch_candidate(canonical, batch_size)
        or allow_phased_candidate and compiled_phased_sequential_batch_candidate(canonical, batch_size)
        or compiled_branch_batch_candidate(canonical, batch_size)
        or compiled_nonaffine_pre_norm_batch_candidate(canonical, batch_size)
        or compiled_affine_gated_batch_candidate(canonical, batch_size)
        or compiled_scaled_rms_batch_candidate(canonical, batch_size)
        or compiled_unscaled_rms_batch_candidate(canonical, batch_size)
        or compiled_raw_affine_gqa_batch_candidate(canonical, batch_size)
        or compiled_four_norm_batch_candidate(canonical, batch_size)
        or compiled_centered_batch_candidate(canonical, batch_size)
        or compiled_ordinal_mqa_batch_candidate(canonical, batch_size)
        or compiled_ordinal_mha_batch_candidate(canonical, batch_size)
        or compiled_parallel_affine_batch_candidate(canonical, batch_size)
        or compiled_shared_affine_batch_candidate(canonical, batch_size)
        or compiled_mixed_parallel_batch_candidate(canonical, batch_size)
        or allow_frozen_candidate is True and compiled_frozen_batch_candidate(canonical, batch_size))


def mixed_parallel_geometry(d):
    """Filter declared geometry before inspecting the actual decoder topology."""
    return (d.norm_kind == 'layer_norm'
            and d.mlp_kind == 'ordinary' and d.attention_qk_norm is None and d.moe is None
            and not d.local_attention_layers and d.attention_window is None
            and d.attention_heads == d.kv_heads and d.rope.uses_rope and d.rope.rotary_dimension == 32
            and d.head_dimension > 32)


def mixed_parallel_architecture(d):
    return mixed_parallel_geometry(d) and d.block_norm_placement == 'parallel_pre_norm'


def mixed_parallel_topology(canonical):
    """Describe the original shared-norm, partial-rotary mixed block."""
    return (mixed_parallel_architecture(canonical.architecture)
            and not canonical.global_projections and canonical.final_norm is not None
            and bool(canonical.layers) and all(layer.post_norm is None
                and {p.role for p in layer.projections} == {'q', 'k', 'v', 'o', 'mlp_up', 'mlp_down'}
                and all(p.source_storage_layout == 'out_in' and p.bias is not None for p in layer.projections)
                for layer in canonical.layers))


def compiled_mixed_parallel_batch_candidate(canonical, batch_size):
    """Allow packing only for the observed mixed-parallel workload shape."""
    return type(batch_size) is int and batch_size > 1 and mixed_parallel_topology(canonical)


def compiled_stochastic_prenorm_batch_candidate(canonical, batch_size):
    """Packing geometry for the original stochastic direct-affine owner."""
    if type(batch_size) is not int or batch_size <= 1:
        return False
    d = canonical.architecture
    return (d.block_norm_placement == 'sequential_pre_norm' and d.norm_kind == 'layer_norm'
            and d.mlp_kind == 'ordinary' and d.mlp_activation == 'relu'
            and d.attention_qk_norm is None and not d.rope.uses_rope and d.moe is None
            and not d.local_attention_layers and d.attention_window is None
            and d.attention_heads == d.kv_heads and d.head_dimension > 0
            and (d.head_dimension % 32 == 0 or d.head_dimension == 80)
            and not canonical.global_projections and canonical.lm_head_bias is None and bool(canonical.layers))


def projected_postnorm_batch_topology(descriptor):
    return (descriptor.causal and descriptor.block_norm_placement=='post_norm'
            and descriptor.norm_kind=='layer_norm'
            and descriptor.qkv_projection_layout=='separate' and descriptor.mlp_kind=='ordinary'
            and descriptor.mlp_activation=='relu' and descriptor.attention_qk_norm is None
            and descriptor.head_dimension>0 and descriptor.head_dimension%64==0
            and descriptor.attention_heads==descriptor.kv_heads and descriptor.attention_heads>0
            and not descriptor.rope.uses_rope and not descriptor.layer_geometries
            and descriptor.moe is None and not descriptor.local_attention_layers
            and descriptor.attention_window is None)


def projected_postnorm_batch_candidate(canonical, batch_size):
    """Structural candidate for the original projected SplitMix owner."""
    if (type(batch_size) is not int or batch_size<=1
            or not projected_postnorm_batch_topology(canonical.architecture)
            or canonical.final_norm is not None or canonical.lm_head_bias is not None
            or {p.role for p in canonical.global_projections}!={'embedding_in','embedding_out'}
            or len(canonical.global_projections)!=2 or not canonical.layers):
        return False
    for layer in canonical.layers:
        if ({p.role for p in layer.projections}!={'q','k','v','o','mlp_up','mlp_down'}
                or layer.query_norm is not None or layer.key_norm is not None
                or any(norm is None or norm.kind!='layer_norm' or norm.native_caller is not None
                    or norm.weight is None or norm.bias is None for norm in (layer.input_norm,layer.post_norm))):
            return False
    ranks={p.logical_rank for p in canonical.projections}
    return (len(ranks)==1 and all(type(rank) is int and rank>0 for rank in ranks)
            and all(p.source_storage_layout=='out_in' and p.lora_scale==1.0
                and p.lora_a is not None and p.lora_b is not None
                and all(getattr(p,name,None) is None for name in (
                    'dora_magnitude','ia3_scale','trainable_source_module','lora_dropout_source_module'))
                    for p in canonical.projections))


def compiled_phased_sequential_batch_candidate(canonical, batch_size):
    """Structural packing check. The callable observer establishes admission."""
    if type(batch_size) is not int or batch_size <= 1:
        return False
    d = canonical.architecture
    return (d.block_norm_placement == 'sequential_pre_norm' and d.norm_kind == 'layer_norm'
            and d.mlp_kind == 'ordinary' and d.mlp_activation == 'gelu'
            and d.attention_qk_norm is None and not d.rope.uses_rope and d.moe is None
            and not d.local_attention_layers and d.attention_window is None
            and d.attention_heads == d.kv_heads and d.head_dimension > 0
            and d.head_dimension % 32 == 0 and not canonical.global_projections
            and canonical.lm_head_bias is None and bool(canonical.layers))


def compiled_nonaffine_pre_norm_batch_topology(d):
    """Declaration prefilter for the original non-affine pre-norm owner."""
    return (d.block_norm_placement == 'sequential_pre_norm'
            and d.norm_kind == 'layer_norm' and d.attention_qk_norm is None
            and d.mlp_kind == 'swiglu' and d.mlp_activation == 'silu'
            and d.gate_up_layout == 'separate' and d.head_dimension == 128
            and d.rope.uses_rope and d.rope.rotary_dimension == d.head_dimension
            and d.attention_heads == d.kv_heads and d.causal
            and not d.local_attention_layers and d.attention_window is None and d.moe is None)


def compiled_nonaffine_pre_norm_batch_candidate(canonical, batch_size):
    """Check the original non-affine pre-norm family for bounded MHA replay."""
    from .dense_native_layer_norm import require_fp32_nonaffine_caller
    d = canonical.architecture
    if (type(batch_size) is not int or batch_size <= 1 or not canonical.layers
            or not compiled_nonaffine_pre_norm_batch_topology(d)
            or canonical.global_projections or canonical.lm_head_bias is not None):
        return False
    norms = [canonical.final_norm]
    for layer in canonical.layers:
        if ({p.role for p in layer.projections} != {'q', 'k', 'v', 'o', 'gate', 'up', 'down'}
                or layer.query_norm is not None or layer.key_norm is not None):
            return False
        norms.extend((layer.input_norm, layer.post_norm))
    for norm in norms:
        if (norm is None or norm.kind != 'layer_norm' or norm.weight is not None
                or norm.bias is not None):
            return False
        try:
            caller = require_fp32_nonaffine_caller(norm.native_caller)
        except NotImplementedError:
            return False
        if caller.hidden_width != d.hidden_size or caller.epsilon != norm.epsilon:
            return False
    return True


def compiled_module_qk_batch_candidate(canonical, batch_size):
    """Structural candidate only; actual mask/module and compact owners are mandatory."""
    from tt_finetune.architecture import CanonicalArchitectureDescriptor
    from .dense_module_qk_rms_layer import is_module_qk_rms_state
    return (type(batch_size) is int and batch_size > 0
        and isinstance(getattr(canonical,'architecture',None),CanonicalArchitectureDescriptor)
        and is_module_qk_rms_state(canonical)
        and all(p.logical_rank > 0 and p.lora_scale == 1. for p in canonical.projections))


def compiled_shared_affine_batch_candidate(canonical,batch_size):
    """Shared affine/fused-QKV/interleaved structural packing, not accuracy."""
    if type(batch_size) is not int or batch_size<=0:
        return False
    if batch_size==1:
        return True
    d=canonical.architecture
    if (d.block_norm_placement!='parallel_pre_norm' or d.norm_kind!='layer_norm'
            or d.mlp_kind!='ordinary' or d.mlp_activation!='gelu_new' or d.attention_qk_norm is not None
            or d.attention_heads!=d.kv_heads or d.head_dimension<=0 or d.head_dimension%2
            or not d.rope.uses_rope or d.local_attention_layers or d.attention_window is not None
            or d.moe is not None or canonical.global_projections or canonical.lm_head_bias is None
            or not canonical.layers):
        return False
    norms=[canonical.final_norm]
    for layer in canonical.layers:
        if ({p.role for p in layer.projections}!={'qkv','o','mlp_up','mlp_down'}
                or any(not compiled_parallel_scale_candidate(p.lora_scale,batch_size) or p.source_storage_layout!='out_in' for p in layer.projections)
                or layer.input_norm is None or layer.post_norm is not None
                or layer.query_norm is not None or layer.key_norm is not None):
            return False
        norms.append(layer.input_norm)
    return all(n is not None and n.kind=='layer_norm' and n.native_caller is None
        and n.weight is not None and n.bias is not None for n in norms)


def compiled_parallel_scale_candidate(scale, batch_size):
    """Preserve unity replay; explicitly opt in to batched scaled projections.

    Nonunity uses each existing native projection's scaled adjoint, never the
    unity-only combined O/down matmul. Selection is NOT reference election or
    numerical acceptance. Legacy/default and singleton scale admission stay.
    """
    import math
    import os
    return (type(batch_size) is int and batch_size > 0
        and type(scale) in (int, float) and math.isfinite(scale) and scale > 0
        and (scale == 1. or batch_size > 1
            and os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY') == 'original_tt'))



def compiled_parallel_affine_scale_candidate(scale, batch_size):
    """Ordinary parallel source policy; shared-affine keeps its old selector.

    Singleton nonunity uses the existing separate Source511 adjoints, whose
    actual 3D OriginalTT O/down scope is independently checked by14546.
    The actual O/down BF16 scalar identity controls the selected shared-dY
    context. The same owner binds that context before any generation.
    This construction predicate is not numerical or physical acceptance.
    """
    if compiled_parallel_scale_candidate(scale, batch_size):
        return True
    import math
    import os
    if (type(batch_size) is not int or batch_size != 1
            or type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
            or os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY') != 'original_tt'):
        return False
    import torch
    source_literal = float(torch.tensor(scale, dtype=torch.bfloat16, device='cpu'))
    return math.isfinite(source_literal) and source_literal > 0


def compiled_parallel_affine_batch_candidate(canonical,batch_size):
    """Structural ordinary parallel MHA; actual replay/compact policy bind later."""
    from .dense_compiled_padded_attention import compiled_parallel_head_width

    if type(batch_size) is not int or batch_size<=0:
        return False
    if batch_size==1:
        return True
    d=canonical.architecture
    if (d.block_norm_placement!='parallel_pre_norm' or d.norm_kind!='layer_norm'
            or d.mlp_kind!='ordinary' or d.mlp_activation!='gelu' or d.attention_qk_norm is not None
            or d.attention_heads!=d.kv_heads or not compiled_parallel_head_width(d.head_dimension)
            or d.local_attention_layers or d.attention_window is not None or d.moe is not None
            or canonical.global_projections or canonical.lm_head_bias is not None or not canonical.layers):
        return False
    norms=[canonical.final_norm]
    for layer in canonical.layers:
        if ({p.role for p in layer.projections}!={'qkv','o','mlp_up','mlp_down'}
                or any(not compiled_parallel_affine_scale_candidate(p.lora_scale,batch_size) for p in layer.projections)
                or layer.input_norm is None or layer.post_norm is None
                or layer.input_norm.path==layer.post_norm.path
                or layer.query_norm is not None or layer.key_norm is not None):
            return False
        norms.extend((layer.input_norm,layer.post_norm))
    return all(n is not None and n.kind=='layer_norm' and n.native_caller is None
        and n.weight is not None and n.bias is not None for n in norms)


def compiled_ordinal_mha_batch_candidate(canonical,batch_size):
    """Structural fused-QKV MHA packing; actual ordinal consumers bind later."""
    if type(batch_size) is not int or batch_size<=0:
        return False
    if batch_size==1:
        return True
    d=canonical.architecture
    return (d.norm_kind=='layer_norm' and d.block_norm_placement=='sequential_pre_norm'
        and d.mlp_kind=='ordinary' and not d.rope.uses_rope and d.attention_qk_norm is None
        and not d.local_attention_layers and d.attention_window is None and d.moe is None
        and d.attention_heads==d.kv_heads and d.head_dimension%32==0
        and not canonical.global_projections and canonical.final_norm is not None
        and canonical.lm_head_bias is None and bool(canonical.layers)
        and all({p.role for p in layer.projections}=={'qkv','o','mlp_up','mlp_down'}
            and all(p.source_storage_layout=='in_out' for p in layer.projections)
            for layer in canonical.layers))


def compiled_ordinal_mqa_batch_candidate(canonical, batch_size):
    """Structural packing only; original ordinal/profile/compact owners bind later."""
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    d = canonical.architecture
    return (d.norm_kind == 'layer_norm' and d.block_norm_placement == 'sequential_pre_norm'
        and d.mlp_kind == 'ordinary' and not d.rope.uses_rope and d.attention_qk_norm is None
        and not d.local_attention_layers and d.attention_window is None and d.moe is None
        and d.kv_heads == 1 and d.head_dimension % 32 == 0
        and not canonical.global_projections and canonical.final_norm is not None
        and canonical.lm_head_bias is None and bool(canonical.layers)
        and all({p.role for p in layer.projections} == {'q', 'kv', 'o', 'mlp_up', 'mlp_down'}
            and all(p.source_storage_layout == 'in_out' for p in layer.projections)
            for layer in canonical.layers))


def compiled_frozen_batch_candidate(canonical,batch_size):
    """Structural candidate; full frozen observations and bounded owner bind later."""
    if type(batch_size) is not int or batch_size<=0:
        return False
    if batch_size==1:
        return True
    from .dense_compiled_frozen_profile import compiled_frozen_semantics_match
    return compiled_frozen_semantics_match(canonical)


def compiled_centered_replay_topology(d):
    """Declaration prefilter for the original shared centered LayerNorm owner."""
    return (d.block_norm_placement == 'parallel_pre_norm' and d.norm_kind == 'layer_norm'
        and d.attention_qk_norm is None
        and d.moe is None and d.qkv_projection_layout=='separate'
        and d.mlp_kind=='swiglu' and d.mlp_activation=='silu' and d.gate_up_layout=='separate'
        and d.head_dimension%32==0 and d.rope.rotary_dimension==d.head_dimension
        and d.kv_heads>0 and d.attention_heads>d.kv_heads and d.attention_heads%d.kv_heads==0)


def compiled_centered_batch_candidate(canonical, batch_size):
    """Construction only; actual bucket, literal replay and packing bind later."""
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    from .dense_centered_parallel_layer import is_centered_parallel_state
    return (is_centered_parallel_state(canonical) and compiled_centered_replay_topology(canonical.architecture)
        and not canonical.global_projections and canonical.lm_head_bias is None
        and all({p.role for p in layer.projections}=={'q','k','v','o','gate','up','down'}
            and all(p.bias is None for p in layer.projections) for layer in canonical.layers))


def compiled_four_norm_geometry(d):
    """Geometry eligible for the original four-boundary RMS owner."""
    return (d.norm_kind == 'rms_norm' and d.attention_qk_norm is None and d.moe is None
            and d.qkv_projection_layout == 'separate' and d.gate_up_layout == 'separate'
            and d.mlp_kind in ('gated', 'swiglu') and d.rope.uses_rope
            and d.rope.rotary_dimension == d.head_dimension and d.head_dimension % 32 == 0
            and d.kv_heads > 0 and d.attention_heads % d.kv_heads == 0)


def compiled_four_norm_batch_candidate(canonical, batch_size):
    """Construction only; literal norm, mask and tiled-score owners bind later."""
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    d = canonical.architecture
    if (d.block_norm_placement != 'pre_post_norm' or not compiled_four_norm_geometry(d)
            or canonical.global_projections or canonical.lm_head_bias is not None):
        return False
    from .dense_four_norm_profile import norm_contexts
    try:
        return bool(norm_contexts(canonical))
    except (NotImplementedError, ValueError):
        return False


def compiled_raw_affine_gqa_batch_topology(descriptor):
    """Original declaration filter shared with symbolic preflight."""
    d = descriptor
    return (d.block_norm_placement == 'sequential_pre_norm' and d.norm_kind == 'layer_norm'
            and d.mlp_kind == 'ordinary' and d.attention_qk_norm is None
            and d.qkv_projection_layout == 'separate' and d.head_dimension == 128
            and d.kv_heads > 0 and d.attention_heads > d.kv_heads and d.attention_heads % d.kv_heads == 0
            and d.rope.uses_rope and 0 < d.rope.rotary_dimension < d.head_dimension
            and d.rope.rotary_dimension % 32 == 0 and d.moe is None
            and not d.local_attention_layers and d.attention_window is None)


def compiled_raw_affine_gqa_batch_candidate(canonical, batch_size):
    """Construction only; actual RAW profile and bounded plans must bind later."""
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    from .dense_raw_promoted_affine_norm import unit_offset_affine_caller
    if (not compiled_raw_affine_gqa_batch_topology(canonical.architecture)
            or canonical.global_projections or canonical.lm_head_bias is not None or not canonical.layers):
        return False
    norms=[canonical.final_norm]
    for layer in canonical.layers:
        if ({p.role for p in layer.projections}!={'q','k','v','o','mlp_up','mlp_down'}
                or layer.query_norm is not None or layer.key_norm is not None):
            return False
        norms.extend((layer.input_norm,layer.post_norm))
    return all(n is not None and n.kind=='layer_norm' and n.weight is not None
        and n.native_caller is not None and unit_offset_affine_caller(n.native_caller) for n in norms)


def compiled_sequential_rms_batch_topology(descriptor):
    """Cheap prefilter for the original actual-caller true-batch RMS owner."""
    return (
        descriptor.block_norm_placement == 'sequential_pre_norm'
        and descriptor.norm_kind == 'rms_norm'
        and descriptor.attention_qk_norm is None
        and descriptor.mlp_kind == 'swiglu'
        and descriptor.mlp_activation == 'silu'
        and descriptor.gate_up_layout == 'separate'
        and descriptor.rope.uses_rope
        and descriptor.rope.rotary_dimension == descriptor.head_dimension
        and descriptor.head_dimension % 32 == 0
        and 0 < descriptor.kv_heads < descriptor.attention_heads
        and descriptor.attention_heads % descriptor.kv_heads == 0
        and descriptor.moe is None
        and not descriptor.local_attention_layers
        and descriptor.attention_window is None
    )


def _compiled_sequential_rms_batch_geometry(canonical, batch_size):
    """Construction only; the observed scaled-RMS numerical profile is required."""
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    from .dense_rms_norm_caller import DenseRMSNormCaller

    if (not compiled_sequential_rms_batch_topology(canonical.architecture)
            or canonical.global_projections or canonical.lm_head_bias is not None or not canonical.layers):
        return False
    norms=[canonical.final_norm]
    for layer in canonical.layers:
        if {p.role for p in layer.projections}!={'q','k','v','o','gate','up','down'}:
            return False
        norms.extend((layer.input_norm,layer.post_norm))
    return all(n is not None and n.kind=='rms_norm' and n.weight is not None
        and n.bias is None and isinstance(n.native_caller,DenseRMSNormCaller) for n in norms)


def compiled_scaled_rms_batch_candidate(canonical,batch_size):
    if not _compiled_sequential_rms_batch_geometry(canonical,batch_size):return False
    if batch_size==1:return True
    from .dense_scaled_rms_norm import require_branch_rounded_rms
    try:
        for norm in(canonical.final_norm,*(n for layer in canonical.layers for n in(layer.input_norm,layer.post_norm))):
            require_branch_rounded_rms(norm.native_caller)
    except(ValueError,AttributeError,TypeError):return False
    return True


def compiled_unscaled_rms_batch_candidate(canonical,batch_size):
    if type(batch_size)is not int or batch_size<=1 or not _compiled_sequential_rms_batch_geometry(canonical,batch_size):return False
    from .dense_unscaled_rms_batch import require_unscaled_rms_caller
    try:
        for norm in(canonical.final_norm,*(n for layer in canonical.layers for n in(layer.input_norm,layer.post_norm))):
            require_unscaled_rms_caller(norm.native_caller)
    except(ValueError,AttributeError,TypeError):return False
    return True


def compiled_affine_gated_batch_candidate(canonical, batch_size):
    """Construction for the distinct partial-RoPE affine/SwiGLU MHA owner.

    Actual observed attention/profile selection remains mandatory. This does
    not extend another numerical owner, GQA, dropout or legacy full-P attention.
    """
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    d = canonical.architecture
    if (d.block_norm_placement != 'sequential_pre_norm' or d.norm_kind != 'layer_norm'
            or d.mlp_kind != 'swiglu' or d.mlp_activation != 'silu' or d.gate_up_layout != 'separate'
            or d.attention_qk_norm is not None or d.head_dimension not in (64,80)
            or d.attention_heads != d.kv_heads or not d.rope.uses_rope
            or not 0 < d.rope.rotary_dimension < 32 or d.rope.rotary_dimension % 2
            or d.moe is not None or d.local_attention_layers or d.attention_window is not None
            or canonical.global_projections or canonical.lm_head_bias is not None or not canonical.layers):
        return False
    norms = [canonical.final_norm]
    for layer in canonical.layers:
        if ({p.role for p in layer.projections} != {'q','k','v','o','gate','up','down'}
                or layer.query_norm is not None or layer.key_norm is not None):
            return False
        norms.extend((layer.input_norm,layer.post_norm))
    return all(n is not None and n.kind == 'layer_norm' and n.native_caller is None
        and n.weight is not None and n.bias is not None for n in norms)


def compiled_affine_batch_candidate(canonical, batch_size):
    """B1 preserves existing admission; B>1 requires the actual affine path.

    This is construction admission, NOT byte accuracy or a capacity claim.
    Per-example attention remains [B,H,S,D]; projection reductions span B*S.
    Other numerical/RNG owners must acquire their own explicit batch contracts.
    """
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if batch_size == 1:
        return True
    d = canonical.architecture
    if (d.block_norm_placement != 'sequential_pre_norm' or d.norm_kind != 'layer_norm'
            or d.mlp_kind != 'ordinary' or d.mlp_activation != 'gelu_new'
            or d.attention_qk_norm is not None or d.rope.uses_rope or d.moe is not None
            or d.attention_heads != d.kv_heads or d.head_dimension % 32
            or canonical.global_projections or canonical.lm_head_bias is not None
            or not canonical.layers):
        return False
    norms = [canonical.final_norm]
    for layer in canonical.layers:
        if {p.role for p in layer.projections} != {'q','k','v','o','mlp_up','mlp_down'}:
            return False
        norms.extend((layer.input_norm, layer.post_norm))
    return all(norm is not None and norm.kind == 'layer_norm' and norm.native_caller is None
        and norm.weight is not None and norm.bias is not None for norm in norms)
