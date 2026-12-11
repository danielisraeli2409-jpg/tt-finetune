"""Semantic selection of a represented dense compiled-TT replay contract.

Selection is implementation admission, NOT numerical acceptance of every model
sharing the geometry. Historical staged Qwen owners do not use this seam.
Other dense numerical families retain their existing owners and explicit open
accuracy obligations; neither CPU bytes nor an arbitrary native graph is elected
a new library-wide reference.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass

import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_rms_norm_caller import DenseRMSNormCaller


@dataclass(frozen=True)
class DenseNumericalSelection:
    contract: str | None
    reason: str
    physical_sequence_buckets: tuple[int, ...]
    probability_workspace_bytes: int = 0
    batch_size: int = 1
    attention_memory_policy: str | None = None

    def provenance(self):
        return dict(contract=self.contract, selection_reason=self.reason,
            physical_sequence_buckets=list(self.physical_sequence_buckets),
            probability_workspace_bytes=self.probability_workspace_bytes,
            **(dict(attention_memory_policy=self.attention_memory_policy)
               if self.attention_memory_policy is not None else {}),
            **(dict(physical_batch_size=self.batch_size) if self.batch_size != 1 else {}),
            reference_family=('existing_architecture_safe_compiled_TT_parallel_affine_candidate'
                if self.contract == 'architecture_safe_compiled_tt_parallel_affine_replay' else
                'existing_architecture_safe_compiled_TT_affine_pre_norm'
                if self.contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay' else
                'original_installed_TT_safe_streamed_query128_branch_checkpoints'
                if self.contract == 'original_tt_safe_streamed_branch_reported_checkpoints_v1' else
                'original_compiled_TT_pre_norm_replay'
                if self.contract == 'original_compiled_tt_pre_norm_replay' else
                'original_compiled_TT_branch_replay' if self.contract else 'existing_dense_owner'),
            selection_is_NOT_model_numerical_acceptance=True,
            numerical_accepted=False, lifecycle_accepted=False,
            bounded_long_sequence_accepted=False)


def select_dense_numerical_contract(canonical, *, attention_contracts, sequence_buckets,
                                    device, batch_size, dropout_controller=None,reference_attention_family=None):
    """Match actual block/norm/attention semantics and physical bucket geometry.

    Legacy replay retains B1/S128/D128 MHA. The bounded two-axis replay owner
    additionally represents one actual tiled physical sequence bucket.
    No model/checkpoint label, rank/alpha name or historical support list is read.
    Other geometries are not inferred exact or excluded by guessed capacity.
    """
    buckets = tuple(sequence_buckets)
    if reference_attention_family not in (None,'safe_streamed'):
        raise ValueError('unknown installed Original TT attention family')
    def unchanged(reason): return DenseNumericalSelection(None, reason, buckets)
    if torch.device(device).type != 'xla':
        return unchanged('host semantic construction retains its existing owner')
    d = canonical.architecture
    if d.block_norm_placement == 'parallel_pre_norm':
        return select_compiled_parallel_affine_contract(canonical,
            attention_contracts=attention_contracts, sequence_buckets=buckets,
            device=device, batch_size=batch_size, dropout_controller=dropout_controller)
    if d.block_norm_placement == 'sequential_pre_norm':
        pre_norm = select_compiled_pre_norm_contract(canonical,
            attention_contracts=attention_contracts, sequence_buckets=buckets,
            device=device, batch_size=batch_size, dropout_controller=dropout_controller)
        if pre_norm.contract is not None:
            return pre_norm
        return select_compiled_affine_pre_norm_contract(canonical,
            attention_contracts=attention_contracts, sequence_buckets=buckets,
            device=device, batch_size=batch_size, dropout_controller=dropout_controller)
    if d.block_norm_placement != 'branch_post_norm':
        return unchanged('different actual block/reference family; existing owner unchanged')
    from .dense_two_axis_resident_replay_attention import resident_replay_sequence_matches
    from .dense_batch_geometry import compiled_branch_batch_candidate
    from .dense_two_axis_resident_replay_attention import configured_resident_replay_memory_policy,CANDIDATE_POLICY
    if (not compiled_branch_batch_candidate(canonical,batch_size)
            or (batch_size != 1 and configured_resident_replay_memory_policy()!=CANDIDATE_POLICY)
            or not resident_replay_sequence_matches(buckets)
            or d.head_dimension != 128 or d.attention_heads != d.kv_heads):
        return unchanged('compiled branch replay geometry not represented; accuracy remains open')
    if (dropout_controller is not None or canonical.global_projections or d.moe is not None
            or d.local_attention_layers or d.attention_window is not None
            or d.norm_kind != 'rms_norm' or d.attention_qk_norm != 'rms_norm'
            or d.mlp_kind != 'swiglu' or d.mlp_activation != 'silu' or d.gate_up_layout != 'separate'
            or not d.rope.uses_rope or d.rope.rotary_dimension != d.head_dimension):
        return unchanged('actual branch/position/dropout semantics require a different numerical owner')
    if len(attention_contracts) != len(canonical.layers) or not canonical.layers:
        raise ValueError('numerical selection requires every actual attention consumer')
    for layer, attention in zip(canonical.layers, attention_contracts, strict=True):
        if (not isinstance(attention, DenseAttentionExecutionContract) or attention.algorithm != 'sdpa'
                or attention.score_scale != d.head_dimension**-.5 or attention.query_scale_operations
                or {p.role for p in layer.projections} != {'q','k','v','o','gate','up','down'}):
            return unchanged('actual attention/projection contract differs from compiled branch replay')
        attention.requires_streamed_sdpa()
        if any(norm is None or not isinstance(norm.native_caller, DenseRMSNormCaller)
            for norm in (layer.input_norm, layer.post_norm, layer.query_norm, layer.key_norm)):
            return unchanged('actual typed branch/flat-QK RMS callers are missing')
    if canonical.final_norm is None or not isinstance(canonical.final_norm.native_caller, DenseRMSNormCaller):
        return unchanged('actual literal final-norm caller is missing')
    # One saved P plus two compiler-private score tensors per physical layer.
    # Additional vector/adjoint state is owned by the existing dense arenas;
    # this field is deliberately NOT a complete capacity/admission proof.
    probability_bytes = batch_size * len(canonical.layers) * 3 * 4 * d.attention_heads * buckets[0]**2
    from .dense_two_axis_resident_replay_attention import resident_replay_selection_options
    if reference_attention_family=='safe_streamed':
        from .dense_two_axis_resident_replay_attention import SAFE_BRANCH_CONTRACT,CANDIDATE_POLICY
        options=resident_replay_selection_options(probability_bytes)
        if options['attention_memory_policy']!=CANDIDATE_POLICY:
            return unchanged('installed query128 safe-streamed reference needs its bounded branch owner')
        return DenseNumericalSelection(SAFE_BRANCH_CONTRACT,
            'actual branch/flat-QK norm semantics with installed query128 safe-streamed checkpoints',
            buckets,batch_size=batch_size,**options)
    return DenseNumericalSelection('original_compiled_tt_branch_replay',
        'observed branch RMS/flat-QK, separate SwiGLU, causal MHA and aligned physical geometry',
        buckets, batch_size=batch_size, **resident_replay_selection_options(probability_bytes))


def select_compiled_pre_norm_contract(canonical, *, attention_contracts, sequence_buckets,
                                     device, batch_size, dropout_controller=None):
    """Construction admission for the represented compiled pre-norm contract.

    The retained full-model reference represents this actual sequential,
    non-affine FP32 LayerNorm / full split-position MHA contract. No other norm,
    dropout, projection topology or physical geometry inherits its accuracy.
    Public selection is semantic/geometry-driven, not a family acceptance claim.
    """
    from .dense_native_layer_norm import require_fp32_nonaffine_caller
    buckets = tuple(sequence_buckets)
    def unchanged(reason): return DenseNumericalSelection(None, reason, buckets)
    d = canonical.architecture
    from .dense_batch_geometry import compiled_nonaffine_pre_norm_batch_candidate
    from .dense_two_axis_resident_replay_attention import (CANDIDATE_POLICY,
        configured_resident_replay_memory_policy, resident_replay_sequence_matches)
    if (torch.device(device).type != 'xla' or type(batch_size) is not int
            or (batch_size != 1 and (
                not compiled_nonaffine_pre_norm_batch_candidate(canonical, batch_size)
                or configured_resident_replay_memory_policy() != CANDIDATE_POLICY))
            or not resident_replay_sequence_matches(buckets)
            or d.head_dimension != 128 or d.attention_heads != d.kv_heads):
        return unchanged('compiled pre-norm physical geometry not represented; accuracy remains open')
    if (d.block_norm_placement != 'sequential_pre_norm' or d.norm_kind != 'layer_norm'
            or d.attention_qk_norm is not None or d.mlp_kind != 'swiglu'
            or d.mlp_activation != 'silu' or d.gate_up_layout != 'separate'
            or dropout_controller is not None or canonical.global_projections or d.moe is not None
            or d.local_attention_layers or d.attention_window is not None
            or not d.rope.uses_rope or d.rope.rotary_dimension != d.head_dimension):
        return unchanged('actual semantics need a different compiled numerical contract')
    if not canonical.layers or len(attention_contracts) != len(canonical.layers):
        raise ValueError('compiled pre-norm selection requires every actual attention consumer')
    norms = [canonical.final_norm]
    for layer, attention in zip(canonical.layers, attention_contracts, strict=True):
        if (not isinstance(attention, DenseAttentionExecutionContract) or attention.algorithm != 'sdpa'
                or attention.score_scale != d.head_dimension**-.5 or attention.query_scale_operations
                or {p.role for p in layer.projections} != {'q','k','v','o','gate','up','down'}
                or layer.query_norm is not None or layer.key_norm is not None):
            return unchanged('actual pre-norm attention/projection consumers differ from compiled reference')
        attention.requires_streamed_sdpa()
        norms.extend((layer.input_norm, layer.post_norm))
    for norm in norms:
        if norm is None or norm.weight is not None or norm.bias is not None:
            return unchanged('compiled non-affine reference requires actual absent affine state')
        try:
            require_fp32_nonaffine_caller(norm.native_caller)
        except NotImplementedError:
            return unchanged('actual FP32 non-affine norm caller is not represented')
        if norm.kind != 'layer_norm' or norm.epsilon != norm.native_caller.epsilon:
            raise ValueError('compiled non-affine state differs from its actual caller')
    probability_bytes = batch_size * len(canonical.layers) * 3 * 4 * d.attention_heads * buckets[0]**2
    from .dense_two_axis_resident_replay_attention import resident_replay_selection_options
    return DenseNumericalSelection('original_compiled_tt_pre_norm_replay',
        'observed sequential non-affine FP32 norms, separate SwiGLU, full split-position causal MHA',
        buckets, batch_size=batch_size, **resident_replay_selection_options(probability_bytes))


def select_compiled_affine_pre_norm_contract(canonical, *, attention_contracts, sequence_buckets,
                                            device, batch_size, dropout_controller=None):
    """Represented affine candidate selection from actual consumer semantics.

    Match actual frozen affine, ordinary GELU, unrotated eager MHA consumers.
    Local/global masks stay owned by their existing observed attention plans.
    No checkpoint/family name or rank label is used as an admission shortcut.
    Admission is not numerical/lifecycle acceptance for all matching models.
    """
    from .dense_compiled_affine_replay import CONTRACT
    from .dense_compiled_eager_attention import compiled_eager_sequence_matches
    from .dense_batch_geometry import compiled_affine_batch_candidate
    buckets = tuple(sequence_buckets)
    def unchanged(reason): return DenseNumericalSelection(None, reason, buckets)
    d = canonical.architecture
    if (torch.device(device).type != 'xla' or not compiled_affine_batch_candidate(canonical, batch_size)
            or not buckets or tuple(sorted(set(buckets))) != buckets
            or not all(compiled_eager_sequence_matches(sequence) for sequence in buckets)
            or d.head_dimension % 32 or d.attention_heads != d.kv_heads):
        return unchanged('compiled affine physical geometry not represented; accuracy remains open')
    if (d.block_norm_placement != 'sequential_pre_norm' or d.norm_kind != 'layer_norm'
            or d.attention_qk_norm is not None or d.mlp_kind != 'ordinary' or d.mlp_activation != 'gelu_new'
            or d.rope.uses_rope or dropout_controller is not None or canonical.global_projections
            or d.moe is not None or canonical.lm_head_bias is not None):
        return unchanged('different actual architecture-safe numerical semantics')
    if not canonical.layers or len(attention_contracts) != len(canonical.layers):
        raise ValueError('compiled affine selection requires every actual attention consumer')
    norms = [canonical.final_norm]
    for layer, attention in zip(canonical.layers, attention_contracts, strict=True):
        if (not isinstance(attention, DenseAttentionExecutionContract) or attention.algorithm != 'eager'
                or attention.score_scale != 1. or attention.query_scale_operations or attention.score_scale_operations
                or attention.score_operand_dtype != torch.float32 or attention.softmax_input_dtype != torch.float32
                or attention.softmax_output_dtype != torch.float32 or attention.probability_dtype != torch.bfloat16
                or attention.probability_dropout is not None
                or {p.role for p in layer.projections} != {'q','k','v','o','mlp_up','mlp_down'}
                or layer.query_norm is not None or layer.key_norm is not None):
            return unchanged('actual eager/ordinary projection consumer differs from represented reference')
        attention.requires_bounded_eager()
        norms.extend((layer.input_norm, layer.post_norm))
    if any(norm is None or norm.kind != 'layer_norm' or norm.native_caller is not None
            or norm.weight is None or norm.bias is None for norm in norms):
        return unchanged('actual ordinary frozen affine norm pair is missing or a distinct caller')
    workspace = (0 if buckets == (128,) and batch_size == 1 else
        sum(12 * batch_size * d.for_layer(i).attention_heads * sequence**2
            for sequence in buckets for i in range(len(canonical.layers))))
    return DenseNumericalSelection(CONTRACT,
        'explicit sequential affine/ordinary GELU/unrotated FP32-eager candidate; NOT accuracy acceptance', buckets,
        workspace, batch_size=batch_size)


def admit_compiled_affine_memory(canonical, selection, *, base_estimated_device_bytes, budget_bytes=None):
    """Reserve ALL cached geometry/layer-private eager buffers before allocation.

    This owner retains quadratic head-batched scores; it is NOT streamed/O(S).
    Historical singleton S128 admission stays unchanged. New geometry is estimated, never
    called a measured capacity exclusion or numerical/lifecycle acceptance.
    """
    from .dense_compiled_affine_replay import CONTRACT
    from .dense_compiled_eager_attention import compiled_eager_sequence_matches
    if selection.contract != CONTRACT or (selection.physical_sequence_buckets == (128,) and selection.batch_size == 1):
        return None
    if (type(base_estimated_device_bytes) is not int or base_estimated_device_bytes <= 0
            or not selection.physical_sequence_buckets
            or tuple(sorted(set(selection.physical_sequence_buckets))) != selection.physical_sequence_buckets
            or not all(compiled_eager_sequence_matches(sequence) for sequence in selection.physical_sequence_buckets)):
        raise ValueError('compiled affine memory admission needs positive base and ordered tiled geometries')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError('compiled affine memory budget must be a positive integer')
    buckets = selection.physical_sequence_buckets
    if type(selection.batch_size) is not int or selection.batch_size <= 0:
        raise ValueError('compiled affine memory needs the actual positive batch')
    if len(buckets) > 1:
        # Each cached chain retains its destination/checkpoint graph and old
        # optimizer-generation aliases. Keep one conservative baseline per
        # geometry: no unproved cross-cache alias or retirement credit.
        from dataclasses import replace
        members = []
        for sequence in buckets:
            for batch in range(1, selection.batch_size + 1):
                workspace = (0 if (batch, sequence) == (1, 128) else
                    sum(12 * batch * canonical.architecture.for_layer(i).attention_heads * sequence**2
                        for i in range(len(canonical.layers))))
                selected = replace(selection, physical_sequence_buckets=(sequence,),
                    batch_size=batch, probability_workspace_bytes=workspace)
                member = admit_compiled_affine_memory(canonical, selected,
                    base_estimated_device_bytes=base_estimated_device_bytes, budget_bytes=budget_bytes)
                # The historical B1/S128 singleton has no extra ledger, but
                # in a cache it still needs its actual retained allocations.
                if member is None:
                    selected = replace(selected, probability_workspace_bytes=sum(
                        12 * batch * canonical.architecture.for_layer(i).attention_heads * sequence**2
                        for i in range(len(canonical.layers))))
                    member = _compiled_affine_eager_geometry(canonical, selected,
                        base_estimated_device_bytes, budget_bytes)
                members.append(member)
        expected = sum(12 * selection.batch_size * canonical.architecture.for_layer(i).attention_heads * sequence**2
            for sequence in buckets for i in range(len(canonical.layers)))
        if selection.probability_workspace_bytes != expected:
            raise ValueError('compiled affine workspace differs from actual physical layers')
        persistent = sum(row['persistent_eager_destinations_and_checkpoints_bytes'] for row in members)
        transient = max(row['transient_eager_peak_bytes'] for row in members)
        reserve = sum(row['affine_replay_reserve_bytes'] for row in members)
        total = len(members) * base_estimated_device_bytes + persistent + transient + reserve
        if estimated_memory_rejected(total, budget_bytes):
            raise MemoryError('compiled affine estimated cached geometries exceed budget; NOT measured capacity proof')
        return dict(estimated_device_bytes=total,budget_bytes=budget_bytes,
            physical_sequence_buckets=list(buckets),physical_batch_size=selection.batch_size,
            retained_geometry_workspaces=members,
            persistent_eager_destinations_and_checkpoints_bytes=persistent,
            transient_eager_peak_bytes=transient,affine_replay_reserve_bytes=reserve,
            conservative_geometry_baseline_bytes=len(members)*base_estimated_device_bytes,
            retained_geometry_cache_lifetime='until_engine_retirement',
            conservative_complete_per_geometry_reserve_without_alias_credit=True,
            actual_physical_peak='UNKNOWN',estimate_NOT_measured_capacity=True,
            total_memory_NOT_sequence_bounded=True,numerical_or_lifecycle_accepted=False)
    return _compiled_affine_eager_geometry(canonical,selection,base_estimated_device_bytes,budget_bytes)


def _compiled_affine_eager_geometry(canonical,selection,base_estimated_device_bytes,budget_bytes):
    sequence, = selection.physical_sequence_buckets
    batch_size = selection.batch_size
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('compiled affine memory needs the actual positive batch')
    persistent = transient = scores_bytes = 0
    for i in range(len(canonical.layers)):
        actual = canonical.architecture.for_layer(i)
        scores = batch_size * actual.attention_heads * sequence**2
        vectors = batch_size * actual.attention_heads * sequence * actual.head_dimension
        # DPS: FP32 qk/dk/dq, BF16 pv/dv/dp; saved FP32 Q/K/P,
        # BF16 V/rounded-P and actual bool local/global mask, EVERY layer.
        persistent += 12 * scores + 22 * vectors + sequence**2
        scores_bytes += 12 * scores
        transient = max(transient, 24 * scores + 16 * vectors)
    if selection.probability_workspace_bytes != scores_bytes:
        raise ValueError('compiled affine workspace differs from actual physical layers')
    reserve = 16 * batch_size * sequence * canonical.architecture.hidden_size * (len(canonical.layers) + 1)
    total = base_estimated_device_bytes + persistent + transient + reserve
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('compiled affine estimated physical workspaces exceed budget; NOT measured capacity proof')
    return dict(base_estimated_device_bytes=base_estimated_device_bytes,
        persistent_eager_destinations_and_checkpoints_bytes=persistent,
        transient_eager_peak_bytes=transient, affine_replay_reserve_bytes=reserve,
        estimated_device_bytes=total, budget_bytes=budget_bytes, physical_sequence_buckets=[sequence],
        **(dict(physical_batch_size=batch_size) if batch_size != 1 else {}),
        estimate_NOT_measured_capacity=True, total_memory_NOT_sequence_bounded=True,
        numerical_or_lifecycle_accepted=False)


def select_compiled_parallel_affine_contract(canonical, *, attention_contracts, sequence_buckets,
                                             device, batch_size, dropout_controller=None):
    """Admit the represented parallel candidate, never elect it a reference.

    Actual fused QKV, distinct frozen affine norms, ordinary GELU and BF16
    causal MHA are represented with positive logical rank and unity scale in
    one tiled physical bucket. The compact owner permits aligned head widths;
    the legacy owner covers aligned D64/D128. Logical D80 uses physical D96. The
    request is represented when
    actual batch and device-resource admission succeeds. Padded heads use
    their separate owner; construction alone does not confer numerical or
    lifecycle qualification, or inherit the aligned family's accepted anchor.
    Explicit Original-TT positive nonunity scales additionally use the
    existing per-projection native scaled adjoints, NOT the unity fused handoff.
    Other bucket/scale/semantic contracts keep their existing owner and open accuracy
    obligations. Real block/position consumers are additionally validated by
    layer construction; no model/config name supplies those contracts.
    """
    from .dense_compiled_parallel_replay import CONTRACT
    buckets = tuple(sequence_buckets)
    def unchanged(reason): return DenseNumericalSelection(None, reason, buckets)
    d = canonical.architecture
    from .dense_compiled_attention import compiled_split_root_sequence_matches
    from .dense_batch_geometry import compiled_parallel_affine_batch_candidate, compiled_parallel_affine_scale_candidate
    from .dense_compiled_padded_attention import compiled_parallel_head_width
    from .dense_two_axis_compiled_fp32_attention import POLICY_ENV,CANDIDATE_POLICY
    import os
    if (torch.device(device).type != 'xla' or not compiled_parallel_affine_batch_candidate(canonical,batch_size)
            or (batch_size!=1 and os.environ.get(POLICY_ENV,'legacy')!=CANDIDATE_POLICY)
            or len(buckets) != 1 or not compiled_split_root_sequence_matches(buckets[0])
            or not compiled_parallel_head_width(d.head_dimension) or d.attention_heads != d.kv_heads):
        return unchanged('compiled parallel physical geometry not represented; accuracy remains open')
    if (d.block_norm_placement != 'parallel_pre_norm' or d.norm_kind != 'layer_norm'
            or d.attention_qk_norm is not None or d.mlp_kind != 'ordinary' or d.mlp_activation != 'gelu'
            or dropout_controller is not None or canonical.global_projections or d.moe is not None
            or d.local_attention_layers or d.attention_window is not None or canonical.lm_head_bias is not None):
        return unchanged('actual parallel semantics require a different numerical owner')
    if not canonical.layers or len(attention_contracts) != len(canonical.layers):
        raise ValueError('compiled parallel selection requires every actual attention consumer')
    norms = [canonical.final_norm]
    for index, (layer, attention) in enumerate(zip(canonical.layers, attention_contracts, strict=True)):
        actual = d.for_layer(index)
        if (actual.block_norm_placement != 'parallel_pre_norm' or actual.norm_kind != 'layer_norm'
                or actual.head_dimension != d.head_dimension or actual.attention_heads != actual.kv_heads
                or actual.attention_qk_norm is not None or actual.mlp_kind != 'ordinary'
                or actual.mlp_activation != 'gelu' or actual.attention_window is not None
                or not isinstance(attention, DenseAttentionExecutionContract) or attention.algorithm != 'sdpa'
                or attention.score_scale != actual.head_dimension**-.5 or attention.query_scale_operations
                or attention.query_scale_phases or attention.score_scale_operations
                or attention.position_provenance
                or {p.role for p in layer.projections} != {'qkv', 'o', 'mlp_up', 'mlp_down'}
                or any(type(p.logical_rank) is not int or p.logical_rank <= 0
                    or not compiled_parallel_affine_scale_candidate(p.lora_scale,batch_size) for p in layer.projections)
                or layer.query_norm is not None or layer.key_norm is not None):
            return unchanged('actual parallel attention/projection geometry differs from represented candidate')
        attention.requires_streamed_sdpa()
        if layer.input_norm is None or layer.post_norm is None or layer.input_norm.path == layer.post_norm.path:
            return unchanged('parallel replay needs two actual distinct affine norm consumers')
        norms.extend((layer.input_norm, layer.post_norm))
    if any(norm is None or norm.kind != 'layer_norm' or norm.native_caller is not None
            or norm.weight is None or norm.bias is None for norm in norms):
        return unchanged('actual frozen affine norm pair/final norm is missing or a distinct caller')
    probability_bytes = sum(3 * 4 * batch_size * d.for_layer(index).attention_heads * buckets[0]**2
        for index in range(len(canonical.layers)))
    from .dense_two_axis_compiled_fp32_attention import parallel_attention_selection_options
    return DenseNumericalSelection(CONTRACT,
        'represented parallel distinct affine/fused-QKV/ordinary GELU/BF16 MHA candidate; NOT reference election',
        buckets, **(dict(batch_size=batch_size) if batch_size!=1 else {}),
        **parallel_attention_selection_options(probability_bytes))


def admit_compiled_parallel_memory(canonical, selection, *, base_estimated_device_bytes, budget_bytes=None):
    """Account new physical-geometry workspaces before descriptors/device data.

    Keep the historical S128 admission/options unchanged. Other geometries own
    one saved P and two compiler-private FP32 scores per physical layer plus a
    conservative affine-statistics/rematerialization reserve. This is an
    estimate, never a measured device-capacity exclusion or numerical proof.
    """
    from .dense_compiled_parallel_replay import CONTRACT
    if selection.contract == CONTRACT and selection.attention_memory_policy is not None:
        from .dense_parallel_attention_memory import admit_compact_parallel_memory
        return admit_compact_parallel_memory(canonical, selection,
            base_estimated_device_bytes=base_estimated_device_bytes, budget_bytes=budget_bytes)
    if selection.contract != CONTRACT or selection.physical_sequence_buckets == (128,):
        return None
    if (type(base_estimated_device_bytes) is not int or base_estimated_device_bytes <= 0
            or len(selection.physical_sequence_buckets) != 1):
        raise ValueError('compiled parallel memory admission needs the actual positive base and singleton plan')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError('compiled parallel memory budget must be a positive integer')
    sequence, = selection.physical_sequence_buckets
    expected = sum(3 * 4 * canonical.architecture.for_layer(i).attention_heads * sequence**2
        for i in range(len(canonical.layers)))
    if selection.probability_workspace_bytes != expected:
        raise ValueError('compiled parallel workspace differs from the actual physical layer geometry')
    reserve = 16 * sequence * canonical.architecture.hidden_size * (len(canonical.layers) + 1)
    # The resource-selected composition has persistent DPS dP/dQ/dK/dV
    # destinations in addition to the saved P/private forward scores. Count
    # these for EVERY layer; only its softmax intermediates are transient.
    from .dense_compiled_attention import compiled_mha_resident_l1_fits
    batched_persistent,batched_transient=0,0
    for index in range(len(canonical.layers)):
        actual=canonical.architecture.for_layer(index)
        dimension=(actual.head_dimension+31)//32*32
        if not compiled_mha_resident_l1_fits(tokens=sequence,dimension=dimension):
            score=4*actual.attention_heads*sequence**2
            vector=4*actual.attention_heads*sequence*dimension
            batched_persistent+=score+3*vector
            batched_transient=max(batched_transient,2*score+3*vector)
    total = base_estimated_device_bytes + expected + reserve + batched_persistent + batched_transient
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('compiled parallel estimated physical workspaces exceed budget; NOT measured capacity proof')
    return dict(base_estimated_device_bytes=base_estimated_device_bytes,
        probability_workspace_bytes=expected, affine_replay_reserve_bytes=reserve,
        batched_adjoint_persistent_bytes=batched_persistent,batched_adjoint_transient_peak_bytes=batched_transient,
        estimated_device_bytes=total, budget_bytes=budget_bytes, physical_sequence_buckets=[sequence],
        estimate_NOT_measured_capacity=True, numerical_or_lifecycle_accepted=False)
