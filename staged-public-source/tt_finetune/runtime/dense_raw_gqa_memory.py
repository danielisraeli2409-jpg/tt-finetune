"""Actual compact RAW/GQA engine ownership, not just logical adapter bytes.

The old one-wave engine retains destination caches and all-layer checkpoints.
The extended compact engine drops only completed cache roots; model the real
prefix-checkpoint/suffix-gradient windows and one active layer scratch bank.
Replace identifiable baseline terms; serial private phases are MAX, not SUM.
No numerical arithmetic, unproven alias credit, device budget or reference change.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from .packed_update_memory import dense_packed_update_workspace
from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan, PHASES
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan

CONTRACT = 'raw_gqa_physical_update_loss_checkpoint_destinations_v1'
CHECKPOINT_BOUND_CONTRACT = 'raw_gqa_physical_update_checkpoint_bound_layer_destinations_v2'
FORWARD_INPUT_CONTRACT = 'raw_gqa_physical_original_inputs_one_local_checkpoint_v3'


def _bytes(shape, dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape), dtype, bank_count=8, alignment_bytes=64)


def raw_gqa_frozen_initialization_admission(canonical,profile,memory):
    """Same actual admitted ledger for both serial frozen initializers.

    V3 is the actual forward-input/local-checkpoint schedule, not a weaker
    budget or a string alias for V2. Bind its containing profile identity and
    every bucket's original-input lifetime before allocating frozen tables.
    Legacy V1/V2 retain their existing geometry/positive-admission guards.
    """
    buckets=tuple(profile.physical_sequence_buckets)
    if (profile.canonical is not canonical or not isinstance(memory,dict)
            or memory.get('contract') not in (CONTRACT,CHECKPOINT_BOUND_CONTRACT,FORWARD_INPUT_CONTRACT)
            or memory.get('physical_sequence_buckets')!=list(buckets)
            or memory.get('physical_batch_size')!=profile.batch_size or memory.get('device_budget_unchanged') is not True):
        raise ValueError('RAW frozen initialization requires actual matching guarded packing admission')
    estimate,budget=memory.get('estimated_device_bytes'),memory.get('budget_bytes')
    if any(type(v) is not int or v<=0 for v in (estimate,budget)) or estimated_memory_rejected(estimate,budget):
        raise ValueError('RAW frozen initialization requires an admitted positive DRAM ledger')
    if memory['contract']==FORWARD_INPUT_CONTRACT:
        from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
        rows=memory.get('physical_bucket_engine_ledgers',{})
        if (getattr(profile,'physical_memory',None) is not memory
                or memory.get('replay_checkpoint_schedule')!=FORWARD_INPUT_CHECKPOINT_SCHEDULE
                or memory.get('checkpoint_bound_destination_lifetime') is not True
                or memory.get('all_expanded_layer_checkpoints_overlap_loss') is not False
                or set(rows)!=set(buckets)):
            raise ValueError('RAW frozen initialization lost its actual forward-checkpoint admission owner/schedule')
        for sequence,row in rows.items():
            if (row.get('maximum_local_checkpoint_layers')!=1 or row.get('all_layer_checkpoint_bytes')!=0
                    or row.get('expanded_checkpoints_overlap_loss') is not False
                    or row.get('actual_original_inputs_preserved') is not True
                    or row.get('retained_original_input_bytes')!=len(canonical.layers)*_bytes((profile.batch_size*sequence,canonical.architecture.hidden_size))):
                raise ValueError('RAW frozen initialization changed its actual original-input checkpoint lifetime')
    return estimate,budget


@dataclass(frozen=True)
class RawGQAAttentionWorkspace:
    geometry: TwoAxisEagerPlan
    kv_heads: int
    rotary_dimension: int

    def __post_init__(self):
        g = self.geometry
        if (type(g) is not TwoAxisEagerPlan or not g.causal or g.window is not None
                or type(self.kv_heads) is not int or self.kv_heads <= 0 or g.heads % self.kv_heads
                or type(self.rotary_dimension) is not int or not 0 < self.rotary_dimension < g.dimension
                or self.rotary_dimension % 32):
            raise ValueError('RAW/GQA workspace needs actual aligned partial causal batch/head geometry')
        FP32ProbabilityForwardPlan(g, 'additive')
        for phase in PHASES:
            FP32ProbabilityBackwardPlan(g, phase, 'additive')
        BoundedGQAReducePlan(g.batch_size, g.heads, self.kv_heads, g.tokens, g.dimension)

    def destination_specs(self):
        p = FP32ProbabilityForwardPlan(self.geometry, 'additive')
        result = {n: (p.vector_shape, torch.float32) for n in ('statistics.pv', 'dq.raw', 'dk.raw', 'dv.raw')}
        result.update({n: (p.statistics_shape, torch.float32) for n in ('maximum', 'inverse', 'row_correction')})
        group = BoundedGQAReducePlan(self.geometry.batch_size, self.geometry.heads, self.kv_heads, self.geometry.tokens, self.geometry.dimension)
        result.update({n: (group.output_shape, torch.bfloat16) for n in ('dk.group', 'dv.group')})
        # Aligned head transport is a view. Only the existing inverse partial
        # position's Q/K word permutations have destination-cache buffers.
        result['partial_position.dq'] = (p.vector_shape, torch.bfloat16)
        result['partial_position.dk'] = (group.output_shape, torch.bfloat16)
        return result

    @property
    def destination_bytes(self):
        return sum(_bytes(*spec) for spec in self.destination_specs().values())

    @property
    def checkpoint_bytes(self):
        g = self.geometry
        q = (g.batch_size, g.heads, g.tokens, g.dimension)
        k = (g.batch_size, self.kv_heads, g.tokens, g.dimension)
        p = FP32ProbabilityForwardPlan(g, 'additive')
        # Actual six saved values: FP32 qs/ks, BF16 original K/V, FP32 mx/iv.
        # No unproven credit for statistics/DPS or projection-source aliases.
        return _bytes(q, torch.float32) + _bytes(k, torch.float32) + 2*_bytes(k) + 2*_bytes(p.statistics_shape, torch.float32)

    @property
    def frozen_position_bytes(self):
        g = self.geometry
        return (4*_bytes((1, 1, g.batch_size*g.tokens, g.dimension)) + 2*_bytes((1, g.batch_size*g.tokens, self.rotary_dimension))
            + 2*_bytes((1, 1, 1, g.dimension)) + 2*_bytes((1, 1, 1, g.dimension), torch.int32))

    @property
    def conversion_bytes(self):
        p = FP32ProbabilityForwardPlan(self.geometry, 'additive')
        return 10*_bytes(p.vector_shape, torch.float32) + 8*_bytes(p.vector_shape)

    def provenance(self):
        g = self.geometry
        from .dense_two_axis_raw_gqa_attention import raw_gqa_probability_plans
        forward,backward=raw_gqa_probability_plans(g,self.kv_heads)
        cb = dict(forward=forward.cb_bytes,
            **{phase: backward[phase].cb_bytes for phase in PHASES},
            ordered_group=BoundedGQAReducePlan(g.batch_size, g.heads, self.kv_heads, g.tokens, g.dimension).cb_bytes)
        return dict(physical_sequence=g.tokens, physical_batch_size=g.batch_size, query_heads=g.heads,
            kv_heads=self.kv_heads, physical_head_dimension=g.dimension, rotary_dimension=self.rotary_dimension,
            attention_tile=[32, 32], persistent_destination_bytes=self.destination_bytes,
            six_linear_checkpoint_bytes=self.checkpoint_bytes, frozen_position_bytes=self.frozen_position_bytes,
            serial_conversion_bytes=self.conversion_bytes, source_L1_CB_bytes_per_core_by_phase=cb,
            independent_head_grid=list(getattr(forward,'core_grid',(1,1))),
            L1_CB_phases_NOT_added_to_DRAM=True, quadratic_attention_storage_bytes=0,
            destinations={n: dict(shape=list(s), dtype=str(t), physical_tiled_bytes=_bytes(s, t))
                for n, (s, t) in self.destination_specs().items()},
            metadata_NOT_semantic_geometry_or_measured_capacity_acceptance=True)


def admit_raw_gqa_memory(canonical, profile, *, packed, plan, budget_bytes=None, checkpoint_schedule=None,
                         _workspace_class=RawGQAAttentionWorkspace):
    from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
    if checkpoint_schedule not in (None, FORWARD_INPUT_CHECKPOINT_SCHEDULE):
        raise ValueError('unknown ordinary forward checkpoint schedule')
    from .dense_raw_affine_profile import DenseRawAffineNormProfile
    from .dense_unscaled_rms_batch import UnscaledRMSBatchSelection
    unscaled=isinstance(profile,UnscaledRMSBatchSelection)
    if (not isinstance(profile,(DenseRawAffineNormProfile,UnscaledRMSBatchSelection)) or profile.canonical is not canonical
            or not profile.compiled_gqa_adjoint or packed.canonical is not canonical
            or packed.shape.batch_size != profile.batch_size or plan.batch_size != profile.batch_size
            or plan.architecture.dtype != 'bfloat16'):
        raise ValueError('RAW/GQA memory requires actual same-canonical selected BF16 batch profile and packing')
    batch=profile.batch_size
    buckets = profile.physical_sequence_buckets
    if not buckets or packed.shape.sequence_length not in buckets:
        raise ValueError('RAW/GQA memory needs its actual selected physical buckets')
    for sequence in buckets:
        profile.validate(canonical, sequence)
    from .dense_raw_typed_memory import typed_ia3_baseline,typed_projection_workspace,known_typed_update_phase
    typed_baseline=typed_ia3_baseline(canonical,packed,plan)
    logical = sum(v.numel() for v in canonical.logical_state().values())
    if typed_baseline is None:
        if logical != plan.lora_parameter_count:
            raise ValueError('RAW/GQA cannot replace an unidentified logical adapter baseline')
        logical_credit = logical*12
    else:logical_credit=typed_baseline['replaced_logical_bytes']
    hidden_credit = plan.hidden_checkpoint_baseline_bytes
    frozen = plan.estimated_device_bytes-logical_credit-hidden_credit
    if frozen != 2*plan.estimated_base_parameter_count or frozen <= 0:
        raise ValueError('RAW/GQA cannot replace an unidentified frozen/six-hidden baseline')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError('RAW/GQA device budget must remain a positive actual limit')
    update = dense_packed_update_workspace(packed).provenance()
    typed_update=known_typed_update_phase(update)
    update_phase_bytes=(update['serial_private_MAX_not_SUM_bytes']if typed_update is None
        else typed_update['additional_known_phase_bytes'])
    from .dense_two_axis_raw_gqa_attention import raw_gqa_checkpoint_bound_destinations
    checkpoint_bound=profile.compact_gqa_geometry and any(
        raw_gqa_checkpoint_bound_destinations(query_heads=d.attention_heads,kv_heads=d.kv_heads,
            tokens=sequence,dimension=d.head_dimension,batch_size=batch) for sequence in buckets
        for d in (canonical.architecture.for_layer(i) for i in range(len(canonical.layers))))
    if checkpoint_schedule is not None and not checkpoint_bound:
        raise ValueError('forward input checkpoint schedule requires actual completed-boundary destination ownership')
    persistent = frozen_positions = active = 0
    ledgers = {}
    for sequence in buckets:
        rows=batch*sequence
        cache = saved = projection_private = serial_attention = 0
        layers=[]
        attention_rows = []
        for index, layer in enumerate(canonical.layers):
            cache_before,saved_before=cache,saved
            local_projection_private=named_gradient_bytes=0
            d = canonical.architecture.for_layer(index)
            workspace = _workspace_class(TwoAxisEagerPlan(batch, d.attention_heads, sequence, d.head_dimension),
                d.kv_heads, d.rope.rotary_dimension)
            attention_rows.append(workspace.provenance())
            cache += workspace.destination_bytes
            saved += workspace.checkpoint_bytes
            frozen_positions += workspace.frozen_position_bytes
            serial_attention = max(serial_attention, workspace.conversion_bytes)
            typed_projection_rows=[]
            for p in layer.projections:
                if typed_baseline is not None:
                    typed=typed_projection_workspace(p,batch=batch,sequence=sequence)
                    typed_projection_rows.append(typed)
                    cache+=typed['returned_output_and_adjoint_upper_bound_bytes']
                    saved+=typed['retained_checkpoint_bytes']
                    projection_private=max(projection_private,typed['serial_private_upper_bound_bytes'])
                    local_projection_private=max(local_projection_private,typed['serial_private_upper_bound_bytes'])
                    named_gradient_bytes+=typed['named_gradient_bytes']
                    continue
                out, inp = p.weight_out_in.shape
                rank = (p.logical_rank+31)//32*32
                cache += sum(_bytes(s) for s in ((rows, out), (rows, rank), (rows, inp), p.lora_a.shape, p.lora_b.shape))
                saved += _bytes((rows, inp)) + _bytes((rows, rank))
                projection_private = max(projection_private, _bytes((rows, 6*inp+6*out+3*rank))
                    + _bytes(p.lora_a.shape) + _bytes(p.lora_b.shape))
                local_projection_private=max(local_projection_private,_bytes((rows,6*inp+6*out+3*rank))
                    +_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
                named_gradient_bytes+=_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape)
            # Actual ordinary sequential block has two forward and two
            # backward residual destinations. Its activation saves source/ReLU.
            cache += 4*_bytes((rows, d.hidden_size))
            saved += 2*_bytes((rows, d.intermediate_size))
            cache += 4*_bytes((rows, d.hidden_size), torch.float32)
            saved += 2*(2*_bytes((1, rows, d.hidden_size), torch.float32) + _bytes((1, rows, 1), torch.float32))
            local_norm_private=8*_bytes((rows,d.hidden_size),torch.float32)+2*_bytes((rows,d.hidden_size)) \
                +4*_bytes((rows,1),torch.float32)
            layers.append(dict(layer=index,destination_cache_bytes=cache-cache_before,
                saved_checkpoint_bytes=saved-saved_before,named_gradient_bytes=named_gradient_bytes,
                serial_private_MAX_not_SUM_bytes=max(workspace.conversion_bytes,local_projection_private,local_norm_private),
                **(dict(typed_single_path_projection_workspaces=typed_projection_rows)if typed_projection_rows else{})))
        layer_cache_sum=cache
        h = canonical.architecture.hidden_size
        # Final raw norm has the same source/gradient DPS but a checkpoint
        # only inside causal loss, not an all-layer permanently live bank.
        cache += 2*_bytes((rows, h), torch.float32)
        final_saved = 2*_bytes((1, rows, h), torch.float32) + _bytes((1, rows, 1), torch.float32)
        norms = (canonical.final_norm, *(n for layer in canonical.layers for n in (layer.input_norm, layer.post_norm)))
        frozen_affine = sum(_bytes((1, h))*(1+int(n.bias is not None)) + _bytes((1, h), torch.float32)
            + 2*_bytes((1, rows)) for n in norms)
        cache += frozen_affine
        plane = _bytes((rows, canonical.architecture.vocabulary_size))
        cache += plane
        loss_private = 7*plane + 16*rows*h + 16*rows
        from .public_bf16_nll_memory import selected_public_bf16_nll_workspace
        nll_workspace=selected_public_bf16_nll_workspace(batch_size=batch,sequence_length=sequence,
            vocabulary_size=canonical.architecture.vocabulary_size,hidden_width=h)
        if nll_workspace is not None:
            loss_private=nll_workspace.private_bytes
        # Raw variance/mean backward has full-width FP32 pointwise temporaries.
        # Do not assume a large MLP makes the projection allowance dominate it.
        norm_private = 8*_bytes((rows, h), torch.float32) + 2*_bytes((rows, h)) + 4*_bytes((rows, 1), torch.float32)
        serial_layer_private = max(serial_attention, projection_private, norm_private)
        phases = dict(forward=saved+serial_layer_private,
            causal_loss=saved+final_saved+loss_private,
            backward=saved+serial_layer_private+update['raw_gradient_bytes'],
            packed_update=update['raw_gradient_bytes']+update_phase_bytes)
        if checkpoint_bound:
            # SAME completed full-tensor boundary as the actual owner. Saved
            # aliases stay live; only cache roots expire. Model these actual
            # lifetimes, not all layer scratch plus all gradients forever.
            cache-=layer_cache_sum
            prefix=0;named_suffix=sum(v['named_gradient_bytes'] for v in layers)
            forward_windows=[];backward_windows=[]
            for row in layers:
                prefix+=row['saved_checkpoint_bytes']
                local=row['destination_cache_bytes']+row['serial_private_MAX_not_SUM_bytes']
                forward_windows.append(prefix+local)
                # Include the current layer's checkpoint AND its new named
                # gradients conservatively; never assume a storage alias.
                backward_windows.append(prefix+named_suffix+local)
                named_suffix-=row['named_gradient_bytes']
            named=sum(v['named_gradient_bytes'] for v in layers)
            terminal_hidden=2*_bytes((rows,h))
            phases=dict(forward=max(forward_windows),causal_loss=saved+final_saved+loss_private,
                backward=max(backward_windows),
                gradient_packing=named+update['raw_gradient_bytes']+terminal_hidden,
                packed_update=named+update['raw_gradient_bytes']+terminal_hidden+update_phase_bytes)
        if checkpoint_schedule is not None:
            # The real ordinary forward now retains only its actual inputs.
            # One SAME-owner checkpoint is expanded for the active layer; no
            # expanded decoder checkpoint overlaps public causal loss.
            input_bytes=_bytes((rows,h))
            input_bank=len(layers)*input_bytes
            terminal_hidden=4*input_bytes  # caller input/output and live adjoints
            prefix=0
            named_suffix=sum(row['named_gradient_bytes'] for row in layers)
            forward_windows=[]
            backward_windows=[]
            for row in layers:
                prefix+=input_bytes
                local=row['saved_checkpoint_bytes']+row['destination_cache_bytes']+row['serial_private_MAX_not_SUM_bytes']
                forward_windows.append(prefix+local+terminal_hidden)
                backward_windows.append(prefix+named_suffix+local+terminal_hidden)
                named_suffix-=row['named_gradient_bytes']
            named=sum(row['named_gradient_bytes'] for row in layers)
            phases=dict(forward=max(forward_windows),causal_loss=input_bank+final_saved+loss_private+terminal_hidden,
                backward=max(backward_windows),gradient_packing=named+update['raw_gradient_bytes']+terminal_hidden,
                packed_update=named+update['raw_gradient_bytes']+terminal_hidden+update_phase_bytes)
        persistent += cache
        active = max(active, max(phases.values()))
        ledgers[sequence] = dict(persistent_destination_and_frozen_affine_bytes=cache,
            all_layer_checkpoint_bytes=saved, final_norm_loss_phase_checkpoint_bytes=final_saved,
            public_loss_private_bytes=loss_private, serial_projection_private_bytes=projection_private,
            serial_raw_norm_private_bytes=norm_private,
            serial_attention_conversion_bytes=serial_attention, phase_bytes=phases, attention_workspaces=attention_rows)
        if typed_baseline is not None:
            ledgers[sequence]['typed_projection_layers']=layers
        if nll_workspace is not None:
            ledgers[sequence]['selected_public_bf16_nll_workspace']=nll_workspace.provenance()
        if checkpoint_bound:
            ledgers[sequence].update(layer_lifetimes=layers,
                expired_completed_layer_cache_root_sum_bytes=layer_cache_sum,
                forward_prefix_checkpoint_windows=forward_windows,backward_prefix_checkpoint_suffix_gradient_windows=backward_windows,
                cache_only_roots_released_at_existing_completed_boundary=True,all_live_saved_aliases_preserved=True)
        if checkpoint_schedule is not None:
            ledgers[sequence].update(original_all_layer_checkpoint_bytes_NOT_simultaneously_live=saved,
                all_layer_checkpoint_bytes=0, retained_original_input_bytes=input_bank,
                maximum_local_checkpoint_layers=1, expanded_checkpoints_overlap_loss=False,
                forward_input_checkpoint_windows=forward_windows,
                backward_input_checkpoint_gradient_windows=backward_windows,
                all_live_saved_aliases_preserved=False, actual_original_inputs_preserved=True)
    refreshed_dtype=torch.bfloat16 if typed_baseline is None else packed.trainable_pages.dtype
    refreshed = len(buckets)*sum(_bytes(r.physical_shape,refreshed_dtype) for r in packed.regions)
    common = frozen+update['persistent_buffer_reserve_bytes']+persistent+refreshed+frozen_positions
    total = common+active
    if total > budget_bytes:
        if checkpoint_schedule is None and checkpoint_bound and not unscaled:
            candidate=admit_raw_gqa_memory(canonical,profile,packed=packed,plan=plan,budget_bytes=budget_bytes,
                checkpoint_schedule=FORWARD_INPUT_CHECKPOINT_SCHEDULE)
            candidate['original_all_checkpoint_estimated_device_bytes']=total
            candidate['selection_reason']='original full-checkpoint estimate exceeds SAME actual budget'
            return candidate
        if not allocator_driven_public_training():
            raise MemoryError(f'SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: RAW/GQA '+
                ('complete physical estimate 'if typed_baseline is None else'necessary known-root reserve (functional optimizer scratch UNKNOWN) ')+
                f'{total} exceeds budget {budget_bytes}; NOT measured hardware capacity')
    result=dict(contract=CHECKPOINT_BOUND_CONTRACT if checkpoint_bound else CONTRACT, estimated_device_bytes=total, budget_bytes=budget_bytes,
        unchanged_frozen_baseline_bytes=frozen, logical_adapter_baseline_replaced_bytes=logical_credit,
        six_hidden_baseline_replaced_bytes=hidden_credit, packed_update_workspace=update,
        persistent_destination_and_frozen_affine_bytes=persistent, refreshed_adapter_matrix_reserve_bytes=refreshed,
        bucket_private_frozen_position_bytes=frozen_positions, common_persistent_bytes=common,
        serial_active_phase_MAX_not_SUM_bytes=active, physical_bucket_engine_ledgers=ledgers,
        physical_sequence_buckets=list(buckets), physical_batch_size=batch, quadratic_attention_storage_bytes=0,
        base_terms_replaced_NOT_double_counted=True, unproven_alias_credit_bytes=0,
        existing_buffer_lifetimes_and_numerical_owners_UNCHANGED=not checkpoint_bound,
        numerical_owners_UNCHANGED=True,checkpoint_bound_destination_lifetime=checkpoint_bound,device_budget_unchanged=True,
        complete_physical_peak='UNKNOWN', estimate_NOT_measured_capacity=True, numerical_or_lifecycle_accepted=False)
    if typed_baseline is not None:
        result.update(actual_typed_trainable_baseline=typed_baseline,
            actual_typed_update_known_reserve=typed_update,refreshed_adapter_dtype=str(refreshed_dtype),
            typed_functional_optimizer_scratch='UNKNOWN_NOT_ZERO; actual allocator/lowering lifetime proof required',
            necessary_known_reserve_NOT_complete_kernel_private_peak=True)
    if checkpoint_schedule is not None:
        result.update(contract=FORWARD_INPUT_CONTRACT,replay_checkpoint_schedule=checkpoint_schedule,
            all_expanded_layer_checkpoints_overlap_loss=False,
            numerical_owners_UNCHANGED=True,existing_buffer_lifetimes_and_numerical_owners_UNCHANGED=False)
    if any('selected_public_bf16_nll_workspace' in row for row in ledgers.values()):
        from .public_bf16_nll_storage import POLICY
        result['public_bf16_nll_storage_policy']=POLICY
    return result
