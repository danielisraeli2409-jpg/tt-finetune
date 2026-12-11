"""Actual packed clip/AdamW buffer geometry, not a full-engine peak estimate.

Logical LoRA bytes do not describe physical rank padding, immutable ping-pong
states or the descriptor owner's three compiler-private clones. Preserve that
owner unchanged. Clip and AdamW run serially: their private workspaces are MAX,
not SUM. Persistent destination templates really remain live across phases.
"""
from dataclasses import dataclass

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .adamw_template_storage import selected_compact_adamw_templates


def _physical(shape,dtype):
    return tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)


def packed_clip_spill_shape(plan, *, excluded_roles=()):
    """Use the active original clipping budget when reserving its private spool."""
    from .native_clip_l1_capacity import grouped_clip_l1_budget
    from ..kernels.tt_lang_spilled_gradient_l2_norm import plan_grouped_norm_execution, spilled_norm_geometry

    budget = grouped_clip_l1_budget()
    options = {"l1_budget_bytes": budget} if budget is not None else {}
    _, spilled = plan_grouped_norm_execution(plan, staged_reduction=True,
                                              excluded_roles=excluded_roles, **options)
    return tuple(spilled_norm_geometry(plan, spilled)["row_shape"]) if spilled else None


@dataclass(frozen=True)
class SourceTypedUpdateWorkspace:
    """Source-visible FP32 roots; never pretend functional scratch is known.

    Actual captured allocator/liveness evidence must supplement this necessary
    owned-buffer reservation before physical acceptance of the complete engine.
    """
    parameter_shape:tuple
    gradient_shape:tuple
    regions:tuple
    parameter_order:tuple
    state_dtype:torch.dtype=torch.float32

    def __post_init__(self):
        if (self.state_dtype not in(torch.bfloat16,torch.float32)or len(self.parameter_shape)!=2 or self.parameter_shape[1]!=32
                or self.parameter_shape[0]<=0 or self.parameter_shape[0]%256
                or self.gradient_shape!=self.parameter_shape
                or set(self.parameter_order)!={name for name,_,_ in self.regions if name is not None}):
            raise ValueError('Source-typed update accounting requires exact matrix pages/order/bank alignment')

    def persistent_specs(self):
        rows=self.parameter_shape[0]
        return dict(optimizer_state=((3*rows,32),self.state_dtype),
                    clipped_gradient_output=(self.gradient_shape,self.state_dtype))

    def provenance(self):
        def spec(shape):return dict(shape=list(shape),dtype=str(self.state_dtype),physical_DRAM_bytes=_physical(shape,self.state_dtype))
        persistent={name:spec(shape)for name,(shape,_)in self.persistent_specs().items()}
        total=sum(row['physical_DRAM_bytes']for row in persistent.values())
        raw=_physical(self.gradient_shape,self.state_dtype)
        logical=[dict(parameter=name,logical=spec(logical),physical=spec(physical),
            source_pack=spec((((logical[0]*logical[1]+1023)//1024)*32,32)))
            for name,logical,physical in self.regions if name is not None]
        return dict(contract=('source_typed_fp32_update_known_roots_v1'if self.state_dtype==torch.float32
            else 'source_typed_bf16_module_update_known_roots_v1'),persistent_buffers=persistent,
            persistent_buffer_reserve_bytes=total,raw_gradient_bytes=raw,
            nested_publisher_seed_upper_bound_bytes=total,
            initial_layout_staging=dict(peak_device_bytes=3*total,
                original_roots_all_seeds_and_results_retained_without_alias_or_retirement_credit=True),
            known_owner_reserve_bytes=max(3*total,2*total+raw),
            source_parameter_regions=logical,source_parameter_order=list(self.parameter_order),
            raw_publisher_compiler_internal_tensors=0,raw_publisher_CB_bytes_per_core=(8192 if self.state_dtype==torch.float32 else 4096),
            source_clip_and_functional_AdamW_temporaries='REQUIRE_CAPTURED_LOWERING_LIFETIME_EVIDENCE',
            compiler_reduction_layout_copyback_scratch='UNKNOWN',
            complete_physical_peak='UNKNOWN',necessary_owner_reserve_NOT_complete_engine_capacity=True,
            estimate_NOT_measured_allocation_or_model_capacity=True,
            BF16_descriptor_clone_counts_NOT_reused=True)

    def bind_owner(self,owner):
        if (getattr(owner,'_source_typed_state_policy',None)!=('source_fp32_v1'if self.state_dtype==torch.float32 else 'source_bf16_modules_v1')
                or owner.packed.norm_parameter_order!=self.parameter_order):
            raise ValueError('Source-typed physical account differs from the actual update policy/order')
        for name,(shape,dtype)in self.persistent_specs().items():
            value=getattr(owner,name)
            if tuple(value.shape)!=shape or value.dtype!=dtype:
                raise ValueError('Source-typed persistent buffer differs from its physical reservation')
        if owner._optimizer_outputs:
            raise ValueError('Source-typed policy must not claim legacy BF16 ping-pong templates')
        return dict(self.provenance(),instantiated_persistent_shapes_verified=True,
            metadata_only_NO_device_or_host_tensor_reads=True,
            functional_scratch_and_final_physical_acceptance_still_required=True)


@dataclass(frozen=True)
class PackedUpdateWorkspace:
    parameter_rows:int
    gradient_pages:int
    norm_pages:int
    spill_shape:tuple|None=None
    compact_templates:bool=False
    adamw_range_rows:int|None=None
    adamw_page_groups:tuple|None=None

    def __post_init__(self):
        if type(self.compact_templates) is not bool:
            raise ValueError('packed update template storage selection must be a boolean')
        if (any(type(n) is not int or n<=0 for n in
                (self.parameter_rows,self.gradient_pages,self.norm_pages))
                or self.parameter_rows%32 or self.gradient_pages*32<self.parameter_rows):
            raise ValueError('packed update workspace requires actual tiled physical rows/pages')
        if self.spill_shape is not None:
            if (type(self.spill_shape) is not tuple or len(self.spill_shape)!=2
                    or any(type(n) is not int or n<=0 or n%32 for n in self.spill_shape)):
                raise ValueError('packed update spill requires its actual tiled FP32 row shape')
        if self.adamw_range_rows is not None:
            if (not self.compact_templates or type(self.adamw_range_rows) is not int
                    or not 0<self.adamw_range_rows<=(self.parameter_rows if self.adamw_page_groups is not None else self.parameter_rows-1) or self.adamw_range_rows%32):
                raise ValueError('packed update range requires bounded tiled private rows and compact seeds')

        if self.adamw_page_groups is not None:
            from .native_execution_policy import AdamWPageGroupPlan
            plan=AdamWPageGroupPlan(self.parameter_rows,0,self.adamw_page_groups)
            if self.adamw_range_rows!=plan.private_rows:
                raise ValueError('Optimizer group private bound differs from its actual complete page plan')

    def persistent_specs(self):
        r=self.parameter_rows;b=torch.bfloat16
        specs=dict(optimizer_state=((3*r,32),b),
            optimizer_output0=((3*r,32),b),optimizer_output1=((3*r,32),b),
            moments_template=((4*r,32),b),denominator_template=((r,32),torch.float32),
            clipped_gradient_output=((self.gradient_pages*32,32),b),
            clip_scaler=((64,32),b),clip_norm_template=((self.norm_pages*32,32),b),
            clip_norm_output_template=((self.norm_pages*32,32),b),
            clip_constants=((96,32),b),clip_coefficient_template=((32,32),b))
        if self.spill_shape is not None:specs['clip_row_dtype_seed']=((32,32),torch.float32)
        if self.compact_templates:
            specs.update(moments_template=((32,32),b),denominator_template=((32,32),torch.float32))
        return specs

    def private_specs_by_phase(self):
        r=self.parameter_rows if self.adamw_range_rows is None else self.adamw_range_rows;b=torch.bfloat16
        clip=dict(norm_ping=((self.norm_pages*32,32),b),norm_pong=((self.norm_pages*32,32),b),
            total_norm=((32,32),b),coefficient=((32,32),b))
        if self.spill_shape is not None:clip['norm_spill']=(self.spill_shape,torch.float32)
        return dict(clip=clip,adamw=dict(moments=((4*r,32),b),
            denominator_raw=((r,32),torch.float32),denominator=((r,32),torch.float32)))

    def initial_layout_staging(self):
        """Old roots, retained replacements, and current seed/result overlap.

        PackedUpdateEngine.stage_adamw_device_layout replaces the owner only
        after every copied field completes. Its replacement dictionary retains
        preceding results. Each current copy also has a distinct seed; never
        assume donation or seed/result aliasing. This is an initialization
        phase, not additional simultaneously live model-training scratch.
        """
        specs=self.persistent_specs()
        sizes={name:_physical(shape,dtype) for name,(shape,dtype) in specs.items()}
        persistent=sum(sizes.values());completed=0;phases={}
        order=('optimizer_state','moments_template','denominator_template',
            'optimizer_output0','optimizer_output1')
        for name in order:
            phases[name]=persistent+completed+2*sizes[name]
            completed+=sizes[name]
        return dict(contract='packed_update_atomic_layout_staging_old_roots_seed_result_overlap_v1',
            stage_order=list(order),persistent_old_owner_reserve_bytes=persistent,
            stage_peak_bytes=phases,peak_device_bytes=max(phases.values()),
            completed_replacements_retained_until_atomic_owner_rebind=True,
            current_seed_and_result_distinct_NO_alias_credit=True,
            nonstaged_persistent_buffers_reserved_without_host_residency_credit=True,
            frozen_model_layers_and_training_scratch_NOT_part_of_this_component=True,
            containing_factory_must_bind_actual_phase_order=True,
            estimate_NOT_measured_allocation_or_model_capacity=True)

    def provenance(self):
        def describe(specs):
            return {name:dict(shape=list(shape),dtype=str(dtype),physical_DRAM_bytes=_physical(shape,dtype))
                for name,(shape,dtype) in specs.items()}
        persistent=describe(self.persistent_specs())
        private={phase:describe(specs) for phase,specs in self.private_specs_by_phase().items()}
        retained=sum(v['physical_DRAM_bytes'] for v in persistent.values())
        phase_bytes={phase:sum(v['physical_DRAM_bytes'] for v in specs.values()) for phase,specs in private.items()}
        raw=_physical((self.gradient_pages*32,32),torch.bfloat16)
        result=dict(contract='packed_update_physical_buffers_serial_private_v1',
            physical_parameter_rows=self.parameter_rows,physical_gradient_pages=self.gradient_pages,
            gradient_tensor_count=self.norm_pages,interleaved_DRAM_banks=8,interleaved_DRAM_alignment_bytes=64,
            persistent_buffers=persistent,persistent_buffer_reserve_bytes=retained,
            compiler_private_buffers=private,compiler_private_bytes_by_phase=phase_bytes,
            serial_private_MAX_not_SUM_bytes=max(phase_bytes.values()),raw_gradient_bytes=raw,
            known_owner_reserve_bytes=retained+raw+max(phase_bytes.values()),
            immutable_optimizer_ping_pong_NOT_aliased_or_removed=True,
            initial_state_and_two_outputs_reserved_without_steady_alias_credit=True,
            numerical_programs_state_padding_and_scalar_schedule_UNCHANGED=True,
            attention_checkpoint_projection_and_model_weights_NOT_included=True,
            necessary_owner_reserve_NOT_complete_engine_capacity=True,complete_physical_peak='UNKNOWN',
            diagnostic_split_or_zero_gradient_extra_buffers_NOT_included=True)
        result['initial_device_layout_staging']=self.initial_layout_staging()
        if self.compact_templates:
            result.update(contract='packed_update_compact_metadata_seeds_serial_private_v2',
                template_storage_policy='compact_metadata_v2',
                all_three_real_compiler_private_shapes_UNCHANGED=True,
                actual_compact_template_owner_binding_required=True)
        if self.adamw_range_rows is not None:
            count=(len(self.adamw_page_groups)if self.adamw_page_groups is not None else
                (self.parameter_rows+self.adamw_range_rows-1)//self.adamw_range_rows)
            result.update(contract='packed_update_bounded_private_serial_ranges_v3',
                template_storage_policy='bounded_private_v3',physical_AdamW_range_rows=self.adamw_range_rows,
                physical_AdamW_ranges=count,physical_AdamW_programs=4*count,
                all_three_real_compiler_private_shapes_UNCHANGED=False,
                current_four_phase_compute_CB_scalar_schedule_UNCHANGED=True,
                actual_bounded_private_owner_binding_required=True)
        if self.adamw_page_groups is not None:
            result.update(contract='packed_update_explicit_page_groups_v1',
                actual_page_groups=self.adamw_page_groups,template_storage_policy='public_optimizer_page_groups_v1')
        return result

    def bind_owner(self,owner):
        """Verify actual constructed tensor metadata without reading any words."""
        if getattr(owner,'compact_adamw_templates',False)!=self.compact_templates:
            raise ValueError('packed update template storage selection differs from actual owner')
        if getattr(owner.adamw_owner,'adamw_range_rows',None)!=self.adamw_range_rows:
            raise ValueError('packed update private range selection differs from actual owner')
        if self.adamw_page_groups is not None and getattr(owner.adamw_owner.plan,'page_groups',None)!=self.adamw_page_groups:
            raise ValueError('Packed update physical page groups differ from the actual owner')
        if self.compact_templates:
            from .adamw_template_storage import bind_compact_adamw_templates
            bind_compact_adamw_templates(owner)
        outputs=owner._optimizer_outputs
        if len(outputs)!=2 or outputs[0] is outputs[1]:
            raise ValueError('packed update must keep two distinct immutable output destinations')
        buffers={name:getattr(owner,name) for name in self.persistent_specs()
            if name not in ('optimizer_output0','optimizer_output1')}
        buffers.update(optimizer_output0=outputs[0],optimizer_output1=outputs[1])
        for name,(shape,dtype) in self.persistent_specs().items():
            value=buffers[name]
            if not isinstance(value,torch.Tensor) or tuple(value.shape)!=shape or value.dtype!=dtype:
                raise ValueError('packed update constructed buffer differs from physical plan: '+name)
        if (owner.adamw_owner.rows!=self.parameter_rows
                or owner.adamw_owner.compiler_owned_internal_tensors!=3
                or owner.clip_owner.logical_gradient_tensors!=self.norm_pages
                or owner.clip_owner.compiler_owned_internal_tensors!=4+int(self.spill_shape is not None)):
            raise ValueError('packed update compiler-private ABI differs from physical plan')
        return dict(self.provenance(),instantiated_persistent_shapes_and_private_counts_verified=True,
            metadata_only_NO_device_or_host_tensor_reads=True,
            diagnostic_mode=bool(owner._debug_split_adamw or owner._debug_zero_adamw))


@dataclass(frozen=True)
class MixedSourceTypedUpdateWorkspace:
    packed:object
    lanes:tuple

    def provenance(self):
        rows=[lane.provenance()for lane in self.lanes]
        return dict(contract='source_typed_plural_update_known_roots_v1',
            per_precision_lane=rows,source_parameter_order=list(self.packed.norm_parameter_order),
            source_norm_parameter_order=list(self.packed.source_norm_parameter_order),
            known_owner_reserve_bytes=sum(row['known_owner_reserve_bytes']for row in rows),
            persistent_buffer_reserve_bytes=sum(row['persistent_buffer_reserve_bytes']for row in rows),
            complete_physical_peak='UNKNOWN',
            lane_functional_scratch_and_concurrent_lowering='REQUIRE_CAPTURED_LIFETIME_EVIDENCE',
            necessary_owner_reserve_NOT_complete_engine_capacity=True,
            estimate_NOT_measured_allocation_or_model_capacity=True)

    def bind_owner(self,owner):
        if getattr(owner,'_source_typed_state_policy',None)!='source_mixed_lanes_v1'or owner.packed is not self.packed:
            raise ValueError('Plural workspace differs from its actual shared optimizer authority')
        self.packed.validate_lanes(owner.optimizer_state,planes=3)
        self.packed.validate_lanes(owner.clipped_gradient_output,planes=1)
        if owner._optimizer_outputs:raise ValueError('Plural typed state cannot claim homogeneous ping-pong buffers')
        return dict(self.provenance(),instantiated_persistent_shapes_verified=True,
            metadata_only_NO_device_or_host_tensor_reads=True,functional_scratch_and_final_physical_acceptance_still_required=True)


def dense_packed_update_workspace(packed):
    """Read metadata from the real dense packing, never logical-rank estimates."""
    from .dense_packed_state import DensePackedAdapters
    if getattr(packed,'abi_version',None)=='plural_typed_matrix_parameters_v1':
        from .dense_mixed_packed_state import MixedDensePackedParameters
        if not isinstance(packed,MixedDensePackedParameters):raise ValueError('Plural workspace requires its actual typed packed authority')
        return MixedSourceTypedUpdateWorkspace(packed,tuple(dense_packed_update_workspace(lane)for lane in packed.typed_lanes.lanes))
    if not isinstance(packed,DensePackedAdapters):
        raise ValueError('packed update workspace requires the actual dense packed authority')
    if packed.trainable_pages.dtype in(torch.bfloat16,torch.float32)and packed.abi_version=='typed_matrix_parameters_v1':
        return SourceTypedUpdateWorkspace(tuple(packed.trainable_pages.shape),
            packed.gradient_plan.physical_shape,tuple((r.parameter_name,r.logical_shape,r.physical_shape)
                for r in packed.regions),packed.norm_parameter_order,packed.trainable_pages.dtype)
    rows,columns=packed.trainable_pages.shape;plan=packed.gradient_plan
    if columns!=32 or packed.trainable_pages.dtype!=torch.bfloat16:
        raise ValueError('packed update requires the actual BF16 page stream')
    spill=packed_clip_spill_shape(plan,excluded_roles=tuple(plan.row_norm_indices))
    from .adamw_range_storage import selected_range_rows
    from .native_execution_policy import current_policy,physical_page_plan
    policy=current_policy()
    if policy.custom_optimizer:
        groups=physical_page_plan(packed,policy)
        return PackedUpdateWorkspace(rows,plan.total_pages,len(plan.slices),spill,
            compact_templates=True,adamw_range_rows=groups.private_rows,adamw_page_groups=groups.page_groups)
    return PackedUpdateWorkspace(rows,plan.total_pages,len(plan.slices),spill,
        compact_templates=selected_compact_adamw_templates(),adamw_range_rows=selected_range_rows(rows))


def canonical_packed_update_workspace(canonical):
    """Predict the exact page ABI before allocating the canonical page stream.

    Uses the same projection order and tile padding as pack_dense_adapters.
    Executor construction must also bind this prediction to its real packing
    and instantiated owner; this is resource geometry, never model admission.
    """
    if getattr(canonical,'trainable_roster',None)is not None:
        # Shape-only mirror of the ACTUAL complete parameter roster. Keep
        # original precision/order and physical padding; no large CPU copies.
        # The observed norm order is needed for equality with the real mixed
        # owner; the zero source hash labels metadata only, never a reference.
        from dataclasses import replace
        from .dense_trainable_bridge import pack_dense_module_state
        from .dense_source_clip_order import observe_source_clip_order
        roster=canonical.trainable_roster
        mirrored=replace(canonical,trainable_roster=replace(roster,parameters=tuple(
            replace(item,value=torch.empty_strided(item.shape,tuple(item.value.stride()),dtype=item.dtype,device='meta'))
            for item in roster.parameters)))
        mixed=len({item.dtype for item in roster.parameters})>1
        kwargs={}
        if mixed:
            order=observe_source_clip_order(canonical.logical_state())['source_norm_parameter_order']
            kwargs=dict(source_norm_parameter_order=order,source_identity='0'*64)
        packed=pack_dense_module_state(mirrored,sequence_length=32,**kwargs)
        workspace=dense_packed_update_workspace(packed)
        lanes=packed.typed_lanes.lanes if mixed else(packed,)
        refreshed=sum(_physical(tuple(lane.trainable_pages.shape),lane.trainable_pages.dtype)for lane in lanes)
        return workspace,refreshed
    if (any(p.ia3_scale is not None for p in canonical.projections)or
            any(p.lora_dropout_source_module is not None for p in canonical.projections)and
            any(value.dtype==torch.float32 for value in canonical.logical_state().values())):
        from .dense_typed_state import pack_dense_matrix_parameters
        logical=canonical.logical_state()
        packed=pack_dense_matrix_parameters({name:torch.empty(value.shape,dtype=value.dtype,device='meta')
            for name,value in logical.items()},parameter_order=canonical.parameter_order)
        workspace=dense_packed_update_workspace(packed)
        return workspace,_physical(tuple(packed.trainable_pages.shape),torch.float32)
    from .dense_packed_state import DenseGradientLayout
    from ..kernels.optimizer_gradient_arena_planner import GradientArenaSlice
    from ..kernels.tt_lang_spilled_gradient_l2_norm import plan_grouped_norm_execution,spilled_norm_geometry
    slices=[];cursor=0;row_norm_indices=[]
    groups=[(getattr(layer,'index',index),layer.projections)
        for index,layer in enumerate(canonical.layers)]
    if getattr(canonical,'global_projections',()):groups.append((-1,canonical.global_projections))
    for index,projections in groups:
        for projection in projections:
            rank=projection.logical_rank
            out,inp=projection.weight_out_in.shape
            if type(rank) is not int or rank<=0 or any(type(v) is not int or v<=0 for v in (out,inp)):
                raise ValueError('canonical update requires actual positive projection/rank geometry')
            for side,shape in (('a',(rank,inp)),('b',(out,rank))):
                value=getattr(projection,'lora_'+side,None)
                if value is not None and (tuple(value.shape)!=shape or value.dtype!=torch.bfloat16):
                    raise ValueError('canonical update adapter metadata differs from BF16 projection geometry')
                physical=tuple((v+31)//32*32 for v in shape)
                pages=physical[0]*physical[1]//1024
                slices.append(GradientArenaSlice(f'layer{index}.{projection.role}_{side}',cursor,pages,physical))
                cursor+=pages
    for index,projections in groups:
        for projection in projections:
            if getattr(projection,'trainable_bias_parameter_name',None)is None:continue
            columns=projection.weight_out_in.shape[0];physical=(32,(columns+31)//32*32);pages=physical[1]//32
            row_norm_indices.append(len(slices))
            slices.append(GradientArenaSlice(f'layer{index}.{projection.role}_bias',cursor,pages,physical));cursor+=pages
    for index,projections in groups:
        for projection in projections:
            if getattr(projection,'dora_magnitude_parameter_name',None)is None:continue
            columns=projection.weight_out_in.shape[0];physical=(32,(columns+31)//32*32);pages=physical[1]//32
            row_norm_indices.append(len(slices))
            slices.append(GradientArenaSlice(f'layer{index}.{projection.role}_magnitude',cursor,pages,physical));cursor+=pages
    if row_norm_indices and cursor%8:
        pages=8-cursor%8;slices.append(GradientArenaSlice('state_alignment',cursor,pages,(pages*32,32)));cursor+=pages
    if not slices:raise ValueError('canonical update needs actual adapter projections')
    plan=DenseGradientLayout(tuple(slices),cursor,row_norm_indices=tuple(row_norm_indices))
    _,spilled=plan_grouped_norm_execution(plan,staged_reduction=True,
        **(dict(excluded_roles=plan.row_norm_indices)if plan.row_norm_indices else {}))
    spill=None if not spilled else tuple(spilled_norm_geometry(plan,spilled)['row_shape'])
    from .adamw_range_storage import selected_range_rows
    workspace=PackedUpdateWorkspace(cursor*32,cursor,len(slices),spill,
        compact_templates=selected_compact_adamw_templates(),adamw_range_rows=selected_range_rows(cursor*32))
    refreshed=sum(_physical(row.logical_shape,torch.bfloat16) for row in slices if row.name!='state_alignment')
    return workspace,refreshed
