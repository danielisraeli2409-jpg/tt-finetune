"""Actual compact softcap destinations/lifetimes; NOT measured peak or fit.

The native dense baseline has no promoted-profile quadratic term to remove.
Add the selected owner's boundary-scoped named cache, live compact checkpoints
and maximum serial transient allowance. Actual complete enclosing boundaries
release cache references while checkpoints/frozen state stay owned. Never infer
alias/donation credit or subtract an invented quadratic reservation. Preserve
the original whole-model baseline and hardware budget.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import math

import torch

from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_frozen_score_memory import physical_tensor_bytes
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_softcap import SoftcapForwardPlan,SoftcapBackwardPlan,PHASES

CONTRACT='literal_TT_two_axis_softcap_boundary_released_workspace_estimate_v2'
FORWARD_INPUT_CONTRACT='four_boundary_softcap_original_inputs_one_local_checkpoint_v2'
SHARED_FROZEN_INPUT_CONTRACT='four_boundary_softcap_original_inputs_shared_frozen_sources_v3'
PHASED_HEAD_INPUT_CONTRACT='four_boundary_softcap_original_inputs_shared_frozen_phased_head_v4'
HEAD_GRADIENT_RETIREMENT='completed_CE_gradient_before_compiled_output_softcap_adjoint_v1'


def phased_head_gradient_selected(memory):
    """A real admitted phase boundary, never an arbitrary caller hint."""
    if memory is None:
        return False
    if not isinstance(memory,dict):
        raise ValueError('head gradient lifetime requires an actual physical memory ledger')
    selected=memory.get('contract')==PHASED_HEAD_INPUT_CONTRACT
    schedule=memory.get('head_gradient_lifetime_contract')
    if not selected and schedule is None:
        return False
    from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
    from .dense_native_norm_causal_edges import LINEAR_ONLY_UPLOAD_CONTRACT
    from .execution_planner import HardwareCapabilities
    buckets=memory.get('physical_sequence_buckets')
    if (not selected or schedule!=HEAD_GRADIENT_RETIREMENT
            or memory.get('replay_checkpoint_schedule')!=FORWARD_INPUT_CHECKPOINT_SCHEDULE
            or memory.get('shared_literal_position_sources') is not True
            or memory.get('output_upload_contract')!=LINEAR_ONLY_UPLOAD_CONTRACT
            or type(memory.get('physical_batch_size')) is not int or memory.get('physical_batch_size')!=1
            or memory.get('device_budget_unchanged') is not True
            or not isinstance(buckets,list) or not buckets
            or any(type(s) is not int or s<=0 or s%32 for s in buckets)
            or buckets!=sorted(set(buckets))
            or any(type(memory.get(k)) is not int for k in ('estimated_device_bytes','budget_bytes'))
            or not memory_contract_valid(memory['estimated_device_bytes'],memory['budget_bytes'],legacy_upper_bound=HardwareCapabilities().dram_bytes)):
        raise ValueError('head gradient retirement requires its actual unchanged-budget admitted schedule')
    return True


@dataclass(frozen=True)
class SoftcapAttentionWorkspace:
    plan:DenseEagerAttentionPlan
    steps:tuple
    batch_size:int=1

    def __post_init__(self):
        if not isinstance(self.plan,DenseEagerAttentionPlan) or type(self.batch_size) is not int or self.batch_size<=0:
            raise ValueError('softcap memory needs its typed actual head geometry and positive batch')
        SoftcapForwardPlan(self.geometry,self.steps)
        for phase in PHASES:SoftcapBackwardPlan(self.geometry,phase,self.steps)

    @property
    def geometry(self):
        p=self.plan
        return TwoAxisEagerPlan(1,1,p.tokens,p.dimension,window=p.window,mask_fill=p.mask_fill)

    @property
    def vector_shape(self):return self.plan.tokens,self.plan.dimension

    @property
    def statistic_shape(self):return self.plan.tokens,32

    @property
    def query_shape(self):return self.batch_size*self.plan.query_heads*self.plan.tokens,self.plan.dimension

    @property
    def kv_shape(self):return self.batch_size*self.plan.kv_heads*self.plan.tokens,self.plan.dimension

    def destination_specs(self):
        p=self.plan
        result={'two_axis_softcap.'+name:(self.vector_shape,torch.bfloat16)
            for name in ('output','dq','dk','dv')}
        result['two_axis_softcap.row_correction']=(self.statistic_shape,torch.float32)
        for head in range(self.batch_size*p.query_heads):
            result.update({'two_axis_softcap.'+name+'.'+str(head):(self.statistic_shape,torch.float32)
                for name in ('maximum','inverse')})
        result.update({f'eager.softcap.words.two_axis.{role}.{p.tokens}.{p.dimension}':
            (self.vector_shape,torch.bfloat16) for role in ('q','k','v','dy')})
        group=p.query_heads//p.kv_heads
        if group>1:
            result.update({f'eager.group.{role}.{member}':(self.vector_shape,torch.bfloat16)
                for role in ('key','value') for member in range(group)})
        return result

    def head_destination_specs(self):
        """Unchanged literal-position profile's whole-head raw-word transports."""
        p=self.plan
        q_token=(self.batch_size*p.tokens,p.query_heads*p.dimension)
        kv_token=(self.batch_size*p.tokens,p.kv_heads*p.dimension)
        result={f'softcap.head.q.words.pack.{name}':(self.query_shape,torch.bfloat16) for name in ('query','dy')}
        result.update({f'softcap.head.q.words.unpack.{name}':(q_token,torch.bfloat16)
            for name in ('output','compiled_adjoint.dq','rematerialized_output')})
        result['softcap.head.k.words.pack.key']=(self.kv_shape,torch.bfloat16)
        result['softcap.head.k.words.unpack.compiled_adjoint.dk']=(kv_token,torch.bfloat16)
        result['softcap.head.v.words.pack.value']=(self.kv_shape,torch.bfloat16)
        result['softcap.head.v.words.unpack.dv']=(kv_token,torch.bfloat16)
        return result

    @property
    def persistent_bytes(self):
        return sum(physical_tensor_bytes(*spec) for spec in
            {**self.destination_specs(),**self.head_destination_specs()}.values())

    @property
    def frozen_position_bytes(self):
        # Q/K position owners each retain cosine/sine/sign, even though the
        # literal compound profile does not consume the sign tensor.
        return 3*(physical_tensor_bytes(self.query_shape,torch.bfloat16)
            +physical_tensor_bytes(self.kv_shape,torch.bfloat16))

    @property
    def checkpoint_reserve_bytes(self):
        # All actual returned roots, without assuming DPS donation/aliasing.
        return (physical_tensor_bytes(self.query_shape,torch.bfloat16)
            +2*physical_tensor_bytes(self.kv_shape,torch.bfloat16)
            +2*self.batch_size*self.plan.query_heads*physical_tensor_bytes(self.statistic_shape,torch.float32))

    def transient_bytes_by_phase(self):
        vector=physical_tensor_bytes(self.vector_shape,torch.bfloat16)
        query=physical_tensor_bytes(self.query_shape,torch.bfloat16)
        kv=physical_tensor_bytes(self.kv_shape,torch.bfloat16)
        stats=physical_tensor_bytes(self.statistic_shape,torch.float32)
        group=self.plan.query_heads//self.plan.kv_heads
        # Aggregate output/gradient roots and retirement wrapper overlap,
        # per-head views, and literal BF16 stack/reduction + FP32 reduce work.
        # This is an explicit conservative LINEAR allowance, not allocator
        # measurement or a claim that the compiler donates every destination.
        return dict(forward=2*query+4*vector+2*stats,
            rematerialization=2*query+4*vector+(2*self.batch_size*self.plan.query_heads+2)*stats,
            backward=2*(query+2*kv)+4*vector+(6*group+2)*vector+stats)

    def provenance(self):
        transient=self.transient_bytes_by_phase()
        plans = dict(forward=SoftcapForwardPlan(self.geometry,self.steps),
            **{phase:SoftcapBackwardPlan(self.geometry,phase,self.steps) for phase in PHASES})
        cb = dict({name:plan.cb_bytes for name,plan in plans.items()}, raw_word_transport=10240)
        def rows(specs):return {name:dict(shape=list(shape),dtype=str(dtype),
            physical_tiled_bytes=physical_tensor_bytes(shape,dtype)) for name,(shape,dtype) in specs.items()}
        return dict(contract=CONTRACT,batch_size=self.batch_size,query_heads=self.plan.query_heads,
            kv_heads=self.plan.kv_heads,physical_sequence=self.plan.tokens,head_dimension=self.plan.dimension,
            window=self.plan.window,attention_tile=[32,32],destinations=rows(self.destination_specs()),
            head_word_destinations=rows(self.head_destination_specs()),
            optional_rematerialized_output_destination_reserved=True,
            persistent_destination_reserve_bytes=self.persistent_bytes,
            bucket_private_frozen_position_reserve_bytes=self.frozen_position_bytes,
            active_checkpoint_reserve_bytes=self.checkpoint_reserve_bytes,
            checkpoint_and_destination_alias_credit_bytes=0,
            destination_cache_lifetime='until_completed_enclosing_layer_tensor_boundary',
            between_layer_retained_destination_cache_bytes=0,
            saved_checkpoint_and_projection_aliases_remain_live=True,
            transient_reserve_bytes_by_phase=transient,serial_transient_MAX_not_SUM_bytes=max(transient.values()),
            source_L1_CB_bytes_per_core_by_phase=cb,source_L1_CB_phase_MAX_per_core=max(cb.values()),
            source_L1_CB_core_grid_by_phase={name:list(plan.core_grid) for name,plan in plans.items()},
            L1_CB_phases_NOT_added_to_DRAM=True,quadratic_attention_storage_bytes=0,
            physical_complete_peak='UNKNOWN',estimate_NOT_measured_peak=True)


def admit_compact_softcap_memory(canonical,*,sequence_buckets,batch_size,contracts,masks,
        numerical_profile,base_estimated_device_bytes,budget_bytes=None,execution_reserved_bytes=0):
    """Actual selected bucket/layer contracts BEFORE device state allocation."""
    from .dense_four_norm_profile import DenseFourNormCompiledProfile
    from .dense_softcap_attention import DenseSoftcapAttentionContract
    from .dense_eager_mask import DenseEagerMaskContract
    buckets=tuple(sequence_buckets)
    if (not isinstance(numerical_profile,DenseFourNormCompiledProfile)
            or numerical_profile.canonical is not canonical or type(batch_size) is not int or batch_size<=0
            or numerical_profile.batch_size!=batch_size
            or not buckets or tuple(sorted(set(buckets)))!=buckets
            or set(contracts)!=set(buckets) or set(masks)!=set(buckets)
            or type(base_estimated_device_bytes) is not int or base_estimated_device_bytes<=0):
        raise ValueError('softcap memory needs actual literal profile/batch/buckets and positive baseline')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    if type(budget_bytes) is not int or budget_bytes<=0:
        raise ValueError('softcap device budget must be a positive integer')
    if type(execution_reserved_bytes) is not int or execution_reserved_bytes<0:
        raise ValueError('softcap execution reservation must be nonnegative bytes')
    ledgers={};serial_destinations=frozen=0;active=[]
    for sequence in buckets:
        numerical_profile.validate(canonical,sequence)
        if len(contracts[sequence])!=len(canonical.layers) or set(masks[sequence])!=set(range(len(canonical.layers))):
            raise ValueError('softcap memory needs every actual bucket/layer consumer and mask')
        ledgers[sequence]=[];checkpoint=transient=destinations=0
        for index,contract in enumerate(contracts[sequence]):
            d=canonical.architecture.for_layer(index);observed,mask=masks[sequence][index]
            if (not isinstance(contract,DenseSoftcapAttentionContract) or not isinstance(observed,DenseSoftcapAttentionContract)
                    or not isinstance(mask,DenseEagerMaskContract) or not mask.producer_sha256
                    or len(mask.producer_sha256)!=64 or mask.table_tokens!=sequence
                    or mask.score_mask_operation!='additive' or mask.mask_dtype!=torch.bfloat16
                    or mask.clamp_min is not None or mask.mask_after_phase!=len(contract.score_scale_operations)
                    or dict(contract.eager_mask_provenance)!=mask.provenance() or observed.score_steps!=contract.score_steps):
                raise ValueError('softcap memory cannot infer a physical mask/score contract')
            contract.requires_softcap_eager()
            window=d.attention_window if index in canonical.architecture.local_attention_layers else None
            mask.require_geometry(tokens=sequence,expected_window=window)
            plan=DenseEagerAttentionPlan(sequence,d.attention_heads,d.kv_heads,d.head_dimension,
                window=mask.window,mask_fill=mask.mask_fill)
            workspace=SoftcapAttentionWorkspace(plan,contract.score_steps,batch_size)
            ledgers[sequence].append(workspace.provenance())
            destinations=max(destinations,workspace.persistent_bytes);frozen+=workspace.frozen_position_bytes
            checkpoint+=workspace.checkpoint_reserve_bytes
            transient=max(transient,max(workspace.transient_bytes_by_phase().values()))
        active.append(checkpoint+transient+destinations)
        serial_destinations=max(serial_destinations,destinations)
    if not active or not all(ledgers.values()):raise ValueError('softcap memory requires actual nonempty layers')
    added=math.ceil(1.25*(frozen+max(active)))
    total=base_estimated_device_bytes+added
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: compact softcap estimate exceeds budget; NOT measured hardware capacity')
    return dict(contract=CONTRACT,base_estimated_device_bytes=base_estimated_device_bytes,
        estimated_device_bytes=total,budget_bytes=budget_bytes,attention_reserve_safety_factor=1.25,
        **({'execution_reserved_bytes': execution_reserved_bytes} if execution_reserved_bytes else {}),
        additional_attention_reserve_bytes=added,persistent_destination_bytes=0,
        serial_boundary_destination_cache_MAX_bytes=serial_destinations,
        bucket_private_frozen_position_bytes=frozen,
        active_bucket_checkpoint_and_serial_destination_transient_MAX_bytes=max(active),
        attention_workspaces=ledgers,physical_sequence_buckets=list(buckets),physical_batch_size=batch_size,
        inactive_bucket_destination_identity_metadata_and_frozen_position_reserved=True,
        inactive_bucket_destination_cache_bytes=0,
        actual_cache_reference_release_NOT_shared_writes_or_tensor_alias_credit=True,
        original_dense_baseline_and_budget_NOT_reduced_or_increased=True,
        base_hidden_reserve_overlap_credit_bytes=0,removed_legacy_quadratic_bytes=0,
        no_promoted_quadratic_baseline_assumed=True,quadratic_attention_storage_bytes=0,
        estimate_NOT_measured_capacity=True,complete_physical_peak='UNKNOWN',
        numerical_or_lifecycle_accepted=False)


def _softcap_norm_saved_bytes(norm,rows):
    """Actual caller META leaves, including its one-dimensional gamma+1."""
    from .dense_rms_norm_caller import _OPS,_decode
    from .dense_native_rms_norm import _node_references
    from .dense_global_replay_memory import _bytes
    caller=norm.native_caller;shape=(1,rows,caller.hidden_width)
    values={0:torch.empty(shape,dtype=torch.bfloat16,device='meta'),
        1:torch.empty((caller.hidden_width,),dtype=torch.bfloat16,device='meta')}
    for n in caller.forward_nodes:
        value=_OPS[n.operator](*(_decode(v,values,shape) for v in n.args),
            **{k:_decode(v,values,shape) for k,v in n.kwargs})
        if value.dtype!=n.dtype:raise ValueError('four-boundary norm metadata changed recorded dtype')
        values[n.output]=value
    needed=set().union(*(_node_references(n) for n in caller.backward_nodes))-{n.output for n in caller.backward_nodes}-{2}
    saved={id(values[i]):values[i] for i in needed if i not in (0,1)}
    return sum(_bytes((1,)*(max(0,2-v.ndim))+tuple(v.shape),v.dtype) for v in saved.values())


LOSS_ROOT_PRESSURE_CONTRACT = "ORIGINAL_FOUR_NORM_SOFTCAP_LOSS_ROOT_PRESSURE_V1"


def _original_softcap_loss_root_choice(pressure, profile, plan, row_tile):
    """Compare the original loss tiers against the witnessed vocabulary arena."""
    from .dense_softcap_output_memory import SoftcapReplayLossWorkspace, DetachedSoftcapReplayLossWorkspace
    from .dense_softcap_output_storage import POLICY, DETACHED_POLICY
    from .public_bf16_nll_storage import PublicBF16NLLGeometry

    geometry = pressure["geometry"]
    sequence = geometry["S"]
    vocabulary = profile.canonical.architecture.vocabulary_size
    banks = pressure["banks"]
    plane = pressure["plane_bytes_per_bank"]
    capacity = pressure["root_capacity_bytes_per_bank"]
    live = pressure["live_bytes_per_bank"]
    owners = pressure["live_loss_planes"]
    if (pressure["contract"] != LOSS_ROOT_PRESSURE_CONTRACT
            or geometry != dict(R=plan.rank, B=plan.batch_size, S=profile.sequence_buckets[-1])
            or profile.sequence_buckets != (sequence,) or pressure["vocabulary"] != vocabulary
            or any(type(value) is not int or value <= 0 for value in (banks, plane, owners, capacity, live))
            or pressure["physical_fit_verified"] is not False
            or not owners * plane <= live <= capacity < live + plane
            or plane * banks != plan.batch_size * sequence * vocabulary * 2):
        raise ValueError("Original softcap loss pressure does not match the loaded owner and its arena")
    other_live = live - owners * plane
    loss_capacity = capacity - other_live
    shape = PublicBF16NLLGeometry(plan.batch_size, sequence, vocabulary)
    estimates = []
    for policy, workspace in ((POLICY, SoftcapReplayLossWorkspace),
                              (DETACHED_POLICY, DetachedSoftcapReplayLossWorkspace)):
        for tile in dict.fromkeys((row_tile, 32)):
            reserve = workspace(shape, profile.canonical.architecture.hidden_size, tile).private_bytes
            per_bank = (reserve + banks - 1) // banks
            estimates.append(dict(policy=policy, pointwise_row_tile=tile,
                                  estimated_loss_private_bytes_per_bank=per_bank))
            if per_bank <= loss_capacity:
                return policy, tile, dict(witness=pressure, other_measured_live_bytes_per_bank=other_live,
                    estimated_loss_envelope_bytes_per_bank=loss_capacity, compared_tiers=estimates,
                    physical_fit_verified=False)
    raise MemoryError("Existing typed softcap loss estimates exceed the observed vocabulary workspace envelope")


def admit_softcap_engine_memory(canonical,profile,*,packed,plan,attention_memory,checkpoint_schedule=None,
        shared_frozen_state=False,head_gradient_schedule=None,output_storage_schedule=None,output_adjoint_row_tile=128,
        _allow_detached_auto=False,loss_workspace_pressure=None):
    """Bind the attention-only ledger to actual packing before device upload.

    Four-boundary layers release attention scratch, NOT projection/MLP caches.
    Keep those real per-bucket caches and all live norm/projection checkpoints.
    Loss and packed-update compiler-private buffers are serial MAX, never SUM.
    No measured-peak multiplier, invented alias credit or changed tensor lifetime.
    """
    from .dense_four_norm_profile import DenseFourNormCompiledProfile
    from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
    from .dense_global_replay_memory import _bytes
    from .packed_update_memory import dense_packed_update_workspace
    from .dense_softcap_output_storage import (POLICY as TYPED_OUTPUT_POLICY, MEMORY_CONTRACT as TYPED_OUTPUT_MEMORY, DETACHED_POLICY, DETACHED_MEMORY_CONTRACT)
    from .dense_softcap_output_memory import SoftcapReplayLossWorkspace, DetachedSoftcapReplayLossWorkspace
    from .public_bf16_nll_storage import PublicBF16NLLGeometry, BATCHED_WORD_HANDOFF_POLICY
    if type(_allow_detached_auto) is not bool:
        raise ValueError('automatic detached-loss selection must be explicit boolean context')
    if checkpoint_schedule is None and output_storage_schedule is None:
        import os
        explicit=os.environ.get('TT_FINETUNE_TYPED_SOFTCAP_OUTPUT_STORAGE','')
        if explicit not in ('',TYPED_OUTPUT_POLICY,DETACHED_POLICY):
            raise ValueError('unknown typed softcap output storage policy')
        if not explicit:_allow_detached_auto=True
        if explicit:
            selected=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
                attention_memory=attention_memory,checkpoint_schedule=FORWARD_INPUT_CHECKPOINT_SCHEDULE,
                shared_frozen_state=True,output_storage_schedule=explicit,
                output_adjoint_row_tile=output_adjoint_row_tile)
            selected['output_storage_selection_reason']='explicit diagnostic selection of actual typed replay storage'
            return selected
    if output_storage_schedule not in (None,TYPED_OUTPUT_POLICY,DETACHED_POLICY):
        raise ValueError('unrepresented typed output storage schedule')
    typed_output=output_storage_schedule is not None
    if (typed_output and (checkpoint_schedule!=FORWARD_INPUT_CHECKPOINT_SCHEDULE
            or not shared_frozen_state or head_gradient_schedule is not None)):
        raise ValueError('typed output requires actual shared original-input storage and its separate loss schedule')
    if checkpoint_schedule not in (None,FORWARD_INPUT_CHECKPOINT_SCHEDULE):
        raise ValueError('unknown four-boundary physical checkpoint schedule')
    if type(shared_frozen_state) is not bool or shared_frozen_state and checkpoint_schedule is None:
        raise ValueError('shared frozen state requires its explicit physical input-checkpoint schedule')
    if head_gradient_schedule not in (None,HEAD_GRADIENT_RETIREMENT):
        raise ValueError('unknown output head gradient lifetime schedule')
    if head_gradient_schedule is not None and not shared_frozen_state:
        raise ValueError('phased output head requires its explicit shared input-checkpoint admission')
    if (not isinstance(profile,DenseFourNormCompiledProfile) or profile.canonical is not canonical
            or packed.canonical is not canonical or packed.shape.batch_size!=plan.batch_size
            or plan.batch_size!=profile.batch_size or type(plan.batch_size) is not int or plan.batch_size<=0
            or attention_memory.get('physical_batch_size')!=plan.batch_size
            or plan.architecture.dtype!='bfloat16' or attention_memory['contract']!=CONTRACT
            or tuple(attention_memory['physical_sequence_buckets'])!=profile.sequence_buckets
            or packed.shape.sequence_length not in profile.sequence_buckets):
        raise ValueError('softcap engine memory requires actual same-canonical BF16/batch physical packing')
    if loss_workspace_pressure is not None:
        if any(value is not None for value in (checkpoint_schedule, head_gradient_schedule, output_storage_schedule)):
            raise ValueError("Measured softcap workspace pressure must enter the original storage selector")
        policy, tile, proof = _original_softcap_loss_root_choice(
            loss_workspace_pressure, profile, plan, output_adjoint_row_tile)
        selected = admit_softcap_engine_memory(canonical, profile, packed=packed, plan=plan,
            attention_memory=attention_memory, checkpoint_schedule=FORWARD_INPUT_CHECKPOINT_SCHEDULE,
            shared_frozen_state=True, output_storage_schedule=policy, output_adjoint_row_tile=tile,
            _allow_detached_auto=_allow_detached_auto)
        proof.update(selected_policy=selected["typed_softcap_output_storage_policy"],
                     selected_row_tile=selected["output_softcap_row_tile"])
        selected["observed_original_softcap_loss_root_pressure"] = proof
        return selected
    if plan.batch_size != 1 and not typed_output and (shared_frozen_state or head_gradient_schedule is not None):
        raise ValueError('shared frozen/head input-checkpoint lifetime is only represented at B1')
    logical=sum(t.numel() for t in canonical.logical_state().values())
    credit, hidden_credit = 12 * logical, plan.hidden_checkpoint_baseline_bytes
    frozen=plan.estimated_device_bytes-credit-hidden_credit
    if logical!=plan.lora_parameter_count or frozen!=2*plan.estimated_base_parameter_count or frozen<=0:
        raise ValueError('softcap engine cannot replace unidentified baseline memory terms')
    update=dense_packed_update_workspace(packed).provenance()
    persistent=active=0;ledgers={};head_layout_reserve=0
    for sequence in profile.sequence_buckets:
        profile.validate(canonical,sequence)
        tokens=plan.batch_size*sequence
        rows=attention_memory['attention_workspaces'][sequence]
        if len(rows)!=len(canonical.layers):raise ValueError('softcap engine requires every actual layer workspace')
        cache=saved=private=norm_saved=0
        layers=[];layer_cache_sum=0
        for index,layer in enumerate(canonical.layers):
            cache_before,saved_before,norm_saved_before=cache,saved,norm_saved
            frozen_norm_cache=local_private=named_gradients=0
            d=canonical.architecture.for_layer(index)
            for p in layer.projections:
                out,inp=p.weight_out_in.shape;r=(p.logical_rank+31)//32*32
                cache+=sum(_bytes(s) for s in ((tokens,out),(tokens,r),(tokens,inp),p.lora_a.shape,p.lora_b.shape))
                saved+=_bytes((tokens,inp))+_bytes((tokens,r))
                private=max(private,_bytes((tokens,6*inp+6*out+3*r))+_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
                local_private=max(local_private,_bytes((tokens,6*inp+6*out+3*r))+_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
                named_gradients+=_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape)
            cache+=3*_bytes((tokens,d.intermediate_size))+4*_bytes((tokens,d.hidden_size))
            saved+=2*_bytes((tokens,d.intermediate_size))
            for _,norm in layer.block_norms:
                norm_saved+=_softcap_norm_saved_bytes(norm,tokens)+_bytes((tokens,d.hidden_size))
                # Recorded RMS saved/output/full-width adjoint, ONE serial norm.
                private=max(private,12*_bytes((tokens,d.hidden_size),torch.float32)
                    +4*_bytes((tokens,1),torch.float32))
                local_private=max(local_private,12*_bytes((tokens,d.hidden_size),torch.float32)
                    +4*_bytes((tokens,1),torch.float32))
                frozen_norm_cache+=_bytes((1,d.hidden_size))+2*_bytes((1,d.hidden_size),torch.float32)
            cache+=frozen_norm_cache
            # Only mutable DPS roots expire. Immutable per-bucket norm vectors
            # stay reserved; no checkpoint/DPS or tied-weight alias credit.
            local_cache=cache-cache_before-frozen_norm_cache
            layer_cache_sum+=local_cache
            layers.append(dict(layer=index,destination_cache_bytes=local_cache,
                frozen_norm_vector_bytes=frozen_norm_cache,
                saved_checkpoint_bytes=saved-saved_before+norm_saved-norm_saved_before+rows[index]['active_checkpoint_reserve_bytes'],
                named_gradient_bytes=named_gradients,
                serial_private_MAX_not_SUM_bytes=max(local_private,
                    rows[index]['persistent_destination_reserve_bytes']+rows[index]['serial_transient_MAX_not_SUM_bytes'])))
        attention_saved=sum(r['active_checkpoint_reserve_bytes'] for r in rows)
        serial_attention=max(r['persistent_destination_reserve_bytes']+r['serial_transient_MAX_not_SUM_bytes'] for r in rows)
        h=canonical.architecture.hidden_size
        plane=_bytes((tokens,canonical.architecture.vocabulary_size))
        # The newly bound output has no cached full-vocabulary destination;
        # all its NLL/adjoint DPS references retire at their completed joins.
        # Keep the legacy graph's plane for every legacy output owner.
        cache+=(0 if typed_output else plane)+8*_bytes((tokens,h))+4*_bytes((tokens,h),torch.float32)
        final_saved=_softcap_norm_saved_bytes(canonical.final_norm,tokens)+_bytes((tokens,h))
        loss_private=7*plane+16*tokens*h+16*tokens
        output_workspace=None
        if typed_output:
            workspace_cls=DetachedSoftcapReplayLossWorkspace if output_storage_schedule==DETACHED_POLICY else SoftcapReplayLossWorkspace
            output_workspace=workspace_cls(PublicBF16NLLGeometry(plan.batch_size,sequence,
                canonical.architecture.vocabulary_size),h,output_adjoint_row_tile)
            loss_private=output_workspace.private_bytes
            head_layout_reserve=max(head_layout_reserve,output_workspace.frozen_head_layout_bytes)
        # A still-lazy CE gradient enters the compiled softcap adjoint. The
        # resulting combined executable overlaps an additional full-vocabulary
        # buffer (actual emitted program/zero-loss Source427 trace). The v4
        # owner first retires CE's BF16 gradient, so the two private phases are
        # genuinely serial. NEVER reduce the seven-plane CE allowance itself.
        coupled_head_overlap=plane if head_gradient_schedule is None and not typed_output else 0
        checkpoints=saved+norm_saved+attention_saved
        phases=dict(forward=checkpoints+max(serial_attention,private),
            causal_loss=checkpoints+2*final_saved+loss_private+coupled_head_overlap,
            backward=checkpoints+max(serial_attention,private)+update['raw_gradient_bytes'],
            packed_update=update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes'])
        if checkpoint_schedule is not None:
            # The ORIGINAL forward still owns its final output. Retain its
            # actual layer inputs; expand one SAME-owner local checkpoint only
            # before that layer's backward. No neighboring-output propagation.
            cache-=layer_cache_sum
            input_bytes=_bytes((tokens,h));input_bank=len(layers)*input_bytes
            terminal_hidden=4*input_bytes
            prefix=0;named_suffix=sum(row['named_gradient_bytes'] for row in layers)
            forward_windows=[];backward_windows=[]
            for row in layers:
                prefix+=input_bytes
                local=row['saved_checkpoint_bytes']+row['destination_cache_bytes']+row['serial_private_MAX_not_SUM_bytes']
                forward_windows.append(prefix+local+terminal_hidden)
                backward_windows.append(prefix+named_suffix+local+terminal_hidden)
                named_suffix-=row['named_gradient_bytes']
            named=sum(row['named_gradient_bytes'] for row in layers)
            phases=dict(forward=max(forward_windows),
                causal_loss=input_bank+2*final_saved+loss_private+terminal_hidden+coupled_head_overlap,
                backward=max(backward_windows),
                gradient_packing=named+update['raw_gradient_bytes']+terminal_hidden,
                packed_update=named+update['raw_gradient_bytes']+terminal_hidden+update['serial_private_MAX_not_SUM_bytes'])
            if head_gradient_schedule is not None:
                phases['output_softcap_adjoint']=input_bank+2*final_saved+loss_private+terminal_hidden
        persistent+=cache;active=max(active,max(phases.values()))
        ledgers[sequence]=dict(retained_nonattention_destination_bytes=cache,
            actual_norm_saved_bytes=norm_saved,projection_and_gated_checkpoint_bytes=saved,
            attention_saved_bytes=attention_saved,serial_attention_bytes=serial_attention,
            serial_projection_or_norm_private_bytes=private,public_loss_private_bytes=loss_private,phase_bytes=phases,
            nonattention_layer_cache_roots_NOT_released=True)
        ledgers[sequence].update(coupled_CE_softcap_adjoint_overlap_bytes=coupled_head_overlap,
            protected_CE_private_BF16_planes=None if typed_output else 7,
            head_gradient_lifetime_contract=head_gradient_schedule,
            CE_and_softcap_adjoint_private_phases_are_serial=head_gradient_schedule is not None)
        if typed_output:
            ledgers[sequence].update(typed_softcap_output_workspace=output_workspace.provenance(),
                legacy_CE_graph_selected=False,legacy_output_cache_plane_reserved=False,
                output_storage_policy=output_storage_schedule,
                output_private_phase_reserves=output_workspace.phase_bytes,
                public_loss_private_bytes=output_workspace.private_bytes)
        if checkpoint_schedule is not None:
            ledgers[sequence].update(nonattention_layer_cache_roots_NOT_released=False,
                layer_lifetimes=layers,expired_completed_layer_cache_root_sum_bytes=layer_cache_sum,
                actual_norm_saved_bytes_NOT_simultaneously_live=norm_saved,
                projection_and_gated_checkpoint_bytes_NOT_simultaneously_live=saved,
                attention_saved_bytes_NOT_simultaneously_live=attention_saved,
                all_layer_checkpoint_bytes=0,retained_original_input_bytes=input_bank,
                maximum_local_checkpoint_layers=1,expanded_checkpoints_overlap_loss=False,
                forward_input_checkpoint_windows=forward_windows,
                backward_input_checkpoint_gradient_windows=backward_windows,
                immutable_norm_vectors_NOT_released=True,actual_original_inputs_preserved=True)
    refreshed=len(profile.sequence_buckets)*sum(_bytes(r.physical_shape) for r in packed.regions)
    # This host edge uploads an additional contiguous transpose even when
    # the semantic embedding/head weights are tied. It is not in the base
    # parameter estimate; never assume the upload is aliased or optimized out.
    head_transpose=_bytes(tuple(reversed(canonical.lm_head_weight.shape)))
    position_bytes=attention_memory['bucket_private_frozen_position_bytes']
    if shared_frozen_state:
        # Actual constructors share one frozen data owner for the same source
        # tables/head geometry. This is real upload deduplication, NOT assumed
        # compiler aliasing or permission to share mutable destinations/stats.
        groups={(sequence,heads,canonical.architecture.for_layer(i).head_dimension)
            for sequence in profile.sequence_buckets for i in range(len(canonical.layers))
            for heads in (canonical.architecture.for_layer(i).attention_heads,canonical.architecture.for_layer(i).kv_heads)}
        position_bytes=sum(3*_bytes((plan.batch_size*sequence*heads,dimension)) for sequence,heads,dimension in groups)
        head_transpose=0  # Typed-norm public linear output cannot use bounded logits.
    common=frozen+head_transpose+update['persistent_buffer_reserve_bytes']+persistent+refreshed+position_bytes+head_layout_reserve
    total=common+active
    # The numerical ledger owns tensors and serial kernel workspace. Resident
    # separately reserves DRAM for its command image and allocator headroom.
    # Include those reservations when comparing the original storage policies.
    execution_reserved_bytes=attention_memory.get('execution_reserved_bytes',0)
    storage_bytes=total+execution_reserved_bytes
    if storage_bytes>attention_memory['budget_bytes']:
        if typed_output:
            if output_adjoint_row_tile>32:
                candidate=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
                    attention_memory=attention_memory,checkpoint_schedule=checkpoint_schedule,
                    shared_frozen_state=True,output_storage_schedule=output_storage_schedule,output_adjoint_row_tile=32)
                candidate['larger_pointwise_tile_estimated_device_bytes']=total
                return candidate
            import os
            if _allow_detached_auto and output_storage_schedule==TYPED_OUTPUT_POLICY and not os.environ.get('TT_FINETUNE_TYPED_SOFTCAP_OUTPUT_STORAGE',''):
                candidate=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
                    attention_memory=attention_memory,checkpoint_schedule=checkpoint_schedule,
                    shared_frozen_state=True,output_storage_schedule=DETACHED_POLICY)
                candidate['legacy_typed_output_estimated_device_bytes']=total
                candidate['output_storage_selection_reason']='existing typed output exceeds SAME budget; completed compact/scalar/exp lifetimes selected'
                return candidate
            if not allocator_driven_public_training():
                raise MemoryError(f'SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: typed softcap full-head replay estimate with execution reserves {storage_bytes} exceeds budget {attention_memory["budget_bytes"]}; NOT measured hardware capacity')
        if checkpoint_schedule is None:
            candidate=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
                attention_memory=attention_memory,checkpoint_schedule=FORWARD_INPUT_CHECKPOINT_SCHEDULE)
            candidate['original_all_checkpoint_estimated_device_bytes']=total
            candidate['selection_reason']='original full-checkpoint estimate exceeds SAME actual budget'
            return candidate
        if plan.batch_size != 1:
            candidate=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
                attention_memory=attention_memory,checkpoint_schedule=checkpoint_schedule,shared_frozen_state=True,
                output_storage_schedule=TYPED_OUTPUT_POLICY)
            candidate['original_local_checkpoint_estimated_device_bytes']=total
            candidate['output_storage_selection_reason']='legacy batch output/checkpoint estimate exceeds SAME actual budget'
            return candidate
        if not shared_frozen_state:
            candidate=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
                attention_memory=attention_memory,checkpoint_schedule=checkpoint_schedule,shared_frozen_state=True)
            candidate['original_local_checkpoint_estimated_device_bytes']=total
            candidate['frozen_selection_reason']='local-checkpoint estimate exceeds SAME actual budget'
            return candidate
        if head_gradient_schedule is None:
            candidate=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
                attention_memory=attention_memory,checkpoint_schedule=checkpoint_schedule,
                shared_frozen_state=True,head_gradient_schedule=HEAD_GRADIENT_RETIREMENT)
            candidate['original_coupled_head_estimated_device_bytes']=total
            candidate['head_phase_selection_reason']='actual coupled head/CE workspace exceeds SAME actual budget'
            return candidate
        candidate=admit_softcap_engine_memory(canonical,profile,packed=packed,plan=plan,_allow_detached_auto=_allow_detached_auto,
            attention_memory=attention_memory,checkpoint_schedule=checkpoint_schedule,shared_frozen_state=True,
            output_storage_schedule=TYPED_OUTPUT_POLICY)
        candidate['original_phased_head_estimated_device_bytes']=total
        candidate['output_storage_selection_reason']='legacy phased head estimate exceeds SAME actual budget'
        return candidate
    result=dict(attention_memory,contract='four_boundary_softcap_physical_update_loss_retained_caches_v1',
        attention_workspace_contract=CONTRACT,estimated_device_bytes=total,
        **({'estimated_device_bytes_with_execution_reservations': storage_bytes} if execution_reserved_bytes else {}),
        prior_attention_only_estimated_device_bytes=attention_memory['estimated_device_bytes'],
        former_attention_only_allowance_NOT_a_component_of_new_total=True,
        logical_adapter_baseline_replaced_bytes=credit,six_hidden_baseline_replaced_bytes=hidden_credit,
        unchanged_frozen_baseline_bytes=frozen,packed_update_workspace=update,
        refreshed_adapter_matrix_reserve_bytes=refreshed,persistent_nonattention_destination_bytes=persistent,
        uploaded_lm_head_transpose_reserve_bytes=head_transpose,
        bucket_private_frozen_position_bytes=position_bytes,
        common_persistent_bytes=common,serial_active_phase_MAX_not_SUM_bytes=active,
        physical_bucket_engine_ledgers=ledgers,attention_reserve_safety_factor=None,additional_attention_reserve_bytes=None,
        base_terms_replaced_NOT_double_counted=True,device_budget_unchanged=True,
        original_dense_baseline_and_budget_NOT_reduced_or_increased=False,
        actual_tensor_lifetimes_and_ALL_numerical_kernels_UNCHANGED=True)
    if checkpoint_schedule is not None:
        result.update(contract=FORWARD_INPUT_CONTRACT,
            replay_checkpoint_schedule=checkpoint_schedule,
            all_expanded_layer_checkpoints_overlap_loss=False,
            checkpoint_bound_destination_lifetime=True,numerical_owners_UNCHANGED=True,
            actual_tensor_lifetimes_and_ALL_numerical_kernels_UNCHANGED=False)
    if shared_frozen_state:
        from .dense_native_norm_causal_edges import LINEAR_ONLY_UPLOAD_CONTRACT
        result.update(contract=SHARED_FROZEN_INPUT_CONTRACT,
            shared_literal_position_sources=True,output_upload_contract=LINEAR_ONLY_UPLOAD_CONTRACT,
            original_duplicated_frozen_position_reserve_bytes=attention_memory['bucket_private_frozen_position_bytes'],
            actual_unique_frozen_position_groups=[dict(sequence=s,heads=h,dimension=d) for s,h,d in sorted(groups)],
            no_shared_mutable_destination_or_normalization_statistics=True)
    if head_gradient_schedule is not None:
        result.update(contract=PHASED_HEAD_INPUT_CONTRACT,
            head_gradient_lifetime_contract=head_gradient_schedule,
            actual_CE_gradient_retirement_required_before_compiled_output_adjoint=True,
            CE_private_plane_allowance_NOT_reduced=True,
            compiled_softcap_forward_and_adjoint_modules_and_precision_UNCHANGED=True)
    if typed_output:
        result.update(contract=DETACHED_MEMORY_CONTRACT if output_storage_schedule==DETACHED_POLICY else TYPED_OUTPUT_MEMORY,typed_softcap_output_storage_policy=output_storage_schedule,
            public_NLL_storage_policy=BATCHED_WORD_HANDOFF_POLICY,output_softcap_row_tile=output_adjoint_row_tile,
            additional_full_frozen_head_layout_reserve_bytes=head_layout_reserve,
            legacy_CE_graph_and_cached_output_plane_NOT_selected=True,
            full_head_GEMM_and_full_HW_loss_reductions_UNCHANGED=True,
            typed_output_binding_required_before_training=True)
    if output_storage_schedule==DETACHED_POLICY:
        from .public_bf16_nll_lifetime import LOSS_LIFETIME_CONTRACT
        from .dense_softcap_row_adjoint import COMPLETED_PUBLICATION_CONTRACT
        result.update(loss_lifetime_contract=LOSS_LIFETIME_CONTRACT,
            pointwise_publication_buffer_contract=COMPLETED_PUBLICATION_CONTRACT)
    return result
