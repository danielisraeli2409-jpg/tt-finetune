"""Selected compact frozen-score ownership ledger, NOT a physical peak probe.

Named destinations persist across calls/buckets. Forward Q/K checkpoints are
live only in the active bucket. Do not sum mutually exclusive checkpoint or
kernel phases, or count a logical partial head as an unpadded physical tensor.
No kernel arithmetic, budget override, numerical acceptance or model dispatch.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import math
import torch

from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_frozen_score import FrozenScoreForwardPlan,FrozenScoreBackwardPlan

CONTRACT='two_axis_frozen_score_owned_workspace_estimate_v1'
PHASES=('row_correction','dq','dkdv')


def physical_tensor_bytes(shape,dtype):
    sizes={torch.bfloat16:2,torch.float32:4,torch.int32:4,torch.int64:8}
    if (not isinstance(shape,tuple) or len(shape)<2 or any(type(n) is not int or n<=0 for n in shape)
            or dtype not in sizes):
        raise ValueError('frozen-score physical storage needs actual tiled tensor shape/dtype')
    return math.prod(shape[:-2])*((shape[-2]+31)//32)*((shape[-1]+31)//32)*1024*sizes[dtype]


def tiled_interleaved_dram_bytes(shape,dtype,*,bank_count,alignment_bytes):
    """Reserve complete bank-aligned TILE buffers, not just useful tile bytes."""
    from .interleaved_dram import interleaved_dram_bytes
    payload=physical_tensor_bytes(shape,dtype)
    page=physical_tensor_bytes((32,32),dtype)
    return interleaved_dram_bytes(payload,page,bank_count=bank_count,alignment_bytes=alignment_bytes)


@dataclass(frozen=True)
class FrozenScoreWorkspace:
    geometry:TwoAxisEagerPlan
    logical_dimension:int
    alpha:float

    def __post_init__(self):
        if (not isinstance(self.geometry,TwoAxisEagerPlan)
                or type(self.logical_dimension) is not int or self.logical_dimension<=0
                or (self.logical_dimension+31)//32*32!=self.geometry.dimension):
            raise ValueError('frozen-score workspace must preserve actual logical and physical heads')
        FrozenScoreForwardPlan(self.geometry,self.alpha)
        for phase in PHASES:FrozenScoreBackwardPlan(self.geometry,phase,self.alpha)

    @property
    def partial(self):return self.logical_dimension!=self.geometry.dimension

    def destination_specs(self):
        g=self.geometry;p=FrozenScoreForwardPlan(g,self.alpha)
        result={name:(p.vector_shape,torch.bfloat16) for name in ('forward','dq','dk','dv')}
        result.update({name:(p.statistics_shape,torch.float32) for name in ('maximum','inverse','row_correction')})
        if self.partial:
            result.update({'pad.'+name:(p.vector_shape,torch.bfloat16) for name in ('q','k','v','dy')})
            logical=(g.batch_size,g.heads,g.tokens,self.logical_dimension)
            result.update({'unpad.'+name:(logical,torch.bfloat16) for name in ('forward','dq','dk','dv')})
        return result

    @property
    def packed_bias_shape(self):return self.geometry.batch_size*self.geometry.heads*self.geometry.tokens,32

    @property
    def persistent_bytes(self):
        return sum(physical_tensor_bytes(*spec) for spec in self.destination_specs().values())+physical_tensor_bytes(
            self.packed_bias_shape,torch.float32)

    @property
    def checkpoint_extra_bytes(self):
        # Q/K widened FP32 values are not named destinations. V aliases pad.v
        # or the existing caller's input; maximum/inverse are already counted.
        return 2*physical_tensor_bytes(FrozenScoreForwardPlan(self.geometry,self.alpha).vector_shape,torch.float32)

    @property
    def conversion_reserve_bytes(self):
        # Retain the legacy conservative LINEAR conversion allowance; only
        # obsolete quadratic score/mask terms are removed. This is not a
        # claim that every compiler-private allocation has been observed.
        g=self.geometry
        return 24*g.batch_size*g.heads*g.tokens*g.dimension

    def provenance(self):
        g=self.geometry;p=FrozenScoreForwardPlan(g,self.alpha)
        cbs=dict(forward=p.cb_bytes,**{n:FrozenScoreBackwardPlan(g,n,self.alpha).cb_bytes for n in PHASES})
        if self.partial:cbs['head_transport']=10240
        return dict(contract=CONTRACT,logical_head_dimension=self.logical_dimension,physical_head_dimension=g.dimension,
            physical_sequence=g.tokens,heads=g.heads,batch_size=g.batch_size,actual_alpha=self.alpha,
            destinations={n:dict(shape=list(shape),dtype=str(dtype),physical_tiled_bytes=physical_tensor_bytes(shape,dtype))
                for n,(shape,dtype) in self.destination_specs().items()},
            packed_bias_shape=list(self.packed_bias_shape),packed_bias_bytes=physical_tensor_bytes(self.packed_bias_shape,torch.float32),
            persistent_destinations_and_packed_bias_bytes=self.persistent_bytes,
            active_bucket_extra_QK_checkpoint_bytes=self.checkpoint_extra_bytes,
            V_checkpoint_alias='pad.v' if self.partial else 'caller_input_not_an_additional_attention_allocation',
            linear_conversion_reserve_bytes=self.conversion_reserve_bytes,
            active_L1_CB_bytes_per_core_by_phase=cbs,active_L1_CB_phase_max_per_core=max(cbs.values()),
            L1_CB_phases_NOT_summed_as_DRAM=True,attention_tile=[32,32],quadratic_attention_storage_bytes=0,
            source_owned_ledger_NOT_measured_allocator_bytes=True,physical_peak='UNKNOWN')


def admit_compact_frozen_memory(canonical,*,buckets,batch_size,base_estimated_device_bytes,budget_bytes,observations):
    """Typed actual observations, all private buckets, ONE active checkpoint."""
    from .dense_two_axis_frozen_score_attention import frozen_score_geometry
    from .dense_eager_attention import DenseEagerAttentionPlan
    from .dense_baddbmm_observation import DenseBaddbmmAttentionObservation
    from .dense_frozen_block_inputs import _words_sha256
    if (type(batch_size) is not int or batch_size<=0
            or type(observations) is not dict or set(observations)!=set(buckets)):
        raise ValueError('compact frozen memory needs complete actual bucket/layer observations')
    rows={};persistent=cache=affine=0;checkpoints=[];transients=[];seen_products=set()
    for sequence in buckets:
        observed=observations[sequence]
        if type(observed) is not tuple or len(observed)!=len(canonical.layers):
            raise ValueError('compact frozen memory needs every actual layer observation')
        rows[sequence]=[];checkpoint=0
        for index,observation in enumerate(observed):
            if not isinstance(observation,DenseBaddbmmAttentionObservation):
                raise ValueError('compact frozen memory requires typed actual observations, not geometry guesses')
            actual=canonical.architecture.for_layer(index)
            if (observation.physical_tokens,observation.query_heads,observation.kv_heads,observation.head_dimension,
                    observation.batch_size)!=(
                    sequence,actual.attention_heads,actual.kv_heads,actual.head_dimension,batch_size):
                raise ValueError('compact frozen memory observation differs from actual canonical geometry')
            if (tuple(observation.bias.shape)!=(batch_size*actual.attention_heads,1,sequence)
                    or observation.bias.dtype!=torch.bfloat16 or observation.bias.requires_grad
                    or observation.bias.device.type!='cpu' or not bool(observation.bias.isfinite().all())
                    or _words_sha256(observation.bias)!=observation.bias_sha256):
                raise ValueError('compact frozen memory requires unchanged actual frozen bias words')
            plan=DenseEagerAttentionPlan(sequence,actual.attention_heads,actual.kv_heads,actual.head_dimension,
                block_tokens=32,mask_fill=observation.mask_contract.mask_fill)
            workspace=FrozenScoreWorkspace(frozen_score_geometry(plan,observation),actual.head_dimension,observation.alpha)
            rows[sequence].append(workspace.provenance())
            persistent+=workspace.persistent_bytes;checkpoint+=workspace.checkpoint_extra_bytes
            transients.append(workspace.conversion_reserve_bytes)
            product=observation.compiled_frozen_product
            if product is not None:
                product.validate(observation.bias)
                # Same recipe in DIFFERENT objects has separate _cache storage.
                # Only the actual shared object may be deduplicated.
                if id(product) not in seen_products:
                    seen_products.add(id(product))
                    cache+=physical_tensor_bytes(tuple(product.output_shape),torch.float32)
        checkpoints.append(checkpoint)
        affine+=16*batch_size*sequence*canonical.architecture.hidden_size*(len(canonical.layers)+1)
    active_checkpoint=max(checkpoints);transient=max(transients,default=0)
    retained=persistent+cache+active_checkpoint
    total=base_estimated_device_bytes+retained+transient+affine
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('compact frozen estimated physical buffers exceed budget; NOT measured capacity proof')
    return dict(contract='explicit_original_TT_frozen_baddbmm_affine_frontend_v1',
        selected_attention_memory_contract=CONTRACT,base_estimated_device_bytes=base_estimated_device_bytes,
        persistent_buffers_and_checkpoints_bytes=retained,persistent_attention_destinations_and_bias_bytes=persistent,
        unique_frozen_product_cache_bytes=cache,active_bucket_extra_QK_checkpoint_bytes=active_checkpoint,
        transient_peak_bytes=transient,affine_reserve_bytes=affine,estimated_device_bytes=total,budget_bytes=budget_bytes,
        physical_sequence_buckets=list(buckets),physical_batch_size=batch_size,attention_workspaces=rows,
        quadratic_attention_storage_bytes=0,attention_working_storage_sequence_linear=True,
        inactive_bucket_destinations_retained=True,active_bucket_checkpoints_MAX_not_SUM=True,
        conservative_base_and_linear_conversion_and_affine_reserves_unchanged=True,
        base_hidden_reserve_overlap_credit_bytes=0,base_hidden_epoch_reserve_NOT_claimed_disjoint=True,
        total_memory_NOT_sequence_bounded=False,estimate_NOT_measured_capacity=True,
        physical_peak='UNKNOWN',numerical_or_lifecycle_accepted=False)
