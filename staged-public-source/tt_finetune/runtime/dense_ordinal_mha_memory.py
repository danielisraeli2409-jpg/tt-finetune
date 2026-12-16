"""Owned FP32 fused-QKV MHA storage with bounded attention destinations.

Keep the conservative frozen reserves and1.25 non-update factor.
Use actual B*S for projections, masks and original two-value GELU checkpoint;
K/V belong to each head. No S-by-S attention reservation or alias credit.
"""
import math
import torch
from .dense_promoted_profile import promoted_memory_estimate
from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .dense_promoted_loss_memory import PromotedLogitsLossWorkspace
from .ordinal_checkpoint_storage import account_ordinal_checkpoint_memory as account_ordinal_update_memory
from .promoted_projection_storage import layer_projection_destination_storage


def ordinal_mha_memory_estimate(canonical,sequences,*,batch_size=1,promoted_attention=None):
    if type(batch_size) is not int or batch_size<=0:
        raise ValueError('ordinal MHA memory requires actual positive batch geometry')
    if promoted_attention is not None and set(promoted_attention)!=set(sequences):
        raise ValueError('ordinal promoted attention needs every physical memory bucket')
    old=promoted_memory_estimate(canonical,sequences);buckets={}
    for tokens in sequences:
        if type(tokens) is not int or tokens<=0 or tokens%32:
            raise ValueError('ordinal MHA memory requires actual tiled sequence geometry')
        rows=batch_size*tokens;retained=private=peak=0;details=[]
        promoted=() if promoted_attention is None else promoted_attention[tokens]
        if promoted_attention is not None and len(promoted)!=len(canonical.layers):
            raise ValueError('ordinal promoted attention needs every physical layer')
        for index,layer in enumerate(canonical.layers):
            d=canonical.architecture.for_layer(index);h,heads=d.hidden_size,d.attention_heads
            intermediate=layer.projection('mlp_up').weight_out_in.shape[0]
            ranks=sum(((p.logical_rank or 0)+31)//32*32 for p in layer.projections)
            def physical(shape,dtype=torch.float32):
                return tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)
            activation=2*physical((rows,intermediate))
            retained+=4*(5*rows*h+2*rows)+activation
            retained+=2*rows*(3*h+intermediate+ranks)+4*(2*rows*h)
            projection_storage=layer_projection_destination_storage(layer,tokens=rows)
            private+=projection_storage['persistent_destination_bytes']
            vector=physical((heads*rows,d.head_dimension));stats=physical((heads*rows,32))
            seed=physical((heads*rows,32),torch.int32)
            phases=dict(forward=vector+2*stats,rematerialization=vector+2*stats,backward=3*vector+stats)
            promoted_memory={}
            if promoted:
                from .dense_phased_attention_memory import PhasedAttentionWorkspace

                plan=promoted[index]
                if (plan.execution is None or (plan.batch_size,plan.tokens,plan.heads,plan.kv_heads,plan.dimension)
                        !=(batch_size,tokens,heads,d.kv_heads,d.head_dimension)):
                    raise ValueError('ordinal promoted resources must match the loaded attention owner')
                resources=PhasedAttentionWorkspace(plan)
                seed=physical((32,32),torch.int32)
                retained+=resources.checkpoint_bytes+seed
                phases={key:value+resources.persistent_bytes for key,value in
                        resources.conversion_bytes_by_phase().items()}
                promoted_memory=resources.provenance()
            else:
                retained+=2*stats+seed
            largest=max(p.weight_out_in.numel() for p in layer.projections)
            peak=max(peak,4*(2*largest+8*rows*intermediate)+max(phases.values())+seed)
            details.append(dict(layer=index,activation_checkpoint_bytes=activation,
                projection_destinations=projection_storage,
                activation_contract=('observed_PyTorch_GELU_native_tanh' if promoted else
                                     'original_GELU_new_source_and_tangent'),
                seed_checkpoint_bytes=seed,statistics_checkpoint_bytes=2*stats,
                attention_phase_bytes=phases,attention_phase_MAX_not_sum=max(phases.values()),
                linear_upload_conversion_reserve_bytes=seed,attention_tile=[32,32],quadratic_attention_bytes=0,
                **(dict(promoted_attention_workspace=promoted_memory) if promoted else {})))
        retained+=4*rows*canonical.architecture.hidden_size
        vocabulary=canonical.lm_head_weight.shape[0]
        loss_type=PromotedLogitsLossWorkspace
        if promoted:
            from .promoted_fp32_nll import source_unit_loss_enabled
            from .streamed_compile_policy import HOST_CONSTANT_BUDGET_BYTES

            if (len(sequences)==1 and source_unit_loss_enabled()
                    and 4*batch_size*(tokens-1)*vocabulary>=HOST_CONSTANT_BUDGET_BYTES):
                from .dense_promoted_loss_memory import PromotedTiledNLLWorkspace

                loss_type=PromotedTiledNLLWorkspace
        loss=loss_type(batch_size,tokens,vocabulary)
        serial=dict(layer=peak,**loss.phase_reserves(canonical.architecture.hidden_size))
        # Cached mappings persist with the bucket. Attention/projection
        # scratch has retired before the distinct causal-loss/top edge.
        private+=loss.persistent_bytes
        peak=max(serial.values())
        buckets[tokens]=dict(retained_bytes=retained,private_destination_bytes=private,
            peak_workspace_bytes=peak,layers=details,causal_loss_workspace=loss.provenance(),
            serial_private_phase_bytes=serial,serial_private_MAX_not_SUM=True)
    total=old['frozen_bytes']+old['optimizer_and_gradient_bytes']
    total+=sum(v['private_destination_bytes'] for v in buckets.values())
    total+=max(v['retained_bytes']+v['peak_workspace_bytes'] for v in buckets.values())
    legacy=dict(frozen_bytes=old['frozen_bytes'],optimizer_and_gradient_bytes=old['optimizer_and_gradient_bytes'],
        per_bucket=buckets,estimated_device_bytes=math.ceil(total*1.25),safety_factor=1.25,
        includes_quadratic_FP32_attention=False,capacity_proven_by_estimate=False,
        batch_size=batch_size,shared_frozen_and_optimizer_counted_once=True,
        all_layer_checkpoints_retained=True,attention_destinations_expire_at_completed_layer_boundaries=True,
        projection_destinations_from_actual_geometry=True,
        active_bucket_checkpoint_MAX_not_sum=True,actual_complete_physical_peak='UNKNOWN',
        no_L1_CB_as_DRAM_or_capacity_guard_bypass=True)
    return account_ordinal_update_memory(canonical,legacy)
