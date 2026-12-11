"""Selected ordinal-MQA owned storage, not a measured device peak.

Keep frozen/head allowances and1.25 non-update safety. Activation
checkpoint storage follows the actual observed DAG, not a fixed GELU formula.
Retain all layer checkpoints; expire attention destinations at actual chain
boundaries. Inactive bucket checkpoint state is MAX, not a Cartesian sum.
"""
import math
import torch

from .dense_promoted_profile import promoted_memory_estimate
from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .dense_promoted_activation_expression import PromotedActivationExpression
from .dense_promoted_loss_memory import PromotedLogitsLossWorkspace
from .ordinal_checkpoint_storage import account_ordinal_checkpoint_memory as account_ordinal_update_memory
from .promoted_projection_storage import layer_projection_destination_storage


def activation_checkpoint_storage(plan, *, tokens, intermediate):
    """Reserve the ACTUAL observed checkpoint, with no detach/alias credit.

    The explicit checkpoint always keeps source0, plus each saved forward DAG
    value except source0. The old two-value GELU formula does not describe an
    arbitrary observed activation (the qualified FP32 fast expression saves7).
    This changes admission accounting only, never the expression or its math.
    """
    if (not isinstance(plan, PromotedActivationExpression)
            or any(type(n) is not int or n <= 0 or n % 32 for n in (tokens, intermediate))):
        raise ValueError('activation storage requires its observed FP32 plan and tiled geometry')
    indices = tuple(plan.saved_indices)
    forward = {node.index for node in plan.forward_nodes}
    if (any(type(i) is not int for i in indices) or len(set(indices)) != len(indices)
            or not set(indices).issubset(forward | {0})
            or any(node.dtype != torch.float32 for node in (*plan.forward_nodes, *plan.backward_nodes))):
        raise ValueError('activation checkpoint has unrepresented saved forward values or precision')
    retained = tuple(sorted(set(indices) | {0}))
    per_value = tiled_interleaved_dram_bytes((tokens, intermediate), torch.float32,
        bank_count=8, alignment_bytes=64)
    result=dict(expression_sha256=plan.sha256, saved_forward_indices=list(retained),
        retained_FP32_values=len(retained), physical_bytes_per_value=per_value,
        retained_bytes=len(retained)*per_value, alias_credit_bytes=0,
        source_included_once=True, actual_complete_physical_peak='UNKNOWN')
    from .promoted_activation_storage import activation_storage_provenance
    storage=activation_storage_provenance(plan)
    if storage is not None:
        result.update(saved_forward_indices=[0],retained_FP32_values=1,retained_bytes=per_value,
            actual_checkpoint_storage=storage,
            original_backward_required_forward_indices=list(retained),
            backward_rematerialized_saved_values=len(retained)-1,
            backward_rematerialization_extra_bytes=(len(retained)-1)*per_value,
            recomputed_values_private_to_one_active_layer=True,
            original_forward_output_NOT_retained_by_replay_checkpoint=True)
    return result


def ordinal_mqa_memory_estimate(canonical, sequences, *, activation_plans, batch_size=1):
    activation_plans = tuple(activation_plans)
    if (len(activation_plans) != len(canonical.layers)
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('ordinal memory admission needs one observed activation plan per layer')
    old = promoted_memory_estimate(canonical, sequences)
    buckets = {}
    for tokens in sequences:
        rows = batch_size*tokens
        retained = private = peak = 0
        details = []
        for index, layer in enumerate(canonical.layers):
            d = canonical.architecture.for_layer(index)
            h, heads = d.hidden_size, d.attention_heads
            intermediate = layer.projection('mlp_up').weight_out_in.shape[0]
            ranks = sum((p.logical_rank+31)//32*32 for p in layer.projections)
            activation = activation_checkpoint_storage(activation_plans[index],
                tokens=rows, intermediate=intermediate)
            retained += 4*(5*rows*h+2*rows)+activation['retained_bytes']
            retained += 2*rows*(3*h+intermediate+ranks)
            retained += 4*(2*rows*h)  # actual linear FP32 output-mask INPUTS
            projection_storage = layer_projection_destination_storage(layer, tokens=rows)
            private += projection_storage['persistent_destination_bytes']
            def physical(shape, dtype=torch.float32):
                return tiled_interleaved_dram_bytes(shape, dtype, bank_count=8, alignment_bytes=64)
            vector, kv, stats = physical((heads*rows, d.head_dimension)), physical((rows, d.head_dimension)), physical((heads*rows, 32))
            seed = physical((heads*rows, 32), torch.int32)
            phases = dict(forward=vector+2*stats, rematerialization=vector+2*stats,
                backward=vector+2*kv+stats)
            # Old linear Q/K/V allowance above is kept conservatively, with
            # no alias credit for projections; add actual stats/MT checkpoint.
            retained += 2*stats+seed
            largest_weight = max(p.weight_out_in.numel() for p in layer.projections)
            layer_peak=4*(2*largest_weight+8*rows*intermediate)+max(phases.values())+seed
            if activation.get('actual_checkpoint_storage') is not None:
                # Keep the complete old active-layer arithmetic reserve. Add
                # the materialized backward-saved values that no longer live
                # in the all-layer checkpoint bank. No alias or margin credit.
                layer_peak+=activation['backward_rematerialization_extra_bytes']
            peak=max(peak,layer_peak)
            details.append(dict(layer=index, activation_checkpoint=activation,
                projection_destinations=projection_storage,
                seed_checkpoint_bytes=seed, statistics_checkpoint_bytes=2*stats,
                attention_phase_bytes=phases, attention_phase_MAX_not_sum=max(phases.values()),
                linear_upload_conversion_reserve_bytes=seed, attention_tile=[32, 32], quadratic_attention_bytes=0))
        retained += 4*rows*canonical.architecture.hidden_size  # active input-mask INPUT
        loss = PromotedLogitsLossWorkspace(batch_size, tokens, canonical.lm_head_weight.shape[0])
        serial = dict(layer=peak, **loss.phase_reserves(canonical.architecture.hidden_size))
        private += loss.persistent_bytes
        peak = max(serial.values())
        buckets[tokens] = dict(retained_bytes=retained, private_destination_bytes=private,
            peak_workspace_bytes=peak, layers=details, causal_loss_workspace=loss.provenance(),
            serial_private_phase_bytes=serial, serial_private_MAX_not_SUM=True)
    total = old['frozen_bytes']+old['optimizer_and_gradient_bytes']
    total += sum(v['private_destination_bytes'] for v in buckets.values())
    total += max(v['retained_bytes']+v['peak_workspace_bytes'] for v in buckets.values())
    result = dict(frozen_bytes=old['frozen_bytes'], optimizer_and_gradient_bytes=old['optimizer_and_gradient_bytes'],
        per_bucket=buckets, estimated_device_bytes=math.ceil(total*1.25), safety_factor=1.25,
        includes_quadratic_FP32_attention=False, capacity_proven_by_estimate=False,
        all_layer_checkpoints_retained=True, attention_destinations_expire_at_completed_layer_boundaries=True,
        actual_complete_physical_peak='UNKNOWN', nonactivation_conservative_reserves_unchanged=True,
        activation_checkpoint_from_actual_observed_DAG=True,
        projection_destinations_from_actual_geometry=True,
        active_bucket_checkpoint_MAX_not_sum=True, no_L1_CB_as_DRAM_or_capacity_guard_bypass=True)
    if batch_size != 1:
        result.update(batch_size=batch_size, shared_frozen_and_optimizer_counted_once=True)
    return account_ordinal_update_memory(canonical,result)
