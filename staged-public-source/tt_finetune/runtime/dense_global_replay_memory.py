"""Physical owner/lifetime estimate for the *global* compiled dense replay.

The attention ledger is not a whole-engine estimate. This replay retains all
layer checkpoints across causal loss; it is not the distinct local safe replay.
Replace the identifiable logical adapter/six-hidden baseline terms with actual
packing and destination geometry. Serial loss, attention, projection and packed
update private phases are MAX, not SUM. This is still an estimate, not a measured
peak or permission to change the numerical owner, device budget or tensor aliases.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .dense_resident_replay_memory import CONTRACT as ATTENTION_CONTRACT
from .packed_update_memory import dense_packed_update_workspace
from .public_logits_loss_memory import PublicLogitsLossWorkspace

CONTRACT = 'global_compiled_replay_physical_update_loss_checkpoint_lifetimes_v1'
REPLAY_CONTRACTS = ('original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay')


def _bytes(shape, dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape), dtype, bank_count=8, alignment_bytes=64)


def _literal_saved_bytes(norm, rows, caller_batch_size=1):
    """Infer the actual typed caller's saved metadata on META, never weights.

    No owner is constructed, no model forward/autograd is invoked, and no TT
    module or tensor words are read. Frozen gamma/source aliases are accounted
    elsewhere. No equivalence between different norm callers is assumed.
    """
    from .dense_rms_norm_caller import DenseRMSNormCaller, _decode
    from .dense_centered_norm_caller import _OPS
    from .dense_native_rms_norm import _node_references
    caller = norm.native_caller
    if not isinstance(caller, DenseRMSNormCaller):
        raise ValueError('global branch replay requires its actual literal RMS caller')
    if type(caller_batch_size) is not int or caller_batch_size <= 0 or rows % caller_batch_size:
        raise ValueError('literal saved memory needs its actual divisible batch geometry')
    shape = (caller_batch_size, rows // caller_batch_size, caller.hidden_width)
    values = {0: torch.empty(shape, dtype=torch.bfloat16, device='meta'),
              1: torch.empty((caller.hidden_width,), dtype=torch.bfloat16, device='meta')}
    for node in caller.forward_nodes:
        values[node.output] = _OPS[node.operator](
            *(_decode(v, values, shape) for v in node.args),
            **{k: _decode(v, values, shape) for k, v in node.kwargs})
        if values[node.output].dtype != node.dtype:
            raise ValueError('global replay norm metadata changed the actual caller dtype')
    produced = {n.output for n in caller.backward_nodes}
    needed = set().union(*(_node_references(n) for n in caller.backward_nodes)) - produced - {2}
    # Match the literal owner's identity deduplication, not equal-value aliasing.
    saved = {id(values[i]): values[i] for i in needed if i not in (0, 1)}
    return sum(_bytes(v.shape, v.dtype) for v in saved.values())


def admit_global_replay_memory(canonical, selection, *, packed, plan, attention_memory):
    """Before device construction, bind an attention estimate to its real engine."""
    if selection.contract not in REPLAY_CONTRACTS or attention_memory is None:
        return attention_memory
    batch=packed.shape.batch_size
    if (attention_memory['contract'] != ATTENTION_CONTRACT or packed.canonical is not canonical
            or type(batch) is not int or batch<=0
            or any(type(b) is not int or b!=batch for b in
                (selection.batch_size,plan.batch_size,attention_memory.get('physical_batch_size')))
            or plan.architecture.dtype != 'bfloat16'):
        raise ValueError('global replay memory requires its actual BF16 matching packed/plan/attention batch authority')
    logical = sum(v.numel() for v in canonical.logical_state().values())
    if logical != plan.lora_parameter_count:
        raise ValueError('global replay cannot subtract an unidentified architectural adapter baseline')
    logical_credit = logical * 12
    hidden_credit = plan.hidden_checkpoint_baseline_bytes
    frozen = plan.estimated_device_bytes - logical_credit - hidden_credit
    if frozen != plan.estimated_base_parameter_count * 2 or frozen <= 0:
        raise ValueError('global replay cannot replace an unidentified baseline memory term')
    update = dense_packed_update_workspace(packed).provenance()
    buckets = selection.physical_sequence_buckets
    if not buckets or packed.shape.sequence_length not in buckets:
        raise ValueError('global replay needs the actual selected physical buckets')
    persistent = checkpoint = 0
    bucket_ledgers = {}
    for sequence in buckets:
        rows=batch*sequence
        cache = norm_saved = projection_private = 0
        for index, layer in enumerate(canonical.layers):
            d = canonical.architecture.for_layer(index)
            for p in layer.projections:
                out, inp = p.weight_out_in.shape
                rank = (p.logical_rank + 31) // 32 * 32
                # Actual DenseProjectionOwner DPS output/rank/dx/dA/dB caches.
                # Sources/gate/up are references to these, not extra copies.
                cache += sum(_bytes(s) for s in ((rows, out), (rows, rank),
                    (rows, inp), tuple(p.lora_a.shape), tuple(p.lora_b.shape)))
                # Same conservative linear projection-private width allowance
                # as streamed admission, ONE serial role/layer, not all layers.
                projection_private = max(projection_private,
                    _bytes((rows, 6*inp + 6*out + 3*rank))
                    + _bytes(p.lora_a.shape) + _bytes(p.lora_b.shape))
            cache += _bytes((rows, d.intermediate_size))  # replay.product
            cache += _bytes((2*rows, d.intermediate_size))  # activation_pair chunks
            cache += 2*_bytes((rows, d.hidden_size))  # actual residual destinations
            if selection.contract == REPLAY_CONTRACTS[0]:
                norm_saved += sum(_literal_saved_bytes(n, rows, batch)
                    for n in (layer.input_norm, layer.post_norm, layer.query_norm, layer.key_norm))
            else:
                # Actual non-affine norm checkpoints: source, centered, rstd.
                norm_saved += 2*(2*_bytes((batch, sequence, d.hidden_size), torch.float32)
                    + _bytes((batch, sequence, 1), torch.float32))
        attention = attention_memory['attention_workspaces'][sequence]
        attention_saved = sum(v['active_checkpoint_reserve_bytes'] for v in attention)
        serial_attention = max(v['persistent_destination_reserve_bytes']
            + v['serial_conversion_MAX_not_SUM_bytes'] for v in attention)
        # Literal public_logits BF16 CE retains the prefix mask, arange and
        # TTNN's batch/row reshape mapping tables across steps. The tables are
        # uint32 metadata, NOT quadratic attention or a new numerical owner.
        # Keep the existing seven-plane serial private allowance unchanged.
        # Norm/top-gradient is linear, not vocabulary x hidden x sequence.
        loss_workspace = PublicLogitsLossWorkspace(batch, sequence, canonical.architecture.vocabulary_size)
        plane = loss_workspace.plane_bytes
        cache += loss_workspace.persistent_bytes
        loss_private = 7*plane + 16*rows*canonical.architecture.hidden_size + 16*rows
        saved = norm_saved + attention_saved
        phases = dict(replay=saved+max(serial_attention, projection_private),
            causal_loss=saved+loss_private,
            backward=saved+max(serial_attention, projection_private)+update['raw_gradient_bytes'],
            packed_update=update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes'])
        # Buckets retain their non-attention DPS caches; only the active bucket
        # holds a checkpoint bank/private phase. No forced donation/alias credit.
        persistent += cache
        checkpoint = max(checkpoint, max(phases.values()))
        bucket_ledgers[sequence] = dict(persistent_nonattention_destination_bytes=cache,
            **(dict(physical_batch_size=batch,projection_and_norm_rows=rows) if batch!=1 else {}),
            actual_literal_norm_saved_bytes=norm_saved, attention_saved_bytes=attention_saved,
            serial_attention_bytes=serial_attention, serial_projection_private_bytes=projection_private,
            public_loss_private_bytes=loss_private, public_loss_cached_workspaces=loss_workspace.provenance(),
            phase_bytes=phases)
    # Refreshed adapter matrices are kept by projections across step boundaries.
    refreshed = len(buckets)*sum(_bytes(r.physical_shape) for r in packed.regions)
    common = (frozen + update['persistent_buffer_reserve_bytes'] + refreshed
        + persistent + attention_memory['bucket_private_frozen_position_bytes'])
    total = common + checkpoint
    if estimated_memory_rejected(total,attention_memory['budget_bytes']):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: global replay physical owner estimate exceeds budget; NOT measured hardware capacity')
    return dict(attention_memory, contract=CONTRACT, attention_workspace_contract=ATTENTION_CONTRACT,
        estimated_device_bytes=total, prior_attention_only_estimated_device_bytes=attention_memory['estimated_device_bytes'],
        attention_reserve_safety_factor=None, additional_attention_reserve_bytes=None,
        former_attention_only_allowance_NOT_a_component_of_new_total=True,
        logical_adapter_baseline_replaced_bytes=logical_credit,
        six_hidden_baseline_replaced_bytes=hidden_credit, unchanged_frozen_baseline_bytes=frozen,
        packed_update_workspace=update, refreshed_adapter_matrix_reserve_bytes=refreshed,
        persistent_nonattention_destination_bytes=persistent, physical_bucket_engine_ledgers=bucket_ledgers,
        common_persistent_bytes=common, serial_active_phase_MAX_not_SUM_bytes=checkpoint,
        global_replay_all_layer_checkpoints_NOT_local_replay=True,
        original_dense_baseline_and_budget_NOT_reduced_or_increased=False,
        base_terms_replaced_NOT_double_counted=True, device_budget_unchanged=True,
        independent_full_engine_physical_peak='UNKNOWN', numerical_programs_and_lifetimes_UNCHANGED=True)
