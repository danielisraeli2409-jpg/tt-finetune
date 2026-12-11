"""The materialized decoder entry has a distinct Original-TT rank context.

For safe-streamed, non-QK-normalized attention, the first backward receives
reported Q/K/V operands. Its frozen base projections are dead: only the three
A projections share the materialized normalized input. Later local replay
still requires the complete forward group. Never rewrite reported outputs or
borrow a model name, a fixed sequence length, or a different reference.
"""
from .streamed_memory import _destination_dram_bytes
from tt_finetune.kernels.interleaved_matmul_contract import (
    interleaved_matmul_k_phase, shared_lhs_projection_widths,
)


def materialized_entry_rank_plan(geometry, *, has_bias):
    if type(has_bias) is not bool:
        raise ValueError('entry rank replay requires actual uniform QKV bias metadata')
    if geometry.qk_norm:
        return None  # Its Q/K primal recomputation has a different live group.
    outputs=(geometry.query_features,geometry.kv_features,geometry.kv_features)
    widths=shared_lhs_projection_widths(output_features=outputs,
        logical_rank=geometry.logical_rank,scale=1.,base_has_bias=has_bias)
    reported_base,reported_rank=widths[0]
    entry_rank=3*geometry.logical_rank
    rows=getattr(geometry,'batch_size',1)*geometry.sequence_length
    phase=lambda width:interleaved_matmul_k_phase(rows=rows,
        reduction=geometry.hidden_features,columns=width)
    before,after=phase(reported_rank),phase(entry_rank)
    if before==after:
        return None  # Preserve existing owners, buffers and estimates exactly.
    buffers={}
    for role,features in zip(('q','k','v'),outputs,strict=True):
        buffers['backward.entry_rank.'+role+'.output']=(rows,features)
        buffers['backward.entry_rank.'+role+'.rank']=(rows,geometry.physical_rank)
    return dict(contract='original_safe_materialized_entry_three_A_rank_group_v1',
        reported_base_width=reported_base,reported_rank_width=reported_rank,
        backward_rank_width=entry_rank,reported_K_phase=before,backward_K_phase=after,
        buffer_shapes=buffers,reserved_bytes=sum(_destination_dram_bytes(s,'bfloat16') for s in buffers.values()),
        reported_QKV_and_attention_operands_NOT_rewritten=True,
        completed_backward_boundary_retires_private_buffers=True,numerical_accepted=False)


def replay_materialized_entry_ranks(layer, plan):
    """Replace only saved rank primals, with disjoint existing-program outputs."""
    from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_geometry_lora_projection_forward
    if layer.state.layer!=0 or layer._backward_state is None or not layer.compiled_replay_active:
        raise RuntimeError('entry rank replay requires the live decoder-entry replay lease')
    checkpoints,context,generation=layer._backward_state
    if generation!=layer.state.trainable_generation or layer.shape.qk_norm_epsilons is not None:
        raise RuntimeError('entry rank replay cannot change generation or QK-normalization contract')
    s=layer.shape;source=checkpoints['input_norm']
    for role in ('q','k','v'):
        w=layer.state.frozen[role+'_weight']
        a,b=layer.state.trainable[role+'_a'],layer.state.trainable[role+'_b']
        op=build_tt_lang_geometry_lora_projection_forward(tokens=getattr(s,'batch_size',1)*s.sequence_length,
            input_features=s.hidden_features,output_features=w.shape[0],logical_rank=s.logical_rank,
            scale=s.lora_scale,rank_k_tiles_per_phase=plan['backward_K_phase'],
            base_reduction_width=plan['reported_base_width'],has_bias=s.has_bias)
        prefix='backward.entry_rank.'+role
        # Existing forward rank/QKV destinations have live attention consumers.
        # Never overwrite them, even though only the new rank result is used.
        _,rank=op(source,w,a,b,*((layer.state.frozen[role+'_bias'][:1],) if s.has_bias else ()),
            layer._buffer(prefix+'.output',plan['buffer_shapes'][prefix+'.output']),
            layer._buffer(prefix+'.rank',plan['buffer_shapes'][prefix+'.rank']))
        checkpoints[role+'_h']=rank
