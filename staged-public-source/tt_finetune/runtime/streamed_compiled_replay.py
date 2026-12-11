"""Instance-owned original compiled-TT sequential RMS/GQA replay contract.

Reported SDK loss-forward is distinct from backward rematerialization. Reuse
existing numerical owners, one optimizer and one live checkpoint generation;
never overwrite reported hidden with replay DPS writes. Numerical construction
admission is NOT model/lifecycle acceptance or bounded long-sequence support.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import math
import weakref

import torch

CONTRACT = 'original_compiled_tt_streamed_rms_gqa_replay_v1'
HEAD_RMS_CONTRACT = 'original_compiled_tt_streamed_head_rms_gqa_replay_v1'
SAFE_STREAMED_CONTRACT = 'original_tt_safe_streamed_rms_gqa_local_replay_v1'
HEAD_RMS_SAFE_STREAMED_CONTRACT = 'original_tt_safe_streamed_head_rms_gqa_local_replay_v1'
SAFE_STREAMED_CONTRACTS = (SAFE_STREAMED_CONTRACT, HEAD_RMS_SAFE_STREAMED_CONTRACT)
ORIGINAL_COMPILED_CONTRACTS = (CONTRACT, HEAD_RMS_CONTRACT, *SAFE_STREAMED_CONTRACTS)


_retained_replay_source = ContextVar("retained_replay_source", default=False)


@contextmanager
def retained_replay_source_scope():
    """Emit the original complete replay ABI for Native compiler input."""
    token = _retained_replay_source.set(True)
    try:
        yield
    finally:
        _retained_replay_source.reset(token)


def requires_complete_source_replay(contract, batch_size):
    # The compiler's existing retained-prefix and adjacent-backward passes
    # match the complete safe-streamed owner. Eager Layerwise may omit the
    # unused forward tail or alias the unit gradient at its own boundary.
    return (_retained_replay_source.get()
            and contract == SAFE_STREAMED_CONTRACT and batch_size == 1)


def is_safe_streamed_contract(contract):
    return contract in SAFE_STREAMED_CONTRACTS


def original_attention_family_for_plan(plan, *, requested_backend='auto'):
    """Mirror the actual separate-QKV reference installer, not model names.

    Its configured plan selects the reference implementation; actual physical
    buckets separately select native geometry. An S128 physical bucket inside
    a long configured streamed plan still has the safe-streamed reference.
    """
    if requested_backend not in ('auto','safe','native'):
        raise ValueError('unknown reference attention backend')
    if plan.sequence_length > 128 and plan.architecture.qkv_projection_layout == 'separate':
        selected=plan.selection('attention').implementation
        if selected == 'safe_streamed_causal' or (selected == 'native_streamed_causal' and requested_backend == 'safe'):
            return 'safe_streamed'
        if selected == 'native_streamed_causal':
            raise ValueError('original-TT native-experimental streamed adjoint is a different unrepresented contract')
    return None


def is_original_compiled_contract(contract):
    return contract in ORIGINAL_COMPILED_CONTRACTS


def bounded_streamed_batch_contract(contract):
    """Batch construction needs an actual fixed-tile owner, not a label alone."""
    if not is_original_compiled_contract(contract):
        return False
    if is_safe_streamed_contract(contract):
        from .streamed_safe_attention import SafeStreamedFP32Adjoint
        from .streamed_two_axis_safe_attention import safe_attention_adjoint_class, TwoAxisSafeStreamedFP32Adjoint
        return safe_attention_adjoint_class(SafeStreamedFP32Adjoint) is TwoAxisSafeStreamedFP32Adjoint
    from .streamed_two_axis_compiled_attention import configured_streamed_compiled_memory_policy, CANDIDATE_POLICY
    return configured_streamed_compiled_memory_policy() == CANDIDATE_POLICY


def original_contract_norms(contract):
    if contract in (CONTRACT, SAFE_STREAMED_CONTRACT):
        return ('input', 'post')
    if contract in (HEAD_RMS_CONTRACT, HEAD_RMS_SAFE_STREAMED_CONTRACT):
        return ('input', 'post', 'q', 'k')
    raise ValueError('unknown streamed numerical contract')


def represented_shape(shape, *, contract=CONTRACT, allow_wide_rank=False,
        allow_tiled_sequence=False, allow_batch=False, allow_nonunit_scale=False,allow_partial_targets=False):
    if (not is_original_compiled_contract(contract) or type(allow_wide_rank) is not bool
            or type(allow_tiled_sequence) is not bool or type(allow_batch) is not bool
            or type(allow_nonunit_scale) is not bool or type(allow_partial_targets)is not bool):
        return False
    # AUTO keeps its historical R8 admission. Explicit Original-TT selection
    # may use the same owners at any represented logical/physical rank; rank
    # padding is storage geometry, never a widened logical contraction.
    if allow_wide_rank:
        from .physical_geometry import RankGeometry
        if type(shape.logical_rank) is not int or shape.logical_rank <= 0:
            return False
        rank_represented = shape.physical_rank == RankGeometry(shape.logical_rank).physical_rank
    else:
        rank_represented = shape.logical_rank == 8 and shape.physical_rank == 32
    # Historical AUTO/direct callers retain S128. An explicit contract may use
    # the existing tiled owners at an actual single-bucket S; the complete-GQA
    # worker bound below and the separate physical memory ledger still apply.
    sequence_represented = (type(shape.sequence_length) is int
        and shape.sequence_length >= 128 and shape.sequence_length % 32 == 0
        if allow_tiled_sequence else shape.sequence_length == 128)
    # Explicit Original-TT owners already pass the actual scalar through the
    # projection/grouping and backward contracts. AUTO/direct legacy admission
    # keeps unity scale; this opt-in changes no projection arithmetic.
    scale_represented = shape.lora_scale == 1.
    if allow_nonunit_scale:
        scale_represented = (type(shape.lora_scale) in (int, float)
            and math.isfinite(shape.lora_scale) and shape.lora_scale > 0)
    epsilons = shape.qk_norm_epsilons
    if contract in (CONTRACT, SAFE_STREAMED_CONTRACT):
        if epsilons is not None:
            return False
    elif (type(epsilons) is not tuple or len(epsilons) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in epsilons)):
        return False
    if type(shape.layers) is not int or shape.layers <= 0:
        return False
    from .packed_state import layer_lora_roles
    try:
        role_masks=tuple(layer_lora_roles(shape,i)for i in range(shape.layers))
    except (ValueError,TypeError,AttributeError):
        return False
    topology_represented=(allow_partial_targets or all(
        row==('q','k','v','o','gate','up','down')for row in role_masks))
    return (all(type(v) is int and v > 0 for v in (shape.batch_size,shape.sequence_length,
            shape.layers,shape.logical_rank,shape.physical_rank,shape.query_heads,shape.kv_heads,shape.head_dim))
        and (allow_batch or shape.batch_size == 1) and sequence_represented
        and rank_represented and scale_represented
        and shape.head_dim in (64,128) and shape.norm_kind == 'rms_norm'
        and type(shape.has_bias) is bool
        and shape.query_heads >= shape.kv_heads > 0 and shape.query_heads % shape.kv_heads == 0
        # Only the old full-sequence owner assigns a complete GQA group to
        # resident workers. The distinct safe owner uses serial query blocks
        # and TTNN's actual 4D matmul resource scheduling instead. Its memory
        # ledger remains mandatory before any upload; this is not capacity
        # acceptance or a bypass for the old owner.
        and (is_safe_streamed_contract(contract)
            or (shape.query_heads//shape.kv_heads)*(shape.sequence_length//32) <= 110)
        and shape.rotary_dimension in (None,shape.head_dim)
        and shape.attention_scale == shape.head_dim**-.5
        and topology_represented
        and all(shape.position_mode(i) in ('split_half_rope','none') for i in range(shape.layers)))


def position_qk(query,key,cosine,sine,*,position_mode,positioned_qk=None):
    """Keep actual position semantics, including byte-preserving absent RoPE."""
    if position_mode == 'none':
        if positioned_qk is not None:
            raise ValueError('NoPE has no borrowed rotary position operands')
        if cosine is not None or sine is not None:
            raise ValueError('NoPE replay requires absent tables, not identity RoPE')
        return query.transpose(1,2),key.transpose(1,2),None,None
    if position_mode != 'split_half_rope':
        raise ValueError('unrepresented compiled replay position mode')
    from tt_finetune.kernels.native_composed_attention_autograd import rotate_half
    tokens,dim=query.shape[1],query.shape[-1]
    if tuple(cosine.shape)in((tokens,dim),(1,tokens,dim)):
        cosine=cosine.reshape(1,1,tokens,dim);sine=sine.reshape(1,1,tokens,dim)
    elif tuple(cosine.shape)==(query.shape[0],tokens,dim)and sine.shape==cosine.shape:
        cosine=cosine.unsqueeze(1);sine=sine.unsqueeze(1)
    else:raise ValueError('Rotary tables differ from actual batch/sequence geometry')
    q,k=query.transpose(1,2),key.transpose(1,2)
    if positioned_qk is not None:
        if (not isinstance(positioned_qk,tuple) or len(positioned_qk)!=2
                or any(not isinstance(actual,torch.Tensor) or actual.shape!=expected.shape
                    or actual.dtype!=expected.dtype or actual.device!=expected.device
                    for actual,expected in zip(positioned_qk,(q,k)))):
            raise ValueError('borrowed positioned Q/K changed actual shape, dtype or device')
        # The batch owner performed RoPE once with the actual batch geometry.
        # Repositioning B1 slices would select a different rounding contract.
        return *positioned_qk,cosine,sine
    q=q*cosine+rotate_half(q)*sine;k=k*cosine+rotate_half(k)*sine
    return q,k,cosine,sine


@dataclass(frozen=True)
class StreamedNumericalSelection:
    contract: str | None
    physical_sequence_buckets: tuple[int,...]
    additional_reserved_bytes: int = 0
    requested_family: str = 'auto'
    query_chunk_tokens: int | None = None
    layerwise_local_replay: bool = False
    replay_memory_schedule: str | None = None
    bucket_replay_reservations: tuple[tuple[int, int], ...] = ()

    def provenance(self):
        value = dict(contract=self.contract,physical_sequence_buckets=list(self.physical_sequence_buckets),
            additional_reserved_bytes=self.additional_reserved_bytes,
            replay_memory_schedule=self.replay_memory_schedule,
            requested_family=self.requested_family,
            selection_is_NOT_model_numerical_acceptance=True,numerical_accepted=False,
            lifecycle_accepted=False,bounded_long_sequence_accepted=False,
            reference_family=('unmodified_original_compiled_TT_sequential_per_head_RMS_GQA'
                if self.contract == HEAD_RMS_CONTRACT else
                'unmodified_original_compiled_TT_sequential_RMS_GQA' if self.contract else 'existing_streamed_owner'))
        if is_safe_streamed_contract(self.contract):
            value.update(reference_family='unmodified_original_TT_safe_streamed_FP32_query_chunks',
                query_chunk_tokens=self.query_chunk_tokens,FP32_GQA_before_final_BF16_pack=True,
                SDK_forward_scalar_contract='actual_scale_not_split_root_product',
                layerwise_local_replay=self.layerwise_local_replay,
                expanded_replay_checkpoints_overlap_causal_loss=False)
        return value


def select_streamed_numerical_contract(packed,*,device,physical_sequences,numerical_family='auto',
        reference_attention_family=None,reference_query_chunk_tokens=128):
    # Keep historical AUTO/legacy bytes. Head-normalized replay is a DISTINCT,
    # explicitly requested family, not a silent replacement of old acceptance.
    if numerical_family not in ('auto', 'legacy', 'original_tt'):
        raise ValueError('unknown streamed numerical family')
    if not physical_sequences or any(type(v) is not int or v <= 0 or v % 32 for v in physical_sequences):
        raise ValueError('numerical selection requires actual tiled physical sequences')
    buckets=tuple(sorted(set(physical_sequences)))
    if numerical_family == 'legacy':
        return StreamedNumericalSelection(None,buckets,requested_family=numerical_family)
    contract = (HEAD_RMS_CONTRACT if numerical_family == 'original_tt'
        and packed.shape.qk_norm_epsilons is not None else CONTRACT)
    if reference_attention_family not in (None,'safe_streamed'):
        raise ValueError('unrepresented original reference attention family')
    if numerical_family == 'original_tt' and reference_attention_family == 'safe_streamed':
        if type(reference_query_chunk_tokens) is not int or reference_query_chunk_tokens != 128:
            raise ValueError('safe-streamed native owner currently represents the explicit query128 reference contract only')
        contract = (HEAD_RMS_SAFE_STREAMED_CONTRACT if packed.shape.qk_norm_epsilons is not None else SAFE_STREAMED_CONTRACT)
    if (torch.device(device).type != 'xla'
            or (packed.shape.sequence_length not in buckets if numerical_family == 'original_tt' else buckets != (128,))
            or not represented_shape(packed.shape,contract=contract,
                allow_wide_rank=numerical_family == 'original_tt',
                allow_tiled_sequence=numerical_family == 'original_tt',
                allow_nonunit_scale=numerical_family == 'original_tt',allow_partial_targets=numerical_family=='original_tt',
                allow_batch=(numerical_family == 'original_tt'
                    and (packed.shape.batch_size == 1 or bounded_streamed_batch_contract(contract))))):
        if numerical_family == 'original_tt':
            raise ValueError('explicit original-TT numerical family does not represent actual geometry')
        return StreamedNumericalSelection(None,buckets,requested_family=numerical_family)
    from .streamed_memory import StreamedStorageGeometry
    g=StreamedStorageGeometry.from_packed(packed)
    selections=[]
    for sequence in buckets:
        shape=packed.shape if sequence==packed.shape.sequence_length else replace(packed.shape,sequence_length=sequence)
        if not represented_shape(shape,contract=contract,allow_wide_rank=numerical_family=='original_tt',
                allow_tiled_sequence=numerical_family=='original_tt',allow_nonunit_scale=numerical_family=='original_tt',allow_partial_targets=numerical_family=='original_tt',
                allow_batch=numerical_family=='original_tt' and (shape.batch_size==1 or bounded_streamed_batch_contract(contract))):
            raise ValueError('explicit original-TT numerical family does not represent actual geometry')
        selections.append(streamed_numerical_memory_selection(g if sequence==packed.shape.sequence_length else replace(g,sequence_length=sequence),contract,buckets,
            numerical_family=numerical_family,reference_query_chunk_tokens=reference_query_chunk_tokens,
            base_has_bias=packed.shape.has_bias))
    # Count private replay owners for every cached geometry; frozen/AdamW
    # remain in the canonical ledger. This is a conservative reservation,
    # not an assertion that mutually exclusive attention scratch overlaps.
    reservations = tuple((sequence, item.additional_reserved_bytes)
                         for sequence, item in zip(buckets, selections, strict=True))
    return replace(selections[0], additional_reserved_bytes=sum(size for _, size in reservations),
                   bucket_replay_reservations=reservations)



def streamed_numerical_memory_selection(g,contract,buckets,*,numerical_family,
        reference_query_chunk_tokens=128,base_has_bias=False):
    """One reservation formula for predicted and actual selected replay owners.

    The caller must separately establish the numerical/semantic selection.
    Static descriptor prediction never substitutes for actual packed-state
    validation; the device factory still owns the final pre-upload guard.
    """
    if not is_original_compiled_contract(contract):
        raise ValueError('replay memory requires an explicit represented numerical contract')
    s,q,k,d=g.sequence_length,g.query_features,g.kv_features,g.head_dimension
    # The ordinary streamed ledger already owns one forward/backward bank.
    # Reserve the SECOND forward bank, all-layer P plus two private score/P
    # copies, mask, scaled vectors/PV conversion and native adjoint arenas.
    # Conservative source-derived reservation, NOT measured capacity proof.
    extra=(g.layers*g.destination_bytes(include_backward=False)
        +g.layers*(3*4*(q//d)*s*s+4*s*s+4*s*(4*q+k)+4*s*(q+2*k)))
    bounded_compiled_replay = False
    if not is_safe_streamed_contract(contract):
        from .streamed_two_axis_compiled_attention import (
            configured_streamed_compiled_memory_policy, streamed_compiled_linear_reservation)
        if configured_streamed_compiled_memory_policy() == 'two_axis_native_loop_candidate':
            extra = streamed_compiled_linear_reservation(g)
            bounded_compiled_replay = True
    if is_safe_streamed_contract(contract):
        from .streamed_two_axis_safe_attention import safe_streamed_workspace_class
        workspace=safe_streamed_workspace_class()(s,q//d,k//d,d,reference_query_chunk_tokens)
        # One private replay-forward bank and per-layer persistent destinations
        # remain live. The actual chain retires one layer's FP32 temporaries
        # before the next backward layer starts. No all-layer quadratic P bank
        # exists in this distinct owner. Keep the base ledger and budget gate.
        # The actual two-axis owner publishes its scratch ONLY under
        # backward.*; the existing completed-layer boundary retires it.
        # Legacy query-only destinations keep their historical conservative
        # reservation. The bounded owner uses completed reported-root handoff:
        # actual reported inputs/final hidden survive, not a second full bank.
        workspace_layers=getattr(workspace,'simultaneous_workspace_layers',g.layers)
        from .streamed_memory import reported_replay_survivor_bytes
        reported = (reported_replay_survivor_bytes(g)
            if getattr(workspace,'simultaneous_workspace_layers',None) == 1
            else g.layers*g.destination_bytes(include_backward=False))
        from .streamed_batch_attention import batch_attention_transport_bytes
        extra=(reported
            +workspace_layers*getattr(g,'batch_size',1)*(workspace.destination_bytes+workspace.persistent_mask_bytes)
            +workspace.transient_bytes+batch_attention_transport_bytes(g))
        if contract==SAFE_STREAMED_CONTRACT and getattr(workspace,'simultaneous_workspace_layers',None)==1:
            from .streamed_entry_rank_replay import materialized_entry_rank_plan
            entry=materialized_entry_rank_plan(g,has_bias=base_has_bias)
            if entry is not None:extra+=entry['reserved_bytes']
    if contract in (HEAD_RMS_CONTRACT, HEAD_RMS_SAFE_STREAMED_CONTRACT):
        # Expanded FP32 RMS derivative state is backward.* scratch. The
        # bounded ordinary owner retires it with the completed parent layer;
        # BF16 all-layer norm inputs/outputs remain in the ordinary ledger.
        # Unknown/legacy and the distinct safe contract keep their allowances.
        norm_layers = 1 if bounded_compiled_replay else g.layers
        extra += 8*norm_layers*getattr(g,'batch_size',1)*s*(q+k)
    # Existing full-sequence/AUTO reservations above stay byte-for-byte the
    # same. Safe-streamed uses its explicit phase/shape lifetime reservation;
    # neither estimate by itself establishes physical fit or numerical support.
    schedule = None
    if (is_safe_streamed_contract(contract) and reference_query_chunk_tokens == 128
            and getattr(workspace,'simultaneous_workspace_layers',None) == 1):
        from .streamed_memory_admission import PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
        schedule = PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
    return StreamedNumericalSelection(contract,buckets,extra,numerical_family,
        reference_query_chunk_tokens if is_safe_streamed_contract(contract) else None,
        is_safe_streamed_contract(contract),schedule)


def retire_reported_checkpoints(engine):
    if (engine._pending_shape is None or engine._pending_gradients is not None
            or not engine.chain._pending or engine.chain._failed):
        raise RuntimeError('compiled replay needs one healthy unchanged reported forward')
    for layer in engine.chain.layers:
        if (layer._backward_state is None
                or layer._backward_state[2] != layer.state.trainable_generation):
            raise RuntimeError('compiled replay lost the reported parameter generation')
    for layer in engine.chain.layers:layer._backward_state=None
    engine.chain._pending=False


def validate_streamed_chain_idle(chain):
    if getattr(chain,'_pending',False) or getattr(chain,'_failed',False):
        raise RuntimeError('physical geometry requires a healthy idle chain')
    for layer in getattr(chain,'layers',()):
        attention=getattr(layer,'compiled_attention',None)
        delegates=getattr(attention,'owners',())
        delegates=delegates.values() if isinstance(delegates,dict) else delegates
        if (getattr(layer,'_backward_state',None) is not None or getattr(layer,'compiled_replay_active',False)
                or any(getattr(a,'pending',None) is not None or getattr(a,'failed',False)
                       for a in (attention,*delegates))):
            raise RuntimeError('physical geometry has a pending backward or attention lease')


class StreamedCompiledReplay:
    def __init__(self,engine,*,chain=None):
        chain=engine.chain if chain is None else chain
        view=getattr(chain,'packed',engine.packed)
        # Preserve the original constructor protocol for existing direct
        # owners. Production engines always carry an explicit contract; an
        # explicit None/unknown value must still fail closed.
        self.contract=getattr(engine,'numerical_contract',CONTRACT)
        if (not represented_shape(view.shape,contract=self.contract,
                allow_wide_rank=hasattr(engine,'numerical_contract'),
                allow_tiled_sequence=hasattr(engine,'numerical_contract'),
                allow_nonunit_scale=hasattr(engine,'numerical_contract'),allow_partial_targets=hasattr(engine,'numerical_contract'),
                allow_batch=(hasattr(engine,'numerical_contract')
                    and (view.shape.batch_size == 1 or bounded_streamed_batch_contract(self.contract))))
                or engine.device.type != 'xla'):
            raise ValueError('unrepresented original streamed replay geometry')
        self.engine=weakref.proxy(engine)
        self._engine_ref=weakref.ref(engine)
        self.chain=chain
        self.ready=False
        self.destinations_active=False
        self.generation_handoffs=[]
        # This contract rematerializes each layer from its actual reported
        # input, never from another replay output. Expand only the layer about
        # to consume backward, AFTER loss/top-gradient materialization.
        self.layerwise_local_replay=is_safe_streamed_contract(self.contract)
        self._local_replay=None
        self.entry_rank_replay=None
        if self.contract==SAFE_STREAMED_CONTRACT:
            from .streamed_two_axis_safe_attention import safe_streamed_workspace_class
            if getattr(safe_streamed_workspace_class(),'simultaneous_workspace_layers',None)==1:
                from .streamed_memory import StreamedStorageGeometry
                from .streamed_entry_rank_replay import materialized_entry_rank_plan
                self.entry_rank_replay=materialized_entry_rank_plan(
                    replace(StreamedStorageGeometry.from_packed(engine.packed),
                        batch_size=view.shape.batch_size,sequence_length=view.shape.sequence_length),
                    has_bias=engine.packed.shape.has_bias)
        # Validate every semantic edge before assigning either destination bank.
        for index,layer in enumerate(chain.layers):
            if layer.position_mode != view.shape.position_mode(index):
                raise ValueError('compiled replay layer position semantics changed')
            if layer.position_mode == 'none':
                if layer.cosine is not None or layer.sine is not None:
                    raise ValueError('NoPE replay requires absent position operands')
            elif (layer.cosine is None or layer.sine is None
                    or layer.cosine.dtype != torch.bfloat16 or layer.sine.dtype != torch.bfloat16):
                raise ValueError('compiled replay requires actual full BF16 position tables')
        for layer in chain.layers:
            layer._compiled_reported_buffers=layer._buffers
            layer._compiled_replay_buffers={}
        self.compact_reported_forward = False
        if self.layerwise_local_replay:
            from .streamed_two_axis_safe_attention import safe_streamed_workspace_class
            self.compact_reported_forward = (
                getattr(safe_streamed_workspace_class(), 'simultaneous_workspace_layers', None) == 1)
        for layer in chain.layers:
            layer._compact_reported_forward = self.compact_reported_forward
            layer._reported_compacted_generation = None
            layer._reported_forward_retirements = 0

    def _active_engine(self):
        engine=self._engine_ref()
        if (engine is None or engine.chain is not self.chain
                or getattr(engine,'_streamed_compiled_replay_owner',self) is not self):
            raise RuntimeError('compiled replay is not the selected actual engine/geometry owner')
        return engine

    def validate_geometry_idle(self,*,require_retired_buffers=False):
        engine=self._engine_ref()
        if (engine is None or self._local_replay is not None
                or engine._pending_shape is not None or engine._pending_gradients is not None):
            raise RuntimeError('compiled replay geometry has an unfinished training generation')
        validate_streamed_chain_idle(self.chain)
        if require_retired_buffers and any(layer._compiled_reported_buffers or layer._compiled_replay_buffers
                                          for layer in self.chain.layers):
            raise RuntimeError('geometry switch requires completed retirement of private replay buffers')

    def select_reported_destinations(self):
        e=self._active_engine()
        if (e._pending_shape is not None or e._pending_gradients is not None
                or e.chain._pending or e.chain._failed
                or any(layer._backward_state is not None for layer in e.chain.layers)):
            raise RuntimeError('finish the complete healthy step before switching replay destinations')
        if self.destinations_active:
            for layer in e.chain.layers:layer._buffers=layer._compiled_reported_buffers
            self.destinations_active=False

    def begin_reported_forward(self):
        self.select_reported_destinations()
        self.ready=False
        for layer in self._active_engine().chain.layers:
            layer._reported_compacted_generation = None

    @torch.no_grad()
    def recompute_hidden(self,hidden):
        e=self._active_engine()
        if (self.ready or tuple(hidden.shape) != e._pending_shape
                or hidden.device != e.device or hidden.dtype != e.optimizer_state.dtype):
            raise RuntimeError('compiled replay reentry or changed physical input')
        optimizer=e.optimizer_state
        local_inputs=reported_final=None
        retained_checkpoints={}
        # Legacy direct owners use the constructor's original default family.
        # Explicit production owners always carry their validated contract.
        if is_safe_streamed_contract(getattr(self,'contract',CONTRACT)):
            # The custom safe-streamed reference preserves each actual layer
            # input and the final normalization's forward input. Its backward
            # rematerializes arithmetic LOCALLY; do not feed one recomputed
            # layer output into the next layer's backward checkpoint.
            if not e.chain.layers or any(layer._backward_state is None for layer in e.chain.layers):
                raise RuntimeError('safe-streamed local replay lost its reported checkpoint')
            if getattr(self, 'compact_reported_forward', False):
                from .streamed_checkpoint_retention import retention_plan, retained_groups, retained_leaves
                retention = retention_plan()
                retained = set(retention["layers"]) if retention is not None else set()
                for index, layer in enumerate(e.chain.layers):
                    checkpoints, context, generation = layer._backward_state
                    expected = {'input', 'output'}
                    leaves = retained_leaves(index) if index in retained else ()
                    expected.update(leaves)
                    if (set(checkpoints) != expected or (context is not None) != ("attention" in retained_groups(index))
                            or layer._buffers or generation != layer.state.trainable_generation
                            or layer._reported_compacted_generation != generation):
                        raise RuntimeError('safe-streamed replay lost its completed compact reported lease')
                    if index in retained:
                        # The next layer input and final norm already own the reported outputs.
                        retained_checkpoints[index] = (
                            {name: checkpoints[name] for name in ('input', *leaves)}, context, generation,
                        )
            local_inputs=tuple(layer._backward_state[0]['input'] for layer in e.chain.layers)
            reported_final=e.chain.layers[-1]._backward_state[0]['output']
        # Every reported layer has already crossed the synchronous forward
        # boundary. Validate all banks before changing any checkpoint/root.
        # The safe family retains its actual inputs/final hidden above; other
        # reported intermediates have no backward consumer after this handoff.
        if any(layer._buffers is not layer._compiled_reported_buffers or layer.compiled_replay_active
                or layer._compiled_reported_buffers is layer._compiled_replay_buffers
                or getattr(getattr(layer, 'compiled_attention', None), 'pending', None) is not None
                for layer in e.chain.layers):
            raise RuntimeError('compiled replay requires distinct current reported destination banks')
        retire_reported_checkpoints(e)
        from .streamed_layer_chain import _retire_completed_forward_destinations
        retired_reported = [_retire_completed_forward_destinations(layer) for layer in e.chain.layers]
        if getattr(self,'layerwise_local_replay',False):
            assert local_inputs is not None and reported_final is not None
            for layer in e.chain.layers:layer._buffers=layer._compiled_replay_buffers
            generations=tuple(layer.state.trainable_generation for layer in e.chain.layers)
            self._local_replay=dict(inputs=list(local_inputs),optimizer=optimizer,
                generations=generations,next_layer=len(e.chain.layers)-1,
                retained_checkpoints=retained_checkpoints)
            self.destinations_active=True
            e.chain._pending=True
            self.ready=True
            self.generation_handoffs.append(dict(one_optimizer_authority=True,
                one_active_checkpoint_set=True,reported_hidden_destination_NOT_overwritten=True,
                reported_destination_cache_roots_retired_after_handoff=True,
                retired_reported_destination_counts=[len(names) for names in retired_reported],
                generations=list(generations),local_replay_from_each_reported_layer_input=True,
                final_norm_backward_uses_reported_forward_hidden=True,
                replay_outputs_NOT_propagated_between_layers=True,
                rematerialization_schedule='one_layer_at_reverse_backward_boundary',
                expanded_replay_checkpoints_overlap_causal_loss=bool(retained_checkpoints),
                retained_reported_layer_order=[],
                rematerialized_layer_order=[]))
            return reported_final.reshape(e._pending_shape)
        for layer in e.chain.layers:
            layer._buffers=layer._compiled_replay_buffers
            layer.compiled_replay_active=True
        self.destinations_active=True
        expected=(getattr(e.chain.packed.shape,'batch_size',1)*e.chain.packed.shape.sequence_length,
            e.packed.shape.hidden_features)
        try:
            rows=e.packed.trainable_pages.shape[0]
            if local_inputs is None:
                replay=e.chain.forward_hidden(hidden.reshape(expected),optimizer[:rows])
            else:
                from .streamed_layer_chain import rebind_streamed_layer
                e.chain._pending=True
                for layer,source in zip(e.chain.layers,local_inputs,strict=True):
                    result=layer.forward(source,save_backward=True)
                    rebind_streamed_layer(layer,e.chain._boundary,(result,))
                replay=reported_final
            if e.optimizer_state is not optimizer:
                raise RuntimeError('optimizer authority changed during original replay')
            self.ready=True
            self.generation_handoffs.append(dict(one_optimizer_authority=True,
                one_active_checkpoint_set=True,reported_hidden_destination_NOT_overwritten=True,
                reported_destination_cache_roots_retired_after_handoff=True,
                retired_reported_destination_counts=[len(names) for names in retired_reported],
                generations=[layer.state.trainable_generation for layer in e.chain.layers]))
            if local_inputs is not None:
                self.generation_handoffs[-1].update(local_replay_from_each_reported_layer_input=True,
                    final_norm_backward_uses_reported_forward_hidden=True,
                    replay_outputs_NOT_propagated_between_layers=True)
            return replay.reshape(e._pending_shape)
        except Exception:
            e.chain._failed=True
            raise
        finally:
            for layer in e.chain.layers:layer.compiled_replay_active=False

    @torch.no_grad()
    def materialize_local_layer(self,index):
        """Recreate one literal local forward, with the original parameter lease."""
        e=self._active_engine();state=self._local_replay
        if (state is None or not self.ready or not e.chain._pending or e.chain._failed
                or type(index) is not int or index != state['next_layer']
                or not 0 <= index < len(e.chain.layers)
                or e.optimizer_state is not state['optimizer']
                or tuple(l.state.trainable_generation for l in e.chain.layers)!=state['generations']
                or any(l._backward_state is not None or l.compiled_replay_active
                    or getattr(getattr(l,'compiled_attention',None),'pending',None) is not None
                    for l in e.chain.layers)):
            raise RuntimeError('local replay requires the next healthy unchanged backward layer')
        layer=e.chain.layers[index];source=state['inputs'][index]
        if source is None or layer._buffers is not layer._compiled_replay_buffers:
            raise RuntimeError('local replay lost its actual input or replay destination bank')
        from .streamed_layer_chain import rebind_streamed_layer
        from .streamed_phase_attribution import phase_clock

        phase = phase_clock("local_replay")
        try:
            retained = state['retained_checkpoints'].pop(index, None)
            if retained is not None:
                from .streamed_checkpoint_retention import (
                    PROJECTION_PREFIX, count_checkpoint, retained_groups, retained_leaves,
                )
                saved, context, generation = retained
                groups = retained_groups(index)
                if (not groups or source is not saved['input']
                        or generation != layer.state.trainable_generation
                        or (context is not None and context._compiled_replay)):
                    raise RuntimeError('Retained layer lost its completed parameter generation')
                # Reuse completed primals up to the actual first numerical
                # divergence. Execute the unchanged local replay suffix.
                layer.compiled_replay_active = True
                live_roots = None
                if PROJECTION_PREFIX in groups:
                    prefix = {name: saved[name] for name in retained_leaves(index)}
                    needs_entry_rank = index == 0 and getattr(self, "entry_rank_replay", None) is not None
                    adjoint_only = (not needs_entry_rank and layer.shape.logical_rank == layer.shape.physical_rank
                                    and "down" in layer.active_lora_roles)
                    result = layer.forward(source, save_backward=True, retained_projections=prefix,
                                           projection_adjoint_only=adjoint_only)
                    if needs_entry_rank:
                        from .streamed_entry_rank_replay import replay_materialized_entry_ranks

                        replay_materialized_entry_ranks(layer, self.entry_rank_replay)
                    if adjoint_only:
                        # The original, completed local-replay boundary keeps
                        # only operands read by its projection/norm adjoints.
                        live_roots = (*prefix, "input", "attention_residual", "head", "o_h", "post_norm",
                                      "gate", "up", "gate_h", "up_h", "product", "down_h")
                elif "attention" in groups:
                    context._retained_reported_checkpoint = generation
                    result = layer.replay_retained_tail(saved, context, generation)
                else:
                    result = layer.forward(source, save_backward=True, retained_mlp=saved)
                rebind_streamed_layer(layer, e.chain._boundary, () if result is None else (result,),
                                      live_roots=live_roots)
                phase("retained_layer_and_completion")
                if e.optimizer_state is not state['optimizer']:
                    raise RuntimeError('optimizer authority changed during retained local replay')
                state['inputs'][index] = None
                state['next_layer'] -= 1
                self.generation_handoffs[-1]['retained_reported_layer_order'].append(index)
                count_checkpoint('reused')
                return
            layer.compiled_replay_active=True
            result=layer.forward(source,save_backward=True)
            if index==0 and getattr(self,'entry_rank_replay',None) is not None:
                from .streamed_entry_rank_replay import replay_materialized_entry_ranks
                replay_materialized_entry_ranks(layer,self.entry_rank_replay)
            rebind_streamed_layer(layer,e.chain._boundary,() if result is None else (result,))
            phase("rematerialized_layer_and_completion")
            if e.optimizer_state is not state['optimizer']:
                raise RuntimeError('optimizer authority changed during local replay')
            # The newly materialized checkpoint now owns this actual input.
            # Other reported layer inputs remain live until their own replay.
            state['inputs'][index]=None
            state['next_layer']-=1
            self.generation_handoffs[-1]['rematerialized_layer_order'].append(index)
        except Exception:
            e.chain._failed=True
            raise
        finally:layer.compiled_replay_active=False

    def finish_local_backward(self):
        e=self._active_engine();state=self._local_replay
        if (state is None or state['next_layer'] != -1 or any(v is not None for v in state['inputs'])
                or state['retained_checkpoints']
                or e.chain._pending or e.chain._failed
                or any(l._backward_state is not None for l in e.chain.layers)
                or e.optimizer_state is not state['optimizer']):
            raise RuntimeError('local replay backward has not consumed its complete parameter generation')
        self._local_replay=None

    def provenance(self):
        owners=[layer.compiled_attention for layer in self._active_engine().chain.layers]
        contract = self.contract
        value = dict(contract=contract,instance_owned=True,process_global_numerical_hooks=False,
            sdk_forward_calls=sum(o.sdk_forward_calls for o in owners),
            replay_forward_calls=sum(o.replay_forward_calls for o in owners),
            replay_backward_calls=sum(o.replay_backward_calls for o in owners),
            generation_handoffs=list(self.generation_handoffs),
            reporting_and_replay_DPS_banks_distinct=True,CPU_activation_roundtrip=False,
            SDK_backward_used=False,BF16_repeat_before_widen=True,
            BF16_per_head_before_GQA_sum=not is_safe_streamed_contract(contract),projection_adapter_gradient_first=True,
            decoder_norm_derivative=('explicit input/post/q/k tensor-power; unused bottom input not original-qualified'
                if contract in (HEAD_RMS_CONTRACT, HEAD_RMS_SAFE_STREAMED_CONTRACT) else
                'explicit input/post tensor-power; unused bottom input not original-qualified'),
            layer_position_modes=[layer.position_mode for layer in self._active_engine().chain.layers],
            position_owner_calls={mode:dict(
                sdk_forward=sum(o.sdk_forward_calls for o in owners if o.layer.position_mode == mode),
                replay_forward=sum(o.replay_forward_calls for o in owners if o.layer.position_mode == mode),
                replay_backward=sum(o.replay_backward_calls for o in owners if o.layer.position_mode == mode))
                for mode in ('split_half_rope','none')},
            NoPE_position_and_inverse_operations_skipped=True,
            numerical_accepted=False,lifecycle_accepted=False,bounded_long_sequence_accepted=False)
        if is_safe_streamed_contract(contract):
            value['replay_rank_only_down_projection_calls'] = sum(
                layer.replay_rank_only_calls for layer in self._active_engine().chain.layers)
            value.update(reference_attention_family='safe_streamed',query_chunk_tokens=128,
                FP32_GQA_before_final_BF16_pack=True,SDK_forward_scalar_contract='actual_scale',
                rematerialization_input_authority='each_reported_forward_layer_input',
                final_norm_backward_hidden_authority='reported_forward_final_hidden',
                layerwise_local_replay=getattr(self,'layerwise_local_replay',False),
                maximum_live_expanded_replay_checkpoint_layers=(1 if getattr(self,'layerwise_local_replay',False)
                    else len(self.engine.chain.layers)),
                pending_local_replay_layers=(0 if getattr(self,'_local_replay',None) is None
                    else self._local_replay['next_layer']+1),
                attention_owners=[owner.provenance() for owner in owners])
            value['reported_forward_lifetime'] = dict(
                compact_after_each_completed_layer=getattr(self, 'compact_reported_forward', False),
                retained_checkpoint_roles=['input', 'output'] if getattr(self, 'compact_reported_forward', False) else None,
                per_layer_retirement_counts=[getattr(l, '_reported_forward_retirements', 0) for l in self.engine.chain.layers],
                original_synchronous_boundaries_unchanged=True,
                reported_inputs_not_recomputed_or_overwritten=True)
            if getattr(self,'entry_rank_replay',None) is not None:
                value['materialized_entry_rank_replay']=dict(self.entry_rank_replay)
        elif all(callable(getattr(owner, 'provenance', None)) for owner in owners):
            value['attention_owners'] = [owner.provenance() for owner in owners]
        return value


class StreamedCompiledAttention:
    sdk_forward_scale_contract = 'compiled_tt_split_root_scale'

    def __init__(self,layer):
        self.layer=weakref.proxy(layer)
        self.sdk_forward_calls=self.replay_forward_calls=self.replay_backward_calls=0
        self.mask_ready=False

    @staticmethod
    def boundary(values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    @staticmethod
    def repeat_bf16(value,heads):
        batch,kv,tokens,dim=value.shape
        if value.dtype != torch.bfloat16 or heads%kv:
            raise ValueError('original expansion requires BF16 complete head groups')
        group=heads//kv
        return value if group==1 else value[:,:,None,:,:].expand(batch,kv,group,tokens,dim).reshape(batch,heads,tokens,dim)

    def forward(self,ctx,query,key,value,cosine,sine,arena,scale):
        from tt_finetune.kernels.native_composed_attention_autograd import _validate,_head_chunks
        from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability
        from .dense_compiled_attention import compiled_sdpa_loss_scale
        import tt_torch.custom_ops
        tokens,qh,kh,dim=_validate(query,key,value)
        layer=self.layer
        if query.device.type != 'xla' or scale != dim**-.5:
            raise ValueError('compiled attention requires its actual TT scale and device')
        mode=layer.position_mode
        if mode == 'none' and arena is not None:
            raise ValueError('NoPE replay must not allocate an inverse-RoPE arena')
        q,k,cosine,sine=position_qk(query,key,cosine,sine,position_mode=mode)
        ctx._position_mode=mode
        ctx.sequence,ctx.query_heads,ctx.kv_heads,ctx.head_dim=tokens,qh,kh,dim
        ctx._compiled_replay=layer.compiled_replay_active
        if not ctx._compiled_replay:
            selected=compiled_sdpa_loss_scale(scale,contract='compiled_tt_split_root_scale')
            head=torch.ops.tt.scaled_dot_product_attention(q,k,value,None,True,selected)
            ctx.save_for_backward(q,k,value,*(() if mode == 'none' else (cosine,sine,arena)))
            self.sdk_forward_calls+=1
            return head
        root=math.sqrt(scale)
        qs,ks,expanded=self.boundary((q.float()*root,k.float()*root,self.repeat_bf16(k,qh).float()*root))
        mask=layer._buffer('compiled_replay.causal_mask',(1,1,tokens,tokens),torch.float32)
        if not self.mask_ready:
            from .segmented_resident_engine import stream_initialized_input
            allowed=torch.arange(tokens)[:,None]>=torch.arange(tokens)[None,:]
            mask=torch.where(allowed,torch.tensor(0.),torch.tensor(float('-inf'))).reshape(1,1,tokens,tokens)
            mask=stream_initialized_input(f"layer{layer.state.layer}.causal_mask", mask, query.device)
            layer._buffers['compiled_replay.causal_mask']=mask
            self.mask_ready=True
        p=build_compiled_probability(heads=qh,tokens=tokens,head_dimension=dim)(qs,expanded,mask,
            layer._buffer('compiled_replay.probability',(1,qh,tokens,tokens),torch.float32))
        p,=self.boundary((p,))
        head=(p@self.repeat_bf16(value,qh).float()).bfloat16()
        ctx.chunks,ctx.root=_head_chunks(sequence=tokens,query_heads=qh,kv_heads=kh),root
        arenas=[layer._buffer(f'compiled_replay.adjoint.{i}',((q1-q0+2*(k1-k0))*tokens,dim),torch.float32)
            for i,(q0,q1,k0,k1) in enumerate(ctx.chunks)]
        ctx.save_for_backward(qs,ks,value,p,*(() if mode == 'none' else (cosine,sine,arena)),*arenas)
        self.replay_forward_calls+=1
        return head

    def backward(self,ctx,gradient):
        from tt_finetune.kernels.tt_lang_attention_resident_backward import build_tt_lang_attention_resident_backward
        from tt_finetune.kernels.tt_lang_inverse_rope_backward import build_tt_lang_inverse_rope_backward
        if not getattr(ctx,'_compiled_replay',False):
            raise RuntimeError('compiled adjoint requires its rematerialized checkpoint, not Flash')
        mode=ctx._position_mode
        if mode != self.layer.position_mode:
            raise RuntimeError('compiled replay position changed after forward')
        if mode == 'none':
            qs,ks,value,p,*arenas=ctx.saved_tensors
        else:
            qs,ks,value,p,cosine,sine,inverse_arena,*arenas=ctx.saved_tensors
        tokens,qh,kh,dim=ctx.sequence,ctx.query_heads,ctx.kv_heads,ctx.head_dim
        if gradient.shape != (1,qh,tokens,dim) or gradient.dtype != torch.bfloat16:
            raise ValueError('compiled replay incoming derivative ABI changed')
        parts=[[],[],[]]
        for (q0,q1,k0,k1),arena in zip(ctx.chunks,arenas,strict=True):
            hq,hk=q1-q0,k1-k0
            core=build_tt_lang_attention_resident_backward(sequence_length=tokens,query_heads=hq,
                kv_heads=hk,head_dim=dim,scale=1.,dtype_name='float32',compiled_tt_fp32_contract=True,
                prescaled_qk_root_scale=ctx.root)
            packed=core(p[:,q0:q1].reshape(hq*tokens,tokens),gradient[:,q0:q1].float().reshape(hq*tokens,dim),
                qs[:,q0:q1].reshape(hq*tokens,dim),ks[:,k0:k1].reshape(hk*tokens,dim),
                value[:,k0:k1].float().reshape(hk*tokens,dim),arena)
            qr,kr=hq*tokens,hk*tokens
            for i,part in enumerate((packed[:qr],packed[qr:qr+kr],packed[qr+kr:qr+2*kr])):
                parts[i].append(part.bfloat16().reshape(1,hq if i==0 else hk,tokens,dim))
        dq,dk,dv=(torch.cat(values,dim=1) for values in parts)
        if mode != 'none':
            inverse=build_tt_lang_inverse_rope_backward(sequence_length=tokens,query_heads=qh,kv_heads=kh,
                head_dim=dim)(dq.reshape(qh*tokens,dim),dk.reshape(kh*tokens,dim),cosine.reshape(tokens,dim),
                    sine.reshape(tokens,dim),inverse_arena)
            dq=inverse[:qh*tokens].reshape(1,qh,tokens,dim)
            dk=inverse[qh*tokens:(qh+kh)*tokens].reshape(1,kh,tokens,dim)
        self.replay_backward_calls+=1
        return dq.transpose(1,2).contiguous(),dk.transpose(1,2).contiguous(),dv,None,None,None,None
