"""Phase-aware DRAM estimate for the explicit homogeneous streamed owner.

This never changes generic executable-copy admission or establishes physical
fit, numerical correctness, L1/NoC qualification or architecture support. Static
prediction is revalidated against actual CPU packing and tokenized buckets
before any native device operands are uploaded. An owner mismatch must NOT
fall back to the generic backend with this reservation.
"""
from __future__ import annotations
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, public_physical_memory_report)

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from .memory_planner import P150A_ALLOCATABLE_DRAM_BYTES, P150A_GUARDED_DRAM_BYTES
from .streamed_memory import StreamedOperandPhaseLedger, StreamedStorageGeometry


STREAMED_MEMORY_CONTRACT = "streamed_v2_phase_dram_estimate_v3"
PUBLIC_LOCAL_REPLAY_SCHEDULE = "public_logits_bf16_two_axis_safe_local_replay_v1"
PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE = "public_logits_bf16_two_axis_compact_reported_local_replay_v2"
_RUNTIME_RESERVE_BYTES = 768 * 1024**2
_LAYERWISE_CAUSAL_EDGES = ContextVar('streamed_layerwise_causal_edges', default=None)


@contextmanager
def streamed_layerwise_causal_edge_scope(*, admitted=False, shared_trainables=False, reuse_initial_state=False):
    """Select storage for the public worker's HOST lookup and paired head replay."""
    token = _LAYERWISE_CAUSAL_EDGES.set((admitted, shared_trainables, reuse_initial_state))
    try:
        yield
    finally:
        _LAYERWISE_CAUSAL_EDGES.reset(token)


def select_streamed_causal_edge_storage(estimate, numerical_contract):
    mode = _LAYERWISE_CAUSAL_EDGES.get()
    if mode is None:
        return estimate

    from .public_bf16_nll_storage import HANDOFF_POLICY
    from .streamed_compiled_replay import HEAD_RMS_SAFE_STREAMED_CONTRACT, SAFE_STREAMED_CONTRACT

    eligible = (numerical_contract in (SAFE_STREAMED_CONTRACT, HEAD_RMS_SAFE_STREAMED_CONTRACT)
                and estimate.public_loss_policy == HANDOFF_POLICY
                and estimate.replay_memory_schedule == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE)
    admitted, shared_trainables, reuse_initial_state = mode
    if admitted and (not eligible or not estimate.geometry_observed):
        raise ValueError('Actual streamed causal edges changed their admitted public loss or replay contract')
    if eligible and (admitted or estimate.estimated_peak_bytes > P150A_GUARDED_DRAM_BYTES):
        compact = replace(estimate, ledger=replace(estimate.ledger, host_lookup_only_causal_edges=True))
        shareable = (compact.serial_gradient_pack and compact.ledger.initial.batch_size == 1
                     and len(compact.ledger.physical_sequences) > 1)
        if admitted and shared_trainables and not shareable:
            raise ValueError('Observed streamed operands lost the selected shared adapter-bank contract')
        if shareable and (shared_trainables if admitted else compact.estimated_peak_bytes > P150A_GUARDED_DRAM_BYTES):
            compact = replace(compact, ledger=replace(compact.ledger, share_bucket_trainables=True))
        if admitted and reuse_initial_state and not compact.serial_gradient_pack:
            raise ValueError('Lost the admitted fixed AdamW state generation contract')
        if compact.serial_gradient_pack and (reuse_initial_state if admitted else
                                             compact.estimated_peak_bytes > P150A_GUARDED_DRAM_BYTES):
            rotated = replace(compact, reuse_initial_state=True)
            if admitted or rotated.estimated_peak_bytes <= P150A_GUARDED_DRAM_BYTES:
                compact = rotated
        return compact
    return estimate


def plan_layerwise_phase_owners(memory, *, retention_capacity_bytes, tail_geometries=()):
    """Select the same typed phase owners for preparation and worker checks."""
    from ..kernels.original_ordered_attention.selection import choose
    from .streamed_activation_policy import plan_streamed_swiglu_backward
    from .streamed_batch_attention import plan_batch_attention_grouped_transport
    from .streamed_checkpoint_retention import plan_checkpoint_retention
    from .streamed_norm_seed import plan_streamed_norm_seeds

    norm = plan_streamed_norm_seeds(memory)
    norm_reserve = norm.get("extra_reserve_bytes", 0)
    attention = choose(memory, norm_reserve)
    activation = plan_streamed_swiglu_backward(memory, attention=attention,
                                               norm_reserve_bytes=norm_reserve)
    batch_transport = plan_batch_attention_grouped_transport(
        memory, attention=attention, activation=activation, norm_reserve_bytes=norm_reserve)
    retention = plan_checkpoint_retention(memory, norm=norm, attention=attention,
                                          activation=activation, capacity_bytes=retention_capacity_bytes,
                                          transport=batch_transport, tail_geometries=tail_geometries)
    return dict(ordered_attention=attention, streamed_norm_seeds=norm,
                streamed_swiglu_backward=activation, batch_attention_grouped_transport=batch_transport,
                retained_checkpoint_plan=retention)


def static_streamed_memory_candidate(descriptor, targets, *, rank, batch_size):
    """Storage intent, not observation of actual positional/norm consumers."""
    if (type(rank) is not int or rank <= 0
            or type(batch_size) is not int or batch_size <= 0
            or descriptor.norm_kind != "rms_norm" or descriptor.moe is not None
            or descriptor.layer_geometries or descriptor.qkv_projection_layout != "separate"
            or descriptor.block_norm_placement != "sequential_pre_norm"
            or descriptor.mlp_kind != "swiglu" or descriptor.mlp_activation != "silu"
            or descriptor.gate_up_layout != "separate" or not descriptor.final_norm
            or not descriptor.causal or not descriptor.decoder_only
            or descriptor.attention_window is not None or descriptor.local_attention_layers
            or descriptor.embedding_scale != 1.0 or descriptor.embedding_dimension != descriptor.hidden_size
            or not descriptor.rope.uses_rope or not 0 < descriptor.rope.rotary_dimension <= descriptor.head_dimension
            or descriptor.rope.rotary_dimension % 2
            or descriptor.biases.output or descriptor.biases.mlp_input or descriptor.biases.mlp_output
            or len({descriptor.biases.query, descriptor.biases.key, descriptor.biases.value}) != 1
            or descriptor.attention_qk_norm not in (None, "rms_norm")
            or descriptor.dtype not in ("bfloat16", "bf16")
            or any(v % 32 for v in (descriptor.hidden_size, descriptor.intermediate_size,
                descriptor.head_dimension, descriptor.query_width, descriptor.kv_width, descriptor.vocabulary_size))):
        return False
    g = StreamedStorageGeometry.from_descriptor(descriptor, rank=rank,
        physical_rank=((rank + 31) // 32) * 32, sequence_length=32,batch_size=batch_size)
    expected = {role: (inputs, outputs, descriptor.layer_count)
        for role, (outputs, inputs) in g.projection_shapes().items()}
    actual = {t.role: (t.input_features, t.output_features, t.instances) for t in targets}
    return len(actual) == len(targets) and actual == expected


def predict_streamed_replay_memory(plan,*,lora_alpha,use_rslora,attention_scale,
        numerical_family,reference_attention_backend='auto',physical_sequences=None,
        prepared_geometry=None):
    """Predict an original-TT schedule from loaded geometry and observed scalars.

    No tensor read, observed-position claim or native upload. Use the SAME
    reservation arithmetic as the actual packed selector, under the mandatory
    public two-axis policy. AUTO/legacy callers retain their existing estimate.
    The returned contract must be checked again by the actual worker before
    any device upload; stale services may not borrow this lower reservation.
    """
    if numerical_family!='original_tt' or lora_alpha is None:return None
    import math
    from types import SimpleNamespace
    from .packed_state import ResidentModelShape
    from .peft_scaling import expected_lora_scale
    from .streamed_compiled_replay import (
        CONTRACT,HEAD_RMS_CONTRACT,SAFE_STREAMED_CONTRACT,HEAD_RMS_SAFE_STREAMED_CONTRACT,
        represented_shape,original_attention_family_for_plan,streamed_numerical_memory_selection)
    from .public_attention_memory_policy import public_native_attention_memory_scope
    d=plan.architecture
    if (isinstance(lora_alpha,bool) or not isinstance(lora_alpha,(int,float))
            or not math.isfinite(lora_alpha) or lora_alpha<=0 or type(use_rslora) is not bool):
        raise ValueError('streamed replay prediction requires actual finite positive LoRA alpha/scaling metadata')
    family=original_attention_family_for_plan(plan,requested_backend=reference_attention_backend)
    contract=((HEAD_RMS_SAFE_STREAMED_CONTRACT if d.attention_qk_norm is not None else SAFE_STREAMED_CONTRACT)
        if family=='safe_streamed' else HEAD_RMS_CONTRACT if d.attention_qk_norm is not None else CONTRACT)
    # The plan can normalize collation settings that yield the same bounds.
    if prepared_geometry is not None and (
            prepared_geometry.logical_sequence_length != plan.sequence_length
            or prepared_geometry.physical_sequence_length != plan.sequence_geometry.physical_sequence_length
            or not physical_sequences):
        raise ValueError('streamed replay prediction differs from the prepared sequence geometry')
    envelope = ((plan.sequence_length + 31) // 32 * 32 if prepared_geometry is None
                else prepared_geometry.physical_sequence_length)
    buckets = (envelope,) if physical_sequences is None else tuple(sorted(set(physical_sequences)))
    if not buckets or any(type(s) is not int or s < 128 or s % 32 for s in buckets):
        raise ValueError('streamed replay prediction needs its actual tiled sequences')
    physical = buckets[-1]
    if prepared_geometry is None and physical != envelope:
        raise ValueError('streamed replay prediction needs its actual tiled sequences and largest owner')
    if physical > envelope:
        raise ValueError('streamed replay bucket exceeds its prepared physical sequence envelope')
    shape=ResidentModelShape(layers=d.layer_count,batch_size=plan.batch_size,sequence_length=physical,
        hidden_features=d.hidden_size,intermediate_features=d.intermediate_size,kv_features=d.kv_width,
        query_heads=d.attention_heads,kv_heads=d.kv_heads,head_dim=d.head_dimension,
        logical_rank=plan.rank,physical_rank=plan.physical_rank,
        lora_scale=expected_lora_scale(alpha=lora_alpha,rank=plan.rank,use_rslora=use_rslora),
        attention_scale=attention_scale,rmsnorm_epsilon=d.norm_epsilon,
        has_bias=d.biases.query,rotary_dimension=d.rope.rotary_dimension,
        qk_norm_epsilons=((d.attention_qk_norm_epsilon,)*2 if d.attention_qk_norm is not None else None))
    if any(not represented_shape(replace(shape, sequence_length=s),contract=contract,
            allow_wide_rank=True,allow_tiled_sequence=True,allow_batch=True,allow_partial_targets=True,
            allow_nonunit_scale=True) for s in buckets):
        raise ValueError("Requested original-TT replay does not represent the loaded geometry/scaling contract "
                         f"(head dimension {d.head_dimension}, observed attention scale {attention_scale!r})")
    storage=StreamedStorageGeometry.from_descriptor(d,rank=plan.rank,
        physical_rank=plan.physical_rank,sequence_length=physical,batch_size=plan.batch_size)
    with public_native_attention_memory_scope(SimpleNamespace(use_tt=True,lora_backend='native_experimental')):
        selections = [streamed_numerical_memory_selection(replace(storage, sequence_length=s),
            contract, buckets, numerical_family=numerical_family, base_has_bias=d.biases.query) for s in buckets]
    reservations = tuple((sequence, item.additional_reserved_bytes)
                         for sequence, item in zip(buckets, selections, strict=True))
    return replace(selections[0], additional_reserved_bytes=sum(size for _, size in reservations),
                   bucket_replay_reservations=reservations)


@dataclass(frozen=True)
class StreamedMemoryEstimate:
    ledger: StreamedOperandPhaseLedger
    requested_mode: str
    geometry_observed: bool
    additional_reserved_bytes: int = 0
    layerwise_local_replay: bool = False
    replay_memory_schedule: str | None = None
    public_loss_policy: str | None = None
    public_loss_contract: str | None = None
    batched_loss_policy: str | None = None
    geometry_cache_reserve_bytes: int = 0
    gradient_accumulation_steps: int = 1
    scheduled_optimizer: bool = False
    bucket_replay_reservations: tuple[tuple[int, int], ...] = ()
    reuse_initial_state: bool = False

    def __post_init__(self):
        if type(self.reuse_initial_state) is not bool or (self.reuse_initial_state and not self.serial_gradient_pack):
            raise ValueError('State rotation needs serial fixed AdamW and a completed layout boundary')
        if self.requested_mode not in ("auto", "bf16") or type(self.geometry_observed) is not bool:
            raise ValueError("streamed DRAM estimate requires the unchanged BF16 contract")
        if type(self.additional_reserved_bytes) is not int or self.additional_reserved_bytes < 0:
            raise ValueError('additional native replay reservation must be a nonnegative byte count')
        reservations = self.bucket_replay_reservations
        if reservations and (
                tuple(sequence for sequence, _ in reservations) != self.ledger.physical_sequences
                or any(type(size) is not int or size < 0 for _, size in reservations)
                or sum(size for _, size in reservations) > self.additional_reserved_bytes):
            raise ValueError('replay reservation breakdown differs from its exact physical buckets or total')
        if type(self.geometry_cache_reserve_bytes) is not int or self.geometry_cache_reserve_bytes < 0:
            raise ValueError('geometry cache reservation must be a nonnegative byte count')
        if type(self.gradient_accumulation_steps) is not int or self.gradient_accumulation_steps < 1:
            raise ValueError("streamed accumulation requires a positive integral window")
        if type(self.scheduled_optimizer) is not bool:
            raise ValueError("scheduled optimizer memory selection must be boolean")
        if type(self.layerwise_local_replay) is not bool:
            raise ValueError('local replay memory schedule must be boolean')
        if self.public_loss_contract not in (None, 'public_logits'):
            raise ValueError('unknown streamed public loss storage contract')
        if self.replay_memory_schedule is not None and (
                self.replay_memory_schedule not in (PUBLIC_LOCAL_REPLAY_SCHEDULE, PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE)
                or not self.layerwise_local_replay):
            raise ValueError('unknown or incompatible public replay memory schedule')
        if self.public_loss_policy is not None:
            from .public_bf16_nll_storage import HANDOFF_POLICY
            if (self.public_loss_policy != HANDOFF_POLICY or self.replay_memory_schedule is None
                    or not self.layerwise_local_replay or self.ledger.initial.norm_kind != 'rms_norm'
                    or self.ledger.initial.batch_size != 1):
                raise ValueError('selected replay loss memory requires represented BF16/B1 RMS local head replay')
        if self.batched_loss_policy is not None:
            from .public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY
            if (self.batched_loss_policy!=BATCHED_WORD_HANDOFF_POLICY or self.public_loss_policy is not None
                    or self.public_loss_contract!='public_logits' or self.ledger.initial.norm_kind!='rms_norm'):
                raise ValueError('raw batched loss memory requires its explicit public BF16 RMS replay owner')

    def batched_loss_bucket_workspaces(self):
        if self.batched_loss_policy is None:return {}
        from .public_bf16_nll_batched_memory import BatchedReplayLossWorkspace
        from .public_bf16_nll_storage import PublicBF16NLLGeometry
        g=self.ledger.initial
        return {s:BatchedReplayLossWorkspace(PublicBF16NLLGeometry(g.batch_size,s,self.ledger.vocabulary_size),
            g.hidden_features) for s in self.ledger.physical_sequences}

    def replay_loss_bucket_workspaces(self):
        if self.public_loss_policy is None:return {}
        from .public_bf16_nll_replay_memory import PublicReplayLossWorkspace
        from .public_bf16_nll_storage import PublicBF16NLLGeometry
        g=self.ledger.initial
        return {s:PublicReplayLossWorkspace(PublicBF16NLLGeometry(g.batch_size,s,self.ledger.vocabulary_size),
            g.hidden_features) for s in self.ledger.physical_sequences}

    def public_logits_loss_bucket_workspaces(self):
        """Literal BF16 public CE, separate from an arbitrary/legacy loss.

        The public step_tokens caller binds this contract only after selecting
        a represented numerical owner. FP32 destination accumulation does not
        imply FP32 vocabulary tensors. Cached reshape maps/arange remain live
        independently of the serial private loss planes.
        """
        if self.public_loss_contract is None or self.public_loss_policy is not None or self.batched_loss_policy is not None:
            return {}
        from .public_logits_loss_memory import PublicLogitsLossWorkspace
        g = self.ledger.initial
        return {s:PublicLogitsLossWorkspace(g.batch_size,s,self.ledger.vocabulary_size)
            for s in self.ledger.physical_sequences}

    @property
    def selected_mode(self):
        return "bf16"

    def projection_private_bucket_reservations(self):
        """Reserve private projection temporaries within ONE layer per bucket.

        StreamedLayerChain materializes and rebinds all retained operands at
        every forward/backward layer boundary, synchronously (wait=True).
        Projection internal_tensors are compiler-local, not returned saved
        state: TTNN lowering deallocates them before executable return. Their
        storage must not be multiplied by the number of sequential layers.
        Retained DPS destinations/checkpoints/gradients ARE still counted for
        every layer by the operand ledger. Reserve all seven roles and BOTH
        directions within a layer. The per-bucket values are alternatives:
        only one selected physical bucket can execute a private phase.

        The existing conservative width allowance is intentionally retained;
        this changes lifetimes only, never arithmetic or descriptor layouts.
        This is an estimated reservation, not measured runtime high-water.
        """
        g = self.ledger.initial
        reservations = {}
        for s in self.ledger.physical_sequences:
            view = replace(g, sequence_length=s)
            h, i, q, k, r = (view.hidden_features, view.intermediate_features,
                view.query_features, view.kv_features, view.physical_rank)
            forward_width = 3 * (q + 2 * k + 2 * h + 2 * i)
            backward_width = 17 * h + 4 * q + 2 * k + 5 * i + 7 * r
            # Padded private raw dA/dB tensors belong to one layer, not the
            # separately retained named-gradient destinations of every layer.
            private_rank_gradients = view.adapter_bytes // view.layers
            # Backward's seven clone-backed [1,1] BF16 scalars occupy full
            # device tiles. Forward scalars are L1, not DRAM operands.
            from .streamed_memory import _destination_dram_bytes
            scalar_tiles = 7 * _destination_dram_bytes((32,32), 'bfloat16')
            reservations[s] = (2 * g.batch_size * s * (forward_width + backward_width)
                + private_rank_gradients + scalar_tiles)
        return reservations

    def attention_private_bucket_reservations(self):
        """One active layer; saved BF16 Q/K/V/head operands are in the ledger.

        Numerical-family-specific replay banks/statistics remain in the
        additional reservation. Do not sum a serial attention workspace over
        all layers or physical buckets, or treat core CB bytes as DRAM.
        """
        g = self.ledger.initial
        return {s: 2 * g.batch_size * s * (10 * g.query_features + 8 * g.kv_features)
            + 4 * g.batch_size * s * (g.query_features // g.head_dimension) * 8
            for s in self.ledger.physical_sequences}

    def loss_private_bucket_reservations(self):
        g = self.ledger.initial
        if self.batched_loss_policy is not None:
            return {s:w.private_bytes for s,w in self.batched_loss_bucket_workspaces().items()}
        if self.public_loss_policy is not None:
            return {s:w.private_bytes for s,w in self.replay_loss_bucket_workspaces().items()}
        if self.public_loss_contract == 'public_logits':
            return {s:7*w.plane_bytes + 16*g.batch_size*s*g.hidden_features + 16*g.batch_size*s
                for s,w in self.public_logits_loss_bucket_workspaces().items()}
        if self.replay_memory_schedule in (PUBLIC_LOCAL_REPLAY_SCHEDULE, PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE):
            from .streamed_memory import _destination_dram_bytes
            # Literal public_logits BF16 CE, not hf_float32 or an arbitrary
            # autograd graph. Qualified emitted TTNN uses BF16 vocabulary
            # intermediates. Allocate seven *private* full padded planes,
            # plus the cached plane reserved separately for every bucket.
            # This includes a whole-plane allowance beyond the observed
            # seven TOTAL plane-sized allocations, for op-internal/layout
            # overlap. Keep the existing FP32 norm/vector allowance too.
            # FP32 destination accumulation does NOT mean FP32 tensor storage.
            return {s: 7 * _destination_dram_bytes((g.batch_size*s, self.ledger.vocabulary_size), 'bfloat16')
                + 16 * g.batch_size * s * g.hidden_features + 16 * g.batch_size * s
                for s in self.ledger.physical_sequences}
        # Unknown/default loss and legacy owners retain the old allowance.
        return {s: g.batch_size * s * self.ledger.vocabulary_size * (2 * 2 + 6 * 4)
            + 16 * g.batch_size * s * g.hidden_features + 16 * g.batch_size * s for s in self.ledger.physical_sequences}

    def local_replay_bucket_reservations(self):
        """One rematerialized FW bank, all returned gradients, one BW bank.

        Reported forward retains ALL layers until handoff; it is NOT compacted
        early. After handoff no expanded checkpoint overlaps CE. Reverse
        backward expands one layer then retires its FW/BW cache roots at the
        existing synchronous boundary. These are different physical phases.
        """
        g = self.ledger.initial
        values = {}
        for s in self.ledger.physical_sequences:
            v = replace(g, sequence_length=s)
            destinations = v.destination_lifetime_components()
            saved = v.bucket_persistent_components()['saved_forward_operand_reservation'] // v.layers
            values[s] = (destinations['forward_destinations'] + saved
                + sum(v.bucket_backward_components().values()))
        return values

    def local_replay_additional_reservations(self):
        from .streamed_batch_attention import batch_attention_transport_bytes
        from .streamed_memory import reported_replay_survivor_bytes, _destination_dram_bytes
        from .streamed_two_axis_safe_attention import TwoAxisSafeStreamedWorkspace
        g = self.ledger.initial
        result = {}
        for s in self.ledger.physical_sequences:
            v = replace(g, sequence_length=s)
            workspace = TwoAxisSafeStreamedWorkspace(s, v.query_features // v.head_dimension,
                v.kv_features // v.head_dimension, v.head_dimension)
            # Expanded per-head FP32 derivative state is local to the active
            # backward layer. BF16 saved Q/K normalization inputs/outputs are
            # already in the ordinary FW bank/operand ledger.
            head_norm = 8 * v.batch_size * s * (v.query_features + v.kv_features) if v.qk_norm else 0
            physical_destinations = v.batch_size * sum(_destination_dram_bytes(shape, 'float32')
                for shape in workspace.destination_shapes().values())
            result[s] = (reported_replay_survivor_bytes(v) + physical_destinations
                + workspace.transient_bytes + head_norm + batch_attention_transport_bytes(v))
        return result

    @property
    def unattributed_additional_reservation(self):
        """Never discard a caller's extra reserve outside the known schedule."""
        if (self.replay_memory_schedule == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
                and len(self.bucket_replay_reservations) > 1):
            # Each known allowance has already been priced as persistent
            # operands plus the maximum of the proven serial bucket phases.
            # Subtract the covered portion of each bucket only. Any unknown
            # part and any caller's separate allowance still overlap all phases.
            covered = sum(
                min(size, self._known_safe_replay_reservation(replace(self.ledger.initial, sequence_length=sequence)))
                for sequence, size in self.bucket_replay_reservations)
            return self.additional_reserved_bytes - covered
        return max(0, self.additional_reserved_bytes - self._known_safe_replay_reservation(self.ledger.initial))

    @staticmethod
    def _known_safe_replay_reservation(g):
        from .streamed_memory import reported_replay_survivor_bytes
        from .streamed_two_axis_safe_attention import TwoAxisSafeStreamedWorkspace
        w = TwoAxisSafeStreamedWorkspace(g.sequence_length, g.query_features // g.head_dimension,
            g.kv_features // g.head_dimension, g.head_dimension)
        # Identify only the literal legacy allowance; the new phase reserves
        # may be LARGER for small bank-rounded destinations. That difference
        # is not permission to absorb an unrelated caller-added reservation.
        from .streamed_batch_attention import batch_attention_transport_bytes
        represented = (reported_replay_survivor_bytes(g) + g.batch_size*w.destination_bytes
            + w.transient_bytes + batch_attention_transport_bytes(g))
        if g.qk_norm:
            represented += 8 * g.layers * g.batch_size * g.sequence_length * (g.query_features + g.kv_features)
        return represented

    def loss_cached_bucket_reservations(self):
        g = self.ledger.initial
        if self.batched_loss_policy is not None:
            return {s:0 for s in self.ledger.physical_sequences}
        if self.public_loss_policy is not None:
            return {s:0 for s in self.ledger.physical_sequences}
        if self.public_loss_contract == 'public_logits':
            return {s:w.persistent_bytes for s,w in self.public_logits_loss_bucket_workspaces().items()}
        # The qualified public CE lowering keeps a cached S-by-V BF16 mask.
        # Retain one full bank-rounded plane for EVERY compiled bucket, even
        # though its active private phase below still reserves the old total.
        # No alias/subtraction credit is taken for that deliberate overlap.
        from .streamed_memory import _destination_dram_bytes
        return {s:_destination_dram_bytes((g.batch_size*s,self.ledger.vocabulary_size),'bfloat16')
            for s in self.ledger.physical_sequences}

    @property
    def serial_gradient_pack(self):
        from .public_bf16_nll_storage import HANDOFF_POLICY

        return (self.ledger.host_lookup_only_causal_edges
                and self.public_loss_policy == HANDOFF_POLICY
                and self.replay_memory_schedule == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
                and self.gradient_accumulation_steps == 1 and not self.scheduled_optimizer)

    def compact_reported_bucket_reservations(self):
        """One active FW bank plus conservative distinct reported input/output roots.

        All constructed trainable/position/seed banks persist. No alias credit
        is taken between adjacent layers' input/output. The admitted serial
        gradient pack keeps its backward destinations in the adjoint phases.
        """
        from .streamed_memory import _destination_dram_bytes
        g = self.ledger.initial
        result = {}
        for s in self.ledger.physical_sequences:
            v = replace(g, sequence_length=s)
            saved = v.bucket_persistent_components()['saved_forward_operand_reservation'] // v.layers
            forward = v.destination_lifetime_components()['forward_destinations']
            roots = 2 * v.layers * _destination_dram_bytes((v.batch_size*s, v.hidden_features), 'bfloat16')
            result[s] = forward + saved + roots
            if not self.serial_gradient_pack:
                result[s] += sum(v.bucket_backward_components().values())
        return result

    def phase_components(self):
        g = self.ledger.initial
        phases = self.ledger.phase_components()
        # Native matrices are explicit tiled device-data operands. Forward
        # consumes canonical [out,in] weights via transpose-aware reuse matmul;
        # backward consumes that same canonical tensor. This is NOT the
        # generic graph's two-executable-copy ownership. Budget explicit bulk
        # upload overlap separately and reserve layout/transient conversions.
        # The source-derived reservations remain estimates, not peak proofs.
        slot_conversion = 2 * g.largest_frozen_slot_bytes
        edge_conversion = 2 * self.ledger.vocabulary_size * g.hidden_features * 2
        for name, parts in phases.items():
            parts["runtime_reserve"] = _RUNTIME_RESERVE_BYTES
            parts["native_slot_layout_conversion_reservation"] = slot_conversion
            if name in ("causal_edge_upload", "evolved_bucket_operands"):
                parts["edge_layout_conversion_reservation"] = edge_conversion
            if name == "evolved_bucket_operands":
                if self.additional_reserved_bytes and self.replay_memory_schedule is None:
                    parts['explicit_numerical_replay_reservation']=self.additional_reserved_bytes
        # Base is deliberately an upper bound even outside backward: the
        # selected bucket's full FW/checkpoint bank, returned gradients and ONE BW
        # scratch layer. Serial private phases are alternatives, not SUM.
        common = phases['evolved_bucket_operands']
        if self.reuse_initial_state:
            # Construction and staging retain the original three owners.
            # After staging, the private current state is the inactive output
            # slot, exactly as on every subsequent completed update.
            components = g.optimizer_initial_components()
            state = components['canonical_parameters_and_moments']
            if components['optimizer_ping_pong_destinations'] != 2 * state:
                raise ValueError('Alternating AdamW destinations need identical physical geometry')
            common['canonical_update_destinations'] -= state
        if self.serial_gradient_pack:
            # Forward and loss start with no raw-gradient owner. The decoder
            # writes named gradients first; packing starts after all layer joins.
            gradient_pack_reserve = common.pop('raw_gradient_and_pack_reservation')
        if self.replay_memory_schedule == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE:
            persistent = self.ledger.bucket_persistent_bytes()
            common['bucket_private_operands'] = persistent + max(self.compact_reported_bucket_reservations().values())
        if self.replay_memory_schedule is not None and self.unattributed_additional_reservation:
            common['unattributed_additional_reservation'] = self.unattributed_additional_reservation
        common['causal_loss_cached_constant_reservation']=sum(self.loss_cached_bucket_reservations().values())
        accumulation = g.gradient_window_workspace() if self.gradient_accumulation_steps > 1 else None
        if accumulation is not None:
            common["carried_gradient_accumulator"] = accumulation["previous_accumulator"]
        scheduled = g.scheduled_optimizer_workspace() if self.scheduled_optimizer else None
        if scheduled is not None:
            common["scheduled_optimizer_publication_destination"] = scheduled["publication_destination"]
        phases['decoder_projection'] = dict(common,
            projection_private_clone_reservation=max(self.projection_private_bucket_reservations().values()))
        phases['decoder_attention'] = dict(common,
            flash_linear_workspace_reservation=max(self.attention_private_bucket_reservations().values()))
        loss_operands=common
        if self.layerwise_local_replay:
            from .streamed_memory import reported_replay_survivor_bytes
            # Actual reported checkpoint/cache roots are retired BEFORE CE.
            # The input list/final hidden survive; replay expands just one
            # layer only AFTER top-gradient materialization in backward_raw.
            # Preserve all constructed persistent banks, raw/pack arenas,
            # fixed/runtime/edge and explicit replay reserves conservatively.
            loss_operands=dict(common)
            views=[replace(g,sequence_length=s) for s in self.ledger.physical_sequences]
            loss_operands['bucket_private_operands']=self.ledger.bucket_persistent_bytes()
            loss_operands['reported_inputs_and_final_hidden_reservation']=max(reported_replay_survivor_bytes(v) for v in views)
        phases['public_causal_loss'] = dict(loss_operands,
            public_causal_loss_workspace_reservation=max(self.loss_private_bucket_reservations().values()))
        if self.public_loss_policy is not None:
            workspaces=self.replay_loss_bucket_workspaces()
            # The containing ledger already owns both frozen-head layout
            # copies. Do not erase or double-count that outer reservation.
            from .public_bf16_nll_replay_memory import _bytes
            assert loss_operands['edge_layout_conversion_reservation']>=2*_bytes((self.ledger.vocabulary_size,g.hidden_features))
            phases['public_head_logprob']=dict(loss_operands,
                public_head_logprob_workspace_reservation=max(w.phase_bytes['reported_head_logprob'] for w in workspaces.values()))
            phases['public_causal_loss']['public_causal_loss_workspace_reservation']=max(w.phase_bytes['nll_vjp'] for w in workspaces.values())
            phases['public_head_replay_backward']=dict(loss_operands,
                public_head_replay_workspace_reservation=max(w.phase_bytes['replay_head_backward'] for w in workspaces.values()))
        update = g.packed_update_workspace().provenance()
        phases['clip_adamw'] = dict(common,
            packed_update_private_workspace_reservation=update['serial_private_MAX_not_SUM_bytes'])
        if self.replay_memory_schedule in (PUBLIC_LOCAL_REPLAY_SCHEDULE, PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE):
            from .streamed_norm_seed import norm_seed_reserve, reported_norm_seed_reserve
            # Keep the existing full reported FW bank upper bound. Do not add
            # a second bank or per-layer backward FP32 state to that phase.
            # Norm private state can still overlap one executing layer.
            head_norm = max(8*s*(g.query_features+g.kv_features) if g.qk_norm else 0
                for s in self.ledger.physical_sequences)
            reported_seed_bytes = reported_norm_seed_reserve()
            for name in ('decoder_projection', 'decoder_attention'):
                phases[name]['active_head_norm_private_reservation'] = head_norm
                if reported_seed_bytes:
                    phases[name]['compact_reported_norm_seed_additional_reservation'] = reported_seed_bytes
                    if sum(phases[name].values()) > P150A_GUARDED_DRAM_BYTES:
                        from tt_finetune.errors import TTOutOfMemoryError
                        raise TTOutOfMemoryError("Reported phase exceeds guarded DRAM after storage binding")
            persistent = self.ledger.bucket_persistent_bytes()
            local = dict(common)
            local['bucket_private_operands'] = persistent + max(self.local_replay_bucket_reservations().values())
            local['explicit_numerical_replay_reservation'] = max(self.local_replay_additional_reservations().values())
            if self.serial_gradient_pack:
                phases['gradient_pack'] = dict(local, raw_gradient_and_pack_reservation=gradient_pack_reserve)
            phases['local_replay_projection'] = dict(local,
                projection_private_clone_reservation=max(self.projection_private_bucket_reservations().values()))
            phases['local_replay_attention'] = dict(local,
                flash_linear_workspace_reservation=max(self.attention_private_bucket_reservations().values()))
            from ..kernels.original_ordered_attention.selection import actual_replay_reserve
            from .streamed_activation_policy import streamed_swiglu_backward_reserve
            norm_bytes = norm_seed_reserve()
            activation_bytes = streamed_swiglu_backward_reserve(g, self.ledger.physical_sequences)
            for name in ('local_replay_projection', 'local_replay_attention'):
                if norm_bytes:
                    phases[name]['compact_norm_seed_additional_reservation'] = norm_bytes
                if activation_bytes:
                    phases[name]['streamed_swiglu_backward_additional_reservation'] = activation_bytes
                if (norm_bytes or activation_bytes) and sum(phases[name].values()) > P150A_GUARDED_DRAM_BYTES:
                    from tt_finetune.errors import TTOutOfMemoryError
                    raise TTOutOfMemoryError("Observed replay phase exceeds guarded DRAM after storage binding")
            ordered_bytes = actual_replay_reserve(g, self.ledger.physical_sequences,
                sum(phases['local_replay_attention'].values()))
            if ordered_bytes:
                phases['local_replay_attention']['ordered_attention_array_and_transport_reservation'] = ordered_bytes
            # Chain backward has consumed every checkpoint before clip/update.
            if self.serial_gradient_pack:
                from .streamed_memory import _destination_dram_bytes

                # The named-gradient dictionary and packing temporaries end
                # at the chain boundary. Clipping already has its own persistent
                # destination. The original batch input and scalar loss remain.
                phases['clip_adamw'].update(
                    bucket_private_operands=persistent,
                    raw_packed_gradient_reservation=g.gradient_arena_bytes,
                    resident_batch_input_and_loss_reservation=_destination_dram_bytes(
                        (g.batch_size * max(self.ledger.physical_sequences), g.hidden_features), 'bfloat16')
                        + _destination_dram_bytes((1, 1), 'bfloat16'))
            else:
                phases['clip_adamw']['bucket_private_operands'] = persistent + max(
                    sum(replace(g, sequence_length=s).bucket_backward_components().values())
                    for s in self.ledger.physical_sequences)
        if self.geometry_cache_reserve_bytes:
            for name,parts in phases.items():
                if name not in ('frozen_bulk_upload','optimizer_layout_staging','causal_edge_upload'):
                    parts['cached_tail_geometry_private_reserve']=self.geometry_cache_reserve_bytes
        if accumulation is not None:
            # Backward is retired before folding. The clip private buffers
            # belong to the later, complete-window optimizer phase.
            phases["gradient_window_fold"] = {
                name: count for name, count in phases["clip_adamw"].items()
                if name not in ("carried_gradient_accumulator", "packed_update_private_workspace_reservation")
            }
            phases["gradient_window_fold"].update(accumulation)
        if scheduled is not None:
            # Keep the existing clip workspace guard and separately charge
            # scheduled AdamW in its own phase after the clip boundary.
            phases["scheduled_adamw"] = dict(phases["clip_adamw"])
            phases["scheduled_adamw"].pop("packed_update_private_workspace_reservation")
            phases["scheduled_adamw"].update({name: size for name, size in scheduled.items()
                                               if name != "publication_destination"})
        from .streamed_checkpoint_retention import PROJECTION_PREFIX, retention_plan
        retained = retention_plan()
        if retained is not None:
            prefix = retained.get("kind") == PROJECTION_PREFIX
            typed_geometry = g.batch_size > 1 and g.qk_norm if prefix else g.batch_size == 1 and not g.qk_norm
            if (not typed_geometry
                    or self.ledger.physical_sequences != (g.sequence_length,)
                    or self.replay_memory_schedule != PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
                    or g.batch_size * g.sequence_length != retained["shapes"]["input_norm"][0]
                    or g.layers != retained["layer_count"]):
                raise ValueError("Actual packed replay geometry does not match retention admission")
            reservation = ("reported_qkv_survivor_reservation" if prefix
                           else "completed_layer_checkpoint_reservation")
            for name in retained["phases"]:
                phases[name][reservation] = retained["reserve_bytes"]
                if sum(phases[name].values()) > retained["capacity_bytes"]:
                    from tt_finetune.errors import TTOutOfMemoryError
                    raise TTOutOfMemoryError(
                        f"Completed checkpoint reservation exceeds selected DRAM capacity during {name}")
        return phases

    @property
    def estimated_peak_bytes(self):
        return max(sum(parts.values()) for parts in self.phase_components().values())

    @property
    def admitted(self):
        from .streamed_checkpoint_retention import retention_plan
        retained = retention_plan()
        limit = P150A_GUARDED_DRAM_BYTES if retained is None else retained["capacity_bytes"]
        return not estimated_memory_rejected(self.estimated_peak_bytes, limit)

    @property
    def selection_reason(self):
        if allocator_driven_public_training():
            return "explicit streamed BF16 estimate recorded; actual allocator determines fit; native owner/packing/buckets still required"
        return ("explicit streamed_v2 phase-aware BF16 DRAM estimate "
            + ("fits" if self.admitted else "exceeds")
            + " the guarded single-P150a budget; actual native owner/packing/buckets required, not physical-capacity proof")

    def require_admitted(self):
        if not self.admitted:
            from tt_finetune.errors import TTOutOfMemoryError
            raise TTOutOfMemoryError(self.selection_reason)

    def to_dict(self) -> dict[str, Any]:
        phases = self.phase_components()
        totals = {name: sum(parts.values()) for name, parts in phases.items()}
        value = dict(memory_contract=STREAMED_MEMORY_CONTRACT, requested_mode=self.requested_mode,
            selected_mode=self.selected_mode, frozen_weight_dtype="bf16",
            initial_geometry=self.ledger.to_dict()["initial_geometry"],
            physical_sequences=list(self.ledger.physical_sequences),
            geometry_cache_reserve_bytes=self.geometry_cache_reserve_bytes,
            vocabulary_size=self.ledger.vocabulary_size, embedding_head_tied=self.ledger.embedding_head_tied,
            geometry_observed=self.geometry_observed, phases=phases, estimated_phase_bytes=totals,
            estimated_peak_bytes=self.estimated_peak_bytes, largest_estimated_phase=max(totals, key=totals.get),
            allocatable_dram_bytes=P150A_ALLOCATABLE_DRAM_BYTES, guarded_dram_bytes=P150A_GUARDED_DRAM_BYTES,
            admitted=self.admitted, selection_reason=self.selection_reason,
            **(dict(memory_admission_policy=public_physical_memory_report()) if public_physical_memory_report() is not None else {}),
            require_actual_streamed_owner=True, revalidate_actual_packing_before_upload=True,
            generic_fallback_allowed=False, dram_estimate_complete=True,
            projection_private_lifetime=dict(contract="streamed_layer_boundary_private_tensors_v1",
                simultaneous_layers=1, all_projection_roles_and_directions_reserved=True,
                physical_bucket_reservations=self.projection_private_bucket_reservations(),
                active_private_bucket_concurrency=1, active_bucket_private_uses_MAX_not_SUM=True,
                all_constructed_persistent_banks_reserved=True,
                retained_all_layer_operands_separately_reserved=True,
                requires_synchronous_materialized_layer_boundaries=True,
                compiler_private_tensors_released_before_return=True,
                runtime_high_water_measured=False),
            training_phase_lifetime_contract=('streamed_public_compact_reported_replay_training_phases_v3'
                if self.replay_memory_schedule == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE else 'streamed_public_local_replay_training_phases_v2'
                if self.replay_memory_schedule is not None else 'streamed_serial_private_training_phases_v1'),
            layerwise_local_replay=self.layerwise_local_replay,
            replay_memory_schedule=self.replay_memory_schedule,
            public_loss_contract=self.public_loss_contract,
            public_logits_loss_storage=({s:w.provenance()
                for s,w in self.public_logits_loss_bucket_workspaces().items()}
                if self.public_loss_contract is not None and self.public_loss_policy is None else None),
            phase_specific_replay_reservation=(dict(
                reported_forward_full_bank_retained_until_handoff=self.replay_memory_schedule == PUBLIC_LOCAL_REPLAY_SCHEDULE,
                completed_reported_layer_scratch_retired_before_next_layer=self.replay_memory_schedule == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE,
                compact_reported_bucket_reservations=(self.compact_reported_bucket_reservations()
                    if self.replay_memory_schedule == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE else None),
                reported_and_local_replay_banks_NOT_simultaneously_live=True,
                local_replay_bucket_reservations=self.local_replay_bucket_reservations(),
                local_replay_additional_reservations=self.local_replay_additional_reservations(),
                causal_loss_replay_workspace_bytes=0,reported_inputs_counted_once=True,
                full_physical_bucket_geometry_used=True,
                local_replay_destinations_bank_rounded=True,
                legacy_global_allowance_NOT_added_to_every_phase=self.additional_reserved_bytes,
                unattributed_additional_reservation_preserved=self.unattributed_additional_reservation,
                public_BF16_CE_private_planes=7,all_cached_bucket_constants_retained=True,
                qualified_compiler_lifetime_estimate_NOT_new_physical_proof=True)
                if self.replay_memory_schedule is not None else None),
            causal_loss_has_expanded_replay_checkpoint_bank=not self.layerwise_local_replay,
            causal_loss_cached_constants=dict(physical_bucket_reservations=self.loss_cached_bucket_reservations(),
                all_constructed_buckets_SUM=True,
                active_private_allowance_NOT_reduced=(self.replay_memory_schedule is None
                    and self.public_loss_contract is None)),
            mutually_exclusive_private_phases=['decoder_projection','decoder_attention','public_causal_loss','clip_adamw']
                + (['local_replay_projection','local_replay_attention'] if self.replay_memory_schedule is not None else []),
            attention_private_lifetime=dict(simultaneous_layers=1, simultaneous_buckets=1,
                saved_forward_operands_separately_retained=True,
                legacy_global_numerical_replay_reservation=self.additional_reserved_bytes,
                numerical_replay_reservation_preserved=(self.additional_reserved_bytes
                    if self.replay_memory_schedule is None else max(self.local_replay_additional_reservations().values())),
                physical_bucket_reservations=self.attention_private_bucket_reservations()),
            packed_update_workspace=self.ledger.initial.packed_update_workspace().provenance(),
            joint_l1_cb_noc_qualification=False, physical_capacity_proven=False,
            evidence_scope="source-derived conservative native DRAM reservation; actual execution/resources remain qualification gates")
        if self.ledger.host_lookup_only_causal_edges:
            value['host_lookup_only_causal_edges'] = True
        if self.ledger.share_bucket_trainables:
            value['shared_bucket_trainable_bank'] = dict(
                bytes=self.ledger.initial.bucket_initial_components()['trainable_operand_destinations'],
                banks=1, requires_idle_geometry_handoff=True, refresh_from_current_optimizer_each_forward=True)
        if self.reuse_initial_state:
            value['initial_state_rotation'] = dict(
                initial_staged_owners=3, recurrent_owners=2, requires_completed_layout_boundary=True,
                generation_bytes=self.ledger.initial.optimizer_initial_components()['canonical_parameters_and_moments'])
        if self.serial_gradient_pack:
            value['mutually_exclusive_private_phases'].append('gradient_pack')
            value['packed_gradient_phase_lifetime'] = dict(
                raw_and_pack_phase='gradient_pack', raw_only_phase='clip_adamw',
                canonical_clipped_destination_reserved_separately=True,
                completed_backward_retirement_required=True)
        if self.public_loss_policy is not None:
            from .public_bf16_nll_replay_memory import CONTRACT,SCHEDULE
            value['selected_public_replay_loss_memory']=dict(contract=CONTRACT,policy=self.public_loss_policy,
                loss_storage_schedule=SCHEDULE,physical_bucket_workspaces={s:w.provenance()
                    for s,w in self.replay_loss_bucket_workspaces().items()},
                old_persistent_CE_mask_created=False,extra_reported_logit_plane_credit=0,
                norm_head_LP_NLL_and_head_backward_are_serial=True)
            value['phase_specific_replay_reservation'].pop('public_BF16_CE_private_planes')
            value['phase_specific_replay_reservation'].update(selected_NLL_total_vocabulary_planes_bound=5,
                all_cached_bucket_constants_retained=False)
            value['causal_loss_cached_constants']['all_constructed_buckets_SUM']=False
            value['mutually_exclusive_private_phases']+=['public_head_logprob','public_head_replay_backward']
        if self.batched_loss_policy is not None:
            from .public_bf16_nll_batched_memory import CONTRACT
            from .public_bf16_nll_storage import BATCHED_WORD_REPLAY_SCHEDULE
            value['selected_public_batched_loss_memory']=dict(contract=CONTRACT,policy=self.batched_loss_policy,
                loss_storage_schedule=BATCHED_WORD_REPLAY_SCHEDULE,
                physical_bucket_workspaces={s:w.provenance() for s,w in self.batched_loss_bucket_workspaces().items()},
                actual_installed_owner_binding_required=True,no_other_model_or_loss_owner_credit=True)
            if value['phase_specific_replay_reservation'] is not None:
                value['phase_specific_replay_reservation'].pop('public_BF16_CE_private_planes')
                value['phase_specific_replay_reservation'].update(all_cached_bucket_constants_retained=False,
                    raw_batched_loss_serial_phases_separately_reserved=True)
        if self.gradient_accumulation_steps > 1:
            value["gradient_window"] = dict(
                max_microbatches=self.gradient_accumulation_steps,
                phase="gradient_window_fold",
                storage=self.ledger.initial.gradient_window_workspace(),
                runtime_high_water_measured=False,
            )
        if self.scheduled_optimizer:
            value["scheduled_optimizer"] = dict(
                phase="scheduled_adamw", storage=self.ledger.initial.scheduled_optimizer_workspace(),
                compiler_private_lowering_observed=False, runtime_high_water_measured=False,
            )
        return value


def estimate_streamed_memory(geometry, *, physical_sequences, vocabulary_size,
                             embedding_head_tied, requested_mode="bf16", geometry_observed=False,
                             additional_reserved_bytes=0,layerwise_local_replay=False,
                             replay_memory_schedule=None,public_loss_policy=None,
                             public_loss_contract=None,batched_loss_policy=None,geometry_cache_reserve_bytes=0,
                             gradient_accumulation_steps=1, scheduled_optimizer=False,
                             bucket_replay_reservations=()):
    if public_loss_policy is None:
        from .public_bf16_nll_replay_memory import configured_replay_loss_policy
        public_loss_policy=configured_replay_loss_policy()
    if batched_loss_policy is None:
        from .public_bf16_nll_batched_memory import configured_batched_loss_policy
        batched_loss_policy=configured_batched_loss_policy() if public_loss_contract=='public_logits' else None
    ledger = StreamedOperandPhaseLedger(geometry, tuple(sorted(set(physical_sequences))),
        vocabulary_size, embedding_head_tied)
    return StreamedMemoryEstimate(ledger, requested_mode, geometry_observed,additional_reserved_bytes,
        layerwise_local_replay,replay_memory_schedule,public_loss_policy or None,public_loss_contract,batched_loss_policy or None,geometry_cache_reserve_bytes,
        gradient_accumulation_steps, scheduled_optimizer, bucket_replay_reservations)


def cached_tail_geometry_reserve(geometry, tail_geometries, **loss_options):
    """Price the persistent portion of every genuinely smaller bucket view."""
    reserve = 0
    for batch, sequence in sorted(set(tail_geometries)):
        if (type(batch) is not int or not 0 < batch < geometry.batch_size
                or type(sequence) is not int or sequence <= 0
                or sequence % 32):
            raise ValueError("Invalid smaller streamed geometry for the canonical batch and sequence")
        view = replace(geometry, batch_size=batch, sequence_length=sequence)
        # Every view uses the canonical frozen/parameter/gradient/AdamW owners.
        # Charge only the extra cached destinations, including the loss owner.
        reserve += sum(view.bucket_initial_components().values())
        estimate = estimate_streamed_memory(view, physical_sequences=(sequence,), **loss_options)
        reserve += estimate.loss_cached_bucket_reservations()[sequence]
    return reserve


def require_streamed_memory_owner(candidate, *, declines=()):
    """Fail BEFORE the loader enters any generic/native-projection fallback."""
    from tt_finetune.errors import NativeNumericalOwnerDeclined
    from tt_finetune.integration.streamed_public import STREAMED_IMPLEMENTATION
    if candidate is not None:
        report, admission = candidate
        if (admission is not None and report is not None and admission.admitted and report.executor_backend == "resident_exact"
                and report.executor_fallback_reason is None
                and report.plan.selection("transformer_stack").implementation == STREAMED_IMPLEMENTATION
                and report.plan.architecture.norm_kind == "rms_norm"):
            return
    detail = "; ".join(f"{owner}: {reason}" for owner, reason in declines)
    message = "streamed_v2 DRAM reservation requires the actual homogeneous streamed native owner; fallback is prohibited"
    raise NativeNumericalOwnerDeclined(f"{message}. Owner decisions: {detail}" if detail else message)
