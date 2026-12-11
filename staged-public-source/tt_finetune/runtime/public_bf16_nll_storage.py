"""Opt-in public-BF16 CE storage with unchanged backend primitives.

Default workers retain their existing loss graph. The explicit policy below
binds only represented output-edge semantics; selection is not model acceptance.
Full head/model and physical-allocation proof remain separate from CE evidence.
It owns only its declared loss destinations, never head/norm/optimizer state.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tt_finetune.kernels.tt_lang_nll_loss_words import NLLLossWordsPlan, build_nll_loss_words


@dataclass(frozen=True)
class PublicBF16NLLGeometry:
    batch_size: int
    sequence_length: int
    vocabulary_size: int
    ignored_index: int = -100

    def __post_init__(self):
        if (any(type(n) is not int or n <= 0 for n in
                (self.batch_size, self.sequence_length, self.vocabulary_size)) or self.sequence_length < 2):
            raise ValueError('public NLL needs actual positive B/S/V and at least two sequence positions')
        NLLLossWordsPlan(self.rows, self.vocabulary_size, 'target_weights', self.ignored_index)

    @property
    def rows(self):
        return self.batch_size*(self.sequence_length-1)

    @property
    def shape(self):
        return self.batch_size, self.sequence_length, self.vocabulary_size

    @property
    def reduced_shape(self):
        return self.rows, self.vocabulary_size


@dataclass
class _PreparedPublicBF16NLL:
    """Single-owner generation; never retains the reported logit tensor."""

    owner: object
    geometry: PublicBF16NLLGeometry
    generation: int
    logprob: object
    metadata: object
    consumed: bool = False
    loss_divisor: int = 1


class PublicBF16NLLStorage:
    """One bucket's fail-closed loss workspace; no process-global tensor cache."""

    _completed_probability_handoff = False

    def __init__(self, geometry, *, destinations, boundary, prefix='public_bf16_nll',
            materialize_scaled_seed=False, allow_reported_logit_handoff=False,
            materialize_probability_before_seed=False, vjp_row_tile=None, stream_gradient_words=False,
            stream_batched_words=False, single_batched_publication=False):
        from .dense_projection import DenseDestinations
        if (type(geometry) is not PublicBF16NLLGeometry or not isinstance(destinations, DenseDestinations)
                or not callable(boundary) or not isinstance(prefix, str) or not prefix
                or type(materialize_scaled_seed) is not bool
                or type(allow_reported_logit_handoff) is not bool
                or type(materialize_probability_before_seed) is not bool
                or type(stream_gradient_words) is not bool or type(stream_batched_words) is not bool
                or type(single_batched_publication) is not bool):
            raise ValueError('public NLL needs immutable geometry, typed destinations and a targeted boundary')
        if materialize_probability_before_seed and not allow_reported_logit_handoff:
            raise ValueError('probability lifetime requires the explicit reported-logit handoff')
        if vjp_row_tile is not None and (type(vjp_row_tile) is not int
                or not 32 <= vjp_row_tile < 2**31 or vjp_row_tile%32
                or not materialize_probability_before_seed or materialize_scaled_seed):
            raise ValueError('row-tiled VJP requires a bounded /32 row tile and explicit probability handoff without full scaled-seed storage')
        if stream_batched_words and (not stream_gradient_words or vjp_row_tile is None
                or geometry.sequence_length%32):
            raise ValueError('batched raw words require the explicit tiled replay/VJP schedule')
        if stream_gradient_words and (vjp_row_tile is None or geometry.batch_size!=1 and not stream_batched_words):
            raise ValueError('streamed gradient words require the explicit row-tiled B1 owner')
        if single_batched_publication and not stream_batched_words:
            raise ValueError('single raw publication requires the batched word owner')
        self.geometry, self.destinations, self.boundary = geometry, destinations, boundary
        self.prefix, self.device = prefix, destinations.device
        # The older path and the explicitly selected replay handoff have
        # distinct caller ownership. A seed-boundary variant is diagnostic.
        self.materialize_scaled_seed = materialize_scaled_seed
        self.allow_reported_logit_handoff = allow_reported_logit_handoff
        self.materialize_probability_before_seed = materialize_probability_before_seed
        self.vjp_row_tile = vjp_row_tile
        self.stream_gradient_words = stream_gradient_words
        self.stream_batched_words = stream_batched_words
        self.single_batched_publication = single_batched_publication
        self._gradient_stream_state = self._gradient_stream_chunk = None
        self._gradient_stream_next_row = 0
        self._probability = None
        self._gradient_chunks = None
        self._gradient_next_level = self._pending_gradient_assembly = None
        self._prepared, self.prepared_logprob_calls = None, 0
        self.state, self.completed_calls, self.boundary_calls = 'idle', 0, 0
        self.completed_exp_reuse_calls = 0

    def _require_inputs(self, logits, labels):
        if (self.state != 'idle' or self.device.type != 'xla' or logits.device != self.device
                or labels.device != self.device or logits.dtype != torch.bfloat16
                or labels.dtype not in (torch.int32, torch.int64)
                or tuple(logits.shape) != self.geometry.shape or tuple(labels.shape) != self.geometry.shape[:2]):
            raise ValueError('public NLL changed its healthy fixed BF16/INT device contract')

    def _complete(self, outputs, names):
        """Join only selected outputs/cache roots; rebind before safe retirement."""
        cached = self.destinations.cached_buffers(names)
        values = tuple({id(t):t for t in (*outputs, *cached)}.values())
        leaves = tuple(self.boundary(values))
        if len(leaves) != len(values) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(values, leaves, strict=True)):
            raise RuntimeError('public NLL boundary changed actual tensor metadata')
        mapping = dict(zip(map(id, values), leaves, strict=True))
        selected = {id(t) for t in cached}
        for name, value in tuple(self.destinations.values.items()):
            if id(value) in selected:
                self.destinations.values[name] = mapping[id(value)]
        self.destinations.release_after_boundary(names, retired_tensors=leaves)
        self.boundary_calls += 1
        return tuple(mapping[id(t)] for t in outputs)

    def loss_and_logit_gradient(self, logits, labels, *, loss_divisor=1):
        from .loss_backward import require_loss_divisor
        require_loss_divisor(loss_divisor)
        if self.allow_reported_logit_handoff:
            raise RuntimeError('reported-logit handoff owner requires its two-stage transaction')
        self._require_inputs(logits, labels)
        # Own a unit-loss VJP only. Never build/retain a decoder or head graph;
        # the caller keeps its existing original logits graph for head backward.
        with torch.no_grad():
            return self._run(logits, labels, loss_divisor=loss_divisor)

    def prepare_logprob(self, logits, labels, *, loss_divisor=1):
        """Complete LP, then return so the caller can retire reported logits.

        The caller must genuinely own a separate head replay. This candidate
        is not installed by existing public bindings and grants no reservation.
        """
        self._require_inputs(logits, labels)
        from .loss_backward import require_loss_divisor
        require_loss_divisor(loss_divisor)
        with torch.no_grad():
            return self._prepare(logits, labels, loss_divisor=loss_divisor)

    def _prepare(self, logits, labels, *, loss_divisor=1):
        from .loss_backward import require_loss_divisor
        require_loss_divisor(loss_divisor)
        # Internal HOST injection tests do not constitute a CPU execution path.
        if not self.allow_reported_logit_handoff or self.state != 'idle' or self._prepared is not None:
            raise RuntimeError('reported-logit handoff needs a fresh explicit healthy owner')
        self.state = 'forward'
        g = self.geometry
        try:
            if self.stream_batched_words:
                shifted, compact_names = self._compact_logit_words(logits.detach())
            else:
                shifted = logits.detach()[..., :-1, :].contiguous().reshape(g.reduced_shape)
                compact_names = ()
            targets = labels[..., 1:].contiguous().reshape(g.rows, 1).to(torch.int32)
            plan = NLLLossWordsPlan(g.rows, g.vocabulary_size, 'target_weights', g.ignored_index)
            metadata = F.pad(targets, (0, 31, 0, plan.metadata_shape[0]-g.rows), value=g.ignored_index)
            logprob = F.log_softmax(shifted, dim=-1)
            logprob, metadata = self._complete((logprob, metadata), compact_names)
            del shifted, targets
            self._prepared_loss_divisor = loss_divisor
            prepared = _PreparedPublicBF16NLL(self, g, self.completed_calls+1, logprob, metadata,
                loss_divisor=loss_divisor)
            self._prepared = prepared
            self.prepared_logprob_calls += 1
            self.state = 'logprob_ready'
            return prepared
        except BaseException:
            self.state = 'failed'
            raise

    def _compact_logit_words(self, logits):
        """Keep the SAME compact reduction domain without a batch-layout map.

        The destination stays owned until its completed log-softmax consumer.
        Raw rank3 input is deliberate; reshaping BF16 input here would recreate
        the mapping allocation this separately identified policy removes.
        """
        from tt_finetune.kernels.tt_lang_batched_nll_words import BatchedNLLWordsPlan,build_batched_nll_words
        g=self.geometry
        if not self.stream_batched_words or tuple(logits.shape)!=g.shape:
            raise RuntimeError('compact raw logits changed their actual physical B/S/V owner')
        name=self.prefix+'.compact_logit_words'
        plan=BatchedNLLWordsPlan(g.batch_size,g.sequence_length,g.vocabulary_size,'compact')
        value=build_batched_nll_words(plan)(logits,self.destinations.buffer(name,g.reduced_shape))
        return value,(name,)

    def _require_prepared(self, prepared):
        if (not self.allow_reported_logit_handoff or type(prepared) is not _PreparedPublicBF16NLL
                or self._prepared is not prepared or prepared.owner is not self
                or prepared.geometry is not self.geometry or prepared.generation != self.completed_calls+1
                or prepared.consumed or self.state != 'logprob_ready'):
            raise RuntimeError('reported-logit handoff changed its owner/geometry/generation or was consumed')
        g = self.geometry
        expected = NLLLossWordsPlan(g.rows, g.vocabulary_size, 'target_weights', g.ignored_index)
        if (tuple(prepared.logprob.shape) != g.reduced_shape or prepared.logprob.dtype != torch.bfloat16
                or prepared.logprob.device != self.device or tuple(prepared.metadata.shape) != expected.metadata_shape
                or prepared.metadata.dtype != torch.int32 or prepared.metadata.device != self.device):
            raise RuntimeError('reported-logit handoff changed its completed tensor metadata')

    def finish_prepared(self, prepared):
        """Consume this exact generation once; no logit/head root is accepted."""
        if self.device.type != 'xla':
            raise ValueError('public NLL handoff has no CPU execution path')
        self._require_prepared(prepared)
        with torch.no_grad():
            return self._run(None, None, prepared=prepared)

    @torch.no_grad()
    def finish_evaluation(self, prepared):
        """Observe the original loss and retire the read-only generation."""
        if self.device.type != 'xla':
            raise ValueError('public NLL evaluation has no CPU execution path')
        self._require_prepared(prepared)
        if prepared.loss_divisor != 1:
            raise ValueError('evaluation requires the unscaled public NLL')
        return self._run(None, None, prepared=prepared, evaluation=True)

    def _complete_logprob_exp(self, logprob, loss, count, metadata):
        if (self._probability is not None or tuple(logprob.shape) != self.geometry.reduced_shape
                or logprob.dtype != torch.bfloat16 or logprob.device != self.device):
            raise RuntimeError("Completed exp requires this fresh typed logprob generation")
        probability = torch.exp(logprob)
        loss, count, probability, metadata = self._complete((loss, count, probability, metadata), ())
        self._probability = probability
        self.completed_exp_calls = getattr(self, "completed_exp_calls", 0) + 1
        return loss, count, probability, metadata

    def _completed_probability_words(self, logprob, loss, count, metadata):
        """Complete the SAME BF16 exp before seed allocation; no VJP oracle.

        Raw NoC relay keeps its tiled BF16 words without compute repacking.
        LP roots must also be dropped by the containing prepared transaction.
        No memory credit or public selection is granted by this candidate.
        """
        from tt_finetune.kernels.tt_lang_nll_probability_words import (
            NLLProbabilityWordsPlan, build_nll_probability_words,
        )
        geometry = self.geometry
        if (self.stream_batched_words and self.single_batched_publication
                and geometry.vocabulary_size % 32 == 0
                and 2 * geometry.rows * geometry.vocabulary_size >= 1 << 30):
            # The row consumers already accept owner-private completed BF16 roots.
            # Preserve the original exp without a duplicate plane.
            completed = self._complete_logprob_exp(logprob, loss, count, metadata)
            self.completed_exp_reuse_calls += 1
            return completed
        name = self.prefix+'.probability'
        destination = self.destinations.buffer(name, self.geometry.reduced_shape)
        value = build_nll_probability_words(NLLProbabilityWordsPlan(
            self.geometry.rows, self.geometry.vocabulary_size))(torch.exp(logprob), destination)
        loss, count, value, metadata = self._complete((loss, count, value, metadata), (name,))
        # Retain a completed owner root until VJP success; failed generations
        # must not silently discard this still-live probability input.
        self._probability = value
        return loss, count, value, metadata

    @staticmethod
    def _literal_vjp_from_probability(scaled_seed, probability):
        # Keep division BEFORE this BF16 W-row sum, then BF16 multiply and
        # subtraction. NOT (softmax-onehot)/count or an FP32 mean.
        row_sum = scaled_seed.sum(dim=-1, keepdim=True)
        return scaled_seed - probability*row_sum

    def _row_tiled_vjp_from_probability(self, loss, count, metadata, *, loss_divisor=1):
        """Bound seed/layout/multiply/subtract temporaries, not scalar sums.

        The loss numerator and count are already completed from their ORIGINAL
        full logical-HW BF16 reductions. W-row reduction has no cross-row
        dependency. Its compiled rounding still needs independent silicon
        word qualification at the actual tiled geometry before acceptance.
        Completed gradient chunks are linear output state, not growing scratch.
        """
        if (self.vjp_row_tile is None or self._probability is None or self._gradient_chunks is not None
                or self._gradient_stream_state is not None or self._gradient_stream_chunk is not None
                or self._gradient_stream_next_row):
            raise RuntimeError('row-tiled VJP requires a fresh completed probability generation')
        g = self.geometry
        self._gradient_chunks = []
        safe_count = torch.where(count != 0, count, torch.ones_like(count))
        for begin in range(0, g.rows, self.vjp_row_tile):
            rows = min(self.vjp_row_tile, g.rows-begin)
            plan = NLLLossWordsPlan(rows, g.vocabulary_size, 'negative_seed', g.ignored_index)
            name = self.prefix+f'.row_vjp.R{rows}.negative_seed'
            destination = self.destinations.buffer(name, (rows, g.vocabulary_size))
            row_metadata = metadata[begin:begin+plan.metadata_shape[0]]
            seed = build_nll_loss_words(plan)(row_metadata, destination)
            from .loss_backward import scale_nll_upstream_seed
            seed = scale_nll_upstream_seed(seed, loss, loss_divisor)
            scaled = seed/safe_count.reshape(1, 1)
            probability = self._probability[begin:begin+rows]
            gradient = self._literal_vjp_from_probability(scaled, probability)
            loss, count, gradient, metadata = self._complete((loss, count, gradient, metadata), (name,))
            if self.stream_gradient_words and not self.single_batched_publication:
                loss,count,metadata=self._store_completed_gradient_words(loss,count,metadata,gradient,begin)
            else:
                self._gradient_chunks.append(gradient)
            del destination, row_metadata, seed, scaled, probability, gradient
        del safe_count
        # Every tile consumer completed above. No probability is needed by
        # concatenation/padding; retire it before those full-output phases.
        self._probability = None
        if self.single_batched_publication:
            loss = self._join_completed_gradient_chunks(loss)
            loss, count, metadata = self._store_completed_gradient_words(
                loss, count, metadata, self._gradient_chunks[0], 0)
        if self.stream_gradient_words:
            if self._gradient_stream_next_row!=g.rows or self._gradient_stream_state is None:
                raise RuntimeError('streamed gradient words did not complete every actual row')
            self._pending_gradient_assembly=(self._gradient_stream_state if self.stream_batched_words
                else self._gradient_stream_state.reshape(g.shape))
            loss,gradient=self._complete((loss,self._pending_gradient_assembly),())
            self._gradient_stream_state=self._pending_gradient_assembly=None
            self._gradient_stream_next_row=0
            self._gradient_chunks=None
            return loss,gradient
        return self._assemble_completed_gradient_chunks(loss)

    def _store_completed_gradient_words(self,loss,count,metadata,gradient,begin):
        """Publish completed words only; preserve all previous output state.

        The explicit previous-state input orders partial updates. The native
        operation also copies unchanged pages if runtime storage is distinct;
        correctness never depends on an unverified input/output alias.
        """
        from tt_finetune.kernels.tt_lang_nll_gradient_words import NLLGradientWordsPlan,build_nll_gradient_words
        g=self.geometry
        if (not self.stream_gradient_words or g.batch_size!=1 and not self.stream_batched_words
                or begin!=self._gradient_stream_next_row
                or self._gradient_stream_chunk is not None or self._pending_gradient_assembly is not None
                or (begin==0)!=(self._gradient_stream_state is None)):
            raise RuntimeError('streamed gradient words changed their ordered completed state')
        if self.stream_batched_words:
            from tt_finetune.kernels.tt_lang_batched_nll_words import BatchedNLLWordsPlan,build_batched_nll_words
            plan=BatchedNLLWordsPlan(g.batch_size,g.sequence_length,g.vocabulary_size,'publish',begin,gradient.shape[0])
            operation=build_batched_nll_words(plan)
            state_shape=plan.output_shape
        else:
            plan=NLLGradientWordsPlan(g.sequence_length,g.vocabulary_size,begin,gradient.shape[0])
            operation=build_nll_gradient_words(plan)
            state_shape=plan.state_shape
        self._gradient_stream_chunk=gradient
        name=self.prefix+'.streamed_gradient_words'
        output=(self.destinations.buffer(name,state_shape) if plan.first else self._gradient_stream_state)
        args=(gradient,output) if plan.first else (gradient,self._gradient_stream_state,output)
        self._pending_gradient_assembly=operation(*args)
        loss,count,metadata,value=self._complete((loss,count,metadata,self._pending_gradient_assembly),
            (name,) if plan.first else ())
        self._gradient_stream_state=value
        self._gradient_stream_next_row=begin+plan.rows
        self._gradient_stream_chunk=self._pending_gradient_assembly=None
        return loss,count,metadata

    def _join_completed_gradient_chunks(self, loss):
        """Two-input word assembly, never one unbounded compiler fan-in.

        Keep the old level until every replacement consumer completes. Keep
        pending/next-level roots on the owner on failure; no implicit restart.
        Concatenation moves words only, preserving their order and payloads.
        """
        if (not self._gradient_chunks or self._probability is not None
                or self._gradient_next_level is not None or self._pending_gradient_assembly is not None):
            raise RuntimeError('gradient assembly requires completed chunks and retired probability')
        while len(self._gradient_chunks)>1:
            self._gradient_next_level=[]
            for index in range(0,len(self._gradient_chunks),2):
                if index+1==len(self._gradient_chunks):
                    self._gradient_next_level.append(self._gradient_chunks[index])
                    continue
                self._pending_gradient_assembly=torch.cat(tuple(self._gradient_chunks[index:index+2]),dim=0)
                loss,joined=self._complete((loss,self._pending_gradient_assembly),())
                self._gradient_next_level.append(joined)
                self._pending_gradient_assembly=None
                del joined
            self._gradient_chunks=self._gradient_next_level
            self._gradient_next_level=None
        return loss

    def _assemble_completed_gradient_chunks(self, loss):
        loss = self._join_completed_gradient_chunks(loss)
        g=self.geometry
        gradient = F.pad(self._gradient_chunks[0].reshape(g.batch_size, g.sequence_length-1, g.vocabulary_size),
            (0, 0, 0, 1), value=0.0)
        self._pending_gradient_assembly=gradient
        loss, gradient = self._complete((loss, gradient), ())
        self._pending_gradient_assembly=None
        self._gradient_chunks = None
        return loss, gradient


    def _run(self, logits, labels, *, prepared=None, loss_divisor=1, evaluation=False):
        """Internal pipeline; HOST tests inject word operations, not a fallback."""
        if prepared is None:
            if evaluation:
                raise RuntimeError('evaluation requires its completed log-probability generation')
            if self.state != 'idle':
                raise RuntimeError('public NLL cannot reuse an incomplete or failed generation')
            if self.allow_reported_logit_handoff:
                raise RuntimeError('reported-logit handoff owner requires its two-stage transaction')
        else:
            self._require_prepared(prepared)
            from .loss_backward import require_loss_divisor
            require_loss_divisor(prepared.loss_divisor)
            if prepared.loss_divisor != getattr(self, '_prepared_loss_divisor', 1):
                raise RuntimeError('Prepared NLL loss divisor changed before backward')
            loss_divisor = prepared.loss_divisor
            prepared.consumed = True
        from .loss_backward import require_loss_divisor, scale_nll_upstream_seed
        require_loss_divisor(loss_divisor)
        g = self.geometry
        self.state = 'forward'
        try:
            plan = lambda phase:NLLLossWordsPlan(g.rows, g.vocabulary_size, phase, g.ignored_index)
            if prepared is None:
                shifted = logits.detach()[..., :-1, :].contiguous().reshape(g.reduced_shape)
                targets = labels[..., 1:].contiguous().reshape(g.rows, 1).to(torch.int32)
                padding = plan('target_weights').metadata_shape[0]-g.rows
                metadata = F.pad(targets, (0, 31, 0, padding), value=g.ignored_index)
                logprob = F.log_softmax(shifted, dim=-1)
                # Complete/retire the log-softmax graph BEFORE creating full-size
                # DPS seeds. Do not overlap its temporary planes with those inputs.
                logprob, metadata = self._complete((logprob, metadata), ())
                del shifted, targets
            else:
                logprob, metadata = prepared.logprob, prepared.metadata
            if self._completed_probability_handoff:
                loss, count, logprob, metadata = self._loss_scalars(logprob, metadata)
            else:
                term_name, weight_name = self.prefix+'.terms', self.prefix+'.weights'
                terms_out = self.destinations.buffer(term_name, g.reduced_shape)
                weights_out = self.destinations.buffer(weight_name, g.reduced_shape)
                terms = build_nll_loss_words(plan('loss_terms'))(metadata, logprob, terms_out)
                weights = build_nll_loss_words(plan('target_weights'))(metadata, weights_out)
                # Full logical HW reductions and BF16 scalar/count rounding are
                # deliberate. Do not replace with integer count or block means.
                numerator = terms.sum(dim=(0, 1))
                count = weights.sum(dim=(0, 1))
                loss = numerator/count
                loss, count, logprob, metadata = self._complete((loss, count, logprob, metadata), (term_name, weight_name))
                del terms, weights, terms_out, weights_out, numerator
            if evaluation:
                prepared.logprob = prepared.metadata = None
                self._prepared = None
                self.state = 'idle'
                return loss
            if self.materialize_probability_before_seed:
                if self._completed_probability_handoff:
                    loss, count, probability, metadata = self._complete_logprob_exp(logprob, loss, count, metadata)
                    prepared.logprob = None
                    del logprob
                    loss, count, probability, metadata = self._relay_completed_probability_words(probability, loss, count, metadata)
                else:
                    loss, count, probability, metadata = self._completed_probability_words(
                        logprob, loss, count, metadata)
                    prepared.logprob = None
                    del logprob
            self.state = 'backward'
            if self.vjp_row_tile is not None:
                # Only the owner keeps probability while tile consumers run;
                # do not retain a caller-local alias through final concatenation.
                del probability
                loss, gradient = self._row_tiled_vjp_from_probability(loss, count, metadata,
                    **({} if loss_divisor == 1 else dict(loss_divisor=loss_divisor)))
                del metadata, count
                prepared.logprob = prepared.metadata = None
                self._prepared = None
                self.completed_calls += 1
                self.state = 'idle'
                return loss, gradient
            seed_name = self.prefix+'.negative_seed'
            seed_out = self.destinations.buffer(seed_name, g.reduced_shape)
            seed = build_nll_loss_words(plan('negative_seed'))(metadata, seed_out)
            seed = scale_nll_upstream_seed(seed, loss, loss_divisor)
            safe_count = torch.where(count != 0, count, torch.ones_like(count))
            scaled_seed = seed/safe_count.reshape(1, 1)
            if self.materialize_scaled_seed:
                # Complete the SAME BF16 division before invoking the SAME
                # log-softmax VJP. Retire only our seed destination after its
                # materialized consumer is independent of that backing root.
                # No planner credit until actual signed words/allocations
                # qualify this distinct four-boundary schedule.
                if self.materialize_probability_before_seed:
                    # Probability is already completed and LP retired. Keep
                    # the SAME BF16 division but retire the seed cache here,
                    # rather than returning it from the later VJP graph.
                    # Separate opt-in schedule; no memory credit by flag.
                    loss, scaled_seed = self._complete((loss, scaled_seed), (seed_name,))
                else:
                    loss, scaled_seed, logprob = self._complete(
                        (loss, scaled_seed, logprob), (seed_name,))
                del seed, seed_out
            # Existing ATen/XLA log-softmax VJP, not a reassociated formula.
            if self.materialize_probability_before_seed:
                dshift = self._literal_vjp_from_probability(scaled_seed, probability)
            else:
                dshift = torch.ops.aten._log_softmax_backward_data.default(
                    scaled_seed, logprob, -1, torch.bfloat16)
            # Explicit per-example positive-zero tail. Complete signed words
            # must match the unmodified slice-autograd path before adoption.
            gradient = F.pad(dshift.reshape(g.batch_size, g.sequence_length-1, g.vocabulary_size),
                (0, 0, 0, 1), value=0.0)
            private_names = () if self.materialize_scaled_seed else (seed_name,)
            loss, gradient = self._complete((loss, gradient), private_names)
            if not self.materialize_scaled_seed:
                del seed, seed_out
            del scaled_seed, safe_count, dshift, metadata, count
            if self.materialize_probability_before_seed:
                del probability
                self._probability = None
            else:
                del logprob
            if prepared is not None:
                # Tokens kept by a caller must not retain completed LP buffers.
                prepared.logprob = prepared.metadata = None
                self._prepared = None
            self.completed_calls += 1
            self.state = 'idle'
            return loss, gradient
        except BaseException:
            # Never clear possibly-live buffers or reuse a failed generation.
            self.state = 'failed'
            raise

    def provenance(self):
        schedule = ('logprob_loss_words_scaled_seed_then_vjp_v3' if self.materialize_scaled_seed
            else 'logprob_then_loss_words_then_signed_seed_v2')
        if self.allow_reported_logit_handoff:
            schedule = ('logprob_handoff_loss_words_scaled_seed_then_vjp_v5' if self.materialize_scaled_seed
                else 'logprob_handoff_loss_words_then_signed_seed_v4')
        if self.materialize_probability_before_seed:
            schedule = ('logprob_handoff_loss_words_probability_words_scaled_seed_then_signed_vjp_v7'
                if self.materialize_scaled_seed
                else 'logprob_handoff_loss_words_probability_words_then_signed_vjp_v6')
        if self.vjp_row_tile is not None:
            schedule = 'logprob_handoff_loss_words_probability_words_row_tiled_balanced_signed_vjp_v9'
        if self.stream_gradient_words:
            schedule = 'logprob_handoff_loss_words_probability_words_row_tiled_streamed_words_v10'
        if self.stream_batched_words:
            schedule = BATCHED_WORD_REPLAY_SCHEDULE
        return dict(contract='public_BF16_full_HW_NLL_private_storage_candidate_v1',
            geometry=vars(self.geometry), state=self.state, completed_calls=self.completed_calls,
            targeted_boundaries=self.boundary_calls, full_logical_reduction_shape=self.geometry.reduced_shape,
            BF16_numerator_count_and_division=True, existing_log_softmax_backend_VJP=not self.materialize_probability_before_seed,
            unit_loss_VJP_only=True, explicit_per_example_positive_zero_tail=True,
            owns_only_declared_private_loss_names=True, no_global_tensor_cache=True,
            logprob_materialized_before_private_NLL_destination_allocation=True,
            loss_storage_schedule=schedule,
            scaled_seed_materialized_before_VJP=self.materialize_scaled_seed,
            reported_logit_handoff_enabled=self.allow_reported_logit_handoff,
            completed_logprob_preparations=self.prepared_logprob_calls,
            completed_exp_reuse_calls=self.completed_exp_reuse_calls,
            prepared_generation_pending=self._prepared is not None,
            caller_logit_physical_retirement_NOT_proven_by_metadata=True,
            production_routing=getattr(self,'_integration_bound',False), numerical_or_physical_or_lifecycle_accepted=False,
            **(dict(probability_materialized_before_seed=True, probability_generation_pending=self._probability is not None,
                VJP='literal_existing_BF16_division_Wsum_multiply_subtract_primitives_candidate')
                if self.materialize_probability_before_seed else {}),
            **(dict(vjp_row_tile=self.vjp_row_tile,
                completed_gradient_chunks_pending=self._gradient_chunks is not None,
                gradient_word_assembly=(BATCHED_SINGLE_PUBLICATION_ASSEMBLY
                    if self.single_batched_publication
                    else 'batched_rank3_completed_raw_words_v1' if self.stream_batched_words
                    else 'streamed_completed_raw_words_full_state_v1' if self.stream_gradient_words
                    else 'two_input_balanced_completed_concat_v1'),
                gradient_assembly_pending=self._gradient_next_level is not None or self._pending_gradient_assembly is not None,
                full_logical_HW_numerator_and_count_reductions_unchanged=True,
                per_row_W_reduction_not_split_over_vocabulary=True)
                if self.vjp_row_tile is not None else {}),
            **(dict(streamed_gradient_state_pending=self._gradient_stream_state is not None,
                streamed_gradient_chunk_pending=self._gradient_stream_chunk is not None,
                streamed_gradient_next_row=self._gradient_stream_next_row,
                explicit_previous_state_dependency=not self.single_batched_publication,
                unwritten_pages_initialized_positive_zero=True,
                gradient_word_public_routing=False,gradient_word_physical_memory_accepted=False)
                if self.stream_gradient_words else {}),
            **(dict(batched_raw_word_transport=True,compact_logit_rows='b*(physicalS-1)+t -> b*physicalS+t',
                raw_gradient_state_shape=self.geometry.shape,post_publication_batch_reshape=False,
                removes_only_its_declared_loss_layout_mapping_operations=True,
                memory_credit=False) if self.stream_batched_words else {}))


POLICY = 'public_bf16_nll_private_words_v1'
HANDOFF_POLICY = 'public_bf16_nll_replay_logit_handoff_v2'
BOUNDED_HANDOFF_POLICY = 'public_bf16_nll_replay_row_tiled_vjp_v3'
BOUNDED_REPLAY_ROW_TILE = 128
BOUNDED_REPLAY_SCHEDULE = 'logprob_handoff_loss_words_probability_words_row_tiled_balanced_signed_vjp_v9'
STREAMED_WORD_HANDOFF_POLICY = 'public_bf16_nll_replay_streamed_gradient_words_v4'
STREAMED_WORD_REPLAY_SCHEDULE = 'logprob_handoff_loss_words_probability_words_row_tiled_streamed_words_v10'
ROW_TILED_HANDOFF_POLICIES = (BOUNDED_HANDOFF_POLICY,STREAMED_WORD_HANDOFF_POLICY)
BATCHED_WORD_HANDOFF_POLICY = 'public_bf16_nll_replay_batched_words_v5'
BATCHED_WORD_REPLAY_SCHEDULE = 'raw_rank3_compact_logprob_full_HW_NLL_probability_row_VJP_rank3_words_v11'
BATCHED_SINGLE_PUBLICATION_ASSEMBLY = 'completed_balanced_words_then_one_raw_rank3_publication_v1'
# The older tuple is also imported by independently qualified memory ledgers.
# A new storage implementation must NOT silently borrow their memory credit.
ROW_TILED_STORAGE_POLICIES = (*ROW_TILED_HANDOFF_POLICIES,BATCHED_WORD_HANDOFF_POLICY)
STREAMED_WORD_STORAGE_POLICIES = (STREAMED_WORD_HANDOFF_POLICY,BATCHED_WORD_HANDOFF_POLICY)
PUBLIC_STORAGE_POLICIES = (POLICY,HANDOFF_POLICY,*ROW_TILED_STORAGE_POLICIES)
POLICY_ENV = 'TT_FINETUNE_PUBLIC_BF16_NLL_STORAGE'


def row_tiled_replay_schedule(policy):
    if policy not in ROW_TILED_STORAGE_POLICIES:
        raise ValueError('row-tiled loss requires its explicit replay policy')
    if policy==BATCHED_WORD_HANDOFF_POLICY:return BATCHED_WORD_REPLAY_SCHEDULE
    return STREAMED_WORD_REPLAY_SCHEDULE if policy==STREAMED_WORD_HANDOFF_POLICY else BOUNDED_REPLAY_SCHEDULE


def row_tiled_gradient_assembly(policy):
    row_tiled_replay_schedule(policy)
    if policy==BATCHED_WORD_HANDOFF_POLICY:return 'batched_rank3_completed_raw_words_v1'
    return ('streamed_completed_raw_words_full_state_v1' if policy==STREAMED_WORD_HANDOFF_POLICY
        else 'two_input_balanced_completed_concat_v1')


def _handoff_replay_owner(edges, engine, target):
    """Identify an actual paired head replay, never a model/checkpoint name."""
    from .dense_centered_compiled_replay import (CenteredReplayDeviceEdges,CenteredReplaySelection,
        CenteredCompiledProfile,CenteredCompiledReplay,CONTRACT as CENTERED_CONTRACT,SAFE_STREAMED_CONTRACT)
    if isinstance(edges, CenteredReplayDeviceEdges):
        replay = getattr(target, 'replay', None)
        selection = getattr(target, 'selection', None)
        identity = selection.checkpoint_identity() if callable(getattr(selection, 'checkpoint_identity', None)) else {}
        contract = identity.get('contract')
        # The separate safe-streamed identity is admitted only with the real
        # same-engine/profile/selection replay. All old pairing gates remain.
        represented_centered=(contract == CENTERED_CONTRACT or (
            contract == SAFE_STREAMED_CONTRACT
            and isinstance(selection,CenteredReplaySelection)
            and isinstance(target,CenteredCompiledProfile)
            and isinstance(replay,CenteredCompiledReplay)
            and selection.reference_attention_family == 'safe_streamed'
            and selection.attention_memory_policy == 'two_axis_native_loop_candidate'
            and replay.profile is target and replay.engine is engine))
        if (target is not edges.profile or target.engine is not engine
                or getattr(engine, 'compiled_replay_owner', None) is not replay
                or not getattr(engine, 'compiled_backward_recompute', False)
                or replay is None or not callable(getattr(replay, 'require_head_replay', None))
                or not represented_centered):
            raise ValueError('reported-logit handoff requires the actual paired centered head replay')
        return replay, dict(kind='centered_joint_head_replay', numerical_contract=contract,
            output_caller_sha256=target.head_edges.contract.caller_sha256)
    from .causal_lm import CausalLMDeviceEdges
    from .dense_compiled_affine_causal_edges import DenseCompiledParallelDeviceEdges
    from .dense_compiled_parallel_replay import DenseCompiledParallelReplay, CONTRACT as PARALLEL_CONTRACT
    if type(edges) is DenseCompiledParallelDeviceEdges:
        replay = getattr(engine, 'compiled_replay_owner', None)
        if (target is not edges or type(replay) is not DenseCompiledParallelReplay
                or replay.engine is not engine or edges.compiled_replay_binding.get('owner') is not replay
                or not engine.compiled_backward_recompute or engine.numerical_contract != PARALLEL_CONTRACT
                or edges.final_norm_kind != 'layer_norm' or edges.final_norm_bias is None):
            raise ValueError('reported-logit handoff requires the actual paired parallel affine replay')
        return replay, dict(kind='parallel_affine_head_replay', numerical_contract=PARALLEL_CONTRACT)
    from .streamed_training_engine import StreamedTrainingEngine
    from .streamed_compiled_replay import StreamedCompiledReplay, is_original_compiled_contract
    replay = getattr(engine, '_streamed_compiled_replay_owner', None)
    if (type(edges) is not CausalLMDeviceEdges or target is not edges
            or not isinstance(engine, StreamedTrainingEngine) or not isinstance(replay, StreamedCompiledReplay)
            or not getattr(engine, 'compiled_backward_recompute', False)
            or getattr(replay,'_engine_ref',lambda:None)() is not engine or replay.chain is not engine.chain
            or replay.engine.packed is not engine.packed or replay.contract != engine.numerical_contract
            or not is_original_compiled_contract(replay.contract)):
        raise NotImplementedError('reported-logit handoff has no represented actual head replay for this output owner')
    return replay, dict(kind='streamed_original_head_replay', numerical_contract=replay.contract)


class PublicBF16NLLBinding:
    """One executor's bucket-private owners, with no process-global tensors."""

    def __init__(self, *, target, edges, engine, batch_size, sequence_buckets, destinations, boundary,
            policy=POLICY):
        buckets = tuple(sequence_buckets)
        device = edges.lm_head_weight.device
        if (policy not in PUBLIC_STORAGE_POLICIES or device.type != 'xla' or edges.lm_head_weight.dtype != torch.bfloat16
                or device != engine.device or type(batch_size) is not int or batch_size <= 0
                or not buckets or tuple(sorted(set(buckets))) != buckets
                or engine.packed.shape.batch_size != batch_size
                or tuple(engine.sequence_buckets) != buckets):
            raise ValueError('private public NLL requires actual fixed BF16/XLA executor geometry')
        if policy==STREAMED_WORD_HANDOFF_POLICY and batch_size!=1:
            raise ValueError('streamed gradient words public replay requires its qualified B1 owner')
        if policy==BATCHED_WORD_HANDOFF_POLICY and any(type(s) is not int or s<=0 or s%32 for s in buckets):
            raise ValueError('batched raw word replay requires actual physical tile buckets')
        self.geometries = {s:PublicBF16NLLGeometry(batch_size,s,edges.vocabulary_size,edges.ignored_index) for s in buckets}
        self.target, self.edges, self.engine = target, edges, engine
        self.device, self.head = device, edges.lm_head_weight
        self.destinations, self.boundary, self.owners = destinations, boundary, {}
        self.head_scalar_retirement = False
        self.policy = policy
        self.requires_reported_logit_handoff = policy in (HANDOFF_POLICY,*ROW_TILED_STORAGE_POLICIES)
        self._replay_owner, self.replay_identity = (None, None)
        self._bound_packed = engine.packed
        if self.requires_reported_logit_handoff:
            self._replay_owner, self.replay_identity = _handoff_replay_owner(edges, engine, target)

    def _vjp_row_tile(self, bucket):
        selected = getattr(self, '_selected_replay_memory', {})
        return selected.get('vjp_row_tiles', {}).get(bucket, BOUNDED_REPLAY_ROW_TILE)

    def _single_batched_publication(self, bucket):
        selected = getattr(self, '_selected_replay_memory', {})
        return bucket in selected.get('single_publication_buckets', ())

    def _owner_for_logits(self, logits, labels, *, loss_contract):
        self.validate_idle()
        shape = tuple(logits.shape)
        key=(shape[1] if shape[0]==self._bound_packed.shape.batch_size else shape[:2]) if len(shape)==3 else None
        if (loss_contract != 'public_logits' or len(shape) != 3 or key not in self.geometries
                or shape != self.geometries[key].shape or logits.dtype != torch.bfloat16
                or logits.device != self.device or self.edges.lm_head_weight is not self.head
                or labels.device != self.device or tuple(labels.shape) != shape[:2]):
            raise ValueError('selected private public NLL changed its actual bucket/head/label contract')
        sequence = key
        if sequence not in self.owners:
            self.owners[sequence] = PublicBF16NLLStorage(self.geometries[sequence],
                destinations=self.destinations.scoped(f'B{shape[0]}.S{shape[1]}.V{shape[2]}'),
                boundary=self.boundary, allow_reported_logit_handoff=self.requires_reported_logit_handoff,
                **(dict(materialize_probability_before_seed=True,vjp_row_tile=self._vjp_row_tile(sequence))
                    if self.policy in ROW_TILED_STORAGE_POLICIES else {}),
                **(dict(stream_gradient_words=True) if self.policy in STREAMED_WORD_STORAGE_POLICIES else {}),
                **(dict(stream_batched_words=True, single_batched_publication=self._single_batched_publication(sequence))
                    if self.policy==BATCHED_WORD_HANDOFF_POLICY else {}))
            self.owners[sequence]._integration_bound = True
        return self.owners[sequence]

    def loss_and_logit_gradient(self, logits, labels, *, loss_contract, loss_divisor=1):
        if self.requires_reported_logit_handoff:
            raise RuntimeError('selected replay loss requires its actual two-stage caller handoff')
        from .loss_backward import loss_divisor_options
        return self._owner_for_logits(logits, labels, loss_contract=loss_contract).loss_and_logit_gradient(
            logits,labels,**loss_divisor_options(loss_divisor))

    def _require_handoff_replay(self):
        if not self.requires_reported_logit_handoff or self.policy not in (HANDOFF_POLICY,*ROW_TILED_STORAGE_POLICIES):
            raise RuntimeError('selected loss does not own a reported-logit handoff')
        replay, identity = _handoff_replay_owner(self.edges, self.engine, self.target)
        if (replay is not self._replay_owner or identity != self.replay_identity
                or self.engine.packed is not self._bound_packed or self.edges.lm_head_weight is not self.head
                or getattr(self.engine,'public_bf16_nll_binding',None) is not self
                or getattr(self.target,'_public_bf16_nll_binding',None) is not self):
            raise RuntimeError('reported-logit handoff lost its selected executor/replay identity')

    @property
    def loss_before_decoder_replay(self):
        return (self.policy == BATCHED_WORD_HANDOFF_POLICY and self.replay_identity is not None
                and self.replay_identity['kind'] == 'parallel_affine_head_replay')

    def require_completed_decoder_replay(self, hidden, *, reported):
        self._require_handoff_replay()
        if (not self.loss_before_decoder_replay or not isinstance(hidden, torch.Tensor)
                or hidden.shape != reported.shape or hidden.dtype != reported.dtype
                or hidden.device != reported.device):
            raise ValueError('deferred decoder replay must return its original typed hidden tensor')
        self._replay_owner.require_head_replay(hidden)

    def prepare_logprob(self, logits, labels, *, loss_contract, backward_hidden, loss_divisor=1,
                        before_decoder_replay=False):
        self._require_handoff_replay()
        expected = (*logits.shape[:2], self.head.shape[1])
        if (backward_hidden is None or tuple(backward_hidden.shape) != expected
                or backward_hidden.dtype != torch.bfloat16 or backward_hidden.device != self.device):
            raise ValueError('reported-logit handoff requires actual paired backward hidden geometry')
        if before_decoder_replay:
            replay = self._replay_owner
            if (not self.loss_before_decoder_replay or replay.ready or replay.engine.chain._pending
                    or replay.engine.chain._failed or replay.input_hidden is None
                    or replay.engine.optimizer_state is not replay.parameters
                    or tuple(replay.engine._pending_shape or ()) != expected):
                raise RuntimeError('bounded loss must start from the healthy reported forward generation')
        from .loss_backward import loss_divisor_options
        return self._owner_for_logits(logits, labels, loss_contract=loss_contract).prepare_logprob(
            logits, labels, **loss_divisor_options(loss_divisor))

    def finish_prepared(self, prepared):
        self._require_handoff_replay()
        if (type(prepared) is not _PreparedPublicBF16NLL
                or not any(prepared.owner is owner for owner in self.owners.values())):
            raise RuntimeError('reported-logit handoff token belongs to another executor/bucket')
        return prepared.owner.finish_prepared(prepared)

    def prepare_evaluation(self, logits, labels):
        """Use the selected compact batched loss owner without decoder replay."""
        if self.policy != BATCHED_WORD_HANDOFF_POLICY:
            raise ValueError('evaluation needs the selected compact batched NLL policy')
        owner = self._owner_for_logits(logits, labels, loss_contract='public_logits')
        return owner.prepare_logprob(logits, labels)

    def finish_evaluation(self, prepared):
        self._require_handoff_replay()
        if (type(prepared) is not _PreparedPublicBF16NLL
                or not any(prepared.owner is owner for owner in self.owners.values())):
            raise RuntimeError('evaluation loss generation belongs to another executor or bucket')
        return prepared.owner.finish_evaluation(prepared)

    def select_geometry_replay(self,owner,*,previous_owner):
        """Explicit idle geometry handoff of the same engine/head/optimizer."""
        self._validate_storage_idle()
        engine=self.engine
        chain=engine.chain
        if (engine.packed is not self._bound_packed or self.edges.lm_head_weight is not self.head
                or engine.device != self.device
                or getattr(engine,'public_bf16_nll_binding',None) is not self
                or getattr(self.target,'_public_bf16_nll_binding',None) is not self):
            raise RuntimeError('loss geometry cannot replace its head or optimizer authority')
        if self.requires_reported_logit_handoff:
            from .streamed_compiled_replay import StreamedCompiledReplay
            cache=getattr(engine,'_geometry_replay_owners',{})
            chains=getattr(engine,'_chains',{})
            if (previous_owner is not self._replay_owner
                    or not isinstance(owner,StreamedCompiledReplay)
                    or not isinstance(previous_owner,StreamedCompiledReplay)
                    or owner._engine_ref() is not engine or previous_owner._engine_ref() is not engine
                    or owner.contract != previous_owner.contract
                    or not any(value is previous_owner and chains.get(key) is previous_owner.chain
                               for key,value in cache.items())
                    or not any(value is owner and chains.get(key) is chain for key,value in cache.items())):
                raise RuntimeError('loss geometry requires registered idle owners of the same engine')
            previous_owner.validate_geometry_idle();owner.validate_geometry_idle()
            replay,identity=_handoff_replay_owner(self.edges,engine,self.target)
        else:
            replay,identity=None,None
        shape=chain.packed.shape
        if not 0 < shape.batch_size <= self._bound_packed.shape.batch_size:
            raise ValueError('loss geometry exceeds actual configured batch')
        if self.policy==STREAMED_WORD_HANDOFF_POLICY and shape.batch_size!=1:
            raise ValueError('streamed word loss requires its qualified B1 geometry')
        key=shape.sequence_length if shape.batch_size==self._bound_packed.shape.batch_size else (shape.batch_size,shape.sequence_length)
        geometry=PublicBF16NLLGeometry(shape.batch_size,shape.sequence_length,self.edges.vocabulary_size,self.edges.ignored_index)
        if key in self.geometries and self.geometries[key]!=geometry:
            raise RuntimeError('loss geometry key changed its physical tensor contract')
        self.geometries.setdefault(key,geometry)
        self._replay_owner,self.replay_identity=replay,identity

    def validate_idle(self):
        if getattr(self, 'requires_reported_logit_handoff', False):
            self._require_handoff_replay()
        self._validate_storage_idle()

    def _validate_storage_idle(self):
        if self.destinations.scalar_boundary_retirement_enabled != self.head_scalar_retirement:
            raise RuntimeError('private public NLL scalar lifetime changed after selection')
        if hasattr(self,'_selected_replay_memory') and self._selected_replay_memory['policy']!=self.policy:
            raise RuntimeError('selected replay-loss reservation changed its actual public policy')
        if any(getattr(owner,'stream_batched_words',False) is not (getattr(self,'policy',None)==BATCHED_WORD_HANDOFF_POLICY)
                for owner in self.owners.values()):
            raise RuntimeError('public replay-loss changed its declared raw batch transport policy')
        if getattr(self,'policy',None) in ROW_TILED_STORAGE_POLICIES:
            for sequence,owner in self.owners.items():
                if (owner.geometry is not self.geometries[sequence]
                        or not owner.allow_reported_logit_handoff or not owner.materialize_probability_before_seed
                        or owner.materialize_scaled_seed or owner.vjp_row_tile!=self._vjp_row_tile(sequence)
                        or owner.single_batched_publication is not self._single_batched_publication(sequence)
                        or owner.stream_gradient_words is not (self.policy in STREAMED_WORD_STORAGE_POLICIES)
                        or owner._probability is not None or owner._gradient_chunks is not None
                        or owner._gradient_next_level is not None or owner._pending_gradient_assembly is not None
                        or owner._gradient_stream_state is not None or owner._gradient_stream_chunk is not None
                        or owner._gradient_stream_next_row!=0):
                    raise RuntimeError('bounded replay-loss checkpoint requires its unchanged retired row-tiled owner')
        if any(owner.state != 'idle' or getattr(owner,'_prepared',None) is not None for owner in self.owners.values()):
            raise RuntimeError('private public NLL checkpoint/step requires healthy retired loss owners')

    def checkpoint_identity(self):
        identity = dict(contract=self.policy,physical_geometries=[vars(g) for g in self.geometries.values()],
            logical_reduction='B*(physicalS-1),V full HW BF16 numerator and count',
            seed_zero='observed_TT_positive_zero',backward='existing_BF16_log_softmax_VJP',
            tail='positive_zero_for_each_example',head_and_final_norm_owner_unchanged=True,
            loss_storage_schedule='logprob_then_loss_words_then_signed_seed_v2',
            head_scalar_destination_lifetime='completed_primitive_boundary' if self.head_scalar_retirement else 'persistent_legacy')
        if self.requires_reported_logit_handoff:
            identity.update(loss_storage_schedule='logprob_handoff_loss_words_then_signed_seed_v4',
                reported_logits_lifetime='caller_retired_after_completed_logprob_before_NLL',
                head_forward_roots_retired_after_completed_logprob=True,
                head_replay_identity=self.replay_identity)
        if self.loss_before_decoder_replay:
            identity['reported_loss_schedule'] = 'logit_gradient_completed_before_parallel_decoder_replay'
        if self.policy in ROW_TILED_STORAGE_POLICIES:
            identity.update(loss_storage_schedule=row_tiled_replay_schedule(self.policy),
                backward='literal_BF16_division_Wsum_multiply_subtract_per_row',
                vjp_row_tile=BOUNDED_REPLAY_ROW_TILE,
                gradient_word_assembly=row_tiled_gradient_assembly(self.policy))
        if self.policy==BATCHED_WORD_HANDOFF_POLICY:
            identity.update(compact_logit_transport='raw_rank3_B_S_V_to_B_times_Sminus1_V',
                gradient_transport='raw_rank3_B_S_V_without_final_batch_reshape')
            row_tiles = [self._vjp_row_tile(bucket) for bucket in self.geometries]
            if any(tile != BOUNDED_REPLAY_ROW_TILE for tile in row_tiles):
                del identity['vjp_row_tile']
                identity['vjp_row_tiles'] = row_tiles
            single_publication = [bucket for bucket in self.geometries if self._single_batched_publication(bucket)]
            if single_publication:
                identity['single_publication_buckets'] = single_publication
        return identity

    def provenance(self):
        return dict(**self.checkpoint_identity(),selected=True,opt_in=True,
            actual_loss_owner_calls=sum(o.completed_calls for o in self.owners.values()),
            instantiated_bucket_owners={str(s):o.provenance() for s,o in self.owners.items()},
            owns_only_loss_private_names=True,no_process_global_tensor_cache=True,
            head_scalar_cache_retirement_selected=self.head_scalar_retirement,
            existing_memory_reservation_NOT_reduced=not hasattr(self,'_selected_replay_memory'),
            **({'bound_selected_replay_loss_memory':self._selected_replay_memory}
                if hasattr(self,'_selected_replay_memory') else {}),physical_peak='UNKNOWN',
            model_numerical_or_lifecycle_accepted=False)

    def metrics_publisher(self,publish,packing_audit):
        def selected_publish():
            if (getattr(self.engine,'public_bf16_nll_binding',None) is not self
                    or getattr(self.target,'_public_bf16_nll_binding',None) is not self):
                raise RuntimeError('public NLL metrics lost the actual executor/output binding')
            packing_audit['dense_public_bf16_nll_storage'] = self.provenance()
            return publish()
        return selected_publish


def configure_public_bf16_nll_storage(edges,engine,*,batch_size,sequence_buckets,policy=None):
    """Explicit semantic/geometry selection; default and unsupported are distinct.

    No reduction in admission reservations is made by this installer. Other
    output wrappers need their own integration; never unwrap away their math.
    """
    import os
    selected = os.environ.get(POLICY_ENV,'') if policy is None else policy
    if selected == '':
        return None
    if selected not in PUBLIC_STORAGE_POLICIES:
        raise ValueError('unknown public BF16 NLL storage policy')
    chain = getattr(engine,'chain',None)
    if (getattr(engine,'_pending_shape',None) is not None or getattr(engine,'_pending_gradients',None) is not None
            or getattr(chain,'_pending',False) or getattr(chain,'_failed',False)):
        raise RuntimeError('private public NLL cannot bind during an active or failed training generation')
    from .causal_lm import CausalLMDeviceEdges
    from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
    from .dense_compiled_affine_causal_edges import DenseCompiledParallelDeviceEdges
    from .dense_centered_compiled_replay import CenteredReplayDeviceEdges
    from .dense_projection import DenseDestinations
    from .segmented_resident_engine import _device_data_leaves
    if isinstance(edges,CenteredReplayDeviceEdges):
        target = edges.profile
        if (target.head_edges is not edges.base or target.engine is not engine or target.phase != 'reported'
                or any(phase[-1] != torch.bfloat16 for phase in edges.base.contract.post_head_phases)):
            raise ValueError('centered private NLL lost its actual reported BF16 output owner')
        destinations, boundary = target.head_destinations.scoped('public_nll'), target.boundary
    elif (isinstance(edges,CausalLMDeviceEdges) and type(edges).loss_and_top_gradient in
            (CausalLMDeviceEdges.loss_and_top_gradient,DenseNativeNormDeviceEdges.loss_and_top_gradient)
            or type(edges) is DenseCompiledParallelDeviceEdges and selected == BATCHED_WORD_HANDOFF_POLICY):
        target = edges
        destinations = DenseDestinations(engine.device,namespace=1<<42)
        boundary = lambda values:_device_data_leaves(tuple(values),allow_materialized_aliases=True)
    else:
        raise NotImplementedError('private public NLL has no integrated owner for this actual output semantic')
    if (getattr(target,'_public_bf16_nll_binding',None) is not None
            or getattr(engine,'public_bf16_nll_binding',None) is not None):
        raise RuntimeError('private public NLL cannot replace a live output/executor binding')
    binding = PublicBF16NLLBinding(target=target,edges=edges,engine=engine,batch_size=batch_size,
        sequence_buckets=sequence_buckets,destinations=destinations,boundary=boundary,policy=selected)
    if isinstance(edges,CenteredReplayDeviceEdges):
        target.head_destinations.enable_completed_scalar_retirement()
        binding.head_scalar_retirement = True
    object.__setattr__(target,'_public_bf16_nll_binding',binding)
    engine.public_bf16_nll_binding = binding
    return binding
