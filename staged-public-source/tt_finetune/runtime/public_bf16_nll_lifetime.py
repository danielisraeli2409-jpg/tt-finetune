"""Explicit completed-logit/LP lifetimes; original BF16 operators unchanged.

Only the detached-loss storage policy binds this owner. It owns bucket-private
generation tokens, not head/decoder/optimizer state. No numerical acceptance
or capacity claim follows from selecting the policy.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .public_bf16_nll_storage import PublicBF16NLLStorage, _PreparedPublicBF16NLL
from tt_finetune.kernels.tt_lang_nll_loss_words import NLLLossWordsPlan, build_nll_loss_words
from tt_finetune.kernels.tt_lang_nll_probability_words import NLLProbabilityWordsPlan, build_nll_probability_words

LOSS_LIFETIME_CONTRACT = 'completed_compact_full_HW_scalars_exp_then_distinct_raw_probability_relay_v1'

@dataclass
class _CompactToken:
    owner: object
    geometry: object
    generation: int
    compact: torch.Tensor
    metadata: torch.Tensor
    consumed: bool = False
    loss_divisor: int = 1

class PublicBF16NLLLifetimeStorage(PublicBF16NLLStorage):
    _completed_probability_handoff = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.allow_reported_logit_handoff or not self.stream_batched_words:
            raise ValueError('compact handoff requires the actual explicit raw-batched NLL owner')
        self._compact_token = None
        self.compact_preparations = self.detached_logprob_preparations = 0

    def prepare_logprob(self, logits, labels):
        raise RuntimeError('detached loss requires completed compact logits before log-softmax')

    @torch.no_grad()
    def prepare_compact(self, logits, labels, *, loss_divisor=1):
        from .loss_backward import require_loss_divisor
        require_loss_divisor(loss_divisor)
        self._require_inputs(logits, labels)
        if self._compact_token is not None or self._prepared is not None or (not self.stream_batched_words):
            raise RuntimeError('compact handoff requires a fresh healthy output generation')
        self.state = 'compacting'
        try:
            g = self.geometry
            compact, names = self._compact_logit_words(logits.detach())
            targets = labels[..., 1:].contiguous().reshape(g.rows, 1).to(torch.int32)
            plan = NLLLossWordsPlan(g.rows, g.vocabulary_size, 'target_weights', g.ignored_index)
            metadata = F.pad(targets, (0, 31, 0, plan.metadata_shape[0] - g.rows), value=g.ignored_index)
            compact, metadata = self._complete((compact, metadata), names)
            self._prepared_loss_divisor = loss_divisor
            self._compact_token = _CompactToken(self, g, self.completed_calls + 1, compact, metadata,
                loss_divisor=loss_divisor)
            self.state = 'compact_ready'
            self.compact_preparations += 1
            return self._compact_token
        except BaseException:
            self.state = 'failed'
            raise

    @torch.no_grad()
    def finish_compact(self, token):
        if type(token) is _CompactToken:
            from .loss_backward import require_loss_divisor
            require_loss_divisor(token.loss_divisor)
        if type(token) is _CompactToken and token.loss_divisor != getattr(self, '_prepared_loss_divisor', 1):
            raise RuntimeError('Compact NLL loss divisor changed before backward')
        if type(token) is not _CompactToken or token is not self._compact_token or token.owner is not self or (token.geometry is not self.geometry) or (token.generation != self.completed_calls + 1) or token.consumed or (self.state != 'compact_ready') or (self._prepared is not None) or (tuple(token.compact.shape) != self.geometry.reduced_shape) or (token.compact.dtype != torch.bfloat16) or (token.compact.device != self.device):
            raise RuntimeError('compact handoff changed its actual owner/geometry/generation')
        self.state = 'detached_logprob'
        try:
            logprob = F.log_softmax(token.compact, dim=-1)
            logprob, metadata = self._complete((logprob, token.metadata), ())
            prepared = _PreparedPublicBF16NLL(self, self.geometry, self.completed_calls + 1, logprob, metadata,
                loss_divisor=token.loss_divisor)
            token.consumed = True
            token.compact = token.metadata = None
            self._compact_token = None
            self._prepared = prepared
            self.prepared_logprob_calls += 1
            self.detached_logprob_preparations += 1
            self.state = 'logprob_ready'
            return prepared
        except BaseException:
            self.state = 'failed'
            raise

    def _loss_scalars(self, logprob, metadata):
        g = self.geometry
        term_name, weight_name = (self.prefix + '.terms', self.prefix + '.weights')
        terms_out = self.destinations.buffer(term_name, g.reduced_shape)
        terms = build_nll_loss_words(NLLLossWordsPlan(g.rows, g.vocabulary_size, 'loss_terms', g.ignored_index))(metadata, logprob, terms_out)
        numerator = terms.sum(dim=(0, 1))
        numerator, logprob, metadata = self._complete((numerator, logprob, metadata), (term_name,))
        del terms, terms_out
        weights_out = self.destinations.buffer(weight_name, g.reduced_shape)
        weights = build_nll_loss_words(NLLLossWordsPlan(g.rows, g.vocabulary_size, 'target_weights', g.ignored_index))(metadata, weights_out)
        count = weights.sum(dim=(0, 1))
        loss = numerator / count
        loss, count, logprob, metadata = self._complete((loss, count, logprob, metadata), (weight_name,))
        del weights, weights_out, numerator
        self.staged_scalar_calls = getattr(self, 'staged_scalar_calls', 0) + 1
        return (loss, count, logprob, metadata)

    def _complete_logprob_exp(self, logprob, loss, count, metadata):
        if self._probability is not None or tuple(logprob.shape) != self.geometry.reduced_shape or logprob.dtype != torch.bfloat16 or (logprob.device != self.device):
            raise RuntimeError('completed exp requires this fresh actual logprob generation')
        probability = torch.exp(logprob)
        loss, count, probability, metadata = self._complete((loss, count, probability, metadata), ())
        self._probability = probability
        self.completed_exp_calls = getattr(self, 'completed_exp_calls', 0) + 1
        return (loss, count, probability, metadata)

    def _relay_completed_probability_words(self, probability, loss, count, metadata):
        if probability is not self._probability:
            raise RuntimeError('raw probability relay lost its completed exp authority')
        name = self.prefix + '.probability'
        destination = self.destinations.buffer(name, self.geometry.reduced_shape)
        value = build_nll_probability_words(NLLProbabilityWordsPlan(self.geometry.rows, self.geometry.vocabulary_size))(probability, destination)
        loss, count, value, metadata = self._complete((loss, count, value, metadata), (name,))
        self._probability = value
        self.completed_exp_relay_calls = getattr(self, 'completed_exp_relay_calls', 0) + 1
        return (loss, count, value, metadata)

    def provenance(self):
        return dict(super().provenance(), loss_lifetime_contract=LOSS_LIFETIME_CONTRACT, compact_token_pending=self._compact_token is not None, compact_preparations=self.compact_preparations, detached_logprob_preparations=self.detached_logprob_preparations, staged_scalar_calls=getattr(self, 'staged_scalar_calls', 0), completed_exp_calls=getattr(self, 'completed_exp_calls', 0), completed_exp_relay_calls=getattr(self, 'completed_exp_relay_calls', 0), original_full_HW_BF16_reductions_and_probability_exp_unchanged=True, caller_must_retire_reported_logits_between_methods=True, LP_retired_before_distinct_probability_relay_allocation=True)
