"""Original FP32 causal NLL words with a joined final-port reduction."""
from contextlib import contextmanager
from contextvars import ContextVar
import itertools

import torch
import torch.nn.functional as F

from tt_finetune.kernels.tt_lang_nll_loss_words import (
    NLLLossWordsPlan, build_nll_loss_words,
)
from tt_finetune.kernels.tt_lang_nll_target_mask_words import (
    NLLTargetMaskWordsPlan, build_nll_target_mask_words,
)
from tt_finetune.runtime.dense_projection import DenseDestinations
from tt_finetune.runtime.public_bf16_nll_storage import PublicBF16NLLStorage
from tt_finetune.kernels.tt_lang_fp32_causal_gradient_words import (
    CausalGradientWordsPlan, build_causal_gradient_words,
)
from tt_finetune.kernels.tt_lang_fp32_row_assembly import FP32RowAssemblyPlan, build_row_assembly

_namespaces = itertools.count(1 << 46)
_source_unit_loss = ContextVar('promoted_fp32_source_unit_loss', default=False)
_plane_name = 'fp32_nll.shared_full_word_plane'
_gradient_name = 'fp32_nll.prepared_causal_gradient'


@contextmanager
def source_unit_loss_scope(accumulation_steps):
    marker = _source_unit_loss.set(type(accumulation_steps) is int and accumulation_steps == 1)
    try:
        yield
    finally:
        _source_unit_loss.reset(marker)


def fp32_nll_row_tile(vocabulary_size):
    # At most 64 MiB for one ordinary FP32 row tile, and at most 128 rows.
    # The single /32 row tile remains explicit even for very wide vocabularies.
    return min(128,max(32,((64 << 20)//(vocabulary_size*4)//32)*32))


def source_unit_loss_enabled():
    return _source_unit_loss.get()


class FP32NLLWords:
    def __init__(self, *, rows, vocabulary_size, ignored_index, device, boundary):
        NLLLossWordsPlan(rows, vocabulary_size, 'target_weights', ignored_index)
        self.rows, self.vocabulary_size = rows, vocabulary_size
        self.ignored_index, self.device = ignored_index, torch.device(device)
        self.destinations = DenseDestinations(self.device, namespace=next(_namespaces))
        self.boundary = boundary
        self.boundary_calls = self.completed_calls = 0
        self.state = 'idle'
        self.row_tile = fp32_nll_row_tile(vocabulary_size)
        self._inflight = None

    def _complete(self, outputs, names=()):
        return PublicBF16NLLStorage._complete(self, outputs, names)

    def prepare_outputs(self, plan):
        """Place the original scratch in the layouts its first consumers use."""
        prepare_static_storage(self)
        rows = min(self.row_tile, self.rows)
        name = 'fp32_nll.early_layout_priming_chunk'
        scratch = self.destinations.buffer(name, (rows, self.vocabulary_size), dtype=torch.float32)
        scratch, = self._complete((scratch,), (name,))
        first = build_row_assembly(FP32RowAssemblyPlan(self.rows, self.vocabulary_size, 0, rows))
        previous = self._assembly_storage
        primed, = self._complete((first(scratch, previous),))
        self._assembly_storage = self.destinations.rebind_after_boundary(
            _plane_name, source=previous, replacement=primed, retired_tensors=(primed,))
        gradient_seed = self.destinations.buffer(_gradient_name, plan.output_shape, dtype=torch.float32)
        gradient, = self._complete((gradient_seed,))
        expanded, = self._complete((build_causal_gradient_words(plan)(primed, gradient),))
        self._gradient_output = self.destinations.rebind_after_boundary(
            _gradient_name, source=gradient_seed, replacement=expanded, retired_tensors=(expanded,))
        self._gradient_expansion = build_causal_gradient_words(plan)
        self._pending_gradient = None

    def loss_and_causal_gradient(self, logits, labels):
        if self._pending_gradient is not None:
            raise RuntimeError('Previous FP32 causal gradient still owns its unfinished head VJP')
        targets = labels[:, 1:].contiguous().reshape(-1)
        loss, compact = self.unit_loss_and_gradient(logits, targets)
        self._pending_gradient = self._gradient_expansion(compact, self._gradient_output)
        return loss, self._pending_gradient

    def finish_causal_gradient(self, completed):
        if self._pending_gradient is None:
            raise RuntimeError('FP32 causal gradient completion requires an active head VJP')
        _, _, gradient = completed
        self._gradient_output = self.destinations.rebind_after_boundary(
            _gradient_name, source=self._gradient_output, replacement=gradient, retired_tensors=completed)
        self._pending_gradient = None

    def _mask(self, metadata, phase, rows):
        name = f'fp32_tiled_nll.{phase}.R{rows}'
        output = self.destinations.buffer(name, (rows, self.vocabulary_size))
        if phase == 'positive':
            operation = build_nll_target_mask_words(
                NLLTargetMaskWordsPlan(rows, self.vocabulary_size))
        elif phase == 'weights':
            operation = build_nll_loss_words(NLLLossWordsPlan(
                rows, self.vocabulary_size, 'target_weights', self.ignored_index))
        else:
            raise ValueError('only original exact 0/1 masks are represented')
        value = operation(metadata, output).float()
        value, = self._complete((value,), (name,))
        return value

    def _metadata(self, targets, begin, rows):
        plan = NLLTargetMaskWordsPlan(rows, self.vocabulary_size)
        value = targets[begin:begin+rows].reshape(rows, 1).to(torch.int32)
        return F.pad(value, (0, 31, 0, plan.padded_rows-rows), value=self.ignored_index)

    @torch.no_grad()
    def unit_loss_and_gradient(self, logits, targets):
        if (self.state != 'idle' or self.device.type != 'xla'
                or logits.device != self.device or logits.dtype != torch.float32
                or logits.ndim != 3 or logits.shape[-1] != self.vocabulary_size
                or logits.shape[0]*(logits.shape[1]-1) != self.rows
                or targets.device != self.device or targets.dtype not in (torch.int32, torch.int64)
                or tuple(targets.shape) != (self.rows,)):
            raise ValueError('FP32 tiled NLL requires its healthy fixed unit-VJP owner')
        try:
            self.state = 'forward_terms'
            _start_plane(self)
            for begin in range(0, self.rows, self.row_tile):
                rows = min(self.row_tile, self.rows-begin)
                metadata = self._metadata(targets, begin, rows)
                logprob = _raw_row_logprob(self, logits, begin, rows)
                logprob, metadata = self._complete((logprob, metadata))
                positive = self._mask(metadata, 'positive', rows)
                weights = self._mask(metadata, 'weights', rows)
                negative = -positive
                terms = torch.where(positive != 1.0, positive, negative * logprob)
                self._inflight = (terms * weights,)
                terms, = self._complete(self._inflight)
                _publish_plane(self, terms, begin, defer_final=True)
                self._inflight = None
                del terms, logprob, metadata, positive, weights, negative
            numerator = _reduce_plane(self)

            self.state = 'forward_count'
            _start_plane(self)
            for begin in range(0, self.rows, self.row_tile):
                rows = min(self.row_tile, self.rows-begin)
                metadata = self._metadata(targets, begin, rows)
                metadata, = self._complete((metadata,))
                weights = self._mask(metadata, 'weights', rows)
                _publish_plane(self, weights, begin, defer_final=True)
                del weights
                del metadata
            count = _reduce_plane(self)
            loss, count = self._complete((numerator / count, count))
            del numerator

            self.state = 'backward'
            safe_count = torch.where(count != 0, count, torch.ones_like(count))
            safe_count, = self._complete((safe_count,))
            _start_plane(self)
            for begin in range(0, self.rows, self.row_tile):
                rows = min(self.row_tile, self.rows-begin)
                metadata = self._metadata(targets, begin, rows)
                logprob = _raw_row_logprob(self, logits, begin, rows)
                logprob, metadata = self._complete((logprob, metadata))
                positive = self._mask(metadata, 'positive', rows)
                weights = self._mask(metadata, 'weights', rows)
                scaled = ((-positive) * weights) / safe_count.reshape(1, 1)
                scaled, logprob = self._complete((scaled, logprob))
                del positive, weights, metadata
                self._inflight = (torch.ops.aten._log_softmax_backward_data.default(
                    scaled, logprob, -1, torch.float32),)
                gradient, = self._complete(self._inflight)
                _publish_plane(self, gradient, begin)
                self._inflight = None
                del gradient, scaled, logprob
            gradient = _finish_plane(self)
            self.completed_calls += 1
            self.state = 'idle'
            return loss, gradient
        except BaseException:
            self.state = 'failed'
            raise


def _raw_row_logprob(owner, logits, begin, rows):
    from tt_finetune.kernels.tt_lang_fp32_causal_row_words import CausalRowWordsPlan, build_causal_row_words
    B, S, V = map(int, logits.shape)
    name = f'fp32_tiled_nll.raw_causal_input.R{rows}'
    output = owner.destinations.buffer(name, (rows, V), dtype=torch.float32)
    gathered = build_causal_row_words(CausalRowWordsPlan(B, S, V, begin, rows))(logits.detach(), output)
    gathered, = owner._complete((gathered,), (name,))
    logprob = F.log_softmax(gathered, dim=-1)
    logprob, = owner._complete((logprob,))
    return logprob


def prepare_static_storage(owner):
    if getattr(owner, '_assembly_storage', None) is not None:
        return
    assert owner.state == 'idle'
    output = owner.destinations.buffer(_plane_name, (owner.rows, owner.vocabulary_size), dtype=torch.float32)
    actual, = owner._complete((output,))
    owner._assembly_storage = owner.destinations.rebind_after_boundary(
        _plane_name, source=output, replacement=actual, retired_tensors=(actual,))
    owner._assembly_pending = None
    owner._assembly_next = 0


def _start_plane(owner):
    if getattr(owner, '_assembly_storage', None) is None:
        # Prefer explicit preparation before the training head allocates logits.
        raise RuntimeError('FP32 full word plane must be explicitly prepared before training')
    if owner._assembly_pending is not None or owner._assembly_next != 0:
        raise RuntimeError('cannot restart an incomplete FP32 publication generation')


def _publish_plane(owner, tensor, begin, *, defer_final=False):
    assert begin == owner._assembly_next and owner._assembly_pending is None
    plan = FP32RowAssemblyPlan(owner.rows, owner.vocabulary_size, begin, tensor.shape[0])
    output = owner._assembly_storage
    args = (tensor, output) if plan.first else (tensor, owner._assembly_storage, output)
    owner._assembly_pending = build_row_assembly(plan)(*args)
    owner._assembly_next += plan.rows
    if not (defer_final and owner._assembly_next == owner.rows):
        published, = owner._complete((owner._assembly_pending,))
        _rebind_completed(owner, published, (published,))


def _rebind_completed(owner, published, completed):
    owner._assembly_storage = owner.destinations.rebind_after_boundary(
        _plane_name, source=owner._assembly_storage, replacement=published, retired_tensors=completed)
    owner._assembly_pending = None


def _reduce_plane(owner):
    if owner._assembly_next != owner.rows or owner._assembly_pending is None:
        raise RuntimeError('FP32 reduction requires the last publication and all previous rows')
    # The final raw writer and literal full HW reduction share one graph.
    # Keep the plane as an actual output and join both before rebinding it.
    plane = owner._assembly_pending
    scalar, published = owner._complete((plane.sum(dim=(0, 1)), plane))
    _rebind_completed(owner, published, (scalar, published))
    owner._assembly_next = 0
    return scalar


def _finish_plane(owner):
    if owner._assembly_next != owner.rows or owner._assembly_pending is not None:
        raise RuntimeError('FP32 plane consumer precedes complete ordered publication')
    owner._assembly_next = 0
    return owner._assembly_storage


def prepare_source_loss(engine, sequences, vocabulary_size, ignored_index):
    """Select the existing word owner for a fixed wide unit-VJP Source request."""
    if not _source_unit_loss.get() or len(engine.sequence_buckets) != 1 or len(sequences) != 1:
        return None
    batch = engine.packed.shape.batch_size
    if batch != 1:
        from .dense_phased_sequential_engine import PhasedSequentialTrainingEngine
        from .dense_two_axis_phased_attention import COMPACT
        from .dense_ordinal_affine_engine import OrdinalAffineTrainingEngine
        from .dense_ordinal_mqa_attention import COMPACT as ORDINAL_COMPACT

        profile = engine.profile
        phased = isinstance(engine,PhasedSequentialTrainingEngine) and profile.attention_memory_policy==COMPACT
        affine = (isinstance(engine,OrdinalAffineTrainingEngine) and profile.promoted_layer_bindings is not None
                  and profile.promoted_probability_plans is not None
                  and profile.attention_memory_policy==ORDINAL_COMPACT)
        if not (phased or affine) or profile.batch_size!=batch:
            return None
    sequence, = sequences
    if (sequence % 32 or engine.head.dtype not in (torch.bfloat16, torch.float32)
            or engine.device.type != 'xla'):
        return None
    from torch_xla.core import xla_model as xm

    plan = CausalGradientWordsPlan(batch, sequence, vocabulary_size)
    host_rng = torch.get_rng_state()
    device = str(engine.device)
    device_rng = xm.get_rng_state(device)
    owner = FP32NLLWords(rows=plan.source_shape[0], vocabulary_size=vocabulary_size,
                        ignored_index=ignored_index, device=engine.device, boundary=engine._boundary)
    owner.prepare_outputs(plan)
    if not torch.equal(host_rng, torch.get_rng_state()) or device_rng != xm.get_rng_state(device):
        raise RuntimeError('FP32 causal loss workspace preparation changed RNG state')
    return owner
