"""Typed unrounded affine-norm caller to a shared BF16 frozen causal head.

The public BF16 normalized tensor is not necessarily the compiled linear's
actual caller. Keep the observed FP32 affine result until mixed-dtype matmul;
the BF16 head adjoint and existing exact variance/mean owner remain unchanged.
Only linear statistics survive forward, no duplicate FP32 vocabulary matrix.
"""
from .physical_memory_policy import (estimated_memory_rejected)
import torch

from .dense_compiled_affine_caller import DenseCompiledAffineCallerNorm
from tt_finetune.kernels.tt_lang_fp32_caller_frozen_head import (
    frozen_head_shape, build_fp32_caller_frozen_head)

CONTRACT = 'compiled_affine_FP32_caller_shared_BF16_frozen_head_BF16_result_v1'


def admit_unrounded_head_memory(previous, *, buckets, hidden_width, budget_bytes,batch_size=1):
    """Additional active caller only; existing logits and norm reserves stay."""
    if (type(batch_size) is not int or batch_size<=0
            or not isinstance(previous,dict) or type(previous.get('estimated_device_bytes')) is not int
            or previous['estimated_device_bytes']<=0 or not isinstance(buckets,tuple) or not buckets
            or any(type(s) is not int or s<=0 or s%32 for s in buckets)
            or type(hidden_width) is not int or hidden_width<=0 or hidden_width%32
            or type(budget_bytes) is not int or budget_bytes<=0):
        raise ValueError('unrounded head reserve needs actual positive tiled geometry and byte estimates')
    reserve = 4 * batch_size * max(buckets) * hidden_width
    total = previous['estimated_device_bytes'] + reserve
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('unrounded frozen head caller exceeds budget; NOT measured capacity proof')
    return dict(previous, estimated_device_bytes=total,
        unrounded_head_caller_reserve_bytes=reserve,
        unrounded_head_active_bucket_MAX_not_SUM=True,
        frozen_head_FP32_weight_duplicate_bytes=0,
        unrounded_head_reserve_NOT_measured_physical_peak=True)


class DenseCompiledFrozenHead:
    def __init__(self, normalizer, weight, *, records,batch_size=1):
        if (type(batch_size) is not int or batch_size<=0
                or not isinstance(normalizer, DenseCompiledAffineCallerNorm)
                or normalizer.rows%batch_size or normalizer.rows//batch_size%32
                or not isinstance(weight, torch.Tensor) or weight.ndim != 2
                or weight.dtype != torch.bfloat16 or weight.requires_grad
                or weight.device != normalizer.device
                or not isinstance(records, list)):
            raise ValueError('unrounded causal head needs its typed affine owner and shared frozen BF16 matrix')
        self.rows, self.width = normalizer.rows, normalizer.width
        self.batch_size,self.sequence_length=batch_size,self.rows//batch_size
        self.shape = frozen_head_shape((self.rows, self.width), tuple(weight.shape))
        self.normalizer, self.weight = normalizer, weight
        self.pending, self.failed, self.generation = None, False, 0
        self.record = dict(contract=CONTRACT, physical_rows=self.rows, hidden_width=self.width,
            vocabulary=self.shape[1], caller_dtype='torch.float32', frozen_dtype='torch.bfloat16',
            result_dtype='torch.bfloat16', forward_completed=0, backward_completed=0,
            forward_only_completed=0,
            pending=False, frozen_weight_shared=True, FP32_frozen_weight_duplicate_bytes=0,
            logits_destination='active_invocation_only_not_retained_in_inactive_buckets',
            physical_peak='UNKNOWN', numerical_accepted=False)
        records.append(self.record)

    def validate_idle(self):
        if self.failed or self.pending is not None:
            raise RuntimeError('unrounded causal head requires healthy idle same-generation ownership')

    def project(self, hidden, *, save_backward=True):
        self.validate_idle()
        if type(save_backward) is not bool:
            raise ValueError('unrounded head checkpoint selection must be explicit boolean')
        if (hidden.shape != (self.batch_size, self.sequence_length, self.width) or hidden.dtype != torch.bfloat16
                or hidden.device != self.normalizer.device):
            raise ValueError(f'unrounded causal head changed its actual admitted B{self.batch_size} BF16 hidden geometry')
        if hidden.device.type != 'xla':
            raise NotImplementedError('unrounded frozen causal head has no CPU training fallback')
        needs_backward=save_backward and hidden.requires_grad and torch.is_grad_enabled()
        return _UnroundedFrozenHeadFunction.apply(hidden, self, needs_backward)


class _UnroundedFrozenHeadFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, owner, save_backward):
        owner.validate_idle()
        owner.generation += 1
        ctx.owner, ctx.generation = owner, owner.generation
        norm = owner.normalizer
        try:
            caller, saved = norm.forward_for_linear(hidden.reshape(owner.rows, owner.width))
            rounded, raw = norm.consume_linear_caller(caller)
            leaves = norm._boundary((rounded, raw, *saved.tensors))
            owner.pending = saved.rebind(lambda values: leaves[2:])
            owner.record['pending'] = True
            # Preserve both retired seams of the component-proven caller.
            matrix, = norm._boundary((leaves[1].reshape(owner.rows, owner.width),))
            operation = build_fp32_caller_frozen_head(lhs_shape=tuple(matrix.shape), rhs_shape=tuple(owner.weight.shape))
            output = torch.empty(owner.shape, dtype=torch.bfloat16, device=hidden.device)
            result, = norm._boundary((operation(matrix, owner.weight, output),))
            owner.record['forward_completed'] += 1
            if not save_backward:
                owner.pending = None
                owner.record['pending'] = False
                owner.record['forward_only_completed'] += 1
            return result.reshape(owner.batch_size, owner.sequence_length, owner.shape[1])
        except BaseException:
            owner.failed = True
            raise

    @staticmethod
    def backward(ctx, gradient):
        owner, norm = ctx.owner, ctx.owner.normalizer
        if (owner.failed or owner.pending is None or owner.generation != ctx.generation
                or gradient.shape != (owner.batch_size, owner.sequence_length, owner.shape[1])
                or gradient.dtype != torch.bfloat16 or gradient.device != owner.weight.device):
            raise RuntimeError('unrounded causal head lost its exact pending BF16 adjoint generation')
        try:
            # Actual Original TT: BF16 dLogits @ shared BF16 head -> BF16,
            # then the existing FP32 gamma/variance/mean derivative. Preserve
            # its consumer-owned final retirement (no new norm-output fence).
            upstream = gradient.reshape(owner.rows, owner.shape[1]) @ owner.weight
            upstream, = norm._boundary((upstream,))
            result = norm.backward(owner.pending, upstream)
            owner.pending = None
            owner.record['pending'] = False
            owner.record['backward_completed'] += 1
            return result.reshape(owner.batch_size, owner.sequence_length, owner.width), None, None
        except BaseException:
            owner.failed = True
            raise
