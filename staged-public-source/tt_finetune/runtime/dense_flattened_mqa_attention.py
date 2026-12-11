"""Bounded eager MQA with the ACTUAL flattened-head bmm reduction contract.

Separate head gradients rounded to BF16 and then summed are NOT equivalent to
one H*S reduction. Only this distinct consumer uses the combined reduction;
existing grouped GQA, SDPA/Flash and Qwen owners remain untouched. Scratch is
linear in H*S times a bounded key slice, never a retained H*S*S score history.
These component owners are not public model/native qualification.
"""
import torch

from .dense_eager_attention import DenseBoundedEagerAttention
from .dense_native_eager_attention import DenseNativeBoundedEagerAttention
from tt_finetune.kernels.tt_lang_dense_rectangular_matmul import (
    DenseRectangularMatmulPlan, build_dense_rectangular_matmul)


def flattened_mqa_matmul_plan(plan, lhs, rhs, *, role, transpose_a=False, transpose_b=False):
    """Keep ORIGINAL flattened M/N/K phases, not the bounded scratch geometry."""
    if plan.kv_heads != 1:
        raise ValueError('Flattened MQA requires one actual shared KV head')
    rows = plan.query_heads*plan.tokens
    contexts = dict(qk=(rows, plan.tokens), dp=(rows, plan.tokens),
                    pv=(rows, plan.dimension), dq=(rows, plan.dimension),
                    dk=(plan.dimension, plan.tokens), dv=(plan.tokens, plan.dimension))
    if role not in contexts:
        raise ValueError('Flattened MQA matmul requires an explicit original reduction role')
    reference_rows, reference_columns = contexts[role]
    return DenseRectangularMatmulPlan(
        lhs.shape[1] if transpose_a else lhs.shape[0],
        lhs.shape[0] if transpose_a else lhs.shape[1],
        rhs.shape[0] if transpose_b else rhs.shape[1],
        reference_rows, reference_columns, transpose_a, transpose_b, lhs.dtype, lhs.dtype)


class DenseBoundedFlattenedMQAAttention(DenseBoundedEagerAttention):
    def __init__(self, plan, contract, **kwargs):
        if plan.kv_heads != 1:
            raise ValueError('Flattened MQA requires one actual shared KV head')
        super().__init__(plan, contract, **kwargs)

    def _rows(self, tensor, head, start, stop, *, role):
        p = self.plan
        return tensor.reshape(-1, p.dimension)[head*p.tokens+start:head*p.tokens+stop]

    def _columns(self, tensor, start, stop, *, role):
        return tensor[:, start:stop]

    @torch.no_grad()
    def forward(self, context, q, k, v, *, training=True):
        self._validate_inputs(q, k, v)
        p = self.plan
        frame = None if self.dropout_controller is None else self.dropout_controller.frame(training=training)
        if frame is not None:
            context.dropout_frame = frame
        output = self._allocate((p.query_heads*p.tokens, p.dimension), v.dtype)
        key = self._rows(k, 0, 0, p.tokens, role='k')
        value = self._rows(v, 0, 0, p.tokens, role='v')
        for head in range(p.query_heads):
            for start in self._blocks():
                stop = min(start+p.block_tokens, p.tokens)
                query = self._rows(q, head, start, stop, role='q')
                _, probability = self._head_probabilities(query, key, start, head=head)
                probability = self._drop_probability(probability, head, start, frame)
                output[head*p.tokens+start:head*p.tokens+stop] = self._matmul(probability, value, role='pv')
                output, = self._retire(output)
        context.save_for_backward(q, k, v)
        return output.reshape_as(q)

    @torch.no_grad()
    def backward(self, context, gradient):
        p = self.plan
        if (len(context.saved_tensors) != 3 or gradient.device != self.device
                or gradient.shape != (1, p.query_heads, p.tokens, p.dimension)
                or gradient.dtype != torch.bfloat16):
            raise ValueError('Flattened MQA backward needs saved Q/K/V and its BF16 output gradient')
        query, key, value = context.saved_tensors
        self._validate_inputs(query, key, value)
        frame = None
        if self.dropout_owner is not None:
            from .dense_dropout import DenseDropoutFrame
            frame = getattr(context, 'dropout_frame', None)
            if not isinstance(frame, DenseDropoutFrame):
                raise ValueError('Flattened MQA backward needs its immutable saved forward frame')
        dq = self._allocate((p.query_heads*p.tokens, p.dimension), query.dtype)
        dk = self._allocate((p.tokens, p.dimension), key.dtype)
        dv = self._allocate((p.tokens, p.dimension), value.dtype)
        full_key = self._rows(key, 0, 0, p.tokens, role='k')
        full_value = self._rows(value, 0, 0, p.tokens, role='v')
        # dQ rows remain independent. Use the existing exact score/softmax/
        # mask/dropout derivative, with ORIGINAL flattened matmul context.
        for head in range(p.query_heads):
            for start in self._blocks():
                stop = min(start+p.block_tokens, p.tokens)
                row_query = self._rows(query, head, start, stop, role='q')
                row_gradient = self._rows(gradient, head, start, stop, role='dy')
                sm, probability = self._head_probabilities(row_query, full_key, start, head=head)
                ds = self._score_gradient(row_gradient, full_value, sm, probability, start,
                    head=head, frame=frame, query=row_query, key=full_key)
                dq[head*p.tokens+start:head*p.tokens+stop] = self._matmul(ds, full_key, role='dq')
                dq, = self._retire(dq)
        flat_query = query.reshape(p.query_heads*p.tokens, p.dimension)
        flat_gradient = gradient.reshape_as(flat_query)
        for key_start in self._blocks():
            key_stop = min(key_start+p.block_tokens, p.tokens)
            shape = (p.query_heads*p.tokens, key_stop-key_start)
            ds_slice = self._allocate(shape, key.dtype)
            probability_slice = self._allocate(shape, value.dtype)
            for head in range(p.query_heads):
                for start in self._blocks():
                    stop = min(start+p.block_tokens, p.tokens)
                    row_query = self._rows(query, head, start, stop, role='q')
                    row_gradient = self._rows(gradient, head, start, stop, role='dy')
                    sm, probability = self._head_probabilities(row_query, full_key, start, head=head)
                    ds = self._score_gradient(row_gradient, full_value, sm, probability, start,
                        head=head, frame=frame, query=row_query, key=full_key)
                    probability = self._drop_probability(probability, head, start, frame)
                    first, last = head*p.tokens+start, head*p.tokens+stop
                    ds_slice[first:last] = self._columns(ds, key_start, key_stop, role='ds')
                    probability_slice[first:last] = self._columns(probability, key_start, key_stop, role='probability')
                    ds_slice, probability_slice = self._retire(ds_slice, probability_slice)
            # ONE complete H*S reduction, then ONE BF16 output boundary. Do
            # not sum BF16 per-head contributions or accumulate rounded blocks.
            dk[key_start:key_stop] = self._matmul(flat_query, ds_slice, role='dk', transpose_a=True).T
            dv[key_start:key_stop] = self._matmul(probability_slice, flat_gradient, role='dv', transpose_a=True)
            dk, dv = self._retire(dk, dv)
        return dq.reshape_as(query), dk.reshape_as(key), dv.reshape_as(value)


class DenseNativeBoundedFlattenedMQAAttention(DenseNativeBoundedEagerAttention):
    def __init__(self, plan, contract, **kwargs):
        if plan.kv_heads != 1:
            raise ValueError('Flattened MQA requires one actual shared KV head')
        super().__init__(plan, contract, **kwargs)
        if (contract.score_operand_dtype != torch.bfloat16
                or contract.score_output_dtype != torch.bfloat16
                or contract.probability_dtype != torch.bfloat16):
            raise ValueError('Native flattened MQA word operands require represented BF16 boundaries')

    forward = DenseBoundedFlattenedMQAAttention.forward
    backward = DenseBoundedFlattenedMQAAttention.backward

    def _transport(self, source, *, rows, row_start, order, role):
        from tt_finetune.kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
        source_rows, source_columns = source.shape
        owner = build_tt_lang_dense_column_transport(rows=rows, source_rows=source_rows,
            row_start=row_start, source_columns=source_columns, order=order)
        output = self.destinations.buffer(f'eager.flat_mqa.words.{role}.{rows}.{len(order)}',
                                          (rows, len(order)), source.dtype)
        value, = self._retire(owner(source, output))
        return value

    def _rows(self, tensor, head, start, stop, *, role):
        p = self.plan
        return self._transport(tensor.reshape(-1, p.dimension), rows=stop-start,
            row_start=head*p.tokens+start, order=tuple(range(p.dimension)), role=role)

    def _columns(self, tensor, start, stop, *, role):
        return self._transport(tensor, rows=tensor.shape[0], row_start=0,
            order=tuple(range(start, stop)), role=role)

    def _matmul(self, lhs, rhs, *, role, transpose_a=False, transpose_b=False):
        plan = flattened_mqa_matmul_plan(self.plan, lhs, rhs, role=role,
                                        transpose_a=transpose_a, transpose_b=transpose_b)
        owner = build_dense_rectangular_matmul(plan)
        output = self.destinations.buffer(
            f'eager.flat_mqa.{role}.{plan.rows}.{plan.columns}.{lhs.dtype}',
            (plan.rows, plan.columns), lhs.dtype)
        result, = self._retire(owner(lhs, rhs, output))
        return result
