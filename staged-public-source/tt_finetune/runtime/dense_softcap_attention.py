"""Observed BF16 nonlinear score prefix, bounded eager owner, experimental.

No Flash rewrite, backend switch or public admission. The ACTUAL selected
eager consumer must expose scale/div/tanh/mul BEFORE its additive mask. A
softcap attribute or a finite SDPA call is not proof of that operation.
Existing plain eager/Flash callers reject this distinct typed contract.
"""
from dataclasses import dataclass, fields, replace
import math
import sys

import torch
from torch import nn

from .dense_activation_expression import DenseActivationExpression, observe_dense_activation_expression
from .dense_attention_semantics import (
    DenseAttentionExecutionContract, _ExecutionObservation, observe_attention_execution_contract)
from .dense_eager_attention import DenseBoundedEagerAttention
from .dense_native_eager_attention import DenseNativeBoundedEagerAttention
from .dense_eager_mask import DenseEagerMaskContract
from .dense_projection import DenseDestinations
from .dense_score_pipeline import DenseOrderedScorePipeline


class _ScoreSteps(nn.Module):
    """Replay ONLY the ATen prefix recorded from the actual eager consumer.

    The adjoint is the observed operator autograd graph, not a guessed staged
    derivative of a similar curve. This component does not represent custom
    outer-attention autograd or unknown score operators.
    """
    def __init__(self, steps):
        super().__init__()
        self.steps = steps

    def forward(self, source):
        for operation, scalar, dtype in self.steps:
            if operation == 'tanh':
                source = torch.tanh(source)
            else:
                source = source * scalar if operation == 'mul' else source / scalar
            if source.dtype != dtype:
                raise ValueError('actual score prefix cannot invent a cast boundary')
        return source


def _require_steps(steps):
    if (not isinstance(steps, tuple) or not steps or any(not isinstance(step, tuple) or len(step) != 3 for step in steps)):
        raise ValueError('softcap score prefix requires its literal typed operation sequence')
    tanh = [index for index, (op, scalar, dtype) in enumerate(steps) if op == 'tanh']
    if len(tanh) != 1 or tanh[0] < 1 or tanh[0] != len(steps) - 2:
        raise ValueError('softcap needs exactly one tanh with actual div before and mul after')
    index = tanh[0]
    before, after = steps[index-1], steps[index+1]
    if before[0] != 'div' or after[0] != 'mul' or before[1] != after[1]:
        raise ValueError('softcap must retain the actual same positive div/mul literal')
    for operation, scalar, dtype in steps:
        if dtype != torch.bfloat16 or operation not in ('mul', 'div', 'tanh'):
            raise ValueError('softcap only owns actual BF16 scalar/tanh boundaries')
        if operation == 'tanh':
            if scalar is not None:
                raise ValueError('tanh cannot acquire an invented scalar')
        elif isinstance(scalar, bool) or not isinstance(scalar, (int, float)) or not math.isfinite(scalar) or scalar <= 0:
            raise ValueError('softcap requires actual finite positive scalars')


@dataclass(frozen=True)
class DenseSoftcapAttentionContract(DenseAttentionExecutionContract):
    score_steps: tuple = ()
    score_expression: DenseActivationExpression | None = None
    mask_after_expression_observed: bool = False

    def plain_contract(self):
        # Used ONLY to validate/reuse common geometry, lifetime and reduction
        # machinery. It must never escape as the execution/provenance authority.
        return DenseAttentionExecutionContract(**{field.name: getattr(self, field.name)
            for field in fields(DenseAttentionExecutionContract)})

    def requires_streamed_sdpa(self):
        raise ValueError('nonlinear eager scores must not be treated as streamed SDPA')

    def requires_default_flash(self, head_dimension):
        raise ValueError('nonlinear eager scores must not be treated as default Flash')

    def requires_bounded_eager(self):
        raise ValueError('nonlinear scores need their distinct softcap owner, not plain bounded eager')

    def requires_softcap_eager(self):
        self.plain_contract().requires_bounded_eager()
        _require_steps(self.score_steps)
        if (not isinstance(self.score_expression, DenseActivationExpression)
                or self.query_scale_operations or self.probability_dropout is not None
                or self.score_operand_dtype != torch.bfloat16 or self.softmax_input_dtype != torch.float32
                or self.softmax_output_dtype != torch.float32 or not self.mask_after_expression_observed):
            raise ValueError('softcap needs actual BF16 prefix/F32 softmax/additive-after/no-dropout consumer')
        phases = tuple(step for step in self.score_steps if step[0] != 'tanh')
        if phases != self.score_scale_operations:
            raise ValueError('softcap prefix lost or reordered an actual score scalar boundary')
        if self.score_expression != observe_dense_activation_expression(_ScoreSteps(self.score_steps)):
            raise ValueError('softcap expression and recorded actual prefix/adjoint differ')

    def provenance(self):
        value = super().provenance()
        value.update(score_transform=dict(contract='actual_bf16_score_softcap_prefix_v1',
            steps=tuple((op, scalar, str(dtype)) for op, scalar, dtype in self.score_steps),
            expression=self.score_expression.provenance(), mask_after_expression_observed=self.mask_after_expression_observed,
            native_numerical_accepted=False, custom_attention_adjoint_owned=False))
        return value


class _SoftcapExecutionObservation(_ExecutionObservation):
    def __init__(self, helper=None, position=None,mask=None):
        super().__init__()
        self.prefix, self.mask_adds = [], 0
        self.helper,self.position=helper,position
        self.position_frame,self.position_calls=None,0
        self.mask_values=set() if mask is None else {id(mask)}
        if mask is not None:
            self.retained.append(mask)

    def profile(self,frame,event,result):
        if self.helper is None or frame.f_code is not self.helper.__code__:
            return
        if event=='call':
            values=tuple(frame.f_locals.get(name) for name in frame.f_code.co_varnames[:4])
            if (self.position_frame is not None or len(values)!=4 or not all(isinstance(v,torch.Tensor) for v in values)
                    or self.tags.get(id(values[0]))!='q' or self.tags.get(id(values[1]))!='k'
                    or values[0].ndim!=4 or values[1].ndim!=4
                    or any(value.dtype!=torch.bfloat16 for value in values)
                    or values[2].shape!=values[3].shape or tuple(values[2].shape)!=(1,2,self.position.head_dimension)):
                raise ValueError('softcap position must consume actual direct Q/K and the observed shared BF16 tables')
            self.position_frame=(frame,values)
        elif event=='return':
            if self.position_frame is None or self.position_frame[0] is not frame:
                raise ValueError('softcap position helper call/return lineage is not represented')
            _,(q,k,cosine,sine)=self.position_frame
            from .dense_fp32_split_position import _words
            from tt_finetune.kernels.full_attention_exact_math import rotate_half
            if (not isinstance(result,tuple) or len(result)!=2 or not all(_words(value,
                    source*cosine.unsqueeze(1)+rotate_half(source)*sine.unsqueeze(1))
                    for source,value in zip((q,k),result,strict=True))):
                raise ValueError('actual position return differs from its observed BF16 helper contract')
            self.tag(result[0],'q')
            self.tag(result[1],'k')
            self.position_calls+=1
            self.position_frame=None

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        name, kwargs = str(function), kwargs or {}
        if args and isinstance(args[0],torch.Tensor) and id(args[0]) in self.mask_values:
            if (name not in ('aten.slice.Tensor','aten.alias.default','aten.detach.default','aten.clone.default')
                    or name=='aten.slice.Tensor' and (
                        (args[2] if len(args)>2 else 0) not in (0,None)
                        or (args[4] if len(args)>4 else 1)!=1)):
                raise ValueError('softcap mask has an unrepresented transform before its consumer')
            result=function(*args,**kwargs)
            if result.shape!=args[0].shape or result.dtype!=args[0].dtype:
                raise ValueError('softcap mask cannot change the actual supplied prefix geometry/dtype')
            self.mask_values.add(id(result))
            self.retained.append(result)
            return result
        role = self.tags.get(id(args[0])) if args and isinstance(args[0], torch.Tensor) else None
        roles = [self.tags.get(id(value)) for value in args if isinstance(value, torch.Tensor)]
        if name == 'aten.tanh.default' and role == 'scores':
            if self.mask_adds or any(step[0] == 'tanh' for step in self.prefix):
                raise ValueError('softcap tanh must occur exactly once BEFORE mask addition')
            result = function(*args, **kwargs)
            self.prefix.append(('tanh', None, result.dtype))
            return self.tag(result, 'scores')
        if name in ('aten.mul.Tensor', 'aten.div.Tensor') and role == 'scores':
            if self.mask_adds:
                raise ValueError('softcap prefix cannot move scalar phases after the mask')
            result = super().__torch_dispatch__(function, types, args, kwargs)
            self.prefix.append(self.score_operations[-1])
            return result
        if name in ('aten.add.Tensor', 'aten.add_.Tensor', 'aten.where.self', 'aten.maximum.default') and 'scores' in roles:
            _require_steps(tuple(self.prefix))
            if (name != 'aten.add.Tensor' or kwargs.get('alpha', 1) != 1 or self.mask_adds
                    or len(args) != 2 or not all(isinstance(value, torch.Tensor) for value in args)
                    or roles != ['scores', None] or args[0].dtype != torch.bfloat16 or args[1].dtype != torch.bfloat16
                    or id(args[1]) not in self.mask_values):
                raise ValueError('softcap only owns actual score-plus-mask addition AFTER its full prefix')
            self.mask_adds += 1
        return super().__torch_dispatch__(function, types, args, kwargs)


def observe_softcap_attention_execution_contract(attention, **geometry):
    """Actual selected eager consumer only; never silently switch its backend."""
    if geometry.get('probe_attention_mask') is None:
        raise ValueError('softcap observation requires its actual additive mask consumer')
    position=helper=None
    if geometry.get('rotary_dimension',0):
        from .dense_bf16_split_position_observation import observe_bf16_split_position,actual_split_helper
        position=observe_bf16_split_position(attention,head_dimension=geometry['head_dimension'],
            rotary_dimension=geometry['rotary_dimension'])
        helper=actual_split_helper(attention)
    if sys.getprofile() is not None:
        raise ValueError('softcap observation must not replace an existing Python profiler')
    observer = _SoftcapExecutionObservation(helper,position,geometry['probe_attention_mask'])
    try:
        if helper is not None:
            sys.setprofile(observer.profile)
        actual = observe_attention_execution_contract(attention, _execution_observer=observer, **geometry)
    finally:
        if helper is not None:
            sys.setprofile(None)
    if position is not None:
        if observer.position_calls!=1:
            raise ValueError('softcap needs exactly one actual BF16 position helper consumer')
        actual=replace(actual,position_provenance=tuple(position.provenance().items()))
    if actual.algorithm != 'eager' or observer.mask_adds != 1:
        raise ValueError('selected interface did not execute the actual softcap/additive consumer')
    steps = tuple(observer.prefix)
    _require_steps(steps)
    result = DenseSoftcapAttentionContract(**{field.name: getattr(actual, field.name)
        for field in fields(DenseAttentionExecutionContract)}, score_steps=steps,
        score_expression=observe_dense_activation_expression(_ScoreSteps(steps)), mask_after_expression_observed=True)
    result.requires_softcap_eager()
    return result


class _SoftcapOwner:
    def _bind_softcap(self, contract, mask_contract, destinations=None):
        if not isinstance(contract, DenseSoftcapAttentionContract):
            raise ValueError('softcap execution requires its distinct actual typed consumer')
        contract.requires_softcap_eager()
        if (not isinstance(mask_contract, DenseEagerMaskContract) or mask_contract.score_mask_operation != 'additive'
                or mask_contract.mask_dtype != torch.bfloat16 or mask_contract.clamp_min is not None
                or mask_contract.mask_after_phase != len(contract.score_scale_operations)):
            raise ValueError('softcap execution needs its typed finite additive mask AFTER the complete prefix')
        # Zero scalar phases here: ALL prefix phases are in the distinct actual
        # expression. Reuse only the existing exact BF16 additive boundary.
        self.softcap_mask = DenseOrderedScorePipeline(mask_contract, score_dtype=torch.bfloat16,
            scalar_phases=(), mask_after_phase=0)
        if destinations is not None:
            if not isinstance(destinations, DenseDestinations):
                raise ValueError('softcap needs the ONE shared typed destination authority')
        self.softcap_destination_parent = destinations
        self.ordered_mask = None  # Never expose the plain scalar-only pipeline as authority.
        self.contract = contract

    def _score_destinations(self, value):
        if self.softcap_destination_parent is None:
            return None
        # A final partial block can have a different row count. Both scopes
        # still use ONE serial allocator; never resize live DPS destinations.
        return self.softcap_destination_parent.scoped(f'eager.softcap.{value.shape[0]}.{value.shape[1]}')

    def _score_logits(self, q, k):
        raw = self._matmul(q, k, role='qk', transpose_b=True)
        scores, _saved = self.contract.score_expression.forward(raw, destinations=self._score_destinations(raw))
        return scores

    def _probabilities(self, q, k, start):
        scores = self._score_logits(q,k)
        scores = self.softcap_mask.forward(scores, DenseBoundedEagerAttention._allowed(self, start, len(q)),
            destinations=self._score_destinations(scores))
        probabilities = scores.float().softmax(dim=-1)
        return self._retire(probabilities, probabilities.bfloat16())

    def _score_gradient(self, do, v, softmax, probability, start, *, head=None, frame=None, query=None, key=None):
        if query is None or key is None:
            raise ValueError('softcap derivative requires its original bounded score operands')
        dp = self._matmul(do, v, role='dp', transpose_b=True)
        ds = torch.ops.aten._softmax_backward_data.default(dp.float(), softmax, -1, torch.float32).bfloat16()
        ds, = self._retire(ds)
        raw = self._matmul(query, key, role='qk', transpose_b=True)
        _value, checkpoint = self.contract.score_expression.forward(raw, destinations=self._score_destinations(raw))
        # Addition's derivative is identity. Do not overwrite it with a Boolean
        # mask derivative or retain S*S checkpoints from the original forward.
        result = self.contract.score_expression.backward(checkpoint, ds)
        return self._retire(result)[0]


class DenseSoftcapBoundedEagerAttention(_SoftcapOwner, DenseBoundedEagerAttention):
    def __init__(self, plan, contract, *, mask_contract):
        if not isinstance(contract, DenseSoftcapAttentionContract):
            raise ValueError('softcap execution requires actual typed consumer')
        contract.requires_softcap_eager()
        super().__init__(plan, contract.plain_contract(), mask_contract=mask_contract)
        self._bind_softcap(contract, mask_contract)


class _SoftcapRowArena:
    """Head-major 2D handoff; never materialize an aliasing 4D input view.

    The qualified compiler's 4D materialization can change signed-zero words
    in the original 2D buffer before any attention math executes. This opt-in
    owner keeps the full-query reduction and typed GQA sum of bounded eager,
    but extracts private head/block operands instead of selecting 4D aliases.
    Existing attention owners and their public handoffs are unchanged.
    """
    def _validate_rows(self, q, k, v):
        p, c = self.plan, self.contract
        if (q.shape != (p.query_heads*p.tokens, p.dimension)
                or k.shape != (p.kv_heads*p.tokens, p.dimension) or v.shape != k.shape
                or q.dtype != c.score_operand_dtype or k.dtype != c.score_operand_dtype
                or v.dtype != torch.bfloat16 or any(value.device != self.device for value in (q,k,v))):
            raise ValueError('softcap row arena requires original head-major 2D geometry/dtypes/device')

    def _rows(self, tensor, head, start, stop, *, role):
        return tensor[head*self.plan.tokens+start:head*self.plan.tokens+stop].clone()

    def _columns(self, tensor, start, stop, *, role):
        return tensor[:,start:stop].clone()

    @torch.no_grad()
    def forward_rows(self, context, q, k, v):
        self._validate_rows(q,k,v)
        p = self.plan
        output = self._allocate(q.shape,v.dtype)
        for head in range(p.query_heads):
            kv = head//(p.query_heads//p.kv_heads)
            key = self._rows(k,kv,0,p.tokens,role='k')
            value = self._rows(v,kv,0,p.tokens,role='v')
            for start in self._blocks():
                stop = min(start+p.block_tokens,p.tokens)
                query = self._rows(q,head,start,stop,role='q')
                _, probability = self._head_probabilities(query,key,start,head=head)
                output[head*p.tokens+start:head*p.tokens+stop] = self._matmul(probability,value,role='pv')
                output, = self._retire(output)
        context.save_for_backward(q,k,v)
        return output

    @torch.no_grad()
    def backward_rows(self, context, gradient):
        p = self.plan
        if len(context.saved_tensors) != 3:
            raise ValueError('softcap row adjoint requires only its saved original Q/K/V')
        q,k,v = context.saved_tensors
        self._validate_rows(q,k,v)
        if gradient.shape != q.shape or gradient.dtype != torch.bfloat16 or gradient.device != self.device:
            raise ValueError('softcap row adjoint requires head-major 2D BF16 gradient')
        dq,dk,dv = (self._allocate(value.shape,value.dtype) for value in (q,k,v))
        group = p.query_heads//p.kv_heads
        for kv in range(p.kv_heads):
            key = self._rows(k,kv,0,p.tokens,role='k')
            value = self._rows(v,kv,0,p.tokens,role='v')
            key_heads,value_heads = [],[]
            for head in range(kv*group,(kv+1)*group):
                kh,vh = self._allocate(key.shape,k.dtype),self._allocate(value.shape,v.dtype)
                for start in self._blocks():
                    stop = min(start+p.block_tokens,p.tokens)
                    query = self._rows(q,head,start,stop,role='q')
                    do = self._rows(gradient,head,start,stop,role='dy')
                    sm, probability = self._head_probabilities(query,key,start,head=head)
                    ds = self._score_gradient(do,value,sm,probability,start,head=head,query=query,key=key)
                    dq[head*p.tokens+start:head*p.tokens+stop] = self._matmul(ds,key,role='dq')
                    dq, = self._retire(dq)
                for key_start in self._blocks():
                    key_stop = min(key_start+p.block_tokens,p.tokens)
                    ds_slice = self._allocate((p.tokens,key_stop-key_start),k.dtype)
                    probability_slice = self._allocate(ds_slice.shape,v.dtype)
                    for start in self._blocks():
                        stop = min(start+p.block_tokens,p.tokens)
                        query = self._rows(q,head,start,stop,role='q')
                        do = self._rows(gradient,head,start,stop,role='dy')
                        sm, probability = self._head_probabilities(query,key,start,head=head)
                        ds = self._score_gradient(do,value,sm,probability,start,head=head,query=query,key=key)
                        ds_slice[start:stop] = self._columns(ds,key_start,key_stop,role='ds')
                        probability_slice[start:stop] = self._columns(probability,key_start,key_stop,role='probability')
                        ds_slice,probability_slice = self._retire(ds_slice,probability_slice)
                    # Preserve the complete S reduction and Q.T@dS BEFORE
                    # transpose. Never accumulate rounded per-block gradients.
                    full_query = self._rows(q,head,0,p.tokens,role='q')
                    full_gradient = self._rows(gradient,head,0,p.tokens,role='dy')
                    kh[key_start:key_stop] = self._matmul(full_query,ds_slice,role='dk',transpose_a=True).T
                    vh[key_start:key_stop] = self._matmul(probability_slice,full_gradient,role='dv',transpose_a=True)
                    kh,vh = self._retire(kh,vh)
                if group > 1 and p.block_tokens >= p.tokens:
                    kh = self._retain_group_gradient(kh,role='key',group_head=head-kv*group)
                    vh = self._retain_group_gradient(vh,role='value',group_head=head-kv*group)
                key_heads.append(kh)
                value_heads.append(vh)
            dk[kv*p.tokens:(kv+1)*p.tokens] = key_heads[0] if group==1 else torch.stack(key_heads).sum(dim=0)
            dv[kv*p.tokens:(kv+1)*p.tokens] = value_heads[0] if group==1 else torch.stack(value_heads).sum(dim=0)
            dk,dv = self._retire(dk,dv)
        return dq,dk,dv


class DenseSoftcapRowArenaAttention(_SoftcapRowArena, DenseSoftcapBoundedEagerAttention):
    """CPU row-layout component oracle, not native/model qualification."""


class DenseNativeSoftcapBoundedEagerAttention(_SoftcapRowArena, _SoftcapOwner, DenseNativeBoundedEagerAttention):
    def __init__(self, plan, contract, *, device, destinations, mask_contract):
        if not isinstance(contract, DenseSoftcapAttentionContract):
            raise ValueError('native softcap execution requires actual typed consumer')
        contract.requires_softcap_eager()
        super().__init__(plan, contract.plain_contract(), device=device, destinations=destinations, mask_contract=mask_contract)
        self._bind_softcap(contract, mask_contract, destinations)

    def forward(self, *args, **kwargs):
        raise ValueError('native softcap requires forward_rows: no unqualified materialized 4D input aliases')

    def backward(self, *args, **kwargs):
        raise ValueError('native softcap requires backward_rows: no unqualified materialized 4D input aliases')

    def _transport(self, source, *, rows, row_start, order, role):
        from tt_finetune.kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
        source_rows,columns = source.shape
        operation = build_tt_lang_dense_column_transport(rows=rows,source_rows=source_rows,
            row_start=row_start,source_columns=columns,order=order)
        destination = self.destinations.buffer(f'eager.softcap.words.{role}.{rows}.{len(order)}',
            (rows,len(order)),source.dtype)
        value, = self._retire(operation(source,destination))
        return value

    def _rows(self, tensor, head, start, stop, *, role):
        return self._transport(tensor,rows=stop-start,row_start=head*self.plan.tokens+start,
            order=tuple(range(self.plan.dimension)),role=role)

    def _columns(self, tensor, start, stop, *, role):
        return self._transport(tensor,rows=tensor.shape[0],row_start=0,
            order=tuple(range(start,stop)),role=role)
