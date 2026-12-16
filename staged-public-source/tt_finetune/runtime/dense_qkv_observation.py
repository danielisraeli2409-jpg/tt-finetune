"""Observe fused channel layout through the actual attention consumer.

Runs a tiny host-only tagged operand through a shallow, isolated attention
view. No model weights, training RNG, full attention, or device program is
used. The first score/SDPA operation is intercepted before it executes.
Repeated eager KV needs a second probe through the PV consumer with a
diagnostic score and distinct batch, token and channel tags.
Unknown/custom consumers remain unrepresented rather than name-dispatched.
This proves channel ordering only, not native execution or attention math.
"""
from copy import copy
from dataclasses import dataclass
import inspect

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode
import torch.nn.functional as F

from .dense_qkv import FusedQKVLayout


class _Captured(Exception):
    pass


class _ObserveScoreInputs(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.query = self.key = self.value = None

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        name = str(operation)
        if name.startswith('aten._scaled_dot_product_') and len(args) >= 3:
            self.query,self.key,self.value = args[:3]
            raise _Captured()
        if name in ('aten.bmm.default','aten.matmul.default'):
            self.query,self.key = args[0],args[1].transpose(-1,-2)
            raise _Captured()
        if name == 'aten.baddbmm.default':
            self.query,self.key = args[1],args[2].transpose(-1,-2)
            raise _Captured()
        return operation(*args,**(kwargs or {}))


class _TaggedProjection(nn.Module):
    def __init__(self, width,batch_size=1):
        super().__init__()
        self.width = width
        self.batch_size = batch_size

    def forward(self, hidden):
        if self.batch_size!=1:
            return torch.arange(1,self.batch_size*self.width+1,dtype=torch.float32).reshape(self.batch_size,1,-1).expand(
                -1,hidden.shape[1],-1).contiguous()
        return torch.arange(1,self.width+1,dtype=torch.float32).reshape(1,1,-1).expand(
            hidden.shape[0],hidden.shape[1],-1).contiguous()


class _ObserveSDPAInputs(TorchFunctionMode):
    def __init__(self, observer):
        super().__init__()
        self.observer = observer

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is torch.matmul and len(args)>=2 and args[0].ndim==args[1].ndim==4:
            # Actual high-level score is intercepted before bundled Torch's
            # global 4D matmul-to-einsum override. No score executes here and
            # layout still requires exact channel tags, not numeric guesses.
            self.observer.query,self.observer.key=args[0],args[1].transpose(-1,-2)
            raise _Captured()
        if function is F.scaled_dot_product_attention:
            self.observer.query,self.observer.key,self.observer.value = args[:3]
            raise _Captured()
        return function(*args,**(kwargs or {}))


@dataclass(frozen=True)
class FusedQKVObservation:
    layout: FusedQKVLayout | None
    reason: str
    intercepted_operation: str = 'first attention score or SDPA'


def _observe_repeated_fused_consumers(attention, projection_attribute, supplied, *,
                                      batch, tokens, query_heads, kv_heads, dimension, width):
    """Use the existing tagged score/PV observation before grouping KV."""
    from .dense_input_edges import _isolated_modules
    from .dense_partial_qkv_observation import _Captured as _ConsumersCaptured
    from .dense_partial_qkv_observation import _Consumers, _Functions, _Projection, _token_major

    if batch * tokens * (width + 1) >= 2**24:
        raise ValueError('Fused QKV diagnostic tags exceed exact FP32 integer geometry')
    view = _isolated_modules(attention)
    observer = _Consumers(view)
    view._modules[projection_attribute] = _Projection('qkv', width, 0, width + 1, observer)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad(), observer, _Functions(observer):
            view(**supplied)
    except _ConsumersCaptured:
        pass
    if (observer.kind != 'eager' or observer.calls != ['qkv']
            or any(value is None for value in (observer.query, observer.key, observer.value))
            or any(value.shape != (batch, query_heads, tokens, dimension)
                   for value in (observer.query, observer.key, observer.value))):
        raise ValueError('Fused grouped QKV requires actual head-major score and PV consumers')
    operands = tuple(_token_major(value, heads=heads, query_heads=query_heads,
        tokens=tokens, dimension=dimension, batch_size=batch) for value, heads in
        ((observer.query, query_heads), (observer.key, kv_heads), (observer.value, kv_heads)))
    return operands, observer.retained[0]


def observe_fused_qkv_layout(attention, *, projection_attribute, query_heads, kv_heads,
                            head_dimension, hidden_dimension, rotary_dimension=0,batch_size=1):
    if type(batch_size) is not int or batch_size<=0:
        return FusedQKVObservation(None,'Invalid observed actual batch geometry')
    if not projection_attribute or '.' in projection_attribute:
        return FusedQKVObservation(None,'Nested fused projection requires an explicit isolated view')
    if rotary_dimension and rotary_dimension > head_dimension:
        return FusedQKVObservation(None,'Invalid observed rotary geometry')
    view = copy(attention)
    view._modules = dict(attention._modules)
    width = (query_heads+2*kv_heads)*head_dimension
    view._modules[projection_attribute] = _TaggedProjection(width,batch_size)
    sequence = 2
    arguments = dict(hidden_states=torch.zeros(batch_size,sequence,hidden_dimension),attention_mask=None,
        residual=torch.zeros(batch_size,sequence,hidden_dimension),
        head_mask=None,layer_past=None,past_key_values=None,output_attentions=False,use_cache=False,
        cache_position=torch.arange(sequence),position_ids=torch.arange(sequence).reshape(1,-1).expand(batch_size,-1),
        position_embeddings=(torch.ones(batch_size,sequence,rotary_dimension),torch.zeros(batch_size,sequence,rotary_dimension)),
        alibi=torch.zeros(batch_size*query_heads,1,sequence))
    signature = inspect.signature(view.forward)
    supplied = {name:arguments[name] for name in signature.parameters if name in arguments}
    missing = [name for name,p in signature.parameters.items() if p.default is inspect.Parameter.empty
               and p.kind not in (p.VAR_POSITIONAL,p.VAR_KEYWORD) and name not in supplied]
    if missing:
        return FusedQKVObservation(None,f'Unrepresented required attention inputs: {missing}')
    observer = _ObserveScoreInputs()
    try:
        # Even an unfamiliar consumer that executes dropout before scoring
        # must not change the user's subsequent adapter/training seed stream.
        with torch.random.fork_rng(devices=[]),torch.no_grad(),observer,_ObserveSDPAInputs(observer):
            view(**supplied)
    except _Captured:
        pass
    except (RuntimeError,TypeError,ValueError,AttributeError,KeyError) as error:
        return FusedQKVObservation(None,f'Host channel probe could not observe consumer: {type(error).__name__}: {error}')
    if observer.query is None or observer.key is None:
        return FusedQKVObservation(None,'No represented attention score operation was observed')

    def token_major(value,heads):
        if tuple(value.shape) == (batch_size,heads,sequence,head_dimension):
            return value.transpose(1,2)
        if tuple(value.shape) == (batch_size*heads,sequence,head_dimension):
            return value.reshape(batch_size,heads,sequence,head_dimension).transpose(1,2)
        raise ValueError('Observed score operands have unrepresented logical geometry')

    tagged = None
    try:
        query = token_major(observer.query,query_heads)
        key = token_major(observer.key,kv_heads)
        value = None if observer.value is None else token_major(observer.value,kv_heads)
    except ValueError as error:
        if (batch_size == 1 or rotary_dimension or not 0 < kv_heads < query_heads or query_heads % kv_heads
                or observer.value is not None
                or observer.key.shape != (batch_size, query_heads, sequence, head_dimension)):
            return FusedQKVObservation(None,str(error))
        try:
            (query, key, value), tagged = _observe_repeated_fused_consumers(
                attention, projection_attribute, supplied, batch=batch_size, tokens=sequence,
                query_heads=query_heads, kv_heads=kv_heads, dimension=head_dimension, width=width)
        except (RuntimeError, TypeError, ValueError, AttributeError, KeyError) as grouped_error:
            return FusedQKVObservation(None, str(grouped_error))
    proved_grouped_consumers = tagged is not None
    positions = slice(None) if proved_grouped_consumers else slice(1)
    if tagged is None:
        tagged = _TaggedProjection(width,batch_size)(arguments['hidden_states'])
    candidates = [FusedQKVLayout(order,query_heads,kv_heads,head_dimension)
                  for order in ('concat_qkv','kv_grouped_qkv')]
    candidates += [FusedQKVLayout('partitioned_qvk',query_heads,kv_heads,head_dimension,p)
                   for p in range(1,kv_heads+1) if query_heads%p == 0 and kv_heads%p == 0]
    matches = []
    for layout in candidates:
        expected = layout.split(tagged)
        # Identity position tables cover the represented split-half RoPE
        # interface. Other positional transformations must not be guessed.
        # The first position is identity for zero-phase rotary providers that
        # own their own cached tables instead of accepting supplied tables.
        # Unknown nonidentity transformations still cannot produce a match.
        if (torch.equal(query[:, positions], expected[0][:, positions])
                and torch.equal(key[:, positions], expected[1][:, positions])
                and (value is None or torch.equal(value[:, positions], expected[2][:, positions]))):
            matches.append(layout)
    if not matches:
        return FusedQKVObservation(None,'Observed channels do not match a represented fused layout')
    chosen = matches[0]
    if any(any(not torch.equal(a,b) for a,b in zip(chosen.split(tagged),other.split(tagged)))
           for other in matches[1:]):
        return FusedQKVObservation(None,'Consumer leaves multiple distinct channel layouts ambiguous')
    if proved_grouped_consumers:
        return FusedQKVObservation(chosen, 'Actual grouped Q/K/V tags identify reversible fused storage',
                                   'grouped QK score and PV')
    return FusedQKVObservation(chosen,'Actual tagged Q/K(/V) consumer identifies reversible fused storage')
