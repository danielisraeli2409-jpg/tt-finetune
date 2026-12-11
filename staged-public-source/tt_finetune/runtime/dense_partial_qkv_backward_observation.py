"""Observe actual two-owner PEFT dX arrivals, without modifying its graph.

CPU structural evidence only: not a native numerical acceptance. Existing
autograd input-view nodes are hooked; no artificial identity/backward nodes,
fake adapters, model-name routing or writes to checkpoint/optimizer parameters.
Do not infer internal branch arrival order by reversing forward module calls.
"""
from dataclasses import dataclass
import inspect

import torch

from .dense_input_edges import _isolated_modules
from .dense_attention_return_observation import _Readonly
from .packed_state import _active_adapter
from .dense_separate_qkv_backward_observation import _actual_detached_identity_input


@dataclass(frozen=True)
class PartialQKVBackwardObservation:
    arrivals: tuple[tuple[str, str], ...]
    observed_tokens: tuple[int, int] = (2, 3)

    def __post_init__(self):
        if (not isinstance(self.arrivals, tuple) or len(self.arrivals)!=4
                or self.observed_tokens!=(2,3)
                or any(not isinstance(item,tuple) or len(item)!=2 for item in self.arrivals)):
            raise ValueError('partial backward needs four actual typed branch arrivals')
        roles={role for role,_ in self.arrivals}
        if (roles not in ({'q','kv'},{'qk','v'})
                or set(self.arrivals)!={(role,phase) for role in roles for phase in ('base','adapter')}
                or any(self.arrivals[index][0]!=self.arrivals[index+1][0] for index in (0,2))):
            raise ValueError('partial backward has unrepresented interleaved owner/branch arrivals')

    @property
    def projection_order(self):
        return tuple(self.arrivals[index][0] for index in (0,2))

    def adapter_first(self, role):
        if role not in self.projection_order:
            raise ValueError('partial backward cannot select an unobserved projection owner')
        return next(phase for owner,phase in self.arrivals if owner==role)=='adapter'

    def provenance(self):
        return dict(arrivals=self.arrivals, observed_tokens=self.observed_tokens,
                    scope='actual_CPU_PEFT_structural_arrival_not_native_numerical_qualification',
                    hooks_add_autograd_nodes=False)


def observe_partial_qkv_backward(attention, *, projection_attributes, hidden_dimension):
    if (not isinstance(projection_attributes,dict) or set(projection_attributes) not in ({'q','kv'},{'qk','v'})
            or len(set(projection_attributes.values()))!=2
            or type(hidden_dimension) is not int or hidden_dimension<=0):
        raise ValueError('partial backward requires two actual projection paths and hidden geometry')
    orders=[]
    for tokens in (2,3):
        view=_isolated_modules(attention).train()
        arrivals,handles,retained=[],[],[]
        def input_arrivals(role, phase,*,dora=False):
            def forward_hook(module, inputs, output):
                if phase=='adapter'and _actual_detached_identity_input(inputs,width=hidden_dimension,dora=dora):
                    return
                if (len(inputs)!=1 or not isinstance(output,torch.Tensor)
                        or output.dtype!=torch.bfloat16 or inputs[0].dtype!=torch.bfloat16):
                    raise ValueError('partial backward requires actual BF16 base/adapter inputs')
                node=output.grad_fn
                while type(node).__name__ in ('ViewBackward0','UnsafeViewBackward0'):
                    node=node.next_functions[0][0]
                kind=type(node).__name__
                if kind not in ('AddmmBackward0','MmBackward0'):
                    raise ValueError('partial backward input does not use the represented linear graph')
                source_node=node.next_functions[1 if kind=='AddmmBackward0' else 0][0]
                if (type(source_node).__name__!='ViewBackward0'
                        or type(source_node.next_functions[0][0]).__name__!='AccumulateGrad'
                        or source_node.next_functions[0][0].variable is not source):
                    raise ValueError('partial projection does not consume the actual shared hidden leaf')
                def arrived(grad_inputs, grad_outputs):
                    if len(grad_inputs)!=1 or grad_inputs[0].shape!=source.shape:
                        raise ValueError('partial branch gradient changed its actual shared input geometry')
                    arrivals.append((role,phase,grad_inputs[0].detach().clone()))
                handles.append(source_node.register_hook(arrived))
                retained.append(source_node)
            return forward_hook
        try:
            for role,path in projection_attributes.items():
                owner=view.get_submodule(path)
                adapter=_active_adapter(owner)
                base=owner.get_base_layer()
                a=owner.lora_A[adapter]
                b=owner.lora_B[adapter]
                if (any(value.device.type!='cpu' or value.dtype!=torch.bfloat16
                        for value in (base.weight,a.weight,b.weight))
                        or not isinstance(a,torch.nn.Linear) or not isinstance(b,torch.nn.Linear)):
                    raise ValueError('partial backward requires loaded CPU BF16 ordinary PEFT projections')
                handles.append(base.register_forward_hook(input_arrivals(role,'base')))
                handles.append(a.register_forward_hook(input_arrivals(role,'adapter',
                    dora=bool(getattr(owner,'use_dora',{}).get(adapter,False)))))
            with torch.random.fork_rng(devices=[]), torch.enable_grad(), _Readonly(view):
                torch.manual_seed(3407+tokens)
                source=torch.randn(1,tokens,hidden_dimension,dtype=torch.bfloat16,requires_grad=True)
                values=dict(hidden_states=source,attention_mask=None,head_mask=None,layer_head_mask=None,
                    layer_past=None,past_key_value=None,past_key_values=None,
                    use_cache=False,output_attentions=False,position_ids=torch.arange(tokens).reshape(1,tokens),
                    cache_position=torch.arange(tokens))
                signature=inspect.signature(view.forward)
                if any(name not in values and parameter.default is inspect.Parameter.empty
                        and parameter.kind not in (parameter.VAR_POSITIONAL,parameter.VAR_KEYWORD)
                        for name,parameter in signature.parameters.items()):
                    raise ValueError('partial backward consumer has unrepresented required inputs')
                output=view(**{name:values[name] for name in signature.parameters if name in values})
                output=output[0] if isinstance(output,tuple) and output else output
                if not isinstance(output,torch.Tensor) or output.shape!=source.shape:
                    raise ValueError('partial backward consumer has unrepresented output geometry')
                dx,=torch.autograd.grad(output,(source,),torch.randn_like(output))
            observed=PartialQKVBackwardObservation(tuple((role,phase) for role,phase,_ in arrivals))
            combined=arrivals[0][2]
            for _,_,gradient in arrivals[1:]:
                combined=combined+gradient
            if not torch.equal(combined.contiguous().view(torch.uint8),dx.contiguous().view(torch.uint8)):
                raise ValueError('recorded partial branch arrivals do not reconstruct actual shared dX bytes')
            orders.append(observed)
        finally:
            for handle in handles:
                handle.remove()
    if orders[0]!=orders[1]:
        raise ValueError('partial backward arrival order changes across observed token geometry')
    return orders[0]
