"""Read-only actual PEFT arrivals at one observed shared affine block input.

Hook existing autograd input-view nodes; add no identity/backward operations.
Tiny CPU structural probes are not a training-byte oracle or native acceptance.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn

from .dense_attention_return_observation import _Readonly
from .dense_input_edges import _isolated_modules
from .packed_state import _active_adapter


@dataclass(frozen=True)
class SharedInputBackwardObservation:
    arrivals: tuple[tuple[str, str], ...]
    projection_attributes: tuple[tuple[str, str], ...]
    normalization_attribute: str
    observed_tokens: tuple[int, int] = (2, 3)
    batch_size: int = 1

    def __post_init__(self):
        if (self.observed_tokens != (2, 3) or type(self.batch_size) is not int or self.batch_size<=0 or not self.normalization_attribute
                or len(self.arrivals) != 4
                or set(self.arrivals) != {(r, p) for r in ('mlp_up', 'qkv') for p in ('adapter', 'base')}
                or any(self.arrivals[i][0] != self.arrivals[i + 1][0] for i in (0, 2))
                or set(dict(self.projection_attributes)) != {'mlp_up', 'qkv'}
                or len(self.projection_attributes) != 2
                or len(set(dict(self.projection_attributes).values())) != 2):
            raise ValueError('shared input needs four actual contiguous base/adapter arrivals')

    @property
    def projection_order(self):
        return self.arrivals[0][0], self.arrivals[2][0]

    def adapter_first(self, role):
        if role not in self.projection_order:
            raise ValueError('cannot select an unobserved shared projection')
        return next(phase for owner, phase in self.arrivals if owner == role) == 'adapter'

    def provenance(self):
        return dict(arrivals=self.arrivals, projection_attributes=self.projection_attributes,
            normalization_attribute=self.normalization_attribute, observed_tokens=self.observed_tokens,
            scope='actual_CPU_PEFT_structural_arrivals_NOT_native_numerical_acceptance',
            order_NOT_inferred_from_forward=True, hooks_add_autograd_nodes=False,
            **(dict(physical_batch_size=self.batch_size) if self.batch_size!=1 else {}))


def observe_shared_input_backward(block, *, normalization_attribute, projection_attributes,
                                 hidden_dimension, rotary_dimension,batch_size=1):
    if (not isinstance(projection_attributes, dict) or set(projection_attributes) != {'mlp_up', 'qkv'}
            or len(set(projection_attributes.values())) != 2
            or not isinstance(normalization_attribute, str) or not normalization_attribute
            or type(hidden_dimension) is not int or hidden_dimension <= 0
            or type(rotary_dimension) is not int or rotary_dimension <= 0
            or type(batch_size) is not int or batch_size<=0):
        raise ValueError('shared input observation needs actual norm/projection paths and geometry')
    observations = []
    for tokens in (2, 3):
        view = _isolated_modules(block).train()
        arrivals, handles, retained = [], [], []
        source = None

        class SharedLeaf(nn.Module):
            def forward(self, value):
                if value.shape != source.shape or value.dtype != source.dtype:
                    raise ValueError('actual shared norm caller changed hidden geometry')
                return source

        parent, _, slot = normalization_attribute.rpartition('.')
        owner = view.get_submodule(parent) if parent else view
        if slot not in owner._modules:
            raise ValueError('shared normalization must be an actual child module')
        owner._modules[slot] = SharedLeaf()

        def input_arrival(role, phase):
            def forward_hook(module, inputs, output):
                if (len(inputs) != 1 or inputs[0].dtype != torch.bfloat16
                        or not isinstance(output, torch.Tensor) or output.dtype != torch.bfloat16):
                    raise ValueError('shared base/adapter inputs must preserve actual BF16 callers')
                node = output.grad_fn
                while type(node).__name__ in ('ViewBackward0', 'UnsafeViewBackward0'):
                    node = node.next_functions[0][0]
                kind = type(node).__name__
                if kind not in ('AddmmBackward0', 'MmBackward0'):
                    raise ValueError('shared projection has an unrepresented linear graph')
                input_node = node.next_functions[1 if kind == 'AddmmBackward0' else 0][0]
                if (type(input_node).__name__ != 'ViewBackward0'
                        or type(input_node.next_functions[0][0]).__name__ != 'AccumulateGrad'
                        or input_node.next_functions[0][0].variable is not source):
                    raise ValueError('projection does not consume the actual shared normalized leaf')

                def arrived(grad_inputs, grad_outputs):
                    if len(grad_inputs) != 1 or grad_inputs[0].shape != source.shape:
                        raise ValueError('shared branch derivative changed its input geometry')
                    arrivals.append((role, phase, grad_inputs[0].detach().clone()))
                handles.append(input_node.register_hook(arrived))
                retained.append(input_node)
            return forward_hook

        try:
            from peft.tuners.lora.layer import Linear
            for role, path in projection_attributes.items():
                projection = view.get_submodule(path)
                if type(projection) is not Linear or projection.forward.__func__ is not Linear.forward:
                    raise ValueError('shared arrivals require the actual ordinary PEFT Linear caller')
                adapter = _active_adapter(projection)
                base = projection.get_base_layer()
                a, b = projection.lora_A[adapter], projection.lora_B[adapter]
                if (type(base) is not nn.Linear or base.forward.__func__ is not nn.Linear.forward
                        or not isinstance(a, nn.Linear) or not isinstance(b, nn.Linear)
                        or any(v.device.type != 'cpu' or v.dtype != torch.bfloat16
                            for v in (base.weight, a.weight, b.weight))):
                    raise ValueError('shared arrivals require loaded CPU BF16 base/A/B operands')
                handles.append(base.register_forward_hook(input_arrival(role, 'base')))
                handles.append(a.register_forward_hook(input_arrival(role, 'adapter')))
            with torch.random.fork_rng(devices=[]), torch.enable_grad(), _Readonly(view):
                torch.manual_seed(3407 + tokens)
                source = torch.randn(batch_size, tokens, hidden_dimension, dtype=torch.bfloat16, requires_grad=True)
                mask = torch.zeros(batch_size, 1, tokens, tokens, dtype=torch.float32)
                mask.masked_fill_(torch.ones(tokens, tokens, dtype=torch.bool).triu(1), torch.finfo(torch.bfloat16).min)
                values = dict(hidden_states=torch.zeros_like(source), attention_mask=mask,
                    head_mask=None, layer_head_mask=None, layer_past=None, past_key_value=None,
                    past_key_values=None, use_cache=False, output_attentions=False,
                    position_ids=torch.arange(tokens).reshape(1, tokens).expand(batch_size,-1), cache_position=torch.arange(tokens),
                    position_embeddings=(torch.ones(1, tokens, rotary_dimension, dtype=torch.bfloat16),
                                         torch.zeros(1, tokens, rotary_dimension, dtype=torch.bfloat16)))
                signature = inspect.signature(view.forward)
                if any(name not in values and parameter.default is inspect.Parameter.empty
                        and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
                        for name, parameter in signature.parameters.items()):
                    raise ValueError('shared block has unrepresented required inputs')
                output = view(**{name: values[name] for name in signature.parameters if name in values})
                output = output[0] if isinstance(output, tuple) and output else output
                if not isinstance(output, torch.Tensor) or output.shape != source.shape:
                    raise ValueError('shared block changed actual output geometry')
                dx, = torch.autograd.grad(output, source, torch.randn_like(output))
            observation = SharedInputBackwardObservation(tuple((r, p) for r, p, _ in arrivals),
                tuple(projection_attributes.items()), normalization_attribute,
                **(dict(batch_size=batch_size) if batch_size!=1 else {}))
            combined = arrivals[0][2]
            for _, _, value in arrivals[1:]:
                combined = combined + value
            if not torch.equal(combined.contiguous().view(torch.uint8), dx.contiguous().view(torch.uint8)):
                raise ValueError('actual recorded shared arrivals do not reconstruct input derivative bytes')
            observations.append(observation)
        finally:
            for handle in handles:
                handle.remove()
    if observations[0] != observations[1]:
        raise ValueError('shared-input arrivals differ across observed token geometry')
    return observations[0]
