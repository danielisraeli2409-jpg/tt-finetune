"""Read-only actual-consumer observations for a distinct FP32 numerical profile.

No checkpoint/model-name routing or execution/accuracy claim. Fake tensors
observe actual physical dropout shapes without executing a CPU model workload.
Producer identity distinguishes output dropout from same-shaped misplaced ops.
"""
import torch
import math
import hashlib
import inspect

from .dense_input_edges import _isolated_modules


def require_promoted_gelu_new(module):
    """Match the actual FP32 unary forward DAG, not an activation name."""
    from .dense_activation_expression import _Record
    if not isinstance(module, torch.nn.Module) or list(module.parameters()) or list(module.buffers()):
        raise ValueError('promoted activation needs an actual stateless unary caller')
    def literal(value):
        return .5 * value * (1. + torch.tanh(math.sqrt(2. / math.pi) *
            (value + .044715 * torch.pow(value, 3.))))
    view = _isolated_modules(module)
    view.train()
    signatures = []
    for rows, columns in ((2, 32), (3, 64)):
        source = torch.linspace(-4.25, 4.25, rows * columns).reshape(rows, columns)
        plans = []
        for function in (view, literal):
            record = _Record(source, torch.zeros_like(source))
            with torch.random.fork_rng(devices=[]), torch.no_grad(), record:
                output = function(source)
            if output.dtype != torch.float32 or output.shape != source.shape:
                raise ValueError('promoted activation changed FP32 physical geometry')
            plans.append((tuple(record.nodes), record.tags.get(id(output))))
        if plans[0] != plans[1]:
            raise ValueError('actual FP32 activation is not the represented literal GELU-new expression')
        signatures.append(plans[0])
    if signatures[0] != signatures[1]:
        raise ValueError('promoted activation depends on unrepresented probe geometry')
    function = inspect.unwrap(getattr(module.forward, '__func__', module.forward))
    return hashlib.sha256(inspect.getsource(function).encode()).hexdigest()


def observe_promoted_plain_output(model, canonical, *, allow_bias=False):
    """Actual full F32 hidden/head/logit lineage, without a vocabulary GEMM."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from .dense_softcap_causal_edges import _Decoder
    from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    prefix = getattr(base, 'base_model_prefix', None)
    head = base.get_output_embeddings()
    if (not isinstance(prefix, str) or not prefix or not isinstance(getattr(base, prefix, None), torch.nn.Module)
            or type(allow_bias) is not bool or type(head) is not torch.nn.Linear
            or (head.bias is not None and not allow_bias)
            or getattr(head.forward, '__func__', None) is not torch.nn.Linear.forward
            or head.weight.dtype != torch.bfloat16 or head.weight.requires_grad
            or head.weight.shape != canonical.lm_head_weight.shape
            or head.weight.untyped_storage()._cdata != canonical.lm_head_weight.untyped_storage()._cdata):
        raise ValueError('promoted output needs the actual frozen bias-free standard Linear')
    if allow_bias and ((head.bias is None)!=(canonical.lm_head_bias is None)
            or head.bias is not None and (head.bias.requires_grad or head.bias.dtype!=torch.bfloat16
                or head.bias.shape!=(head.weight.shape[0],)
                or head.bias.untyped_storage()._cdata!=canonical.lm_head_bias.untyped_storage()._cdata)):
        raise ValueError('typed output bias differs from its actual frozen canonical operand')
    paths = [path for path, value in base.named_modules() if value is head]
    if len(paths) != 1 or not paths[0]:
        raise ValueError('promoted output needs one actual head child')
    class Flow(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.values, self.retained = set(), []
        def tag(self, value):
            self.values.add(id(value))
            self.retained.append(value)
            return value
        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            tagged = [v for v in args if isinstance(v, torch.Tensor) and id(v) in self.values]
            name = str(operation)
            if tagged and (len(tagged) != 1 or args[0] is not tagged[0] or name not in (
                    'aten.slice.Tensor', 'aten.alias.default', 'aten.detach.default',
                    'aten.clone.default', 'aten._to_copy.default')):
                raise ValueError('promoted output caller contains unrepresented pre/post-head arithmetic')
            result = operation(*args, **(kwargs or {}))
            if tagged:
                if not isinstance(result, torch.Tensor) or result.dtype != torch.float32 or result.shape != tagged[0].shape:
                    raise ValueError('promoted output caller changed full FP32 head geometry')
                if name == 'aten.slice.Tensor':
                    dimension = args[1] % tagged[0].ndim
                    start, end = args[2:4]
                    step = args[4] if len(args) > 4 else 1
                    if start != 0 or end < tagged[0].shape[dimension] or step != 1:
                        raise ValueError('promoted output needs actual complete unshifted logits')
                self.tag(result)
            return result
    for rows in (2, 3):
        hidden = torch.linspace(-4, 3, rows * head.weight.shape[1]).reshape(1, rows, -1)
        logits = torch.linspace(-5, 6, rows * head.weight.shape[0]).reshape(1, rows, -1)
        flow = Flow()
        class Decoder(_Decoder):
            def forward(self, input_ids=None, *, inputs_embeds=None, **kwargs):
                output = super().forward(input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs)
                return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=output.last_hidden_state)
        decoder = Decoder(flow.tag(hidden))
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
            def forward(self, value):
                if (self.calls or id(value) not in flow.values or value.shape != hidden.shape
                        or value.dtype != torch.float32):
                    raise ValueError('promoted head did not consume the actual complete decoder output')
                self.calls += 1
                return flow.tag(logits)
        stub = Head()
        view = _isolated_modules(base)
        view._modules[prefix] = decoder
        parent, _, slot = paths[0].rpartition('.')
        (view.get_submodule(parent) if parent else view)._modules[slot] = stub
        ids = torch.arange(rows).reshape(1, rows) % canonical.embedding_weight.shape[0]
        with torch.random.fork_rng(devices=[]), torch.no_grad(), flow:
            output = view(input_ids=ids, use_cache=False, return_dict=True)
        actual = getattr(output, 'logits', None)
        if (decoder.calls != 1 or stub.calls != 1 or actual is None or id(actual) not in flow.values
                or not torch.equal(actual.view(torch.uint8), logits.view(torch.uint8))
                or getattr(output, 'loss', None) is not None):
            raise ValueError('promoted outer caller did not preserve full raw FP32 head output')
    function = inspect.unwrap(getattr(base.forward, '__func__', base.forward))
    result=dict(caller_sha256=hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
        full_raw_fp32_logits=True, actual_outer_scalar_phases=(), numerical_accepted=False)
    if allow_bias:result['actual_frozen_head_bias']=head.bias is not None
    return result


def observe_promoted_eager_attention(model, canonical, *, layer):
    """Actual FP32 score/dropout phases plus complete actual Boolean mask table."""
    from .dense_attention_semantics import observe_attention_execution_contract
    from .dense_eager_mask import _MaskLineage, _table_contract
    mapping = canonical.mapping.layers[layer]
    descriptor = canonical.architecture.for_layer(layer)
    projection = mapping.projection('qkv')
    lineage = _MaskLineage()
    with lineage:
        contract = observe_attention_execution_contract(model.get_submodule(mapping.attention_path),
            projection_attributes={'qkv': projection.path.removeprefix(mapping.attention_path + '.')},
            query_heads=descriptor.attention_heads, kv_heads=descriptor.kv_heads,
            head_dimension=descriptor.head_dimension, hidden_dimension=descriptor.hidden_size,
            dropout_namespace=f'decoder.layer.{layer}.promoted_attention', _promoted_fp32=True)
    contract.requires_promoted_fp32_eager(descriptor.head_dimension)
    if len(lineage.conditions) != 1 or lineage.conditions[0] is None:
        raise ValueError('promoted attention needs one actual complete causal Boolean consumer')
    mask = _table_contract(*lineage.conditions[0])
    if mask.window is not None or mask.mask_fill != torch.finfo(torch.float32).min:
        raise ValueError('promoted attention needs actual full causal FP32 where fill')
    return contract, mask


def observe_ordinal_dropout_sites(model, canonical, *, tokens, batch_size=1,functional_sites=None):
    if (type(tokens) is not int or tokens <= 0 or tokens % 32
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('promoted consumers need actual tiled physical tokens')
    if any(parameter.device.type != 'cpu' for parameter in model.parameters()):
        raise ValueError('promoted consumer observation requires the host model')
    if functional_sites is not None:
        from .dense_phased_dropout import PhasedDropoutSite
        if (not isinstance(functional_sites,dict) or set(functional_sites)!=set(range(len(canonical.layers)))
                or any(type(site) is not PhasedDropoutSite or site.api!='functional_dropout'
                    or site.torch_dtype!=torch.float32 or site.ordinal!=index
                    or site.shape!=(batch_size,canonical.architecture.for_layer(index).attention_heads,tokens,tokens)
                    for index,site in functional_sites.items())):
            raise ValueError('lifted runtime needs one distinct typed functional probability owner per layer')
    from torch._subclasses.fake_tensor import FakeTensorMode
    view = _isolated_modules(model)
    view.eval()
    candidates = [(path, module) for path, module in view.named_modules()
        if type(module) is torch.nn.Dropout and module.p > 0]
    if not candidates or any(module.inplace for _, module in candidates):
        raise ValueError('promoted profile needs actual non-inplace module dropout')
    observed, producers, retained, handles = {}, {}, [], []
    def produced(layer, role):
        def hook(_module, _args, value):
            if not isinstance(value, torch.Tensor):
                raise ValueError('promoted projection returned an unrepresented value')
            producers[id(value)] = (layer, role)
            retained.append(value)
        return hook
    def consumed(path):
        def hook(module, args):
            if len(args) != 1 or not isinstance(args[0], torch.Tensor) or path in observed:
                raise ValueError('promoted stochastic consumer must execute exactly once')
            value = args[0]
            retained.append(value)
            observed[path] = dict(path=path, shape=tuple(int(n) for n in value.shape),
                probability=float(module.p), producer=producers.get(id(value)),
                original_consumer_dtype=str(value.dtype))
        return hook
    try:
        for index, mapping in enumerate(canonical.mapping.layers):
            for projection in mapping.projections:
                handles.append(view.get_submodule(projection.path).register_forward_hook(produced(index, projection.role)))
        for path, module in candidates:
            handles.append(module.register_forward_pre_hook(consumed(path)))
        # Abstract values only: no quadratic CPU attention, checkpoint/model
        # arithmetic, RNG draws or mutable buffers on the original module.
        with torch.random.fork_rng(devices=[]), torch.no_grad(), FakeTensorMode(allow_non_fake_inputs=True):
            ids = torch.zeros((batch_size, tokens), dtype=torch.long)
            view(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if set(observed) != {path for path, _ in candidates}:
        raise ValueError('not every actual promoted stochastic consumer was observed')
    rows, assigned, outer, offset = [], set(), [], 0
    for path, _ in candidates:
        row = observed[path]
        shape, producer = row['shape'], row.pop('producer')
        if producer is not None:
            layer, projection = producer
            role = {'o': 'attention_output', 'mlp_down': 'mlp_output'}.get(projection)
            descriptor = canonical.architecture.for_layer(layer)
            if role is None or shape != (batch_size, tokens, descriptor.hidden_size):
                raise ValueError('promoted dropout is not directly after a represented output projection')
        else:
            owners = [index for index, mapping in enumerate(canonical.mapping.layers)
                if path.startswith(mapping.attention_path + '.')]
            if len(owners) == 1:
                layer = owners[0]
                descriptor = canonical.architecture.for_layer(layer)
                if shape != (batch_size, descriptor.attention_heads, tokens, tokens):
                    raise ValueError('promoted attention dropout has unrepresented physical geometry')
                role = 'probability'
            elif not owners and shape == (batch_size, tokens, canonical.architecture.hidden_size):
                layer, role = None, 'input'
                outer.append(path)
            else:
                raise ValueError('unowned actual promoted stochastic consumer')
        key = (layer, role)
        if key in assigned:
            raise ValueError('multiple promoted stochastic consumers share an execution role')
        assigned.add(key)
        elements = 1
        for dimension in shape:
            elements *= dimension
        rows.append(dict(row, layer=layer, role=role, elements=elements, packed_start=offset,
            coefficient_dtype='torch.float32'))
        offset += elements
    roles=('probability','attention_output','mlp_output') if functional_sites is None else ('attention_output','mlp_output')
    expected = {(None, 'input')} | {(index, role) for index in range(len(canonical.layers)) for role in roles}
    if len(outer) != 1 or assigned != expected:
        raise ValueError('promoted profile does not own the complete actual stochastic stack')
    return tuple(rows)
