"""Observe actual biased 2D linear consumers for the explicit compiled profile.

The qualified frontend decomposes biased 2D addmm with FP32 opmath. A 3D
linear, biasless mm, custom module or Conv1D is NOT this contract. Structural
stubs retain the actual block's reshape/call geometry without model arithmetic.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import asdict,dataclass
import inspect
import torch

CONTRACT='compiled_tt_biased_2d_addmm_fp32_base_fused_bias_bf16_caller_v1'


@dataclass(frozen=True)
class CompiledLinearBaseContract:
    layer: int
    role: str
    path: str
    tokens: int
    input_features: int
    output_features: int
    input_rank: int = 2

    def __post_init__(self):
        if (type(self.layer) is not int or self.layer<0 or not isinstance(self.role,str) or not self.role
                or not isinstance(self.path,str) or not self.path or type(self.input_rank) is not int or self.input_rank!=2
                or any(type(n) is not int or n<=0 or n%32 for n in (self.tokens,self.input_features,self.output_features))):
            raise ValueError('compiled linear base requires its actual tiled 2D biased caller geometry')

    def validate_projection(self,projection,*,tokens):
        if (projection.role!=self.role or projection.path!=self.path or tokens!=self.tokens
                or projection.source_storage_layout!='out_in'
                or tuple(projection.weight_out_in.shape)!=(self.output_features,self.input_features)
                or projection.weight_out_in.dtype!=torch.bfloat16 or projection.weight_out_in.requires_grad
                or projection.bias is None or tuple(projection.bias.shape)!=(self.output_features,)
                or projection.bias.dtype!=torch.bfloat16 or projection.bias.requires_grad):
            raise ValueError('FP32 frozen base differs from its actual observed frozen BF16 linear')

    def provenance(self):
        return dict(contract=CONTRACT,**asdict(self),caller_dtype='torch.bfloat16',
            frozen_base_opmath_dtype='torch.float32',frozen_bias='inside_native_TTNN_linear_before_BF16_pack',
            adapter_branch_dtype='torch.bfloat16',base_input_operation='actual_biased_2D_linear_addmm',
            BF16_caller_and_output_adjoint_word_boundaries='retired_before_FP32_or_adapter_branches',
            source_storage_layout='out_in',retained_FP32_frozen_weights=False)


def observe_postnorm_linear_bases(model,canonical,*,layer,tokens,attention_return_contract=None):
    bases, _ = _observe_direct_linear_bases(model,canonical,layer=layer,tokens=tokens,batch_size=1,
        attention_return_contract=attention_return_contract,norm_placement='post_norm')
    return bases


def observe_prenorm_linear_bases(model,canonical,*,layer,tokens,attention_return_contract=None):
    bases, _ = observe_prenorm_linear_and_dropout(model,canonical,layer=layer,tokens=tokens,
        batch_size=1,attention_return_contract=attention_return_contract)
    return bases


def observe_prenorm_linear_and_dropout(model,canonical,*,layer,tokens,batch_size,attention_return_contract=None,
                                      dropout_namespace=None):
    """Observe true batch operands at the original affine and dropout call sites."""
    return _observe_direct_linear_bases(model,canonical,layer=layer,tokens=tokens,batch_size=batch_size,
        attention_return_contract=attention_return_contract,norm_placement='sequential_pre_norm',
        dropout_namespace=dropout_namespace)


def _observe_direct_linear_bases(model,canonical,*,layer,tokens,batch_size,attention_return_contract,norm_placement,
                                 dropout_namespace=None):
    from .dense_block_observation import _build_dense_block_probe,_MLPUp,_MLPDown
    from .dense_post_norm_observation import _RawAttention
    mapping=canonical.mapping.layers[layer]
    descriptor=canonical.architecture.for_layer(layer)
    if descriptor.block_norm_placement!=norm_placement or mapping.mlp_path not in (None,mapping.path):
        label='post-norm' if norm_placement=='post_norm' else 'pre-norm'
        raise ValueError('compiled linear-base probe needs actual direct '+label+' consumers')
    if (type(tokens) is not int or tokens <= 0 or tokens % 32
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('compiled linear-base probe needs a positive true batch and tiled sequence')
    rows=batch_size*tokens
    view,trace,dropout=_build_dense_block_probe(model,mapping,
        dropout_namespace=dropout_namespace or f'decoder.layer.{layer}.base_probe',
        attention_return_contract=attention_return_contract)
    if norm_placement=='post_norm':
        relative=mapping.attention_path.removeprefix(mapping.path+'.').split('.')
        parent=view
        for part in relative[:-1]:parent=parent._modules[part]
        parent._modules[relative[-1]]=_RawAttention(trace,attention_return_contract)
    # PREnorm keeps the existing _Attention structural stub. Its real norm
    # input guard must not be replaced by the postnorm raw-input grammar.
    observed={};hooks=[];projections=[]
    try:
        for role,stub_type in (('mlp_up',_MLPUp),('mlp_down',_MLPDown)):
            projection=canonical.layers[layer].projection(role)
            module=model.get_submodule(projection.path)
            base=module.get_base_layer() if hasattr(module,'get_base_layer') else getattr(module,'base_layer',None)
            if (not isinstance(base,torch.nn.Linear)
                    or getattr(base.forward,'__func__',None) is not torch.nn.Linear.forward
                    or projection.source_storage_layout!='out_in' or projection.bias is None
                    or base.weight.data_ptr()!=projection.weight_out_in.data_ptr()
                    or base.bias is None or base.bias.data_ptr()!=projection.bias.data_ptr()):
                raise ValueError('compiled base needs the actual standard biased linear, not a custom/guessed module')
            stub=view.get_submodule(projection.path.removeprefix(mapping.path+'.'))
            if not isinstance(stub,stub_type):raise ValueError('compiled base lost the actual direct projection consumer')
            def capture(_module,args,*,p=projection):
                if (p.role in observed or len(args)!=1 or not isinstance(args[0],torch.Tensor)
                        or args[0].dtype!=torch.bfloat16 or args[0].shape!=(rows,p.weight_out_in.shape[1])):
                    raise ValueError('compiled base consumer is not one actual flattened BF16 token matrix')
                observed[p.role]=args[0].ndim
            hooks.append(stub.register_forward_pre_hook(capture))
            projections.append(projection)
        shape=(batch_size,tokens,descriptor.hidden_size)
        positions=torch.arange(tokens)
        source=trace.tagged(torch.zeros(shape,dtype=torch.bfloat16),('input',))
        values=dict(hidden_states=source,attention_mask=None,head_mask=None,layer_past=None,
            past_key_value=None,past_key_values=None,use_cache=False,output_attentions=False,
            position_ids=positions.reshape(1,tokens).expand(batch_size,-1),cache_position=positions,
            position_embeddings=(torch.ones(shape),torch.zeros(shape)))
        signature=inspect.signature(view.forward)
        missing=[name for name,p in signature.parameters.items() if p.default is inspect.Parameter.empty
            and p.kind not in (p.VAR_KEYWORD,p.VAR_POSITIONAL) and name not in values]
        if missing:raise ValueError('compiled base probe has unrepresented required block inputs')
        with torch.random.fork_rng(devices=[]),torch.no_grad(),trace,dropout:
            view(**{name:values[name] for name in signature.parameters if name in values})
        if set(observed)!={'mlp_up','mlp_down'}:raise ValueError('compiled base did not observe both actual consumers')
        result=tuple(CompiledLinearBaseContract(layer,p.role,p.path,rows,p.weight_out_in.shape[1],
            p.weight_out_in.shape[0],observed[p.role]) for p in projections)
        for contract,projection in zip(result,projections,strict=True):contract.validate_projection(projection,tokens=rows)
        return result,dict(dropout.operand_shapes)
    finally:
        for hook in hooks:hook.remove()


def admit_compiled_linear_memory(contracts,*,base_estimated_device_bytes,budget_bytes=None,
                                 additional_profile_resident_bytes=0):
    if (not isinstance(contracts,tuple) or not contracts
            or any(not isinstance(c,CompiledLinearBaseContract) for c in contracts)):
        raise ValueError('compiled base memory needs actual observed per-projection contracts')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    if (type(additional_profile_resident_bytes) is not int or additional_profile_resident_bytes<0
            or type(base_estimated_device_bytes) is not int or base_estimated_device_bytes<=0
            or type(budget_bytes) is not int or budget_bytes<=0):
        raise ValueError('compiled base needs explicit positive base/device memory estimates')
    # Both forward and backward FP32 DPS destinations persist. Budget TWO
    # weight-sized temporary allocations for cast/layout staging, but retain
    # no FP32 weight per layer. Only one sequential projection can use these.
    resident=sum(4*c.tokens*(c.input_features+c.output_features) for c in contracts)
    sum_roots=sum(2*c.tokens*c.output_features for c in contracts)
    temporary=max(8*c.input_features*c.output_features+
        4*c.tokens*(c.input_features+c.output_features)+4*c.output_features for c in contracts)
    extra=resident+sum_roots+temporary+additional_profile_resident_bytes
    if estimated_memory_rejected(base_estimated_device_bytes+extra,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: additional FP32-base estimate, not measured HBM failure')
    return dict(resident_FP32_destinations_bytes=resident,additional_BF16_sum_roots_bytes=sum_roots,
        **(dict(additional_profile_resident_bytes=additional_profile_resident_bytes) if additional_profile_resident_bytes else {}),
        peak_temporary_bytes=temporary,
        temporary_weight_copies_budgeted=2,retained_FP32_frozen_weights=False,
        additional_reserved_bytes=extra,base_estimated_device_bytes=base_estimated_device_bytes,
        estimated_total_bytes=base_estimated_device_bytes+extra,budget_bytes=budget_bytes,
        capacity_estimate_NOT_measured=True)
