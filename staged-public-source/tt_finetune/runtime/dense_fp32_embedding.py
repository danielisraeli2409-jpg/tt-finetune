"""True Float32 module operations for the SDK's missing embedding contract.

Runs inside the existing generation/parameter/saved-input module replay owner.
No CPU path, bf16 cast, cached parameter/gradient or alternate training engine.
"""
import math
import itertools
import torch
from ..kernels.tt_lang_fp32_embedding import FP32EmbeddingPlan,build_fp32_embedding,CONTRACT

# Disjoint from existing LayerNorm namespace range, and stable per actual
# owner. Values mark ONLY scratch identities; kernels overwrite every word.
_EMBEDDING_NAMESPACES=itertools.count((1<<47)+(1<<45))

class FP32EmbeddingDestinations:
    """Existing DenseDestinations authority, bound to real module generations."""
    def __init__(self,device):
        from .dense_projection import DenseDestinations
        self.storage=DenseDestinations(device,namespace=next(_EMBEDDING_NAMESPACES))
        self.generation=0

    def begin_generation(self,generation):
        if type(generation)is not int or generation!=self.generation+1:
            raise RuntimeError('Embedding destination generation skipped its actual module refresh')
        self.generation=generation

    def buffer(self,role,shape,*,generation):
        if (generation!=self.generation or generation<1 or not isinstance(role,str)or not role):
            raise RuntimeError('Embedding DPS destination requires its actual current expression node')
        backing=(((shape[0]+31)//32*32,(shape[1]+31)//32*32)if math.prod(shape)<12 else shape)
        return self.storage.buffer(role,backing,torch.float32)

    def complete(self,boundary,values):
        # Extend ONE existing module boundary. Do not add per-gather waits,
        # force buffer donation or retire a pending checkpoint early.
        values=tuple(values);roots=list(values);seen={id(v)for v in roots}
        for value in self.storage.values.values():
            if id(value)not in seen:roots.append(value);seen.add(id(value))
        leaves=tuple(boundary(tuple(roots)))
        if len(leaves)!=len(roots)or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device or a.stride()!=b.stride()
                for a,b in zip(roots,leaves,strict=True)):
            raise ValueError('Embedding enclosing completion changed actual typed storage')
        mapping=dict(zip(map(id,roots),leaves,strict=True))
        for name,source in tuple(self.storage.values.items()):
            self.storage.rebind_after_boundary(name,source=source,replacement=mapping[id(source)],retired_tensors=leaves)
        return leaves[:len(values)]

    def tensors(self):return tuple(self.storage.values.values())

    def rebind(self,mapping):
        # Enclosing engine already completed the entire boundary_tensors set.
        replacements=[]
        for name,source in self.storage.values.items():
            replacement=mapping[id(source)]
            if replacement.shape!=source.shape or replacement.dtype!=source.dtype or replacement.device!=source.device:
                raise ValueError('Embedding enclosing rebind changed actual cached root')
            replacements.append((name,replacement))
        self.storage.values.update(replacements)


def _destination(owner,role,generation,shape):
    if not isinstance(owner,FP32EmbeddingDestinations):
        raise ValueError('Embedding execution requires the actual module-owned DPS destination authority')
    return owner.buffer(role,shape,generation=generation)


def _metadata(indices):
    if (not isinstance(indices,torch.Tensor)or indices.device.type!='xla'
            or indices.dtype not in(torch.int32,torch.int64)or not indices.shape
            or any(type(n)is not int or n<=0 for n in indices.shape)):
        raise ValueError('FP32 embedding requires actual dynamic integral device indices')
    # Index casts preserve valid token IDs in the explicit existing I32 domain;
    # no floating-point parameter/activation/gradient precision is changed.
    return math.prod(indices.shape),indices.reshape(-1,1).to(torch.int32)


def _output(value,shape):
    if isinstance(value,(tuple,list))and len(value)==1:value=value[0]
    if not isinstance(value,torch.Tensor)or value.dtype!=torch.float32 or tuple(value.shape)!=shape:
        raise ValueError('FP32 embedding custom call did not publish its actual typed owner')
    return value


def fp32_embedding_forward(weight,indices,padding_idx=-1,scale_grad_by_freq=False,sparse=False,*,_destinations=None,_role=None,_generation=None):
    if (not isinstance(weight,torch.Tensor)or weight.dtype!=torch.float32 or weight.device!=indices.device
            or weight.ndim!=2 or type(sparse)is not bool):
        raise ValueError('FP32 embedding requires its actual current FP32 matrix parameter')
    n,ids=_metadata(indices)
    plan=FP32EmbeddingPlan(n,*weight.shape,'gather',padding_idx,scale_grad_by_freq)
    output=_destination(_destinations,_role,_generation,(n,weight.shape[1]))
    actual=_output(build_fp32_embedding(plan)(ids,weight,output),plan.output_buffer_shape)
    if tuple(actual.shape)!=(n,weight.shape[1]):actual=actual[:n,:weight.shape[1]]
    return actual.reshape(*indices.shape,weight.shape[1])


def fp32_embedding_dense_backward(gradient,indices,num_weights,padding_idx,scale_grad_by_freq,*,_destinations=None,_role=None,_generation=None):
    if (not isinstance(gradient,torch.Tensor)or gradient.device!=indices.device or gradient.dtype!=torch.float32
            or tuple(gradient.shape[:-1])!=tuple(indices.shape)):
        raise ValueError('FP32 embedding VJP requires its actual complete output-gradient frame')
    n,ids=_metadata(indices)
    plan=FP32EmbeddingPlan(n,num_weights,gradient.shape[-1],'vjp',padding_idx,scale_grad_by_freq)
    source=gradient.reshape(n,gradient.shape[-1])
    output=_destination(_destinations,_role,_generation,(num_weights,gradient.shape[-1]))
    actual=_output(build_fp32_embedding(plan)(ids,source,output),plan.output_buffer_shape)
    return actual if tuple(actual.shape)==(num_weights,gradient.shape[-1])else actual[:num_weights,:gradient.shape[-1]]


def fp32_embedding_profiles(expression):
    operators=tuple(dict.fromkeys(node.operator for node in(*expression.forward_nodes,*expression.backward_nodes)
        if node.dtype==torch.float32 and node.operator in('aten.embedding.default','aten.embedding_dense_backward.default')))
    if not operators:return ()
    return (dict(contract=CONTRACT,operators=operators,
        original_TT_reference_status='COMPILER_SEMANTIC_BLOCKED_FP32_EMBEDDING',
        independent_reference='MATCHED_PYTORCH_CPU_SEMANTICS_REQUIRES_EXPLICIT_NEW_CONTRACT_QUALIFICATION',
        accumulation='IEEE_BINARY32_RNE_FLATTENED_TOKEN_ORDER_FROM_POSITIVE_ZERO',
        scale_grad_by_freq='RNE_FP32_RECIPROCAL_COUNT_THEN_RNE_MULTIPLY_BEFORE_ORDERED_SUM',
        gather='COPY_ORIGINAL_FP32_WORDS',unused_rows_and_physical_padding='POSITIVE_ZERO',
        NaN_result_payload='CANONICAL_QUIET_NAN_NOT_PAYLOAD_PRESERVING',
        device_source_gradient_tensor_is_not_read_on_HOST=True,
        scratch_bytes_per_core=3*4096,FP32_parameters_or_gradients_cast_to_BF16=False,
        numerical_and_physical_acceptance=False),)


def embedding_execution_contract(dtype,*,owner):
    """Typed selection identity, never a hardware-qualification authority."""
    if owner!='trainable_module_replay':
        raise ValueError('Embedding contract requires the actual selected module replay owner')
    if dtype==torch.float32:return CONTRACT
    if dtype==torch.bfloat16:return 'ORIGINAL_SDK_BF16_EMBEDDING'
    raise ValueError('Embedding source dtype needs an actual typed implementation contract')
