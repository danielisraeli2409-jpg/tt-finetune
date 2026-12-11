"""Actual unscaled pre-RMS / fused module-QK layer, not broad admission.

Each layer uses its exact geometry and actual outer physical mask observation.
No model names, invented unit scalars, fake head, shared identity RoPE or changed
Qwen owner. Existing numerical gaps stay explicit; construction is not acceptance.
"""
from dataclasses import replace

from .dense_fused_gate_up_observation import observe_dense_fused_gate_up
from .dense_module_qk_observation import ModuleQKCausalBucket,observe_module_qk_causal_buckets
from .dense_ordinary_layer import DenseOrdinaryLayer
from .dense_rms_norm_caller import observe_rms_norm_caller
from .dense_unscaled_rms_block import observe_unscaled_rms_block


def is_module_qk_rms_state(canonical):
    """Semantic candidate only; actual callers must subsequently prove ownership."""
    from .dense_state import DenseCanonicalState
    # A descriptor/mapping-only preflight is not instantiated norm/projection
    # state. Keep its existing fail-closed guards rather than dereferencing or
    # granting the distinct actual-layer candidate from metadata alone.
    if not isinstance(canonical,DenseCanonicalState):
        return False
    d=canonical.architecture
    return (d.norm_kind=='rms_norm' and d.block_norm_placement=='sequential_pre_norm'
        and d.attention_qk_norm=='rms_norm' and d.qkv_projection_layout=='fused_linear'
        and d.mlp_kind=='swiglu' and d.mlp_activation=='silu' and d.gate_up_layout=='fused'
        and d.moe is None and d.attention_window is None and not d.local_attention_layers
        and d.rope.uses_rope and not canonical.global_projections and canonical.final_norm is not None
        and all(d.for_layer(index).rope.rotary_dimension==d.for_layer(index).head_dimension
            and {projection.role for projection in layer.projections}=={'qkv','o','gate_up','down'}
            for index,layer in enumerate(canonical.layers)))


def _block(model,canonical,index,bucket):
    return observe_unscaled_rms_block(model,canonical.mapping.layers[index],
        hidden_features=canonical.architecture.for_layer(index).hidden_size,
        attention_return_contract=bucket.observation.return_contract,
        batch_size=bucket.observation.batch_size)


def bind_module_qk_rms_state(model,canonical,*,tokens=32,observations=None,batch_size=1):
    """Attach ACTUAL typed norm callers without materializing or replacing weights.

    META proves structural graphs only; the device owner separately requires
    actual frozen CPU gamma/cache words and the finite-domain mask contract.
    """
    if not is_module_qk_rms_state(canonical):
        raise NotImplementedError('module QK state requires complete sequential RMS/fused SiLU/full rotary semantics')
    observed=(observe_module_qk_causal_buckets(model,canonical,tokens=tokens,batch_size=batch_size)
        if observations is None else observations)
    if set(observed)!=set(range(len(canonical.layers))):
        raise ValueError('module QK binding requires EVERY actual layer physical bucket')
    def norm(value,width,caller=None):
        if value is None or value.kind!='rms_norm' or value.bias is not None:
            raise ValueError('module QK binding needs actual complete frozen RMS state')
        actual=observe_rms_norm_caller(model.get_submodule(value.path),hidden_width=width)
        if (actual.hidden_width!=width or caller is not None and actual!=caller
                or value.native_caller is not None and value.native_caller!=actual):
            raise ValueError('module QK binding has stale actual norm caller provenance')
        return replace(value,native_caller=actual)
    layers=[]
    for index,layer in enumerate(canonical.layers):
        d=canonical.architecture.for_layer(index)
        cosine,sine,bucket=observed[index]
        if (not isinstance(bucket,ModuleQKCausalBucket) or bucket.observation.tokens!=tokens
                or bucket.observation.batch_size!=batch_size):
            raise ValueError('module QK binding requires the actual complete physical bucket')
        observation=bucket.observation
        if (observation.query_norm_path!=layer.query_norm.path
                or observation.key_norm_path!=layer.key_norm.path):
            raise ValueError('module QK observation differs from actual mapped norm roles')
        _block(model,canonical,index,bucket)
        observe_dense_fused_gate_up(model,canonical.mapping.layers[index])
        layers.append(replace(layer,input_norm=norm(layer.input_norm,d.hidden_size),
            post_norm=norm(layer.post_norm,d.hidden_size),
            query_norm=norm(layer.query_norm,d.head_dimension,observation.query_caller),
            key_norm=norm(layer.key_norm,d.head_dimension,observation.key_caller)))
    return replace(canonical,layers=tuple(layers),
        final_norm=norm(canonical.final_norm,canonical.architecture.hidden_size))


class DenseModuleQKRMSLayer(DenseOrdinaryLayer):
    @classmethod
    def from_model(cls,model,canonical,*,layer,tokens,device,cosine,sine,
                   namespace=0,shared_frozen_from=None,dropout_controller=None,
                   external_mask_observations=None,batch_size=1,**kwargs):
        if not is_module_qk_rms_state(canonical) or cosine is not None or sine is not None or dropout_controller is not None:
            raise ValueError('module QK layer requires distinct actual no-dropout/per-layer ownership')
        observed={} if external_mask_observations is None else external_mask_observations
        if layer not in observed:
            observed.update(observe_module_qk_causal_buckets(model,canonical,tokens=tokens,batch_size=batch_size))
        cosine,sine,bucket=observed[layer]
        if (not isinstance(bucket,ModuleQKCausalBucket) or bucket.observation.tokens!=tokens
                or bucket.observation.batch_size!=batch_size):
            raise ValueError('module QK layer cannot borrow another physical bucket')
        block=_block(model,canonical,layer,bucket)
        fused=observe_dense_fused_gate_up(model,canonical.mapping.layers[layer])
        return cls(canonical,layer=layer,tokens=tokens,device=device,
            fused_layout=bucket.observation.fused_layout,block_contract=block,
            cosine=cosine,sine=sine,attention_scale=bucket.observation.execution.score_scale,
            namespace=namespace,shared_frozen_from=shared_frozen_from,
            attention_execution_contract=bucket.observation.execution,
            fused_mlp_contract=fused,module_causal_bucket=bucket,
            **(dict(batch_size=batch_size) if batch_size!=1 else {}))

    def module_provenance(self):
        return dict(contract='actual_unscaled_fused_module_qk_rms_layer_v1',
            geometry=dict(query_heads=self.query_heads,kv_heads=self.kv_heads,head_dimension=self.head_dimension,
                hidden_size=self.descriptor.hidden_size,intermediate_size=self.descriptor.intermediate_size),
            actual_bucket=self.module_causal_bucket.provenance(),block=self.contract.provenance(),
            head=self.logical_head_attention.provenance(),mlp=self.fused_mlp_contract.provenance(),
            numerical_accepted=False,public_model_accepted=False,lifecycle_accepted=False)
