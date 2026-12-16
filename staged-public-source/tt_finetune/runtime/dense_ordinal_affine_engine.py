"""Fused-QKV ordinal blocks using existing packed-state and input lifetimes."""
from dataclasses import dataclass
import math
import torch

from .dense_ordinal_partial_engine import OrdinalPartialLayerChain, OrdinalPartialTrainingEngine
from .dense_ordinal_affine_block import OrdinalAffineBlock
from .dense_ordinal_mha_attention import OrdinalMHAPlan,DenseOrdinalMHAAttention
from .dense_mlp_activation_observation import DenseMappedActivationObservation
from .dense_qkv import FusedQKVLayout
from .dense_two_axis_phased_attention import DensePhasedTwoAxisAttention,PhasedTwoAxisPlan


@dataclass(frozen=True)
class PromotedOrdinalLayerBinding:
    attention:PhasedTwoAxisPlan
    fused_layout:FusedQKVLayout
    activation:DenseMappedActivationObservation
    input_norm:torch.nn.LayerNorm
    post_norm:torch.nn.LayerNorm


def verify_promoted_ordinal_geometry(profile,canonical,batch_size,sequence):
    from .dense_phased_dropout import PromotedProbabilityDropoutPlan
    from .dense_promoted_profile import OrdinalAffineStochasticProfile

    if profile is None:return False
    if (type(profile) is not OrdinalAffineStochasticProfile or profile.canonical is not canonical
            or profile.batch_size!=batch_size or canonical.global_projections or canonical.final_norm is None
            or profile.promoted_layer_bindings is None or profile.promoted_probability_plans is None):
        raise ValueError('promoted affine packing needs its actual loaded ordinal profile')
    bindings=profile.promoted_layer_bindings.get(sequence,())
    plan=profile.promoted_probability_plans.get(sequence)
    if (type(plan) is not PromotedProbabilityDropoutPlan or len(bindings)!=len(canonical.layers)
            or len(plan.sites)!=len(bindings)):
        raise ValueError('promoted affine packing needs complete per-layer probability bindings')
    for index,(binding,site,layer) in enumerate(zip(bindings,plan.sites,canonical.layers,strict=True)):
        descriptor=canonical.architecture.for_layer(index)
        if type(binding) is not PromotedOrdinalLayerBinding:
            raise ValueError('promoted affine packing needs its actual loaded callable evidence')
        attention=binding.attention
        if (type(attention) is not PhasedTwoAxisPlan or attention.site!=site
                or attention.execution is None or attention.batch_size!=batch_size
                or attention.tokens!=sequence or (attention.heads,attention.kv_heads,attention.dimension)
                    !=(descriptor.attention_heads,descriptor.kv_heads,descriptor.head_dimension)
                or {p.role for p in layer.projections}!={'qkv','o','mlp_up','mlp_down'}
                or any(p.source_storage_layout!='out_in' or p.weight_out_in.dtype!=torch.bfloat16
                    or p.lora_a is None or p.lora_b is None
                    or p.lora_a.dtype!=torch.bfloat16 or p.lora_b.dtype!=torch.bfloat16
                    for p in layer.projections)):
            raise ValueError('promoted affine assigned different projection/state geometry')
    return True


class OrdinalAffineLayerChain(OrdinalPartialLayerChain):
    projection_roles=('qkv','o','mlp_up','mlp_down')

    def _build_block(self, projections, norms, *, tokens, index, destinations, descriptor):
        promoted=getattr(self.profile,'promoted_layer_bindings',None)
        if promoted is not None:
            binding=promoted[tokens][index]
            plans=self.profile.promoted_probability_plans
            if (type(binding) is not PromotedOrdinalLayerBinding or plans is None
                    or binding.attention.site!=plans[tokens].sites[index]):
                raise ValueError('promoted affine owner needs its actual projected and stochastic layer binding')
            if not hasattr(self,'_promoted_norm_pool'):
                from .dense_module_bucket_lifetime import FrozenModuleParameterPool

                self._promoted_norm_pool=FrozenModuleParameterPool(device=self.device,boundary=self._boundary)
            from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
            shape=(self.packed.shape.batch_size,tokens,descriptor.hidden_size)
            frozen_norms={role:SourceTTTrainableLayerNormBinding(module,
                parameter_names={},input_shape=shape,input_dtype=torch.float32,
                device=self.device,boundary=self._boundary,allow_frozen=True,frozen_pool=self._promoted_norm_pool)
                for role,module in (('input',binding.input_norm),('post',binding.post_norm))}
            attention=DensePhasedTwoAxisAttention(binding.attention,pattern=None,device=self.device,
                destinations=destinations.scoped('ordinal_promoted_attention'),boundary=self._boundary)
            return OrdinalAffineBlock(projections,norms,tokens=tokens,
                query_heads=descriptor.attention_heads,head_dimension=descriptor.head_dimension,
                epsilon=self.packed.canonical.layers[index].input_norm.epsilon,
                boundary=self._boundary,attention=attention,fused_layout=binding.fused_layout,
                observed_activation=binding.activation,frozen_source_norms=frozen_norms)
        (ordinal,site),=[(ordinal,row) for ordinal,row in enumerate(self.profile.sites_by_sequence[tokens])
            if row['layer']==index and row['role']=='probability']
        if tuple(site['shape'])!=(self.packed.shape.batch_size,descriptor.attention_heads,tokens,tokens):
            raise ValueError('ordinal MHA consumer differs from its actual batch/head geometry')
        phases=self.profile.layer_observations[index]['attention']['score_scale_operations']
        divisor=float(torch.tensor(math.sqrt(descriptor.head_dimension),dtype=torch.float32))
        if tuple(tuple(v) for v in phases)!=(('div',divisor,'torch.float32'),):
            raise ValueError('ordinal MHA needs the observed original FP32 tensor divisor')
        attention=DenseOrdinalMHAAttention(OrdinalMHAPlan(descriptor.attention_heads,tokens,
            descriptor.head_dimension,site['probability'],divisor,site['path'],ordinal,
            batch_size=self.packed.shape.batch_size),device=self.device,
            destinations=destinations.scoped('ordinal_mha_attention'),boundary=self._boundary)
        return OrdinalAffineBlock(projections,norms,tokens=tokens,
            query_heads=descriptor.attention_heads,head_dimension=descriptor.head_dimension,
            epsilon=self.packed.canonical.layers[index].input_norm.epsilon,
            boundary=self._boundary,attention=attention)


class OrdinalAffineTrainingEngine(OrdinalPartialTrainingEngine):
    chain_class=OrdinalAffineLayerChain

    def typed_attention_memory_provenance(self):
        result=super().typed_attention_memory_provenance()
        result['contract']=('original_ordinal_affine_grouped_functional_two_axis_v1'
            if self.profile.promoted_probability_plans is not None else
            'original_ordinal_affine_MHA_two_axis_native_v1')
        return result
