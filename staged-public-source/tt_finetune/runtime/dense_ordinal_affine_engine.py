"""Fused-QKV ordinal MHA using existing packed-state and input lifetimes."""
import math
import torch

from .dense_ordinal_partial_engine import OrdinalPartialLayerChain, OrdinalPartialTrainingEngine
from .dense_ordinal_affine_block import OrdinalAffineBlock
from .dense_ordinal_mha_attention import OrdinalMHAPlan,DenseOrdinalMHAAttention


class OrdinalAffineLayerChain(OrdinalPartialLayerChain):
    projection_roles=('qkv','o','mlp_up','mlp_down')

    def _build_block(self, projections, norms, *, tokens, index, destinations, descriptor):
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
        result['contract']='original_ordinal_affine_MHA_two_axis_native_v1'
        return result
