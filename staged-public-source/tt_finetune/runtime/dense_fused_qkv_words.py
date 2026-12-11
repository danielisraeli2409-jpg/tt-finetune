"""Explicit completed word-layout owner; all buffers belong to the layer DPS cache."""
import os
import torch
from tt_finetune.kernels.tt_lang_fused_qkv_words import QKVWordPlan,build_qkv_word_operation


class FusedQKVWords:
    def __init__(self,layer):
        self.layout=layer.layout
        self.plan=QKVWordPlan(self.layout,layer.batch_size,layer.sequence_length)
        self.device=layer.device;self.destinations=layer.destinations
        self.projection=layer.projections['qkv']
        self.split_program=build_qkv_word_operation(self.plan,'split')
        self.join_program=build_qkv_word_operation(self.plan,'join')
        self.counts=dict(split_calls=0,join_calls=0,completed_boundaries=0,DPS_roots_rebound=0)

    def complete(self,inputs,outputs,extra=()):
        from tt_finetune.runtime.dense_projection import DenseDestinations,_ScopedDenseDestinations
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        roots=tuple({id(value):value for value in (*inputs,*outputs,*extra)}.values())
        authority=self.destinations
        while isinstance(authority,_ScopedDenseDestinations):authority=authority.parent
        assert isinstance(authority,DenseDestinations)
        ids={id(value) for value in roots}
        cached=[(key,value) for key,value in authority.values.items() if id(value) in ids]
        leaves=tuple(_device_data_leaves(roots,allow_materialized_aliases=True))
        if len(roots)!=len(leaves) or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(roots,leaves,strict=True)):
            raise RuntimeError('QKV word completion changed physical metadata')
        mapping=dict(zip(map(id,roots),leaves,strict=True))
        assert all(authority.values.get(key) is value for key,value in cached)
        for key,value in cached:
            authority.rebind_after_boundary(key,source=value,replacement=mapping[id(value)],retired_tensors=leaves)
        self.counts['completed_boundaries']+=1;self.counts['DPS_roots_rebound']+=len(cached)
        return tuple(mapping[id(value)] for value in outputs)

    def split(self,value):
        p=self.plan
        if value.shape!=(p.batch,p.sequence,p.layout.output_width) or value.dtype!=torch.bfloat16 or value.device!=self.device:
            raise ValueError('fused word split changed its actual caller tensor')
        source=value.reshape(p.fused_shape)
        outputs=self.split_program(source,*(self.destinations.buffer('fused_qkv_words.split.'+role,shape)
            for role,shape in zip(('q','k','v'),p.head_shapes,strict=True)))
        # Include the exact already-created projection DPS authority, even
        # when a rank-only reshape gives its consumer a different wrapper.
        cached=self.projection._buffer('output',p.fused_shape)
        outputs=self.complete((source,),outputs,(cached,))
        self.counts['split_calls']+=1
        return tuple(value.reshape(p.batch,heads,p.sequence,p.layout.head_dimension).transpose(1,2)
            for value,heads in zip(outputs,(p.layout.query_heads,p.layout.kv_heads,p.layout.kv_heads),strict=True))

    def join(self,query,key,value):
        p=self.plan
        inputs=[]
        for item,heads,shape in zip((query,key,value),
                (p.layout.query_heads,p.layout.kv_heads,p.layout.kv_heads),p.head_shapes,strict=True):
            if item.shape!=(p.batch,p.sequence,heads,p.layout.head_dimension) or item.dtype!=torch.bfloat16 or item.device!=self.device:
                raise ValueError('fused word join changed its actual caller tensor')
            inputs.append(item.transpose(1,2).reshape(shape))
        output=self.join_program(*inputs,self.destinations.buffer('fused_qkv_words.join',p.fused_shape))
        output,=self.complete(tuple(inputs),(output,))
        self.counts['join_calls']+=1
        return output.reshape(p.batch,p.sequence,p.layout.output_width)


    def provenance(self):
        p=self.plan
        return dict(contract='fused_qkv_whole_tile_words_v1',ordering=p.layout.ordering,
            partitions=p.layout.partitions,batch=p.batch,physical_sequence=p.sequence,
            query_heads=p.layout.query_heads,kv_heads=p.layout.kv_heads,head_dimension=p.layout.head_dimension,
            fused_shape=list(p.fused_shape),head_shapes=[list(s) for s in p.head_shapes],
            split_identity=self.split_program.source_geometry_identity,
            join_identity=self.join_program.source_geometry_identity,counts=dict(self.counts),
            CB_bytes_per_core=4096,internal_DRAM_workspace_bytes=0,
            destination_cache_bytes=4*p.batch*p.sequence*p.layout.output_width,
            destination_lifetime='completed_enclosing_layer_boundary_with_saved_aliases_retained',
            floating_point_arithmetic=False,numerical_or_lifecycle_acceptance=False)


def selected_qkv_words(layer):
    """Only the selected shared-affine owner enables this layout capability.

    Other numerical owners retain their literal codec until independently
    integrated. No model/checkpoint identifiers or rank/sequence cutoffs.
    """
    if (not getattr(layer,'fused_qkv_word_transport_enabled',False)
            or layer.device.type!='xla' or layer.layout is None
            or layer.layout.head_dimension%32 or layer.sequence_length%32
            or layer.partial_words is not None
            or os.environ.get('TT_LANG_RETURN_FUNCTIONAL_OUTPUTS')=='1'
            or os.environ.get('TT_LANG_RETURN_DPS_PAIR')=='1'):
        return None
    owner=getattr(layer,'_fused_qkv_words',None)
    if owner is None:
        owner=FusedQKVWords(layer)
        layer._fused_qkv_words=owner
    return owner
