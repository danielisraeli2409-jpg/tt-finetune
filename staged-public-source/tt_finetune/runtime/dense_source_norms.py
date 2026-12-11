"""Actual source norm ports on existing layer/attention owners; no new math."""
from dataclasses import dataclass

from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding


class DenseSourceLayerNormBinding(SourceTTTrainableLayerNormBinding):
    """Preserve the qualified high-level math with explicit train/eval lifetime."""
    def forward(self, source, *, save_backward=True):
        return super().forward(source,save_backward=(save_backward and
            getattr(self,'_source_save_backward',True)))


@dataclass(frozen=True)
class DenseSourceNormPort:
    layer: int
    slot: str
    norm: object
    input_shape: tuple


def source_norm_ports(canonical, *, tokens, batch_size):
    """Existing actual execution slots, with original shaped norm callers."""
    if (type(batch_size)is not int or batch_size<1 or type(tokens)is not int
            or tokens<1 or tokens%batch_size):
        raise ValueError('Source norm ports need actual B and B*S geometry')
    sequence=tokens//batch_size
    ports=[]
    for layer in canonical.layers:
        d=canonical.architecture.for_layer(layer.index)
        block=(layer.block_norms if layer.block_norms else
               (('input',layer.input_norm),('post',layer.post_norm)))
        for slot,norm in block:
            if norm is not None:ports.append(DenseSourceNormPort(layer.index,slot,norm,
                (batch_size,sequence,d.hidden_size)))
        for slot,norm,heads in(('q',layer.query_norm,d.attention_heads),
                              ('k',layer.key_norm,d.kv_heads)):
            if norm is None:continue
            if d.block_norm_placement=='branch_post_norm':
                shape=(batch_size,sequence,heads*d.head_dimension)
            else:
                shape=(batch_size,heads,sequence,d.head_dimension)
            ports.append(DenseSourceNormPort(layer.index,slot,norm,shape))
    return tuple(ports)


def install_source_norm_binding(layer, slot, binding):
    """Bind only a real existing norm consumer at an initial idle boundary."""
    if layer.pending is not None or layer.generation:
        raise RuntimeError('Source norm consumers bind only at an initial idle layer boundary')
    if slot in layer.native_norms:
        layer.native_norms[slot]=binding
        getattr(layer,'norms',{}).pop(slot,None)
        return
    if slot in getattr(layer,'norms',{}):
        layer.native_norms[slot]=binding;layer.norms.pop(slot)
        return
    if slot in('q','k'):
        attention=getattr(layer,'logical_head_attention',None)
        position=getattr(attention,'query_position'if slot=='q'else'key_position',None)
        from .dense_module_qk_position import DenseModuleQKPosition
        if isinstance(position,DenseModuleQKPosition):
            o=position.observation;layout=o.fused_layout
            heads=layout.query_heads if slot=='q'else layout.kv_heads
            expected=(o.batch_size,heads,o.tokens,layout.head_dimension)
            shape=(binding.input_shape if hasattr(binding,'input_shape')else
                   binding.observation.expression.root_shapes[0])
            if shape!=expected:
                raise ValueError('Source QK norm binding differs from its actual observed shaped caller')
            position.norm=binding
            return
    raise NotImplementedError('Actual trainable norm slot has no existing source-typed execution consumer: '+slot)
