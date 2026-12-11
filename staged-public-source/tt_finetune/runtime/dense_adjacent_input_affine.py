"""Typed input-affine -> decoder-affine FP32 handoff; BF16 residual unchanged.

Only explicit compiled frozen-score semantics select this path. No model-name,
rank/size dispatch, host evolving arithmetic or altered historical norm owner.
Frozen parameters are shared. Raw values are bucket-private, single-use, and
never checkpoint/optimizer state. Construction is not numerical acceptance.
"""
from dataclasses import dataclass,field,fields,replace
import torch
from .dense_causal_edges import DenseBucketedCausalDeviceEdges
from .dense_compiled_affine_norm import DenseCompiledAffineNorm
from .dense_compiled_affine_caller import DenseCompiledAffineCallerNorm
from .dense_compiled_unrounded_affine_norm import DenseCompiledUnroundedAffineNorm
from .dense_input_edges import COMPILED_INPUT_AFFINE_CONTRACT

CONTRACT='explicit_original_TT_adjacent_frozen_input_affine_FP32_handoff_v1'


def terminal_native_affine_index(plan):
    node=plan.tree
    while node[0]=='reshape':node=node[1]
    if node[0]!='norm':return None
    index=node[1]
    if (type(index) is not int or not 0<=index<len(plan.norms)
            or plan.norms[index][4]!='native' or plan.dropout_sites):
        raise NotImplementedError('adjacent input affine needs its actual native no-dropout producer')
    source=node[2]
    while source[0]=='reshape':source=source[1]
    if source[0]!='lookup':
        raise NotImplementedError('unrepresented arithmetic before adjacent input affine')
    return index


def select_adjacent_input_affine(host,canonical):
    """HOST-only topology election before physical state/descriptors are built."""
    rows=tuple((s,terminal_native_affine_index(host.plan_for(s))) for s in host.sequence_buckets)
    if all(index is None for s,index in rows):return None
    if any(index is None for s,index in rows):
        raise ValueError('adjacent input affine topology changes across physical buckets')
    norm=canonical.layers[0].input_norm
    if norm is None or norm.native_caller is not None or norm.weight is None or norm.bias is None:
        raise NotImplementedError('adjacent decoder norm needs its actual frozen ordinary affine consumer')
    for sequence,index in rows:
        plan=host.plans[sequence]
        if type(plan.batch_size) is not int or plan.batch_size<=0 or sequence%32 or plan.hidden_size%32:
            raise NotImplementedError('adjacent affine needs represented actual positive-B tiled geometry')
    return rows


@dataclass
class DenseAdjacentAffineHandoff:
    layer:object
    rows:int
    width:int
    device:torch.device
    history:list=field(default_factory=list)
    raw:object=None
    generation:int=0
    batch_size:int=1

    def publish(self,raw):
        if self.raw is not None:
            raise RuntimeError('adjacent affine producer has an unconsumed generation')
        if (raw.shape!=(self.rows,self.width) or raw.dtype!=torch.float32 or raw.device!=self.device):
            raise ValueError('adjacent affine producer changed actual FP32 geometry/device')
        self.generation=self.layer.generation+1
        self.raw=raw

    def consume(self,residual):
        if self.raw is None or self.generation!=self.layer.generation:
            raise RuntimeError('adjacent affine consumer lost its same-generation producer')
        if (residual.shape!=(self.rows,self.width) or residual.dtype!=torch.bfloat16
                or residual.device!=self.device):
            raise ValueError('adjacent affine consumer changed its public BF16 geometry/device')
        raw=self.raw;self.raw=None
        self.history.append(dict(physical_sequence=self.rows//self.batch_size,hidden_width=self.width,
            **(dict(physical_batch_size=self.batch_size,physical_rows=self.rows) if self.batch_size!=1 else {}),
            layer_generation=self.generation,raw_dtype='torch.float32',residual_dtype='torch.bfloat16',
            producer_consumed_once=True))
        return raw


class DenseAdjacentInputAffineProducer(DenseCompiledAffineCallerNorm):
    def bind_handoff(self,handoff):
        if hasattr(self,'adjacent_handoff') or self._linear_caller is not None:
            raise RuntimeError('adjacent affine producer must bind exactly once while idle')
        self.adjacent_handoff=handoff

    @torch.no_grad()
    def forward(self,source):
        edge,saved=self.forward_for_linear(source)
        rounded,raw=self.consume_linear_caller(edge)
        rounded,raw=self._boundary((rounded,raw))
        self.adjacent_handoff.publish(raw)
        return rounded,saved


class DenseAdjacentInputAffineConsumer(DenseCompiledUnroundedAffineNorm):
    def bind_handoff(self,handoff):
        if hasattr(self,'adjacent_handoff'):
            raise RuntimeError('adjacent affine consumer must bind exactly once')
        self.adjacent_handoff=handoff

    def forward(self,source):
        return super().forward(self.adjacent_handoff.consume(source))


@dataclass
class DenseAdjacentInputDeviceEdges(DenseBucketedCausalDeviceEdges):
    engine:object=None
    selected_roots:tuple=()
    bindings:dict=field(default_factory=dict,repr=False)
    handoff_history:list=field(default_factory=list,repr=False)

    def validate_idle(self):
        if any(handoff.raw is not None for handoff in self.bindings.values()):
            raise RuntimeError('checkpoint/bucket/input requires no pending adjacent affine handoff')
        if (getattr(self.engine,'_pending_shape',None) is not None
                or getattr(self.engine,'_pending_gradients',None) is not None
                or any(chain._pending or chain._failed for chain in self.engine._chains.values())):
            raise RuntimeError('adjacent affine input/checkpoint requires a healthy idle engine')

    def _prepare_bucket(self,sequence):
        if sequence in self.bindings:return
        from .dense_block_observation import DenseBlockContract
        plan=self.host.plan_for(sequence)
        index=dict(self.selected_roots).get(sequence)
        if index is None or terminal_native_affine_index(plan)!=index:
            raise ValueError('adjacent affine bucket changed its admitted producer grammar')
        layer=self.engine.chain.layers[0]
        if (self.engine.chain.packed.shape.sequence_length!=sequence
                or (plan.batch_size!=1 and self.engine.chain.packed.shape.batch_size!=plan.batch_size)
                or not layer.compiled_frozen_frontend or type(layer.contract) is not DenseBlockContract
                or layer.contract.parallel or layer.pending is not None or layer.generation):
            raise ValueError('adjacent affine binding requires its fresh mapped sequential frozen-score consumer')
        slot=layer.contract.attention_norm
        old_consumer=layer.native_norms[slot]
        if sequence not in self.inputs:
            self.inputs[sequence]=plan.to(self.device,dropout_controller=self.dropout_controller,
                numerical_contract=self.numerical_contract,native_affine_contract=self.native_affine_contract)
        input_edges=self.inputs[sequence];old_producer=input_edges.native_norm_owners[index]
        if not isinstance(old_producer,DenseCompiledAffineNorm) or not isinstance(old_consumer,DenseCompiledAffineNorm):
            raise ValueError('adjacent affine needs both actual compiled frozen affine owners')
        if old_producer.rows!=old_consumer.rows or old_producer.rows!=plan.batch_size*sequence:
            raise ValueError('adjacent affine producer/consumer changed actual batch rows')
        handoff=DenseAdjacentAffineHandoff(layer,plan.batch_size*plan.sequence_length,plan.hidden_size,self.device,
            self.handoff_history,batch_size=plan.batch_size)
        producer=DenseAdjacentInputAffineProducer(old_producer.norm,rows=old_producer.rows,device=self.device,
            destinations=old_producer.destinations,prefix=old_producer.prefix,shared_frozen_from=old_producer)
        consumer=DenseAdjacentInputAffineConsumer(old_consumer.norm,rows=old_consumer.rows,device=self.device,
            destinations=old_consumer.destinations,prefix=old_consumer.prefix,shared_frozen_from=old_consumer)
        producer.bind_handoff(handoff);consumer.bind_handoff(handoff)
        owners=list(input_edges.native_norm_owners);owners[index]=producer
        self.inputs[sequence]=replace(input_edges,native_norm_owners=tuple(owners))
        layer.native_norms[slot]=consumer;self.bindings[sequence]=handoff

    def embed(self,input_ids,*,training=True):
        if (input_ids.device.type!='cpu' or input_ids.dtype!=torch.long or input_ids.ndim!=2
                or input_ids.shape[0]!=self.host.plan_for(int(input_ids.shape[1])).batch_size):
            raise ValueError('adjacent affine input requires its actual CPU int64 admitted-batch tokens')
        self.validate_idle()
        sequence=int(input_ids.shape[1])
        self.engine.select_sequence_bucket(sequence)
        self._prepare_bucket(sequence)
        return super().embed(input_ids,training=training)


def bind_adjacent_input_affine(edges,engine,selection):
    if selection is None:return edges,None
    if (type(edges) is not DenseBucketedCausalDeviceEdges or edges.inputs
            or edges.native_affine_contract!=COMPILED_INPUT_AFFINE_CONTRACT
            or getattr(engine,'adjacent_input_profile',None) is not None):
        raise ValueError('adjacent affine requires fresh bucketed compiled input edges')
    result=DenseAdjacentInputDeviceEdges(**{f.name:getattr(edges,f.name) for f in fields(DenseBucketedCausalDeviceEdges)},
        engine=engine,selected_roots=selection)
    engine.adjacent_input_profile=result
    audit=dict(contract=CONTRACT,physical_buckets=[s for s,i in selection],
        producer_paths=[edges.host.plans[s].norms[i][0] for s,i in selection],
        decoder_affine_consumer=edges.host.canonical.layers[0].input_norm.path,
        raw_storage='bucket_private_single_use_not_checkpoint_or_optimizer_state',
        frozen_weights_shared=True,BF16_residual_unchanged=True,
        additional_live_FP32_input_bytes=sum(4*s*edges.host.canonical.architecture.hidden_size for s,i in selection),
        covered_by_existing_compiled_frozen_affine_memory_reserve=True,
        observed_handoffs=result.handoff_history,numerical_or_lifecycle_accepted=False)
    return result,audit


def static_adjacent_input_identity(audit):
    """Checkpoint identity never contains mutable execution counters/history."""
    if audit.get('contract')!=CONTRACT:
        raise ValueError('adjacent affine identity requires its selected explicit contract')
    return dict(contract=CONTRACT,physical_buckets=tuple(audit['physical_buckets']),
        producer_paths=tuple(audit['producer_paths']),decoder_affine_consumer=audit['decoder_affine_consumer'],
        input_contract=COMPILED_INPUT_AFFINE_CONTRACT,
        consumer_contract='explicit_original_TT_unrounded_FP32_adjacent_affine_consumer_v1',
        raw_storage=audit['raw_storage'],BF16_residual_unchanged=audit['BF16_residual_unchanged'])
