"""Frozen FP32 rotary producer for the explicit centered Original-TT profile.

Actual CPU module/consumer observations remain BF16. Full compiled training
instead consumes FP32 trig constants, so widen neither CPU nor BF16 TT tables
as a substitute. Reproduce the frozen BF16-frequency/FP32-phase producer once
on TT. No reference artifacts, model-name dispatch or evolving host values.
"""
from dataclasses import dataclass
import copy
import hashlib
import inspect
from pathlib import Path

import torch

CONTRACT='actual_BF16_frequency_interleaved_FP32_phase_TT_module_trig_constants_v2'
SAFE_TABLE_CONTRACT='actual_BF16_frequency_interleaved_BF16_TT_module_tables_widened_transport_v1'
FRONTEND=dict(tt_legacy_compile=True,tt_use_aot_autograd=False,
    tt_enable_torch_fx_fusion_pass=False,enable_const_eval=False)


def _sha(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def interleaved_frozen_tables(inverse,positions):
    """Literal emitted phase grammar, including the full leading singleton."""
    phase=inverse.float().reshape(1,1,-1)*positions.float().reshape(1,-1,1)
    phase=phase.repeat_interleave(2,dim=-1).unsqueeze(1)
    return phase.cos().squeeze(1),phase.sin().squeeze(1)


@torch.no_grad()
def observe_frozen_centered_producer(rotary,previous,*,tokens,hidden_features,dimension):
    if (type(tokens) is not int or tokens<2 or type(dimension) is not int or dimension<=0
            or dimension%32 or type(hidden_features) is not int or hidden_features<=0
            or not callable(previous) or not isinstance(rotary,torch.nn.Module)):
        raise ValueError('centered frozen producer needs actual tiled physical geometry/module')
    buffers=dict(rotary.named_buffers())
    inverse=buffers.get('inv_freq')
    if (len(buffers)!=1 or any(True for _ in rotary.parameters()) or inverse is None
            or inverse.device.type!='cpu' or inverse.dtype!=torch.bfloat16
            or inverse.shape!=(dimension//2,) or inverse.requires_grad or not bool(inverse.isfinite().all())
            or getattr(rotary,'attention_scaling',None)!=1. or getattr(rotary,'rope_type',None)!='default'):
        raise ValueError('centered frozen producer requires actual immutable BF16/default/unit frequencies')
    initial=_sha(inverse)
    ids=torch.arange(tokens).reshape(1,tokens)
    hidden=torch.zeros(1,tokens,hidden_features,dtype=torch.bfloat16)
    expected=tuple(rotary(hidden,ids))
    prior=tuple(previous(tokens))
    wide=tuple(rotary(hidden.float(),ids))
    literal=interleaved_frozen_tables(inverse,ids)
    for values,dtype in ((expected,torch.bfloat16),(prior,torch.bfloat16),(wide,torch.float32)):
        if (len(values)!=2 or any(v.device.type!='cpu' or v.dtype!=dtype
                or v.shape!=(1,tokens,dimension) or v.requires_grad or not bool(v.isfinite().all()) for v in values)):
            raise ValueError('actual centered frozen producer changed its output ABI')
    if (tuple(map(_sha,expected))!=tuple(map(_sha,prior))
            or tuple(map(_sha,wide))!=tuple(map(_sha,literal)) or _sha(inverse)!=initial):
        raise ValueError('actual centered frozen producer differs from unchanged interleaved phase grammar')
    source=Path(inspect.getfile(type(rotary)))
    identity=dict(contract=CONTRACT,actual_physical_sequence_length=tokens,head_dimension=dimension,
        actual_module_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        actual_BF16_frequency_sha256=initial,actual_BF16_table_sha256=tuple(map(_sha,expected)),
        actual_CPU_FP32_table_sha256=tuple(map(_sha,wide)),
        actual_positions_sha256=_sha(ids),actual_frequency_storage_dtype='torch.bfloat16',
        compiled_table_dtype='torch.float32',actual_consumer_observation_dtype='torch.bfloat16',
        phase='actual_BF16_frequency_cast_FP32_times_actual_FP32_positions_repeat_interleave2',
        frozen_only_host_readback=True,evolved_host_training=False,frontend=dict(FRONTEND))
    return inverse.detach().clone(),ids,identity


@dataclass(frozen=True)
class FrozenCenteredPosition:
    cosine: object
    sine: object
    identity: dict

    def validate(self,*,tokens,dimension):
        values=(self.cosine,self.sine)
        if (self.identity.get('contract') not in (CONTRACT,SAFE_TABLE_CONTRACT)
                or self.identity.get('actual_physical_sequence_length')!=tokens
                or self.identity.get('head_dimension')!=dimension
                or any(not isinstance(v,torch.Tensor) or v.device.type!='cpu' or v.dtype!=torch.float32
                    or v.shape!=(1,tokens,dimension) or v.requires_grad or not bool(v.isfinite().all()) for v in values)
                or tuple(map(_sha,values))!=tuple(self.identity.get('compiled_FP32_table_sha256',()))):
            raise ValueError('compiled centered frozen constants changed words, geometry or precision identity')

    def checkpoint_identity(self):
        self.validate(tokens=self.identity['actual_physical_sequence_length'],dimension=self.identity['head_dimension'])
        return dict(self.identity)


@torch.no_grad()
def _compile_actual_frozen_module(rotary,*,tokens,hidden_features,device,batch_size=1,table_dtype=torch.float32):
    """Keep actual module ancestry; literal commutation changes TT trig layout.

    Only the dummy x dtype is FP32, matching full-training internal constants.
    Do not replace its matmul/duplication with an equivalent Python expression:
    that allowed the compiler to move duplication after trig in Source243.
    """
    from .segmented_resident_engine import _device_data_leaves
    if table_dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('unrepresented centered frozen producer output precision')
    producer=copy.deepcopy(rotary).to(device=device)
    hidden=torch.zeros(batch_size,tokens,hidden_features,dtype=table_dtype,device=device)
    ids=torch.arange(tokens).reshape(1,tokens).to(device)
    hidden,ids=_device_data_leaves((hidden,ids),allow_materialized_aliases=True)
    compiled=torch.compile(producer,backend='tt',options=dict(FRONTEND))
    with torch.no_grad():
        outputs=_device_data_leaves(tuple(compiled(hidden,ids)),allow_materialized_aliases=True)
        return tuple(v.cpu().contiguous() for v in outputs)


@torch.no_grad()
def compile_centered_frozen_position(model,selection,previous,*,device,materialize=None):
    from .dense_centered_compiled_replay import CenteredReplaySelection
    from .execution_runtime import _rotary_owner
    bounded=isinstance(selection,CenteredReplaySelection) and selection.attention_memory_policy is not None
    if (not isinstance(selection,CenteredReplaySelection)
            or (len(selection.sequence_buckets)!=1 if bounded else selection.sequence_buckets!=(128,))
            or selection.frozen_position is not None or torch.device(device).type!='xla'):
        raise ValueError('compiled centered constants require their fresh selected XLA physical profile')
    tokens=selection.sequence_buckets[0]
    if bounded:selection.validate(selection.canonical,tokens)
    canonical=selection.canonical;d=canonical.architecture
    actual=_rotary_owner(model,canonical.mapping.decoder_path)
    _,_,identity=observe_frozen_centered_producer(actual,previous,tokens=tokens,
        hidden_features=d.hidden_size,dimension=d.head_dimension)
    safe=getattr(selection,'reference_attention_family',None)=='safe_streamed'
    table_dtype=torch.bfloat16 if safe else torch.float32
    if materialize is None:
        hosts=_compile_actual_frozen_module(actual,tokens=tokens,hidden_features=d.hidden_size,
            device=device,batch_size=selection.batch_size,table_dtype=table_dtype)
    else:
        hosts=materialize(actual,descriptor=d,tokens=tokens,batch_size=selection.batch_size,
                          table_dtype=table_dtype,observation=identity)
    if safe:
        if len(hosts)!=2 or any(t.dtype!=torch.bfloat16 for t in hosts):
            raise RuntimeError('safe reference requires actual TT BF16 rotary table outputs')
        identity.update(contract=SAFE_TABLE_CONTRACT,reference_attention_family='safe_streamed',
            actual_compiled_BF16_table_sha256=tuple(map(_sha,hosts)),
            producer_output_dtype='torch.bfloat16',transport_dtype='torch.float32')
        hosts=tuple(t.float() for t in hosts)  # Immutable BF16 source words, widened only for position arithmetic.

    if len(hosts)!=2 or _sha(actual.inv_freq)!=identity['actual_BF16_frequency_sha256']:
        raise RuntimeError('compiled centered producer changed actual frozen frequency state')
    identity.update(compiled_FP32_table_sha256=tuple(map(_sha,hosts)),
        producer_source_sha256=hashlib.sha256(inspect.getsource(inspect.unwrap(actual.forward)).encode()).hexdigest(),
        producer_context='private_unchanged_actual_module_FP32_dummy_dtype',
        literal_phase_helper_is_CPU_observation_only=True,
        native_numerical_accepted=False,lifecycle_accepted=False)
    if safe:identity['producer_context']='private_unchanged_actual_module_BF16_dummy_dtype_then_lossless_FP32_table_transport'
    if selection.batch_size!=1:identity['actual_training_batch_size']=selection.batch_size
    result=FrozenCenteredPosition(*hosts,identity)
    result.validate(tokens=tokens,dimension=d.head_dimension)
    return result


@torch.no_grad()
def bind_centered_frozen_position(attention,frozen):
    """Replace ONLY selected rotary constants, never NoPE or a pairing owner."""
    from .dense_promoted_interleaved_head_attention import DensePromotedInterleavedHeadAttention
    from .dense_promoted_interleaved_position import DensePromotedInterleavedRowPosition
    if type(attention) is not DensePromotedInterleavedHeadAttention or not isinstance(frozen,FrozenCenteredPosition):
        raise ValueError('centered frozen binding requires its actual typed attention/constant authority')
    sequence=getattr(attention,'sequence_length',attention.tokens)
    batch=getattr(attention,'batch_size',1)
    frozen.validate(tokens=sequence,dimension=attention.query_geometry.logical_dimension)
    if batch!=1 and frozen.identity.get('actual_training_batch_size')!=batch:
        raise ValueError('compiled centered constants changed actual training batch authority')
    bucket=attention.bucket_contract
    if bucket.position is None:
        return False  # No identity RoPE and no table injection into NoPE.
    if (bucket.table_dtype!=torch.bfloat16
            or tuple(bucket.table_sha256)!=tuple(frozen.identity['actual_BF16_table_sha256'])):
        raise ValueError('compiled centered constants lost their actual BF16 bucket observation')
    from .segmented_resident_engine import stream_initialized_input

    for position in (attention.query_position,attention.key_position):
        if (type(position) is not DensePromotedInterleavedRowPosition or position.contract!=bucket.position
                or position.forward_plan.tokens!=sequence or position.forward_plan.batch_size!=batch):
            raise ValueError('compiled centered constants cannot replace another position execution owner')
        if getattr(position,'compiled_frozen_position',None) is not None:
            if position.compiled_frozen_position is not frozen:
                raise ValueError('constructed centered sources changed frozen authority')
            # Factory already uploaded the SAME compiled FP32 source words;
            # replacing them here would recreate duplicates and startup peaks.
            continue
        repeats=position.forward_plan.batch_size*position.forward_plan.heads
        position.cosine=stream_initialized_input(f"{position.prefix}.compiled_cosine",
            frozen.cosine[0].repeat(repeats,1),position.device)
        position.sine=stream_initialized_input(f"{position.prefix}.compiled_sine",
            frozen.sine[0].repeat(repeats,1),position.device)
    return True
