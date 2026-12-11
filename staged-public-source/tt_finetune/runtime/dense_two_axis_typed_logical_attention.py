"""Opt-in complete two-axis typed attention candidate, NOT broad acceptance.

Reported SDK primal and logical replay/adjoint remain separate contracts.
Checkpoint: only actual-phase Q/K/V plus compact FP32 max/inverse. Raw NoC
word transport owns non-model channel padding; no full device mask/P/arena.
Needs preserved Original component and actual-model STRICT5 qualification.
"""
from dataclasses import dataclass
import hashlib
import os
import torch

from tt_finetune.runtime.dense_typed_logical_attention import (
    DenseTypedLogicalAttention,TYPED_LOGICAL_ATTENTION_CONTRACT,typed_loss_forward_scale)
from tt_finetune.runtime.dense_typed_attention_memory import TypedAttentionWorkspace
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan
from tt_finetune.kernels.tt_lang_sdk_finite_mask_forward import build_sdk_finite_forward
from ..kernels.tt_lang_two_axis_typed_attention import TypedBF16Forward,TypedBF16Backward,TypedFP32Forward,TypedFP32Backward,build
from ..kernels.tt_lang_typed_head_words import TypedHeadWordsPlan,build_typed_head_words
from ..kernels.tt_lang_positive_zero_sdk import PositiveZeroFinitePattern,PositiveZeroSDKPlan


POLICY_ENV='TT_FINETUNE_TYPED_LOGICAL_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'


def typed_attention_memory_owner_class(*,policy=None):
    if policy is None:
        policy=os.environ.get(POLICY_ENV,'legacy')
    if policy=='legacy':return DenseTypedLogicalAttention
    if policy==CANDIDATE_POLICY:return DenseTwoAxisTypedLogicalAttention
    raise ValueError('unknown typed logical attention memory policy')


def typed_attention_memory_inputs(mask,*,tokens,device,boundary,batch_size=1,policy=None):
    owner=typed_attention_memory_owner_class(policy=policy)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('typed attention needs a positive physical batch')
    if (not isinstance(mask,torch.Tensor) or mask.device.type!='cpu' or mask.requires_grad
            or mask.dtype!=torch.bfloat16 or tuple(mask.shape)!=(batch_size,1,tokens,tokens)):
        raise ValueError('typed attention needs its actual frozen CPU BF16 mask for every batch example')
    if owner is DenseTypedLogicalAttention:
        from .segmented_resident_engine import stream_initialized_input

        additive, = boundary((stream_initialized_input('attention.additive_mask', mask, device),))
        return owner, additive, dict(additive_mask=additive)
    # The procedural kernel shares one mask across examples. Verify every
    # example against the same exact words using row-sized HOST scratch.
    pattern = None
    for example in mask[:, 0]:
        digest=hashlib.sha256()
        for row in example:
            digest.update(row.contiguous().view(torch.uint8).numpy().tobytes())
        observed=digest.hexdigest()
        if pattern is None:
            pattern=PositiveZeroFinitePattern(tokens,'bfloat16',observed)
        elif observed!=pattern.observed_sha256:
            raise ValueError('compact typed mask differs across batch examples')
    return owner,None,dict(pattern=pattern)


@dataclass(frozen=True)
class CompactTypedCheckpoint:
    query:torch.Tensor
    key:torch.Tensor
    value:torch.Tensor
    maximum:torch.Tensor
    inverse:torch.Tensor
    generation:int


class DenseTwoAxisTypedLogicalAttention(DenseTypedLogicalAttention):
    def __init__(self,*,tokens,heads,dimension,scale,device,destinations,boundary,pattern,contract,batch_size=1,
                 parallel_heads=False):
        # DO NOT call the full-mask/full-probability parent constructor.
        workspaces=[TypedAttentionWorkspace(tokens,heads,dimension,phase,batch_size=batch_size)
                    for phase in (torch.bfloat16,torch.float32)]
        geometry=workspaces[0]
        self.shape,self.output_shape=geometry.logical_shape,geometry.returned_shape
        self._destination_specs={(role,dtype):shape for workspace in workspaces
                                 for role,(shape,dtype) in workspace.destination_specs().items()}
        self.tokens,self.heads,self.dimension=tokens,heads,dimension
        self.batch_size=batch_size
        self.device=torch.device(device)
        if (self.device.type!='xla' or destinations.device!=self.device or not callable(boundary)
                or type(pattern) is not PositiveZeroFinitePattern or pattern.tokens!=tokens
                or contract!=TYPED_LOGICAL_ATTENTION_CONTRACT or type(parallel_heads) is not bool):
            raise ValueError('compact typed attention needs actual observed mask, native device and unchanged contract')
        self.scale,self.contract,self.pattern=scale,contract,pattern
        self.physical_dimension=geometry.physical_dimension
        self.destinations,self.boundary=destinations,boundary
        self.owner_ids=set()
        self.loss_scales={dtype:typed_loss_forward_scale(scale,dtype) for dtype in (torch.bfloat16,torch.float32)}
        self.geometry=TwoAxisEagerPlan(batch_size,heads,tokens,self.physical_dimension,mask_fill=pattern.floor)
        self.sdk={dtype:PositiveZeroSDKPlan(batch_size,heads,heads,tokens,self.physical_dimension,pattern,s)
            for dtype,s in self.loss_scales.items()}
        bf16_forward, bf16_backward = TypedBF16Forward, TypedBF16Backward
        fp32_forward, fp32_backward = TypedFP32Forward, TypedFP32Backward
        if parallel_heads:
            from ..kernels.tt_lang_two_axis_head_parallel_typed import (
                WholeHeadTypedBF16Backward, WholeHeadTypedBF16Forward,
                WholeHeadTypedFP32Backward, WholeHeadTypedFP32Forward,
            )

            bf16_forward, bf16_backward = WholeHeadTypedBF16Forward, WholeHeadTypedBF16Backward
            fp32_forward, fp32_backward = WholeHeadTypedFP32Forward, WholeHeadTypedFP32Backward
        self.forward_plans={torch.bfloat16:bf16_forward(self.geometry,alpha=scale),
            torch.float32:fp32_forward(self.geometry,alpha=scale)}
        self.backward_plans={dtype:{phase:kind(self.geometry,phase,alpha=scale)
            for phase in ('row_correction','dq','dkdv')} for dtype,kind in
            ((torch.bfloat16,bf16_backward),(torch.float32,fp32_backward))}
        self.pending=None;self.generation=self.forward_calls=self.backward_calls=0
        self.rematerialization_calls=0;self._replayed_generation=None;self._failed=False

    def _call(self,operation,*args):
        self.owner_ids.add(operation._tt_lang_operation_entry.operation_id)
        return operation(*args)

    @property
    def tensors(self):
        p=self.pending
        return () if p is None else (p.query,p.key,p.value,p.maximum,p.inverse)

    def rebind(self,mapping):
        if self.pending is not None:
            self.pending=CompactTypedCheckpoint(*(mapping.get(id(v),v) for v in self.tensors),self.pending.generation)

    def boundary_scratch_names(self):
        # One typed owner may be used in either phase; names include the
        # actual dtype. Reading the union allocates no unused phase buffers.
        return tuple('compact_typed.'+role+'.'+str(dtype) for role,dtype in self._destination_specs)

    def _buffer(self,role,shape,dtype):
        selected=self._destination_specs.get((role,dtype))
        # Shapes alone are not roles: a forbidden S*Ck matrix can coincide
        # numerically with a legitimate flattened B*H*S statistic vector.
        if selected is None or tuple(shape)!=selected:
            raise ValueError('unbounded or unowned compact typed destination')
        return self.destinations.buffer('compact_typed.'+role+'.'+str(dtype),shape,dtype)

    def _physical(self,value,role):
        self._check_heads(value)
        plan=TypedHeadWordsPlan(self.batch_size,self.heads,self.tokens,self.dimension,True,str(value.dtype).split('.')[-1])
        return self._retire(self._call(build_typed_head_words(plan),value,self._buffer(role,plan.output_shape,value.dtype)))[0]

    def _logical(self,value,role):
        plan=TypedHeadWordsPlan(self.batch_size,self.heads,self.tokens,self.dimension,False,str(value.dtype).split('.')[-1])
        return self._retire(self._call(build_typed_head_words(plan),value,self._buffer(role,plan.output_shape,value.dtype)))[0]

    def _logical_forward(self,q,k,v):
        plan=self.forward_plans[q.dtype]
        return self._retire(*self._call(build(plan),q,k,v,self._buffer('logical.output',plan.vector_shape,q.dtype),
            self._buffer('maximum',plan.statistics_shape,torch.float32),
            self._buffer('inverse',plan.statistics_shape,torch.float32)))

    @torch.no_grad()
    def forward(self,query,key,value,*,save_backward=True,logical_output=False):
        if (type(save_backward) is not bool or type(logical_output) is not bool
                or logical_output and not save_backward or self._failed or self.pending is not None):
            raise ValueError('compact typed attention needs healthy idle explicit loss/replay ownership')
        self._check_heads(query,key,value)
        try:
            result=None
            if not logical_output:
                sdk=self.sdk[query.dtype]
                q,k,v=(self._physical(x.bfloat16(),'sdk.'+role) for x,role in
                    zip((query,key,value),('q','k','v'),strict=True))
                result,=self._retire(self._call(build_sdk_finite_forward(sdk),q,k,v,
                    self._buffer('sdk.output',sdk.query_shape,torch.bfloat16)))
                result,=self._retire(self._logical(result,'reported.output').to(query.dtype).transpose(1,2).contiguous())
            if save_backward:
                q,k,v=(self._physical(x,'checkpoint.'+role) for x,role in
                    zip((query,key,value),('q','k','v'),strict=True))
                output,maximum,inverse=self._logical_forward(q,k,v)
                self.generation+=1
                self.pending=CompactTypedCheckpoint(q,k,v,maximum,inverse,self.generation)
                if logical_output:result,=self._retire(self._logical(output,'logical.output.words').transpose(1,2).contiguous())
            self.forward_calls+=1
            return result
        except Exception:
            self._failed=True;raise

    @torch.no_grad()
    def rematerialize_output(self,*,expected_checkpoint):
        p=self.pending
        if (self._failed or p is None or p is not expected_checkpoint or p.generation!=self.generation
                or self._replayed_generation==self.generation):
            raise RuntimeError('compact typed replay lost its exact current checkpoint')
        try:
            output,_maximum,_inverse=self._logical_forward(p.query,p.key,p.value)
            result,=self._retire(self._logical(output,'replay.output.words').transpose(1,2).contiguous())
            self._replayed_generation=self.generation;self.rematerialization_calls+=1
            return result
        except Exception:
            self._failed=True;raise

    @torch.no_grad()
    def backward(self,gradient):
        p=self.pending
        if (self._failed or p is None or p.generation!=self.generation
                or tuple(gradient.shape)!=self.output_shape
                or gradient.device!=self.device or gradient.dtype!=p.query.dtype):
            raise ValueError('compact typed backward lost its current actual phase/checkpoint')
        try:
            dy=self._physical(gradient.transpose(1,2),'gradient')
            common=(p.query,p.key,p.value,dy,p.maximum,p.inverse)
            plans=self.backward_plans[dy.dtype]
            correction,=self._retire(self._call(build(plans['row_correction']),*common,
                self._buffer('row.correction',plans['row_correction'].statistics_shape,torch.float32)))
            dq,=self._retire(self._call(build(plans['dq']),*common,correction,
                self._buffer('dq',plans['dq'].vector_shape,dy.dtype)))
            dk,dv=self._retire(*self._call(build(plans['dkdv']),*common,correction,
                self._buffer('dk',plans['dkdv'].vector_shape,dy.dtype),
                self._buffer('dv',plans['dkdv'].vector_shape,dy.dtype)))
            result=tuple(self._logical(x,role+'.words') for x,role in zip((dq,dk,dv),('dq','dk','dv'),strict=True))
            self.pending=None;self.backward_calls+=1
            return result
        except Exception:
            self._failed=True;raise

    def provenance(self):
        return dict(contract=self.contract,candidate='two_axis_typed_logical_compact_candidate_v1',
            actual_shape=list(self.shape),physical_dimension=self.physical_dimension,attention_tile=[32,32],
            reported_forward='bounded procedural positive-zero/BF16-min mask; SDK BF16 padded primal; actual-phase scalar',
            checkpoint='three phase vectors plus FP32 max/inverse',full_mask_bytes=0,full_probability_bytes=0,
            replay_and_adjoint_worker_grid=list(getattr(self.forward_plans[torch.float32], 'core_grid', (1,1))),
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,rematerialization_calls=self.rematerialization_calls,
            pending_checkpoint=self.pending is not None,numerical_accepted=False,physical_peak='UNKNOWN',
            model_accuracy_accepted=False,registered_public_dispatch=True,
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            actual_native_owner_ids=sorted(self.owner_ids),owner_ids_NOT_emitted_execution_proof=True)
