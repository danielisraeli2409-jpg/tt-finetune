"""First BF16 parallel block with frozen input; existing qualified math owners.

The later FP32 block is a separate owner. No derivative is returned for the
explicitly frozen initial input; all actual adapter derivatives are required.
No model names, precision substitution or CPU training fallback.
"""
from dataclasses import replace
import math
import torch
import torch.nn.functional as F
from .dense_projection import DenseProjectionOwner
from .dense_compiled_affine_replay import compiled_gelu_forward, compiled_gelu_backward
from .dense_typed_parallel_math import typed_affine_forward
from .segmented_resident_engine import bind_symbolic_auxiliary_outputs

CONTRACT='compiled_tt_first_bf16_parallel_frozen_input_v1'


class FirstBF16Projection:
    def __init__(self,projection,*,tokens,device,destinations,boundary,shared_frozen_from=None):
        self.owner=DenseProjectionOwner(projection,tokens=tokens,device=device,destinations=destinations,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.owner)
        self.boundary,self._failed,self._replayed_generation=boundary,False,None
        self.replay_checkpoint_calls,self.owner_ids=0,set()
        if self.owner.forward_program is not None:
            self.owner_ids.add(self.owner.forward_program._tt_lang_operation_entry.operation_id)

    @property
    def pending(self):return self.owner.pending
    @property
    def generation(self):return self.owner.generation
    @property
    def device(self):return self.owner.device
    @property
    def tokens(self):return self.owner.tokens
    @property
    def inputs(self):return self.owner.inputs
    @property
    def outputs(self):return self.owner.outputs

    def refresh(self,a,b):
        if self._failed:raise RuntimeError('first BF16 projection has a failed lifetime')
        self.owner.refresh({self.owner.projection.a_parameter_name:a,self.owner.projection.b_parameter_name:b})

    @torch.no_grad()
    def forward(self,value,*,save_backward=True):
        if self._failed:raise RuntimeError('first BF16 projection has a failed lifetime')
        if type(save_backward) is not bool:raise ValueError('first BF16 checkpoint ownership must be explicit Boolean')
        try:
            output=self.owner.forward(value,save_backward=save_backward,complete_written_destinations=True)
            saved=self.owner.pending
            if not save_backward:
                output,=self.boundary((output,))
                return output
            output,source,rank=self.boundary((output,saved.source,saved.rank_hidden))
            self.owner.pending=replace(saved,source=source,rank_hidden=rank)
            return output
        except Exception:
            self._failed=True
            raise

    @torch.no_grad()
    def replay_backward_source(self,source,*,expected_checkpoint):
        owner,saved=self.owner,self.owner.pending
        if (self._failed or saved is None or saved is not expected_checkpoint or saved.generation!=owner.generation
                or self._replayed_generation==owner.generation or saved.lora_a is not owner.a or saved.lora_b is not owner.b):
            raise RuntimeError('first BF16 replay needs its exact unreplayed current adapter checkpoint')
        if not isinstance(source,torch.Tensor) or source.shape!=(owner.tokens,owner.inputs) or source.dtype!=torch.bfloat16 or source.device!=owner.device:
            raise ValueError('first BF16 replay source changed actual phase/geometry/device')
        try:
            from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
            from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
            fw=build_tt_lang_native_lora_o_path(tokens=owner.tokens,hidden_features=owner.inputs,
                output_features=owner.outputs,logical_rank=owner.logical_rank,scale=owner.projection.lora_scale,
                debug_stage='scaled',memory_mode='all_dram',rank_k_tiles_per_phase=interleaved_matmul_k_phase(
                    rows=owner.tokens,reduction=owner.inputs,columns=owner.reference_rank_width))
            self.owner_ids.add(fw._tt_lang_operation_entry.operation_id)
            delta,rank=fw(source,owner.weight,F.pad(saved.lora_a,(0,0,0,owner.physical_rank-owner.logical_rank)),
                F.pad(saved.lora_b,(0,owner.physical_rank-owner.logical_rank)),
                owner._buffer('replay_delta',(owner.tokens,owner.outputs)),owner._buffer('replay_rank',(owner.tokens,owner.physical_rank)))
            bind_symbolic_auxiliary_outputs((delta, rank))
            source,rank=self.boundary((source,rank[:,:owner.logical_rank]))
            self.owner.pending=replace(saved,source=source,rank_hidden=rank)
            self._replayed_generation=owner.generation;self.replay_checkpoint_calls+=1
        except Exception:
            self._failed=True
            raise

    @torch.no_grad()
    def backward(self,gradient,*,accumulated_input=None):
        if self._failed:raise RuntimeError('first BF16 projection has a failed lifetime')
        owner=self.owner
        from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
        operation=build_tt_lang_native_frozen_lora_backward(tokens=owner.tokens,input_features=owner.inputs,
            output_features=owner.outputs,physical_rank=owner.physical_rank,logical_rank=owner.logical_rank,
            scale=owner.projection.lora_scale,use_saved_rank=True,private_memory='clone',
            accumulate_input_gradient=accumulated_input is not None,adapter_gradient_first=True)
        self.owner_ids.add(operation._tt_lang_operation_entry.operation_id)
        try:
            dx,named=owner.backward(gradient,accumulated=accumulated_input,adapter_gradient_first=True)
            return tuple(self.boundary((dx,named[owner.projection.a_parameter_name],named[owner.projection.b_parameter_name])))
        except Exception:
            self._failed=True
            raise


class FirstBF16ParallelBlock:
    def __init__(self,projections,weight,bias,*,epsilon,position,attention,boundary,contract):
        if (contract!=CONTRACT or set(projections)!={'q','k','v','o','up','down'}
                or not all(isinstance(p,FirstBF16Projection) for p in projections.values())
                or attention.device.type!='xla' or position.device!=attention.device
                or isinstance(epsilon,bool) or not math.isfinite(epsilon) or epsilon<=0):
            raise ValueError('first BF16 block requires explicit XLA frozen-input/parallel owner contract')
        self.tokens,self.heads,self.dimension=attention.tokens,attention.heads,attention.dimension
        self.batch_size=attention.batch_size
        self.rows=self.batch_size*self.tokens
        self.hidden,self.device=self.heads*self.dimension,attention.device
        if ((position.batch_size,position.tokens,position.dimension)!=(self.batch_size,self.tokens,self.dimension)
                or any(p.tokens!=self.rows or p.device!=self.device for p in projections.values())
                or any(v.device!=self.device or v.dtype!=torch.bfloat16 or v.shape!=(self.hidden,)
                    or v.requires_grad for v in (weight,bias))
                or any((p.inputs,p.outputs)!=(self.hidden,self.hidden) for role,p in projections.items() if role in {'q','k','v','o'})
                or projections['up'].inputs!=self.hidden or projections['down'].outputs!=self.hidden
                or projections['up'].outputs!=projections['down'].inputs):
            raise ValueError('first BF16 block changed actual projection/norm geometry')
        self.projections,self.weight,self.bias=projections,weight,bias
        self.epsilon,self.position,self.attention,self.boundary=epsilon,position,attention,boundary
        self.pending,self._failed=None,False

    def _retire(self,*values):return tuple(self.boundary(tuple(values)))
    def _project(self,role,value,*,save_backward=True):
        return self.projections[role].forward(value.reshape(self.rows,-1),
            save_backward=save_backward).reshape(self.batch_size,self.tokens,-1)
    def _backward(self,role,gradient,parameters,accumulated=None):
        dx,da,db=self.projections[role].backward(gradient.reshape(self.rows,-1),
            accumulated_input=None if accumulated is None else accumulated.reshape(self.rows,-1))
        parameters[role]=(da,db)
        return dx.reshape(self.batch_size,self.tokens,-1)

    @torch.no_grad()
    def forward(self,source,masks,*,save_backward=True,logical_attention=False):
        if type(save_backward) is not bool or type(logical_attention) is not bool or (logical_attention and not save_backward):
            raise ValueError('first BF16 forward needs explicit loss/checkpoint/replay ownership')
        if (self._failed or self.pending is not None or source.requires_grad
                or source.shape!=(self.batch_size,self.tokens,self.hidden)
                or source.dtype!=torch.bfloat16 or source.device!=self.device
                or set(masks)!={'attention_output','mlp_output'} or any(v.shape!=source.shape
                    or v.dtype!=torch.float32 or v.device!=self.device or v.requires_grad for v in masks.values())):
            raise ValueError('first BF16 block needs frozen actual input and both ordinal FP32 residual masks')
        try:
            normalized,_=typed_affine_forward(source,self.weight,self.bias,self.epsilon)
            normalized,=self._retire(normalized)
            q,k,v=(self._project(role,normalized,save_backward=save_backward).reshape(
                self.batch_size,self.tokens,self.heads,self.dimension).transpose(1,2)
                for role in ('q','k','v'))
            q,k,v=self._retire(self.position.forward(q),self.position.forward(k),v)
            head=self.attention.forward(q,k,v,save_backward=save_backward,logical_output=logical_attention)
            out=self._project('o',head.reshape(self.batch_size,self.tokens,self.hidden),save_backward=save_backward)
            up=self._project('up',normalized,save_backward=save_backward)
            activated,gelu=compiled_gelu_forward(up.reshape(self.rows,-1))
            activated,gelu_source,tangent=self._retire(activated,gelu.source,gelu.tanh)
            gelu=replace(gelu,source=gelu_source,tanh=tangent)
            down=self._project('down',activated,save_backward=save_backward)
            output,=self._retire((out*masks['attention_output']+down*masks['mlp_output'])+source)
            if save_backward:
                if not logical_attention:
                    replay=self.attention.rematerialize_output(expected_checkpoint=self.attention.pending)
                    owner=self.projections['o']
                    owner.replay_backward_source(replay.reshape(self.rows,self.hidden),expected_checkpoint=owner.pending)
                self.pending=dict(gelu=gelu,masks=dict(masks))
            return output
        except Exception:
            self._failed=True
            raise

    @torch.no_grad()
    def backward(self,gradient):
        if (self._failed or self.pending is None or gradient.shape!=(self.batch_size,self.tokens,self.hidden)
                or gradient.dtype!=torch.float32 or gradient.device!=self.device):
            raise ValueError('first BF16 backward needs actual FP32 output derivative and healthy saved state')
        try:
            masks=self.pending['masks'];parameters={}
            activation=self._backward('down',(gradient*masks['mlp_output']).bfloat16(),parameters)
            up=compiled_gelu_backward(self.pending['gelu'],activation.reshape(self.rows,-1))
            normalized=self._backward('up',up,parameters)
            head=self._backward('o',(gradient*masks['attention_output']).bfloat16(),parameters)
            dq,dk,dv=self.attention.backward(head.reshape(self.batch_size,self.tokens,self.heads,self.dimension))
            dq,dk,dv=self._retire(self.position.backward(dq),self.position.backward(dk),dv)
            for role,value in (('v',dv),('k',dk),('q',dq)):
                normalized=self._backward(role,value.transpose(1,2).reshape(
                    self.batch_size,self.tokens,self.hidden),parameters,normalized)
            self.pending=None
            return None,parameters  # Actual initial input has NO trainable upstream.
        except Exception:
            self._failed=True
            raise
