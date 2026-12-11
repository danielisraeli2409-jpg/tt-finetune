"""Experimental dynamic-LR owner over the SAME packed p/m/v authority.

Not selected by default. Fixed-LR AdamWScalars and archived counter authorities
remain unchanged. Public/Native scalar-port integration needs its own proof.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .scheduled_adamw_math import scheduled_adamw_parameter_step


@dataclass(frozen=True)
class ScheduledAdamWInputs:
    previous_step: torch.Tensor
    learning_rate: torch.Tensor


class ScheduledPackedAdamW:
    contract = "SOURCE_TYPED_DYNAMIC_FP32_LR_PACKED_ADAMW_V1"

    def __init__(self, packed, *, multipliers, beta1, beta2, epsilon, weight_decay, execution_policy=None):
        self.state_dtype=packed.trainable_pages.dtype
        if self.state_dtype not in(torch.bfloat16,torch.float32):
            raise ValueError('Dynamic AdamW requires its source-typed BF16 or FP32 state lane')
        if self.state_dtype==torch.float32:self.contract='SOURCE_TYPED_FP32_STATE_DYNAMIC_LR_PACKED_ADAMW_V1'
        actual=set(packed.logical_state())
        if not actual or set(multipliers)!=actual or any(type(v)not in(int,float)
                or not math.isfinite(v)or v<=0 for v in multipliers.values()):
            raise ValueError('Dynamic AdamW requires every actual parameter group exactly once')
        if any(type(v)not in(int,float)or not math.isfinite(v)for v in(beta1,beta2,epsilon,weight_decay)):
            raise ValueError('Dynamic AdamW hyperparameters must be finite')
        if not 0<=beta1<1 or not 0<=beta2<1 or epsilon<=0 or weight_decay<0:
            raise ValueError('Dynamic AdamW hyperparameters outside their mathematical domains')
        self.packed,self.multipliers=packed,dict(multipliers)
        self.execution_policy=execution_policy
        self.hyperparameters=dict(beta1=beta1,beta2=beta2,epsilon=epsilon,weight_decay=weight_decay)

    def __call__(self,state,gradients,step,learning_rate):
        rows=self.packed.trainable_pages.shape[0]
        if (state.shape!=(rows*3,32)or state.dtype!=self.state_dtype
                or gradients.device!=state.device or gradients.dtype!=state.dtype
                or step.shape!=()or step.dtype!=torch.float32 or step.device!=state.device
                or learning_rate.shape!=(32,32)or learning_rate.dtype!=torch.float32
                or learning_rate.device!=state.device):
            raise ValueError('Dynamic AdamW requires its actual state dtype and source-typed FP32 scalar inputs')
        logical_gradients=self.packed.logical_gradients(gradients)
        planes=[state[i*rows:(i+1)*rows].clone()for i in range(3)]
        logical=[self.packed.logical_state(plane)for plane in planes]
        next_step=None
        grouped=None
        if self.execution_policy is not None:
            from .native_optimizer_groups import scheduled_group_update
            grouped,next_step,self.actual_optimizer_groups=scheduled_group_update(
                self,logical,logical_gradients,step,learning_rate)
        for region in self.packed.regions:
            name=region.parameter_name
            if name is None:continue
            logical_shape=region.logical_shape
            count=math.prod(logical_shape)
            if grouped is None:
                # Match the original group multiply THEN its 1x1 field slice.
                group_lr=learning_rate*self.multipliers[name]
                logical_shape=region.logical_shape
                count=math.prod(logical_shape)
                extent=(count+1023)//1024*1024
                from .source_optimizer_padding import pack_source_optimizer_parameter
                def source_pack(value):
                    return pack_source_optimizer_parameter(value,extent)
                values=[source_pack(plane[name]).clone()for plane in logical]
                local_step=step.clone()
                from .native_frontend_fx import source_step
                values,local_step=source_step(self,values,source_pack(logical_gradients[name]),
                    local_step,group_lr[:1,:1])
                if next_step is None:next_step=local_step
            else:
                values=[plane[name]for plane in grouped]
            physical_rows,physical_columns=region.physical_shape
            row_start,row_stop=region.page_offset*32,(region.page_offset+region.page_count)*32
            for plane,value in zip(planes,values,strict=True):
                # Preserve every unrelated physical word, including nonzero
                # padding sentinels and inactive slots. Only logical entries mutate.
                matrix=plane[row_start:row_stop].reshape(physical_rows//32,physical_columns//32,32,32).permute(0,2,1,3).reshape(physical_rows,physical_columns).clone()
                logical_rows,logical_columns=region.logical_shape
                matrix[:logical_rows,:logical_columns]=value.reshape(-1)[:count].reshape(logical_shape)
                pages=matrix.reshape(physical_rows//32,32,physical_columns//32,32).permute(0,2,1,3).reshape(-1,32)
                plane[row_start:row_stop]=pages
        candidate=torch.cat(planes)
        if state.device.type=='xla':
            from ..kernels.tt_lang_physical_state_merge import PhysicalStateMergePlan,build_physical_state_merge
            from .dense_projection import DenseDestinations
            if not hasattr(self,'_destinations'):
                self._destinations=DenseDestinations(state.device,namespace=139580)
                regions=tuple((plane*rows//32+region.page_offset,*region.physical_shape,*region.logical_shape)
                    for plane in range(3)for region in self.packed.regions if region.parameter_name is not None)
                if self.state_dtype==torch.float32:
                    from ..kernels.tt_lang_fp32_physical_state_merge import FP32PhysicalStateMergePlan,build_fp32_physical_state_merge
                    self._publication=build_fp32_physical_state_merge(FP32PhysicalStateMergePlan(rows*3,regions))
                else:self._publication=build_physical_state_merge(PhysicalStateMergePlan(rows*3,regions))
            candidate=self._publication(state,candidate,self._destinations.buffer('dynamic_adamw.physical_state',tuple(state.shape),dtype=self.state_dtype))
        return candidate,next_step
