"""Source-typed composition of existing clip/AdamW owners and plural state.

Experimental extension, SEPARATE from the accepted one-arena Native terminal
ABI. It never packs BF16/FP32 roots into one lossy dtype. Native compilation,
physical allocator evidence, plural terminal writer and resume integration
still require qualification before public selection.
"""
from dataclasses import dataclass
import hashlib
import json
import math

import torch

from .dense_typed_state import TypedParameterLanes
from .scheduled_packed_adamw import ScheduledPackedAdamW


def _validate_planes(lanes,values,*,planes):
    if len(values)!=len(lanes.lanes):
        raise ValueError('Every original precision lane needs its own complete physical arena')
    devices=set()
    for lane,value in zip(lanes.lanes,values,strict=True):
        rows=lane.trainable_pages.shape[0]
        if (not isinstance(value,torch.Tensor)or tuple(value.shape)!=(planes*rows,32)
                or value.dtype!=lane.trainable_pages.dtype):
            raise ValueError('Physical lane shape or original parameter precision changed')
        devices.add(value.device)
    if len(devices)!=1:
        raise ValueError('Shared source reductions require one actual execution device')


class MixedSourceTypedGradientClip:
    """One source-ordered norm across independent original-precision arenas."""
    contract='SOURCE_ORDERED_MIXED_PRECISION_LOGICAL_CLIP_V1'

    def __init__(self,lanes,maximum,*,source_norm_parameter_order):
        if not isinstance(lanes,TypedParameterLanes)or len(lanes.lanes)<2:
            raise ValueError('Mixed clipping requires its actual distinct precision lanes')
        if maximum is not None and(type(maximum)not in(int,float)or not math.isfinite(maximum)or maximum<=0):
            raise ValueError('Maximum must be positive finite or explicit disabled None')
        order=tuple(source_norm_parameter_order)
        if len(order)!=len(set(order))or set(order)!=set(lanes.parameter_order):
            raise ValueError('Mixed norm needs the complete independently observed source norm order')
        self.lanes,self.maximum,self.source_norm_parameter_order=lanes,maximum,order
        self._publishers={}

    def provenance(self):
        return dict(contract=self.contract,source_parameter_order=self.lanes.parameter_order,
            source_norm_parameter_order=self.source_norm_parameter_order,
            original_dtypes=[str(lane.trainable_pages.dtype)for lane in self.lanes.lanes],
            scalar_norm_stack_uses_original_pytorch_type_promotion=True,
            separate_physical_arenas=True,maximum=self.maximum,
            Native_terminal_ABI='REQUIRES_PLURAL_TYPED_ARENAS_V1',
            numerical_accepted=False,physical_accepted=False)

    def _publish(self,index,packed,original,changed,logical):
        if original.device.type in('cpu','meta'):
            mask=packed.pack_logical_gradients({name:torch.ones_like(value)for name,value in logical.items()}).bool()
            return torch.where(mask,changed,original)
        if original.device.type!='xla':
            raise ValueError('Mixed lane publication requires its represented CPU/meta or XLA device')
        if index not in self._publishers:
            from .dense_projection import DenseDestinations
            if original.dtype==torch.float32:
                from ..kernels.tt_lang_fp32_physical_state_merge import (
                    FP32PhysicalStateMergePlan as Plan,build_fp32_physical_state_merge as build)
            else:
                from ..kernels.tt_lang_physical_state_merge import (
                    PhysicalStateMergePlan as Plan,build_physical_state_merge as build)
            regions=tuple((r.page_offset,*r.physical_shape,*r.logical_shape)
                for r in packed.regions if r.parameter_name is not None)
            self._publishers[index]=(build(Plan(original.shape[0],regions)),
                DenseDestinations(original.device,namespace=145000+index))
        publisher,destinations=self._publishers[index]
        return publisher(original,changed,destinations.buffer('mixed_source.clip',tuple(original.shape),dtype=original.dtype))

    def __call__(self,gradient_lanes):
        _validate_planes(self.lanes,gradient_lanes,planes=1)
        if self.maximum is None:return gradient_lanes,None,None
        logical_lanes=[lane.logical_gradients(raw)for lane,raw in zip(self.lanes.lanes,gradient_lanes,strict=True)]
        logical={name:value for values in logical_lanes for name,value in values.items()}
        norms=[torch.linalg.vector_norm(logical[name].contiguous(),2.)for name in self.source_norm_parameter_order]
        total=torch.linalg.vector_norm(torch.stack(norms),2.)
        coefficient=torch.clamp(self.maximum/(total+1e-6),max=1.)
        changed=[]
        for index,(packed,raw,values)in enumerate(zip(self.lanes.lanes,gradient_lanes,logical_lanes,strict=True)):
            scaled=packed.pack_logical_gradients({name:value*coefficient.to(raw.device)for name,value in values.items()})
            changed.append(self._publish(index,packed,raw,scaled,values))
        return tuple(changed),total,coefficient


@dataclass(frozen=True)
class MixedLaneTerminalLayout:
    """Plural physical p/m/v planes with a non-lossy checkpoint/export view."""
    lanes:TypedParameterLanes
    source_identity:str

    def __post_init__(self):
        if (not isinstance(self.lanes,TypedParameterLanes)or len(self.lanes.lanes)<2
                or not isinstance(self.source_identity,str)or len(self.source_identity)!=64
                or any(c not in '0123456789abcdef'for c in self.source_identity)):
            raise ValueError('Plural terminal layout requires exact source identity and real typed lanes')

    @classmethod
    def from_document(cls,document):
        from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
        return SerializedMixedLaneTerminalLayout(document)

    def document(self):
        rows=[]
        for index,lane in enumerate(self.lanes.lanes):
            count=lane.trainable_pages.shape[0]
            rows.append(dict(lane=index,tensor_key=f'optimizer_state.lane_{index}',
                dtype=str(lane.trainable_pages.dtype),shape=[3*count,32],
                plane_order=['parameter','first_moment','second_moment'],
                parameter_names=list(lane.norm_parameter_order),
                regions=[vars(region)for region in lane.regions],
                gradient_layout_sha256=lane.gradient_plan.sha256))
        result=dict(schema='plural_typed_optimizer_arenas_v1',source_identity=self.source_identity,
            source_global_parameter_order=list(self.lanes.parameter_order),lanes=rows,
            one_homogeneous_terminal_ABI_compatible=False,
            Native_writer_reader_resume_qualified=False)
        # The same manifest crosses Python, JSON, C++ and checkpoint files.
        # Normalize structural tuples without touching tensor words or dtypes.
        result=json.loads(json.dumps(result))
        result['sha256']=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
        return result

    def tensor_payload(self,states):
        """Retain complete physical padding; never read/cast tensors on HOST."""
        _validate_planes(self.lanes,states,planes=3)
        return {f'optimizer_state.lane_{index}':value for index,value in enumerate(states)}

    def restore_payload(self,payload,*,saved_manifest):
        if saved_manifest!=self.document():
            raise ValueError('Plural terminal/resume source, dtype, order or physical layout identity changed')
        keys=tuple(f'optimizer_state.lane_{index}'for index in range(len(self.lanes.lanes)))
        if set(payload)!=set(keys):
            raise ValueError('Plural terminal payload omits or adds a physical state lane')
        values=tuple(payload[key]for key in keys)
        _validate_planes(self.lanes,values,planes=3)
        return values

    def logical_planes(self,states):
        _validate_planes(self.lanes,states,planes=3)
        result=[]
        for plane in range(3):
            logical={}
            for lane,state in zip(self.lanes.lanes,states,strict=True):
                rows=lane.trainable_pages.shape[0]
                logical.update(lane.logical_state(state[plane*rows:(plane+1)*rows]))
            result.append({name:logical[name]for name in self.lanes.parameter_order})
        return tuple(result)


class MixedTypedUpdateComposition:
    """Compose existing parameter updates; commit only the complete tuple.

    This is an optimizer-owner composition, NOT another training engine. The
    enclosing engine owns epochs, input/RNG, completed gradient authority and
    checkpoint boundaries. Shared step/LR inputs remain source FP32 tensors.
    """
    def __init__(self,lanes,*,maximum,source_norm_parameter_order,multipliers,
                 beta1,beta2,epsilon,weight_decay,source_identity):
        self.lanes=lanes
        if set(multipliers)!=set(lanes.parameter_order):
            raise ValueError('Mixed optimizer requires every original source parameter group')
        self.clip=MixedSourceTypedGradientClip(lanes,maximum,
            source_norm_parameter_order=source_norm_parameter_order)
        self.owners=tuple(ScheduledPackedAdamW(lane,
            multipliers={name:multipliers[name]for name in lane.norm_parameter_order},
            beta1=beta1,beta2=beta2,epsilon=epsilon,weight_decay=weight_decay)for lane in lanes.lanes)
        self.terminal=MixedLaneTerminalLayout(lanes,source_identity)

    def initial_states(self,device):
        return tuple(torch.cat((lane.trainable_pages,torch.zeros_like(lane.trainable_pages),
            torch.zeros_like(lane.trainable_pages))).to(device)for lane in self.lanes.lanes)

    def __call__(self,states,gradient_lanes,scalars):
        from .scheduled_packed_adamw import ScheduledAdamWInputs
        _validate_planes(self.lanes,states,planes=3)
        if not isinstance(scalars,ScheduledAdamWInputs):
            raise ValueError('Mixed update needs its shared original FP32 step/LR inputs')
        clipped,total,coefficient=self.clip(gradient_lanes)
        results=[];next_step=None
        for owner,state,gradient in zip(self.owners,states,clipped,strict=True):
            candidate,local_step=owner(state,gradient,scalars.previous_step,scalars.learning_rate)
            results.append(candidate)
            if next_step is None:next_step=local_step
        # No mutation or partial commit occurs if ANY lane construction fails.
        return tuple(results),next_step,clipped,total,coefficient
