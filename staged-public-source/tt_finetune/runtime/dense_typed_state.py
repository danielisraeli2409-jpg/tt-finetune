"""Real matrix-parameter lanes in the shared dense packed-state format.

Packing owns storage only. It does not invent LoRA factors/rank, select an
execution backend, or grant model/numerical/physical qualification.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F

from .dense_packed_state import DensePackedAdapters,DenseGradientLayout,DenseVectorStateRegion
from .packed_state import PackedStateRegion,_stream_packed_tile_pages
from ..kernels.optimizer_gradient_arena_planner import GradientArenaSlice


@dataclass(frozen=True)
class TypedParameterOrder:
    parameter_order:tuple[str,...]


def pack_dense_parameters(values,*,parameter_order=None):
    """Original homogeneous vectors/matrices in the existing typed page ABI.

    A vector's 1xN logical view is only its physical transport representation;
    all logical state, gradients, clipping and export retain its original rank.
    This does not cast mixed parameters to fit a common optimizer arena.
    """
    order=tuple(values)if parameter_order is None else tuple(parameter_order)
    if not order or len(order)!=len(set(order))or set(order)!=set(values):
        raise ValueError('Typed state must enumerate every actual parameter exactly once')
    first=values[order[0]]
    if not isinstance(first,torch.Tensor)or first.dtype not in(torch.bfloat16,torch.float32)or first.device.type not in('cpu','meta'):
        raise ValueError('Typed state requires original CPU/meta BF16 or FP32 operands')
    matrices=[];regions=[];slices=[];cursor=0;vector_indices=[]
    for index,name in enumerate(order):
        value=values[name]
        if (not isinstance(name,str)or not name or not isinstance(value,torch.Tensor)
                or value.ndim not in(1,2)or min(value.shape)<1
                or value.dtype!=first.dtype or value.device!=first.device):
            raise ValueError('Typed parameter regions preserve every original rank, dtype and device')
        shape=tuple(value.shape);logical=(1,shape[0])if value.ndim==1 else shape
        physical=tuple((n+31)//32*32 for n in logical)
        pages=physical[0]*physical[1]//1024;role=f'parameter_{index}'
        region=PackedStateRegion(-1,role,name,logical,physical,cursor,pages)
        if value.ndim==1:
            region=DenseVectorStateRegion(**vars(region),parameter_shape=shape,
                                          semantic_role='module_parameter')
            vector_indices.append(index)
        regions.append(region);slices.append(GradientArenaSlice(role,cursor,pages,physical))
        matrix=value.detach().reshape(logical)
        matrices.append(matrix if physical==logical else F.pad(matrix,
            (0,physical[1]-logical[1],0,physical[0]-logical[0])))
        cursor+=pages
    if cursor%8:
        pages=8-cursor%8;physical=(pages*32,32)
        regions.append(PackedStateRegion(-1,'state_alignment',None,physical,physical,cursor,pages))
        slices.append(GradientArenaSlice('state_alignment',cursor,pages,physical))
        matrices.append(torch.zeros(physical,dtype=first.dtype,device=first.device));cursor+=pages
    result=DensePackedAdapters(TypedParameterOrder(order),_stream_packed_tile_pages(matrices),tuple(regions),
        DenseGradientLayout(tuple(slices),cursor,row_norm_indices=tuple(vector_indices)),
        abi_version='typed_matrix_parameters_v1')
    result.global_norm_scalar_order()
    return result


@dataclass(frozen=True)
class TypedParameterLanes:
    """Storage-only inventory for mixed source precision; no merged state cast."""
    parameter_order:tuple[str,...]
    lanes:tuple

    def logical_state(self):
        values={name:value for lane in self.lanes for name,value in lane.logical_state().items()}
        return {name:values[name]for name in self.parameter_order}


def pack_dense_parameter_lanes(values,*,parameter_order=None):
    """Keep each source dtype in a distinct arena and preserve global order.

    A mixed-lane shared clipping/optimizer/terminal owner still needs separate
    engine integration and TT qualification. Constructing lanes grants neither.
    """
    order=tuple(values)if parameter_order is None else tuple(parameter_order)
    if not order or len(order)!=len(set(order))or set(order)!=set(values):
        raise ValueError('Typed lanes require the exact source parameter order')
    groups={}
    devices={value.device for value in values.values()if isinstance(value,torch.Tensor)}
    if len(devices)!=1:
        raise ValueError('Typed parameter lanes require one actual CPU/meta source device')
    for name in order:
        value=values[name]
        if not isinstance(value,torch.Tensor):raise ValueError('Typed lane requires actual tensors')
        groups.setdefault((value.device,value.dtype),{})[name]=value
    return TypedParameterLanes(order,tuple(pack_dense_parameters(group,
        parameter_order=tuple(name for name in order if name in group))for group in groups.values()))


def pack_dense_matrix_parameters(values,*,parameter_order=None):
    order=tuple(values)if parameter_order is None else tuple(parameter_order)
    if not order or len(order)!=len(set(order))or set(order)!=set(values):
        raise ValueError('Typed state must enumerate every actual matrix parameter exactly once')
    first=values[order[0]]
    if not isinstance(first,torch.Tensor)or first.dtype not in(torch.bfloat16,torch.float32)or first.device.type not in('cpu','meta'):
        raise ValueError('Typed state requires original CPU/meta BF16 or FP32 operands')
    matrices=[];regions=[];slices=[];cursor=0
    for index,name in enumerate(order):
        value=values[name]
        if (not isinstance(name,str)or not name or not isinstance(value,torch.Tensor)
                or value.ndim!=2 or min(value.shape)<1 or value.dtype!=first.dtype or value.device!=first.device):
            raise ValueError('A matrix lane must preserve every original shape, dtype and device')
        logical=tuple(value.shape);physical=tuple((n+31)//32*32 for n in logical)
        pages=physical[0]*physical[1]//1024;role=f'parameter_{index}'
        regions.append(PackedStateRegion(-1,role,name,logical,physical,cursor,pages))
        slices.append(GradientArenaSlice(role,cursor,pages,physical))
        matrices.append(value.detach()if physical==logical else
            F.pad(value.detach(),(0,physical[1]-logical[1],0,physical[0]-logical[0])))
        cursor+=pages
    if cursor%8:
        pages=8-cursor%8;physical=(pages*32,32)
        regions.append(PackedStateRegion(-1,'state_alignment',None,physical,physical,cursor,pages))
        slices.append(GradientArenaSlice('state_alignment',cursor,pages,physical))
        matrices.append(torch.zeros(physical,dtype=first.dtype,device=first.device));cursor+=pages
    result=DensePackedAdapters(TypedParameterOrder(order),_stream_packed_tile_pages(matrices),tuple(regions),
        DenseGradientLayout(tuple(slices),cursor),abi_version='typed_matrix_parameters_v1')
    result.global_norm_scalar_order()
    return result


def typed_update_policy_bundle(cache_root,packed):
    """Seal the actual state ABI, without generating a BF16 AdamW descriptor."""
    from pathlib import Path
    import fcntl,hashlib,json,os,uuid
    from . import scheduled_packed_adamw,scheduled_adamw_math,source_typed_gradient_clip
    from ..kernels import tt_lang_fp32_physical_state_merge,tt_lang_physical_state_merge
    if packed.abi_version!='typed_matrix_parameters_v1'or packed.trainable_pages.dtype not in(torch.bfloat16,torch.float32):
        raise ValueError('Typed update policy requires its actual BF16/FP32 page ABI')
    document=dict(contract=('SOURCE_TYPED_FP32_PACKED_UPDATE_POLICY_V1'if packed.trainable_pages.dtype==torch.float32
        else 'SOURCE_TYPED_BF16_MODULE_PACKED_UPDATE_POLICY_V1'),
        state_dtype=str(packed.trainable_pages.dtype),
        parameter_shape=tuple(packed.trainable_pages.shape),regions=[vars(r)for r in packed.regions],
        norm_parameter_order=packed.norm_parameter_order,
        implementation={Path(module.__file__).name:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in(scheduled_packed_adamw,scheduled_adamw_math,source_typed_gradient_clip,
                           tt_lang_fp32_physical_state_merge if packed.trainable_pages.dtype==torch.float32 else tt_lang_physical_state_merge)})
    payload=json.dumps(document,sort_keys=True,indent=2)+'\n'
    key=hashlib.sha256(payload.encode()).hexdigest()
    directory=Path(cache_root)/'typed-update-policies'/key
    directory.mkdir(parents=True,exist_ok=True)
    with (directory.parent/(key+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=directory/'STATE_POLICY.json'
        if target.exists():
            if target.read_text()!=payload:raise ValueError('Cached typed update policy changed')
        else:
            temporary=directory/('.pending-'+uuid.uuid4().hex)
            try:
                with temporary.open('x')as stream:
                    stream.write(payload);stream.flush();os.fsync(stream.fileno())
                os.rename(temporary,target)
            finally:temporary.unlink(missing_ok=True)
    return directory
