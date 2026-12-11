"""Plural physical parameter authority for the SAME dense training engine.

There is deliberately no homogeneous ``trainable_pages`` or ``dtype`` view:
the original BF16 and FP32 lanes cannot be represented by a single arena.
Native terminal/resume/public planner integration remains independently gated.
"""
from dataclasses import dataclass

import torch

from .dense_typed_state import TypedParameterLanes,pack_dense_parameter_lanes


@dataclass(frozen=True)
class MixedDenseGradientLayout:
    lanes:tuple


@dataclass(frozen=True)
class MixedDensePackedParameters:
    canonical:object
    typed_lanes:TypedParameterLanes
    execution_shape:object
    source_norm_parameter_order:tuple
    source_identity:str
    abi_version:str='plural_typed_matrix_parameters_v1'

    def __post_init__(self):
        if (not isinstance(self.typed_lanes,TypedParameterLanes)or len(self.typed_lanes.lanes)<2
                or self.typed_lanes.parameter_order!=self.canonical.parameter_order
                or len(self.source_norm_parameter_order)!=len(set(self.source_norm_parameter_order))
                or set(self.source_norm_parameter_order)!=set(self.canonical.parameter_order)
                or len(self.source_identity)!=64 or any(c not in'0123456789abcdef'for c in self.source_identity)):
            raise ValueError('Mixed packed authority needs original source order, precision lanes, exact norm contract and source identity')

    @property
    def shape(self):return self.execution_shape

    @property
    def norm_parameter_order(self):return self.typed_lanes.parameter_order

    @property
    def gradient_plan(self):return MixedDenseGradientLayout(tuple(l.gradient_plan for l in self.typed_lanes.lanes))

    def global_norm_scalar_order(self):return self.source_norm_parameter_order

    def terminal_layout(self):
        from .dense_mixed_lane_update import MixedLaneTerminalLayout
        return MixedLaneTerminalLayout(self.typed_lanes,self.source_identity)

    def logical_planes(self,optimizer_states):return self.terminal_layout().logical_planes(optimizer_states)

    def validate_lanes(self,values,*,planes):
        if not isinstance(values,tuple)or len(values)!=len(self.typed_lanes.lanes):
            raise ValueError('Mixed authority needs every original physical lane together')
        devices=set()
        for packed,value in zip(self.typed_lanes.lanes,values,strict=True):
            if (not isinstance(value,torch.Tensor)or value.dtype!=packed.trainable_pages.dtype
                    or tuple(value.shape)!=(planes*packed.trainable_pages.shape[0],32)):
                raise ValueError('Mixed authority changed an original precision or physical lane shape')
            devices.add(value.device)
        if len(devices)!=1:raise ValueError('Mixed authority lanes must share their actual execution device')
        return next(iter(devices))

    def parameter_pages(self,optimizer_states):
        self.validate_lanes(optimizer_states,planes=3)
        return tuple(value[:packed.trainable_pages.shape[0]]for packed,value in zip(self.typed_lanes.lanes,optimizer_states,strict=True))

    def logical_state(self,arenas=None):
        if arenas is None:arenas=tuple(l.trainable_pages for l in self.typed_lanes.lanes)
        self.validate_lanes(arenas,planes=1)
        result={name:value for lane,arena in zip(self.typed_lanes.lanes,arenas,strict=True)
            for name,value in lane.logical_state(arena).items()}
        return {name:result[name]for name in self.norm_parameter_order}

    def logical_gradients(self,arenas):
        self.validate_lanes(arenas,planes=1)
        result={name:value for lane,arena in zip(self.typed_lanes.lanes,arenas,strict=True)
            for name,value in lane.logical_gradients(arena).items()}
        return {name:result[name]for name in self.norm_parameter_order}

    def pack_logical_gradients(self,values):
        if set(values)!=set(self.norm_parameter_order):raise ValueError('Mixed gradients omit an actual source root')
        return tuple(lane.pack_logical_gradients({name:values[name]for name in lane.norm_parameter_order})
            for lane in self.typed_lanes.lanes)


def pack_dense_module_lanes(canonical,*,execution_shape,source_norm_parameter_order,source_identity):
    from .dense_trainable_bridge import DenseModuleCanonicalState
    if not isinstance(canonical,DenseModuleCanonicalState):raise ValueError('Mixed module state needs its actual source roster')
    lanes=pack_dense_parameter_lanes(canonical.logical_state(),parameter_order=canonical.parameter_order)
    return MixedDensePackedParameters(canonical,lanes,execution_shape,tuple(source_norm_parameter_order),source_identity)


def tensor_tree_boundary(values,boundary):
    """Rebind a structural tuple of real tensors without a lossy merged arena."""
    flat=[]
    def record(value):
        if isinstance(value,torch.Tensor):flat.append(value);return ('tensor',len(flat)-1)
        if isinstance(value,tuple):return ('tuple',tuple(record(item)for item in value))
        raise ValueError('Typed numerical boundary contains a non-tensor/non-tuple value')
    tree=record(values);changed=tuple(boundary(tuple(flat)))
    if len(changed)!=len(flat)or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
            for a,b in zip(flat,changed,strict=True)):
        raise ValueError('Typed numerical boundary changed original physical lane metadata')
    def rebuild(node):return changed[node[1]]if node[0]=='tensor'else tuple(rebuild(child)for child in node[1])
    return rebuild(tree)


def mixed_update_policy_bundle(cache_root,packed):
    """Pin each real typed policy plus shared source norm/order identity."""
    from pathlib import Path
    import hashlib,json,os,uuid,fcntl
    from .dense_typed_state import typed_update_policy_bundle
    from . import dense_mixed_lane_update,dense_source_clip_order
    if not isinstance(packed,MixedDensePackedParameters):raise ValueError('Mixed policy requires actual plural authority')
    documents=[]
    for index,lane in enumerate(packed.typed_lanes.lanes):
        path=typed_update_policy_bundle(cache_root,lane)/'STATE_POLICY.json'
        documents.append(dict(lane=index,policy=json.loads(path.read_text()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    document=dict(contract='SOURCE_TYPED_PLURAL_PACKED_UPDATE_POLICY_V1',
        terminal_layout=packed.terminal_layout().document(),source_norm_parameter_order=packed.source_norm_parameter_order,
        lanes=documents,implementation={Path(module.__file__).name:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in(dense_mixed_lane_update,dense_source_clip_order)},
        numerical_accepted=False,physical_accepted=False)
    payload=json.dumps(document,sort_keys=True,indent=2)+'\n';key=hashlib.sha256(payload.encode()).hexdigest()
    directory=Path(cache_root)/'typed-update-policies'/key;directory.mkdir(parents=True,exist_ok=True)
    with(directory.parent/(key+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);target=directory/'STATE_POLICY.json'
        if target.exists():
            if target.read_text()!=payload:raise ValueError('Mixed policy cache identity changed')
        else:
            temporary=directory/('.pending-'+uuid.uuid4().hex)
            try:
                with temporary.open('x')as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
                os.rename(temporary,target)
                fd=os.open(directory,os.O_DIRECTORY|os.O_RDONLY)
                try:os.fsync(fd)
                finally:os.close(fd)
            finally:temporary.unlink(missing_ok=True)
    return directory
