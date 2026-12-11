"""Actual typed expression-root leases for original ordinal local replay.

Only explicitly represented current owners enter this protocol. Source tapes,
current root aliases, coefficient frame and completed checkpoint authority are
preserved. No generation refresh, RNG regeneration, dtype cast or opaque graph.
"""
from dataclasses import dataclass
import torch
from .dense_projection_expression import ProjectionExpressionOwner,ProjectionExpressionCheckpoint
from .dense_trainable_modules import TrainableModuleOwner,_ModuleReplay


def _key(value):
    if not isinstance(value,torch.Tensor)or value.requires_grad:
        raise ValueError('Typed projection leases require immutable actual tensor roots')
    return (value._version,tuple(value.shape),value.dtype,value.device,tuple(value.stride()))


def _same(left,right):
    if left is right:return True
    if _key(left)!=_key(right)or left.device.type!='xla':return False
    import torch_xla
    from .segmented_resident_engine import _is_single_device_data_root
    return (int(torch_xla._XLAC._xla_get_tensor_id(left))==int(torch_xla._XLAC._xla_get_tensor_id(right))
        and _is_single_device_data_root(torch_xla._XLAC._get_xla_tensors_text([left]))
        and _is_single_device_data_root(torch_xla._XLAC._get_xla_tensors_text([right])))


def represented_typed_projection(port):
    from .dense_joint_stochastic import JointTypedProjectionPort
    from .dense_lora_input_dropout import DenseLoRAInputDropoutProjection
    from .dense_dora_projection import DenseDoRAProjection
    from .dense_full_module_projection import DenseFullModuleProjection
    if type(port)is not JointTypedProjectionPort:return False
    owner=port.owner
    if type(owner)in(DenseLoRAInputDropoutProjection,DenseDoRAProjection):
        if port.complete_source_module:return False
        replay=owner.replay
        if type(replay)is not ProjectionExpressionOwner:return False
    elif type(owner)is DenseFullModuleProjection:
        if not port.complete_source_module:return False
        if type(owner.owner)is not TrainableModuleOwner:return False
        replay=owner.owner.replay
        if type(replay)is not _ModuleReplay:return False
    else:return False
    return (owner.projection is port.projection and owner.device==port.device==replay.device
        and callable(replay.boundary)and callable(port.boundary_tensors)
        and type(port.parameter_names)is tuple
        and port.parameter_names==tuple(dict.fromkeys(port.parameter_names)))


def _parts(port):
    if not represented_typed_projection(port):
        raise ValueError('Ordinal replay lacks an explicit actual typed projection lease protocol')
    owner=port.owner
    replay=owner.owner.replay if port.complete_source_module else owner.replay
    if port._failed or replay.expression is None:
        raise RuntimeError('Ordinal typed projection has failed/lost its source expression')
    # These original source replay owners complete their recorded output and
    # all saved roots in ProjectionExpressionOwner.forward. They do not write
    # the historical manual-DPS banks. Any future such bank needs its OWN
    # explicit completed-lifetime protocol rather than an exact-type waiver.
    from .projection_cache_leaf import NAMES
    if any(owner.destinations.cached_buffers((name,))for name in NAMES):
        raise RuntimeError('Typed expression owner acquired an unrepresented DPS cache lifetime')
    return owner,replay


def require_expanded_typed_projection(port):
    owner,replay=_parts(port);saved=port.pending;expression=replay.expression
    if (type(saved)is not ProjectionExpressionCheckpoint or saved.generation!=replay.generation
            or saved.expression_sha256!=expression.sha256 or replay.current is None
            or set(replay.current)!=(set(expression.root_names)-{'input','output_gradient',*expression.runtime_input_names})):
        raise RuntimeError('Ordinal typed projection lost its actual source saved generation')
    saved.require_unchanged_runtime_inputs()
    for name,value in replay.current.items():replay._check(name,value)
    if expression.runtime_input_names:
        if (expression.runtime_input_names!=('dropout_coefficient',)or owner.coefficient is None
                or owner.coefficient_frame is None):
            raise ValueError('Typed projection needs every original coefficient/frame source port')
        replay._check('dropout_coefficient',owner.coefficient)
        if owner.coefficient.requires_grad or not owner.coefficient.is_contiguous():
            raise ValueError('Ordinal projection coefficient is not an immutable typed input')
    elif owner.coefficient is not None or owner.coefficient_frame is not None:
        raise ValueError('Deterministic typed projection acquired an undeclared ordinal input')
    return owner,replay,saved


@dataclass(frozen=True)
class TypedProjectionInputLease:
    port:object
    owner:object
    replay:object
    expression:object
    expression_sha256:str
    generation:int
    parameter_names:tuple
    roots:tuple
    runtime:tuple
    coefficient_frame:object

    @classmethod
    def capture(cls,port,*,completed_boundary):
        if completed_boundary is not True:
            raise RuntimeError('Typed projection suspension requires the completed original layer boundary')
        owner,replay,_saved=require_expanded_typed_projection(port)
        current=tuple((name,value,_key(value))for name,value in replay.current.items())
        runtime=(()if not replay.expression.runtime_input_names else
            (('dropout_coefficient',owner.coefficient,_key(owner.coefficient)),))
        return cls(port,owner,replay,replay.expression,replay.expression.sha256,
            replay.generation,port.parameter_names,current,runtime,owner.coefficient_frame)

    @property
    def tensors(self):return tuple(value for _,value,_ in (*self.roots,*self.runtime))

    def require_current(self,port,*,expanded):
        owner,replay=_parts(port)
        if (port is not self.port or owner is not self.owner or replay is not self.replay
                or replay.expression is not self.expression or replay.expression.sha256!=self.expression_sha256
                or replay.generation!=self.generation or port.parameter_names!=self.parameter_names
                or replay.current is None or tuple(replay.current)!=tuple(name for name,_,_ in self.roots)
                or owner.coefficient_frame!=self.coefficient_frame
                or any(_key(value)!=key or not _same(replay.current[name],value)for name,value,key in self.roots)):
            raise RuntimeError('Ordinal typed replay lost source roots/parameters/expression/generation')
        for name,value,key in self.runtime:
            if name!='dropout_coefficient'or _key(value)!=key or not _same(owner.coefficient,value):
                raise RuntimeError('Ordinal typed replay changed its original coefficient/frame')
        if expanded:
            require_expanded_typed_projection(port)
        elif port.pending is not None:
            raise RuntimeError('Ordinal typed replay retained an unconsumed expanded checkpoint')

    def suspend(self,*,completed_boundary):
        if completed_boundary is not True:
            raise RuntimeError('Typed projection release requires the completed original layer boundary')
        self.require_current(self.port,expanded=True)
        self.port.pending=None  # Exact original typed setter; no storage donation/mutation.
        self.require_current(self.port,expanded=False)


def planned_typed_projection_lease(projection):
    """Cold source-structure counterpart of the actual exact-owner guard.

    This does not construct/upload kernels or qualify a source expression.
    Runtime still checks the REAL typed owner/expression/roots at capture.
    """
    if projection.trainable_source_module is not None:
        if projection.frozen_storage_policy is not None:
            raise NotImplementedError('OriginalTT source-storage module requires its actual compiled functional input lease protocol')
        return 'DenseFullModuleProjection/TrainableModuleOwner/_ModuleReplay'
    if projection.dora_magnitude is not None:
        return 'DenseDoRAProjection/ProjectionExpressionOwner'
    if projection.lora_dropout_source_module is not None:
        return 'DenseLoRAInputDropoutProjection/ProjectionExpressionOwner'
    raise ValueError('Typed projection plan has no actual selected expression/source owner')
