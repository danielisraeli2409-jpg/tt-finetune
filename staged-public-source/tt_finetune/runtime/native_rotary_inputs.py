"""The actual frozen rotary module with dynamic, typed position inputs.

Default canonical table producers are unchanged. This separate input contract
executes the observed producer on TT; no CPU trig values or decoder activations
are substituted. Mutable frequency-state programs require their own owner.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import json

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _words(value):
    return value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _buffers(module):
    return {name:(tuple(value.shape),value.dtype,_words(value))
            for name,value in module.named_buffers()}


def _python_metadata(module):
    def simple(value):
        if value is None or type(value)in(bool,int,float,str):return value
        if isinstance(value,(tuple,list)):
            return [simple(item)for item in value]
        if isinstance(value,dict)and all(type(key)is str for key in value):
            return {key:simple(item)for key,item in sorted(value.items())}
        if hasattr(value,'to_dict')and callable(value.to_dict):return simple(value.to_dict())
        return {'type':type(value).__module__+'.'+type(value).__qualname__}
    return json.dumps({name:{key:simple(value)for key,value in vars(child).items()
        if not key.startswith('_')}
        for name,child in module.named_modules()},sort_keys=True)


class _FrozenInputProbe(TorchDispatchMode):
    def __init__(self):
        super().__init__();self.operators=[]

    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        name=str(op)
        if op._schema.is_mutable:
            raise ValueError('Rotary producer mutation needs an explicit source state-transition owner')
        if ('_local_scalar_dense'in name or 'is_nonzero'in name
                or any(token in name for token in ('rand','normal','bernoulli','dropout'))):
            raise ValueError('Rotary input needs a device-owned frequency/RNG transition for '+name)
        def signature(value):
            if isinstance(value,torch.Tensor):return ('tensor',tuple(value.shape),str(value.dtype))
            if isinstance(value,(list,tuple)):return tuple(signature(item)for item in value)
            if isinstance(value,dict):return tuple((key,signature(item))for key,item in sorted(value.items()))
            return repr(value)
        result=op(*args,**(kwargs or {}));self.operators.append((name,signature(args),signature(kwargs or {})))
        return result


@dataclass(frozen=True)
class DynamicRotaryPlan:
    module:object
    batch_size:int
    sequence_length:int
    hidden_features:int
    rotary_dimension:int
    output_dtype:torch.dtype
    producer_sha256:str
    buffer_identity:dict
    observed_operators:tuple

    @classmethod
    def observe(cls,module,*,positions,hidden_features,rotary_dimension,output_dtype):
        if (not isinstance(module,torch.nn.Module) or any(True for _ in module.parameters())
                or any(value.device.type!='cpu'for value in module.buffers())
                or positions.device.type!='cpu' or positions.dtype!=torch.int64 or positions.ndim!=2
                or min(positions.shape)<1 or type(hidden_features)is not int or hidden_features<1
                or type(rotary_dimension)is not int or rotary_dimension<1
                or output_dtype not in(torch.bfloat16,torch.float32)):
            raise ValueError('Dynamic rotary requires the actual frozen producer and typed input geometry')
        # Probe a private module; original config/buffers/hooks remain intact.
        source=deepcopy(module);before=_buffers(source);metadata=_python_metadata(source)
        rng=torch.random.get_rng_state().clone();original_positions=_words(positions)
        hidden=torch.zeros((*positions.shape,hidden_features),dtype=torch.bfloat16)
        probes=(positions.clone(),positions.flip(-1).clone());traces=[]
        try:
            for ids in probes:
                saved_ids=_words(ids);saved_hidden=_words(hidden)
                with torch.no_grad(),_FrozenInputProbe()as probe:outputs=source(hidden,ids)
                if (not isinstance(outputs,tuple)or len(outputs)!=2 or any(
                        value.shape!=(*positions.shape,rotary_dimension)or value.dtype!=output_dtype
                        or value.device.type!='cpu' for value in outputs)):
                    raise ValueError('Actual dynamic rotary producer changed its typed output contract')
                if _words(ids)!=saved_ids or _words(hidden)!=saved_hidden:
                    raise ValueError('Frozen rotary producer changed its input bytes')
                if _buffers(source)!=before or _python_metadata(source)!=metadata:
                    raise ValueError('Dynamic rotary mutation needs an explicit state-transition owner')
                traces.append(tuple(probe.operators))
        finally:
            if _words(positions)!=original_positions:
                raise ValueError('Frozen rotary observation mutated the actual position inputs')
            if not torch.equal(rng,torch.random.get_rng_state()):
                torch.random.set_rng_state(rng)
                raise ValueError('Frozen rotary producer consumed training RNG')
        if traces[0]!=traces[1]:
            raise ValueError('Dynamic rotary input changed its observed operator graph')
        function=inspect.unwrap(getattr(module.forward,'__func__',module.forward))
        code=(type(module).__module__+'.'+type(module).__qualname__+'\n'+
              inspect.getsource(type(module))+'\n'+inspect.getsource(function)).encode()
        return cls(deepcopy(module),int(positions.shape[0]),int(positions.shape[1]),hidden_features,
            rotary_dimension,output_dtype,hashlib.sha256(code).hexdigest(),before,traces[0])

    def to(self,device):
        device=torch.device(device)
        if device.type!='xla':
            raise ValueError('Dynamic Native rotary executes on TT; CPU observation is diagnostic only')
        if _buffers(self.module)!=self.buffer_identity:
            raise ValueError('Observed frozen rotary buffers changed before device preparation')
        return DynamicRotaryInputs(self,deepcopy(self.module).to(device),device)

    def provenance(self):
        return dict(contract='ACTUAL_FROZEN_TT_MODULE_DYNAMIC_POSITION_INPUT_V1',
            producer_sha256=self.producer_sha256,batch_size=self.batch_size,
            sequence_length=self.sequence_length,hidden_features=self.hidden_features,
            rotary_dimension=self.rotary_dimension,output_dtype=str(self.output_dtype),
            actual_frozen_buffers={name:dict(shape=list(shape),dtype=str(dtype),
                sha256=hashlib.sha256(raw).hexdigest())for name,(shape,dtype,raw)in self.buffer_identity.items()},
            runtime_position_port=True,CPU_trig_selected=False,
            historical_canonical_constant_contract_unchanged=True,
            independent_numerical_or_physical_acceptance=False)


@dataclass
class DynamicRotaryInputs:
    plan:DynamicRotaryPlan
    producer:object
    device:torch.device

    @torch.no_grad()
    def __call__(self,hidden,positions):
        p=self.plan
        if (hidden.device!=self.device or hidden.dtype!=torch.bfloat16
                or tuple(hidden.shape)!=(p.batch_size,p.sequence_length,p.hidden_features)
                or positions.device!=self.device or positions.dtype!=torch.int64
                or tuple(positions.shape)!=(p.batch_size,p.sequence_length)):
            raise ValueError('Dynamic rotary operands differ from the observed actual B/S/dtype')
        values=self.producer(hidden,positions)
        if (not isinstance(values,tuple)or len(values)!=2 or any(
                value.device!=self.device or value.dtype!=p.output_dtype
                or tuple(value.shape)!=(p.batch_size,p.sequence_length,p.rotary_dimension)for value in values)):
            raise ValueError('Dynamic TT rotary output differs from its selected source contract')
        return values


@dataclass
class PreparedRotaryGeometries:
    owners:dict

    def for_geometry(self,batch,sequence):
        try:return self.owners[(batch,sequence)]
        except KeyError as error:
            raise ValueError('Dynamic rotary geometry was not prepared before device launch')from error

    def provenance(self):
        return dict(contract='PREPLANNED_ACTUAL_FROZEN_ROTARY_GEOMETRIES_V1',
            geometries=[owner.plan.provenance()for owner in self.owners.values()],
            CPU_trig_selected=False,frequency_mutation_accepted=False)


def install_dynamic_rotary(executor,model,*,decoder_path,positions,position_frames=None):
    """Prepare every literal geometry's frozen TT producer before training."""
    from .execution_runtime import _rotary_owner
    architecture=executor.plan.architecture
    if not architecture.rope.uses_rope:
        raise ValueError('Dynamic rotary needs the selected architecture positional producer')
    producer=_rotary_owner(model,decoder_path)
    frames=[positions]if position_frames is None else position_frames
    owners={}
    for actual in frames:
        key=tuple(actual.shape)
        if key in owners:continue
        plan=DynamicRotaryPlan.observe(producer,positions=actual,
            hidden_features=architecture.hidden_size,rotary_dimension=architecture.rope.rotary_dimension,
            output_dtype=torch.bfloat16)
        owners[key]=plan.to(executor.engine.device)
    initial=owners.get(tuple(positions.shape))
    if initial is None:raise ValueError('Initial rotary geometry is absent from the prepared set')
    owner=initial if len(owners)==1 else PreparedRotaryGeometries(owners)
    executor.engine.native_dynamic_rotary_inputs=owner
    executor.engine.native_dynamic_rotary_contract=(initial.plan.provenance()
        if len(owners)==1 else owner.provenance())
    return owner


def bind_dynamic_rotary(executor,initial_hidden,prepared):
    """Capture device generation and bind all actual consumers before forward."""
    owner=getattr(getattr(executor,'engine',None),'native_dynamic_rotary_inputs',None)
    if owner is None:return
    if 'position_ids'not in prepared:
        raise ValueError('Dynamic rotary needs the actual already-transferred position port')
    engine=executor.engine
    if isinstance(owner,PreparedRotaryGeometries):
        owner=owner.for_geometry(*tuple(prepared['position_ids'].shape))
    p=owner.plan
    if getattr(engine,'_pending_shape',None)is not None or getattr(engine,'_pending_gradients',None)is not None:
        raise RuntimeError('Dynamic rotary input cannot replace a live training generation')
    from .segmented_resident_engine import _device_data_leaves
    cosine,sine=_device_data_leaves(owner(initial_hidden.reshape(p.batch_size,p.sequence_length,p.hidden_features),
        prepared['position_ids']),allow_materialized_aliases=True)
    engines=getattr(engine,'segment_engines',(engine,));consumed=0
    for selected in engines:
        for layer in selected.chain.layers:
            if getattr(layer,'pending',None)is not None or getattr(layer,'_backward_state',None)is not None:
                raise RuntimeError('Dynamic rotary replacement overlaps a decoder checkpoint')
            direct=getattr(layer,'bind_dynamic_tables',None)
            if direct is not None:
                direct(cosine,sine);consumed+=getattr(layer,'position_mode',None)!='none';continue
            targets=[]
            partial=getattr(layer,'partial_rope',None)
            if partial is not None:targets.append(partial)
            attention=getattr(layer,'logical_head_attention',None)
            for role in('query_position','key_position'):
                target=getattr(attention,role,None)
                if target is not None:targets.append(target)
            for target in {id(value):value for value in targets}.values():
                bind=getattr(target,'bind_dynamic_tables',None)
                if bind is None:raise ValueError('Selected positional owner needs its typed dynamic input consumer')
                bind(cosine,sine);consumed+=1
            if getattr(layer,'cosine',None)is not None:
                if layer.cosine.dtype!=cosine.dtype:
                    raise ValueError('Dynamic shared rotary cannot substitute a different position precision')
                layer.cosine,layer.sine=cosine,sine;consumed+=1
    if not consumed:raise ValueError('Dynamic rotary program has no actual position consumers')
