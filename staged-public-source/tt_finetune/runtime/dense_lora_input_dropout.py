"""Source-ordinal LoRA coefficient inputs in the existing dense execution chain.

Experimental wiring only. This composes the existing typed projection replay,
original FP32 input generator and shape-owned stager; it is not another backend,
new RNG, altered optimizer, or independent numerical/physical qualification.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import math
import torch

from .packed_state import _active_adapter
from .training_dropout import ExplicitMaskDropout
from .dense_input_edges import _isolated_modules
from .dense_projection_expression import ProjectionExpressionOwner,observe_lora_input_dropout_projection


def install_source_lora_dropout(model,*,batch_size,sequence_length):
    """Make the existing original-source coefficient spelling explicit.

    Only the opt-in caller invokes this before canonical collection. Actual
    LoRA projection geometry owns each buffer; no frozen model is copied or
    evaluated and no dropout is disabled. Other stochastic modules stay intact.
    """
    if any(type(n)is not int or n<1 for n in(batch_size,sequence_length)):
        raise ValueError('LoRA dropout needs its actual physical caller geometry')
    sites=[]
    for path,module in tuple(model.named_modules()):
        if not hasattr(module,'lora_A'):continue
        adapter=_active_adapter(module);dropout=module.lora_dropout[adapter]
        if isinstance(dropout,torch.nn.Identity)or(type(dropout)is torch.nn.Dropout and dropout.p==0):continue
        if (getattr(module,'merged',False)
                or getattr(module,'disable_adapters',False)):
            raise ValueError('LoRA dropout candidate needs its actual active unmerged source adapter')
        shape=(batch_size,sequence_length,module.in_features)
        if type(dropout)is torch.nn.Dropout:
            if dropout.inplace:raise ValueError('In-place LoRA dropout needs a separate source mutation contract')
            replacement=ExplicitMaskDropout(dropout.p,shape);replacement.train(dropout.training)
            module.lora_dropout[adapter]=replacement;dropout=replacement
        elif type(dropout)is not ExplicitMaskDropout:
            raise ValueError('LoRA dropout needs the original explicit FP32 coefficient protocol')
        sites.append((path+'.lora_dropout.'+adapter,dropout))
    return tuple(sites)


def projection_source_for_geometry(module,shape):
    """A shape-only view of the SAME pure FP32 coefficient consumer grammar."""
    adapter=_active_adapter(module);original=module.lora_dropout[adapter]
    if type(original)is not ExplicitMaskDropout or original.mask.dtype!=torch.float32:
        raise ValueError('LoRA projection lacks its actual original coefficient consumer')
    if tuple(original.shape)==tuple(shape):return module
    view=_isolated_modules(module)
    with torch.device('meta'):
        replacement=ExplicitMaskDropout(original.p,tuple(shape))
    replacement.train(original.training)
    view.lora_dropout[adapter]=replacement
    return view


def select_compiled_tt_lora_dropout_contract(expression,*,adapter_dtype,source_storage_layout):
    """One numerical selector shared by actual XLA replay and its memory plan.

    This does not create an owner, allocate tensors, execute arithmetic, draw
    RNG or promote qualification. Actual roots/caller and existing private
    admission remain authoritative.
    """
    if adapter_dtype==torch.float32:
        from .dense_projection_expression import compiled_tt_fp32_linear_weight_adjoint
        expression=compiled_tt_fp32_linear_weight_adjoint(expression)
    from .dense_compiled_addmm_opmath import compiled_tt_frozen_addmm_opmath
    return compiled_tt_frozen_addmm_opmath(expression,source_storage_layout=source_storage_layout)


class DenseLoRAInputDropoutProjection:
    typed_projection_checkpoint=True

    def __init__(self,projection,*,tokens,device,destinations,caller_shape=None,shared_frozen_from=None,
                 reference_base_width=None,reference_rank_width=None,input_dtype=torch.bfloat16):
        self.projection=projection;self.device=torch.device(device);self.destinations=destinations
        self.tokens=tokens;self.outputs,self.inputs=projection.weight_out_in.shape
        self.logical_rank=projection.logical_rank
        from .physical_geometry import RankGeometry
        self.physical_rank=RankGeometry(self.logical_rank).physical_rank
        self.caller_shape=(1,tokens,self.inputs)if caller_shape is None else tuple(caller_shape)
        if (projection.lora_dropout_source_module is None or projection.dora_magnitude is not None
                or self.device!=destinations.device or self.device.type not in('cpu','xla')
                or len(self.caller_shape)not in(2,3)or self.caller_shape[-1]!=self.inputs
                or math.prod(self.caller_shape[:-1])!=tokens):
            raise ValueError('LoRA input-dropout owner requires its actual typed source/caller/geometry')
        module=projection_source_for_geometry(projection.lora_dropout_source_module,self.caller_shape)
        self.expression=observe_lora_input_dropout_projection(module,input_shape=self.caller_shape,input_dtype=input_dtype)
        if self.device.type=='xla':
            self.expression=select_compiled_tt_lora_dropout_contract(self.expression,
                adapter_dtype=projection.lora_a.dtype,source_storage_layout=projection.source_storage_layout)
        if shared_frozen_from is None:
            from .segmented_resident_engine import stream_initialized_input

            self.weight=stream_initialized_input('dense.lora_input_dropout.weight',projection.weight_out_in,self.device)
            self.bias=(None if projection.bias is None else
                       stream_initialized_input('dense.lora_input_dropout.bias',projection.bias,self.device))
        else:
            if (not isinstance(shared_frozen_from,DenseLoRAInputDropoutProjection)
                    or shared_frozen_from.projection is not projection or shared_frozen_from.device!=self.device):
                raise ValueError('Shared LoRA dropout frozen operands need the same source owner')
            self.weight,self.bias=shared_frozen_from.weight,shared_frozen_from.bias
        boundary=lambda values:values
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            boundary=lambda values:_device_data_leaves(tuple(values),allow_materialized_aliases=True)
        self.replay=ProjectionExpressionOwner(self.expression,device=self.device,boundary=boundary)
        self.a=self.b=None;self.coefficient=None;self.coefficient_frame=None
        self.reference_base_width=self.outputs if reference_base_width is None else reference_base_width
        self.reference_rank_width=self.logical_rank if reference_rank_width is None else reference_rank_width
        self.reference_forward_input_group=self.reference_input_gradient_columns=None
        self.adjoint_device_leaves=False;self.adjoint_device_leaf_calls=0

    @property
    def generation(self):return self.replay.generation
    @property
    def pending(self):return self.replay.pending
    @pending.setter
    def pending(self,value):
        if value is not None:raise ValueError('LoRA dropout uses typed saved coefficient generations')
        self.replay.pending=None

    def bind_coefficient(self,value,frame):
        from .dense_promoted_dropout import OrdinalFP32DropoutFrame
        if (self.pending is not None or not isinstance(frame,OrdinalFP32DropoutFrame)
                or tuple(value.shape)!=self.caller_shape or value.dtype!=torch.float32
                or value.device!=self.device or value.requires_grad):
            raise ValueError('LoRA dropout needs the actual idle source coefficient frame')
        self.coefficient=value;self.coefficient_frame=frame

    def refresh(self,logical):
        p=self.projection
        values=dict(weight=self.weight.T if p.source_storage_layout=='in_out'else self.weight,
                    a=logical[p.a_parameter_name],b=logical[p.b_parameter_name])
        if self.bias is not None:
            values['bias']=logical[p.trainable_bias_parameter_name]if p.trainable_bias_parameter_name else self.bias
        self.replay.refresh(values);self.a,self.b=values['a'],values['b']
        if self.bias is not None:self.bias=values['bias']

    def _initial(self):
        if self.generation or self.pending is not None:raise RuntimeError('LoRA dropout grouping needs an initial idle owner')
    def bind_forward_input_group(self,base_columns,rank_columns):
        self._initial()
        if self.reference_forward_input_group is not None or base_columns<self.outputs or rank_columns<self.logical_rank:
            raise ValueError('LoRA dropout grouping differs from actual projection widths')
        self.reference_forward_input_group=(base_columns,rank_columns)
    def bind_input_gradient_group(self,columns):
        self._initial()
        if self.reference_input_gradient_columns is not None or columns<self.inputs:raise ValueError('LoRA dropout input-adjoint width differs')
        self.reference_input_gradient_columns=columns
    def bind_adjoint_device_leaves(self):
        self._initial()
        if self.device.type!='xla'or self.adjoint_device_leaves:raise RuntimeError('LoRA dropout adjoints require an initial XLA owner')
        self.adjoint_device_leaves=True

    def forward(self,source,*,save_backward=True):
        if tuple(source.shape)!=(self.tokens,self.inputs)or self.coefficient is None:
            raise ValueError('LoRA dropout forward needs its actual coefficient and physical caller')
        return self.replay.forward(source.reshape(self.caller_shape),save_backward=save_backward,
            runtime_inputs=dict(dropout_coefficient=self.coefficient)).reshape(self.tokens,self.outputs)

    def backward(self,gradient,*,accumulated=None,adapter_gradient_first=None):
        if tuple(gradient.shape)!=(self.tokens,self.outputs):raise ValueError('LoRA dropout adjoint caller differs')
        if adapter_gradient_first is not None and type(adapter_gradient_first)is not bool:
            raise ValueError('LoRA dropout arrival order must be explicit')
        values=self.replay.backward(gradient.reshape((*self.caller_shape[:-1],self.outputs)),
            accumulated=None if accumulated is None else accumulated.reshape(self.caller_shape),
            reverse_input_arrivals=accumulated is not None and adapter_gradient_first is False)
        p=self.projection;named={p.a_parameter_name:values['a'],p.b_parameter_name:values['b']}
        if p.trainable_bias_parameter_name is not None:named[p.trainable_bias_parameter_name]=values['bias']
        if self.adjoint_device_leaves:self.adjoint_device_leaf_calls+=1
        return values['input'].reshape(self.tokens,self.inputs),named

    def boundary_tensors(self):
        values=[v for v in(self.weight,self.bias,self.coefficient)if v is not None]
        if self.replay.current is not None:values.extend(self.replay.current.values())
        if self.pending is not None:values.extend(self.pending.tensors)
        return tuple(values)
    def rebind_leaves(self,mapping):
        leaf=lambda value:None if value is None else mapping[id(value)]
        self.weight,self.bias,self.coefficient,self.a,self.b=map(leaf,(self.weight,self.bias,self.coefficient,self.a,self.b))
        if self.replay.current is not None:self.replay.current={name:leaf(value)for name,value in self.replay.current.items()}
        if self.pending is not None:self.replay.pending=self.pending.rebind(lambda values:tuple(map(leaf,values)))


def projection_owners(chain):
    for layer in chain.layers:
        for owner in layer.projections.values():yield owner
        mlp=getattr(layer,'gated_mlp',None)
        if mlp is not None:
            for owner in mlp.projections.values():yield owner


def dropout_state_controller(engine):
    runtime=getattr(engine,'lora_input_dropout_runtime',None)
    return runtime.controller if runtime is not None else getattr(engine,'dropout_controller',None)


@dataclass(frozen=True)
class LoRAInputFrame:
    sequence:int
    training:bool
    frame:object
    values:dict
    generation:int


class LoRAInputDropoutRuntime:
    """Existing source RNG + stager; no model arithmetic or counter advance."""
    def __init__(self,engine,model,*,seed,sequence_buckets):
        from .dense_promoted_dropout import OrdinalFP32DropoutController
        canonical=engine.packed.canonical;selected={p.lora_dropout_source_path:p for p in canonical.projections
            if p.lora_dropout_source_module is not None}
        actual=[(path,module)for path,module in model.named_modules()if type(module)is ExplicitMaskDropout]
        if not selected or {path for path,_ in actual}!=set(selected):
            raise ValueError('LoRA ordinal owner must preserve the COMPLETE original positive dropout roster/order')
        sites={}
        for sequence in sequence_buckets:
            rows=[];start=0
            for path,module in actual:
                p=selected[path];shape=(engine.packed.shape.batch_size,sequence,p.weight_out_in.shape[1])
                elements=math.prod(shape)
                rows.append(dict(path=path,role='projection_input',shape=shape,probability=module.p,
                    packed_start=start,elements=elements));start+=elements
            sites[sequence]=tuple(rows)
        self.profile=SimpleNamespace(sites_by_sequence=sites)
        self.controller=OrdinalFP32DropoutController(sites,seed=seed)
        self.engine=engine;self.device=engine.device;self._active=None;self._stagers={}

    def _owners(self):
        from .dense_dora_projection import DenseDoRAProjection
        from .dense_full_module_projection import DenseFullModuleProjection
        return {owner.projection.lora_dropout_source_path:owner for owner in projection_owners(self.engine.chain)
                if isinstance(owner,(DenseLoRAInputDropoutProjection,DenseDoRAProjection,DenseFullModuleProjection))
                and owner.projection.lora_dropout_source_module is not None}

    def validate_idle(self):
        from .dense_dora_projection import DenseDoRAProjection
        from .dense_full_module_projection import DenseFullModuleProjection
        chains=tuple(getattr(self.engine,'_chains',{}).values())or(self.engine.chain,)
        if any(owner.pending is not None for chain in chains for owner in projection_owners(chain)
                if isinstance(owner,(DenseLoRAInputDropoutProjection,DenseDoRAProjection,DenseFullModuleProjection))
                and owner.projection.lora_dropout_source_module is not None):
            raise RuntimeError('LoRA coefficient generation still has pending projection adjoints')

    def prepare(self,*,sequence,batch_size,microstep,training):
        from .dense_promoted_stochastic_inputs import StochasticInputStager
        from .segmented_resident_engine import building_symbolic_streamed_graph, symbolic_frame_input

        self.validate_idle()
        if batch_size!=self.engine.packed.shape.batch_size or sequence not in self.profile.sites_by_sequence:
            raise ValueError('LoRA ordinal input geometry differs from actual selected Source roster')
        self.controller.set_microstep(microstep)
        owners=self._owners();sites=self.profile.sites_by_sequence[sequence]
        if set(owners)!={row['path']for row in sites}:
            raise ValueError('LoRA ordinal inputs do not cover this actual layer-chain generation')
        if building_symbolic_streamed_graph():
            # Use the actual source ordinal roster, without sampling or uploading
            # masks in the compiler. The final physical plan owns these ports.
            values={row['path']:symbolic_frame_input(f'ordinal_site_{index:06d}',row['shape'],torch.float32)
                    for index,row in enumerate(sites)}
            generation=microstep+1
        else:
            if sequence not in self._stagers:
                stage=lambda values:values
                if self.device.type=='xla':
                    from .segmented_resident_engine import _device_data_leaves
                    stage=lambda values:_device_data_leaves(tuple(v.to(self.device)for v in values),allow_materialized_aliases=True)
                self._stagers[sequence]=StochasticInputStager(sites,device=self.device,stage=stage)
            stager=self._stagers[sequence]
            prepared=stager.prepare_generated(self.controller.host_inputs(sequence,training=training))
            values=stager.consume(prepared)
            generation=prepared.generation
        frame=self.controller.frame(training=training)
        for path,value in values.items():owners[path].bind_coefficient(value,frame)
        self._active=LoRAInputFrame(sequence,training,frame,values,generation)
        return self._active
