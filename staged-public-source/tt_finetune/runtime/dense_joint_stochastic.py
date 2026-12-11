"""One observed original source roster and actual typed projection ports.

Metadata-only capability. It composes the established FP32 coefficient protocol,
original module ordinals and typed projection owner. No new RNG, decoder backend,
source arithmetic substitution, CPU training or numerical acceptance.
"""
from dataclasses import dataclass
from types import MethodType
import math
import torch
from .dense_input_edges import _isolated_modules
from .training_dropout import ExplicitMaskDropout
from .dense_lora_input_dropout import DenseLoRAInputDropoutProjection


def source_ordinal_product_for_metadata(value, probability):
    """The SAME ExplicitMaskDropout callable, on abstract operands only.

    No RNG, dense CPU activation or coefficient words are produced. This is
    shared by existing joint source observation and pre-frontend norm typing.
    """
    from torch._subclasses.fake_tensor import FakeTensor
    if not isinstance(value,torch.Tensor) or(value.device.type!='meta'and not isinstance(value,FakeTensor)):
        raise ValueError('Source ordinal metadata requires a meta/FakeTensor caller')
    with torch.device(value.device):
        source=ExplicitMaskDropout(probability,tuple(value.shape))
    source.train()
    return source(value)


def _dropout(module):
    return type(module)in(torch.nn.Dropout,ExplicitMaskDropout)and module.p>0


@dataclass(frozen=True)
class JointSourceObservation:
    sites:tuple
    projection_callers:dict


def observe_joint_source_inputs(model,canonical,*,tokens,batch_size=1):
    """Actual abstract model invocation, source module ordinals, FP32 product.

    Dropout probabilities stay positive; coefficients are shape-only FP32 ones
    on FakeTensor. Multiplication is exactly ExplicitMaskDropout's source dtype
    rule. No random words, actual attention matrices or model copies are created.
    Projection pre-hooks identify the true caller port BEFORE PEFT's own cast.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    if (type(tokens)is not int or tokens<1 or tokens%32 or type(batch_size)is not int or batch_size<1
            or any(value.device.type!='cpu'for value in model.parameters())):
        raise ValueError('Joint source observation requires actual CPU model and tiled physical caller')
    projection_by_path={p.path:(layer.index,p)for layer in canonical.layers for p in layer.projections}
    projection_sites={p.lora_dropout_source_path:p.path for _,p in projection_by_path.values()
        if p.lora_dropout_source_module is not None}
    if not projection_sites and not any(p.trainable_source_module is not None for _,p in projection_by_path.values()):
        raise ValueError('Joint source roster requires actual LoRA input or complete source-module ports')
    view=_isolated_modules(model);view.eval()
    if any(isinstance(module,torch.nn.Dropout)and module.p>0 and type(module)is not torch.nn.Dropout
            for module in view.modules()):
        raise ValueError('Custom dropout requires its actual explicit source protocol')
    candidates=[(path,module)for path,module in view.named_modules()if _dropout(module)]
    if not candidates or any(type(m)is torch.nn.Dropout and m.inplace for _,m in candidates):
        raise ValueError('Joint source roster needs the original non-inplace coefficient consumers')
    for _,module in candidates:
        expected=torch.nn.Dropout.forward if type(module)is torch.nn.Dropout else ExplicitMaskDropout.forward
        if (getattr(module.forward,'__func__',None)is not expected or not 0<module.p<1
                or type(module)is ExplicitMaskDropout and module.mask.dtype!=torch.float32):
            raise ValueError('Joint source roster changed the actual FP32 coefficient callable or precision')
    observed={};callers={};producers={};retained=[];handles=[]
    def caller(path):
        def pre(_module,args):
            if len(args)!=1 or path in callers or not isinstance(args[0],torch.Tensor):
                raise ValueError('Joint projection caller must have one actual invocation')
            value=args[0];retained.append(value)
            callers[path]=dict(shape=tuple(value.shape),dtype=str(value.dtype))
        return pre
    def produced(layer,role,path):
        def post(_module,_args,value):
            if not isinstance(value,torch.Tensor)or path not in callers:
                raise ValueError('Joint projection must expose its actual typed output')
            callers[path].update(output_shape=tuple(value.shape),output_dtype=str(value.dtype))
            producers[id(value)]=(layer,role);retained.append(value)
        return post
    def source_dropout(path):
        def forward(module,value):
            if path in observed:
                raise ValueError('Shared stochastic module needs its explicit source alias/invocation contract')
            observed[path]=dict(shape=tuple(value.shape),consumer_dtype=str(value.dtype),
                producer=producers.get(id(value)))
            retained.append(value)
            # Abstract values only. This preserves the source multiplication
            # and promotion rule; it is never a runtime cast or RNG substitute.
            return source_ordinal_product_for_metadata(value,module.p)
        return forward
    try:
        for path,(index,p)in projection_by_path.items():
            module=view.get_submodule(path)
            handles.append(module.register_forward_pre_hook(caller(path)))
            handles.append(module.register_forward_hook(produced(index,p.role,path)))
        for path,module in candidates:module.forward=MethodType(source_dropout(path),module)
        with torch.random.fork_rng(devices=[]),torch.no_grad(),FakeTensorMode(allow_non_fake_inputs=True):
            ids=torch.zeros(batch_size,tokens,dtype=torch.long)
            view(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
    finally:
        for handle in handles:handle.remove()
    if set(observed)!={path for path,_ in candidates}or set(callers)!=set(projection_by_path):
        raise ValueError('Joint source observation omitted a real consumer/caller')
    rows=[];keys=set();offset=0
    for ordinal,(path,module)in enumerate(candidates):
        item=observed[path];shape=item['shape'];producer=item['producer']
        if path in projection_sites:
            projection_path=projection_sites[path];layer,p=projection_by_path[projection_path]
            caller=callers[projection_path]
            if (shape!=(batch_size,tokens,p.weight_out_in.shape[1])or caller['shape']!=shape
                    or caller['dtype']not in('torch.bfloat16','torch.float32')):
                raise ValueError('Joint source projection input differs from actual physical port')
            role='projection_input';key=(layer,role,projection_path)
        elif producer is not None:
            layer,role=producer;role={'o':'attention_output','mlp_down':'mlp_output'}.get(role)
            if role is None or shape!=(batch_size,tokens,canonical.architecture.for_layer(layer).hidden_size):
                raise ValueError('Joint coefficient consumer has an unrepresented projection producer')
            projection_path=None;key=(layer,role)
        else:
            owners=[i for i,mapping in enumerate(canonical.mapping.layers)if path.startswith(mapping.attention_path+'.')]
            if len(owners)==1:
                layer=owners[0];d=canonical.architecture.for_layer(layer)
                if shape!=(batch_size,d.attention_heads,tokens,tokens):
                    raise ValueError('Joint attention probability consumer changed physical geometry')
                role='probability'
            elif not owners and shape==(batch_size,tokens,canonical.architecture.hidden_size):layer,role=None,'input'
            else:raise ValueError('Joint source roster contains an unowned actual consumer')
            projection_path=None;key=(layer,role)
        if key in keys:raise ValueError('Joint source consumer coordinates are not unique')
        keys.add(key);elements=math.prod(shape)
        rows.append(dict(path=path,role=role,layer=layer,shape=shape,probability=float(module.p),
            elements=elements,packed_start=offset,original_ordinal=ordinal,
            original_consumer_dtype=item['consumer_dtype'],coefficient_dtype='torch.float32',
            **(dict(projection_path=projection_path)if projection_path is not None else{})))
        offset+=elements
    return JointSourceObservation(tuple(rows),callers)


def projection_parameter_names(projection):
    """Actual complete source roster, or the unchanged qualified AB tuple."""
    if projection.trainable_source_module is not None:
        names=tuple(name for _,name in projection.source_module_parameter_names)
        if len(set(names))!=len(names)or any(not isinstance(name,str)or not name for name in names):
            raise ValueError('Complete projection requires distinct actual source parameter names')
        return names
    return(projection.a_parameter_name,projection.b_parameter_name,
        *((projection.dora_magnitude_parameter_name,)if projection.dora_magnitude_parameter_name is not None else()),
        *((projection.trainable_bias_parameter_name,)if projection.trainable_bias_parameter_name is not None else()))


class JointTypedProjectionPort:
    """Existing projection owner exposed through the existing block port ABI."""
    typed_projection_checkpoint=True
    def __init__(self,projection,*,tokens,batch_size,device,destinations,caller,shared_frozen_from=None):
        dtype={'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32}.get(caller['dtype'])
        if dtype is None or tuple(caller['shape'])!=(batch_size,tokens,projection.weight_out_in.shape[1]):
            raise ValueError('Typed stochastic projection needs its actual observed caller precision/shape')
        from .dense_dora_projection import DenseDoRAProjection
        self.complete_source_module=projection.trainable_source_module is not None
        options={}
        if self.complete_source_module:
            from .dense_full_module_projection import DenseFullModuleProjection
            owner=DenseFullModuleProjection
            output_dtype={'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32}.get(caller.get('output_dtype'))
            if (output_dtype is None or tuple(caller.get('output_shape',()))!=
                    (batch_size,tokens,projection.weight_out_in.shape[0])):
                raise ValueError('Complete projection needs its actually observed output precision/geometry')
            options['output_dtype']=output_dtype
        else:
            owner=DenseLoRAInputDropoutProjection if projection.dora_magnitude is None else DenseDoRAProjection
        self.owner=owner(projection,tokens=batch_size*tokens,device=device,
            destinations=destinations,caller_shape=tuple(caller['shape']),input_dtype=dtype,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.owner,**options)
        self.projection=projection;self.device=self.owner.device
        self.inputs,self.outputs=self.owner.inputs,self.owner.outputs
        self.tokens,self.rank=self.owner.tokens,projection.logical_rank;self._failed=False
    @property
    def generation(self):return self.owner.generation
    @property
    def pending(self):return self.owner.pending
    @pending.setter
    def pending(self,value):self.owner.pending=value
    @property
    def a(self):return None if self.complete_source_module else self.owner.a
    @property
    def b(self):return None if self.complete_source_module else self.owner.b
    @property
    def parameter_names(self):return projection_parameter_names(self.projection)
    @property
    def weight(self):return self.owner.weight.T
    @property
    def bias(self):return self.owner.bias
    def refresh(self,a,b,bias=None,*,magnitude=None):
        if self.complete_source_module:
            raise ValueError('Complete source projection must refresh its real named parameter roster')
        p=self.projection;values={p.a_parameter_name:a,p.b_parameter_name:b}
        if p.dora_magnitude_parameter_name is not None:
            if magnitude is None:raise ValueError('Joint DoRA projection requires its actual evolving magnitude root')
            values[p.dora_magnitude_parameter_name]=magnitude
        elif magnitude is not None:raise ValueError('Ordinary projection has no magnitude parameter')
        if p.trainable_bias_parameter_name is not None:values[p.trainable_bias_parameter_name]=bias
        elif bias is not None:raise ValueError('Frozen projection cannot take a mutable bias')
        self.owner.refresh(values)
    def refresh_module(self,values):
        if not self.complete_source_module or not isinstance(values,dict)or set(values)!=set(self.parameter_names):
            raise ValueError('Complete source refresh must include every actual parameter and no fabricated AB roots')
        self.owner.refresh(values)
    def bind_coefficient(self,value,frame):self.owner.bind_coefficient(value,frame)
    def forward(self,source,*,save_backward=True):
        if self._failed:raise RuntimeError('Typed joint projection has a failed device lifetime')
        try:return self.owner.forward(source,save_backward=save_backward)
        except Exception:
            self._failed=True
            raise
    def backward(self,gradient,*,accumulated_input=None):
        if self._failed:raise RuntimeError('Typed joint projection has a failed device lifetime')
        try:
            dx,values=self.owner.backward(gradient,accumulated=accumulated_input)
            names=self.parameter_names
            if set(values)!=set(names):raise ValueError('Joint source adjoints must preserve the complete actual parameter roster')
            return(dx,*[values[name]for name in names])
        except Exception:
            self._failed=True
            raise
    def boundary_tensors(self):return self.owner.boundary_tensors()
    def rebind_leaves(self,mapping):return self.owner.rebind_leaves(mapping)


def joint_projection_workspace(canonical,callers_by_sequence):
    """Conservative actual typed roots/checkpoints, no alias/retirement credit."""
    from .dense_projection_expression import observe_lora_input_dropout_projection,observe_dora_projection,projection_expression_memory
    from .dense_lora_input_dropout import projection_source_for_geometry,select_compiled_tt_lora_dropout_contract
    buckets=[];cached_coefficients=0;cached_full_source_frozen_roots=0
    for sequence,callers in callers_by_sequence.items():
        retained=private=coefficients=0;rows=[]
        for p in canonical.projections:
            if p.lora_dropout_source_module is None and p.trainable_source_module is None:continue
            caller=callers[p.path];shape=tuple(caller['shape'])
            dtype={'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32}[caller['dtype']]
            if p.trainable_source_module is not None:
                from .dense_full_module_projection import observe_full_module_projection
                from .dense_trainable_modules import trainable_module_memory
                output_dtype={'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32}.get(caller.get('output_dtype'))
                if (output_dtype is None or tuple(caller.get('output_shape',()))!=(*shape[:-1],p.weight_out_in.shape[0])):
                    raise ValueError('Complete projection workspace needs the actual observed output port')
                _,observation,_=observe_full_module_projection(p,caller_shape=shape,input_dtype=dtype,output_dtype=output_dtype)
                memory=trainable_module_memory(observation)
                frozen=sum(value.numel()*value.element_size()for _,value in observation.frozen_ports)
                cached_full_source_frozen_roots+=frozen
                memory.update(full_source_module=True,actual_source_parameter_order=observation.source_parameter_order,
                    original_frozen_source_dtype_root_bytes=frozen,compiled_source_temporary_physical_peak='UNKNOWN')
            else:
                observe=observe_lora_input_dropout_projection if p.dora_magnitude is None else observe_dora_projection
                expression=observe(projection_source_for_geometry(
                    p.lora_dropout_source_module,shape),input_shape=shape,input_dtype=dtype)
                expression=select_compiled_tt_lora_dropout_contract(expression,
                    adapter_dtype=p.lora_a.dtype,source_storage_layout=p.source_storage_layout)
                memory=projection_expression_memory(expression)
            retained+=memory['retained_saved_node_bytes']
            private=max(private,memory['serial_private_upper_bound_bytes']);coefficients+=memory['runtime_input_root_bytes']
            rows.append(dict(path=p.path,caller=caller,**memory))
        cached_coefficients+=coefficients
        buckets.append(dict(sequence=sequence,projection_checkpoints=retained,serial_private_MAX=private,
            coefficient_roots=coefficients,projections=rows))
    return dict(contract='JOINT_SOURCE_TYPED_PROJECTION_CONSERVATIVE_ROOTS_V1',buckets=buckets,
        cached_bucket_coefficient_roots=cached_coefficients,
        cached_full_source_frozen_roots_before_BFP_lowering=cached_full_source_frozen_roots,
        additional_conservative_reserve_bytes=cached_coefficients+cached_full_source_frozen_roots+max(
            row['projection_checkpoints']+row['serial_private_MAX']for row in buckets),
        no_alias_retirement_or_old_owner_subtraction_credit=True,
        estimate_NOT_measured_complete_physical_peak=True)
