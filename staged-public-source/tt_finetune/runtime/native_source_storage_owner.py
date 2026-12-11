"""Actual source module/autograd construction for original BFP TT programs.

These callables construct Source/captured programs before Native launch. They
are not a new training engine or a HOST fallback inside device-owned execution.
The original TT frontend owns frozen Parameter markers/format lowering.
"""
from dataclasses import dataclass,replace
import torch


@dataclass(frozen=True)
class SourceStorageGraph:
    expression_sha256:str
    generation:int
    source:object
    parameters:tuple
    state_inputs:tuple
    output:object
    versions:tuple
    completed:tuple=()
    runtime_inputs:tuple=()
    @property
    def tensors(self):return(self.source,*self.parameters,*self.state_inputs,self.output,*self.runtime_inputs,*self.completed)
    def verify(self):
        if tuple(value._version for value in(self.source,*self.parameters,*self.state_inputs,self.output,*self.runtime_inputs))!=self.versions:
            raise RuntimeError('Source module graph inputs changed before original VJP')
    def rebind(self,mapping):
        values=tuple(mapping[id(value)]for value in self.tensors)
        if any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device for a,b in zip(self.tensors,values,strict=True)):
            raise ValueError('Source module completion changed a typed graph port')
        # Rebinding a detached view MUST NOT replace original autograd roots.
        retained={id(value):value for value in(*self.completed,*values)}
        return replace(self,completed=tuple(retained.values()))


class SourceStorageModuleLifecycle:
    safe_default=False
    typed_projection_checkpoint=True
    def __init__(self,observation,callable,*,device,boundary,frozen,parameter_binding=None,runtime_binding=None):
        self.observation,self.callable=observation,callable
        self.device,self.boundary=torch.device(device),boundary
        self.frozen=dict(frozen);self.current=None;self.generation=0;self.pending=None
        self.replay=self
        self.parameter_binding=parameter_binding
        self.runtime_binding=runtime_binding
        self._completed_frozen_views=()
        self._completed_runtime_views=()
        self._expression_sha256=observation.expression.sha256
    def _check(self,role,value,*,stride=True):
        expression=self.observation.expression
        if expression.sha256!=self._expression_sha256:
            raise RuntimeError('Source storage expression identity changed')
        index=expression.root_names.index(role)
        expected_stride=dict(self.observation.source_root_strides)[role]
        if(not isinstance(value,torch.Tensor)or tuple(value.shape)!=expression.root_shapes[index]
                or value.dtype!=expression.root_dtypes[index]or value.device!=self.device
                or stride and tuple(value.stride())!=expected_stride):
            raise ValueError('Source module changed an actual typed port: '+role)
        return value
    def _complete(self,roles,values):
        for role,value in zip(roles,values,strict=True):self._check(role,value,stride=False)
        result=tuple(self.boundary(tuple(values)))
        if len(result)!=len(values):raise ValueError('Source module completion changed derivative arity')
        for role,original,value in zip(roles,values,result,strict=True):
            self._check(role,value,stride=False)
            if value.stride()!=original.stride():raise ValueError('Source module completion changed actual result stride')
        return result
    def refresh(self,logical_state):
        if self.pending is not None:raise RuntimeError('Consume source module VJPs before next generation')
        values={role:logical_state[name]for role,name in self.observation.parameter_ports}
        for role,value in {**self.frozen,**values}.items():self._check(role,value)
        if self.parameter_binding is not None:
            self.parameter_binding.bind(tuple(values[role]for role,_ in self.observation.parameter_ports))
        self.current={**self.frozen,**values};self.generation+=1
    def forward(self,source,*,save_backward=True,runtime_inputs=None):
        if type(save_backward)is not bool:raise ValueError('Source graph retention requires an explicit bool')
        self._check('input',source)
        if self.current is None or self.pending is not None:
            raise RuntimeError('Source module forward needs an idle refreshed generation')
        if tuple(source.stride())!=dict(self.observation.source_root_strides)['input']:
            raise ValueError('Source module input layout differs from its observed source stride')
        supplied={}if runtime_inputs is None else runtime_inputs
        roles=tuple(role for role,_ in self.observation.runtime_ports)
        if not isinstance(supplied,dict)or set(supplied)!=set(roles):
            raise ValueError('Source module requires every actual runtime buffer port, without hidden state')
        for role,value in supplied.items():
            self._check(role,value)
            if value.requires_grad:raise ValueError('Source runtime buffers cannot become trainable parameters')
        if self.runtime_binding is not None:self.runtime_binding.bind(supplied)
        input_grad=source.is_floating_point()
        with torch.enable_grad():
            leaf=source.detach().requires_grad_(bool(save_backward and input_grad))
            state_inputs=tuple(self.current[role]for role,_ in self.observation.parameter_ports)
            if self.parameter_binding is None:
                parameters=tuple(value.detach().requires_grad_(save_backward)for value in state_inputs)
            else:
                parameters=self.parameter_binding.require_current(state_inputs)
            output=(self.callable(leaf,*parameters,runtime_inputs=supplied)if roles
                    else self.callable(leaf,*parameters))
        expected=self.observation.expression
        if tuple(output.shape)!=expected.root_shapes[-1]or output.dtype!=expected.root_dtypes[-1]:
            raise ValueError('Source module output changed its original typed caller')
        completed,=self._complete(('output_gradient',),(output.detach(),))
        if save_backward:
            runtime_values=tuple(supplied[role]for role in roles)
            versions=tuple(value._version for value in(leaf,*parameters,*state_inputs,output,*runtime_values))
            self.pending=SourceStorageGraph(self._expression_sha256,self.generation,leaf,parameters,state_inputs,output,
                versions,(completed,),runtime_values)
        return completed
    def backward(self,gradient):
        saved=self.pending
        if saved is None or saved.generation!=self.generation or saved.expression_sha256!=self._expression_sha256:
            raise RuntimeError('Original module backward needs its same evolving generation')
        self._check('output_gradient',gradient)
        if self.parameter_binding is not None:self.parameter_binding.require_current(saved.state_inputs)
        if self.runtime_binding is not None:
            self.runtime_binding.require_current(dict(zip((role for role,_ in self.observation.runtime_ports),saved.runtime_inputs,strict=True)))
        saved.verify();input_grad=saved.source.requires_grad
        roots=((saved.source,)if input_grad else())+saved.parameters
        with torch.enable_grad():
            gradients=torch.autograd.grad(saved.output,roots,gradient)if roots else()
        roles=(('input',)if input_grad else())+tuple(role for role,_ in self.observation.parameter_ports)
        gradients=self._complete(roles,gradients)if gradients else()
        dx=gradients[0]if input_grad else None;offset=1 if input_grad else 0
        named={name:gradient for(_,name),gradient in zip(self.observation.parameter_ports,gradients[offset:],strict=True)}
        self.pending=None
        return dx,named
    def boundary_tensors(self):
        return(tuple(self.frozen.values())+tuple(self.current.values()if self.current is not None else())+
            tuple(self.runtime_binding.roots.values()if self.runtime_binding is not None and self.runtime_binding.roots is not None else())+
            tuple(self.runtime_binding.inputs.values()if self.runtime_binding is not None and self.runtime_binding.inputs is not None else())+
            (()if self.pending is None else self.pending.tensors))
    def rebind_leaves(self,mapping):
        self._completed_frozen_views=tuple(mapping[id(value)]for value in self.frozen.values())
        if self.runtime_binding is not None and self.runtime_binding.inputs is not None:
            # Preserve actual autograd/buffer inputs; retain completion aliases
            # without rebinding or inventing a new coefficient generation.
            self._completed_runtime_views=tuple(mapping[id(value)]for value in(
                *self.runtime_binding.roots.values(),*self.runtime_binding.inputs.values()))
        if self.current is not None:
            # Direct frontend Parameter bindings still refer to their exact
            # packed views. Retain those roots; completion aliases are not a
            # replacement binding or an independent state generation.
            if self.parameter_binding is None:
                self.current={role:(value if role in self.frozen else mapping[id(value)])for role,value in self.current.items()}
            else:
                self.parameter_binding.require_current(tuple(self.current[role]for role,_ in self.observation.parameter_ports))
        if self.pending is not None:self.pending=self.pending.rebind(mapping)


class _FunctionalSource(torch.nn.Module):
    def __init__(self,module,parameter_names,runtime_ports=()):
        super().__init__();self.source=module;self.parameter_names=tuple(parameter_names);self.runtime_ports=tuple(runtime_ports)
    def forward(self,source,*parameters,runtime_inputs=None):
        supplied={}if runtime_inputs is None else runtime_inputs
        if set(supplied)!={role for role,_ in self.runtime_ports}:
            raise ValueError('Functional Source requires the same explicit runtime ports')
        replacements=dict(zip(self.parameter_names,parameters,strict=True))
        replacements.update((name,supplied[role])for role,name in self.runtime_ports)
        return torch.func.functional_call(self.source,replacements,(source,),strict=False)


class SourceParameterBindings:
    """Bind only changing state; never evaluate the frozen weight getter.

    The structural shadow is private. Real original-model Parameters stay
    untouched; no initial trainable tensor is uploaded. Parameter.data is a
    metadata binding to the current device view, not a numerical copy/update.
    """
    def __init__(self,module,parameter_names):
        self.module,self.names=module,tuple(parameter_names)
        original=dict(module.named_parameters())
        all_names=list(module.named_parameters(remove_duplicate=False))
        self.aliases={name:tuple(alias for alias,value in all_names if value is original[name])for name in self.names}
        self.roots=None;self.inputs=None;self.versions=None
    def bind(self,values):
        if len(values)!=len(self.names):raise ValueError('Source parameter binding lost actual packed ports')
        if self.roots is None:
            roots=[]
            for name,value in zip(self.names,values,strict=True):
                root=torch.nn.Parameter(value.detach(),requires_grad=True)
                for alias in self.aliases[name]:
                    parent,_,local=alias.rpartition('.')
                    owner=self.module.get_submodule(parent)if parent else self.module
                    owner._parameters[local]=root
                roots.append(root)
            self.roots=tuple(roots)
        else:
            for root,value in zip(self.roots,values,strict=True):
                if root.shape!=value.shape or root.dtype!=value.dtype or root.device!=value.device:
                    raise ValueError('Source Parameter.data cannot change an actual typed packed port')
                root.data=value.detach()
        self.inputs=tuple(values);self.versions=tuple(value._version for value in values)
        for root,value in zip(self.roots,values,strict=True):
            if root.shape!=value.shape or root.dtype!=value.dtype or root.device!=value.device or root.stride()!=value.stride():
                raise ValueError('Source Parameter.data changed the original packed view ABI')
            if value.device.type=='cpu'and root.data_ptr()!=value.data_ptr():
                raise ValueError('Source parameter binding copied CPU state instead of aliasing it')
    def require_current(self,values):
        if(self.inputs is None or len(values)!=len(self.inputs)
                or any(value is not previous for value,previous in zip(values,self.inputs,strict=True))
                or tuple(value._version for value in values)!=self.versions):
            raise RuntimeError('Source frontend is not bound to this unchanged packed-state generation')
        if any(self.module.get_parameter(name)is not root for name,root in zip(self.names,self.roots,strict=True)):
            raise RuntimeError('Source frontend parameter ownership changed')
        if any(value.device.type=='cpu'and value.data_ptr()!=root.data_ptr()for value,root in zip(values,self.roots,strict=True)):
            raise RuntimeError('Source frontend Parameter no longer aliases its actual packed input')
        return self.roots


class _DirectBoundSource:
    def __init__(self,compiled,binding,runtime_binding=None):
        self.compiled,self.binding,self.runtime_binding=compiled,binding,runtime_binding
    def __call__(self,source,*parameters,runtime_inputs=None):
        if self.binding.roots is None or any(a is not b for a,b in zip(parameters,self.binding.roots,strict=True)):
            raise RuntimeError('Direct frontend requires its actual private bound Parameter roots')
        if self.runtime_binding is not None:
            self.runtime_binding.require_current({}if runtime_inputs is None else runtime_inputs)
        return self.compiled(source)


class SourceRuntimeBufferBindings:
    """Bind observed live coefficient roots without uploading initial masks.

    Only the isolated structural shadow is changed. Original module buffers,
    the source ordinal controller and the sole packed optimizer stay intact.
    Rebinding is preparation/capture work, never HOST work during Native launch.
    """
    def __init__(self,module,ports):
        self.module,self.ports=module,tuple(ports)
        actual=dict(module.named_buffers(remove_duplicate=False))
        self.aliases={role:tuple(name for name,value in actual.items()if value is actual[path])
                      for role,path in self.ports}
        self.inputs=None;self.versions=None;self.roots=None
    def bind(self,values):
        if set(values)!={role for role,_ in self.ports}:
            raise ValueError('Source runtime binding lost its actual buffer roster')
        if self.roots is None:self.roots={}
        for role,_ in self.ports:
            value=values[role]
            if not isinstance(value,torch.Tensor)or value.requires_grad:
                raise ValueError('Source runtime coefficient must be an actual nontrainable tensor')
            if role not in self.roots:
                # A private wrapper aliases the exact supplied device DATA;
                # never mutate a stager-owned tensor object or upload ones.
                self.roots[role]=value.detach()
            else:
                root=self.roots[role]
                if root.shape!=value.shape or root.dtype!=value.dtype or root.device!=value.device or root.stride()!=value.stride():
                    raise ValueError('Source runtime binding cannot change its actual typed buffer ABI')
                # The compiled frontend lifts buffers by Python identity.
                # Keep that identity across generations, as with the existing
                # private changing Parameter roots, and bind current storage.
                root.data=value.detach()
            for alias in self.aliases[role]:
                parent,_,local=alias.rpartition('.')
                owner=self.module.get_submodule(parent)if parent else self.module
                owner._buffers[local]=self.roots[role]
        self.inputs=dict(values);self.versions={role:value._version for role,value in values.items()}
    def require_current(self,values):
        if (self.inputs is None or set(values)!=set(self.inputs)
                or any(value is not self.inputs[role]or value._version!=self.versions[role]for role,value in values.items())
                or any(self.module.get_buffer(path)is not self.roots[role]
                       for role in values for path in self.aliases[role])):
            raise RuntimeError('Source frontend lost its unchanged actual runtime coefficient generation')
        if any(value.device.type=='cpu'and value.data_ptr()!=self.roots[role].data_ptr()for role,value in values.items()):
            raise RuntimeError('Source runtime buffer no longer aliases its exact actual input')
        return tuple(self.roots[role]for role,_ in self.ports)


def source_module_shadow(module,observation,device):
    """No model copy: new wrappers, original frozen words, meta trainable slots.

    Only actually read frozen roots are uploaded. Current trainable values are
    dynamic operands from the sole packed optimizer, not initial module copies.
    """
    from .dense_input_edges import _isolated_modules
    shadow=_isolated_modules(module)
    active=dict(observation.frozen_ports);memo={};frozen={}
    for kind,iterator in(('parameter',module.named_parameters(remove_duplicate=False)),('buffer',module.named_buffers(remove_duplicate=False))):
        for name,value in iterator:
            key=(kind,id(value));role=f'{kind}::{name}'
            if key not in memo:
                if role in active:
                    converted=active[role].to(device)
                    replacement=torch.nn.Parameter(converted,requires_grad=False)if kind=='parameter'else converted
                    frozen[role]=replacement
                else:
                    converted=torch.empty_strided(value.shape,value.stride(),dtype=value.dtype,device='meta')
                    replacement=torch.nn.Parameter(converted,requires_grad=value.requires_grad)if kind=='parameter'else converted
                memo[key]=replacement
            parent,_,local=name.rpartition('.');owner=shadow.get_submodule(parent)if parent else shadow
            getattr(owner,'_parameters'if kind=='parameter'else'_buffers')[local]=memo[key]
    return shadow,frozen


class OriginalTTSourceStorageModuleOwner(SourceStorageModuleLifecycle):
    def __init__(self,module,observation,policy,*,device,boundary):
        if torch.device(device).type!='xla':
            raise ValueError('Original BFP module storage cannot execute through CPU annotation clones')
        formats=policy.module_formats(module,observation)
        if not formats:raise ValueError('Explicit source storage owner needs its actual reduced frozen RHS')
        self.frozen_storage_policy=policy
        shadow,frozen=source_module_shadow(module,observation,device)
        from .frozen_weight_storage import annotate_frozen_weight_storage
        overrides={role.split('::',1)[1]:fmt for role,fmt in formats.items()}
        eligible={name:shadow.get_parameter(name)for name in overrides}
        annotate_frozen_weight_storage(shadow,eligible,overrides)
        parameter_names=tuple(role.split('::',1)[1]for role,_ in observation.parameter_ports)
        binding=SourceParameterBindings(shadow,parameter_names)
        runtime_binding=(SourceRuntimeBufferBindings(shadow,observation.runtime_ports)
                         if observation.runtime_ports else None)
        compiled=torch.compile(shadow,backend='tt',options=dict(tt_legacy_compile=True,
            tt_use_aot_autograd=False,enable_const_eval=False))
        self.source_module=shadow
        self.frozen_storage_contract=dict(policy.document,actual_module_frozen_roles=formats,
            actual_frontend='original_tt',current_parameter_authority='SOLE_PACKED_OPTIMIZER_DYNAMIC_PORTS',
            saved_annotated_weight_or_transpose_forward_outputs=False,
            frozen_getter_inside_direct_original_frontend=True,
            changing_trainables_bound_to_actual_private_Parameter_data=True,
            live_runtime_coefficient_ports=observation.runtime_ports,
            initial_runtime_masks_uploaded_or_saved_as_frozen=False,
            compiled_BFP_formats_or_Native_numerical_acceptance=False)
        super().__init__(observation,_DirectBoundSource(compiled,binding,runtime_binding),device=device,
            boundary=boundary,frozen=frozen,parameter_binding=binding,runtime_binding=runtime_binding)


    def provenance(self):
        """Describe the actual original callable without claiming acceptance."""
        return dict(contract='ORIGINAL_TT_SOURCE_STORAGE_MODULE_EXECUTION_V1',
            source_metadata=self.observation.provenance(),
            frozen_storage=self.frozen_storage_contract,
            current_parameter_authority='SOLE_PACKED_OPTIMIZER_DYNAMIC_PORTS',
            numerical_accepted=False,physical_accepted=False)
