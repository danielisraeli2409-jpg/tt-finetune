"""Original TT frozen-module program construction in the same Native engine.

The TT frontend owns parameter markers and reduced storage lowering. Actual
autograd constructs dX during cold Source capture; Native executes captured
numerical programs, not this Python source-construction loop.
"""
from dataclasses import dataclass,replace

import torch


@dataclass(frozen=True)
class SourceFrozenGraph:
    expression_sha256:str
    generation:int
    source:object
    output:object
    versions:tuple
    completed_views:tuple=()

    @property
    def tensors(self):return (self.source,self.output,*self.completed_views)

    def require_unchanged_runtime_inputs(self):
        if tuple(value._version for value in(self.source,self.output))!=self.versions:
            raise RuntimeError('Original frozen frontend graph was mutated before dX')

    def rebind(self,callback):
        views=tuple(callback(self.tensors))
        if len(views)!=len(self.tensors)or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device or a.stride()!=b.stride()
                for a,b in zip(self.tensors,views,strict=True)):
            raise ValueError('Original frozen graph completion views changed its typed source ports')
        # Autograd edges belong to the ORIGINAL graph roots. Keep them and all
        # completed views alive; a detached leaf cannot replace graph ancestry.
        old={id(value):value for value in self.completed_views}
        old.update((id(value),value)for value in views)
        return replace(self,completed_views=tuple(old.values()))


class SourceFrozenGraphLifecycle:
    """Existing module forward/dX lifetime, independently HOST-testable."""
    def __init__(self,module,*,expression,device,boundary):
        self.module,self.expression,self.device,self.boundary=module,expression,torch.device(device),boundary
        self.generation=0;self.current=None;self.pending=None
        pin=expression.sha256
        if (not isinstance(pin,str)or len(pin)!=64 or any(c not in '0123456789abcdef'for c in pin)
                or not {'input','output_gradient'}.issubset(expression.root_names)):
            raise ValueError('Original frozen frontend requires its complete typed source expression')
        self._expression_sha256=pin

    def _check(self,name,value):
        if self.expression.sha256!=self._expression_sha256:
            raise RuntimeError('Original frozen frontend expression authority changed')
        index=self.expression.root_names.index(name)
        shape=self.expression.root_shapes[index]
        stride=torch.empty(shape,device='meta').stride()
        if (not isinstance(value,torch.Tensor)or tuple(value.shape)!=shape
                or value.dtype!=self.expression.root_dtypes[index]or value.device!=self.device
                or tuple(value.stride())!=stride):
            raise ValueError('Original frozen frontend changed typed source port: '+name)
        return value

    def _complete(self,name,value):
        self._check(name,value)
        completed=tuple(self.boundary((value,)))
        if len(completed)!=1:raise ValueError('Original frozen frontend completion changed output arity')
        return self._check(name,completed[0])

    def refresh(self,values):
        if self.pending is not None:raise RuntimeError('Consume frozen frontend dX before refresh')
        expected=set(self.expression.root_names)-{'input','output_gradient'}
        if set(values)!=expected:raise ValueError('Frozen frontend state omits its actual source roots')
        for name,value in values.items():self._check(name,value)
        self.current=dict(values);self.generation+=1

    def forward(self,source,*,save_backward=True,runtime_inputs=None):
        if type(save_backward)is not bool:raise ValueError('Saved source graph choice must be an explicit bool')
        self._check('input',source)
        if self.current is None or self.pending is not None or runtime_inputs not in(None,{}):
            raise RuntimeError('Original frozen frontend needs idle current state and its actual input')
        with torch.enable_grad():
            leaf=source.detach().requires_grad_(save_backward)
            output=self.module(leaf)
        completed=self._complete('output_gradient',output.detach())
        if save_backward:
            self.pending=SourceFrozenGraph(self.expression.sha256,self.generation,leaf,output,
                (leaf._version,output._version),(completed,))
        return completed

    def backward(self,gradient,*,accumulated=None,adapter_gradient_first=None):
        saved=self.pending
        if (saved is None or saved.generation!=self.generation
                or saved.expression_sha256!=self._expression_sha256):
            raise RuntimeError('Original frozen frontend backward needs its unchanged source graph generation')
        if accumulated is not None or adapter_gradient_first is not None:
            raise ValueError('Original frozen frontend cannot invent a split-branch projection join')
        self._check('output_gradient',gradient)
        saved.require_unchanged_runtime_inputs()
        with torch.enable_grad():
            dx,=torch.autograd.grad(saved.output,(saved.source,),gradient)
        completed=self._complete('input',dx)
        # No forward weight/transpose is exported as a saved tensor. The
        # frontend retains its own frozen parameter programs for backward.
        self.pending=None
        return {'input':completed}


class OriginalTTFrozenLinearReplay(SourceFrozenGraphLifecycle):
    def __init__(self,projection,*,storage_format,expression,device,boundary,shared=None):
        from .native_frozen_blockfloat import source_linear_storage_contract
        self.storage_contract=source_linear_storage_contract(projection,storage_format)
        if torch.device(device).type!='xla':
            raise ValueError('Original reduced TT frontend cannot execute through CPU clone semantics')
        if shared is not None:
            previous=shared.replay
            if (not isinstance(previous,OriginalTTFrozenLinearReplay) or
                    previous.storage_contract['requested_storage_format']!=storage_format or
                    previous.device!=torch.device(device)):
                raise ValueError('Frozen frontend sharing requires its exact immutable source owner')
            self.source_module=previous.source_module
            self.raw_weight,self.raw_bias=previous.raw_weight,previous.raw_bias
            super().__init__(previous.module,expression=expression,device=device,boundary=boundary)
            self.storage_contract=dict(previous.storage_contract)
            return
        source=projection.frozen_source_module
        linear=torch.nn.Linear(source.in_features,source.out_features,bias=source.bias is not None,
                               device='meta',dtype=source.weight.dtype)
        # New Parameter WRAPPERS share immutable CPU words; Module.to cannot
        # mutate the original source model's Parameter storage or flags.
        linear.weight=torch.nn.Parameter(source.weight.detach(),requires_grad=False)
        if source.bias is not None:linear.bias=torch.nn.Parameter(source.bias.detach(),requires_grad=False)
        container=torch.nn.Module();container.linear=linear
        container=container.to(device)
        from .frozen_weight_storage import annotate_frozen_weight_storage
        annotate_frozen_weight_storage(container,{'linear.weight':container.linear.weight},
                                        {'linear.weight':storage_format})
        raw_weight=container.linear.parametrizations.weight.original
        self.source_module=container
        self.raw_weight,self.raw_bias=raw_weight,container.linear.bias
        compiled=torch.compile(container.linear,backend='tt',options=dict(
            tt_legacy_compile=True,tt_use_aot_autograd=False,enable_const_eval=False))
        super().__init__(compiled,expression=expression,device=device,boundary=boundary)
        self.storage_contract.update(
            execution_owner='ORIGINAL_TT_FRONTEND_FROZEN_LINEAR_AND_SOURCE_AUTOGRAD_DX_V1',
            no_annotated_weight_or_transpose_exported_as_forward_checkpoint=True,
            compiler_options_must_match_original_reduced_public_loader=True,
            Native_capture_and_device_format_qualification=False)

    def refresh(self,values):
        if set(values)!=({'weight','bias'}if self.raw_bias is not None else{'weight'}):
            raise ValueError('Frozen frontend refresh must preserve its exact immutable roots')
        if values['weight'] is not self.raw_weight or (self.raw_bias is not None and values['bias'] is not self.raw_bias):
            raise ValueError('Frozen frontend source parameters cannot be replaced by checkpoint aliases')
        super().refresh(values)

    def retain_completed_views(self,mapping):
        if self.pending is not None:
            self.pending=self.pending.rebind(lambda values:tuple(mapping[id(value)]for value in values))
        # Keep the original frontend Parameter roots; it owns the graph/program
        # bindings. No alias, early-free or buffer-reuse credit is inferred.
