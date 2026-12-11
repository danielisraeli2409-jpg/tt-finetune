"""Observe actual global projection callers with isolated structural stubs.

No evolving arithmetic, default admission, or guessed model attribute paths.
This initial contract represents one input and one output global projection
around a decoder with NO final norm. Execution is a separate ownership gate.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
from torch import nn

from .dense_input_edges import _isolated_modules,_Observe,_ObserveInputDropout
from .dense_biased_causal_edges import _OutputFlow
from .dense_external_mask import _FrozenMaskFlow


class _GlobalControlFlow(_FrozenMaskFlow):
    """Keep proven random bounds across value-preserving dispatcher aliases.

    Two composed trace modes may insert detach/alias operations. Losing the
    actual rand[0,1) interval falsely rejects an observed rand<0 LayerDrop
    branch. Never exempt a config field or treat structural zeros as static.
    """
    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        interval=(self.info(args[0])[1] if args and isinstance(args[0],torch.Tensor) else None)
        result=super().__torch_dispatch__(function,types,args,kwargs)
        if (interval is not None and str(function) in ('aten.detach.default','aten.alias.default',
                'aten.clone.default','aten.view.default','aten.reshape.default','aten._unsafe_view.default')
                and isinstance(result,torch.Tensor) and result.dtype==args[0].dtype):
            self.remember(result,self.info(args[0])[0],interval)
        return result


@dataclass(frozen=True)
class DenseGlobalEdgeObservation:
    sequence_length: int
    hidden_features: int
    input_tree: tuple
    output_tree: tuple
    lookups: tuple
    norms: tuple
    projections: tuple
    dropout_sites: tuple
    vocabulary_size: int
    output_dtype: torch.dtype
    caller_sha256: str

    batch_size: int = 1

    def __post_init__(self):
        from .dense_dropout import DenseDropoutSite
        from .dense_state import DenseProjectionState
        if (type(self.batch_size) is not int or self.batch_size<=0
                or type(self.sequence_length) is not int or self.sequence_length<=0
                or type(self.hidden_features) is not int or self.hidden_features<=0
                or self.output_dtype not in (torch.bfloat16,torch.float32)
                or type(self.vocabulary_size) is not int or self.vocabulary_size<=0
                or len(self.caller_sha256)!=64
                or any(c not in '0123456789abcdef' for c in self.caller_sha256)
                or not isinstance(self.dropout_sites,tuple)
                or any(not isinstance(site,DenseDropoutSite) for site in self.dropout_sites)
                or len({site.identity for site in self.dropout_sites})!=len(self.dropout_sites)):
            raise ValueError('global observation requires explicit actual geometry, dtype and caller identity')
        if (not isinstance(self.projections,tuple)
                or any(not isinstance(p,DenseProjectionState) for p in self.projections)):
            raise ValueError('global observation requires typed actual canonical projections')
        roles={p.role:p for p in self.projections}
        if len(self.projections)!=2 or set(roles)!={'embedding_in','embedding_out'}:
            raise ValueError('global observation requires distinct actual input/output projection roles')
        used_projection=[]
        used_dropout=[]
        runtime_lookups=[]
        position_lookups=[]
        def width(node):
            if not isinstance(node,tuple) or not node:
                raise ValueError('global input must have an explicit actual expression tree')
            kind=node[0]
            if kind=='lookup' and len(node)==2 and type(node[1]) is int and 0<=node[1]<len(self.lookups):
                _path,weight,indices=self.lookups[node[1]]
                if (weight.requires_grad or weight.device.type!='cpu' or weight.dtype!=torch.bfloat16
                        or weight.ndim!=2 or weight.shape[1]<=0
                        or indices is not None and (indices.dtype!=torch.long or indices.device.type!='cpu')):
                    raise ValueError('global input lookups must be observed frozen CPU BF16 tables')
                if indices is None:
                    runtime_lookups.append(node[1])
                elif self.batch_size!=1:
                    position_lookups.append(node[1])
                return weight.shape[1]
            if kind=='projection' and len(node)==3 and node[1]=='embedding_in':
                p=roles[node[1]]
                if width(node[2])!=p.weight_out_in.shape[1]:
                    raise ValueError('global input projection source geometry differs from its actual role')
                used_projection.append(node[1])
                return p.weight_out_in.shape[0]
            if kind=='add' and len(node)==3:
                a,b=width(node[1]),width(node[2])
                if a!=b:
                    raise ValueError('global input residual operands have different feature widths')
                return a
            if kind=='mul' and len(node)==3:
                import math
                if isinstance(node[2],bool) or not isinstance(node[2],(int,float)) or not math.isfinite(node[2]):
                    raise ValueError('global input scalar is not represented')
                return width(node[1])
            if kind=='reshape' and len(node)==3:
                w=width(node[1])
                import math
                if (not isinstance(node[2],tuple) or any(type(d) is not int or d<=0 for d in node[2])
                        or math.prod(node[2])!=self.batch_size*self.sequence_length*w or node[2][-1]!=w):
                    raise ValueError('global input reshape changes physical token/feature geometry')
                return w
            if kind=='norm' and len(node)==3 and type(node[1]) is int and 0<=node[1]<len(self.norms):
                w=width(node[2])
                _path,weight,bias,epsilon,norm_kind=self.norms[node[1]]
                import math
                if (weight.shape!=(w,) or bias.shape!=weight.shape or weight.requires_grad or bias.requires_grad
                        or weight.device.type!='cpu' or bias.device!=weight.device
                        or weight.dtype!=torch.bfloat16 or bias.dtype!=weight.dtype
                        or not math.isfinite(epsilon) or epsilon<=0 or norm_kind not in ('native','stable')):
                    raise ValueError('global input normalization has unowned affine semantics')
                return w
            if kind=='dropout' and len(node)==3 and type(node[1]) is int and 0<=node[1]<len(self.dropout_sites):
                used_dropout.append(node[1])
                return width(node[2])
            raise ValueError('global input contains unrepresented arithmetic')
        if (width(self.input_tree)!=self.hidden_features or len(runtime_lookups)!=1
                or used_projection!=['embedding_in']
                or sorted(used_dropout)!=list(range(len(self.dropout_sites)))):
            raise ValueError('global input must consume one complete runtime lookup/projection and all dropout sites')
        if self.batch_size!=1:
            if len(position_lookups)!=1 or len(self.lookups)!=2:
                raise ValueError('batched projected input requires a single learned position lookup')
            self.require_batched_positions()
        def output_width(node):
            if node==('decoder_hidden',):
                return self.hidden_features
            if isinstance(node,tuple) and len(node)==3 and node[:2]==('projection','embedding_out'):
                p=roles['embedding_out']
                if node[2]!=('decoder_hidden',) or p.weight_out_in.shape[1]!=self.hidden_features:
                    raise ValueError('global output projection must consume unchanged actual decoder hidden')
                return p.weight_out_in.shape[0]
            raise ValueError('global output contains unrepresented final arithmetic')
        if (not isinstance(self.output_tree,tuple) or self.output_tree[:2]!=('projection','embedding_out') or
                output_width(self.output_tree)!=roles['embedding_out'].weight_out_in.shape[0]):
            raise ValueError('global output must own the actual output projection')

    def provenance(self):
        record=dict(contract='observed_global_projection_callers_v1',sequence_length=self.sequence_length,
            hidden_features=self.hidden_features,input_tree=self.input_tree,output_tree=self.output_tree,
            projection_paths=[(p.role,p.path) for p in self.projections],
            vocabulary_size=self.vocabulary_size,output_dtype=str(self.output_dtype),
            caller_sha256=self.caller_sha256,structural_only=True,native_accepted=False)
        if self.batch_size!=1:
            record['batch_size']=self.batch_size
        return record

    def require_batched_positions(self):
        # NativeDataContract owns the live ordinal positions and ignored
        # right-padding suffix. This is the observed full physical lookup.
        _,weight,indices=next(item for item in self.lookups if item[2] is not None)
        if (indices.shape!=(self.batch_size,self.sequence_length)
                or indices[0,0]<0 or indices[0,0]+self.sequence_length>weight.shape[0]
                or not torch.equal(indices,
                    (torch.arange(self.sequence_length)+indices[0,0]).expand_as(indices))):
            raise ValueError('batched global lookup requires actual shared ordinal indices')


def _replace(view,path,module):
    parent,_,name=path.rpartition('.')
    owner=view.get_submodule(parent) if parent else view
    if name not in owner._modules:
        raise ValueError('global edge is not an actual mapped module path')
    owner._modules[name]=module


class _Projection(nn.Module):
    def __init__(self,trace,projection,seen,dynamic):
        super().__init__()
        self.trace,self.projection,self.seen,self.dynamic=trace,projection,seen,dynamic
    def forward(self,value):
        p=self.projection
        source=self.trace.tags.get(id(value))
        if (source is None or value.ndim!=3 or value.shape[0]!=self.trace.ids.shape[0]
                or self.trace.ids.shape[0]!=1 and value.shape[1]!=self.trace.ids.shape[1]
                or value.dtype!=torch.bfloat16 or value.shape[-1]!=p.weight_out_in.shape[1] or p.role in self.seen):
            raise ValueError('actual global projection has unknown input, geometry or repeated consumer')
        self.seen.add(p.role)
        result=torch.zeros((*value.shape[:-1],p.weight_out_in.shape[0]),dtype=value.dtype)
        self.trace.tag(result,('projection',p.role,source))
        self.dynamic.remember(result,True)
        return result


class _Decoder(nn.Module):
    def __init__(self,trace,canonical,index,prefix,dynamic):
        super().__init__()
        self.trace,self.canonical,self.index,self.prefix=trace,canonical,index,prefix
        self.dynamic=dynamic
    def forward(self,hidden_states,*args,**kwargs):
        if hidden_states.shape!=(*self.trace.ids.shape,self.canonical.architecture.hidden_size):
            raise ValueError('global caller changed actual decoder residual geometry')
        if self.index==0:
            tag=self.trace.tags.get(id(hidden_states))
            if tag is None or self.prefix:
                raise ValueError('global caller has unknown or repeated decoder prefix')
            self.prefix.append(tag)
        result=torch.zeros_like(hidden_states)
        self.trace.tag(result,('decoder_hidden',))
        self.dynamic.remember(result,True)
        return (result,)


class _Head(nn.Module):
    def __init__(self,trace,flow,canonical,outputs,dynamic):
        super().__init__()
        self.trace,self.flow,self.canonical,self.outputs=trace,flow,canonical,outputs
        self.dynamic=dynamic
    def forward(self,value):
        if (value.shape!=(*self.trace.ids.shape,self.canonical.lm_head_weight.shape[1])
                or value.dtype!=torch.bfloat16 or self.outputs):
            raise ValueError('global head has unknown physical geometry or repeated consumer')
        tag=self.trace.tags.get(id(value))
        if tag is None:
            raise ValueError('global head consumes unrepresented output arithmetic')
        self.outputs.append(tag)
        shape=(*self.trace.ids.shape,self.canonical.lm_head_weight.shape[0])
        result=self.flow.tag(torch.zeros(shape,dtype=torch.bfloat16))
        self.dynamic.remember(result,True)
        return result


def observe_dense_global_edges(model,canonical,*,sequence_length,dropout_namespace=None,batch_size=1):
    """Observe prefix, suffix and returned logit dtype without running a decoder."""
    from contextlib import nullcontext
    from peft.tuners.lora.layer import Linear as LoraLinear
    from .dense_dropout import DenseDropoutFrame
    from .dense_external_mask import _LiteralConstants
    if dropout_namespace is not None and (not isinstance(dropout_namespace,str) or not dropout_namespace):
        raise ValueError('global input dropout requires an actual semantic namespace')
    if (type(sequence_length) is not int or sequence_length<=0
            or type(batch_size) is not int or batch_size<=0 or canonical.final_norm is not None
            or canonical.architecture.final_norm or canonical.lm_head_bias is not None
            or {p.role for p in canonical.global_projections}!={'embedding_in','embedding_out'}
            or len(canonical.global_projections)!=2):
        raise ValueError('global caller observation requires actual paired globals and absent final norm')
    if any(isinstance(m,nn.Embedding) and m.max_norm is not None for m in model.modules()):
        raise ValueError('global observation cannot mutate frozen embedding max_norm')
    for p in canonical.global_projections:
        module=model.get_submodule(p.path)
        base=module.get_base_layer()
        if (not isinstance(module,LoraLinear) or getattr(module.forward,'__func__',None) is not LoraLinear.forward
                or not isinstance(base,nn.Linear) or getattr(base.forward,'__func__',None) is not nn.Linear.forward):
            raise ValueError('global observation requires actual standard PEFT Linear projection semantics')
        if (p.source_storage_layout!='out_in' or base.weight.shape!=p.weight_out_in.shape
                or base.weight.data_ptr()!=p.weight_out_in.data_ptr()
                or base.weight.stride()!=p.weight_out_in.stride()):
            raise ValueError('global observation differs from its actual canonical frozen projection')
    head=model.get_output_embeddings()
    if not isinstance(head,nn.Linear) or getattr(head.forward,'__func__',None) is not nn.Linear.forward:
        raise ValueError('global observation requires actual standard frozen vocabulary Linear')
    if (head.weight.requires_grad or head.bias is not None or head.weight.shape!=canonical.lm_head_weight.shape
            or head.weight.data_ptr()!=canonical.lm_head_weight.data_ptr()
            or head.weight.stride()!=canonical.lm_head_weight.stride()):
        raise ValueError('global observation differs from its actual canonical frozen head')
    variants=[]
    for variant in (0,1):
        view=_isolated_modules(model)
        view.train()
        ids=torch.arange(batch_size*sequence_length).reshape(batch_size,sequence_length)
        ids=(ids*variant)%canonical.embedding_weight.shape[0]
        physical_mask=torch.ones_like(ids)
        dynamic=_GlobalControlFlow(view,ids,physical_mask)
        trace=_Observe(view,ids)
        prefix,outputs,seen=[],[],set()
        for p in canonical.global_projections:
            _replace(view,p.path,_Projection(trace,p,seen,dynamic))
        for layer in canonical.mapping.layers:
            _replace(view,layer.path,_Decoder(trace,canonical,layer.index,prefix,dynamic))
        flow=_OutputFlow()
        _replace(view,canonical.mapping.lm_head_path,_Head(trace,flow,canonical,outputs,dynamic))
        norm_hooks=trace.stable_norm_hooks(view)
        dropout=(_ObserveInputDropout(trace,dropout_namespace,DenseDropoutFrame(0,0))
                 if dropout_namespace is not None else nullcontext())
        try:
            with torch.random.fork_rng(devices=[]),torch.no_grad(),trace,dropout,flow,dynamic,_LiteralConstants(dynamic):
                result=view(input_ids=ids,attention_mask=physical_mask,use_cache=False,return_dict=True)
        finally:
            for hook in norm_hooks:
                hook.remove()
        logits=getattr(result,'logits',None)
        if (len(prefix)!=1 or len(outputs)!=1 or seen!={'embedding_in','embedding_out'}
                or not isinstance(logits,torch.Tensor) or id(logits) not in flow.values
                or logits.shape!=(batch_size,sequence_length,canonical.lm_head_weight.shape[0])):
            raise ValueError('global caller did not consume and return every actual observed edge')
        function=(model.get_base_model().forward if hasattr(model,'get_base_model') else model.forward)
        function=inspect.unwrap(getattr(function,'__func__',function))
        caller_sha=hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
        variants.append(DenseGlobalEdgeObservation(sequence_length,canonical.architecture.hidden_size,
            prefix[0],outputs[0],tuple(trace.lookups),tuple(trace.norms),canonical.global_projections,
            tuple(getattr(dropout,'sites',())),canonical.lm_head_weight.shape[0],logits.dtype,caller_sha,batch_size))
    a,b=variants
    if (a.input_tree!=b.input_tree or a.output_tree!=b.output_tree or a.dropout_sites!=b.dropout_sites
            or a.output_dtype!=b.output_dtype or len(a.lookups)!=len(b.lookups) or len(a.norms)!=len(b.norms)):
        raise ValueError('global caller arithmetic depends on runtime token values')
    for left,right in zip(a.lookups,b.lookups,strict=True):
        if left[0]!=right[0] or (left[2] is None)!=(right[2] is None) or (
                left[2] is not None and not torch.equal(left[2],right[2])):
            raise ValueError('global fixed lookup indices depend on runtime token values')
    for left,right in zip(a.norms,b.norms,strict=True):
        if left[0]!=right[0] or left[3:]!=right[3:]:
            raise ValueError('global normalization binding depends on runtime token values')
    return a
