"""Actual per-bucket/per-layer additive-mask producer and consumer observation.

Executes the real TRAINING decoder caller on host with structural block stubs,
never dense projections or an S*S attention probability computation. Every mapped
attention receives a full physical mask; all words are checked in bounded chunks.
Value-dependent mask production/control flow, unknown consumers, skipped layers,
and mutable shared weights fail closed. Tiny consumer probes establish arithmetic
ordering only; they do NOT extrapolate a two-token prefix to a larger geometry.
"""
from dataclasses import replace
import hashlib
import inspect
import math
import marshal
from types import CodeType
import weakref

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_attention_semantics import observe_attention_execution_contract
from .dense_eager_mask import DenseEagerMaskContract
from .dense_input_edges import _isolated_modules


def _tensors(value):
    if isinstance(value,torch.Tensor):
        yield value
    elif isinstance(value,(tuple,list)):
        for item in value:
            yield from _tensors(item)
    elif isinstance(value,dict):
        for item in value.values():
            yield from _tensors(item)


class _FrozenMaskFlow(TorchDispatchMode):
    """Weak value lineage; don't retain every S*H structural intermediate."""
    def __init__(self,model,ids,physical_mask):
        super().__init__()
        self.values={}
        self.shared={p.untyped_storage()._cdata for p in model.parameters()}
        for value in (*model.parameters(),*model.buffers(),ids):
            self.remember(value,True)
        self.remember(physical_mask,False)

    def remember(self,value,dependent,interval=None):
        key=id(value)
        def remove(reference):
            if self.values.get(key,(None,))[0] is reference:
                self.values.pop(key,None)
        self.values[key]=(weakref.ref(value,remove),dependent,interval)

    def info(self,value):
        entry=self.values.get(id(value))
        return entry[1:] if entry is not None and entry[0]() is value else (True,None)

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        inputs=list(_tensors((args,kwargs)))
        if function._schema.is_mutable and any(v.untyped_storage()._cdata in self.shared for v in inputs):
            raise ValueError('external mask observation cannot mutate shared model parameters')
        name=str(function)
        dependent=any(self.info(v)[0] for v in inputs)
        if name=='aten._local_scalar_dense.default' and dependent:
            raise ValueError('external mask caller has value-dependent Python control flow')
        if name in ('aten.ones_like.default','aten.zeros_like.default','aten.full_like.default',
                    'aten.new_zeros.default','aten.new_ones.default','aten.new_full.default'):
            dependent=False  # Shape/dtype/device only, not tensor values.
        interval=None
        if name.startswith('aten.rand.'):
            dependent=True
            interval=(0.,1.)  # Actual uniform RNG, upper bound exclusive.
        if name in ('aten.lt.Scalar','aten.ge.Scalar') and inputs:
            bounds=self.info(inputs[0])[1]
            scalar=args[1] if len(args)>1 else None
            if bounds is not None and isinstance(scalar,(int,float)) and not isinstance(scalar,bool):
                # Prove the common *actual* rand < 0 branch false, not a config
                # field exemption. Positive LayerDrop remains unowned/rejected.
                if scalar<=bounds[0] or scalar>=bounds[1]:
                    dependent=False
        result=function(*args,**kwargs)
        for value in _tensors(result):
            self.remember(value,dependent,interval)
        return result


class _LiteralConstants(TorchFunctionMode):
    def __init__(self,flow):
        super().__init__()
        self.flow=flow

    def __torch_function__(self,function,types,args=(),kwargs=None):
        result=function(*args,**(kwargs or {}))
        if function is torch.tensor:
            def literal(value):
                return (isinstance(value,(int,float,bool)) or
                    isinstance(value,(tuple,list)) and all(literal(item) for item in value))
            data=args[0] if args else (kwargs or {}).get('data')
            if literal(data):
                self.flow.remember(result,False)
        return result


def _full_additive_contract(mask,*,tokens,expected_window,producer_sha256,batch_size=1,key_validity=None):
    if (type(batch_size) is not int or batch_size<=0
            or not isinstance(mask,torch.Tensor) or mask.device.type!='cpu' or mask.requires_grad
            or mask.dtype not in (torch.bfloat16,torch.float32)
            or tuple(mask.shape)!=(batch_size,1,tokens,tokens)):
        raise ValueError('external eager mask requires its full actual-batch CPU physical geometry')
    if key_validity is not None and (not isinstance(key_validity,torch.Tensor)
            or key_validity.dtype!=torch.bool or key_validity.device.type!='cpu'
            or tuple(key_validity.shape)!=(batch_size,tokens)):
        raise ValueError('physical key validity needs a typed CPU batch mask')
    floor=torch.finfo(mask.dtype).min
    matrix=mask.reshape(batch_size,tokens,tokens)
    keys=torch.arange(tokens).unsqueeze(0)
    checksum=hashlib.sha256()
    for example in range(batch_size):
        for start in range(0,tokens,128):
            stop=min(tokens,start+128)
            rows=torch.arange(start,stop).unsqueeze(1)
            allowed=keys<=rows
            if expected_window is not None:
                allowed=allowed & (keys>rows-expected_window)
            if key_validity is not None:
                allowed=allowed & key_validity[example:example+1]
            expected=torch.zeros(stop-start,tokens,dtype=mask.dtype).masked_fill(~allowed,floor)
            actual=matrix[example,start:stop].contiguous()
            # Every example, including signed zeros; never validate only B0
            # and assume a broadcast/per-example mask has equivalent words.
            if not torch.equal(actual.view(torch.uint8),expected.view(torch.uint8)):
                raise ValueError('actual full external mask is not the represented finite-min causal/local band')
            checksum.update(actual.view(torch.uint8).numpy().tobytes())
    return DenseEagerMaskContract(expected_window,tokens,checksum.hexdigest(),floor,
        score_mask_operation='additive_maximum',mask_dtype=mask.dtype,clamp_min=floor,
        producer_sha256=producer_sha256)


class _AdditiveConsumer(TorchDispatchMode):
    def __init__(self,mask):
        super().__init__()
        self.tags={id(mask):'mask'}
        self.retained=[mask]
        self.adds=self.clamps=self.softmax=0
        self.score_dtype=None
        self.pre_mask_scales=self.post_mask_scales=0

    def tag(self,value,role):
        self.tags[id(value)]=role
        self.retained.append(value)

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        name=str(function)
        roles=[self.tags.get(id(value)) for value in _tensors(args)]
        result=function(*args,**kwargs)
        if name in ('aten.bmm.default','aten.mm.default') and self.score_dtype is None:
            self.score_dtype=result.dtype
            self.tag(result,'score')
        elif name in ('aten.add.Tensor','aten.add_.Tensor') and 'score' in roles:
            if (roles.count('score')!=1 or roles.count('mask')!=1 or kwargs.get('alpha',1)!=1
                    or args[0].dtype!=self.score_dtype
                    or torch.promote_types(args[0].dtype,args[1].dtype)!=self.score_dtype
                    or result.dtype!=self.score_dtype or self.adds):
                raise ValueError('external mask consumer needs one actual score-plus-mask addition without score promotion')
            self.adds+=1
            self.tag(result,'added')
        elif name=='aten.maximum.default' and 'added' in roles:
            other=next((value for value in args if isinstance(value,torch.Tensor)
                and self.tags.get(id(value))!='added'),None)
            if (other is None or other.ndim!=0 or other.device.type!='cpu'
                    or float(other)!=torch.finfo(self.score_dtype).min or result.dtype!=self.score_dtype
                    or self.clamps):
                raise ValueError('external mask maximum must retain its actual finite score-dtype floor')
            self.clamps+=1
            self.tag(result,'clamped')
        elif name=='aten._softmax.default':
            if not roles or roles[0] not in ('added','softmax_added','clamped') or self.adds!=1:
                raise ValueError('external eager mask consumer order is not represented additive softmax')
            self.softmax+=1
        elif roles and roles[0] in ('score','mask','added','softmax_added','clamped'):
            safe=name in ('aten.view.default','aten._unsafe_view.default','aten.clone.default',
                'aten.alias.default','aten.detach.default','aten.expand.default')
            if roles[0]=='clamped' and name=='aten._to_copy.default':
                safe=True  # Actual softmax cast is independently observed.
            if roles[0]=='added' and name=='aten._to_copy.default':
                if result.dtype in (torch.bfloat16,torch.float32) and result.dtype!=self.score_dtype:
                    # Own only the independently observed softmax dtype cast.
                    # No scalar/mask arithmetic can follow this new lineage.
                    self.tag(result,'softmax_added')
                    return result
                safe=result.dtype==self.score_dtype
            if roles[0]=='mask' and name=='aten.slice.Tensor':
                dimension=args[1]%args[0].ndim
                start=args[2] if len(args)>2 else 0
                step=args[4] if len(args)>4 else 1
                safe=(start in (0,None) and step==1 and result.shape==args[0].shape)
            if roles[0] in ('score','added') and name in ('aten.mul.Tensor','aten.div.Tensor'):
                scalar=args[1] if len(args)>1 else None
                safe=(isinstance(scalar,(int,float)) and not isinstance(scalar,bool)
                    or isinstance(scalar,torch.Tensor) and scalar.ndim==0 and scalar.device.type=='cpu')
                if safe:
                    if roles[0]=='score':
                        self.pre_mask_scales+=1
                    else:
                        self.post_mask_scales+=1
                # The execution observer separately retains typed positive
                # scalar operations and result dtypes; no aggregate rescale.
            if safe:
                self.tag(result,roles[0])
            else:
                raise ValueError('external eager mask consumer contains unrepresented arithmetic or transforms')
        return result


def observe_additive_attention_mask(attention,mask,*,tokens,expected_window,producer_sha256,batch_size=1,
                                    split_functional=False,key_validity=None,promoted_site=None,
                                    promoted_ordinal=None,**geometry):
    promoted = promoted_site is not None or promoted_ordinal is not None
    if promoted and (split_functional or promoted_site is not None and promoted_ordinal is not None):
        raise ValueError('external attention cannot select two functional probability contracts')
    if key_validity is not None and not (split_functional or promoted):
        raise ValueError('padded mask observation needs its typed functional consumer')
    if geometry.get('cached_position_observation') is not None:
        if batch_size != 1:
            raise ValueError('cached-position mask still requires its original singleton observation')
        from .dense_observed_additive_mask import observe_full_finite_additive_mask
        contract=observe_full_finite_additive_mask(mask,tokens=tokens,expected_window=expected_window,
            producer_sha256=producer_sha256)
        prefix=mask[:,:,:2,:2].clone()
        # This typed consumer observes semantic einsum axes BEFORE its internal
        # bmm/permute lowering. Do not widen the old matmul mask observer's
        # allowed transforms to admit arbitrary score permutations.
        arithmetic=observe_attention_execution_contract(attention,probe_attention_mask=prefix,**geometry)
        arithmetic.requires_bounded_eager()
        _verify_additive_full_geometry(attention,mask,tokens=tokens,**geometry)
        return arithmetic,contract
    contract=_full_additive_contract(mask,tokens=tokens,expected_window=expected_window,
                                    producer_sha256=producer_sha256,batch_size=batch_size,key_validity=key_validity)
    prefix=mask[:,:,:2,:2].clone()
    fused=None
    if promoted:
        from .dense_qkv_observation import observe_fused_qkv_layout
        if set(geometry['projection_attributes'])!={'qkv'}:
            raise ValueError('promoted mask binding needs its original fused QKV caller')
        fused=observe_fused_qkv_layout(attention,projection_attribute=geometry['projection_attributes']['qkv'],
            **{key:geometry[key] for key in ('query_heads','kv_heads','head_dimension','hidden_dimension')},
            batch_size=batch_size)
    observer=_AdditiveConsumer(prefix)
    with observer:
        if split_functional:
            from .dense_bf16_split_position_observation import observe_bf16_split_functional_attention
            arithmetic=observe_bf16_split_functional_attention(attention,batch_size=batch_size,
                probe_attention_mask=prefix,**geometry)
        elif promoted:
            discovery=(promoted_ordinal,(batch_size,geometry['query_heads'],tokens,tokens)
                       ) if promoted_ordinal is not None else None
            arithmetic=observe_attention_execution_contract(attention,probe_attention_mask=prefix,
                _promoted_functional_site=promoted_site,_promoted_functional_geometry=discovery,
                _promoted_fused_layout=fused,**geometry)
            promoted_site=arithmetic.probability_dropout
        else:
            arithmetic=observe_attention_execution_contract(attention,probe_attention_mask=prefix,
                **(dict(_flattened_dropout_batch=batch_size) if batch_size != 1 else {}),**geometry)
    if not promoted:
        arithmetic.requires_bounded_eager()
    if observer.adds!=1 or observer.softmax!=1 or observer.clamps not in (0,1):
        raise ValueError('actual additive eager mask consumer was not fully observed')
    if observer.pre_mask_scales+observer.post_mask_scales!=len(arithmetic.score_scale_operations):
        raise ValueError('actual additive consumer did not retain every score scalar phase')
    if observer.clamps:
        if split_functional or promoted:
            raise ValueError('typed functional probability requires its actual unclamped additive mask')
        if observer.post_mask_scales or arithmetic.score_output_dtype!=contract.mask_dtype:
            raise ValueError('additive maximum requires its qualified same-dtype pre-mask scalar phases')
    else:
        if batch_size != 1 and not (split_functional or promoted):
            raise ValueError('batched additive-only mask needs a represented full consumer')
        contract=replace(contract,score_mask_operation='additive',clamp_min=None,
                         mask_after_phase=observer.pre_mask_scales)
        _verify_additive_full_geometry(attention,mask,tokens=tokens,batch_size=batch_size,
            promoted_site=promoted_site,**geometry)
        if split_functional or promoted:
            arithmetic=replace(arithmetic,eager_mask_provenance=tuple(contract.provenance().items()))
    return arithmetic,contract


def observe_softcap_additive_attention_mask(attention,mask,*,tokens,expected_window,producer_sha256,**geometry):
    """Distinct nonlinear eager consumer; old additive guards are unchanged."""
    from .dense_softcap_attention import observe_softcap_attention_execution_contract
    contract=_full_additive_contract(mask,tokens=tokens,expected_window=expected_window,
        producer_sha256=producer_sha256)
    if contract.mask_dtype!=torch.bfloat16:
        raise ValueError('softcap mask requires its actual BF16 additive storage')
    arithmetic=observe_softcap_attention_execution_contract(attention,
        probe_attention_mask=mask[:,:,:2,:2].clone(),**geometry)
    contract=replace(contract,score_mask_operation='additive',clamp_min=None,
        mask_after_phase=len(arithmetic.score_scale_operations))
    _verify_additive_full_geometry(attention,mask,tokens=tokens,**geometry)
    return arithmetic,contract


def _verify_additive_full_geometry(attention,mask,*,tokens,projection_attributes,
        query_heads,kv_heads,head_dimension,hidden_dimension,rotary_dimension=0,dropout_namespace=None,
        position_observation=None,cached_position_observation=None,batch_size=1,promoted_site=None):
    """Metadata-only full consumer, NOT a huge real attention allocation.

    The real two-token call proves arithmetic/order. The real whole mask proves
    its words. This separate full-shape execution rejects hardcoded two-token
    consumers: FakeTensor has no S*S storage or model/projection computation.
    Clone module state and replace parameters with fake private objects, so
    metadata execution cannot assign through original shared Parameter.data.
    Unknown data-dependent branches fail closed; no inference from family names.
    New additive-only path only; qualified where/add-maximum paths unchanged.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    from contextlib import nullcontext
    dtype=torch.bfloat16 if promoted_site is None else torch.float32
    class ShapeProjection(nn.Module):
        def __init__(self,width):
            super().__init__()
            self.width=width
        def forward(self,value):
            return torch.ones((*value.shape[:-1],self.width),dtype=dtype,device=value.device)
    class ProbabilityObserved(BaseException):
        pass
    class ProbabilityGeometry(TorchFunctionMode):
        def __torch_function__(self,function,types,args=(),kwargs=None):
            kwargs=kwargs or {}
            if function is torch.nn.functional.dropout:
                value=kwargs.get('input',args[0] if args else None)
                probability=kwargs.get('p',args[1] if len(args)>1 else .5)
                training=kwargs.get('training',args[2] if len(args)>2 else True)
                inplace=kwargs.get('inplace',args[3] if len(args)>3 else False)
                if (value is None or tuple(value.shape)!=promoted_site.shape or value.dtype!=dtype
                        or probability!=promoted_site.probability or not training or inplace):
                    raise ValueError('actual full-rank promoted probability differs from its site')
                raise ProbabilityObserved()
            return function(*args,**kwargs)
    try:
        with torch.random.fork_rng(devices=[]),torch.no_grad(),FakeTensorMode(allow_non_fake_inputs=True) as fake:
            view=_isolated_modules(attention)
            view.train()
            parameters={}
            for module in view.modules():
                private={}
                for name,value in module._parameters.items():
                    if value is not None and id(value) not in parameters:
                        parameters[id(value)]=nn.Parameter(fake.from_tensor(value),requires_grad=value.requires_grad)
                    private[name]=None if value is None else parameters[id(value)]
                module._parameters=private
            for role,attribute in projection_attributes.items():
                parent,_,name=attribute.rpartition('.')
                owner=view.get_submodule(parent) if parent else view
                width=((query_heads+2*kv_heads)*head_dimension if role=='qkv' else
                       (query_heads if role=='q' else kv_heads)*head_dimension)
                owner._modules[name]=ShapeProjection(width)
            values=dict(hidden_states=torch.zeros(batch_size,tokens,hidden_dimension,dtype=torch.bfloat16),
                attention_mask=fake.from_tensor(mask),residual=torch.zeros(batch_size,tokens,hidden_dimension,dtype=torch.bfloat16),
                head_mask=None,layer_head_mask=None,layer_past=None,past_key_value=None,past_key_values=None,
                output_attentions=False,use_cache=False,key_value_states=None,
                cache_position=torch.arange(tokens),position_ids=torch.arange(tokens).expand(batch_size,tokens),
                position_embeddings=(torch.ones(batch_size,tokens,rotary_dimension,dtype=torch.bfloat16),
                                     torch.zeros(batch_size,tokens,rotary_dimension,dtype=torch.bfloat16)))
            signature=inspect.signature(view.forward)
            missing=[name for name,p in signature.parameters.items()
                if p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL,p.VAR_KEYWORD)
                and name not in values]
            if missing:
                raise ValueError('unrepresented full additive consumer inputs')
            with (nullcontext() if promoted_site is None else ProbabilityGeometry()):
                output=view(**{name:values[name] for name in signature.parameters if name in values})
            if promoted_site is not None:
                raise ValueError('actual full-rank promoted probability site was not reached')
            output=output[0] if isinstance(output,tuple) else output
            if (not isinstance(output,torch.Tensor) or tuple(output.shape)!=(batch_size,tokens,hidden_dimension)
                    or output.dtype!=torch.bfloat16):
                raise ValueError('full additive consumer output differs from its physical projection geometry')
    except ProbabilityObserved:
        return
    except Exception as error:
        raise ValueError('actual full additive consumer geometry is not represented') from error


class _AllMasksObserved(BaseException):
    pass


def _producer_code_identity(code):
    # Dynamic/custom modules can be loaded from a fresh private cache at every
    # checkpoint boundary. co_filename is deployment location, not executable
    # semantics. Normalize it recursively (including comprehensions/closures),
    # retaining bytecode, constants, names, flags, line tables and wrapper code.
    # Never mutate the actual installed callable or its source/cache files.
    return code.replace(co_filename='<external-mask-producer>',co_consts=tuple(
        _producer_code_identity(value) if isinstance(value,CodeType) else value
        for value in code.co_consts))


def _producer_identity(model,canonical):
    # Exact installed callables, not model-name routing. Geometry is recorded
    # separately so bucket-private masks can share frozen projection weights.
    digest=hashlib.sha256()
    paths={canonical.mapping.decoder_path,*[layer.path for layer in canonical.mapping.layers]}
    for path,module in model.named_modules():
        if path not in paths and path and not any(parent.startswith(path+'.') for parent in paths):
            continue
        digest.update(path.encode())
        function=getattr(module.forward,'__func__',module.forward)
        seen=set()
        while function is not None and id(function) not in seen:
            seen.add(id(function))
            code=getattr(function,'__code__',None)
            if code is None:
                raise ValueError('external mask producer callable identity is not inspectable')
            digest.update(marshal.dumps(_producer_code_identity(code)))
            function=getattr(function,'__wrapped__',None)
    return digest.hexdigest()


class _MaskBlockProbe(nn.Module):
    def __getattr__(self,name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            # The ACTUAL decoder can select a mask using immutable block
            # metadata. Preserve the cloned block's scalar/string field,
            # without inferring a layer type from config or exposing evolving
            # tensors/modules as a hidden structural fallback.
            view=super().__getattr__('view')
            value=getattr(view,name)
            if value is None or type(value) in (str,int,float,bool):
                return value
            raise AttributeError(f'unrepresented structural block metadata: {name}')

    def __init__(self,model,mapping,canonical,flow,results,producer,tokens,dropout_controller,batch_size,
                 *,split_functional=False,key_validity=None,promoted_site=None,discover_promoted=False):
        super().__init__()
        from .dense_block_observation import _build_dense_block_probe,_Norm,_Attention,_MLP,_MLPUp,_MLPDown
        functional=split_functional or promoted_site is not None or discover_promoted
        trained_dropout=dropout_controller is not None or functional
        namespace=f'decoder.layer.{mapping.index}.block' if trained_dropout else None
        self.flow,self.results,self.mapping,self.tokens=flow,results,mapping,tokens
        self.batch_size=batch_size
        self.last=mapping.index==len(canonical.mapping.layers)-1
        original=model.get_submodule(mapping.attention_path)
        descriptor=canonical.architecture.for_layer(mapping.index)
        geometry=dict(projection_attributes={p.role:p.path.removeprefix(mapping.attention_path+'.')
            for p in mapping.projections if p.role in ('q','k','v','qkv')},
            query_heads=descriptor.attention_heads,kv_heads=descriptor.kv_heads,
            head_dimension=descriptor.head_dimension,hidden_dimension=descriptor.hidden_size,
            rotary_dimension=descriptor.rope.rotary_dimension,
            dropout_namespace=f'decoder.layer.{mapping.index}.attention' if trained_dropout else None)
        from .dense_interleaved_position_observation import observe_mapped_interleaved_position
        from .dense_cached_split_position_observation import observe_mapped_cached_split_position
        cached=observe_mapped_cached_split_position(model,canonical,layer=mapping.index,tokens=tokens)
        attention_return=None
        if cached is not None:
            from .dense_attention_return_observation import observe_dense_attention_return
            attention_return=observe_dense_attention_return(model,mapping,hidden_features=descriptor.hidden_size,
                rotary_dimension=descriptor.rope.rotary_dimension)
        four_boundary=descriptor.block_norm_placement=='pre_post_norm'
        if four_boundary:
            if namespace is not None or attention_return is not None or batch_size != 1:
                raise ValueError('four-boundary mask probe does not own dropout or alternate attention returns')
            from contextlib import nullcontext
            from .dense_pre_post_norm_observation import build_dense_pre_post_norm_probe,_Norm as _FourNorm,_Branch
            self.view,self.trace=build_dense_pre_post_norm_probe(model,mapping,
                hidden_features=descriptor.hidden_size,tokens=tokens)
            self.dropout=nullcontext()
            dynamic_types=(_FourNorm,_Branch)
        else:
            self.view,self.trace,self.dropout=_build_dense_block_probe(model,mapping,dropout_namespace=namespace,
                attention_return_contract=attention_return)
            dynamic_types=(_Norm,_Attention,_MLP,_MLPUp,_MLPDown)
        position=(None if cached is not None else
            observe_mapped_interleaved_position(model,canonical,layer=mapping.index,tokens=tokens))
        if functional and (four_boundary or position is not None or cached is not None):
            raise ValueError('functional probability mask needs its represented position caller')
        if position is not None:
            geometry['position_observation']=position
        if cached is not None:
            geometry['cached_position_observation']=cached
        expected_window=descriptor.attention_window if mapping.index in descriptor.local_attention_layers else None
        def capture(_module,args,kwargs):
            mask=kwargs.get('attention_mask')
            if mask is None or flow.info(mask)[0]:
                raise ValueError('actual external mask depends on values or was not passed to attention')
            consumer=observe_softcap_additive_attention_mask if four_boundary else observe_additive_attention_mask
            if four_boundary:
                self.trace.suspended=True
            if functional:
                self.dropout.suspended=True
            try:
                observed=consumer(original,mask,tokens=tokens,
                    expected_window=expected_window,producer_sha256=producer,
                    **(dict(batch_size=batch_size) if batch_size != 1 else {}),
                    **(dict(split_functional=split_functional,key_validity=key_validity,
                        promoted_site=promoted_site,promoted_ordinal=mapping.index if discover_promoted else None)
                        if functional else {}),**geometry)
            finally:
                if four_boundary:
                    self.trace.suspended=False
                if functional:
                    self.dropout.suspended=False
            if mapping.index in results:
                raise ValueError('external mask caller visits a mapped layer more than once')
            results[mapping.index]=observed
        attention=self.view.get_submodule(mapping.attention_path.removeprefix(mapping.path+'.'))
        attention.register_forward_pre_hook(capture,with_kwargs=True)
        # Structural zeros stand for dynamic actual activation values. Do not
        # let a producer become "static" merely because stubs returned zeros.
        def dynamic(_module,args,kwargs,result):
            for value in _tensors(result):
                flow.remember(value,True)
        for module in self.view.modules():
            if isinstance(module,dynamic_types):
                module.register_forward_hook(dynamic,with_kwargs=True)

    def forward(self,*args,**kwargs):
        values=inspect.signature(self.view.forward).bind_partial(*args,**kwargs).arguments
        source=values.get('hidden_states')
        if not isinstance(source,torch.Tensor) or tuple(source.shape)[:2]!=(self.batch_size,self.tokens):
            raise ValueError('external mask root block receives a different physical sequence')
        self.trace.tags.clear()
        self.trace.retained.clear()
        self.trace.tagged(source,('input',))
        with self.trace,self.dropout:
            output=self.view(*args,**kwargs)
        self.trace.tags.clear()
        self.trace.retained.clear()
        if self.last:
            raise _AllMasksObserved()
        return output


def observe_dense_external_masks(model,canonical,*,tokens,dropout_controller=None,batch_size=1,
                                 split_functional=False,key_validity=None,promoted_sites=None,discover_promoted=False):
    """All actual mapped training consumers at one COMPLETE physical geometry."""
    if (type(tokens) is not int or tokens<2 or type(batch_size) is not int or batch_size<1
            or canonical.global_projections or type(split_functional) is not bool or type(discover_promoted) is not bool
            or (split_functional and batch_size == 1)):
        raise ValueError('external mask observation requires owned dense physical geometry')
    if any(isinstance(module,nn.Embedding) and module.max_norm is not None for module in model.modules()):
        raise ValueError('external mask observation does not own mutating embedding max_norm')
    if discover_promoted and (split_functional or promoted_sites is not None):
        raise ValueError('promoted mask discovery cannot borrow a different probability authority')
    if promoted_sites is not None and (split_functional or set(promoted_sites)!=
            {layer.index for layer in canonical.mapping.layers}):
        raise ValueError('promoted mask observation requires one typed site for every mapped layer')
    if key_validity is not None and not (split_functional or promoted_sites is not None or discover_promoted):
        raise ValueError('padded mask observation needs its typed functional consumer')
    producer=_producer_identity(model,canonical)
    variants=[]
    for variant in (0,1):
        view=_isolated_modules(model)
        view.train()
        ids=(torch.arange(batch_size*tokens).reshape(batch_size,tokens)*variant)%canonical.embedding_weight.shape[0]
        physical_mask=torch.ones_like(ids) if key_validity is None else key_validity.to(torch.int64)
        flow=_FrozenMaskFlow(view,ids,physical_mask)
        results={}
        for mapping in canonical.mapping.layers:
            parent,_,attribute=mapping.path.rpartition('.')
            owner=view.get_submodule(parent) if parent else view
            owner._modules[attribute]=_MaskBlockProbe(model,mapping,canonical,flow,results,
                producer,tokens,dropout_controller,batch_size,split_functional=split_functional,
                key_validity=key_validity,promoted_site=None if promoted_sites is None else promoted_sites[mapping.index],
                discover_promoted=discover_promoted)
        try:
            with torch.random.fork_rng(devices=[]),torch.no_grad(),flow,_LiteralConstants(flow):
                view(input_ids=ids,attention_mask=physical_mask,use_cache=False)
        except _AllMasksObserved:
            pass
        if set(results)!=set(range(len(canonical.mapping.layers))):
            raise ValueError('actual external mask caller skipped or failed to reach mapped layers')
        variants.append(results)
        del view,flow
    if variants[0]!=variants[1]:
        raise ValueError('actual external mask production/consumption is token-value dependent')
    return variants[0]
