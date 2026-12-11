"""Actual frozen-table/interleaved caller discovery, NOT native admission.

Observe a tiny isolated attention call before its first score matmul. Raw table
attributes are selected by actual index/split/helper dataflow, not their name or
the model family. Actual helper forward and CPU adjoint are checked separately.
No original parameters, buffers, flags, RNG or Python profile hook are changed.
This does not own the rest of attention, arbitrary position IDs or table growth.
"""
from dataclasses import dataclass
import hashlib
import inspect
import sys
from types import FunctionType

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules
from .dense_qkv import FusedQKVLayout


class _ScoreReached(BaseException):
    pass


def _words_equal(left,right):
    return (left.shape==right.shape and left.dtype==right.dtype
        and torch.equal(left.contiguous().view(torch.uint8),right.contiguous().view(torch.uint8)))


def _rotate(value):
    return torch.stack((-value[...,1::2],value[...,::2]),-1).flatten(-2)


@dataclass(frozen=True)
class InterleavedPositionObservation:
    table: torch.Tensor
    source_attribute: str
    helper_code_sha256: str
    head_dimension: int
    rotary_dimension: int
    split_prefix_tail: bool
    observed_tokens: int
    query_heads: int
    kv_heads: int

    def tables(self,tokens):
        if type(tokens) is not int or not 0<tokens<=self.table.shape[0]:
            raise ValueError('actual frozen position-table context ceiling cannot be extrapolated')
        selected=self.table[:tokens].unsqueeze(0)
        sine,cosine=selected.split(self.rotary_dimension//2,-1)
        return sine.contiguous(),cosine.contiguous()

    def provenance(self):
        return dict(contract='actual_interleaved_bf16_input_fp32_table_caller_v1',
            source_attribute=self.source_attribute,helper_code_sha256=self.helper_code_sha256,
            table_sha256=hashlib.sha256(self.table.numpy().tobytes()).hexdigest(),
            context_ceiling=self.table.shape[0],observed_tokens=self.observed_tokens,
            head_dimension=self.head_dimension,rotary_dimension=self.rotary_dimension,
            query_heads=self.query_heads,kv_heads=self.kv_heads,
            split_prefix_tail=self.split_prefix_tail,native_accepted=False,
            scope='actual tiny caller/table and CPU helper adjoint, not complete model/native admission')


class _Tables(TorchDispatchMode):
    def __init__(self,tables,positions):
        super().__init__()
        self.tags={id(value):(name,0,value.shape[1]) for name,value in tables.items()}
        self.retained=list(tables.values())
        self.positions=positions
        self.calls=[]
        self.frames={}
        self.concatenated=set()

    def tag(self,value,tag):
        self.tags[id(value)]=tag
        self.retained.append(value)

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        result=function(*args,**(kwargs or {}))
        name=str(function)
        tag=self.tags.get(id(args[0])) if args and isinstance(args[0],torch.Tensor) else None
        if name=='aten.index.Tensor' and tag is not None:
            indices=args[1]
            if len(indices)!=1 or not torch.equal(indices[0],self.positions):
                raise ValueError('position table indexing differs from actual contiguous B1 positions')
            self.tag(result,tag)
        elif name=='aten.split.Tensor' and tag is not None:
            dimension=(args[2] if len(args)>2 else 0)%args[0].ndim
            width=tag[2]-tag[1]
            if dimension!=args[0].ndim-1 or args[1]!=width//2 or len(result)!=2:
                raise ValueError('position table must split into actual sine/cosine halves')
            for index,value in enumerate(result):
                self.tag(value,(tag[0],tag[1]+index*width//2,tag[1]+(index+1)*width//2))
        elif name=='aten.cat.default':
            operands=args[0]
            dimension=(args[1] if len(args)>1 else 0)%result.ndim
            if len(operands)==2 and dimension==result.ndim-1:
                for index,call in enumerate(self.calls):
                    if operands[0] is call['output']:
                        self.concatenated.add(index)
        return result

    def profile(self,frame,event,arg):
        if event=='call' and frame.f_code.co_argcount==3:
            values=[frame.f_locals.get(name) for name in frame.f_code.co_varnames[:3]]
            value,sine,cosine=values
            st,ct=self.tags.get(id(sine)),self.tags.get(id(cosine))
            if (isinstance(value,torch.Tensor) and value.ndim==4 and value.dtype==torch.bfloat16
                    and st is not None and ct is not None and st[0]==ct[0]
                    and st[1]==0 and st[2]==ct[1] and ct[2]==2*st[2]
                    and isinstance(sine,torch.Tensor) and isinstance(cosine,torch.Tensor)
                    and sine.dtype==cosine.dtype==torch.float32):
                matches=[fn for fn in frame.f_globals.values() if isinstance(fn,FunctionType)
                    and fn.__code__ is frame.f_code]
                if not matches:
                    raise ValueError('actual position helper callable could not be retained for adjoint validation')
                self.frames[id(frame)]=dict(value=value,sine=sine,cosine=cosine,
                    table_name=st[0],helper=matches[0],code=frame.f_code)
        elif event=='return' and id(frame) in self.frames:
            call=self.frames.pop(id(frame))
            if not isinstance(arg,torch.Tensor):
                raise ValueError('actual position helper did not return a tensor')
            call['output']=arg
            self.calls.append(call)


class _FirstScore(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.query=self.key=None

    def __torch_function__(self,function,types,args=(),kwargs=None):
        # Intercept the real high-level score before bundled Torch's 4D
        # matmul-to-einsum override. This does NOT relax its lineage elsewhere.
        if function is torch.matmul and len(args)>=2 and args[0].ndim==args[1].ndim==4:
            self.query,self.key=args[0],args[1].transpose(-1,-2)
            raise _ScoreReached()
        return function(*args,**(kwargs or {}))


class _Projection(nn.Module):
    def __init__(self,value):
        super().__init__()
        self.value=value

    def forward(self,hidden):
        if hidden.shape[:2]!=self.value.shape[:2]:
            raise ValueError('actual projection caller changed the observed token geometry')
        return self.value


def observe_interleaved_position(attention,*,projection_attribute,fused_layout,
        tokens,hidden_dimension,rotary_dimension):
    """Bounded CPU actual-caller observation, still not public/native permission."""
    if (not isinstance(fused_layout,FusedQKVLayout) or not projection_attribute or '.' in projection_attribute
            or type(tokens) is not int or tokens<=0 or type(hidden_dimension) is not int or hidden_dimension<=0
            or type(rotary_dimension) is not int or rotary_dimension<=0 or rotary_dimension%2
            or rotary_dimension>fused_layout.head_dimension):
        raise ValueError('interleaved observation requires explicit mapped geometry/projection/layout')
    if sys.getprofile() is not None:
        raise ValueError('position observation must not replace an existing Python profiler')
    view=_isolated_modules(attention)
    view.train()
    tables={}
    for name,value in vars(view).items():
        if (isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.dtype==torch.float32
                and value.ndim==2 and value.shape[1]==rotary_dimension and value.shape[0]>=tokens
                and not value.requires_grad):
            # Clone only a potential frozen positional table, never a model
            # weight. In-place custom table mutations cannot reach originals.
            tables[name]=value.detach().clone()
            setattr(view,name,tables[name])
    if not tables or projection_attribute not in view._modules:
        raise ValueError('no actual frozen FP32 table/mapped projection available')
    if any(not torch.isfinite(table).all() for table in tables.values()):
        raise ValueError('frozen positional table contains nonfinite values')
    generator=torch.Generator().manual_seed(6101)
    fused=torch.randn(1,tokens,fused_layout.output_width,dtype=torch.bfloat16,generator=generator)
    view._modules[projection_attribute]=_Projection(fused)
    positions=torch.arange(tokens).reshape(1,-1)
    observer=_Tables(tables,positions)
    score=_FirstScore()
    values=dict(hidden_states=torch.zeros(1,tokens,hidden_dimension,dtype=torch.bfloat16),
        position_ids=positions,attention_mask=None,head_mask=None,layer_head_mask=None,
        layer_past=None,past_key_value=None,past_key_values=None,use_cache=False,
        output_attentions=False,cache_position=torch.arange(tokens))
    signature=inspect.signature(view.forward)
    if any(p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL,p.VAR_KEYWORD)
            and name not in values for name,p in signature.parameters.items()):
        raise ValueError('actual position caller has unrepresented required inputs')
    try:
        with torch.random.fork_rng(devices=[]),torch.no_grad(),observer,score:
            sys.setprofile(observer.profile)
            try:
                view(**{name:values[name] for name in signature.parameters if name in values})
            except _ScoreReached:
                pass
            finally:
                sys.setprofile(None)
    finally:
        sys.setprofile(None)
    if score.query is None or len(observer.calls)!=2:
        raise ValueError('actual caller must consume two observed interleaved helpers before score matmul')
    q,k,_=fused_layout.split(fused)
    results=[]
    helper_hashes=set()
    for source in (q,k):
        matches=[(index,call) for index,call in enumerate(observer.calls)
            if _words_equal(call['value'],source[...,:rotary_dimension])]
        if len(matches)!=1:
            raise ValueError('actual position helper input differs from mapped Q/K prefix')
        index,call=matches[0]
        sine=call['sine'].repeat_interleave(2,-1).unsqueeze(2)
        cosine=call['cosine'].repeat_interleave(2,-1).unsqueeze(2)
        expected=source[...,:rotary_dimension]*cosine+_rotate(source[...,:rotary_dimension])*sine
        if not _words_equal(expected,call['output']):
            raise ValueError('actual helper is not the declared adjacent BF16/FP32 arithmetic')
        # Real CPU helper adjoint, not a name/forward-shape inference. Avoid
        # the separately disproven compiled strided-slice-autograd oracle.
        probe=call['value'].detach().clone().requires_grad_()
        gradient=torch.randn(expected.shape,dtype=torch.float32,generator=generator)
        output=call['helper'](probe,call['sine'],call['cosine'])
        actual,=torch.autograd.grad(output,probe,gradient)
        s=(gradient*sine).to(torch.bfloat16)
        inverse=torch.stack((s[...,1::2],-s[...,::2]),-1).flatten(-2)
        manual=(gradient*cosine).to(torch.bfloat16)+(inverse+torch.zeros_like(inverse))
        if not _words_equal(actual,manual):
            raise ValueError('actual helper adjoint differs from per-product BF16 inverse-pair contract')
        split=index in observer.concatenated
        if not split and rotary_dimension!=fused_layout.head_dimension:
            raise ValueError('partial rotary lacks its actual prefix/tail concat')
        results.append((torch.cat((expected,source[...,rotary_dimension:]),-1) if split else expected).transpose(1,2))
        helper_hashes.add(hashlib.sha256(call['code'].co_code+
            inspect.getsource(call['helper']).encode()).hexdigest())
    if not _words_equal(results[0],score.query) or not _words_equal(results[1],score.key):
        raise ValueError('actual post-position score operands contain unrepresented transformations')
    attributes={c['table_name'] for c in observer.calls}
    splits={i in observer.concatenated for i in range(2)}
    if len(attributes)!=1 or len(splits)!=1 or len(helper_hashes)!=1:
        raise ValueError('Q/K position helpers/tables/slice contracts must agree')
    attribute,=attributes
    return InterleavedPositionObservation(tables[attribute],attribute,next(iter(helper_hashes)),
        fused_layout.head_dimension,rotary_dimension,next(iter(splits)),tokens,
        fused_layout.query_heads,fused_layout.kv_heads)


def observe_mapped_interleaved_position(model,canonical,*,layer,tokens,fused_layout=None):
    """Actual inline position owner when the split-half interface is absent.

    None means no RoPE or the existing split-half owner; it is never permission
    to ignore an unfamiliar rotary consumer. Other consumers must be observed
    completely here or raise before execution/allocation.
    """
    from .dense_position import observes_split_half_pairing
    from .dense_qkv_observation import observe_fused_qkv_layout
    descriptor=canonical.architecture.for_layer(layer)
    if not descriptor.rope.uses_rope:
        return None
    mapping=canonical.mapping.layers[layer]
    attention=model.get_submodule(mapping.attention_path)
    if observes_split_half_pairing(attention,rotary_dimension=descriptor.rope.rotary_dimension):
        return None
    projection=mapping.projection('qkv')
    attribute=projection.path.removeprefix(mapping.attention_path+'.')
    if fused_layout is None:
        observed=observe_fused_qkv_layout(attention,projection_attribute=attribute,
            query_heads=descriptor.attention_heads,kv_heads=descriptor.kv_heads,
            head_dimension=descriptor.head_dimension,hidden_dimension=descriptor.hidden_size,
            rotary_dimension=descriptor.rope.rotary_dimension)
        if observed.layout is None:
            raise ValueError(observed.reason)
        fused_layout=observed.layout
    return observe_interleaved_position(attention,projection_attribute=attribute,
        fused_layout=fused_layout,tokens=tokens,hidden_dimension=descriptor.hidden_size,
        rotary_dimension=descriptor.rope.rotary_dimension)
