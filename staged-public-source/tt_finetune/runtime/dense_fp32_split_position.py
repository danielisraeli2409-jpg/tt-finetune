"""Observed full-width split-half RoPE with FP32 tables and BF16 output.

Distinct position owner only; no Flash/softmax algorithm or legacy BF16 rotary
change. The actual helper and its input derivative are observed before use.
Native independent numerical qualification remains pending.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


def _words(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.detach().contiguous().view(torch.uint8),b.detach().contiguous().view(torch.uint8))


def _forward(value,cosine,sine):
    half=value.shape[-1]//2
    rotated=torch.cat((-value[... ,half:],value[..., :half]),-1)
    return (value*cosine.unsqueeze(1)+rotated*sine.unsqueeze(1)).bfloat16()


def _backward(gradient,cosine,sine):
    # MulBackward casts EACH FP32 table product to the BF16 source dtype.
    # SliceBackward then zero-expands/adds the two rotated branches BEFORE
    # accumulation into the direct multiplication edge.
    half=gradient.shape[-1]//2
    sine_term=(gradient.float()*sine.unsqueeze(1)).bfloat16()
    rotated=(F.pad(sine_term[...,half:],(0,half))+
             F.pad(-sine_term[...,:half],(half,0)))
    direct=(gradient.float()*cosine.unsqueeze(1)).bfloat16()
    return direct+rotated


class _PositionOps(TorchDispatchMode):
    allowed={'aten.slice.Tensor','aten.neg.default','aten.cat.default','aten.unsqueeze.default',
             'aten.mul.Tensor','aten.add.Tensor','aten._to_copy.default'}

    def __init__(self):
        super().__init__()
        self.ops=[]

    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        if str(op) not in self.allowed or op._schema.is_mutable:
            raise ValueError('unrepresented FP32 split position helper operation: '+str(op))
        result=op(*args,**(kwargs or {}))
        self.ops.append((str(op),str(result.dtype)))
        return result


@dataclass(frozen=True)
class FP32SplitPositionContract:
    head_dimension: int
    helper_sha256: str
    operators: tuple

    def provenance(self):
        return dict(contract='observed_full_split_half_fp32_tables_bf16_cast_v1',
            head_dimension=self.head_dimension,helper_sha256=self.helper_sha256,
            operators=self.operators,table_dtype='torch.float32',output_dtype='torch.bfloat16',
            derivative='FP32_products_each_cast_BF16_then_rotated_slice_add_then_direct_add',
            native_numerical_accepted=False)


def observe_fp32_split_position(attention,*,head_dimension,rotary_dimension):
    if head_dimension!=rotary_dimension or type(head_dimension) is not int or head_dimension<=0 or head_dimension%32:
        raise NotImplementedError('FP32 split position owns actual full-width tiled heads only')
    function=inspect.unwrap(getattr(attention.forward,'__func__',attention.forward))
    helper=getattr(function,'__globals__',{}).get('apply_rotary_pos_emb')
    if not callable(helper):
        raise ValueError('actual FP32 split position helper is not observable')
    records=[]
    with torch.random.fork_rng(devices=[]):
        for sequence in (2,3):
            generator=torch.Generator().manual_seed(337+sequence)
            q=torch.randn(1,2,sequence,head_dimension,generator=generator,dtype=torch.bfloat16).requires_grad_()
            k=torch.randn_like(q).requires_grad_()
            q.data[...,0]=-0.0
            cosine=torch.randn(1,sequence,head_dimension,generator=generator)
            sine=torch.randn(cosine.shape,generator=generator)
            cosine[:,0]=1.0
            sine[:,0]=0.0
            originals=[value.detach().clone() for value in (q,k,cosine,sine)]
            trace=_PositionOps()
            with torch.enable_grad(),trace:
                actual=helper(q,k,cosine,sine)
            if not isinstance(actual,tuple) or len(actual)!=2:
                raise ValueError('FP32 split position must return actual Q/K pair')
            for source,output in zip((q,k),actual):
                if not _words(output,_forward(source,cosine,sine)):
                    raise ValueError('actual helper differs from FP32 split output/cast contract')
                gradient=torch.randn(source.shape,generator=generator,dtype=source.dtype)
                gradient[...,1]=-0.0
                expected,=torch.autograd.grad(output,source,gradient)
                if not _words(expected,_backward(gradient,cosine,sine)):
                    raise ValueError('actual helper differs from FP32 split input derivative contract')
            if not all(_words(a,b) for a,b in zip((q,k,cosine,sine),originals)):
                raise ValueError('actual position helper mutates frozen/input operands')
            records.append(tuple(trace.ops))
    if records[0]!=records[1]:
        raise ValueError('FP32 split helper changes its arithmetic across sequence probes')
    return FP32SplitPositionContract(head_dimension,
        hashlib.sha256(inspect.getsource(helper).encode()).hexdigest(),records[0])


class DenseFP32SplitRope:
    def __init__(self,cosine,sine,*,contract,device,destinations):
        if (not isinstance(contract,FP32SplitPositionContract) or cosine.device.type!='cpu'
                or sine.device!=cosine.device or cosine.dtype!=torch.float32 or sine.dtype!=cosine.dtype
                or cosine.ndim!=3 or cosine.shape!=sine.shape or cosine.shape[0]!=1
                or cosine.shape[-1]!=contract.head_dimension):
            raise ValueError('FP32 split owner needs its actual frozen table/typed helper contract')
        self.device,self.destinations=torch.device(device),destinations
        if self.device!=destinations.device or self.device.type not in ('cpu','xla'):
            raise ValueError('FP32 split position destinations differ from execution device')
        self.contract=contract
        self.sequence=cosine.shape[1]
        self.head_dimension=self.rotary_dimension=contract.head_dimension
        from .segmented_resident_engine import stream_initialized_input

        self.cosine = stream_initialized_input("dense.fp32_split_rope.cosine", cosine, self.device)
        self.sine = stream_initialized_input("dense.fp32_split_rope.sine", sine, self.device)
        sign=torch.ones(self.head_dimension,dtype=torch.float32)
        sign[:self.head_dimension//2]=-1
        self.sign = stream_initialized_input("dense.fp32_split_rope.sign",
                                             sign.reshape(1,1,1,-1), self.device)

    def bind_dynamic_tables(self,cosine,sine):
        if (cosine.device!=self.device or sine.device!=self.device
                or cosine.dtype!=torch.float32 or sine.dtype!=cosine.dtype
                or cosine.ndim!=3 or cosine.shape[0]<1
                or tuple(cosine.shape[1:])!=(self.sequence,self.head_dimension)
                or sine.shape!=cosine.shape):
            raise ValueError('Dynamic FP32 split tables differ from the actual source precision/geometry')
        self.cosine,self.sine=cosine,sine

    @property
    def tensors(self):
        return self.cosine,self.sine,self.sign

    def rebind(self,mapping):
        self.cosine,self.sine,self.sign=(mapping[id(v)] for v in self.tensors)

    def _check(self,value):
        if (value.ndim!=4 or value.shape[0]<=0 or value.shape[2:]!=(self.sequence,self.head_dimension)
                or value.dtype!=torch.bfloat16 or value.device!=self.device):
            raise ValueError('FP32 split position needs its actual BF16 heads-major operand')

    def _widen(self,value,name):
        if self.device.type=='cpu':return value.float()
        from tt_finetune.kernels.tt_lang_bf16_widen import build_bf16_widen
        rows=value.shape[0]*value.shape[1]*self.sequence
        widened=build_bf16_widen(rows=rows,columns=self.head_dimension)(value.reshape(rows,self.head_dimension),
            self.destinations.buffer('fp32_split.'+name,(rows,self.head_dimension),torch.float32))
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves((widened,),allow_materialized_aliases=True)[0].reshape_as(value)

    def _permuted(self,value,name):
        half=self.head_dimension//2
        order=tuple(range(half,self.head_dimension))+tuple(range(half))
        if self.device.type=='cpu':return value[...,order]
        from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
        rows=value.shape[0]*value.shape[1]*self.sequence
        output=build_tt_lang_dense_column_permutation(rows=rows,columns=self.head_dimension,order=order)(
            value.reshape(rows,self.head_dimension),
            self.destinations.buffer('fp32_split.permute.'+name,(rows,self.head_dimension)))
        return output.reshape_as(value)

    @torch.no_grad()
    def forward(self,value,*,name):
        self._check(value)
        wide=self._widen(value,name)
        # Negation is exact; retain FP32 products/add and ONE actual BF16 cast.
        rotated=self._widen(self._permuted(value,name+'.rotated'),name+'.rotated')*self.sign
        return (wide*self.cosine.unsqueeze(1)+rotated*self.sine.unsqueeze(1)).bfloat16()

    @torch.no_grad()
    def backward(self,gradient,*,name):
        self._check(gradient)
        wide=self._widen(gradient,name)
        sine_term=(wide*self.sine.unsqueeze(1)).bfloat16()
        rotated=self._permuted(sine_term,name+'.sine')*(-self.sign).bfloat16()
        rotated=rotated+torch.zeros_like(rotated)
        direct=(wide*self.cosine.unsqueeze(1)).bfloat16()
        return direct+rotated
