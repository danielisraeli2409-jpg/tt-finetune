"""Actual frozen FP32 product before a public BF16 table cast.

Only an explicit compiled frozen-score owner consumes this separate producer.
Record the real static operands and reshape lineage; never infer ALiBi slopes,
dispatch on a model name, upload CPU-rounded products, or replay evolving values.
The qualified frontend can remove a BF16/F32 cast pair at this frozen edge.
"""
from dataclasses import dataclass,field,replace
import ctypes
import ctypes.util
import hashlib
import json
import torch
from .dense_external_mask import _FrozenMaskFlow

CONTRACT='actual_static_FP32_product_before_BF16_table_TT_replay_v1'


def words(value):
    from .dense_frozen_block_inputs import _words_sha256
    if value.ndim==0:
        if value.device.type!='cpu' or value.requires_grad:
            raise ValueError('frozen scalar words require actual detached CPU storage')
        digest=hashlib.sha256(str((tuple(value.shape),str(value.dtype))).encode())
        digest.update(value.contiguous().reshape(1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
    return _words_sha256(value)


@dataclass(frozen=True)
class FrozenScalarPower:
    base:torch.Tensor
    exponents:torch.Tensor
    base_sha256:str
    exponents_sha256:str

    def validate(self):
        if (self.base.device.type!='cpu' or self.exponents.device.type!='cpu'
                or self.base.dtype!=torch.float32 or self.base.numel()!=1
                or self.exponents.dtype not in (torch.int32,torch.int64) or not self.exponents.numel()
                or self.base.requires_grad or self.exponents.requires_grad
                or not bool(self.base.isfinite().all()) or not bool((self.base>0).all())
                or words(self.base)!=self.base_sha256 or words(self.exponents)!=self.exponents_sha256):
            raise ValueError('compiled frozen power needs its actual immutable positive FP32 scalar/integer exponents')

    def identity(self):
        self.validate()
        return dict(contract='actual_static_FP32_scalar_powf_constant_evaluation_v1',
            base_shape=tuple(self.base.shape),base_sha256=self.base_sha256,
            exponents_shape=tuple(self.exponents.shape),exponents_dtype=str(self.exponents.dtype),
            exponents_sha256=self.exponents_sha256,frozen_only=True)

    def scalar_constants(self):
        self.validate()
        library=ctypes.util.find_library('m')
        if library is None:raise RuntimeError('compiled frozen power requires qualified host scalar libm')
        function=ctypes.CDLL(library).powf
        function.argtypes=[ctypes.c_float,ctypes.c_float];function.restype=ctypes.c_float
        result=torch.tensor([function(float(self.base),float(v)) for v in self.exponents.reshape(-1).tolist()],
            dtype=torch.float32).reshape(self.exponents.shape)
        if not bool(result.isfinite().all()):raise ValueError('compiled frozen power is not finite')
        return result


@dataclass(frozen=True)
class FrozenFP32Product:
    left:torch.Tensor
    right:torch.Tensor
    left_sha256:str
    right_sha256:str
    output_shape:tuple
    public_sha256:str
    left_power:object=None
    _cache:dict=field(default_factory=dict,compare=False,repr=False)

    def validate(self,public=None):
        values=(self.left,self.right)
        if (any(v.device.type!='cpu' or v.requires_grad or not bool(v.isfinite().all()) for v in values)
                or self.left.dtype!=torch.float32 or self.right.dtype not in (torch.float32,torch.int32,torch.int64)
                or words(self.left)!=self.left_sha256 or words(self.right)!=self.right_sha256
                or not self.output_shape or any(type(n) is not int or n<=0 for n in self.output_shape)):
            raise ValueError('frozen product changed actual static operands/geometry')
        raw=(self.left*self.right).reshape(self.output_shape)
        if raw.dtype!=torch.float32 or not bool(raw.isfinite().all()):
            raise ValueError('frozen product needs finite actual FP32 multiplication')
        if words(raw.bfloat16())!=self.public_sha256:
            raise ValueError('frozen product lost its actual public BF16 cast')
        if public is not None and (public.dtype!=torch.bfloat16 or tuple(public.shape)!=self.output_shape
                or words(public)!=self.public_sha256):
            raise ValueError('frozen product belongs to a different public table')
        if self.left_power is not None:
            self.left_power.validate()
            actual=torch.pow(self.left_power.base,self.left_power.exponents).reshape(self.left.shape)
            if words(actual)!=self.left_sha256:
                raise ValueError('compiled frozen power lost its actual CPU-vector producer lineage')

    def identity(self):
        self.validate()
        result=dict(contract=CONTRACT,operator='aten.mul.Tensor',
            left_shape=tuple(self.left.shape),left_dtype=str(self.left.dtype),left_sha256=self.left_sha256,
            right_shape=tuple(self.right.shape),right_dtype=str(self.right.dtype),right_sha256=self.right_sha256,
            output_shape=self.output_shape,public_BF16_sha256=self.public_sha256,
            compiled_dtype='torch.float32',frozen_only=True,no_CPU_product_upload=True)
        if self.left_power is not None:result['actual_constant_power']=self.left_power.identity()
        return result

    @property
    def recipe_sha256(self):
        return hashlib.sha256(json.dumps(self.identity(),sort_keys=True).encode()).hexdigest()

    @torch.no_grad()
    def materialize(self,device):
        self.validate();device=torch.device(device)
        if device.type!='xla':raise ValueError('compiled frozen product requires actual TT/XLA execution')
        from .segmented_resident_engine import (
            _device_data_leaves, building_symbolic_streamed_graph, stream_initialized_input,
        )
        symbolic=building_symbolic_streamed_graph()
        key=(str(device), 'symbolic') if symbolic else str(device)
        if key not in self._cache:
            constant=(self.left if self.left_power is None else
                self.left_power.scalar_constants().reshape(self.left.shape))
            left=stream_initialized_input('dense.frozen_product.left',constant,device)
            right=stream_initialized_input('dense.frozen_product.right',self.right,device)
            value=(left*right).reshape(self.output_shape)
            value,=_device_data_leaves((value,),allow_materialized_aliases=True)
            if symbolic:
                if value.dtype!=torch.float32 or value.shape!=self.output_shape or value.device!=device:
                    raise RuntimeError('compiled frozen product changed its symbolic TT output ABI')
                self._cache[key]=(value,None)
                return value
            host=value.detach().cpu().contiguous()  # Frozen identity ONLY, never an evolving training value.
            if host.dtype!=torch.float32 or host.shape!=self.output_shape or not bool(host.isfinite().all()):
                raise RuntimeError('compiled frozen product changed actual TT output ABI')
            self._cache[key]=(value,words(host))
        return self._cache[key][0]

    def materialized_provenance(self):
        return dict(identity=self.identity(),recipe_sha256=self.recipe_sha256,
            actual_TT_FP32_words={key:checksum for key,(_value,checksum) in self._cache.items() if checksum is not None},
            numerical_or_lifecycle_accepted=False)


class FrozenProductFlow(_FrozenMaskFlow):
    """A narrow static multiply/view/cast recorder on the existing lineage guard."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.products={};self.powers={};self.retained=[];self.public={}

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        result=super().__torch_dispatch__(function,types,args,kwargs)
        if not isinstance(result,torch.Tensor) or self.info(result)[0]:return result
        name=str(function)
        views=('aten.view.default','aten.reshape.default','aten._unsafe_view.default',
            'aten.unsqueeze.default','aten.squeeze.dim','aten.squeeze.default','aten.alias.default',
            'aten.detach.default','aten.clone.default')
        if (name=='aten.pow.Tensor_Tensor' and len(args)>=2 and all(isinstance(v,torch.Tensor) for v in args[:2])
                and args[0].dtype==torch.float32 and args[0].numel()==1
                and args[1].dtype in (torch.int32,torch.int64) and result.dtype==torch.float32
                and result.device.type=='cpu' and not any(v.requires_grad or self.info(v)[0] for v in args[:2])):
            base,exponents=(v.detach().clone() for v in args[:2])
            power=FrozenScalarPower(base,exponents,words(base),words(exponents));power.validate()
            self.powers[id(result)]=power;self.retained.append(result)
        elif (name in views and args and id(args[0]) in self.powers
                and result.dtype==torch.float32 and result.numel()==args[0].numel()):
            self.powers[id(result)]=self.powers[id(args[0])];self.retained.append(result)
        if (name=='aten.mul.Tensor' and len(args)>=2 and all(isinstance(v,torch.Tensor) for v in args[:2])
                and args[0].dtype==torch.float32 and args[1].dtype in (torch.float32,torch.int32,torch.int64)
                and result.dtype==torch.float32 and result.device.type=='cpu'
                and not any(v.requires_grad or self.info(v)[0] for v in args[:2])):
            left,right=(v.detach().clone() for v in args[:2])
            if bool(result.isfinite().all()):
                self.products[id(result)]=(left,right,tuple(result.shape),self.powers.get(id(args[0])))
                self.retained.append(result)
        elif (name in views and args and id(args[0]) in self.products
                and result.dtype==torch.float32 and result.numel()==args[0].numel()):
            left,right,_shape,power=self.products[id(args[0])]
            self.products[id(result)]=(left,right,tuple(result.shape),power);self.retained.append(result)
        elif (name=='aten._to_copy.default' and args and id(args[0]) in self.products
                and args[0].dtype==torch.float32 and result.dtype==torch.bfloat16
                and result.shape==args[0].shape and bool(result.isfinite().all())):
            left,right,shape,power=self.products[id(args[0])]
            public_sha=words(result)
            product=FrozenFP32Product(left,right,words(left),words(right),shape,public_sha,power)
            product.validate(result)
            previous=self.public.get(public_sha)
            if previous is not None and previous.recipe_sha256!=product.recipe_sha256:
                raise ValueError('ambiguous static products share one rounded frozen table')
            self.public[public_sha]=product
        return result

    def for_tables(self,tables):
        return tuple((index,self.public[checksum]) for index,(checksum,_value) in enumerate(tables)
            if checksum in self.public)


def actual_product_for(plan,public):
    plan.validate_integrity()
    checksum=words(public)
    found=[product for index,product in plan.compiled_products if plan.tables[index][0]==checksum]
    if not found:return None
    product,=found;product.validate(public)
    return product
