"""Explicit FP32 MHA adjoint composition with DRAM score intermediates.

Resource-selected native TTNN primitives, never decoder autograd or CPU
fallback. Per-program L1 is runtime-planned; full P/dP/dS are still O(H*S**2)
DRAM. Construction is not model numerical/lifecycle qualification.
"""
import math
import torch

CONTRACT='original_tt_fp32_batched_mha_adjoint_v1'


class BatchedFP32MHAAdjoint:
    native_batched_contract=CONTRACT
    original_register_indices=() # No monolithic C++ CB28/register contract.
    head_waves=() # Actual 4D TTNN head batch, not resident whole-head waves.

    def __init__(self,*,heads,tokens,dimension,root_scale,destinations,prefix):
        if (any(type(v) is not int or v<=0 for v in (heads,tokens,dimension))
                or tokens%32 or dimension%32 or isinstance(root_scale,bool)
                or not isinstance(root_scale,(int,float)) or not math.isfinite(root_scale) or root_scale<=0
                or not isinstance(prefix,str) or not prefix or destinations.device.type!='xla'):
            raise ValueError('batched MHA needs actual tiled XLA geometry and positive root scale')
        self.heads,self.tokens,self.dimension=heads,tokens,dimension
        self.root_scale,self.destinations,self.prefix=float(root_scale),destinations,prefix
        self.device=destinations.device
        self.output_tile_shape=(3*heads*tokens,dimension)
        self.calls=0
        self.last_matmuls=[]

    def _retire(self,*values):
        if self.device.type=='cpu':return values # isolated host wiring tests only
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _matmul(self,left,right,*,role,transpose_a=False,transpose_b=False):
        from tt_finetune.kernels.tt_lang_compiled_batched_matmul import build_compiled_batched_matmul
        operation=build_compiled_batched_matmul(lhs_shape=tuple(left.shape),rhs_shape=tuple(right.shape),
            dtype=torch.float32,transpose_a=transpose_a,transpose_b=transpose_b)
        target=self.destinations.buffer(self.prefix+'.'+role,operation.output_shape,torch.float32)
        result=operation(left,right,target)
        self.last_matmuls.append(dict(role=role,lhs=list(left.shape),rhs=list(right.shape),
            descriptor=operation.native_descriptor,source_geometry_identity=operation.source_geometry_identity))
        return self._retire(result)[0]

    @torch.no_grad()
    def __call__(self,probability,gradient,query,key,value,destination):
        rows=self.heads*self.tokens
        if (tuple(probability.shape)!=(rows,self.tokens)
                or any(tuple(v.shape)!=(rows,self.dimension) for v in (gradient,query,key,value))
                or tuple(destination.shape)!=self.output_tile_shape
                or any(v.dtype!=torch.float32 or v.device!=self.device
                    for v in (probability,gradient,query,key,value,destination))):
            raise ValueError('batched MHA changed its FP32 packed checkpoint/arena ABI')
        p=probability.reshape(1,self.heads,self.tokens,self.tokens)
        dy,q,k,v=(x.reshape(1,self.heads,self.tokens,self.dimension) for x in (gradient,query,key,value))
        self.last_matmuls=[]
        dv=self._matmul(p,dy,role='dv',transpose_a=True)
        dp=self._matmul(dy,v,role='dp',transpose_b=True)
        ds=torch.ops.aten._softmax_backward_data.default(dp,p,-1,torch.float32)
        ds,=self._retire(ds)
        dk_transposed=self._matmul(q,ds,role='dk',transpose_a=True)
        dq=self._matmul(ds,k,role='dq')
        dq=(dq*self.root_scale).bfloat16().float()
        dk=(dk_transposed*self.root_scale).bfloat16().transpose(-1,-2).float()
        dv=dv.bfloat16().float()
        dq,dk,dv=self._retire(dq,dk,dv)
        # Same returned-word ownership as the old whole-head wave join: the
        # full caller arena is validated, not overwritten by unrelated owners.
        result=torch.cat([x.reshape(rows,self.dimension) for x in (dq,dk,dv)],dim=0)
        self.calls+=1
        return result

    def provenance(self):
        return dict(contract=CONTRACT,heads=self.heads,physical_sequence=self.tokens,
            physical_head_dimension=self.dimension,root_scale=self.root_scale,calls=self.calls,
            matmuls=self.last_matmuls,full_probability_DRAM=True,
            total_memory_NOT_sequence_bounded=True,original_resident_CB_layout_NOT_used=True,
            resource_selected_before_execution=True,decoder_autograd_or_CPU_fallback=False,
            numerical_accepted=False,model_lifecycle_accepted=False)
