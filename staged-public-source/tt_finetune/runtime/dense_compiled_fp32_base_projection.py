"""Observed biased 2D linear: BF16 caller/LoRA, FP32 frozen base + fused bias.

The tested native primitive does not retain widened frozen weights. Existing
BF16 owners and shared-input arrival contracts are not silently substituted.
"""
import torch
from .dense_projection import DenseProjectionOwner,DenseProjectionCheckpoint
from tt_finetune.kernels.tt_lang_compiled_matrix_matmul import (
    matrix_shape,build_compiled_matrix_matmul as build_matrix,
    build_compiled_matrix_linear as build_linear)


class DenseCompiledFP32BaseProjection(DenseProjectionOwner):
    def __init__(self,projection,*,base_contract,**kwargs):
        from .dense_compiled_linear_base import CompiledLinearBaseContract
        if not isinstance(base_contract,CompiledLinearBaseContract):
            raise ValueError('FP32 frozen-base owner requires its actual observed caller contract')
        base_contract.validate_projection(projection,tokens=kwargs['tokens'])
        self.base_contract=base_contract
        super().__init__(projection,**kwargs)
        if self.device.type!='xla':raise ValueError('FP32 frozen-base candidate has no CPU fallback')
        from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
        from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
        from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
        self.forward_program=build_tt_lang_native_lora_o_path(tokens=self.tokens,hidden_features=self.inputs,
            output_features=self.outputs,logical_rank=self.logical_rank,scale=self.projection.lora_scale,
            debug_stage='scaled',memory_mode='all_dram',rank_k_tiles_per_phase=interleaved_matmul_k_phase(
                rows=self.tokens,reduction=self.inputs,columns=self.reference_rank_width))
        # The existing LoRA-only ABI ALREADY consumes saved rank in operand2.
        # Do not enable use_saved_rank (which belongs to the FULL owner) or
        # relax its guard/recompute the rank with a different K schedule.
        self.backward_program=build_tt_lang_native_frozen_lora_backward(tokens=self.tokens,
            input_features=self.inputs,output_features=self.outputs,physical_rank=self.physical_rank,
            logical_rank=self.logical_rank,scale=self.projection.lora_scale,
            include_base_gradient=False,private_memory='clone')

    @staticmethod
    def retire(*values):
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(values,allow_materialized_aliases=True)

    def mm(self,left,right,*,role,transpose_b=False):
        shape=matrix_shape(tuple(left.shape),tuple(right.shape),transpose_b=transpose_b)
        output=self.destinations.buffer(self.projection.path+'.fp32_base.'+role,shape,torch.float32)
        operation=build_matrix(lhs_shape=tuple(left.shape),rhs_shape=tuple(right.shape),transpose_b=transpose_b)
        return self.retire(operation(left,right,output))[0]

    @torch.no_grad()
    def forward(self,source,*,save_backward=True):
        if (self.a is None or self.pending is not None or source.shape!=(self.tokens,self.inputs)
                or source.dtype!=torch.bfloat16 or source.device!=self.device):
            raise ValueError('FP32 frozen base needs idle current BF16 caller state')
        # A lazy BF16 norm result followed by float() can otherwise expose
        # unrounded FP32 producer values to the base. Bind the actual BF16
        # WORDS before either branch, not merely the Python dtype annotation.
        source,=self.retire(source)
        import torch.nn.functional as F
        delta,rank=self.forward_program(source,self.weight,
            F.pad(self.a,(0,0,0,self.physical_rank-self.logical_rank)),
            F.pad(self.b,(0,self.physical_rank-self.logical_rank)),
            self._buffer('delta',(self.tokens,self.outputs)),self._buffer('rank',(self.tokens,self.physical_rank)))
        source32,weight32,delta,rank=self.retire(source.float(),self.weight.float(),delta,rank)
        if self.bias is None:
            base=self.mm(source32,weight32,role='forward',transpose_b=True)*1
        else:
            bias32,=self.retire(self.bias.float().reshape(1,-1))
            output32=self.destinations.buffer(self.projection.path+'.fp32_base.linear',(self.tokens,self.outputs),torch.float32)
            operation=build_linear(lhs_shape=tuple(source32.shape),rhs_shape=tuple(weight32.shape))
            base,=self.retire(operation(source32,weight32,bias32,output32))
        output,=self.retire(base.bfloat16()+delta)
        if save_backward:self.pending=DenseProjectionCheckpoint(source,rank[:,:self.logical_rank],self.a,self.b,self.generation)
        return output

    @torch.no_grad()
    def backward(self,gradient,*,accumulated=None,adapter_gradient_first=False):
        saved=self.pending
        if (saved is None or saved.generation!=self.generation
                or type(adapter_gradient_first) is not bool or gradient.shape!=(self.tokens,self.outputs)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('FP32 base adjoint needs its actual current BF16 caller checkpoint')
        if accumulated is not None and (accumulated.shape!=saved.source.shape
                or accumulated.dtype!=saved.source.dtype or accumulated.device!=self.device):
            raise ValueError('FP32 base accumulated adjoint differs from its actual BF16 caller')
        if accumulated is None:
            gradient,=self.retire(gradient)
        else:
            gradient,accumulated=self.retire(gradient,accumulated)
        adapter,da,db=self.backward_program(saved.source,gradient,saved.rank_hidden,saved.lora_a,saved.lora_b,
            self._buffer('dx_adapter',saved.source.shape),self._buffer('da',saved.lora_a.shape),self._buffer('db',saved.lora_b.shape))
        gradient32,weight32,adapter,da,db=self.retire(gradient.float()*1,self.weight.float(),adapter,da,db)
        base=self.mm(gradient32,weight32,role='backward').bfloat16()
        first,second=(adapter,base) if adapter_gradient_first else (base,adapter)
        # The caller owns input-consumer arrival order. In the observed
        # post-norm VJP this is (residual + adapter_dx) + base_dx, NOT
        # residual + (base_dx + adapter_dx). BF16 sums are not associative.
        if accumulated is not None:
            first=accumulated+first
        dx,da,db=self.retire(first+second,da,db)
        self.pending=None
        return dx,{self.projection.a_parameter_name:da,self.projection.b_parameter_name:db}

    def provenance(self):
        return dict(**self.base_contract.provenance(),
            owner_class=type(self).__module__+'.'+type(self).__qualname__,
            frozen_storage='shared_original_BF16_weight',
            widened_weight_lifetime='one_call_ephemeral_never_checkpointed_or_retained',
            BF16_caller_retired_before_both_branches=True,
            BF16_output_adjoint_retired_before_both_branches=True,
            forward='native_2D_FP32_linear_fused_bias_then_BF16_plus_native_BF16_LoRA',
            backward='native_FP32_base_and_saved_rank_LoRA_adjoint_with_explicit_caller_arrival_order',
            supports_accumulated_input_gradient=True,
            numerical_accepted=False,lifecycle_accepted=False)
