"""Experimental bounded manual eager owner; NOT wired into public admission.

This deliberately does not dispatch to SDPA, an autograd Transformer, or CPU
attention. Every matmul is an explicit native TTNN descriptor using the FULL
reference reduction geometry. Scalar/softmax/mask arithmetic stays on XLA.
Each block is retired into device-data leaves before scratch destinations are
reused; storing all lazy row producers would recreate quadratic live memory.

Small component exactness includes optional typed probability dropout with
saved-frame replay. Full model/lifecycle and large-S qualification are separate.
Untiled heads, unrepresented dropout/RNG contracts, ALiBi, query scaling relative
to position, and position transforms remain unowned here.
"""
import torch

from .dense_eager_attention import DenseBoundedEagerAttention
from tt_finetune.kernels.tt_lang_dense_rectangular_matmul import (
    DenseRectangularMatmulPlan,build_dense_rectangular_matmul)


class DenseNativeBoundedEagerAttention(DenseBoundedEagerAttention):
    logical_head_matmul_owned=False

    def __init__(self,plan,contract,*,device,destinations,dropout_owner=None,dropout_controller=None,mask_contract=None,
            _logical_head_tiles=False):
        from .public_attention_memory_policy import require_two_axis_attention_owner
        require_two_axis_attention_owner(self)
        super().__init__(plan,contract,allow_unqualified_fp32=True,mask_contract=mask_contract)
        self.device=torch.device(device)
        if (type(_logical_head_tiles) is not bool
                or _logical_head_tiles and not self.logical_head_matmul_owned
                or self.device.type!='xla' or self.device!=destinations.device
                or any(x%32 for x in (plan.tokens,plan.block_tokens))
                or plan.dimension%32 and not _logical_head_tiles):
            raise ValueError('native eager attention requires shared XLA destinations and tiled geometry')
        self.destinations=destinations
        self.native_qualified=False
        self._bind_dropout(dropout_owner,dropout_controller)

    def _validate_inputs(self,q,k,v):
        p,c=self.plan,self.contract
        if (q.shape!=(1,p.query_heads,p.tokens,p.dimension)
                or k.shape!=(1,p.kv_heads,p.tokens,p.dimension) or v.shape!=k.shape
                or q.dtype!=c.score_operand_dtype or k.dtype!=c.score_operand_dtype
                or v.dtype!=torch.bfloat16 or any(x.device!=self.device for x in (q,k,v))):
            raise ValueError('native eager inputs differ from post-position XLA geometry/dtypes')

    def _allowed(self,start,rows):
        # Host construction is ONLY a geometry-derived constant mask, never
        # host evolving Q/K/V/gradient arithmetic or tensor replay.
        return super()._allowed(start,rows).to(self.device)

    def _retire(self,*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _allocate(self,shape,dtype):
        # A lazy XLA empty expands a scalar constant. Nested batch/head slice
        # updates of that constant can hit FullOp's HOST-buffer constraint
        # validation, before real device execution. Establish an actual
        # device-data allocation instead. These are static initial zeros;
        # ALL entries are overwritten by native computed outputs/gradients,
        # never host evolving arithmetic or a reference replay.
        from .segmented_resident_engine import stream_initialized_input

        zeros = torch.zeros(tuple(shape), dtype=dtype)
        value = stream_initialized_input('attention.zero_destination', zeros, self.device)
        value,=self._retire(value)
        return value

    def _retain_group_gradient(self,value,*,role,group_head):
        # Actual typed native word-copy into a separate group-member
        # destination, not an optimizable Torch clone or host tensor replay.
        # Only the current KV group's O(group*S*D) history is retained; these
        # destinations are reused after dk/dv consume the completed group.
        from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
        rows,columns=value.shape
        owner=build_tt_lang_dense_column_permutation(rows=rows,columns=columns,
            order=tuple(range(columns)),dtype=value.dtype)
        output=self.destinations.buffer(f'eager.group.{role}.{group_head}',value.shape,value.dtype)
        copied,=self._retire(owner(value,output))
        return copied

    def _matmul(self,lhs,rhs,*,role,transpose_a=False,transpose_b=False):
        p=self.plan
        contexts=dict(qk=(p.tokens,p.tokens),dp=(p.tokens,p.tokens),
            pv=(p.tokens,p.dimension),dq=(p.tokens,p.dimension),
            dk=(p.dimension,p.tokens),dv=(p.tokens,p.dimension))
        if role not in contexts:
            raise ValueError('native eager matmul requires an explicit original reduction role')
        rows=lhs.shape[1] if transpose_a else lhs.shape[0]
        reduction=lhs.shape[0] if transpose_a else lhs.shape[1]
        columns=rhs.shape[0] if transpose_b else rhs.shape[1]
        reference_rows,reference_columns=contexts[role]
        plan=DenseRectangularMatmulPlan(rows,reduction,columns,reference_rows,reference_columns,
            transpose_a,transpose_b,lhs.dtype,lhs.dtype)
        owner=build_dense_rectangular_matmul(plan)
        buffer=self.destinations.buffer(f'eager.{role}.{rows}.{columns}.{lhs.dtype}',
                                       (rows,columns),lhs.dtype)
        value=owner(lhs,rhs,buffer)
        # Do not retain historical producer graphs or rely on a global sync.
        value,=self._retire(value)
        return value
