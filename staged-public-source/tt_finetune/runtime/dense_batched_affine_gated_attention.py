"""True-batch layout around the existing partial-RoPE/two-axis numerical owner.

Projection/position rows are B*S; attention is genuinely [B,H,S,D]. Repeat
immutable position tables per example, never extend an example's context to
B*S or serialize SDK attention into B1 calls. Existing kernels, casts, scalar
phases, checkpoints and optimizer mathematics remain the same owners.
"""
import torch

from .dense_head_position import DenseHeadPosition
from .dense_two_axis_affine_gated_attention import DenseTwoAxisAffineGatedAttention
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_head_parallel_fp32 import HeadParallelFP32ForwardPlan,HeadParallelFP32BackwardPlan
from ..kernels.tt_lang_two_axis_fp32_probability import PHASES


class BatchedHeadPosition:
    """Sequence-linear layout adapter; actual partial-position owner unchanged."""
    def __init__(self,inner,*,batch_size,sequence_length):
        if (not isinstance(inner,DenseHeadPosition) or type(batch_size) is not int or batch_size<=1
                or type(sequence_length) is not int or sequence_length<=0
                or inner.tokens!=batch_size*sequence_length):
            raise ValueError('batch position requires its actual same-row partial-position owner')
        self.inner,self.batch_size,self.sequence_length=inner,batch_size,sequence_length

    def __getattr__(self,name):return getattr(self.inner,name)

    def forward(self,projection,*,name):
        from .dense_aligned_partial_position import DenseAlignedPartialSplitRope
        if isinstance(self.inner.rope,DenseAlignedPartialSplitRope):
            padded=self.inner.transport.pad(projection,name=name)
            heads=padded.reshape(self.batch_size,self.sequence_length,self.geometry.heads,
                self.geometry.physical_dimension).transpose(1,2)
            return self.inner.rope.forward_batched(heads,batch_size=self.batch_size,
                sequence_length=self.sequence_length,name='head_position.'+name)
        heads=self.inner.forward(projection,name=name)
        return heads.reshape(self.geometry.heads,self.batch_size,self.sequence_length,
            self.geometry.physical_dimension).transpose(0,1)

    def backward(self,gradient,*,name):
        expected=(self.batch_size,self.geometry.heads,self.sequence_length,self.geometry.physical_dimension)
        if gradient.shape!=expected:
            raise ValueError('batch position adjoint lost per-example attention geometry')
        return self.inner.backward(gradient.transpose(0,1).reshape(1,self.geometry.heads,
            self.batch_size*self.sequence_length,self.geometry.physical_dimension),name=name)


class DenseBatchedTwoAxisAffineGatedAttention(DenseTwoAxisAffineGatedAttention):
    def __init__(self,*,batch_size,**kwargs):
        sequence=kwargs['tokens'];cosine,sine=kwargs['cosine'],kwargs['sine']
        if (type(batch_size) is not int or batch_size<=1 or type(sequence) is not int
                or sequence<128 or sequence%32 or not isinstance(cosine,torch.Tensor)
                or not isinstance(sine,torch.Tensor) or cosine.shape[:2]!=(1,sequence)
                or sine.shape!=cosine.shape):
            raise ValueError('batched affine gated attention needs actual positive batch/sequence and frozen tables')
        # Construct the SAME position/transport owners with the complete flat
        # projection rows. This constructor creates no attention DPS buffers.
        # Select actual B/S core plans before any attention program is built.
        super().__init__(**dict(kwargs,tokens=batch_size*sequence,
            cosine=cosine.repeat(1,batch_size,1),sine=sine.repeat(1,batch_size,1)))
        self.batch_size,self.sequence_length=batch_size,sequence
        self.query_position=BatchedHeadPosition(self.query_position,batch_size=batch_size,sequence_length=sequence)
        self.key_position=BatchedHeadPosition(self.key_position,batch_size=batch_size,sequence_length=sequence)
        self.geometry=TwoAxisEagerPlan(batch_size,self.query_geometry.heads,sequence,self.query_geometry.physical_dimension)
        self.native_forward_plan=HeadParallelFP32ForwardPlan(self.geometry,'additive')
        self.native_backward_plans={phase:HeadParallelFP32BackwardPlan(self.geometry,phase,'additive') for phase in PHASES}
        from ..kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan
        self.plan=ExplicitScaleSDPAPlan(batch_size,self.query_geometry.heads,self.kv_geometry.heads,sequence,
            self.query_geometry.physical_dimension,self.scale)

    def _heads(self,matrix,transport,name):
        g=transport.geometry
        return transport.pad(matrix,name=name).reshape(self.batch_size,self.sequence_length,
            g.heads,g.physical_dimension).transpose(1,2)

    def _matrix(self,heads,transport,name):
        g=transport.geometry
        if (heads.shape!=(self.batch_size,g.heads,self.sequence_length,g.physical_dimension)
                or heads.device!=self.device or heads.dtype!=torch.bfloat16):
            raise ValueError('batched head transport changed actual BF16 B/H/S/D geometry')
        return transport.unpad(heads.transpose(1,2).reshape(self.tokens,g.physical_columns),name=name)

    def _output(self,result,name):
        qg=self.query_geometry
        return self._matrix(result,self.query_transport,name).reshape(self.batch_size,self.sequence_length,
            qg.heads,qg.logical_dimension).transpose(1,2)

    def provenance(self):
        result=super().provenance()
        result.update(physical_sequence=self.sequence_length,physical_batch_size=self.batch_size,
            projection_and_position_rows=self.tokens,actual_batch_SDK_forward_NOT_serial_B1_calls=True,
            per_example_positions_repeat_same_frozen_sequence=True,
            native_core_and_BF16_before_inverse_position_UNCHANGED=True)
        return result
