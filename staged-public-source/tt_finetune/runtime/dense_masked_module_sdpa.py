"""Original TT module SDPA and physical-head VJP for explicit caller masks.

The caller owns positioning, the mask's frame, generation, and complete device
admission. These functions consume post-position BF16 tensors. Compact K/V are
accepted only for the original explicit-repeat spelling. Implicit-causal, compact
GQA and different rounding/position producers keep their existing owners.
"""
from dataclasses import dataclass
import math

import torch

from .dense_batched_mha_adjoint import BatchedFP32MHAAdjoint
from .dense_module_sdk_forward import module_sdk_attention_forward
from .segmented_resident_engine import _device_data_leaves


def explicit_frame_semantics(config, d):
    """Declaration filter. The loaded block and every actual SDPA invocation must agree."""
    from .training_dropout import config_has_training_dropout

    if (not d.causal or not d.decoder_only or d.moe or d.layer_geometries or d.attention_qk_norm
            or d.head_dimension % 32
            or d.attention_heads % d.kv_heads or config_has_training_dropout(config)):
        return None
    alibi = getattr(config, "alibi", False)
    # A deterministic shared-norm decoder stays BF16. The stochastic
    # parallel owner promotes its residuals and must retain its own path.
    from .dense_batch_geometry import mixed_parallel_geometry
    if (not alibi and mixed_parallel_geometry(d)
            and d.block_norm_placement in ("parallel_pre_norm", "sequential_pre_norm")
            and d.qkv_projection_layout == "separate" and d.mlp_activation == "gelu_new"):
        return "boolean_causal"
    if d.block_norm_placement != "sequential_pre_norm":
        return None
    if alibi and d.attention_heads == d.kv_heads and d.qkv_projection_layout == "fused_linear" and (
            d.norm_kind == "layer_norm" and d.mlp_kind == "ordinary" and not d.attention_window):
        return "additive_per_head"
    if (alibi or d.norm_kind != "rms_norm" or d.mlp_kind != "swiglu" or not d.rope.uses_rope
            or d.rope.rotary_dimension != d.head_dimension):
        return None
    # FrameLayer calls the original projections and repeat_kv. Its SDPA
    # port checks the actual expanded Q/K/V shapes and unchanged mask.
    if (d.attention_window and d.attention_window > 0
            and (d.qkv_projection_layout, d.gate_up_layout) in
                (("fused_linear", "fused"), ("separate", "separate"))):
        return "boolean_window"
    scale = getattr(config, "attention_multiplier", None)
    if (type(scale) in (int, float) and math.isfinite(scale) and scale > 0 and scale != d.head_dimension ** -0.5
            and not d.attention_window and not d.local_attention_layers
            and d.qkv_projection_layout == "separate" and d.gate_up_layout == "separate"):
        return "boolean_scaled"
    return None


@dataclass(frozen=True)
class MaskedModuleGeometry:
    batch: int
    heads: int
    kv: int
    tokens: int
    dimension: int
    mask_heads: int
    gqa_mode: str

    def __post_init__(self):
        if (any(type(value) is not int or value <= 0 for value in
                (self.batch,self.heads,self.kv,self.tokens,self.dimension,self.mask_heads))
                or self.tokens % 32 or self.dimension % 32 or self.heads % self.kv
                or self.mask_heads not in (1,self.heads)
                or self.gqa_mode not in ("mha","repeat_kv")
                or self.gqa_mode=="mha" and self.kv != self.heads):
            raise ValueError("Unrepresented masked module SDPA operand geometry or KV lineage")

    @property
    def physical_head_group(self):
        # The TTNN add accepts a full bias as well as a broadcast mask.
        # Heads are independent lanes, never a matmul reduction dimension.
        return self.heads

    def destination_specs(self):
        g,s,d=self.physical_head_group,self.tokens,self.dimension
        for b in range(self.batch):
            for start in range(0,self.heads,g):
                name=f"{b}.{start}."
                for role,shape in (
                        ("p",(1,g,s,s)),("dv",(1,g,s,d)),("dp",(1,g,s,s)),
                        ("dk",(1,g,d,s)),("dq",(1,g,s,d)),("packed",(3*g*s,d))):
                    yield name+role,shape,torch.float32
        if self.kv != self.heads:
            for role in ("group.k","group.v"):
                yield role,(self.batch*self.kv*s,d),torch.bfloat16

    def visible_workspace(self, *, bank_count, alignment_bytes):
        """Expose prompt-admission inputs, including two native probability clones.

        Destination seeds can coexist until the enclosing retirement boundary.
        Value sizes here are physical/interleaved. Opaque SDK scratch, all other
        layer memory and live allocations still require their ordinary planner.
        """
        from .interleaved_dram import tiled_interleaved_dram_bytes
        def size(shape,dtype):
            return tiled_interleaved_dram_bytes(shape,dtype,bank_count=bank_count,alignment_bytes=alignment_bytes)
        g,s,d=self.physical_head_group,self.tokens,self.dimension
        owners={name:size(shape,dtype) for name,shape,dtype in self.destination_specs()}
        score=size((1,g,s,s),torch.float32)
        return dict(destination_bytes=owners,destination_total_bytes=sum(owners.values()),
                    probability_clone_bytes=2*score,softmax_gradient_bytes=score,
                    physical_mask_bytes=size((self.batch,self.mask_heads,s,s),torch.bfloat16),
                    prescaled_qk_and_expanded_v_bytes=3*size((self.batch,self.heads,s,d),torch.float32),
                    shared_physical_head_group=g,full_device_admission=False)

    def validate_inputs(self, query,key,value,mask):
        b,h,s,d=self.batch,self.heads,self.tokens,self.dimension
        if (query.device.type!="xla" or tuple(query.shape)!=(b,h,s,d)
                or tuple(key.shape)!=(b,self.kv,s,d) or value.shape!=key.shape
                or query.dtype!=torch.bfloat16 or any(x.device!=query.device for x in (key,value,mask))
                or any(x.dtype!=query.dtype for x in (key,value))
                or mask.shape!=(b,self.mask_heads,s,s) or mask.dtype not in (torch.bool,torch.bfloat16)):
            raise ValueError("Masked module SDPA requires original tiled XLA BF16 operands and a real mask")


def _geometry(q,k,v,mask,gqa_mode):
    if q.ndim!=4 or k.ndim!=4 or mask.ndim!=4:
        raise ValueError("Masked module SDPA requires explicit physical head and mask axes")
    b,h,s,d=q.shape
    geometry=MaskedModuleGeometry(b,h,k.shape[1],s,d,mask.shape[1],gqa_mode)
    geometry.validate_inputs(q,k,v,mask)
    return geometry


def _scale(value,dimension):
    if value is None:
        return dimension**-0.5
    if type(value) not in (float,int) or not math.isfinite(value) or value<=0:
        raise ValueError("Masked module SDPA requires the caller's finite positive score scale")
    return float(value)


def _leaves(*values):
    return _device_data_leaves(tuple(values),allow_materialized_aliases=True)


def _additive(mask):
    if mask.dtype==torch.bool:
        return _leaves(torch.where(mask,0.0,-float("inf")).bfloat16())[0]
    return mask


@torch.no_grad()
def module_masked_sdpa_forward(query,key,value,mask,*,scale,gqa_mode):
    """Select the physically compared original primal from the actual mask and scale spelling."""
    geometry=_geometry(query,key,value,mask,gqa_mode)
    if mask.dtype == torch.bfloat16 and scale is None and gqa_mode == "mha":
        # The pinned noncausal SDK can produce invalid outputs across
        # batch boundaries for a distinct additive plane per head. Keep
        # the complete softmax axis and every head of one example together.
        # Each example owns disjoint Q/K/V and bias, so concatenation needs
        # no arithmetic or batch reduction. The caller still owns one update.
        def run(q, k, v, bias):
            return module_sdk_attention_forward(q, k, v, bias, gqa_mode=gqa_mode, scale=None,
                                                loss_forward_contract="compiled_tt_split_root_scale")
        if geometry.batch > 1 and geometry.mask_heads > 1:
            return torch.cat([run(query[i:i+1], key[i:i+1], value[i:i+1], mask[i:i+1])
                              for i in range(geometry.batch)], dim=0)
        return run(query, key, value, mask)
    if mask.dtype!=torch.bool or scale is None:
        raise ValueError("Unrepresented explicit-mask dtype, KV layout or source scale spelling")
    _scale(scale,geometry.dimension)
    return module_sdk_attention_forward(query,key,value,_additive(mask),gqa_mode=gqa_mode,scale=scale)


@torch.no_grad()
def module_masked_sdpa_backward(query,key,value,gradient,mask,*,scale,gqa_mode,destinations,prefix):
    """Use the original FP32 probability and matmul adjoints, then reduce rounded member gradients."""
    from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan,build_bounded_gqa_reduce
    from ..kernels.tt_lang_compiled_dense import build_compiled_probability

    geo=_geometry(query,key,value,mask,gqa_mode)
    if (gradient.shape!=query.shape or gradient.dtype!=query.dtype or gradient.device!=query.device
            or destinations.device!=query.device or type(prefix) is not str or not prefix):
        raise ValueError("Masked SDPA lost its BF16 physical gradient or device destination owner")
    b,h,n,s,d=geo.batch,geo.heads,geo.kv,geo.tokens,geo.dimension
    g=geo.physical_head_group
    root=math.sqrt(_scale(scale,d))
    dest=destinations.scoped(prefix)
    additive=_additive(mask)
    kr=key.repeat_interleave(h//n,dim=1) if n!=h else key
    vr=value.repeat_interleave(h//n,dim=1) if n!=h else value
    # Slicing the incoming lazy gradient once per batch can replay its
    # complete decoder producer. Resolve it once before any fan-out.
    if b > 1:
        gradient, = _leaves(gradient)
    q,k,v=_leaves(query.float()*root,kr.float()*root,vr.float())
    batches=[]
    for batch in range(b):
        parts=[]
        for start in range(0,h,g):
            name=f"{batch}.{start}"
            sl=(slice(batch,batch+1),slice(start,start+g))
            qs,ks,vs,ds,m=_leaves(q[sl],k[sl],v[sl],gradient[sl].float(),
                                 additive[batch:batch+1].float())
            p=build_compiled_probability(heads=g,tokens=s,head_dimension=d,mask_heads=geo.mask_heads)(
                qs,ks,m,dest.buffer(name+".p",(1,g,s,s),torch.float32))
            p,=_leaves(p)
            adjoint=BatchedFP32MHAAdjoint(heads=g,tokens=s,dimension=d,root_scale=root,destinations=dest,prefix=name)
            arena=dest.buffer(name+".packed",adjoint.output_tile_shape,torch.float32)
            grad=adjoint(p.reshape(g*s,s),ds.reshape(g*s,d),qs.reshape(g*s,d),
                         ks.reshape(g*s,d),vs.reshape(g*s,d),arena)
            parts.append(grad.reshape(3,g,s,d).bfloat16())
        batches.append(torch.cat(parts,dim=1) if len(parts)>1 else parts[0])
    dq,dk,dv=_leaves(*torch.stack(batches,dim=1).unbind(0))
    if h!=n:
        plan=BoundedGQAReducePlan(b,h,n,s,d)
        reduce=build_bounded_gqa_reduce(plan)
        dk,dv=_leaves(*(reduce(z.reshape(plan.input_shape),dest.buffer("group."+name,plan.output_shape))
                        .reshape(b,n,s,d) for name,z in (("k",dk),("v",dv))))
    return dq,dk,dv


@dataclass(frozen=True)
class MaskedModuleFrame:
    """An immutable device mask and the observed HOST-frame lineage that owns it."""
    value: torch.Tensor
    version: int
    producer_sha256: str
    frame_sha256: str
    tensor_sha256: str
    geometry: MaskedModuleGeometry
    scale: float

    @classmethod
    def from_block_inputs(cls, observation, *, frame, layer, geometry, execution_contract, device):
        from .dense_attention_semantics import DenseAttentionExecutionContract
        from .dense_frozen_block_inputs import DenseFrozenBlockInputPlan, _words_sha256

        if (not isinstance(observation,DenseFrozenBlockInputPlan) or observation.frame_mask_sha256 is None
                or not isinstance(execution_contract,DenseAttentionExecutionContract)
                or not isinstance(geometry,MaskedModuleGeometry)):
            raise ValueError("Masked SDPA requires an actual frame-bound original block and numerical caller")
        execution_contract.requires_streamed_sdpa()
        caller=dict(execution_contract.sdpa_source_call)
        if (execution_contract.query_scale_operations or caller.get("enable_gqa") is not False
                or caller.get("is_causal") is not False or caller.get("mask_is_none") is not False
                or caller.get("explicit_mask_scale") is not True
                or caller.get("original_boolean_mask_operand") is not True
                or caller.get("observed_kv_mode") != geometry.gqa_mode
                or any(caller.get(name)!=geometry.heads for name in ("query_heads","key_heads","value_heads"))):
            raise ValueError("Actual source attention did not bind the verified explicit-mask caller")
        mask=observation.argument(layer,"attention_mask",attention_mask=frame)
        if (not isinstance(mask,torch.Tensor) or mask.device.type!="cpu" or mask.dtype!=torch.bool
                or tuple(mask.shape)!=(geometry.batch,geometry.mask_heads,geometry.tokens,geometry.tokens)):
            raise ValueError("Source attention produced a different physical mask from this operator contract")
        words=_words_sha256(mask)
        table=dict(dict(observation.bindings)[layer])["attention_mask"]
        if table[0]!="table" or observation.tables[table[1]][0]!=words:
            raise ValueError("Original physical attention-mask words changed after frame observation")
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("An empty query row needs the original zero-probability-row contract")
        if torch.device(device).type!="xla":
            raise ValueError("The physical masked module owner requires XLA")
        value,=_leaves(mask.to(device))
        return cls(value,value._version,observation.producer_sha256,observation.frame_mask_sha256,words,geometry,execution_contract.score_scale)

    def require_current(self):
        if self.value._version!=self.version:
            raise RuntimeError("A physical attention mask changed after its source generation was bound")
        return self.value
