"""Conditional causal-mask semantics for actual normalized module Q/K.

This is NOT score/attention byte equivalence or native numerical acceptance.
The actual outer producer and all physical mask words must be observed first.
Frozen gamma/cache words and the exact RMS forward graph bound finite normalized
scores far below the existing SDK's weakest -1e9 causal floor. Its masked
probabilities underflow to zero, as do those of the actual finite-min mask.
No bound is inferred from checkpoint names or projection widths alone.
"""
from dataclasses import dataclass
import hashlib
import math
import struct

import torch

from .dense_module_qk_observation import ModuleQKCausalBucket, _sha
from .dense_rms_norm_caller import DenseRMSNormCaller


def _bounded_rms(caller):
    if not isinstance(caller,DenseRMSNormCaller):
        raise ValueError('causal domain needs an actual typed per-head RMS graph')
    nodes=caller.forward_nodes
    cursor=0
    def consume(operator,args,dtype,kwargs=()):
        nonlocal cursor
        if cursor>=len(nodes):
            raise ValueError('causal domain does not own a different RMS/affine/cast ordering')
        node=nodes[cursor]
        if (node.output!=cursor+3 or (node.operator,node.args,node.kwargs,node.dtype)
                !=(operator,args,kwargs,dtype)):
            raise ValueError('causal domain does not own a different RMS/affine/cast ordering')
        cursor+=1
        return ('tensor',node.output)
    wide=consume('aten._to_copy.default',(('tensor',0),),torch.float32,
        (('dtype',('literal',torch.float32)),))
    squared=consume('aten.pow.Tensor_Scalar',(wide,('literal',2)),torch.float32)
    mean=consume('aten.mean.dim',(squared,('sequence',(('literal',-1),)),('literal',True)),torch.float32)
    variance=consume('aten.add.Tensor',(mean,('literal',caller.epsilon)),torch.float32)
    root=consume('aten.rsqrt.default',(variance,),torch.float32)
    # Autograd saves an unused detached rsqrt alias during the ACTUAL forward
    # observation. It has no arithmetic consumer here; the multiply must still
    # consume the original connected root. Do not erase arbitrary detach nodes
    # or infer a different caller graph from a hardcoded node count.
    if cursor<len(nodes) and nodes[cursor].operator=='aten.detach.default':
        consume('aten.detach.default',(root,),torch.float32)
    normalized=consume('aten.mul.Tensor',(wide,root),torch.float32)
    narrowed=consume('aten._to_copy.default',(normalized,),torch.bfloat16,
        (('dtype',('literal',torch.bfloat16)),))
    output=consume('aten.mul.Tensor',(narrowed,('tensor',1)),torch.bfloat16)
    if cursor!=len(nodes) or caller.output_index!=output[1]:
        raise ValueError('causal domain does not own a different RMS/affine/cast ordering')


def actual_finite_causal_mask(bucket):
    if not isinstance(bucket,ModuleQKCausalBucket) or bucket.observation.mask_kind!='finite_min_full_causal_negative_zero':
        raise ValueError('module causal domain needs its actual full finite-min negative-zero mask')
    tokens=bucket.observation.tokens
    for dtype in (torch.bfloat16,torch.float32):
        mask=torch.triu(torch.ones(bucket.observation.mask_batch_size,1,tokens,tokens,dtype=dtype),diagonal=1)*torch.finfo(dtype).min
        if _sha(mask)==bucket.observation.mask_sha256:
            return mask
    raise ValueError('actual causal mask hash does not bind these complete finite-min/negative-zero words')


@dataclass(frozen=True)
class ModuleCausalDomainContract:
    bucket: ModuleQKCausalBucket
    query_weight_sha256: str
    key_weight_sha256: str
    cosine_sha256: str
    sine_sha256: str
    query_component_bound: float
    key_component_bound: float
    score_absolute_bound: float
    weakest_sdk_floor: float=1e9

    def provenance(self):
        return dict(contract='actual_normalized_module_qk_full_causal_finite_domain_v1',
            actual_bucket=self.bucket.provenance(),query_weight_sha256=self.query_weight_sha256,
            key_weight_sha256=self.key_weight_sha256,cosine_sha256=self.cosine_sha256,sine_sha256=self.sine_sha256,
            query_component_bound=self.query_component_bound,key_component_bound=self.key_component_bound,
            score_absolute_bound=self.score_absolute_bound,weakest_sdk_floor=self.weakest_sdk_floor,
            prerequisite='finite BF16 projected Q/K, observed exact RMS graph and unchanged finite frozen gamma/cache',
            normalized_bound='8*sqrt(D)*absmax(gamma)*max(abs(cos)+abs(sin); conservative IEEE rounding margin',
            blocked_probability='both actual finite-min and SDK causal floors underflow to zero within the certified score domain',
            permitted_mask_word='negative zero; adding it is identity on finite scores including signed zero',
            causal_value_semantics_owned=True,implicit_mask_word_equivalence_certified=False,
            native_score_or_attention_byte_equivalence_accepted=False,native_numerical_accepted=False,
            full_model_accepted=False,lifecycle_accepted=False)


def actual_finite_causal_pattern(bucket):
    """Bind complete observed words with O(S) HOST scratch, no full mask tensor."""
    from ..kernels.tt_lang_finite_mask_probability import FiniteCausalPattern
    if not isinstance(bucket,ModuleQKCausalBucket) or bucket.observation.mask_kind!='finite_min_full_causal_negative_zero':
        raise ValueError('module causal pattern needs its actual complete finite-min negative-zero observation')
    for dtype in ('bfloat16','float32'):
        observation=bucket.observation
        try:
            pattern=FiniteCausalPattern(observation.tokens,dtype,
                observation.mask_pattern_sha256 or observation.mask_sha256)
        except ValueError:
            continue
        if observation.mask_batch_size == 1:
            if observation.mask_sha256 == pattern.observed_sha256:
                return pattern
            continue
        # Verify the COMPLETE observed B-mask hash without constructing B*S*S
        # host or device storage. All examples must have the exact same pattern,
        # including negative zeros; no padding or cross-example mask is ignored.
        fmt,zero,floor=(('<H',0x8000,0xff7f) if dtype=='bfloat16'
                        else ('<I',0x80000000,0xff7fffff))
        allowed,blocked=struct.pack(fmt,zero),struct.pack(fmt,floor)
        digest=hashlib.sha256()
        for _ in range(observation.mask_batch_size):
            for row in range(observation.tokens):
                digest.update(allowed*(row+1));digest.update(blocked*(observation.tokens-row-1))
        if digest.hexdigest()==observation.mask_sha256:
            return pattern
    raise ValueError('actual causal mask hash differs from complete finite-min/negative-zero pattern')


def module_causal_domain(bucket,query_norm,key_norm,cosine,sine,*,mask_pattern=None):
    if mask_pattern is None:
        mask_dtype=actual_finite_causal_mask(bucket).dtype
    else:
        if mask_pattern!=actual_finite_causal_pattern(bucket):
            raise ValueError('module causal domain received a stale actual finite-mask pattern')
        mask_dtype=getattr(torch,mask_pattern.dtype)
    observation=bucket.observation
    dimension=observation.fused_layout.head_dimension
    norms=((query_norm,observation.query_caller,observation.query_norm_path),
           (key_norm,observation.key_caller,observation.key_norm_path))
    maxima=[]
    for norm,caller,path in norms:
        _bounded_rms(caller)
        if (norm.path!=path or norm.native_caller!=caller or norm.kind!='rms_norm' or norm.bias is not None
                or not isinstance(norm.weight,torch.Tensor) or norm.weight.device.type!='cpu'
                or norm.weight.dtype!=torch.bfloat16 or norm.weight.requires_grad
                or norm.weight.shape!=(dimension,) or not torch.isfinite(norm.weight).all()):
            raise ValueError('module causal domain needs actual frozen mapped per-head RMS gamma')
        maxima.append(float(norm.weight.float().abs().max()))
    for value,checksum in ((cosine,observation.position.cosine_sha256),(sine,observation.position.sine_sha256)):
        if (not isinstance(value,torch.Tensor) or value.device.type!='cpu' or value.dtype!=torch.float32
                or value.requires_grad or value.shape!=(1,observation.tokens,dimension)
                or not torch.isfinite(value).all() or _sha(value)!=checksum):
            raise ValueError('module causal domain requires original actual cached position words')
    cache_bound=float((cosine.abs()+sine.abs()).max())
    # A last-axis RMS normalizes each finite component to <=sqrt(D). The
    # factor8 covers FP32 reduction/rsqrt and BOTH BF16 roundings conservatively;
    # original cached FP32 position has two products and one sum. This does NOT
    # prove native CPU word equivalence (the existing norm gap stays OPEN).
    bounds=tuple(8*math.sqrt(dimension)*value*cache_bound for value in maxima)
    score_bound=2*dimension*bounds[0]*bounds[1]*observation.execution.score_scale
    if (not math.isfinite(score_bound) or any(value>=torch.finfo(torch.bfloat16).max/4 for value in bounds)
            or score_bound>=1e9/4 or mask_dtype not in (torch.bfloat16,torch.float32)):
        raise NotImplementedError('actual frozen normalized score domain exceeds the existing native causal-floor contract')
    return ModuleCausalDomainContract(bucket,_sha(query_norm.weight),_sha(key_norm.weight),_sha(cosine),_sha(sine),
                                     bounds[0],bounds[1],score_bound)
