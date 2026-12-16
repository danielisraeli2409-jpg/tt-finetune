"""Conservative attention-scale discovery from the actual callable.

An absent ``scaling`` attribute is not permission to invent a scale. The only
additional represented interface is an observed PyTorch SDPA call using its
documented default scale. Custom/opaque calls must supply a separate contract.
"""
import ast
import inspect
import math
import textwrap
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode


@contextmanager
def observe_original_torch_functions():
    """Use the model's Torch functions during read-only host observation."""
    # The TT eager interop override rewrites high-rank matmul even on CPU.
    # Normal compiled tracing bypasses it. Restore the original mode stack
    # and reject unknown overrides rather than observing different math.
    with ExitStack() as stack:
        for mode in reversed(torch.overrides._get_current_function_mode_stack()):
            if (type(mode).__module__,type(mode).__name__)!=('tt_torch.torch_overrides','TorchFunctionOverride'):
                raise ValueError('numerical observation does not own the active function mode')
            stack.enter_context(torch.overrides._pop_mode_temporarily())
        yield


def observed_attention_scale(attention, head_dimension):
    value = getattr(attention, "scaling", None)
    if value is not None:
        scale = float(value)
        if math.isfinite(scale) and scale > 0:
            return scale
        raise ValueError("attention scale must be finite and positive")
    function = inspect.unwrap(getattr(attention.forward, "__func__", attention.forward))
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (TypeError, OSError, SyntaxError) as error:
        raise ValueError("attention scale is not observable") from error
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        parts = []
        root = node.func
        while isinstance(root, ast.Attribute):
            parts.append(root.attr)
            root = root.value
        if not isinstance(root, ast.Name):
            continue
        resolved = function.__globals__.get(root.id)
        for part in reversed(parts):
            resolved = getattr(resolved, part, None)
        if resolved is F.scaled_dot_product_attention:
            calls.append(node)
    if len(calls) != 1:
        raise ValueError("attention has no unique observable SDPA scale contract")
    call = calls[0]
    if any(keyword.arg is None or keyword.arg == "scale" for keyword in call.keywords):
        raise ValueError("custom SDPA scale requires an explicit represented contract")
    if head_dimension <= 0:
        raise ValueError("attention head dimension must be positive")
    return head_dimension ** -0.5


def observed_uniform_attention_scale(attentions, head_dimension):
    """Bind the actual scalar shared by the homogeneous packed replay owner."""
    scales = {observed_attention_scale(attention, head_dimension) for attention in attentions}
    if len(scales) != 1:
        raise ValueError("packed replay requires one observed attention scale across all layers")
    return next(iter(scales))


@dataclass(frozen=True)
class DenseAttentionExecutionContract:
    """Observed boundaries, not merely the product of mathematical scales.

    The probe covers a tiny actual consumer, not all masks/positions or native
    acceptance. In particular eager probability rounding must not be labelled
    Flash-compatible merely because its score scale matches.
    """
    algorithm: str
    query_scale_phases: tuple[float, ...]
    score_scale: float
    score_operand_dtype: torch.dtype
    score_output_dtype: torch.dtype | None
    probability_dtype: torch.dtype | None
    query_scale_operations: tuple[tuple[str, float], ...] = ()
    score_scale_operations: tuple[tuple[str, float, torch.dtype], ...] = ()
    softmax_input_dtype: torch.dtype | None = None
    softmax_output_dtype: torch.dtype | None = None
    eager_mask_provenance: tuple[tuple[str, object], ...] = ()
    probability_dropout: object | None = None
    position_provenance: tuple[tuple[str, object], ...] = ()
    sdpa_source_call: tuple[tuple[str, object], ...] = ()

    def requires_default_flash(self, head_dimension):
        if (self.algorithm != 'sdpa' or self.probability_dropout is not None or self.query_scale_phases
                or self.score_scale != head_dimension**-0.5
                or self.score_operand_dtype != torch.bfloat16):
            raise ValueError('attention execution boundaries need a separate native owner; '
                             'pre-scaled Q/eager probability rounding is not default Flash')

    def requires_streamed_sdpa(self):
        """Only observed BF16 SDPA, with every query rounding phase retained.

        Eager softmax/probability rounding and FP32 query operands are different
        owners. A reciprocal alone does not encode the original mul/div operation.
        """
        if (self.algorithm != 'sdpa' or self.probability_dropout is not None or self.score_operand_dtype != torch.bfloat16
                or self.score_output_dtype is not None or self.probability_dtype is not None
                or not math.isfinite(self.score_scale) or self.score_scale <= 0
                or len(self.query_scale_operations) != len(self.query_scale_phases)):
            raise ValueError('attention execution needs an observed BF16 streamed SDPA contract')
        self._require_bf16_query_phases()

    def _require_bf16_query_phases(self):
        if len(self.query_scale_operations) != len(self.query_scale_phases):
            raise ValueError('query scale operations must preserve observed mul/div and BF16 phases')
        for (operation, scalar), phase in zip(self.query_scale_operations,self.query_scale_phases):
            if (operation not in ('mul','div') or isinstance(scalar,bool)
                    or not isinstance(scalar,(int,float)) or not math.isfinite(scalar) or scalar <= 0
                    or phase != (float(scalar) if operation=='mul' else 1.0/float(scalar))):
                raise ValueError('query scale operations must preserve observed mul/div and BF16 phases')
        if self.query_scale_operations:
            from tt_finetune.kernels.tt_lang_bf16_scalar_boundary import scalar_boundary_bits
            scalar_boundary_bits(self.query_scale_operations)

    def uses_existing_implicit_owner(self,head_dimension):
        return (not head_dimension%64 and not self.query_scale_phases
                and self.score_scale == head_dimension**-.5)

    def requires_bounded_eager(self):
        """Gate only the represented post-position eager arithmetic.

        This does not qualify a layer, mask, dropout or positional owner. The
        unrotated projection bridge owns any observed BF16 query phases before
        the score operand cast. Placement relative to rotary remains rejected
        by layer admission; do not invent that ordering.
        """
        if (self.algorithm != 'eager'
                or self.score_operand_dtype not in (torch.bfloat16,torch.float32)
                or self.score_output_dtype != self.score_operand_dtype
                or self.probability_dtype != torch.bfloat16
                or self.softmax_input_dtype not in (torch.bfloat16,torch.float32)
                or self.softmax_output_dtype != self.softmax_input_dtype):
            raise ValueError('bounded eager attention needs represented score/softmax/probability boundaries')
        self._require_bf16_query_phases()
        product=1.0
        for operation,scalar,dtype in self.score_scale_operations:
            if (operation not in ('mul','div') or isinstance(scalar,bool)
                    or not isinstance(scalar,(int,float)) or not math.isfinite(scalar) or scalar <= 0
                    or dtype != self.score_output_dtype):
                raise ValueError('eager score phases must retain typed positive mul/div operations')
            product *= float(scalar) if operation=='mul' else 1.0/float(scalar)
        if not math.isfinite(product) or product <= 0 or product != self.score_scale:
            raise ValueError('eager score phases do not reproduce the observed score scale')
        if self.probability_dropout is not None:
            from .dense_dropout import DenseDropoutSite
            if not isinstance(self.probability_dropout,DenseDropoutSite) or self.probability_dropout.dtype!=self.probability_dtype:
                raise ValueError('eager dropout must retain its actual typed probability consumer')

    def requires_promoted_fp32_eager(self, head_dimension):
        """Distinct FP32 lifted-mask contract; BF16 guards above are unchanged."""
        from .dense_promoted_dropout import PromotedProbabilityDropoutSite
        divisor = float(torch.tensor(math.sqrt(head_dimension), dtype=torch.float32))
        if (self.algorithm != 'eager' or self.query_scale_phases or self.query_scale_operations
                or self.position_provenance
                or any(dtype != torch.float32 for dtype in (self.score_operand_dtype,
                    self.score_output_dtype, self.probability_dtype,
                    self.softmax_input_dtype, self.softmax_output_dtype))
                or self.score_scale_operations != (('div', divisor, torch.float32),)
                or self.score_scale != 1. / divisor
                or not isinstance(self.probability_dropout, PromotedProbabilityDropoutSite)):
            raise ValueError('attention does not match the distinct FP32 lifted-mask eager contract')

    def provenance(self):
        result=dict(algorithm=self.algorithm,query_scale_operations=self.query_scale_operations,
                    query_scale_phases=self.query_scale_phases,score_scale=self.score_scale,
                    score_operand_dtype=str(self.score_operand_dtype),
                    score_output_dtype=str(self.score_output_dtype),probability_dtype=str(self.probability_dtype),
                    score_scale_operations=tuple((o,s,str(d)) for o,s,d in self.score_scale_operations),
                    softmax_input_dtype=str(self.softmax_input_dtype),
                    softmax_output_dtype=str(self.softmax_output_dtype),
                    eager_mask=dict(self.eager_mask_provenance) if self.eager_mask_provenance else None)
        if self.probability_dropout is not None:
            result['probability_dropout']=self.probability_dropout.provenance()
        if self.position_provenance:
            result['position']=dict(self.position_provenance)
        if self.sdpa_source_call:
            result['actual_sdpa_source_call']=dict(self.sdpa_source_call)
        return result


class _AttentionObserved(Exception):
    pass


class ObservedSDPATrainingDropout(ValueError):
    """Actual opaque positive-dropout consumer, not a config-field guess.

    This remains an admission error. The loader may use it to select an
    explicit spelling only when the user did not select an attention backend.
    """

    def __init__(self, probability):
        self.probability = float(probability)
        super().__init__('native attention does not own observed SDPA training dropout')


class _ConstantProjection(nn.Module):
    def __init__(self, width, role, observer, dtype=torch.bfloat16):
        super().__init__()
        self.width,self.role,self.observer,self.dtype = width,role,observer,dtype

    def forward(self, hidden):
        value = torch.ones((*hidden.shape[:-1],self.width),dtype=self.dtype)
        keyed = getattr(self.observer, 'masked_compact_kv', None)
        if keyed is not None and self.role in ('k', 'v'):
            # Distinct channel, head and token words expose wrong KV expansion
            # order. Identity rotary tables leave the keyed data unchanged.
            heads, dimension = self.observer.masked_kv_geometry
            words = torch.arange(value.numel(), dtype=torch.int64).reshape(value.shape)
            shifted = words + (19 if self.role == 'k' else 83)
            value = (((shifted * 31 + shifted // dimension * 7) % 113) - 56).to(self.dtype)
            keyed[self.role] = value.reshape(*value.shape[:-1], heads, dimension).transpose(1, 2)
        self.observer.tag(value,self.role)
        if hasattr(self.observer, 'flat_projected'):
            self.observer.flat_projected[self.role] = value
        return value


class _ExecutionObservation(TorchDispatchMode):
    # Install the dispatch and function modes separately (their context-manager
    # implementations differ). Retain tagged tensors to prevent id reuse.
    def __init__(self,position_observation=None):
        TorchDispatchMode.__init__(self)
        self.tags,self.retained,self.query_phases = {},[],[]
        self.query_operations = []
        self.contract = None
        self.first_score = None
        self.score_scale = 1.0
        self.probability_dtype = None
        self.score_operations = []
        self.softmax_input_dtype = self.softmax_output_dtype = None
        self.probability_dropout = None
        self.expected_dropout_shape = None
        self.position_observation=position_observation
        self.expected_score_inputs=None

    def tag(self, value, role):
        self.tags[id(value)] = role
        self.retained.append(value)
        return value

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        name = str(function)
        kwargs = kwargs or {}
        if name in ('aten.bmm.default','aten.mm.default'):
            if self.first_score is None:
                q,k = args[:2]
                self.first_score = (q,k)
            elif self.tags.get(id(args[0])) == 'probability':
                self.probability_dtype = args[0].dtype
                q,k = self.first_score
                if self.expected_score_inputs is None:
                    expected=torch.ones_like(q,dtype=torch.bfloat16)
                    for operation,scalar in self.query_operations:
                        expected=expected*scalar if operation=='mul' else expected/scalar
                    expected=expected.to(q.dtype)
                    expected_key=torch.ones_like(k)
                else:
                    expected,expected_key=self.expected_score_inputs
                if (self.tags.get(id(q)) not in ('q','qkv','qk') or self.tags.get(id(k)) not in ('k','qkv','kv','qk')
                        or not torch.equal(q,expected) or not torch.equal(k,expected_key)):
                    raise ValueError('unrepresented query/key transformation before eager attention')
                self.contract = DenseAttentionExecutionContract('eager',tuple(self.query_phases),
                    self.score_scale,q.dtype,self.score_output_dtype,self.probability_dtype,
                    tuple(self.query_operations),tuple(self.score_operations),
                    self.softmax_input_dtype,self.softmax_output_dtype,
                    probability_dropout=self.probability_dropout)
                raise _AttentionObserved()
            else:
                raise ValueError('unrepresented additional attention matrix multiplication')
            result = function(*args,**kwargs)
            self.score_output_dtype = result.dtype
            self.tag(result,'scores')
            return result
        role = self.tags.get(id(args[0])) if args and isinstance(args[0],torch.Tensor) else None
        scalar = args[1] if len(args) > 1 else None
        result = function(*args,**kwargs)
        if name in ('aten.split.Tensor','aten.split_with_sizes.default') and role in ('qkv','kv','qk'):
            # A mapped fused projection may partition its feature axis before
            # arranging heads. Keep lineage only for a complete feature split;
            # numerical equality alone must not launder unknown transformations.
            dimension=(args[2] if len(args)>2 else 0)%args[0].ndim
            if (dimension==args[0].ndim-1 and isinstance(result,(tuple,list))
                    and all(isinstance(value,torch.Tensor) and value.ndim==args[0].ndim for value in result)
                    and sum(value.shape[-1] for value in result)==args[0].shape[-1]):
                for value in result:
                    self.tag(value,role)
        if name in ('aten.view.default','aten._unsafe_view.default','aten.transpose.int',
                    'aten.permute.default','aten.expand.default','aten.clone.default',
                    'aten._to_copy.default','aten.alias.default','aten.slice.Tensor',
                    'aten.unsqueeze.default','aten.squeeze.dim','aten.squeeze.default','aten.detach.default'):
            if role is not None:
                self.tag(result,role)
        elif name=='aten.select.int' and role in ('q','kv','qk','v') and getattr(self,'partial_transport_proven',False):
            # Only after independent head/token/channel-distinct Q/K/PV proof.
            # Legacy eager observers retain their existing select rejection.
            self.tag(result,role)
        elif name in ('aten.mul.Tensor','aten.div.Tensor') and role in ('q','qkv','scores'):
            # A frozen scalar tensor (e.g. sqrt(D) in eager attention) is not
            # a Python reciprocal. Preserve its actual value, operation and
            # result dtype. Vector/scaled-mask arithmetic is not a scalar phase.
            if isinstance(scalar,torch.Tensor) and scalar.ndim == 0 and scalar.device.type == 'cpu':
                scalar=float(scalar)
            if isinstance(scalar,bool) or not isinstance(scalar,(int,float)):
                if role in ('q','qkv'):
                    # Vector rotary arithmetic belongs to the existing
                    # position descriptor, not a scalar scaling phase. Keep
                    # the original observer behavior; the actual SDPA probe
                    # still checks identity-position Q/K against known phases.
                    return result
                raise ValueError('unrepresented attention scalar operation')
            if not math.isfinite(scalar) or scalar <= 0:
                raise ValueError('attention scalar operation must be finite and positive')
            scale = float(scalar) if name == 'aten.mul.Tensor' else 1.0/float(scalar)
            if role in ('q','qkv'):
                if args[0].dtype != torch.bfloat16 or result.dtype != torch.bfloat16:
                    raise ValueError('query scale needs an observed BF16 operation before the score operand cast')
                self.query_phases.append(scale)
                self.query_operations.append(('mul' if name=='aten.mul.Tensor' else 'div',float(scalar)))
                self.tag(result,role)
            elif role == 'scores':
                self.score_scale *= scale
                self.score_operations.append(('mul' if name=='aten.mul.Tensor' else 'div',
                                              float(scalar),result.dtype))
                self.tag(result,role)
        elif name in ('aten.add.Tensor','aten.add_.Tensor','aten.where.self','aten.maximum.default'):
            # Masks affect score values, not their multiply/softmax boundaries.
            # Mask semantics remain a separate architecture admission gate.
            tagged = [self.tags.get(id(v)) for v in args if isinstance(v,torch.Tensor)]
            if 'scores' in tagged:
                self.tag(result,'scores')
        elif name == 'aten._softmax.default' and role == 'scores':
            self.softmax_input_dtype,self.softmax_output_dtype=args[0].dtype,result.dtype
            self.tag(result,'probability')
        return result


class _ObserveExecutionSDPA(TorchFunctionMode):
    def __init__(self, observer, dropout_namespace=None, promoted_fp32=False, functional_site=None,
                 functional_geometry=None):
        super().__init__()
        self.observer = observer
        self.dropout_namespace=dropout_namespace
        self.promoted_fp32=promoted_fp32
        self.functional_site=functional_site
        self.functional_geometry=functional_geometry

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if (function is torch.matmul and self.observer.position_observation is not None
                and len(args)>=2 and args[0].ndim==args[1].ndim==4):
            left,right=args[:2]
            position=self.observer.position_observation
            if left.shape[:2]!=right.shape[:2] or left.shape[0]!=1 or left.shape[-1]!=right.shape[-2]:
                raise ValueError('observed interleaved score requires actual B1 nonbroadcast head geometry')
            if self.observer.first_score is None:
                sine,cosine=position.tables(2)
                value=torch.ones(1,2,position.query_heads,position.head_dimension,dtype=torch.bfloat16)
                prefix=value[...,:position.rotary_dimension]
                rotated=torch.stack((-prefix[...,1::2],prefix[...,::2]),-1).flatten(-2)
                expected=prefix*cosine.repeat_interleave(2,-1).unsqueeze(2)+rotated*sine.repeat_interleave(2,-1).unsqueeze(2)
                expected=(torch.cat((expected,value[...,position.rotary_dimension:]),-1)
                    if position.split_prefix_tail else expected).transpose(1,2)
                def words(a,b):
                    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
                        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
                if position.query_heads!=position.kv_heads or not words(left,expected) or not words(right,expected.transpose(-1,-2)):
                    raise ValueError('actual score operands differ from independently observed interleaved position')
                self.observer.tag(left,'q')
                self.observer.tag(right,'k')
                self.observer.expected_score_inputs=(expected.reshape(-1,*expected.shape[-2:]),
                    expected.transpose(-1,-2).reshape(-1,expected.shape[-1],expected.shape[-2]))
            elif self.observer.tags.get(id(left))!='probability':
                raise ValueError('unrepresented high-level matmul after interleaved score')
            # Tiny CPU probe only. Keep this actual declared matmul consumer
            # as bmm rather than laundering arbitrary einsum permutations.
            output=torch.bmm(left.reshape(-1,*left.shape[-2:]),right.reshape(-1,*right.shape[-2:]))
            return output.reshape(*left.shape[:-2],left.shape[-2],right.shape[-1])
        if function is F.dropout and self.dropout_namespace is not None:
            kwargs=kwargs or {}
            probability=kwargs.get('p',args[1] if len(args)>1 else .5)
            training=kwargs.get('training',args[2] if len(args)>2 else True)
            inplace=kwargs.get('inplace',args[3] if len(args)>3 else False)
            if training and probability != 0:
                from .dense_dropout import DenseDropoutSite
                source=kwargs.get('input',args[0] if args else None)
                if (inplace or self.observer.tags.get(id(source))!='probability'
                        or self.observer.probability_dropout is not None
                        or self.observer.expected_dropout_shape is not None
                           and tuple(source.shape) != self.observer.expected_dropout_shape):
                    raise ValueError('attention dropout has an unrepresented consumer/order/in-place boundary')
                site_type=DenseDropoutSite
                if self.promoted_fp32:
                    from .dense_promoted_dropout import PromotedProbabilityDropoutSite
                    site_type=PromotedProbabilityDropoutSite
                identity=self.dropout_namespace+'.probability'
                if self.functional_site is not None:
                    site=self.functional_site
                    if site.identity!=identity or site.probability!=probability or site.torch_dtype!=source.dtype:
                        raise ValueError('functional dropout differs from the actual observed probability')
                    self.observer.probability_dropout=site
                elif self.functional_geometry is not None:
                    from .dense_phased_dropout import PhasedDropoutSite

                    ordinal,shape=self.functional_geometry
                    if source.dtype!=torch.float32:
                        raise ValueError('promoted probability needs its actual FP32 functional consumer')
                    self.observer.probability_dropout=PhasedDropoutSite(identity,'forward',ordinal,
                        float(probability),shape,'f32','functional_dropout')
                else:
                    self.observer.probability_dropout=site_type(identity,probability,source.dtype)
                # Observation of a real call, not dropout disabling in a live
                # model. The independent common-mask controls own numerics.
                return self.observer.tag(source.clone(),'probability')
        if function is F.scaled_dot_product_attention:
            kwargs = kwargs or {}
            q,k,v = args[:3]
            expected_shape=getattr(self.observer,'expected_implicit_causal_shape',None)
            if expected_shape is not None and any(value.shape!=expected_shape for value in (q,k,v)):
                raise ValueError('implicit causal SDPA changed the observed batch/head geometry')
            dropout = kwargs.get('dropout_p', args[4] if len(args) > 4 else 0.0)
            if not isinstance(dropout, (int, float)) or float(dropout) != 0.0:
                if (not isinstance(dropout,bool) and isinstance(dropout,(int,float))
                        and math.isfinite(dropout) and 0 < dropout < 1):
                    raise ObservedSDPATrainingDropout(dropout)
                raise ValueError('native attention does not own observed SDPA training dropout')
            # Neither casts nor unobserved query math may be smuggled into the
            # default owner. Position zero of supplied identity rotary tables
            # must leave the constant projection unchanged except known phases.
            expected = torch.ones_like(q[...,0,:])
            for operation,scalar in self.observer.query_operations:
                expected = expected*scalar if operation=='mul' else expected/scalar
            keyed = getattr(self.observer, 'masked_compact_kv', None)
            if not torch.equal(q[...,0,:],expected) or (
                    keyed is None and not torch.equal(k[...,0,:],torch.ones_like(k[...,0,:]))):
                raise ValueError('unrepresented query/key transformation before SDPA')
            scale = kwargs.get('scale')
            mask=kwargs.get('attn_mask',args[3] if len(args)>3 else None)
            causal=kwargs.get('is_causal',args[5] if len(args)>5 else False)
            enable_gqa=kwargs.get('enable_gqa',False)
            actual_call=(('enable_gqa',enable_gqa),('mask_is_none',mask is None),
                ('is_causal',causal),('query_heads',q.shape[-3] if q.ndim>=3 else None),
                ('key_heads',k.shape[-3] if k.ndim>=3 else None),
                ('value_heads',v.shape[-3] if v.ndim>=3 else None),
                ('qkv_dtypes',(str(q.dtype),str(k.dtype),str(v.dtype))))
            supplied=getattr(self.observer,'required_original_boolean_mask',None)
            if supplied is not None:
                if (mask is None or mask.dtype!=torch.bool or mask.shape!=supplied.shape
                        or mask.untyped_storage()._cdata!=supplied.untyped_storage()._cdata
                        or not torch.equal(mask,supplied)):
                    raise ValueError('Observed module did not forward the supplied boolean mask unchanged')
                if set(keyed) != {'k','v'} or any(t.ndim != 4 for t in (q,k,v)):
                    raise ValueError('Original explicit-mask Q/K/V geometry was not observed')
                heads = q.shape[1]
                kv_heads, _ = self.observer.masked_kv_geometry
                if heads % kv_heads or any(not torch.equal(observed, keyed[role].repeat_interleave(
                        heads // kv_heads, dim=1)) for role, observed in (('k', k), ('v', v))):
                    raise ValueError('Explicit-mask SDPA changed compact K/V head membership or order')
                actual_call += (('explicit_mask_scale',scale is not None),('original_boolean_mask_operand',True),
                                ('observed_kv_mode','mha' if heads == kv_heads else 'repeat_kv'))
            self.observer.contract = DenseAttentionExecutionContract('sdpa',tuple(self.observer.query_phases),
                q.shape[-1]**-0.5 if scale is None else float(scale),q.dtype,None,None,
                tuple(self.observer.query_operations),sdpa_source_call=actual_call)
            raise _AttentionObserved()
        return function(*args,**(kwargs or {}))


def observe_attention_execution_contract(attention, *, projection_attributes, query_heads,
                                         kv_heads, head_dimension, hidden_dimension, rotary_dimension=0,
                                         dropout_namespace=None,probe_attention_mask=None,position_observation=None,
                                         cached_position_observation=None,_partial_projection_observation=None,
                                         flat_qk_norm_observation=None,_execution_observer=None,
                                         _promoted_fp32=False, _flattened_dropout_batch=1,
                                         _implicit_causal_batch=1, _split_functional_dropout_batch=1,
                                         _promoted_functional_site=None,_promoted_fused_layout=None,
                                         _promoted_functional_geometry=None, require_original_boolean_mask=False):
    """Tiny BF16 actual-call probe; no model mutation, RNG drift or silicon.

    ``projection_attributes`` comes from the architecture mapping, not a
    checkpoint/class identity. Unknown consumers fail closed.
    """
    partial_roles = set(projection_attributes) in ({'q','kv'}, {'qk','v'})
    batch = _flattened_dropout_batch
    if (type(batch) is not int or batch < 1 or batch > 1 and (
            set(projection_attributes) != {'q','k','v'} or query_heads != kv_heads or rotary_dimension
            or dropout_namespace is None or position_observation is not None or cached_position_observation is not None
            or flat_qk_norm_observation is not None or _execution_observer is not None or _promoted_fp32
            or probe_attention_mask is None or tuple(probe_attention_mask.shape) != (batch,1,2,2))):
        raise ValueError('flattened dropout batch probe requires its actual separate MHA caller and mask')
    if (type(_implicit_causal_batch) is not int or _implicit_causal_batch<1
            or _implicit_causal_batch>1 and (batch!=1 or set(projection_attributes)!={'q','k','v'}
                or query_heads!=kv_heads or rotary_dimension or position_observation is not None
                or cached_position_observation is not None or flat_qk_norm_observation is not None
                or _execution_observer is not None or _promoted_fp32 or probe_attention_mask is not None)):
        raise ValueError('implicit causal batch probe requires actual unrotated separate MHA')
    split_batch=_split_functional_dropout_batch
    if type(split_batch) is not int or split_batch<1:
        raise ValueError('split-half functional probe needs an actual positive batch')
    if split_batch>1:
        from .dense_bf16_split_position_observation import BF16SplitExecutionObservation
        if (batch!=1 or _implicit_causal_batch!=1 or type(_execution_observer) is not BF16SplitExecutionObservation
                or _execution_observer.batch!=split_batch or _execution_observer.position is None
                or set(projection_attributes)!={'q','k','v'} or not rotary_dimension
                or query_heads<=kv_heads or query_heads%kv_heads or dropout_namespace is None
                or position_observation is not None or cached_position_observation is not None
                or flat_qk_norm_observation is not None or _promoted_fp32
                or probe_attention_mask is None or tuple(probe_attention_mask.shape)!=(split_batch,1,2,2)):
            raise ValueError('split-half functional probe needs actual separate grouped rotary, mask and batch')
    batch=max(batch,_implicit_causal_batch,split_batch)
    promoted_layout = (set(projection_attributes) == {'qkv'} and query_heads == kv_heads
        or set(projection_attributes) == {'q', 'kv'} and kv_heads == 1)
    if _promoted_fp32 and (type(_promoted_fp32) is not bool or rotary_dimension
            or not promoted_layout
            or position_observation is not None or cached_position_observation is not None
            or flat_qk_norm_observation is not None or _execution_observer is not None):
        raise ValueError('promoted observation needs its distinct unrotated fused MHA or partial flat-MQA consumer')
    functional = _promoted_functional_site
    discovery = _promoted_functional_geometry
    promoted_functional=functional is not None or discovery is not None
    if promoted_functional:
        from .dense_phased_dropout import PhasedDropoutSite
        from .dense_qkv_observation import FusedQKVObservation,observe_fused_qkv_layout
        if functional is not None:
            if (discovery is not None or type(functional) is not PhasedDropoutSite
                    or functional.api!='functional_dropout' or functional.torch_dtype!=torch.float32):
                raise ValueError('promoted functional probe needs one actual FP32 site authority')
            shape=functional.shape
        else:
            ordinal,shape=discovery
            if type(ordinal) is not int or ordinal<0:
                raise ValueError('promoted functional probe needs its actual graph consumer order')
        if (len(shape)!=4 or shape[1]!=query_heads or shape[2]!=shape[3]
                or batch!=1 or _promoted_fp32 or rotary_dimension or set(projection_attributes)!={'qkv'}
                or not 0<kv_heads<=query_heads or query_heads%kv_heads
                or dropout_namespace is None or probe_attention_mask is None
                or position_observation is not None or cached_position_observation is not None
                or flat_qk_norm_observation is not None or _execution_observer is not None):
            raise ValueError('promoted functional dropout needs its real fused QKV, mask and RNG site')
        batch=shape[0]
        fused=_promoted_fused_layout
        if fused is None:
            fused=observe_fused_qkv_layout(attention,projection_attribute=projection_attributes['qkv'],
                query_heads=query_heads,kv_heads=kv_heads,head_dimension=head_dimension,
                hidden_dimension=hidden_dimension,batch_size=batch)
        if (tuple(probe_attention_mask.shape)!=(batch,1,2,2) or type(fused) is not FusedQKVObservation
                or fused.layout is None or (fused.layout.query_heads,fused.layout.kv_heads,fused.layout.head_dimension)
                !=(query_heads,kv_heads,head_dimension)
                or query_heads!=kv_heads and fused.intercepted_operation!='grouped QK score and PV'):
            reason=getattr(fused,'reason','invalid fused observation')
            raise ValueError(f'promoted functional probe cannot prove its actual fused projection: {reason}')
    elif _promoted_fused_layout is not None:
        raise ValueError('observed promoted layout requires its typed functional dropout site')
    if partial_roles:
        from .dense_partial_qkv_observation import observe_partial_qkv_layout, PartialQKVObservation
        if rotary_dimension or position_observation is not None or cached_position_observation is not None:
            raise ValueError('partial QKV positional/scalar ownership needs a distinct actual consumer contract')
        partial = _partial_projection_observation
        if partial is None:
            partial = observe_partial_qkv_layout(attention, projection_attributes=projection_attributes,
                query_heads=query_heads, kv_heads=kv_heads, head_dimension=head_dimension,
                hidden_dimension=hidden_dimension)
        if not isinstance(partial,PartialQKVObservation):
            raise ValueError('partial arithmetic requires actual typed projection observation')
        if partial.layout is None:
            raise ValueError(f'unrepresented actual partial QKV consumer: {partial.reason}')
        if (set(partial.layout.widths)!=set(projection_attributes) or partial.observed_tokens!=(2,3)
                or (partial.layout.query_heads,partial.layout.kv_heads,partial.layout.head_dimension)
                != (query_heads,kv_heads,head_dimension)):
            raise ValueError('partial projection observation differs from actual arithmetic geometry')
        if _promoted_fp32 and (partial.layout.ordering != 'concat_kv'
                or partial.layout.projection_order != ('q', 'kv')
                or partial.consumer_kind != 'eager' or partial.score_geometry != 'flattened_mqa'):
            raise ValueError('promoted partial observation requires actual q-then-concat-KV flattened eager consumers')
    elif _partial_projection_observation is not None:
        raise ValueError('nonpartial arithmetic must not receive a partial projection observation')
    if cached_position_observation is not None:
        from .dense_cached_split_position_observation import CachedSplitPositionObservation
        from .dense_cached_split_attention import observed_cached_split_attention_contract
        position = cached_position_observation
        if (position_observation is not None or not isinstance(position, CachedSplitPositionObservation)
                or set(projection_attributes) != {'qkv'}
                or (position.query_heads, position.kv_heads, position.head_dimension, position.rotary_dimension)
                    != (query_heads, kv_heads, head_dimension, rotary_dimension)):
            raise ValueError('cached position observation differs from actual mapped score geometry')
        return observed_cached_split_attention_contract(attention, position=position,
            projection_attribute=projection_attributes['qkv'], hidden_dimension=hidden_dimension,
            probe_attention_mask=probe_attention_mask)
    if position_observation is not None:
        from .dense_interleaved_position_observation import InterleavedPositionObservation
        if (not isinstance(position_observation,InterleavedPositionObservation)
                or (position_observation.query_heads,position_observation.kv_heads,
                    position_observation.head_dimension,position_observation.rotary_dimension)!=
                    (query_heads,kv_heads,head_dimension,rotary_dimension)):
            raise ValueError('position observation differs from actual score geometry')
    observer = _ExecutionObservation(position_observation) if _execution_observer is None else _execution_observer
    if (not isinstance(observer, _ExecutionObservation)
            or observer.position_observation != position_observation
            or _execution_observer is not None and (partial_roles or flat_qk_norm_observation is not None)):
        raise ValueError('distinct score observer needs its matching actual nonpartial/non-QK-norm consumer')
    if _flattened_dropout_batch!=1:
        observer.expected_dropout_shape = (batch * query_heads, 2, 2)
    if promoted_functional:
        observer.expected_dropout_shape=(batch,query_heads,2,2)
    if split_batch!=1:
        observer.expected_dropout_shape=(split_batch,query_heads,2,2)
    if _implicit_causal_batch!=1:
        observer.expected_implicit_causal_shape=(batch,query_heads,2,head_dimension)
    if flat_qk_norm_observation is not None:
        from .dense_flat_qk_norm import DenseFlatQKNormObservation
        actual = flat_qk_norm_observation
        if (not isinstance(actual, DenseFlatQKNormObservation) or set(projection_attributes) != {'q', 'k', 'v'}
                or actual.query_caller.hidden_width != query_heads * head_dimension
                or actual.key_caller.hidden_width != kv_heads * head_dimension
                or position_observation is not None or cached_position_observation is not None):
            raise ValueError('flat Q/K norm observer differs from actual separate projection geometry')
        observer.flat_projected = {}
        observer.flat_norm_calls = {'q': 0, 'k': 0}
    observer.partial_transport_proven = partial_roles
    from .dense_input_edges import _isolated_modules
    view = _isolated_modules(attention)
    # from_pretrained commonly leaves the original in eval mode. Observe the
    # requested TRAINING consumer, including config-only functional dropout;
    # do not call .train(), which would mutate shared original child modules.
    view.train()
    for role,attribute in projection_attributes.items():
        if not attribute:
            raise ValueError('attention projection probe needs observed module paths')
        owner = view
        components = attribute.split('.')
        for component in components[:-1]:
            original = owner._modules.get(component)
            if original is None:
                raise ValueError('attention projection probe path is not an actual module')
            child = copy(original)
            child._modules = dict(original._modules)
            owner._modules[component] = child
            owner = child
        if components[-1] not in owner._modules:
            raise ValueError('attention projection probe path is not an actual module')
        width = (partial.layout.widths[role] if partial_roles else
                 (query_heads+2*kv_heads)*head_dimension if role == 'qkv' else
                 (query_heads if role == 'q' else kv_heads)*head_dimension)
        owner._modules[components[-1]] = _ConstantProjection(width,role,observer,
            dtype=torch.float32 if _promoted_fp32 or promoted_functional else torch.bfloat16)
    if flat_qk_norm_observation is not None:
        from .dense_flat_qk_norm import _ObservedFlatNorm
        for role, attribute, caller in (
                ('q', actual.query_attribute, actual.query_caller), ('k', actual.key_attribute, actual.key_caller)):
            owner = view
            parts = attribute.split('.')
            for part in parts[:-1]:
                owner = owner._modules[part]
            if parts[-1] not in owner._modules:
                raise ValueError('flat Q/K norm observer needs an actual norm module path')
            owner._modules[parts[-1]] = _ObservedFlatNorm(observer, role, caller.hidden_width)
    if require_original_boolean_mask:
        if (not isinstance(probe_attention_mask,torch.Tensor) or probe_attention_mask.device.type!='cpu'
                or probe_attention_mask.dtype!=torch.bool or probe_attention_mask.shape!=(batch,1,2,2)
                or set(projection_attributes) != {'q','k','v'}):
            raise ValueError('Original boolean mask observation requires the actual BF16 caller probe shape')
        observer.required_original_boolean_mask=probe_attention_mask
        observer.masked_kv_geometry=(kv_heads,head_dimension)
        observer.masked_compact_kv={}
    values = dict(hidden_states=torch.zeros(batch,2,hidden_dimension,dtype=torch.bfloat16),attention_mask=probe_attention_mask,
        residual=torch.zeros(batch,2,hidden_dimension,dtype=torch.bfloat16),head_mask=None,layer_head_mask=None,
        layer_past=None,past_key_value=None,past_key_values=None,output_attentions=False,use_cache=False,
        key_value_states=None,cache_position=torch.arange(2),position_ids=torch.arange(2).reshape(1,2).expand(batch,2),
        position_embeddings=(torch.ones(batch,2,rotary_dimension,dtype=torch.bfloat16),
                             torch.zeros(batch,2,rotary_dimension,dtype=torch.bfloat16)))
    signature = inspect.signature(view.forward)
    missing = [name for name,p in signature.parameters.items() if p.default is inspect.Parameter.empty
               and p.kind not in (p.VAR_POSITIONAL,p.VAR_KEYWORD) and name not in values]
    if missing:
        raise ValueError(f'unrepresented required attention probe inputs: {missing}')
    try:
        with torch.random.fork_rng(devices=[]),torch.no_grad(),observer,_ObserveExecutionSDPA(
                observer,dropout_namespace,promoted_fp32=_promoted_fp32,functional_site=functional,
                functional_geometry=discovery):
            view(**{name:values[name] for name in signature.parameters if name in values})
    except _AttentionObserved:
        pass
    if observer.contract is None:
        raise ValueError('attention execution boundaries were not observable')
    if promoted_functional and (observer.contract.algorithm!='eager' or observer.contract.probability_dropout is None
            or functional is not None and observer.contract.probability_dropout!=functional):
        raise ValueError('Fused grouped probability was not observed at its actual functional consumer')
    if _flattened_dropout_batch!=1 and (observer.contract.algorithm != 'eager' or observer.probability_dropout is None):
        raise ValueError('batched probability RNG was not observed at the actual flattened consumer')
    if _implicit_causal_batch!=1:
        call=dict(observer.contract.sdpa_source_call)
        if (observer.contract.algorithm!='sdpa' or call.get('is_causal') is not True
                or call.get('mask_is_none') is not True):
            raise ValueError('batched unrotated attention requires the actual causal SDPA call')
    if flat_qk_norm_observation is not None and observer.flat_norm_calls != {'q': 1, 'k': 1}:
        raise ValueError('flat Q/K norm must have exactly one actual consumer for each projection')
    return observer.contract


def observed_model_attention_dropout(model):
    """Inspect actual probability consumers independently of residual dropout.

    Uses mapped roles and isolated tiny TRAINING calls. Does not change model
    state, infer execution from a config name, admit a model, or run a real
    projection/model. Unknown consumers raise instead of masquerading as zero.
    """
    from tt_finetune.architecture import describe_model

    descriptor, mapping = describe_model(model, dtype='bfloat16')
    if descriptor.moe is not None or not mapping.layers:
        raise ValueError('attention dropout observation requires mapped dense layers')
    observed = False
    for layer in mapping.layers:
        attention = model.get_submodule(layer.attention_path)
        try:
            contract = observe_attention_execution_contract(attention,
                projection_attributes={projection.role:projection.path.removeprefix(layer.attention_path+'.')
                    for projection in layer.projections if projection.role in ('q','k','v','qkv','kv','qk')},
                query_heads=descriptor.attention_heads, kv_heads=descriptor.kv_heads,
                head_dimension=descriptor.head_dimension, hidden_dimension=descriptor.hidden_size,
                rotary_dimension=descriptor.rope.rotary_dimension,
                dropout_namespace=f'decoder.layer.{layer.index}.attention')
        except ObservedSDPATrainingDropout:
            observed = True
        else:
            observed = observed or contract.probability_dropout is not None
    return observed
