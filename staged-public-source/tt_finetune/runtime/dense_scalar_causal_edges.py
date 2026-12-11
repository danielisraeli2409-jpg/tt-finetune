"""Observed scalar phases BEFORE/AFTER frozen head plus actual logits cast.

Pre-head division cannot move after GEMM. Real outer callable/input adjoints
are checked with independent decoder/logit leaves, not real projections. The
head, final norm and existing causal-loss spelling keep separate owners.
"""
from dataclasses import dataclass, field
import hashlib
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules
from .dense_projection import DenseDestinations
from .dense_scaled_block import apply_bf16_scalar_phase
from .dense_softcap_causal_edges import _Decoder


def _cpu_replay(source, phases):
    for op, scalar, dtype in phases:
        source = (source * scalar if op == 'mul' else source / scalar) if op != 'cast' else source.to(dtype)
    return source


@dataclass(frozen=True)
class DenseScalarOutputContract:
    hidden_features: int
    vocabulary_size: int
    pre_head_phases: tuple
    post_head_phases: tuple
    caller_sha256: str

    def __post_init__(self):
        if (self.hidden_features <= 0 or self.vocabulary_size <= 0
                or not self.pre_head_phases and not self.post_head_phases
                or not isinstance(self.caller_sha256, str) or len(self.caller_sha256) != 64):
            raise ValueError('scalar head needs a real outer phase observation')
        for phases, output in ((self.pre_head_phases, False), (self.post_head_phases, True)):
            for index, (op, scalar, dtype) in enumerate(phases):
                if op == 'cast':
                    if not output or index != len(phases) - 1 or scalar is not None or dtype != torch.float32:
                        raise ValueError('scalar head only owns the actual final FP32 logit cast')
                elif (op not in ('mul', 'div') or type(scalar) not in (int, float)
                        or not math.isfinite(scalar) or scalar <= 0 or dtype != torch.bfloat16):
                    raise ValueError('scalar head only owns positive wrapped BF16 phases before optional final cast')

    def provenance(self):
        encode = lambda phases: tuple((op, scalar, str(dtype)) for op, scalar, dtype in phases)
        return dict(contract='actual_outer_pre_post_frozen_head_wrapped_scalar_and_final_cast_v1',
            hidden_features=self.hidden_features, vocabulary_size=self.vocabulary_size,
            pre_head_phases=encode(self.pre_head_phases), post_head_phases=encode(self.post_head_phases),
            caller_sha256=self.caller_sha256, outer_cpu_input_adjoints_observed=True,
            projection_numerics_observed=False, native_numerical_accepted=False, lifecycle_accepted=False)


@dataclass(frozen=True)
class DensePlainOutputContract:
    """Observed absence of outer arithmetic, distinct from a scalar owner."""
    hidden_features:int
    vocabulary_size:int
    caller_sha256:str
    pre_head_phases=()
    post_head_phases=()

    def __post_init__(self):
        if (self.hidden_features<=0 or self.vocabulary_size<=0
                or not isinstance(self.caller_sha256,str)or len(self.caller_sha256)!=64):
            raise ValueError('plain head requires its actual complete caller identity')

    def provenance(self):
        return dict(contract='actual_outer_plain_frozen_head_and_cpu_input_adjoint_v1',
            hidden_features=self.hidden_features,vocabulary_size=self.vocabulary_size,
            caller_sha256=self.caller_sha256,actual_outer_arithmetic_absent=True,
            projection_numerics_observed=False,native_numerical_accepted=False,lifecycle_accepted=False)


class _ScalarPrefix(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.tags, self.retained, self.phases = {}, [], []

    def tag(self, value):
        self.tags[id(value)] = True
        self.retained.append(value)
        return value

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        tagged = [v for v in args if isinstance(v, torch.Tensor) and id(v) in self.tags]
        if not tagged:
            return op(*args, **kwargs)
        if len(tagged) != 1 or args[0] is not tagged[0] or tagged[0].dtype != torch.bfloat16:
            raise ValueError('outer scalar phases must consume one full BF16 lineage')
        name = str(op)
        if name in ('aten.alias.default', 'aten.detach.default') and len(args) == 1 and not kwargs:
            return self.tag(op(*args))
        if name == 'aten._to_copy.default' and kwargs == {'dtype': torch.float32} and len(args) == 1:
            phase = ('cast', None, torch.float32)
        elif name in ('aten.mul.Tensor', 'aten.div.Tensor') and len(args) == 2 and not kwargs:
            scalar = args[1]
            if type(scalar) not in (int, float) or not math.isfinite(scalar) or scalar <= 0:
                raise ValueError('outer head prefix requires positive wrapped scalars')
            phase = ('mul' if name == 'aten.mul.Tensor' else 'div', scalar, torch.bfloat16)
        else:
            raise ValueError('unrepresented actual outer scalar operation: ' + name)
        result = op(*args, **kwargs)
        if result.shape != tagged[0].shape or result.dtype != phase[2]:
            raise ValueError('outer scalar prefix changes full head geometry/dtype')
        self.phases.append(phase)
        return self.tag(result)


class _ScalarHead(nn.Module):
    def __init__(self, flow, hidden, logits):
        super().__init__()
        self.flow, self.hidden, self.logits = flow, hidden, logits
        self.calls, self.pre_input, self.pre_phases = 0, None, None

    def forward(self, value):
        if (self.calls or value.shape != self.hidden.shape or value.dtype != torch.bfloat16
                or id(value) not in self.flow.tags):
            raise ValueError('actual outer head must consume one observed complete BF16 hidden lineage')
        self.calls += 1
        self.pre_input, self.pre_phases = value, tuple(self.flow.phases)
        self.flow.phases.clear()
        return self.flow.tag(self.logits)


class _ModuleHeadDecoderProbe(_Decoder):
    """Bind the actual decoder's positional/keyword ABI before opaque replay."""
    def __init__(self,source,decoder):
        super().__init__(source)
        self.signature=inspect.signature(decoder.forward)

    def forward(self,*args,**kwargs):
        actual=self.signature.bind_partial(*args,**kwargs).arguments
        output=super().forward(input_ids=actual.get('input_ids'),inputs_embeds=actual.get('inputs_embeds'))
        # Complete the standard optional decoder-result interface used by
        # outer causal callers. This probe has no cross-attention execution;
        # the original model/callable and all numerical tensors are untouched.
        output.cross_attentions=None
        return output


def observe_dense_scalar_output(model, canonical, *, allow_plain=False,allow_module_head=False):
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    prefix = getattr(base, 'base_model_prefix', None)
    decoder = getattr(base, prefix, None) if isinstance(prefix, str) and prefix else None
    if allow_module_head:
        # base_model_prefix may name a container while the actual causal
        # forward calls its nested decoder directly. Match the mapped original
        # module by identity, not a model/type/path-name special case.
        path=canonical.mapping.decoder_path
        actual=model.get_submodule(path)
        while getattr(actual.forward,'__func__',None)is nn.Module.forward:
            path,separator,_=path.rpartition('.')
            if not separator:
                raise ValueError('Mapped decoder container has no actual callable ancestor')
            actual=model.get_submodule(path)
        paths=[path for path,module in base.named_modules()if module is actual]
        if len(paths)!=1 or not paths[0]:
            raise ValueError('Module head needs its unique actual mapped decoder child')
        prefix,decoder=paths[0],actual
    head = base.get_output_embeddings()
    if type(allow_module_head)is not bool:
        raise ValueError('Opaque module head observation requires an explicit caller choice')
    standard_head=(isinstance(head,nn.Linear)and getattr(head.forward,'__func__',None)is nn.Linear.forward
        and head.bias is None)
    if (not isinstance(decoder,nn.Module)or decoder is base
            or(not standard_head and not(allow_module_head and isinstance(head,nn.Module)
                and isinstance(getattr(head,'weight',None),torch.Tensor)))
            or head.weight.requires_grad or head.weight.dtype != torch.bfloat16
            or head.weight.shape != canonical.lm_head_weight.shape
            or head.weight.untyped_storage()._cdata != canonical.lm_head_weight.untyped_storage()._cdata
            or head.weight.storage_offset() != canonical.lm_head_weight.storage_offset()
            or head.weight.stride() != canonical.lm_head_weight.stride() or canonical.global_projections):
        raise ValueError('scalar output requires actual decoder and frozen bias-free standard head')
    paths = [path for path, module in base.named_modules() if module is head]
    if len(paths) != 1 or not paths[0]:
        raise ValueError('scalar output needs one actual head child')
    function = inspect.unwrap(getattr(base.forward, '__func__', base.forward))
    checksum = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
    records = []
    for rows in (2, 3):
        hidden = torch.linspace(-4, 3, rows * head.weight.shape[1]).reshape(1, rows, -1).bfloat16().requires_grad_()
        logits = torch.linspace(-5, 6, rows * head.weight.shape[0]).reshape(1, rows, -1).bfloat16().requires_grad_()
        view, flow = _isolated_modules(base), _ScalarPrefix()
        decoder_stub = (_ModuleHeadDecoderProbe(flow.tag(hidden),decoder)
                        if allow_module_head else _Decoder(flow.tag(hidden)))
        head_stub = _ScalarHead(flow, hidden, logits)
        decoder_parent,_,decoder_name=prefix.rpartition('.')
        (view.get_submodule(decoder_parent)if decoder_parent else view)._modules[decoder_name]=decoder_stub
        parent, _, name = paths[0].rpartition('.')
        (view.get_submodule(parent) if parent else view)._modules[name] = head_stub
        ids = torch.arange(rows).reshape(1, rows) % canonical.embedding_weight.shape[0]
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), flow:
            output = view(input_ids=ids, use_cache=False, return_dict=True)
        result = getattr(output, 'logits', None)
        if (decoder_stub.calls != 1 or head_stub.calls != 1 or not isinstance(result, torch.Tensor)
                or result.shape != logits.shape or id(result) not in flow.tags
                or not result.requires_grad or getattr(output, 'loss', None) is not None):
            raise ValueError('outer scalar caller did not return the full observed head lineage')
        if allow_plain and not head_stub.pre_phases and not flow.phases:
            contract=DensePlainOutputContract(head.weight.shape[1],head.weight.shape[0],checksum)
        else:
            contract = DenseScalarOutputContract(head.weight.shape[1], head.weight.shape[0],
                head_stub.pre_phases, tuple(flow.phases), checksum)
        for source, actual, phases in ((hidden, head_stub.pre_input, contract.pre_head_phases),
                                      (logits, result, contract.post_head_phases)):
            gradient = torch.linspace(1.125, -.875, actual.numel()).reshape_as(actual).to(actual.dtype)
            with torch.enable_grad():
                replay = _cpu_replay(source, phases)
                dx, = torch.autograd.grad(actual, source, gradient, retain_graph=True)
                replay_dx, = torch.autograd.grad(replay, source, gradient)
            bits = lambda v: v.detach().contiguous().view(torch.uint8)
            if not torch.equal(bits(actual), bits(replay)) or not torch.equal(bits(dx), bits(replay_dx)):
                raise ValueError('outer scalar forward/input adjoint differs from actual phase replay')
        records.append(contract)
    if records[0] != records[1]:
        raise ValueError('outer scalar head phases depend on unrepresented token geometry')
    return records[0]


def observe_dense_head_output(model,canonical,*,allow_module_head=False):
    return observe_dense_scalar_output(model,canonical,allow_plain=True,allow_module_head=allow_module_head)


class _ScalarPhases(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, phases, destinations, prefix):
        ctx.shape, ctx.phases, ctx.destinations, ctx.prefix = source.shape, phases, destinations, prefix
        matrix = source.reshape(-1, source.shape[-1])
        for index, (op, scalar, dtype) in enumerate(phases):
            matrix = (matrix.to(dtype) if op == 'cast' else apply_bf16_scalar_phase(matrix,
                operation=op, scalar=scalar, destinations=destinations, name=f'{prefix}.fw.{index}'))
        return matrix.reshape(ctx.shape)

    @staticmethod
    def backward(ctx, gradient):
        matrix = gradient.reshape(-1, gradient.shape[-1])
        for index in reversed(range(len(ctx.phases))):
            op, scalar, _ = ctx.phases[index]
            matrix = (matrix.bfloat16() if op == 'cast' else apply_bf16_scalar_phase(matrix,
                operation=op, scalar=scalar, destinations=ctx.destinations, name=f'{ctx.prefix}.bw.{index}'))
        return matrix.reshape(ctx.shape), None, None, None


@dataclass(frozen=True)
class DenseScalarHostEdges:
    base: object
    contract: DenseScalarOutputContract

    def __getattr__(self, name):
        return getattr(self.base, name)

    def to(self, device, *, output_upload_contract=None):
        options={} if output_upload_contract is None else dict(output_upload_contract=output_upload_contract)
        return DenseScalarDeviceEdges(self.base.to(device,**options), self.contract)


@dataclass(frozen=True)
class DenseScalarDeviceEdges:
    base: object
    contract: DenseScalarOutputContract
    destinations: dict = field(default_factory=dict, compare=False, repr=False)
    scaled_rms_binding: dict = field(default_factory=dict, compare=False, repr=False)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def project_logits(self, hidden):
        if self.scaled_rms_binding:
            raise NotImplementedError('explicit scaled RMS replay evaluation requires independent qualification')
        rows = math.prod(hidden.shape[:-1])
        if rows not in self.destinations:
            self.destinations[rows] = DenseDestinations(hidden.device, namespace=(1 << 44) + rows)
        destinations = self.destinations[rows]
        normalized = self.base.final_norm(hidden)
        pre_head = _ScalarPhases.apply(normalized, self.contract.pre_head_phases, destinations, 'head.input')
        logits = F.linear(pre_head, self.base.lm_head_weight)
        return _ScalarPhases.apply(logits, self.contract.post_head_phases, destinations, 'head.output')

    def loss_and_top_gradient(self, final_hidden, labels, *, loss_contract='hf_float32',
                             backward_hidden=None, compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        if self.scaled_rms_binding:
            if (loss_contract!='public_logits' or final_hidden.dtype!=torch.bfloat16
                    or final_hidden.shape[-1]!=self.contract.hidden_features
                    or labels.shape!=final_hidden.shape[:-1]
                    or final_hidden.device!=self.base.lm_head_weight.device):
                raise ValueError('scaled RMS replay requires the actual public causal head/labels')
            return self.scaled_rms_binding['profile'].loss_and_top_gradient(
                final_hidden,labels,edges=self,backward_hidden=backward_hidden,
                compiled_backward_math=compiled_backward_math, **loss_divisor_options(loss_divisor))
        if (loss_contract not in ('hf_float32', 'public_logits') or backward_hidden is not None or compiled_backward_math
                or final_hidden.dtype != torch.bfloat16 or final_hidden.shape[-1] != self.contract.hidden_features
                or final_hidden.device != self.base.lm_head_weight.device or labels.shape != final_hidden.shape[:-1]):
            raise ValueError('scalar head requires actual hidden/labels and unrecomputed causal loss')
        hidden = final_hidden.detach().requires_grad_(True)
        logits = self.project_logits(hidden)
        if loss_contract == 'public_logits':
            loss_logits = logits[..., :-1, :].contiguous().reshape(-1, self.vocabulary_size)
            shifted = labels[..., 1:].contiguous().reshape(-1)
        else:
            loss_logits = logits.float().reshape(-1, self.vocabulary_size)
            shifted = F.pad(labels, (0, 1), value=self.ignored_index)[..., 1:].contiguous().reshape(-1)
        loss = F.cross_entropy(loss_logits, shifted, ignore_index=self.ignored_index, reduction='mean')
        gradient, = torch.autograd.grad(loss_for_backward(loss, loss_divisor), hidden)
        return loss, gradient

    def bind_scaled_rms_profile(self,profile):
        from .dense_scaled_rms_profile import ScaledRMSProfile
        if (not isinstance(profile,ScaledRMSProfile) or profile.engine is None
                or profile.selection.output_contract is not self.contract or self.scaled_rms_binding):
            raise ValueError('scaled RMS edge needs one fresh actual same-contract profile')
        profile._head(self)
        self.scaled_rms_binding.update(profile=profile)
        profile.record('public_causal_binding',single_executor_instance=True,
            actual_entry='ResidentTrainingOps.forward_loss -> bucketed output_edges.loss_and_top_gradient',
            evaluation_NOT_qualified=True)

    def allocate_native_workspace(self, *args, **kwargs):
        raise ValueError('scalar head has no qualified bounded vocabulary/replay owner')

    native_bounded_loss_and_top_gradient = allocate_native_workspace
    streamed_loss_and_top_gradient = allocate_native_workspace
