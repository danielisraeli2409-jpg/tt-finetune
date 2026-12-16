"""Observed frozen input-edge plans, not model-name positional dispatch.

This experimental component stops the actual decoder before its first block.
It records frozen embedding lookups and scalar/add/LayerNorm boundaries. A plan
belongs to one physical B1, unpadded geometry; it does not infer a position
offset from config or qualify a public native executor. Frozen lookup gathering
is host-side, like the existing causal input embedding; arithmetic runs on the
requested device. No Transformer forward is used during plan execution.
"""
from copy import copy
from types import MethodType
from dataclasses import dataclass
import inspect
import dis
import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode


class _DecoderReached(BaseException):
    pass


PHASED_INPUT_LITERAL_CONTRACT = 'compiled_tt_phased_bf16_input_literal_v1'
COMPILED_INPUT_AFFINE_CONTRACT = 'architecture_safe_compiled_tt_input_affine_norm_v1'


def is_position_expression(node):
    return (node==('positions',) or isinstance(node,tuple) and len(node)==3
        and node[0]in('reshape','expand','position_offset') and is_position_expression(node[1])
        and (type(node[2])is int if node[0]=='position_offset'else
             isinstance(node[2],tuple)and all(type(n)is int and n>0 for n in node[2])))


def evaluate_position_expression(node,positions):
    if not is_position_expression(node):raise ValueError('Unrepresented observed position-index expression')
    if node==('positions',):return positions
    value=evaluate_position_expression(node[1],positions)
    if node[0]=='position_offset':return value+node[2]
    return value.reshape(node[2])if node[0]=='reshape'else value.expand(node[2])


def validate_native_input_affine_contract(contract):
    if contract not in (None, COMPILED_INPUT_AFFINE_CONTRACT):
        raise ValueError('unrepresented native input affine contract')


def select_native_input_affine_contract(plans, *, requested_family, device):
    """Independent input-norm choice; do not change scalar/addition owners.

    Original TT installs the explicit FP32-moment primitive for standard affine
    LayerNorm. The default native BF16 caller remains a different contract.
    Selection follows observed frozen native slots, never a checkpoint name.
    """
    if requested_family != 'original_tt' or torch.device(device).type != 'xla':
        return None
    if any(kind == 'native' for plan in plans.values() for _,_,_,_,kind in plan.norms):
        return COMPILED_INPUT_AFFINE_CONTRACT
    return None


def validate_dense_input_numerical_contract(contract):
    if contract not in (None, 'architecture_safe_compiled_tt_affine_pre_norm_replay',
            'compiled_tt_prenorm_stochastic_bf16_input_v1', PHASED_INPUT_LITERAL_CONTRACT):
        raise ValueError('unrepresented dense input numerical contract')


def _device_input_multiply(source, scale, *, numerical_contract=None):
    """Select an explicit compiled scalar boundary, not a model/width rule.

    The phased compiled caller wraps Python scalars as BF16 BEFORE its BF16
    product. Existing families retain unrounded FP32 multiplication and pack.
    Only frozen scalar metadata is constructed; no evolving host arithmetic.
    """
    validate_dense_input_numerical_contract(numerical_contract)
    if numerical_contract == PHASED_INPUT_LITERAL_CONTRACT:
        if source.dtype != torch.bfloat16:
            raise ValueError('compiled input literal requires its actual BF16 source')
        literal = torch.tensor(scale, dtype=torch.bfloat16, device=source.device)
        return source * literal
    return (source.float() * scale).to(torch.bfloat16)


def _device_input_add(left, right, *, numerical_contract=None):
    """Keep the selected reference's actual addition precision boundary.

    The compiled affine reference adds BF16 operands directly. Widening first
    changes midpoint rounding on real frozen embeddings. Other input owners
    retain their existing FP32-then-BF16 contract; no family name is consulted.
    """
    validate_dense_input_numerical_contract(numerical_contract)
    if numerical_contract is not None:
        if left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16:
            raise ValueError('compiled input addition requires actual BF16 operands')
        return left + right
    return (left.float() + right.float()).to(torch.bfloat16)


def _direct_native_input_norm_caller(weight, bias, epsilon):
    """Bind the exact direct operator already observed by the input probe.

    No stable-norm substitution or family dispatch. The observer validates the
    direct BF16 native_layer_norm grammar/adjoint on CPU; actual frozen affine
    values remain the recorded operands, not its diagnostic probe values.
    """
    from .dense_native_layer_norm_caller import observe_native_layer_norm_caller
    module = nn.LayerNorm(weight.numel(), eps=epsilon, dtype=torch.bfloat16)
    module.weight = nn.Parameter(weight, requires_grad=False)
    module.bias = nn.Parameter(bias, requires_grad=False)
    caller = observe_native_layer_norm_caller(module, hidden_width=weight.numel())
    if len(caller.nodes) != 1 or not caller.has_weight or not caller.has_bias:
        raise ValueError('input norm needs its observed direct BF16 frozen affine caller')
    return caller


def _isolated_modules(module, memo=None):
    """Share readonly weights but isolate flags, hooks and buffer assignments."""
    memo = {} if memo is None else memo
    if id(module) in memo:
        return memo[id(module)]
    view = copy(module)
    forward=view.__dict__.get('forward')
    if isinstance(forward,MethodType) and forward.__self__ is module:
        # An actual instance-bound callable must execute against the isolated
        # children/flags, not silently delegate back to the original module.
        view.forward=MethodType(forward.__func__,view)
    memo[id(module)] = view
    view._modules = {name:None if child is None else _isolated_modules(child,memo)
                     for name,child in module._modules.items()}
    view._parameters = dict(module._parameters)
    view._non_persistent_buffers_set = set(module._non_persistent_buffers_set)
    view._buffers = {name:None if value is None else value.clone()
                     for name,value in module._buffers.items()}
    for name in ('_forward_hooks','_forward_pre_hooks','_forward_hooks_with_kwargs',
                 '_forward_pre_hooks_with_kwargs','_forward_hooks_always_called',
                 '_backward_hooks','_backward_pre_hooks'):
        if hasattr(module,name):
            setattr(view,name,copy(getattr(module,name)))
    return view


def _input_probe_metadata(view):
    """Mirror already configured inherited-forward metadata ONLY on a clone.

    Old remote subclasses can construct their own children without the modern
    parent's bookkeeping field. No default/forced backend is inferred, and no
    original module/config/forward is changed. This only reaches the first
    block's pre-hook; actual attention admission remains a separate observation.
    """
    changes=[]
    for path,module in view.named_modules():
        if hasattr(module,'_attn_implementation'):
            continue
        code=getattr(inspect.unwrap(module.forward),'__code__',None)
        if code is None or '_attn_implementation' not in code.co_names:
            continue
        instructions=tuple(dis.get_instructions(code))
        # A config._attn_implementation read already owns its metadata. Only
        # direct self._attn_implementation accesses need the missing mirror.
        if not any(left.opname=='LOAD_FAST' and left.argval==code.co_varnames[0]
                and right.opname=='LOAD_ATTR' and right.argval=='_attn_implementation'
                for left,right in zip(instructions,instructions[1:])):
            continue
        value=getattr(getattr(module,'config',None),'_attn_implementation',None)
        if type(value) is not str or not value:
            raise ValueError('input probe lacks configured inherited-forward attention metadata')
        module._attn_implementation=value
        changes.append((path,'_attn_implementation',value))
    return tuple(changes)


@dataclass(frozen=True)
class DenseInputEdgePlan:
    sequence_length: int
    hidden_size: int
    tree: tuple
    # Each binding is an observed module path, frozen table and optional fixed
    # indices. None means actual runtime token IDs, NOT a position assumption.
    lookups: tuple
    norms: tuple
    dropout_sites: tuple = ()
    probe_metadata: tuple = ()
    batch_size: int = 1
    position_lookups: tuple = ()
    experimental_source_precision: object | None = None

    @property
    def source_dtype(self):
        return torch.bfloat16 if self.experimental_source_precision is None else self.experimental_source_precision.dtype

    def __post_init__(self):
        if self.experimental_source_precision is not None:
            from .dense_source_precision import DenseSourcePrecision
            if type(self.experimental_source_precision) is not DenseSourcePrecision:
                raise ValueError('Input precision must retain its explicit source observation')
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError('input plan requires actual positive batch geometry')
        if (not isinstance(self.position_lookups,tuple)
                or len({index for index,_ in self.position_lookups})!=len(self.position_lookups)
                or any(type(index)is not int or not 0<=index<len(self.lookups)
                       or self.lookups[index][2]is None or not is_position_expression(expression)
                       for index,expression in self.position_lookups)):
            raise ValueError('Dynamic positions require actual observed frozen lookup expressions')
        from .dense_dropout import DenseDropoutSite
        if (not isinstance(self.dropout_sites,tuple)
                or any(not isinstance(site,DenseDropoutSite) for site in self.dropout_sites)
                or len({site.identity for site in self.dropout_sites})!=len(self.dropout_sites)):
            raise ValueError('input dropout requires unique observed typed sites')
        used=set()
        if (not isinstance(self.probe_metadata,tuple) or any(not isinstance(item,tuple) or len(item)!=3
                or any(type(value) is not str for value in item) or item[1]!='_attn_implementation'
                or not item[2] for item in self.probe_metadata)):
            raise ValueError('input probe metadata requires actual configured clone-only assignments')
        if self.sequence_length<=0 or self.hidden_size<=0:
            raise ValueError('input-edge geometry must be positive')
        for _path,weight,indices in self.lookups:
            if (weight.requires_grad or weight.device.type!='cpu' or weight.dtype!=self.source_dtype
                    or weight.ndim!=2 or weight.shape[1]!=self.hidden_size):
                raise ValueError('input-edge tables require frozen CPU BF16 hidden-width operands')
            if indices is not None and (indices.device.type!='cpu' or indices.dtype!=torch.long):
                raise ValueError('fixed lookup indices require CPU int64')
        for _path,weight,bias,epsilon,kind in self.norms:
            if (weight.requires_grad or bias.requires_grad or weight.device.type!='cpu'
                    or bias.device!=weight.device or weight.dtype!=self.source_dtype
                    or bias.dtype!=weight.dtype or tuple(weight.shape)!=(self.hidden_size,)
                    or bias.shape!=weight.shape or not math.isfinite(epsilon) or epsilon<=0
                    or kind not in ('native','stable')):
                raise ValueError('input normalization requires frozen CPU BF16 affine operands')
        def validate(node):
            if not isinstance(node,tuple) or not node:
                raise ValueError('invalid input-edge tree')
            if node[0]=='lookup' and len(node)==2:
                if not isinstance(node[1],int) or not 0<=node[1]<len(self.lookups):
                    raise ValueError('invalid lookup binding')
                return int(self.lookups[node[1]][2] is None)
            if node[0]=='add' and len(node)==3:
                return validate(node[1])+validate(node[2])
            if node[0]=='mul' and len(node)==3 and isinstance(node[2],(int,float)) and math.isfinite(node[2]):
                return validate(node[1])
            if (node[0]=='mul_tensor' and len(node)==4 and node[3]==self.source_dtype
                    and type(node[2]) is float and math.isfinite(node[2])):
                return validate(node[1])
            if node[0]=='reshape' and len(node)==3:
                if not isinstance(node[2],tuple) or any(not isinstance(d,int) or d<=0 for d in node[2]):
                    raise ValueError('invalid observed input shape')
                return validate(node[1])
            if node[0]=='norm' and len(node)==3 and isinstance(node[1],int) and 0<=node[1]<len(self.norms):
                return validate(node[2])
            if node[0]=='dropout' and len(node)==3 and type(node[1]) is int and 0<=node[1]<len(self.dropout_sites):
                used.add(node[1])
                return validate(node[2])
            raise ValueError('unrepresented input-edge arithmetic')
        if validate(self.tree)!=1:
            raise ValueError('input plan must retain exactly one runtime token lookup')
        if used!=set(range(len(self.dropout_sites))):
            raise ValueError('input dropout sites differ from actual consumer tree')

    def embed(self, input_ids, *, device, dropout_frame=None, numerical_contract=None,position_ids=None):
        """Convenience path; long-lived bucket owners should materialize once."""
        return self.to(device,numerical_contract=numerical_contract).embed(input_ids,dropout_frame=dropout_frame,position_ids=position_ids)

    def to(self, device, *, dropout_controller=None, numerical_contract=None, native_affine_contract=None):
        validate_dense_input_numerical_contract(numerical_contract)
        validate_native_input_affine_contract(native_affine_contract)
        device=torch.device(device)
        if self.experimental_source_precision is not None:
            if numerical_contract is not None or native_affine_contract is not None:
                raise ValueError('Original Float32 inputs cannot borrow a BF16 numerical contract')
            if device.type != 'cpu':
                from .dense_source_precision import DenseSourcePrimitive,MissingDenseSourceOwner
                raise MissingDenseSourceOwner((DenseSourcePrimitive('input_embedding',self.lookups[0][0],
                    'torch.int64',str(self.source_dtype),(self.batch_size,self.sequence_length,self.hidden_size),
                    'original FP32 lookup/scalar/norm words; no implicit narrowing',
                    'live-ID literal module owner, pending independent TT qualification'),))
        native_norms = device.type == 'xla' and any(kind == 'native' for _,_,_,_,kind in self.norms)
        if native_norms and (self.sequence_length % 32 or self.hidden_size % 32):
            raise ValueError('owned native input norm requires actual tiled sequence/hidden geometry')
        position_slots={index for index,_ in self.position_lookups}
        from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input
        symbolic = building_symbolic_streamed_graph()
        fixed=tuple(None if indices is None or (index in position_slots and not symbolic)
                    else stream_initialized_input(path, torch.nn.functional.embedding(indices, weight), device)
                    for index,(path,weight,indices) in enumerate(self.lookups))
        destinations = None
        if native_norms or self.dropout_sites:
            from .dense_projection import DenseDestinations
            # ONE bucket-private serial authority for norm and dropout buffers.
            destinations = DenseDestinations(device, namespace=2**47+self.sequence_length)
        norms, norm_owners = [], []
        for index,(_path,weight,bias,epsilon,kind) in enumerate(self.norms):
            owner = None
            if native_norms and kind == 'native':
                if native_affine_contract == COMPILED_INPUT_AFFINE_CONTRACT:
                    from .dense_compiled_affine_norm import DenseCompiledAffineNorm
                    from .dense_state import DenseNormState
                    norm = DenseNormState(_path,'layer_norm',weight,bias,epsilon)
                    owner = DenseCompiledAffineNorm(norm,rows=self.batch_size*self.sequence_length,
                        device=device,destinations=destinations,prefix=f'input_norm.{index}')
                    norms.append((owner.weight,owner.bias,epsilon,kind))
                else:
                    from .dense_native_affine_layer_norm import DenseNativeAffineLayerNorm
                    caller = _direct_native_input_norm_caller(weight,bias,epsilon)
                    owner = DenseNativeAffineLayerNorm(caller,weight,bias,rows=self.batch_size*self.sequence_length,
                        device=device,destinations=destinations,prefix=f'input_norm.{index}')
                    norms.append((owner.effective_weight,owner.effective_bias,epsilon,kind))
            else:
                norms.append((weight.to(device),bias.to(device),epsilon,kind))
            norm_owners.append(owner)
        norms = tuple(norms)
        owners=()
        if self.dropout_sites:
            from .dense_dropout import DenseDropoutOwner,DenseDropoutController
            from .dense_phased_dropout import PhasedDropoutController
            if type(dropout_controller) is PhasedDropoutController:
                roster={site.identity:site for site in dropout_controller.frame().plan.sites}
                observed=tuple(roster.get(site.identity) for site in self.dropout_sites)
                if any(source is None or source.api!='functional_dropout'
                       or source.torch_dtype!=site.dtype or source.probability!=site.probability
                       or source.shape!=(self.batch_size,self.sequence_length,self.hidden_size)
                       for site,source in zip(self.dropout_sites,observed,strict=True)):
                    raise ValueError('input dropout differs from its observed functional source site')
                owners=tuple(dropout_controller.owner(source,device=device,destinations=destinations,
                    flattened=True) for source in observed)
            else:
                if dropout_controller is not None and not isinstance(dropout_controller,DenseDropoutController):
                    raise ValueError('input dropout requires its actual shared step authority')
                owners=tuple(DenseDropoutOwner(site,device=device,destinations=destinations)
                    for site in self.dropout_sites)
        return DenseInputDeviceEdges(self,device,fixed,norms,owners,dropout_controller,numerical_contract,
                                     tuple(norm_owners) if native_norms else (),native_affine_contract)


@dataclass(frozen=True)
class DenseInputDeviceEdges:
    """Bucket-private fixed values; readonly host token table stays shared."""
    plan: DenseInputEdgePlan
    device: torch.device
    fixed_lookups: tuple
    norms: tuple
    dropout_owners: tuple = ()
    dropout_controller: object | None = None
    numerical_contract: str | None = None
    native_norm_owners: tuple = ()
    native_affine_contract: str | None = None

    def __post_init__(self):
        if self.plan.experimental_source_precision is not None and self.device.type != 'cpu':
            raise ValueError('Original Float32 input device owner is not yet independently qualified')
        validate_dense_input_numerical_contract(self.numerical_contract)
        validate_native_input_affine_contract(self.native_affine_contract)
        if self.native_norm_owners:
            from .dense_native_affine_layer_norm import DenseNativeAffineLayerNorm
            from .dense_compiled_affine_norm import DenseCompiledAffineNorm
            expected = (DenseCompiledAffineNorm if self.native_affine_contract == COMPILED_INPUT_AFFINE_CONTRACT
                        else DenseNativeAffineLayerNorm)
            if (len(self.native_norm_owners) != len(self.plan.norms)
                    or any((kind == 'native') != isinstance(owner,expected)
                        for owner,(_path,_weight,_bias,_eps,kind) in zip(self.native_norm_owners,self.plan.norms))):
                raise ValueError('input norm owners differ from observed native/stable slots')
        if self.device.type == 'xla' and any(kind == 'native' for _,_,_,_,kind in self.plan.norms) and not self.native_norm_owners:
            raise ValueError('native input norm requires its privately owned algorithm operands')

    def embed(self, input_ids, *, dropout_frame=None, training=True,position_ids=None):
        plan=self.plan
        if plan.dropout_sites:
            from .dense_dropout import DenseDropoutFrame
            from .dense_phased_dropout import PhasedDropoutController,PhasedDropoutFrame
            if dropout_frame is None and self.dropout_controller is not None:
                dropout_frame=self.dropout_controller.frame(training=training)
            if type(self.dropout_controller) is PhasedDropoutController:
                if (type(dropout_frame) is not PhasedDropoutFrame
                        or dropout_frame.plan is not self.dropout_controller.frame().plan):
                    raise ValueError('input dropout requires its exact original phased frame')
            elif not isinstance(dropout_frame,DenseDropoutFrame):
                raise ValueError('input dropout needs an explicit frame before embedding execution')
        if (input_ids.device.type!='cpu' or input_ids.dtype!=torch.long
                or tuple(input_ids.shape)!=(plan.batch_size,plan.sequence_length)):
            raise ValueError(f'input plan requires its actual unpadded B{plan.batch_size} physical geometry and CPU int64 IDs')
        if position_ids is not None and (position_ids.device.type!='cpu' or position_ids.dtype!=torch.int64
                or tuple(position_ids.shape)!=(plan.batch_size,plan.sequence_length)):
            raise ValueError('Position inputs require the actual CPU int64 B/S geometry')
        position_slots=dict(plan.position_lookups)

        def boundary(value):
            if self.device.type=='xla':
                from .segmented_resident_engine import _device_data_leaves
                value,=_device_data_leaves((value,),allow_materialized_aliases=True)
            return value

        def execute(node):
            if node[0]=='lookup':
                fixed=self.fixed_lookups[node[1]]
                if fixed is not None and (position_ids is None or node[1] not in position_slots):
                    return fixed
                if node[1]in position_slots:
                    _,weight,original=plan.lookups[node[1]]
                    indices=original if position_ids is None else evaluate_position_expression(position_slots[node[1]],position_ids)
                    return torch.nn.functional.embedding(indices,weight).to(self.device)
                _path,weight,_indices=plan.lookups[node[1]]
                from .segmented_resident_engine import symbolic_frame_input
                lookup=(symbolic_frame_input('token_lookup_rows', (*input_ids.shape, weight.shape[1]), weight.dtype)
                        if self.device.type == 'xla' else None)
                return (torch.nn.functional.embedding(input_ids,weight).to(self.device)
                        if lookup is None else lookup)
            if node[0]=='add':
                left,right=execute(node[1]),execute(node[2])
                if self.device.type=='xla':
                    return boundary(_device_input_add(left,right,
                        numerical_contract=self.numerical_contract))
                return left+right
            if node[0]=='mul':
                source=execute(node[1])
                if self.device.type=='xla' or self.numerical_contract == PHASED_INPUT_LITERAL_CONTRACT:
                    return boundary(_device_input_multiply(source,node[2],
                        numerical_contract=self.numerical_contract))
                return source*node[2]
            if node[0]=='mul_tensor':
                source=execute(node[1])
                # The actual caller rounded a frozen scalar into BF16 tensor
                # storage BEFORE multiplication. Do not infer sqrt(H) or
                # replace this with the original unrounded Python scalar.
                scalar=torch.tensor(node[2],dtype=node[3],device=self.device)
                if self.device.type=='xla':
                    return boundary((source.float()*scalar.float()).to(torch.bfloat16))
                return source*scalar
            if node[0]=='reshape':
                return execute(node[1]).reshape(node[2])
            if node[0]=='norm':
                weight,bias,epsilon,kind=self.norms[node[1]]
                source=execute(node[2])
                if kind=='stable':
                    from .dense_layer_norm import frozen_layer_norm_forward
                    result,_=frozen_layer_norm_forward(source,weight,bias,epsilon=epsilon)
                    return boundary(result)
                if self.device.type=='xla':
                    # Raw native_layer_norm creates implicit row-normalization
                    # identities which can drift across calls. Reuse the
                    # existing BF16 affine owner; do not change norm precision,
                    # affine spelling, or the separately qualified stable path.
                    owner=self.native_norm_owners[node[1]]
                    result,_=owner.forward(source.reshape(plan.batch_size*plan.sequence_length,plan.hidden_size))
                    return boundary(result).reshape_as(source)
                if self.native_affine_contract == COMPILED_INPUT_AFFINE_CONTRACT:
                    from tt_finetune.integration.stable_layer_norm import _StableLayerNormFunction
                    return _StableLayerNormFunction.apply(source,weight,bias,epsilon)
                # Replay the OBSERVED native_layer_norm boundary. Do not silently
                # replace it with the project's separately staged stable norm.
                return torch.nn.functional.layer_norm(source,(plan.hidden_size,),weight,bias,epsilon)
            if node[0]=='dropout':
                source=execute(node[2])
                return self.dropout_owners[node[1]].apply(source.reshape(-1,plan.hidden_size),
                    dropout_frame).reshape_as(source)
            raise ValueError('unrepresented input-edge arithmetic')

        result=execute(plan.tree)
        if tuple(result.shape)!=(plan.batch_size,plan.sequence_length,plan.hidden_size) or result.dtype!=plan.source_dtype:
            raise ValueError('input plan did not produce the represented source residual dtype/geometry')
        return result


class _Observe(TorchDispatchMode):
    def __init__(self,model,ids,positions=None,*,source_dtype=torch.bfloat16):
        super().__init__()
        self.ids=ids
        self.source_dtype=source_dtype
        self.tags={id(ids):('ids',)}
        self.dependencies={id(ids):True}
        self.retained=[ids]
        self.lookups=[]
        self.position_lookups=[]
        if positions is not None:
            self.tags[id(positions)]=('positions',);self.dependencies[id(positions)]=False;self.retained.append(positions)
        self.norms=[]
        self.tables={id(m.weight):(path,m.weight) for path,m in model.named_modules() if isinstance(m,nn.Embedding)}
        self.buffer_tables={id(value):(path,value) for path,value in model.named_buffers()
                            if value.ndim==2 and value.dtype==self.source_dtype}
        self.growable_tables=[]
        for module in model.modules():
            for name in module._non_persistent_buffers_set:
                value=module._buffers.get(name)
                owner=self.buffer_tables.get(id(value))
                if owner is not None:
                    self.growable_tables.append((owner[0],module,name,value))
        self.token_weight=id(model.get_input_embeddings().weight)
        self.norm_modules={id(m.weight):(path,m) for path,m in model.named_modules()
                           if isinstance(m,nn.LayerNorm) and m.weight is not None}
        self.shared_storage={p.untyped_storage()._cdata for p in model.parameters()}

    def tag(self,value,node):
        self.tags[id(value)]=node
        self.retained.append(value)

    def stable_norm_hooks(self,model):
        """Recognize the existing explicit runtime primitive, not a model name."""
        from tt_finetune.integration.stable_layer_norm import StableLayerNorm
        hooks=[]
        for path,module in model.named_modules():
            if not isinstance(module,StableLayerNorm):
                continue
            if getattr(module.forward,'__func__',None) is not StableLayerNorm.forward:
                raise ValueError('input normalization overrides the stable primitive')
            if module.weight.requires_grad or module.bias.requires_grad:
                raise ValueError('input stable normalization requires frozen affine parameters')
            def record(module,args,kwargs,result,*,path=path):
                value=args[0] if args else kwargs.get('value')
                source=self.tags.get(id(value))
                if source is None or tuple(module.normalized_shape)!=(value.shape[-1],):
                    raise ValueError('stable input normalization has unrepresented operands')
                self.norms.append((path,module.weight.detach(),module.bias.detach(),float(module.eps),'stable'))
                self.tag(result,('norm',len(self.norms)-1,source))
            hooks.append(module.register_forward_hook(record,with_kwargs=True))
        return hooks

    def frozen_buffer_owner(self, value):
        owner=self.buffer_tables.get(id(value))
        if owner is not None:
            return owner
        # Record the actual larger buffer registered by the isolated forward.
        # Only an existing frozen slot can provide a new lookup operand.
        for path,module,name,initial in self.growable_tables:
            if module._buffers.get(name) is not value:
                continue
            if (name not in module._non_persistent_buffers_set or value.ndim!=2
                    or value.shape[0]<=initial.shape[0] or value.shape[1]!=initial.shape[1]
                    or value.device.type!='cpu' or value.dtype!=self.source_dtype
                    or value.requires_grad or self.dependencies.get(id(value),False)):
                raise ValueError('grown input lookup table is not a token-independent frozen CPU buffer')
            return path,value
        return None

    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        def tensors(value):
            if isinstance(value,torch.Tensor):
                return [value]
            if isinstance(value,(tuple,list)):
                return [tensor for item in value for tensor in tensors(item)]
            if isinstance(value,dict):
                return [tensor for item in value.values() for tensor in tensors(item)]
            return []
        if op._schema.is_mutable and any(v.untyped_storage()._cdata in self.shared_storage
                                        for v in tensors((args,kwargs))):
            raise ValueError('input observation cannot mutate shared model parameters')
        result=op(*args,**kwargs)
        name=str(op)
        dependent=any(self.dependencies.get(id(v),False) for v in tensors((args,kwargs)))
        if name in ('aten.ones_like.default','aten.zeros_like.default'):
            # These depend on shape/device, not token VALUES. In particular the
            # explicit all-ones physical mask must not taint observed positions.
            dependent=False
        for value in tensors(result):
            self.dependencies[id(value)]=dependent
            self.retained.append(value)
        source=self.tags.get(id(args[0])) if args and isinstance(args[0],torch.Tensor) else None
        if name in ('aten.view.default','aten.reshape.default','aten._unsafe_view.default',
                    'aten.alias.default','aten.clone.default','aten.unsqueeze.default',
                    'aten.squeeze.dim','aten.squeeze.default','aten.detach.default'):
            if source is not None:
                self.tag(result,source if source==('ids',) else ('reshape',source,tuple(result.shape)))
        elif name=='aten.expand.default'and is_position_expression(source):
            self.tag(result,('expand',source,tuple(result.shape)))
        elif name=='aten.embedding.default':
            if id(args[0]) not in self.tables:
                raise ValueError('input edge uses an unowned embedding table')
            path,weight=self.tables[id(args[0])]
            if weight.requires_grad or weight.device.type!='cpu' or weight.dtype!=self.source_dtype:
                raise ValueError('input-edge tables must be explicitly frozen CPU BF16 operands')
            if id(weight)==self.token_weight:
                if self.tags.get(id(args[1]))!=('ids',):
                    raise ValueError('token embedding indices are not unchanged runtime IDs')
                indices=None
            else:
                if self.dependencies.get(id(args[1]),False):
                    raise ValueError('position/auxiliary lookup indices depend on token values')
                indices=args[1].detach().clone()
            self.lookups.append((path,weight.detach(),indices))
            expression=self.tags.get(id(args[1]))
            if is_position_expression(expression):self.position_lookups.append((len(self.lookups)-1,expression))
            self.tag(result,('lookup',len(self.lookups)-1))
        elif name=='aten.index_select.default':
            owner=self.frozen_buffer_owner(args[0])
            if owner is not None:
                path,weight=owner
                if (args[1]!=0 or weight.requires_grad or weight.device.type!='cpu'
                        or args[2].dtype!=torch.long or self.dependencies.get(id(args[2]),False)):
                    raise ValueError('frozen buffer lookup requires token-independent row indices')
                indices=args[2].detach().clone()
                self.lookups.append((path,weight.detach(),indices))
                self.tag(result,('lookup',len(self.lookups)-1))
        elif name=='aten.add.Tensor' and source is not None:
            if is_position_expression(source)and type(args[1])is int and kwargs.get('alpha',1)==1:
                self.tag(result,('position_offset',source,args[1]));return result
            right=self.tags.get(id(args[1]))
            if right is not None and kwargs.get('alpha',1)==1:
                self.tag(result,('add',source,right))
        elif name in ('aten.mul.Tensor','aten.mul.Scalar') and source is not None:
            scalar=args[1]
            if isinstance(scalar,(float,int)) and not isinstance(scalar,bool) and math.isfinite(scalar):
                self.tag(result,('mul',source,float(scalar)))
            elif (isinstance(scalar,torch.Tensor) and scalar.shape==() and scalar.dtype==self.source_dtype
                    and scalar.device.type=='cpu' and not scalar.requires_grad
                    and not self.dependencies.get(id(scalar),False) and id(scalar) not in self.tags
                    and bool(torch.isfinite(scalar))):
                self.tag(result,('mul_tensor',source,float(scalar),scalar.dtype))
        elif name=='aten.native_layer_norm.default' and source is not None:
            if id(args[2]) not in self.norm_modules:
                raise ValueError('input normalization has no observed frozen owner')
            path,module=self.norm_modules[id(args[2])]
            weight,bias=module.weight,module.bias
            if (weight.requires_grad or bias is None or bias.requires_grad
                    or weight.dtype!=self.source_dtype or bias.dtype!=weight.dtype
                    or tuple(args[1])!=(weight.numel(),) or args[3] is not bias):
                raise ValueError('input normalization affine operands are not represented')
            self.norms.append((path,weight.detach(),bias.detach(),float(args[4]),'native'))
            self.tag(result[0],('norm',len(self.norms)-1,source))
        return result


class _ObserveInputDropout(TorchFunctionMode):
    """Actual prefix dropout sites replayed with an explicit bounded test mask."""
    def __init__(self,trace,namespace,frame):
        super().__init__()
        self.trace,self.namespace,self.frame=trace,namespace,frame
        self.sites=[]

    def __torch_function__(self,function,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if function is torch.nn.functional.dropout:
            probability=kwargs.get('p',args[1] if len(args)>1 else .5)
            training=kwargs.get('training',args[2] if len(args)>2 else True)
            inplace=kwargs.get('inplace',args[3] if len(args)>3 else False)
            if training and probability != 0:
                from .dense_dropout import DenseDropoutSite,DenseDropoutOwner
                source=kwargs.get('input',args[0] if args else None)
                tree=self.trace.tags.get(id(source))
                if (inplace or tree is None or source.ndim!=3
                        or tuple(source.shape[:2])!=tuple(self.trace.ids.shape)):
                    raise ValueError('input dropout consumes unrepresented arithmetic/geometry/in-place state')
                site=DenseDropoutSite(f'{self.namespace}.dropout.{len(self.sites)}',probability,source.dtype)
                self.sites.append(site)
                result=DenseDropoutOwner(site,device='cpu').apply(source.reshape(-1,source.shape[-1]),
                    self.frame).reshape_as(source)
                self.trace.tag(result,('dropout',len(self.sites)-1,tree))
                return result
        return function(*args,**kwargs)


def observe_dense_input_edges(model, canonical, *, sequence_length, dropout_namespace=None,batch_size=1,dynamic_positions=False,
                              experimental_source_precision=None):
    """Derive a fixed-geometry plan from actual execution; unknown ops reject."""
    from .dense_source_precision import dense_source_dtype
    source_dtype=dense_source_dtype(model,experimental_source_precision)
    if experimental_source_precision is not None:
        experimental_source_precision.validate_descriptor(canonical)
    if (sequence_length<=0 or canonical.architecture.embedding_scale<=0
            or type(batch_size) is not int or batch_size<=0):
        raise ValueError('invalid input geometry')
    if canonical.global_projections:
        raise ValueError('input/output projection adapters need their actual global owners')
    if dropout_namespace is None and any(isinstance(m,nn.Dropout) and m.p>0 for m in model.modules()):
        raise ValueError('input plan does not own training dropout masks')
    if any(isinstance(m,nn.Embedding) and m.max_norm is not None for m in model.modules()):
        raise ValueError('input observation does not own mutating embedding max_norm')
    if dropout_namespace is not None and (not isinstance(dropout_namespace,str) or not dropout_namespace):
        raise ValueError('input dropout needs a semantic namespace')
    from .dense_dropout import DenseDropoutFrame
    probe_frame=DenseDropoutFrame(0,0)
    observed=[]
    for variant in (0,1):
        # Start each observation with the original buffers. A table lazily
        # built in one probe must not silently become input to the other.
        view=_isolated_modules(model)
        probe_metadata=_input_probe_metadata(view)
        view.train() if dropout_namespace is not None else view.eval()
        first=view.get_submodule(canonical.mapping.layers[0].path)
        ids=(torch.arange(batch_size*sequence_length).reshape(batch_size,sequence_length)*variant)%canonical.embedding_weight.shape[0]
        positions=torch.arange(sequence_length).reshape(1,-1).expand(batch_size,-1)if dynamic_positions else None
        trace=_Observe(view,ids,positions,source_dtype=source_dtype)
        dropout=(_ObserveInputDropout(trace,dropout_namespace,probe_frame)
                 if dropout_namespace is not None else nullcontext())
        norm_hooks=trace.stable_norm_hooks(view)
        def stop(_module,args,kwargs):
            value=args[0] if args else kwargs.get('hidden_states')
            node=trace.tags.get(id(value))
            if (node is None or tuple(value.shape)!=(batch_size,sequence_length,canonical.architecture.hidden_size)
                    or value.dtype!=source_dtype):
                raise ValueError('decoder input has unrepresented arithmetic/geometry')
            observed.append((node,trace.lookups,trace.norms,ids.clone(),value.detach().clone(),
                             tuple(getattr(dropout,'sites',())),tuple(trace.position_lookups)))
            raise _DecoderReached()
        hook=first.register_forward_pre_hook(stop,with_kwargs=True)
        try:
            with torch.random.fork_rng(devices=[]),torch.no_grad(),trace,dropout:
                view(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                     **(dict(position_ids=positions)if positions is not None else {}))
        except _DecoderReached:
            pass
        finally:
            hook.remove()
            for norm_hook in norm_hooks:
                norm_hook.remove()
    if len(observed)!=2:
        raise ValueError('input observation did not reach the actual first decoder block')
    a,b=observed
    if a[0]!=b[0] or len(a[1])!=len(b[1]) or len(a[2])!=len(b[2]) or a[5]!=b[5]or a[6]!=b[6]:
        raise ValueError('input arithmetic is token-value dependent')
    for left,right in zip(a[1],b[1],strict=True):
        if left[0]!=right[0] or ((left[2] is None)!=(right[2] is None)) or (
                left[2] is not None and not torch.equal(left[2],right[2])):
            raise ValueError('fixed-geometry lookup indices are not deterministic')
        if left[2] is not None:
            previous,current=left[1],right[1]
            if (previous.shape!=current.shape or previous.dtype!=current.dtype
                    or not torch.equal(previous.contiguous().view(torch.uint8),
                                       current.contiguous().view(torch.uint8))):
                raise ValueError('fixed-geometry lookup table is not byte deterministic')
    for left,right in zip(a[2],b[2],strict=True):
        if left[0]!=right[0] or left[3:]!=right[3:]:
            raise ValueError('input normalization binding is not deterministic')
    plan=DenseInputEdgePlan(sequence_length,canonical.architecture.hidden_size,a[0],tuple(a[1]),tuple(a[2]),a[5],
        probe_metadata=probe_metadata,batch_size=batch_size,position_lookups=a[6],
        **(dict(experimental_source_precision=experimental_source_precision)if experimental_source_precision is not None else {}))
    for _node,_lookups,_norms,ids,actual,_sites,_positions in observed:
        replay=plan.embed(ids,device='cpu',dropout_frame=probe_frame)
        if not torch.equal(replay.contiguous().view(torch.uint8),actual.contiguous().view(torch.uint8)):
            raise ValueError('input plan does not replay its observed frozen boundary bytes')
    return plan
