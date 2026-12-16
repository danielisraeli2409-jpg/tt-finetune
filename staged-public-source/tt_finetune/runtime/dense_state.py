"""Canonical, zero-copy host operands for heterogeneous dense decoder owners.

Discovery/mapping is more general than the accepted seven-projection packed
ABI. This component removes module-path assumptions from operand collection;
it does not extend native admission or pretend fused QKV ordering is known.
Mutable A/B handles here describe initial logical state only. A future owner
must refresh them from its current canonical optimizer state every step.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn

from tt_finetune.architecture import describe_model
from .packed_state import _active_adapter


def frozen_projection_only(projection):
    """Identify an observed frozen expression with no adapter slots."""
    return (getattr(projection, 'frozen_source_module', None) is not None
            and projection.logical_rank is None
            and all(getattr(projection, field) is None for field in (
                'lora_a', 'lora_b', 'a_parameter_name', 'b_parameter_name',
                'trainable_source_module', 'trainable_bias_parameter_name',
                'dora_magnitude', 'dora_magnitude_parameter_name', 'ia3_scale', 'ia3_parameter_name'))
            and not any(p.requires_grad for p in projection.frozen_source_module.parameters()))


def bind_dense_trainable_plan(canonical,plan):
    """Extend the original estimate with explicitly owned non-A/B parameters.

    Leave frozen/checkpoint allowances and every legacy A/B-only plan intact.
    Complete physical owners still replace this logical estimate afterwards.
    """
    from dataclasses import replace
    if getattr(plan,'adapter_kind','lora')in('ia3','modules'):
        if plan.adapter_kind=='modules':
            from .native_token_rows import dense_module_typed_geometry
            typed,targets=dense_module_typed_geometry(canonical)
        else:typed,targets=dense_typed_geometry(canonical)
        if plan.rank is not None or plan.typed_trainables!=typed or plan.projection_targets!=targets:
            raise ValueError('Typed dense resource plan differs from the actual source parameter geometry')
        return plan
    matrices=sum(value.numel()for p in canonical.projections for value in(p.lora_a,p.lora_b)if value is not None)
    for projection in canonical.projections:
        source=projection.trainable_source_module
        if source is not None and hasattr(source,'lora_A'):
            adapter=_active_adapter(source)
            matrices+=source.lora_A[adapter].weight.numel()+source.lora_B[adapter].weight.numel()
    actual=sum(value.numel()for value in canonical.logical_state().values())
    if actual<matrices or plan.lora_parameter_count not in (matrices,actual):
        raise ValueError('Dense resource plan lacks the actual typed trainable baseline')
    if plan.lora_parameter_count==actual:return plan
    return replace(plan,lora_parameter_count=actual,
        estimated_device_bytes=plan.estimated_device_bytes+12*(actual-matrices))


def dense_typed_geometry(canonical):
    """Actual IA3 matrix scales and optional original module roots; no rank."""
    from .dense_ia3_module_geometry import dense_ia3_typed_geometry
    return dense_ia3_typed_geometry(canonical)


@dataclass(frozen=True)
class DenseProjectionState:
    role: str
    path: str
    weight_out_in: torch.Tensor
    bias: torch.Tensor | None
    lora_a: torch.Tensor | None
    lora_b: torch.Tensor | None
    lora_scale: float | None
    a_parameter_name: str | None
    b_parameter_name: str | None
    source_storage_layout: str
    trainable_bias_parameter_name: str | None = None
    dora_magnitude: torch.Tensor | None = None
    dora_magnitude_parameter_name: str | None = None
    dora_source_module: object | None = None
    ia3_scale: torch.Tensor | None = None
    ia3_parameter_name: str | None = None
    ia3_source_module: object | None = None
    frozen_source_module: object | None = None
    trainable_source_module: object | None = None
    source_module_parameter_names: tuple = ()
    lora_dropout_source_module: object | None = None
    lora_dropout_source_path: str | None = None
    source_module_logical_rank: int | None = None
    frozen_storage_policy: object | None = None

    @property
    def logical_rank(self):
        return self.source_module_logical_rank if self.lora_a is None else self.lora_a.shape[0]


@dataclass(frozen=True)
class DenseNormState:
    path: str
    kind: str
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    epsilon: float
    # Actual callable/cast contract, not permission to use a staged norm or CPU
    # backward in a native executor. Legacy affine operands remain unchanged.
    native_caller: object | None = None


@dataclass(frozen=True)
class DenseLayerState:
    index: int
    projections: tuple[DenseProjectionState, ...]
    input_norm: DenseNormState
    post_norm: DenseNormState | None
    query_norm: DenseNormState | None
    key_norm: DenseNormState | None
    block_norms: tuple[tuple[str, DenseNormState], ...] = ()

    def block_norm(self, role):
        matches = [norm for key, norm in self.block_norms if key == role]
        if len(matches) != 1:
            raise KeyError(f'Layer {self.index} has no unique {role} block norm')
        return matches[0]

    def projection(self, role):
        matches = [p for p in self.projections if p.role == role]
        if len(matches) != 1:
            raise KeyError(f'Layer {self.index} has no unique {role} projection')
        return matches[0]


@dataclass(frozen=True)
class DenseCanonicalState:
    architecture: object
    mapping: object
    layers: tuple[DenseLayerState, ...]
    global_projections: tuple[DenseProjectionState, ...]
    final_norm: DenseNormState | None
    embedding_weight: torch.Tensor
    lm_head_weight: torch.Tensor
    parameter_order: tuple[str, ...]
    lm_head_bias: torch.Tensor | None = None

    @property
    def projections(self):
        return tuple(p for layer in self.layers for p in layer.projections) + self.global_projections

    def logical_state(self):
        values={name: value for projection in self.projections for name, value in (
            (projection.a_parameter_name, projection.lora_a),
            (projection.b_parameter_name, projection.lora_b))if name is not None}
        for projection in self.projections:
            if projection.trainable_bias_parameter_name is not None:
                values[projection.trainable_bias_parameter_name]=projection.bias
            if projection.dora_magnitude_parameter_name is not None:
                values[projection.dora_magnitude_parameter_name]=projection.dora_magnitude
            if projection.ia3_parameter_name is not None:
                values[projection.ia3_parameter_name]=projection.ia3_scale
        return values


def _frozen(value, path, *, dtype=torch.bfloat16):
    if not isinstance(value, torch.Tensor) or value.requires_grad:
        raise ValueError(f'{path}: expected an explicitly frozen tensor')
    if value.device.type not in ('cpu', 'meta') or value.dtype != dtype:
        precision = 'BF16' if dtype == torch.bfloat16 else str(dtype)
        raise ValueError(f'{path}: dense host operands require CPU/meta {precision}')
    return value.detach()


def collect_dense_state(model: nn.Module,*,allow_projection_expressions=False,allow_lora_input_dropout=False,
                        full_module_projections=None,trainable_norm_modules=None,
                        experimental_source_precision=None) -> DenseCanonicalState:
    """Use observed canonical roles; never match a model/checkpoint name."""
    from .dense_source_precision import dense_source_dtype
    source_dtype = dense_source_dtype(model, experimental_source_precision)
    descriptor, mapping = describe_model(model, dtype=str(source_dtype).removeprefix('torch.'))
    def frozen(value, path):
        return _frozen(value, path, dtype=source_dtype)
    if descriptor.moe is not None or any(layer.moe is not None for layer in mapping.layers):
        raise ValueError('Dense operand collection does not represent sparse experts')
    full_module_projections={}if full_module_projections is None else dict(full_module_projections)
    trainable_norm_modules={}if trainable_norm_modules is None else dict(trainable_norm_modules)
    parameters = dict(model.named_parameters())
    names_by_identity = {id(value): name for name, value in parameters.items()}
    ia3_mode=any(hasattr(module,'ia3_l')for module in model.modules())
    if ia3_mode and allow_projection_expressions is not True:
        raise ValueError('IA3 collection requires its actual source-typed projection capability')

    def projection(role):
        module = model.get_submodule(role.path)
        adapter = _active_adapter(module)
        dropout=getattr(module,'lora_dropout',{}).get(adapter) if isinstance(getattr(module,'lora_dropout',None),dict) else None
        if dropout is None and hasattr(getattr(module,'lora_dropout',None),'__getitem__'):
            dropout=module.lora_dropout[adapter]
        from .training_dropout import ExplicitMaskDropout
        input_dropout=(allow_lora_input_dropout is True and type(dropout)is ExplicitMaskDropout)
        if dropout is not None and not input_dropout and not isinstance(dropout,nn.Identity) and (
                not isinstance(dropout,nn.Dropout) or dropout.p!=0):
            raise ValueError(f'{role.path}: active LoRA dropout needs its own projection-input owner')
        dora=bool(getattr(module,'use_dora',{}).get(adapter,False))
        if (getattr(module, 'merged', False) or getattr(module, 'disable_adapters', False)
                or (dora and allow_projection_expressions is not True)):
            raise ValueError(f'{role.path}: merged/disabled/DoRA adapters are not represented')
        base = module.get_base_layer() if hasattr(module, 'get_base_layer') else getattr(module,'base_layer',module)
        weight = frozen(base.weight, role.path + '.weight')
        if role.storage_layout == 'in_out':
            weight = weight.T  # View only: preserve every source bit, no duplicate frozen matrix.
        elif role.storage_layout != 'out_in':
            raise ValueError(f'{role.path}: unsupported storage layout {role.storage_layout}')
        if tuple(weight.shape) != (role.output_features, role.input_features):
            raise ValueError(f'{role.path}: observed weight and canonical projection geometry disagree')
        bias = getattr(base, 'bias', None)
        trainable_bias_name=None
        if bias is not None:
            if bias.requires_grad:
                if bias.device.type not in ('cpu','meta')or bias.dtype!=source_dtype:
                    raise ValueError(f'{role.path}: trainable projection bias needs its actual CPU/meta {source_dtype} state')
                trainable_bias_name=names_by_identity[id(bias)]
                bias=bias.detach()
            else:bias = frozen(bias, role.path + '.bias')
            if tuple(bias.shape) != (role.output_features,):
                raise ValueError(f'{role.path}: projection bias has the wrong geometry')
        if role.path in full_module_projections:
            source,names=full_module_projections[role.path]
            if (not isinstance(source,nn.Module)or not names
                    or len(names)!=len({local for local,_ in names})
                    or any(local not in dict(source.named_parameters())
                        or not dict(source.named_parameters())[local].requires_grad for local,_ in names)):
                raise ValueError('Full projection requires its actual callable and original parameter ports')
            rank=None
            if hasattr(source,'lora_A'):
                source_adapter=_active_adapter(source)
                if (source_adapter not in source.lora_A or source_adapter not in source.lora_B
                        or source.lora_A[source_adapter].weight.ndim!=2
                        or source.lora_B[source_adapter].weight.ndim!=2
                        or source.lora_A[source_adapter].weight.shape[0]!=source.lora_B[source_adapter].weight.shape[1]):
                    raise ValueError('Composite projection needs actual compatible source LoRA factor geometry')
                rank=source.lora_A[source_adapter].weight.shape[0]
            if input_dropout:
                actual=source.lora_dropout[_active_adapter(source)]
                if (type(actual)is not ExplicitMaskDropout
                        or actual.p!=dropout.p or actual.shape!=dropout.shape
                        or actual.training!=dropout.training or actual.mask.dtype!=torch.float32
                        or actual.mask.dtype!=dropout.mask.dtype or actual.mask.shape!=dropout.mask.shape
                        or actual.mask.stride()!=dropout.mask.stride()):
                    raise ValueError('Composite projection changed its actual original coefficient consumer')
            return DenseProjectionState(role.role,role.path,weight,bias,None,None,None,None,None,
                role.storage_layout,trainable_source_module=source,source_module_parameter_names=tuple(names),
                source_module_logical_rank=rank,
                lora_dropout_source_module=source if input_dropout else None,
                lora_dropout_source_path=(role.path+'.lora_dropout.'+_active_adapter(source))if input_dropout else None)
        if ia3_mode:
            if hasattr(module,'lora_A'):
                raise ValueError('A homogeneous IA3 state cannot silently include another adapter family')
            scale=None;scale_name=None
            if hasattr(module,'ia3_l'):
                if adapter not in module.ia3_l:
                    raise ValueError(f'{role.path}: selected IA3 adapter is absent')
                value=module.ia3_l[adapter]
                expected=(1,role.input_features)if module.is_feedforward else(role.output_features,1)
                if (tuple(value.shape)!=expected or value.dtype!=torch.float32
                        or value.device!=weight.device or not value.requires_grad):
                    raise ValueError(f'{role.path}: IA3 needs its original trainable FP32 matrix scale')
                scale=value.detach();scale_name=names_by_identity[id(value)]
            return DenseProjectionState(role.role,role.path,weight,bias,None,None,None,None,None,
                role.storage_layout,trainable_bias_name,ia3_scale=scale,ia3_parameter_name=scale_name,
                ia3_source_module=module if scale is not None else None,
                frozen_source_module=module if scale is None else None)
        if not hasattr(module,'lora_A'):
            if (allow_projection_expressions is not True or trainable_bias_name is not None
                    or any(value.requires_grad for value in module.parameters())):
                raise ValueError('Untargeted projection requires its actual fully frozen source owner')
            return DenseProjectionState(role.role,role.path,weight,bias,None,None,None,None,None,
                role.storage_layout,frozen_source_module=module)
        a, b = module.lora_A[adapter].weight, module.lora_B[adapter].weight
        if (a.dtype not in((torch.bfloat16,torch.float32)if input_dropout else(source_dtype,)) or b.dtype != a.dtype or a.device != weight.device
                or b.device != weight.device or not a.requires_grad or not b.requires_grad
                or a.shape[1] != role.input_features or b.shape != (role.output_features, a.shape[0])):
            raise ValueError(f'{role.path}: logical A/B geometry, dtype or ownership mismatch')
        scale = float(module.scaling[adapter])
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f'{role.path}: invalid active PEFT scaling')
        magnitude=None;magnitude_name=None
        if dora:
            value=module.lora_magnitude_vector[adapter].weight
            if (value.shape!=(role.output_features,)or value.dtype!=source_dtype
                    or value.device!=weight.device or not value.requires_grad):
                raise ValueError(f'{role.path}: DoRA magnitude needs its actual original {source_dtype} vector')
            magnitude=value.detach();magnitude_name=names_by_identity[id(value)]
        return DenseProjectionState(role.role, role.path, weight, bias, a.detach(), b.detach(), scale,
                                    names_by_identity[id(a)], names_by_identity[id(b)], role.storage_layout,
                                    trainable_bias_name,magnitude,magnitude_name,module if dora else None,
                                    lora_dropout_source_module=module if input_dropout else None,
                                    lora_dropout_source_path=(role.path+'.lora_dropout.'+adapter)if input_dropout else None)

    def norm(path, kind, *, hidden_width):
        if path is None:
            return None
        module = model.get_submodule(path)
        raw_weight = getattr(module, 'weight', None)
        if raw_weight is None:
            if kind != 'layer_norm':
                raise ValueError(f'{path}: absent RMSNorm affine state is not represented')
            if experimental_source_precision is not None:
                epsilon = getattr(module, 'eps', None)
                bias = getattr(module, 'bias', None)
                if epsilon is None or not math.isfinite(float(epsilon)) or float(epsilon) <= 0:
                    raise ValueError(f'{path}: original source normalization epsilon is absent')
                return DenseNormState(path, kind, None,
                    None if bias is None else frozen(bias, path + '.bias'), float(epsilon))
            from .dense_native_layer_norm_caller import observe_native_layer_norm_caller
            caller = observe_native_layer_norm_caller(module, hidden_width=hidden_width)
            if caller.has_weight:
                raise ValueError(f'{path}: norm caller and absent raw affine state disagree')
            bias = getattr(module, 'bias', None)
            if bias is not None:
                bias = frozen(bias, path + '.bias')
            return DenseNormState(path, kind, None, bias, caller.epsilon, caller)
        owned=path in trainable_norm_modules
        if owned:
            source=trainable_norm_modules[path]
            if type(source)is not nn.LayerNorm or type(module)is not nn.LayerNorm:
                raise ValueError('Source-typed trainable affine metadata needs its actual LayerNorm module')
            def actual_affine(value,port):
                original=getattr(source,port)
                if (not isinstance(value,torch.Tensor)or value.requires_grad
                        or value.device.type not in('cpu','meta')or value.dtype not in(torch.bfloat16,torch.float32)
                        or value.dtype!=original.dtype or value.shape!=original.shape
                        or value.device!=original.device or value.stride()!=original.stride()):
                    raise ValueError('Source-owned affine metadata changes original parameter precision/shape/layout')
                return value.detach()
            weight=actual_affine(raw_weight,'weight')
        else:weight = frozen(raw_weight, path + '.weight')
        bias = getattr(module, 'bias', None)
        if bias is not None:
            bias = actual_affine(bias,'bias')if owned else frozen(bias, path + '.bias')
        epsilon = getattr(module, 'variance_epsilon', getattr(module, 'eps', None))
        if epsilon is None or not math.isfinite(float(epsilon)) or float(epsilon) <= 0:
            raise ValueError(f'{path}: normalization epsilon is not represented')
        if weight.ndim != 1 or (bias is not None and bias.shape != weight.shape):
            raise ValueError(f'{path}: normalization affine geometry is not represented')
        if kind == 'rms_norm' and bias is not None:
            raise ValueError(f'{path}: RMSNorm bias must not be silently discarded')
        if owned:
            # Metadata only. The actual high-level source LayerNorm owner,
            # not a frozen-BF16 raw-affine replay, executes these parameters.
            return DenseNormState(path,kind,weight,bias,float(epsilon))
        if experimental_source_precision is not None:
            # Metadata only until a source-typed FP32 norm owner is qualified.
            # No BF16 rawtuple/StableLayerNorm observer is substituted.
            return DenseNormState(path, kind, weight, bias, float(epsilon))
        if kind == 'layer_norm':
            from .dense_native_layer_norm_caller import observe_distinct_affine_norm_caller
            caller = observe_distinct_affine_norm_caller(module, hidden_width=hidden_width)
            if caller is None:
                from .dense_centered_norm_caller import observe_distinct_centered_norm_caller
                caller = observe_distinct_centered_norm_caller(module, hidden_width=hidden_width)
            if caller is not None:
                return DenseNormState(path, kind, weight, bias, caller.epsilon, caller)
        if kind == 'rms_norm' and descriptor.block_norm_placement in ('branch_post_norm', 'pre_post_norm'):
            from .dense_rms_norm_caller import observe_rms_norm_caller
            caller = observe_rms_norm_caller(module, hidden_width=hidden_width)
            return DenseNormState(path, kind, weight, bias, float(epsilon), caller)
        return DenseNormState(path, kind, weight, bias, float(epsilon))

    def collect_layer(layer):
        local_descriptor = descriptor.for_layer(layer.index)
        block_norms = tuple((role, norm(path, descriptor.norm_kind, hidden_width=descriptor.hidden_size))
            for role, path in layer.block_norm_paths)
        roles = dict(block_norms)
        if block_norms and (tuple(roles) != ('attention_input', 'attention_output', 'mlp_input', 'mlp_output')
                or descriptor.block_norm_placement != 'pre_post_norm'
                or roles['attention_input'].path != layer.input_norm_path
                or roles['mlp_input'].path != layer.post_attention_norm_path):
            raise ValueError('Four-boundary norm state differs from its actual mapped role authority')
        return DenseLayerState(layer.index, tuple(projection(p) for p in layer.projections),
        roles['attention_input'] if block_norms else norm(layer.input_norm_path, descriptor.norm_kind, hidden_width=descriptor.hidden_size),
        roles['mlp_input'] if block_norms else norm(layer.post_attention_norm_path, descriptor.norm_kind, hidden_width=descriptor.hidden_size),
        norm(layer.query_norm_path, descriptor.attention_qk_norm,
            hidden_width=(local_descriptor.attention_heads * local_descriptor.head_dimension
                if descriptor.block_norm_placement == 'branch_post_norm' else local_descriptor.head_dimension)),
        norm(layer.key_norm_path, descriptor.attention_qk_norm,
            hidden_width=(local_descriptor.kv_heads * local_descriptor.head_dimension
                if descriptor.block_norm_placement == 'branch_post_norm' else local_descriptor.head_dimension)), block_norms)
    layers = tuple(collect_layer(layer) for layer in mapping.layers)
    output_embedding = model.get_output_embeddings()
    if output_embedding is None:
        # Role discovery proved a REAL functional F.linear on this embedding,
        # not merely a tying flag. Bind its zero-copy frozen operand; retain
        # the explicit native-admission guard until the outer caller is owned.
        if (mapping.functional_tied_head_source_sha256 is None
                or mapping.lm_head_path != mapping.embedding_path):
            raise ValueError('absent dense output module needs actual functional tied role discovery')
        output_embedding = model.get_submodule(mapping.lm_head_path)
        if not isinstance(output_embedding, nn.Embedding):
            raise ValueError('functional tied dense output role must be the actual embedding module')
    elif mapping.functional_tied_head_source_sha256 is not None:
        raise ValueError('functional tied output discovery contradicts the actual output getter')
    lm_head_bias = getattr(output_embedding,'bias',None)
    state = DenseCanonicalState(descriptor, mapping, layers, tuple(projection(p) for p in mapping.global_projections),
        norm(mapping.final_norm_path, descriptor.norm_kind, hidden_width=descriptor.hidden_size),
        frozen(model.get_input_embeddings().weight, mapping.embedding_path + '.weight'),
        frozen(output_embedding.weight, mapping.lm_head_path + '.weight'),
        tuple(name for name, value in parameters.items() if value.requires_grad),
        frozen(lm_head_bias,mapping.lm_head_path+'.bias') if lm_head_bias is not None else None)
    logical = state.logical_state()
    expected=sum(sum(name is not None for name in (p.a_parameter_name,p.b_parameter_name,
        p.trainable_bias_parameter_name,p.dora_magnitude_parameter_name,p.ia3_parameter_name))for p in state.projections)
    if len(logical) != expected or set(logical) != set(state.parameter_order):
        missing = sorted(set(state.parameter_order) - set(logical))
        raise ValueError(f'Canonical dense state must represent every trainable parameter exactly once; missing={missing}')
    return state
