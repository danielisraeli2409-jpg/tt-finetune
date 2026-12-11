"""Experimental original-FP32 source metadata for the SAME dense engine.

This records actual source types and prepares existing geometry planning. It
does not grant Native admission, choose another backend, cast a parameter, or
qualify a new numerical contract. Frozen physical BF8/BF4 formats are separate
from these original logical operand types and are never selected here.
"""
from dataclasses import dataclass, replace
from collections import Counter

import torch


FP32_SOURCE_CONTRACT = 'EXPERIMENTAL_ORIGINAL_FP32_DENSE_SOURCE_V1'


def _parameter_signature(model):
    return tuple((name, tuple(value.shape), str(value.dtype), tuple(value.stride()),
                  value.requires_grad)
                 for name, value in model.named_parameters(remove_duplicate=False))


@dataclass(frozen=True)
class DenseSourcePrecision:
    """Actual source operand metadata; it is NOT a numerical authority."""
    contract: str
    dtype: torch.dtype
    parameter_signature: tuple

    def __post_init__(self):
        if (self.contract != FP32_SOURCE_CONTRACT or self.dtype != torch.float32
                or not self.parameter_signature):
            raise ValueError('Experimental source precision requires its actual FP32 model signature')

    def validate_model(self, model):
        if self.parameter_signature != _parameter_signature(model):
            raise ValueError('Original source parameter shape/dtype/layout/trainability changed')
        frozen = [value for value in model.parameters() if not value.requires_grad
                  and value.is_floating_point()]
        if not frozen or any(value.dtype != self.dtype for value in frozen):
            raise ValueError('Actual frozen base must retain original Float32 storage')
        return self.dtype

    def validate_descriptor(self, canonical):
        if (canonical.architecture.dtype != 'float32'
                or canonical.embedding_weight.dtype != self.dtype
                or canonical.lm_head_weight.dtype != self.dtype
                or any(p.weight_out_in.dtype != self.dtype for p in canonical.projections)):
            raise ValueError('Canonical model does not preserve actual source Float32 operands')

    def document(self):
        return dict(contract=self.contract, source_dtype=str(self.dtype),
            frozen_storage_policy='original_source_dtype_no_compression_selected',
            parameter_signature=self.parameter_signature,
            Native_execution_qualified=False, independent_TT_accuracy_qualified=False)


def observe_fp32_source_precision(model):
    """No values/weights/RNG are read, changed, rounded, or initialized."""
    result = DenseSourcePrecision(FP32_SOURCE_CONTRACT, torch.float32,
                                  _parameter_signature(model))
    result.validate_model(model)
    return result


def dense_source_dtype(model, observation=None):
    if observation is None:
        return torch.bfloat16  # Preserve the existing default source ABI.
    if type(observation) is not DenseSourcePrecision:
        raise ValueError('Source precision must be an explicit actual-model observation')
    return observation.validate_model(model)


@dataclass(frozen=True)
class DenseSourcePrimitive:
    role: str
    source_path: str
    input_dtype: str
    output_dtype: str
    geometry: tuple
    source_semantics: str
    reusable_implementation: str

    def document(self):
        return dict(vars(self), Native_owner_qualified=False)


class MissingDenseSourceOwner(NotImplementedError):
    """Specific unimplemented source contracts, never an estimated OOM."""
    def __init__(self, requirements):
        self.requirements = tuple(requirements)
        super().__init__('Original Float32 source needs qualified Native owners: ' +
                         ', '.join(f'{item.role}@{item.source_path}' for item in self.requirements))


def fp32_source_requirements(canonical, *, batch_size, sequence_length):
    """Derive exact missing operand signatures from actual architecture roles."""
    if (canonical.architecture.dtype != 'float32'
            or type(batch_size) is not int or batch_size < 1
            or type(sequence_length) is not int or sequence_length < 1):
        raise ValueError('Float32 requirements need the original typed canonical geometry')
    d, rows = canonical.architecture, batch_size * sequence_length
    f32 = str(torch.float32)
    ports = [DenseSourcePrimitive('input_embedding', canonical.mapping.embedding_path,
        'torch.int64', f32, (batch_size, sequence_length, d.hidden_size),
        'actual source lookup/position/scalar order, no BF16 lookup tape',
        'existing live-ID input port and literal module owner')]
    for layer in canonical.layers:
        local = d.for_layer(layer.index)
        ports.append(DenseSourcePrimitive('bounded_attention', canonical.mapping.layers[layer.index].path,
            f32, f32, (batch_size, local.attention_heads, local.kv_heads,
                      sequence_length, local.head_dimension),
            'actual score/scale/mask/probability/position/dQ/dK/dV reduction contract; bounded two-axis scratch',
            'existing explicit FP32 adjoint cores, after matching actual source contract'))
        for norm in (layer.input_norm, layer.post_norm, layer.query_norm, layer.key_norm):
            if norm is not None:
                ports.append(DenseSourcePrimitive('normalization', norm.path, f32, f32,
                    (rows, d.hidden_size if norm.weight is None else norm.weight.numel()),
                    'actual source ' + norm.kind + ' and original affine/rounding order',
                    'actual high-level SourceTT norm binding; new FP32 component proof required'))
    for projection in canonical.projections:
        ports.append(DenseSourcePrimitive('projection', projection.path, f32, f32,
            (rows, projection.weight_out_in.shape[1], projection.weight_out_in.shape[0],
             projection.logical_rank),
            'actual source ' + projection.source_storage_layout + ' linear/adapter forward and VJPs',
            'literal module/source-first VJP; existing actual FP32 TTNN 2D matmul/linear where source matches'))
    if canonical.final_norm is not None:
        ports.append(DenseSourcePrimitive('normalization', canonical.final_norm.path, f32, f32,
            (rows, d.hidden_size), 'actual final source norm and affine precision',
            'actual high-level SourceTT norm binding; new FP32 component proof required'))
    ports.append(DenseSourcePrimitive('head_loss', canonical.mapping.lm_head_path, f32, f32,
        (rows, d.hidden_size, canonical.lm_head_weight.shape[0]),
        'actual source logits, label mask, loss reduction and hidden/parameter VJP',
        'literal source head/module owner and existing typed loss/optimizer transport'))
    return tuple(ports)


@dataclass(frozen=True)
class DenseSourcePrecisionPlan:
    """Preparation-only wrapper; the underlying geometry is never a PASS."""
    source_precision: DenseSourcePrecision
    geometry_plan: object
    requirements: tuple
    parameter_gradient_optimizer_bytes: int

    def require_native_owners(self):
        # Independent owners and silicon proofs will replace these gaps one
        # contract at a time. The BF16 public selector is intentionally intact.
        raise MissingDenseSourceOwner(self.requirements)

    def document(self):
        return dict(source_precision=self.source_precision.document(),
            geometry_plan=self.geometry_plan.to_dict(),
            geometry_only_NOT_runtime_selection=True,
            parameter_gradient_optimizer_bytes=self.parameter_gradient_optimizer_bytes,
            missing_primitives=[item.document() for item in self.requirements],
            Native_execution_permitted=False, numerical_acceptance=False,
            memory_accounting='source dtype estimate; no observed physical peak/workspace proof',
            implicit_fallback_selected=False)


def plan_dense_source_precision(canonical, observation, *, rank, batch_size,
                                sequence_length, hardware=None):
    """Reuse the existing planner with actual dtype and actual LoRA geometry."""
    if type(observation) is not DenseSourcePrecision:
        raise ValueError('Typed dense planning needs an actual source observation')
    observation.validate_descriptor(canonical)
    from .execution_planner import LoRATargetGeometry, plan_execution
    counts = Counter((p.role, p.weight_out_in.shape[1], p.weight_out_in.shape[0])
                     for p in canonical.projections if p.logical_rank is not None)
    if not counts or any(p.logical_rank not in (None, rank) for p in canonical.projections):
        raise ValueError('Typed source planner needs the actual homogeneous LoRA rank')
    targets = tuple(LoRATargetGeometry(*key, count) for key, count in sorted(counts.items()))
    geometry = plan_execution(canonical.architecture, rank=rank,
        batch_size=batch_size, sequence_length=sequence_length,
        lora_targets=targets, hardware=hardware)
    # The legacy estimator reserves BF16 parameter/gradient + FP32 moments.
    # Replace only that logical training-state term using ACTUAL source types.
    # This does not claim a complete physical peak or admit execution.
    values = canonical.logical_state()
    actual = sum(value.numel() * value.element_size() * 4 for value in values.values())
    geometry = replace(geometry, estimated_device_bytes=geometry.estimated_device_bytes
        - geometry.lora_parameter_count * 12 + actual,
        lora_parameter_count=sum(value.numel() for value in values.values()))
    return DenseSourcePrecisionPlan(observation, geometry,
        fp32_source_requirements(canonical, batch_size=batch_size, sequence_length=sequence_length), actual)
