"""Frozen RHS storage annotations, separate from logical arithmetic dtypes.

Reuse the existing TT compiler operation. This module neither quantizes on
HOST nor makes a BF16 Native projection capable of consuming block-float.
Execution selection and independent numerical/physical acceptance are separate.
"""
from __future__ import annotations


CONTRACT = "SOURCE_TYPED_FROZEN_STORAGE_POLICY_V1"
FORMATS = frozenset(("bf16", "bfp_bf8", "bfp_bf4"))
TILE_BYTES = {"bf16": 2048, "fp32": 4096, "bfp_bf8": 1088, "bfp_bf4": 576}


def frozen_storage_contract(model, eligible, overrides):
    """Validate actual frozen parameters before registering any annotation.

    ``eligible`` is the existing semantic Linear/Conv1D planner roster, not
    model names, tensor-shape guesses, or all ``*.weight`` parameters.
    """
    import torch

    actual = dict(model.named_parameters())
    if not isinstance(eligible, dict) or not isinstance(overrides, dict):
        raise TypeError("Frozen storage requires explicit parameter and override mappings")
    if set(overrides) - set(eligible):
        raise ValueError("Frozen storage annotations must remain within the frozen RHS roster")
    rows = []
    for name, parameter in eligible.items():
        if (actual.get(name) is not parameter or parameter.requires_grad or
                parameter.ndim != 2 or parameter.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("Frozen storage needs its unchanged real BF16/FP32 RHS parameter: " + name)
        source_format = "bf16" if parameter.dtype == torch.bfloat16 else "fp32"
        target = overrides.get(name, source_format)
        if name in overrides and target not in FORMATS:
            raise ValueError("Unrepresented frozen storage format: " + str(target))
        shape = tuple(parameter.shape)
        if any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Frozen storage needs positive actual RHS dimensions")
        tiles = ((shape[0] + 31) // 32) * ((shape[1] + 31) // 32)
        rows.append(dict(name=name, source_dtype=str(parameter.dtype),
                         source_shape=list(shape), storage_format=target,
                         compiler_annotation_requested=name in overrides,
                         changes_source_format=target != source_format,
                         compiler_tile_bytes=TILE_BYTES[target],
                         one_tiled_view_bytes=tiles * TILE_BYTES[target],
                         source_logical_bytes=parameter.numel() * parameter.element_size()))
    formats = sorted({row["storage_format"] for row in rows})
    reduced = any(fmt in ("bfp_bf8", "bfp_bf4") for fmt in formats)
    source_override = any(row["changes_source_format"] for row in rows)
    return dict(contract=CONTRACT, parameters=rows, storage_formats=formats,
                has_reduced_frozen_storage=reduced,
                numerical_contract=(
                    "deterministic_native_mixed_blockfloat_frozen_weights"
                    if {"bfp_bf8", "bfp_bf4"}.issubset(formats) else
                    "deterministic_native_blockfloat_frozen_weights" if reduced else
                    "explicit_compiler_frozen_weight_type_override" if source_override else
                    "bf16_exact" if all(row["source_dtype"] == "torch.bfloat16" for row in rows) else
                    "source_exact_no_reduced_storage"),
                source_logical_dtype_is_not_physical_storage_format=True,
                trainable_parameters_gradients_and_optimizer_precision_unchanged=True,
                compiler_annotation="tt.weight_dtype_override:ttcore.weight_dtype",
                HOST_quantization_or_dequantization=False,
                policy_is_not_numerical_or_physical_acceptance=True)


def annotate_frozen_weight_storage(model, eligible, overrides, *, annotation=None):
    """Bind the original compiler operation; do not manufacture packed bytes."""
    report = frozen_storage_contract(model, eligible, overrides)
    if annotation is None:
        from tt_torch import apply_weight_dtype_overrides
        annotation = apply_weight_dtype_overrides
    if any('.'not in name for name in overrides):
        # The original SDK resolves names with rsplit('.',1), so a bare root
        # nn.Linear/Conv1D Parameter needs a namespace. This wrapper owns the
        # SAME module/Parameters; it neither copies nor changes arithmetic.
        import torch
        root=torch.nn.Module();root.add_module('_source_root',model)
        prefix='_source_root.'
        applied=annotation(root,{prefix+name:dtype for name,dtype in overrides.items()})
        if (not isinstance(applied,list)or any(not isinstance(item,tuple)or len(item)!=2
                or not isinstance(item[0],str)or not item[0].startswith(prefix)for item in applied)):
            raise RuntimeError('Original compiler annotation lost its root module namespace')
        applied=[(name[len(prefix):],dtype)for name,dtype in applied]
    else:
        applied = annotation(model, dict(overrides))
    expected = list(overrides.items())
    if (not isinstance(applied, list) or len(applied) != len(expected) or
            set(applied) != set(expected)):
        raise RuntimeError("Original compiler annotation did not bind the exact frozen storage roster")
    report["applied_annotations"] = [dict(name=name, storage_format=fmt) for name, fmt in applied]
    return applied, report
