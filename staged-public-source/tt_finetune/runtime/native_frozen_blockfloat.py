"""Original SDK block-float annotations for existing frozen Linear owners.

This is a limited source-typed candidate. CPU annotation clones are not BFP
execution. Actual compiled input formats and signed forward/dX must be proved
on the qualified SDK before any public Native admission is extended.
"""
import torch
import math

from .frozen_weight_storage import CONTRACT, TILE_BYTES


def source_linear_storage_contract(projection, storage_format):
    if storage_format not in ('bfp_bf8', 'bfp_bf4'):
        raise ValueError('Frozen block-float needs an explicit original SDK BF8/BF4 storage format')
    module = projection.frozen_source_module
    if (type(module) is not torch.nn.Linear or projection.source_storage_layout != 'out_in' or
            projection.lora_a is not None or projection.lora_b is not None or
            projection.ia3_scale is not None or projection.dora_magnitude is not None or
            projection.trainable_source_module is not None):
        raise ValueError('Block-float candidate requires its actual frozen nn.Linear source owner')
    weight = module.weight
    if (not isinstance(weight, torch.nn.Parameter) or weight.requires_grad or
            weight.dtype != torch.bfloat16 or weight.device.type != 'cpu' or
            not weight.is_contiguous() or projection.weight_out_in.dtype != weight.dtype or
            projection.weight_out_in.shape != weight.shape or
            projection.weight_out_in.data_ptr() != weight.data_ptr() or
            projection.weight_out_in.stride() != weight.stride()):
        raise ValueError('Block-float candidate must preserve original contiguous CPU BF16 frozen source words')
    if (module.bias is not None and (module.bias.requires_grad or module.bias.dtype != weight.dtype or
            module.bias.device != weight.device or projection.bias is None or
            projection.bias.data_ptr() != module.bias.data_ptr())):
        raise ValueError('Block-float candidate bias must remain original unannotated frozen BF16')
    rows, columns = weight.shape
    return dict(contract=CONTRACT, source_operator='torch.nn.Linear',
                source_weight_shape=list(weight.shape), source_weight_dtype=str(weight.dtype),
                source_storage_layout='out_in', requested_storage_format=storage_format,
                compiler_annotation='tt.weight_dtype_override:ttcore.weight_dtype',
                source_weight_bytes=weight.numel()*weight.element_size(),
                one_BFP_tiled_view_bytes=((rows+31)//32)*((columns+31)//32)*TILE_BYTES[storage_format],
                numerical_contract='deterministic_native_blockfloat_frozen_weights',
                BF16_equivalence_claimed=False, CPU_quantization=False,
                compiled_forward_and_dX_formats_verified=False,
                actual_allocator_peak_or_full_model_acceptance=False)


def annotate_original_device_rhs(weight, storage_format):
    """Invoke the exact SDK custom operation on original lazy XLA backing."""
    if (storage_format not in ('bfp_bf8','bfp_bf4') or not isinstance(weight,torch.Tensor) or
            weight.device.type != 'xla' or weight.dtype != torch.bfloat16 or
            weight.requires_grad or weight.ndim != 2):
        raise ValueError('Block-float annotation requires original nontrainable BF16 XLA RHS, never CPU clone execution')
    from tt_torch.custom_ops import mark_argument_attributes, weight_dtype_override
    # The original TT frontend marks actual Parameter arguments before the
    # per-weight dtype annotation. Raw XLA inputs otherwise remain ordinary
    # inputs and the compiler can legally leave the requested storage unused.
    parameter = mark_argument_attributes(weight, "parameter")
    result = weight_dtype_override(parameter, storage_format)
    if (not isinstance(result,torch.Tensor) or result.dtype != weight.dtype or
            result.shape != weight.shape or result.device != weight.device):
        raise RuntimeError('Original block-float annotation changed its logical source ABI')
    return result


def compiled_rhs_format_evidence(programs, *, storage_format, logical_weight_shape):
    """Inspect actual submitted binary input descriptors, not logical dtype.

    The caller supplies metadata from the exact submitted Binary/program.
    This proves declared compiled input format, not allocator peak or aliasing.
    """
    names={'bfp_bf8':{'bfpbf8','bfpbfloat8','bfloat8b','bfloat8_b'},
           'bfp_bf4':{'bfpbf4','bfpbfloat4','bfloat4b','bfloat4_b'}}
    if storage_format not in names:
        raise ValueError('Unknown block-float compiler storage profile')
    matches=[]
    for item in programs:
        for port,value in enumerate(item['metadata']['inputs']):
            descriptor=value['desc'];memory=descriptor['layout']['memory_desc']
            spelling=memory['data_type'];normalized=spelling.lower().replace('_','')
            if (normalized in names[storage_format] and
                    math.prod(descriptor['shape'])==math.prod(logical_weight_shape) and
                    memory['storage_type']=='Device' and memory['tile_shape']==dict(y=32,x=32)):
                matches.append(dict(binary_sha256=item['binary_sha256'],program=item['program'],
                                    input_port=port,descriptor=descriptor))
    if not matches:
        raise ValueError('Submitted frozen projection has no actual original BFP weight input descriptor')
    return dict(requested_storage_format=storage_format,compiled_weight_inputs=matches,
                actual_allocator_bytes_or_complete_physical_qualification=False)
