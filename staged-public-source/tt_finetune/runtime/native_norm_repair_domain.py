"""Shape-parametric compiler ownership scope, distinct from model acceptance.

The exact COW builder copies operands with their ORIGINAL encoded TensorType
and calls the same original BN builder. It contains no shape/dtype/model branch.
Exact F32 caller with homogeneous BF16/F32 affine Source math was independently
compared14405/14418. Native model/cold composed acceptance stays separate.
"""
import math
CONTRACT='SOURCE_TYPED_LAYERNORM_PRIVATE_STATISTICS_COW_DOMAIN_V1'
PROOF='ORIGINAL_COMPILER_TYPED_STATISTICS_COPY_EFFECTS_DOMAIN_PROOF_V1'
PASS_SHA='0167af461719009a300e2496f3421d8c7ccf0d761535f4836b81b0a5c9e4dc0a'
COMPILER_SHA='75d6ebe4465b19eb9415fa2345418d8c115268f4ad6e4a2f9f7edeffe19cb1d1'


def matches(requirement,domain):
    if (domain.get('geometry_contract')!=CONTRACT or requirement.get('kind')!='compiler_statistics_local'
            or requirement.get('semantic')!='ORIGINAL_HIGHLEVEL_NN_LAYERNORM_PRIVATE_STATISTICS_V1'
            or requirement.get('semantic')!=domain.get('semantic')
            or requirement.get('source_dtype')!='torch.float32' or domain.get('source_dtype')!='torch.float32'):
        return False
    shape=requirement.get('shape');semantics=requirement.get('semantics',{})
    if (not isinstance(shape,list)or len(shape)<2 or any(type(n)is not int or not 0<n<2**32 for n in shape)
            or math.prod(shape)>=2**32 or semantics.get('normalized_shape')!=[shape[-1]]
            or set(semantics)!={'epsilon','normalized_shape'}
            or type(semantics.get('epsilon'))not in(int,float)
            or not math.isfinite(semantics['epsilon'])or semantics['epsilon']<=0):return False
    affine=requirement.get('affine_dtypes')
    # Gamma/beta presence remains an actual original callable property. The
    # repair touches neither; its mean/variance operands preserve exact type.
    return (isinstance(affine,dict)and set(affine)<={'weight','bias'}
        and all(value==domain.get('affine_dtype')for value in affine.values())
        and domain.get('affine_dtype')in('torch.bfloat16','torch.float32'))


def validate_static_proof(value):
    flags=('same_original_BN_builder_and_all_arithmetic_attributes',
        'private_copies_use_exact_original_encoded_operand_types',
        'no_shape_dtype_model_or_affine_selection_in_repair',
        'actual_converter_effect_interface_and_CSE_ownership_pass',
        'actual_FP32_caller_BF16_and_FP32_affine_source_components_pass',
        'original_SDK_TensorSpec_and_physical_guards_required')
    if (value.get('schema')!=PROOF or value.get('geometry_contract')!=CONTRACT
            or value.get('repair_dso_sha256')!=PASS_SHA or value.get('compiler_sha256')!=COMPILER_SHA
            or any(value.get(flag)is not True for flag in flags)
            or value.get('Native_full_model_qualification_claimed')is not False
            or value.get('new_FP32_composed_cold_qualification_claimed')is not False):
        raise ValueError('Typed COW domain lacks its exact source/effects/component ownership proof')
    return value
