"""Pinned descriptor-initialization domain, not new embedding arithmetic.

The descriptor retains the original width/core split and reader/compute code.
Only its physically allocated output-row initialization extent changes. Actual
TensorSpec validation, UINT32 addressing and physical admission remain required.
This proof is BF16-specific; it never admits FP32/BF8 VJPs by extrapolation.
"""
CONTRACT = 'ORIGINAL_BF16_DENSE_EMBEDDING_PADDED_ROW_INITIALIZER_DOMAIN_V1'
PROOF = 'ORIGINAL_EMBEDDING_DESCRIPTOR_SINGLE_EXTENT_SUBSTITUTION_PROOF_V1'
UINT32_MAX = (1 << 32) - 1


def physical_geometry(shape):
    if (not isinstance(shape, list) or len(shape) != 2
            or any(type(value) is not int or value <= 0 for value in shape)):
        return None
    rows, width = shape
    padded_rows, padded_width = ((rows + 31)//32)*32, ((width + 31)//32)*32
    # Original operation, descriptor counters and reader page IDs are UINT32.
    # No tested-width ceiling: the original kernel owns actual work splitting,
    # L1/CB reservations and device admission for each prepared TensorSpec.
    row_tiles, column_tiles = padded_rows//32, padded_width//32
    if (max(rows, width, padded_rows, padded_width) > UINT32_MAX
            or row_tiles * column_tiles > UINT32_MAX):
        return None
    return dict(logical_rows=rows, logical_width=width, padded_rows=padded_rows,
                padded_width=padded_width, row_tiles=row_tiles, column_tiles=column_tiles,
                output_tiles=row_tiles*column_tiles, output_bytes=row_tiles*column_tiles*2048)


def matches(requirement, domain):
    if (domain.get('geometry_contract') != CONTRACT
            or requirement.get('kind') != 'embedding_backward_descriptor'
            or requirement.get('source_dtype') != 'torch.bfloat16'
            or domain.get('source_dtype') != 'torch.bfloat16'
            or physical_geometry(requirement.get('shape')) is None):
        return False
    # This domain covers the initialization repair ONLY; original source
    # semantic attributes still match the separately qualified caller domain.
    return (requirement.get('semantic') == domain.get('semantic')
            and requirement.get('semantics') == domain.get('semantics'))


def validate_static_proof(value):
    expected = {
        'compiler_output_and_source_arithmetic_unchanged': True,
        'original_reader_and_compute_bytes_unchanged': True,
        'original_SDK_operation_validation_unchanged': True,
        'only_descriptor_extent_and_non_numerical_observer_changed': True,
        'physical_allocation_required_before_descriptor': True,
        'width_work_split_unchanged': True,
        'physical_capacity_and_L1_CB_guards_still_required': True,
        'dtype_generalization_claimed': False,
    }
    if (value.get('schema') != PROOF or value.get('geometry_contract') != CONTRACT
            or any(value.get(key) is not flag for key, flag in expected.items())
            or value.get('normalized_descriptor_matches_original_single_substitution') is not True
            or value.get('repair_dso_sha256') != 'd309b4cea6672ca0ac1db2b4b66e733e2bb53bd4556e8e558504f5a7c895d670'
            or set(value.get('physical_width_evidence', {})) != {'2048','8192'}):
        raise ValueError('Parameterized embedding repair lacks its exact SDK structural/physical proof')
    import re
    pins = value.get('source_sha256', {})
    if (set(pins) != {'original_descriptor','repaired_descriptor','original_validation','original_reader','original_compute'}
            or any(not re.fullmatch('[0-9a-f]{64}', item) for item in pins.values())):
        raise ValueError('Parameterized embedding proof omits exact source implementation pins')
    return value
