"""Reconnect the original finite-word-proven FP32 whole-tile head split."""

from pathlib import Path

from native_engine.head_tile_transport import CONTRACT, _checked, _link, _sites, _verify_overlay
from native_engine.optimization import pin, read, save
from native_engine.original_optimizer_loader import original_module, original_reference


PASS_NAME = 'original_FP32_direct_head_tile_transport'
AUTHORITY = {
    'schema_hash': 'ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d',
    'geometry': dict(B=1, H=16, S=4096, D=128, kind='Float32', direction='split'),
    'source_signature': '9d5e2e7d1c6e411e06aea7620f72c7d5ffbcdf95d9710b42917651f0a2af3c90',
}
ARTIFACTS = {
    'selector': ('check_head_tile_transport_4675.py',
                 '8ce54d1cde56277247fa9b798fedeef03603671b1930e38cc5064b0ac9d84fdf'),
    'export': ('modular-compiled-training-20261028-001/head-tile-transport-export-4692/RESULT.json',
               '96001b8f86312f22bffb02365d81c3c447e25bf2ecb40b11b68bb22f48c237e6'),
    'linker': ('modular-compiled-training-20261028-001/head-tile-linker-4685/BUILD.json',
               '0ed39e2ae87ad2f7a592ff64d3f2aa3255fd43ac7d11e2657fbdf3b2f0abbf81'),
}


def _validate_component(export):
    geometry = AUTHORITY['geometry']
    native, = [row for row in export['cases'] if row['geometry'] == geometry]
    native = dict(native)
    keys = ('image', 'metadata', 'component', 'execution', 'contract', 'actual_program')
    native.update({key: original_reference(native[key]) for key in keys})
    proofs = [native[key] for key in keys]
    for identity in proofs:
        _checked(identity)
    result = read(native['component']['path'])
    receipt = read(native['execution']['path'])
    inputs = read(native['contract']['path'])['inputs']
    actual = read(native['actual_program']['path'])
    case, = [row for row in result['cases'] if row['geometry'] == geometry]
    proof = case['proof']
    kernel_sources = [row['source'] for row in native['descriptor']['kernels']]
    if (result['status'] != 'DIRECT_HEAD_TILE_TRANSPORT_NATIVE_COMPONENT_WORD_PASS;BF16_PHYSICAL_SIGNED_ZERO_PASS;MODEL_PENDING'
            or result['ATen_fallback'] or receipt['observed']['exit_code'] != 0
            or receipt['observed']['safety_event'] is not None or not receipt['source_runtime_inputs_unchanged']
            or case['numerical_scope'] != 'ALL_RETURNED_WORDS;FULL_PHYSICAL_SPECIAL_VALUE_AND_MODEL_ACCEPTANCE_PENDING'
            or native['physical_BF16_negative_zero'] is not False
            or case['physical_signed_zero_seed_independently_verified'] is not False
            or geometry not in inputs['cases'] or actual['geometry'] != geometry
            or set(case['comparisons']) != {'CPU_logical_order', 'unchanged_XLA_chain'}
            or not all(row['bit_exact'] and row['finite'] and row['bit_mismatches'] == 0
                       for row in case['comparisons'].values())
            or kernel_sources != [row['cpp_source'] for row in actual['program']['kernels']]
            or proof != actual['proof'] or proof['contract'] != CONTRACT or not proof['raw_word_transport']
            or proof['numerical_compute'] or proof['intermediate_tensor_or_private_DRAM_map']):
        raise ValueError('Original FP32 head-tile component no longer matches its finite-word evidence')
    return native, proofs


def restore(program, *, source_root, directory, metadata_helper):
    """Return the linked plan and review, or the original object and None when inapplicable."""
    if program['schema'] != 'experimental_compact_training_program_variants_v3' or program['trace_replay']:
        return program, None
    if any(program['geometry'].get(axis) != AUTHORITY['geometry'][axis] for axis in ('B', 'S')):
        return program, None
    assets = {key: original_reference(dict(path=str(Path(source_root) / path), sha256=digest))
              for key, (path, digest) in ARTIFACTS.items()}
    selector_path = _checked(assets['selector'])

    original = original_module('check_head_tile_transport_4675')

    if Path(original.__file__).resolve() != selector_path.resolve():
        raise ValueError('Original FP32 head-tile selector loaded from a different source')
    sites = list(_sites(program, original.select, AUTHORITY))
    if not sites:
        return program, None

    native, component_dependencies = _validate_component(read(_checked(assets['export'])))
    tool = read(_checked(assets['linker']))
    tool_fields = ('source', 'helper', 'header', 'schema', 'raw_clone')
    tool.update({key: original_reference(tool[key]) for key in tool_fields})
    tool_dependencies = [tool[key] for key in tool_fields]
    for identity in [*tool_dependencies, metadata_helper]:
        _checked(identity)

    from tt_finetune.native_compiler_metadata import extract

    directory = Path(directory)
    directory.mkdir()
    linked = [_link(tool, native, module, doc, target, directory) for _, module, doc, target in sites]
    metadata = directory / 'metadata'
    request = directory / 'METADATA_REQUEST.json'
    save(request, dict(helper=metadata_helper, output=str(metadata), images=[row['image'] for row in linked]))
    extract(request)
    reports = read(metadata / 'index.json')
    modules = list(program['modules'])
    for (position, _, doc, target), change in zip(sites, linked, strict=True):
        identity = reports[change['image']['sha256']]
        _verify_overlay(doc, read(_checked(identity)), target, native)
        modules[position] = dict(modules[position], image=change['image'], metadata=identity)
        change['metadata'] = identity

    review = directory / 'REVIEW.json'
    save(review, dict(
        contract=CONTRACT, authority=AUTHORITY, changed_modules=linked,
        implementation_dependencies=[pin(Path(__file__).resolve()), *assets.values(), *tool_dependencies,
                                     *component_dependencies, metadata_helper],
        all_outer_runtime_fields_unchanged=True, all_non_target_operations_signed_exact=True,
        external_module_abi_exact=True, original_payload_byte_identical=True,
        historical_fp32_component_finite_returned_words_exact=True,
        FP32_special_physical_seeds_verified=False, current_fit_full_step_acceptance=False,
        scope='HOST_LINK_ONLY_WITH_ORIGINAL_FP32_FINITE_WORD_COMPONENT_EVIDENCE',
    ))
    return dict(program, modules=modules), review
