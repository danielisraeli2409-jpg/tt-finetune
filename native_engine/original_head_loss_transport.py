"""Restore the original source-exact head and loss reader transformations."""

from pathlib import Path

from .literal_reader_rewrite import rewrite_readers
from .structural import pin, read
from .optimization import checked_reference, save
from .original_optimizer_loader import original_module, original_reference


PASS_NAME = 'original_balanced_head_loss_page_transport'


def _balanced_scatter(source, operation, kernel):
    transform = original_module("balanced_identity_scatter_banks12992").transform

    ranges = kernel['core_ranges']['core_ranges']
    if len(ranges) != 1 or ranges[0]['start_coord'] != {'x': 0, 'y': 0}:
        return None
    end = ranges[0]['end_coord']
    replacement = transform(source, workers=(end['x'] + 1) * (end['y'] + 1))
    if replacement is None:
        return None
    code, proof = replacement
    tensors = operation['io_tensors']
    rows, vocabulary = tensors[0]['desc']['shape'][-2:]
    begin, limit = proof['source_interval']
    if (len(tensors) != 3 or tensors[1] != tensors[2]
            or vocabulary != proof['vocabulary'] or (rows + 31) // 32 != (limit - begin + 31) // 32
            or end['x'] + 1 != proof['actual_descriptor_grid_width']):
        return None
    return code, proof


def _nll_zero_pages(source, operation, kernel):
    transform = original_module("nonhot_nll_zero_tiles_strict13028").transform

    return transform(source, operation['program'])


def restore(program, *, source_root, directory, metadata_helper):
    """Apply the original reader predicates to the actual lowered module descriptors."""
    if program.get('trace_replay') is not False:
        return None
    archive = Path(source_root) / 'modular-compiled-training-20261028-001'
    stages = (
        ('balanced-scatter', 'bloom-new90-balanced-banks12995', _balanced_scatter),
        ('nonhot-loss-pages', 'case03-zero-page13246', _nll_zero_pages),
    )
    selected = program
    applied = []
    dependencies = []
    prepared_tool = None
    for name, original_stage, transform in stages:
        authority = pin(archive / original_stage / 'READER_TRANSPORT_PROOF.json')
        proof = read(authority['path'])
        if not (proof['inverse_original_program_exact'] and proof['no_model_name_dispatch']
                and proof['no_new_allocation_or_FP_math_or_reduction_change']):
            raise ValueError('Original head/loss reader proof is incomplete')
        tool, source = (checked_reference(original_reference(proof[key]))
                        for key in ('tool_build', 'transformer'))
        if (Path(source_root) / "PACKAGE_BINDING.json").is_file():
            from .original_paged_reader_resources import tool_authority

            if prepared_tool is None:
                prepared_tool = tool_authority(directory.with_name(directory.name + "-tool"))
            expected, installed = read(tool["path"]), read(prepared_tool["path"])
            if any(expected[key]["sha256"] != installed[key]["sha256"] for key in ("helper", "schema")):
                raise ValueError("Packaged literal reader tool differs from its original proof")
        selected, report = rewrite_readers(selected, directory.with_name(directory.name + '-' + name),
            tool_authority=(prepared_tool or tool)['path'], metadata_helper=metadata_helper,
            transform=transform, report_name='READER_TRANSPORT_PROOF.json',
            contract=PASS_NAME, proof_key='original_reader_predicate',
            compose_distinct_readers=True)
        if report is not None:
            receipt = pin(report)
            applied.append(receipt)
            dependencies.extend((authority, tool, source, receipt))
    if not applied:
        return None
    review = directory.with_suffix('.json')
    save(review, dict(pass_name=PASS_NAME, stages=applied, implementation_dependencies=dependencies,
                      original_arithmetic_and_memory_owners_preserved=True))
    return selected, review
