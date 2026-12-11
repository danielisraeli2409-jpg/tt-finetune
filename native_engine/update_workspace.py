"""Connect the original write-before-read AdamW scratch interface."""

from .original_optimizer_loader import original_module
import json
import os
from pathlib import Path
import subprocess
import sys

from .structural import pin, read


CONTRACT_PATH = Path(__file__).parent/'resources/normalization/original-update-workspace-contract.json'
PROOF_KEY = 'original_update_workspace_proof'


def _checked(item):
    if pin(item['path'])['sha256'] != item['sha256']:
        raise ValueError('Original optimizer workspace dependency changed')
    return read(item['path'])


def restore_original_update_workspace(program, *, directory, source_root):
    from .launch import sdk_library_directories
    from .preparation_lifetimes import original_static_tile_pressure_scope

    if original_static_tile_pressure_scope(program) is None:
        return program
    contract = read(CONTRACT_PATH)
    matches = [row for row in program['modules']
               if row['image']['sha256'] == contract['raw_module_sha256']]
    if not matches:
        return program
    module, = matches
    binary = module['image']['binary_id']
    blocks = ['first', *(row['block'] for phase in ('startup', 'cycle')
                         for row in program['variant_schedule'][phase])]
    for block in blocks:
        calls = [op for op in program['blocks'][block] if op.get('binary_id') == binary
                 and op['kind'] == 'submit']
        if len(calls) != 1:
            return program

    tools = {name: dict(item, path=str(source_root/item['path']))
             for name, item in contract['sources'].items()}
    if any(pin(item['path']) != item for item in tools.values()):
        raise ValueError('Original optimizer workspace linker or proof changed')
    directory.mkdir()
    base = directory/'INPUT_PROGRAM.json'
    base.write_text(json.dumps(dict(program, exploratory_candidate=True), indent=2)+'\n')
    binding = directory/'INPUT_RUN.json'
    binding.write_text(json.dumps(dict(program=pin(base)))+'\n')
    out = directory/'linked'
    environment = dict(os.environ, PJRT_DEVICE='CPU', TORCH_DEVICE_BACKEND_AUTOLOAD='0',
                       USE_TORCH_XLA='0', LD_LIBRARY_PATH=os.pathsep.join(sdk_library_directories()))
    environment.pop('LD_PRELOAD', None)
    with (directory/'original-workspace-link.log').open('x') as stream:
        subprocess.run([sys.executable, '-B', tools['producer']['path'], '--run', str(binding),
                        '--binary-id', str(binary), '--output', str(out)],
                       check=True, env=environment, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
    linked = read(out/'PROGRAM.json')
    if 'exploratory_candidate' not in program:
        del linked['exploratory_candidate']
    review = out/'WORKSPACE_REVIEW.json'
    linked[PROOF_KEY] = pin(review)
    original_update_workspace_lineage(linked)
    return linked


def original_update_workspace_lineage(program):
    """Verify the exact historical port rewrite and its live scratch owners."""
    item = program.get(PROOF_KEY)
    if item is None:
        return {}, []

    from prepare_audited_caller_workspace_891 import expected
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    semantics = original_module('prepare_packed_window_candidate_663').semantics

    review = _checked(item)
    contract = read(CONTRACT_PATH)
    for name, source in contract['sources'].items():
        dependency = review[name]
        if pin(dependency['path'])['sha256'] != dependency['sha256'] or dependency['sha256'] != source['sha256']:
            raise ValueError('Original optimizer workspace authority changed')
    parent = _checked(review['parent_run'])
    expected_program = _checked(review['program'])
    original = review['original_module']
    if (pin(original['image']['path'])['sha256'] != original['image']['sha256']
            or original['image']['sha256'] != contract['raw_module_sha256']):
        raise ValueError('Optimizer workspace has a different raw numerical image')
    original_metadata = _checked(original['metadata'])
    mode_modules = review['variants']
    current_modules = {row['image']['binary_id']:row for row in program['modules']}
    verified = {}
    for mode, digest in contract['modified_image_sha256'].items():
        variant = mode_modules[mode]
        image = variant['image']
        binary = image['binary_id']
        if (current_modules.get(binary) != variant or image['sha256'] != digest
                or pin(image['path'])['sha256'] != digest
                or signed_json(semantics(_checked(variant['metadata']))) !=
                signed_json(semantics(expected(original_metadata, review['certificate'], mode)))):
            raise ValueError('Original optimizer workspace binary or signed contract changed')
        verified[binary] = original

    expected_policy = expected_program['caller_owned_update_workspace']
    policy = program['caller_owned_update_workspace']
    scratch = set(policy['cells'])
    if (policy != expected_policy or len(scratch) != 3
            or not scratch <= set(program['completion_keep_cells']['first'])):
        raise ValueError('Optimizer scratch ownership across iterations changed')
    for block, ops in program['blocks'].items():
        def scratch_calls(operations):
            return [op for op in operations if (op.get('binary_id') in verified
                    or scratch.intersection(op['inputs']) or scratch.intersection(op['outputs']))]

        if scratch_calls(ops) != scratch_calls(expected_program['blocks'][block]):
            raise ValueError('An optimizer scratch port lost its original producer or consumer')
    if not review['negative_lifetime_control'] or not review['negative_memory_control']:
        raise ValueError('Original optimizer workspace safety controls are absent')
    sources = [review[name] for name in contract['sources']]
    dependencies = [item, pin(CONTRACT_PATH), review['parent_run'], parent['program'], review['program'],
                    original['image'], original['metadata'], *sources]
    return verified, dependencies
