"""Source-prove uniform constant-mask compaction, preserving public ABI."""
import copy
import hashlib
import json
import subprocess
from pathlib import Path

from modular_phase_resource_geometry_001 import device_bytes
from pure_region_memory_schedule_5225 import refs
from qualify_reporting_followup import save, sha

R = Path(__file__).resolve().parent
M = R / 'modular-compiled-training-20261028-001'
read = lambda p: json.loads(Path(p).read_text())
pin = lambda p: dict(path=str(p), sha256=sha(p))


def prove(doc):
    root = doc['programs'][0]
    candidates = []
    for load_index, op in enumerate(root['operations']):
        if op['type_type'] != 'LoadCachedOp' or op['type']['inputs']:
            continue
        load = op['type']
        if len(load['outputs']) != 1:
            continue
        mask = load['outputs'][0]
        shape = mask['desc']['shape']
        if len(shape) < 2 or shape[-1] <= 1:
            continue
        private = doc['programs'][load['program_idx']]
        if private['inputs'] or len(private['outputs']) != 1:
            continue
        kinds = [o['type_type'] for o in private['operations']]
        if kinds != ['GetDeviceOp', 'FullOp', 'PadOp', 'DeallocateOp']:
            continue
        full, pad, free = [o['type'] for o in private['operations'][1:]]
        assert full['fill_value_type'] == 'FP' and full['fill_value']['value'] == 1.
        assert pad['value'] == 0. and not free['force']
        assert full['out']['global_id'] == pad['in']['global_id'] == free['in']['global_id']
        assert pad['out'] == private['outputs'][0]
        assert full['shape'] == full['out']['desc']['shape']
        assert pad['out']['desc'] == mask['desc']
        assert len(pad['padding']) == 2 * len(shape) and pad['padding'][-2:] == [0, 0]
        assert full['shape'][-1] == shape[-1]
        assert mask['desc']['local_shape'] == shape
        assert full['out']['desc']['local_shape'] == full['shape']
        assert full['dtype'] == 'BFloat16' and full['layout'] == 'Tile'
        changed, consumers = [load_index], []
        for i, operation in enumerate(root['operations']):
            if i == load_index:
                continue
            occurrences = [r for r in refs(operation['type']) if r['global_id'] == mask['global_id']]
            if not occurrences:
                continue
            if operation['type_type'] == 'DeallocateOp':
                assert not operation['type']['force']
            else:
                assert operation['type_type'] == 'EltwiseTernaryWhereOp'
                assert operation['type']['first']['global_id'] == mask['global_id']
                assert len(occurrences) == 1
                assert operation['type']['out']['desc']['shape'] == shape
                consumers.append(i)
            changed.append(i)
        assert consumers
        compact = copy.deepcopy(mask)
        compact['desc']['shape'][-1] = compact['desc']['local_shape'][-1] = 1
        candidates.append(dict(load_index=load_index, private_index=load['program_idx'],
            mask_global_id=mask['global_id'], old_cache_hash=load['program_hash'],
            old_shape=shape, compact_shape=compact['desc']['shape'],
            uniform_axis=len(shape) - 1,
            original_tiled_mask_bytes=device_bytes(mask), compact_tiled_mask_bytes=device_bytes(compact),
            descriptor_storage_saved_bytes=device_bytes(mask) - device_bytes(compact),
            changed_main_operations=sorted(changed), where_consumers=consumers,
            original_one_fill_and_zero_pad_no_width_padding_prove_uniform_columns=True,
            no_loss_reduction_matmul_normalization_optimizer_RNG_or_public_port_changes=True,
            no_claim_of_physical_peak_or_runtime_broadcast_accuracy=True))
    assert len(candidates) == 1, ('REQUIRE_ONE_SOURCE_PROVED_UNIFORM_MASK', candidates)
    return candidates[0]


def expected_metadata(doc, proof, new_hash):
    result = copy.deepcopy(doc)
    root = result['programs'][0]
    for i in proof['changed_main_operations']:
        op = root['operations'][i]
        for ref in refs(op['type']):
            if ref['global_id'] == proof['mask_global_id']:
                ref['desc']['shape'][-1] = ref['desc']['local_shape'][-1] = 1
        if i == proof['load_index']:
            op['type']['program_hash'] = new_hash
    private = result['programs'][proof['private_index']]
    for ref in refs(private):
        assert ref['desc']['shape'][-1] == proof['old_shape'][-1]
        ref['desc']['shape'][-1] = ref['desc']['local_shape'][-1] = 1
    for op in private['operations']:
        if op['type_type'] == 'FullOp':
            op['type']['shape'][-1] = 1
    for i, (a, b) in enumerate(zip(doc['programs'], result['programs'], strict=True)):
        if i not in (0, proof['private_index']):
            assert a == b
    for i, (a, b) in enumerate(zip(doc['programs'][0]['operations'], root['operations'], strict=True)):
        if i not in proof['changed_main_operations']:
            assert a == b
    assert root['inputs'] == doc['programs'][0]['inputs']
    assert root['outputs'] == doc['programs'][0]['outputs']
    return result


def main():
    out = M / 'compact-uniform-mask-v2-5231'
    build = read(out / 'BUILD.json')
    assert build['exit_code'] == 0
    tool = out / 'compact-uniform-mask-linker'
    assert sha(tool) == build['tool_sha256']
    assert sha(R / 'compact_uniform_mask_linker_5230.cpp') == build['source_sha256']
    rows = []
    for card in (0, 1):
        parent = M / f'score-exponential-lifetime-training-5203/{card}/RESULT.json'
        prepared = read(parent)
        assert pin(prepared['program']['path']) == prepared['program']
        program = read(prepared['program']['path'])
        module, = [m for m in program['modules'] if m['image']['binary_id'] == 173]
        doc = read(module['metadata']['path'])
        proof = prove(doc)
        proof['new_cache_hash'] = hashlib.sha256(json.dumps(dict(
            parent_image=module['image'], proof=proof, policy='UNIFORM_CACHED_MASK_LAST_AXIS_COMPACTION_V1'),
            sort_keys=True).encode()).hexdigest()
        folder = out / str(card)
        folder.mkdir(exist_ok=False)
        patch = {k: proof[k] for k in ('load_index', 'private_index', 'mask_global_id', 'new_cache_hash')}
        save(folder / 'PATCH.json', patch)
        image = folder / 'compact-mask-head.ttnn'
        cmd = [str(tool), module['image']['path'], str(image), str(folder / 'PATCH.json')]
        linked = subprocess.run(cmd, capture_output=True, text=True)
        with (folder / 'link.log').open('x') as f:
            f.write(linked.stdout + linked.stderr)
        assert linked.returncode == 0, linked.stderr
        link = json.loads(linked.stdout)
        assert link['changed_main_operations'] == proof['changed_main_operations']
        assert image.read_bytes()[link['original_payload_offset']:] == Path(module['image']['path']).read_bytes()
        metadata = folder / 'compact-mask-head.metadata.json'
        save(metadata, expected_metadata(doc, proof, proof['new_cache_hash']))
        result = dict(status='UNIFORM_CACHED_MASK_SOURCE_PROOF_AND_LITERAL_IMAGE_OVERLAY_PASS;DEVICE_UNQUALIFIED',
            model=prepared['model'], geometry=prepared['geometry'], parent=pin(parent), original=module,
            candidate=dict(image=dict(pin(image), binary_id=173), metadata=pin(metadata)),
            proof=proof, link=link, linker=pin(tool), build=pin(out / 'BUILD.json'),
            sources={str(p): sha(p) for p in (Path(__file__), R / 'compact_uniform_mask_linker_5230.cpp')},
            final_numerical_physical_or_performance_acceptance=False)
        save(folder / 'RESULT.json', result)
        rows.append(result)
        print('UNIFORM_MASK_CANDIDATE_READY', card, proof['descriptor_storage_saved_bytes'], flush=True)
    save(out / 'RESULT.json', dict(cases=rows, producer=pin(Path(__file__)), device_acceptance=False))


if __name__ == '__main__':
    main()
