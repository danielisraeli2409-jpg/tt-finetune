"""Use an existing pointwise broadcast instead of two replicated mask planes."""
import copy
import ctypes
import json
import os
import subprocess
from pathlib import Path

from modular_phase_resource_geometry_001 import device_bytes
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from pure_region_memory_schedule_5225 import refs
from qualify_reporting_followup import save, sha

R = Path(__file__).resolve().parent
M = R / 'modular-compiled-training-20261028-001'
read = lambda p: json.loads(Path(p).read_text())
pin = lambda p: dict(path=str(p), sha256=sha(p))


def prove(doc):
    root = doc['programs'][0]
    candidates = []
    for index, operation in enumerate(root['operations']):
        if operation['type_type'] != 'RepeatOp':
            continue
        repeat = operation['type']
        before, after = repeat['in'], repeat['out']
        shape, target = before['desc']['shape'], after['desc']['shape']
        if len(shape) < 2 or shape[-1] != 1 or target[-1] <= 1:
            continue
        width = target[-1]
        assert target[:-1] == shape[:-1]
        assert repeat['repeat_dims'] == [1] * (len(shape) - 1) + [width]
        assert before['desc']['local_shape'] == shape and after['desc']['local_shape'] == target
        assert before['desc']['layout']['memory_desc']['data_type'] == after['desc']['layout']['memory_desc']['data_type'] == 'BFloat16'
        gid = after['global_id']
        converts = [(i, o['type']) for i, o in enumerate(root['operations'])
                    if o['type_type'] == 'ToLayoutOp' and o['type']['in']['global_id'] == gid]
        if len(converts) != 1:
            continue
        convert_index, convert = converts[0]
        tiled_id = convert['out']['global_id']
        assert convert['out']['desc']['shape'] == target
        assert convert['out']['desc']['layout']['memory_desc']['data_type'] == 'BFloat16'
        ids = {gid, tiled_id}
        changes, binary = [], []
        for i, op in enumerate(root['operations']):
            touched = [r for r in refs(op['type']) if r['global_id'] in ids]
            if not touched:
                continue
            if i == index:
                assert op['type_type'] == 'RepeatOp'
            elif i == convert_index:
                assert op['type_type'] == 'ToLayoutOp'
            elif op['type_type'] == 'DeallocateOp':
                assert not op['type']['force']
            else:
                assert op['type_type'] == 'EltwiseBinaryOp' and op['type']['type'] == 'Multiply'
                assert op['type']['out']['global_id'] not in ids
                assert len(touched) == 1 and touched[0]['global_id'] == tiled_id
                assert op['type']['out']['desc']['shape'] == target
                binary.append(i)
            assert all(r['desc']['shape'] == r['desc']['local_shape'] == target for r in touched)
            changes.append(i)
        assert len(binary) == 1
        compact_outputs = []
        for ref in (after, convert['out']):
            small = copy.deepcopy(ref)
            small['desc']['shape'][-1] = small['desc']['local_shape'][-1] = 1
            compact_outputs.append(dict(global_id=ref['global_id'], original_descriptor_bytes=device_bytes(ref),
                compact_descriptor_bytes=device_bytes(small)))
        candidates.append(dict(repeat_index=index, convert_index=convert_index,
            binary_consumer=binary[0], tensor_ids=sorted(ids), changed_operations=changes,
            old_width=width, original_shape=target, compact_shape=shape,
            original_repeat_is_only_singleton_width_replication=True,
            every_consumer_is_the_same_BF16_pointwise_multiply_or_layout_or_nonforced_free=True,
            all_reductions_normalization_head_matmuls_and_public_ports_UNCHANGED=True,
            original_operators_retained_with_identity_repeat_and_column_operand=True,
            descriptor_planes=compact_outputs, actual_peak_and_implicit_broadcast_behavior='DEVICE_VALIDATION_REQUIRED'))
    assert len(candidates) == 1, ('REQUIRE_ONE_PROVED_SINGLETON_REPEAT_FRONTIER', candidates)
    return candidates[0]


def main():
    out = M / 'singleton-repeat-broadcast-5243'
    build = read(out / 'BUILD.json')
    assert build['exit_code'] == 0
    tool = out / 'singleton-repeat-broadcast-linker'
    assert sha(tool) == build['tool_sha256']
    helper = read(M / 'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')['helper']
    assert pin(helper['path']) == helper
    lib = ctypes.CDLL(helper['path'], mode=os.RTLD_NOW | os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes = [ctypes.c_char_p]
    lib.tt_modular_program_metadata.restype = ctypes.c_int
    lib.tt_modular_program_metadata_report.restype = ctypes.c_char_p
    results = []
    for card in (0, 1):
        parent = M / f'compact-uniform-mask-v2-5231/{card}/RESULT.json'
        previous = read(parent)
        doc = read(M / f'compact-uniform-mask-v2-5231/{card}/ACTUAL_METADATA.json')
        proof = prove(doc)
        folder = out / str(card)
        folder.mkdir(exist_ok=False)
        patch = {k: proof[k] for k in ('tensor_ids', 'changed_operations', 'old_width')}
        patch.update(extra_inputs=[], extra_outputs=[], drop_ops=[],
                     preserve_output_ports=list(range(len(doc['programs'][0]['outputs']))))
        save(folder / 'PATCH.json', patch)
        image = folder / 'broadcast-column-head.ttnn'
        execution = subprocess.run([str(tool), previous['candidate']['image']['path'], str(image), str(folder / 'PATCH.json')],
                                   capture_output=True, text=True)
        with (folder / 'link.log').open('x') as f:
            f.write(execution.stdout + execution.stderr)
        assert execution.returncode == 0, execution.stderr
        linked = json.loads(execution.stdout)
        assert linked['changed_operations'] == proof['changed_operations']
        assert image.read_bytes()[linked['original_payload_offset']:] == Path(previous['candidate']['image']['path']).read_bytes()
        expected = copy.deepcopy(doc)
        for i in proof['changed_operations']:
            for ref in refs(expected['programs'][0]['operations'][i]['type']):
                if ref['global_id'] in proof['tensor_ids']:
                    ref['desc']['shape'][-1] = ref['desc']['local_shape'][-1] = 1
        expected['programs'][0]['operations'][proof['repeat_index']]['type']['repeat_dims'][-1] = 1
        assert lib.tt_modular_program_metadata(os.fsencode(image)) == 0
        actual = json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual)) == signed_json(semantics(expected)), 'ACTUAL_SINGLETON_BROADCAST_BINARY_DIFFERS_FROM_PROOF'
        meta = folder / 'broadcast-column-head.metadata.json'
        save(meta, actual)
        row = dict(status='SINGLETON_REPEAT_BROADCAST_SOURCE_AND_ACTUAL_BINARY_PROOF_PASS;DEVICE_UNQUALIFIED',
            model=previous['model'], geometry=previous['geometry'], parent=pin(parent),
            original=previous['candidate'], candidate=dict(image=dict(pin(image), binary_id=173), metadata=pin(meta)),
            proof=proof, link=linked, linker=pin(tool), build=pin(out / 'BUILD.json'), inspector=helper,
            sources={str(p): sha(p) for p in (Path(__file__), R / 'singleton_repeat_broadcast_linker_5242.cpp')},
            source_and_public_input_output_contract_unchanged=True,
            final_numerical_memory_or_performance_acceptance=False)
        save(folder / 'RESULT.json', row)
        results.append(row)
        print('SINGLETON_REPEAT_BROADCAST_READY', card, proof['tensor_ids'], proof['changed_operations'], flush=True)
    save(out / 'RESULT.json', dict(cases=results, producer=pin(Path(__file__)), device_acceptance=False))


if __name__ == '__main__':
    main()
