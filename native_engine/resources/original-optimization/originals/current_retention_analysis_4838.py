"""Reconnect existing exact-prefix retention proofs to the current program.

This is a HOST analysis, not a retention implementation or memory-fit claim.
Reuse the historical read-before-write and recurrent-generation analyses,
adding only a literal certificate for the already tested raw head-tile copy.
"""
import copy
import json
from pathlib import Path

from decoder_prefix_retention_census_4060 import census
from decoder_prefix_value_proof_4065 import prove as local_prove
from decoder_prefix_port_plan_4070 import plan_ports
from decoder_retention_effects_4068 import qualified_contracts, generic_key, prove as generation_prove
from head_tile_transport_4674 import program as tile_program, destination_page
from modular_shared_value_analysis_002 import stable
from modular_phase_resource_geometry_001 import device_bytes
from qualify_reporting_followup import save, sha

R = Path(__file__).resolve().parent
M = R/'modular-compiled-training-20261028-001'
read = lambda p: json.loads(Path(p).read_text())
pin = lambda p: dict(path=str(p), sha256=sha(p))


def head_copy_contracts(prepared, roots, known):
    review_pin = prepared['head_tile_transport_review']
    assert pin(review_pin['path']) == review_pin
    review = read(review_pin['path'])
    certified = {}
    for change in review['changes']:
        for replacement in change['replacements']:
            component = replacement['component']
            for key in ('component', 'execution', 'actual_program', 'metadata'):
                assert pin(component[key]['path']) == component[key]
            e = read(component['execution']['path'])
            assert e['observed']['exit_code'] == 0 and e['observed']['safety_event'] is None and e['source_runtime_inputs_unchanged']
            actual = read(component['actual_program']['path'])
            g = actual['geometry']
            emitted, proof = tile_program(g['B'], g['H'], g['S'], g['D'], g['kind'], g['direction'])
            assert actual['program'] == emitted and actual['proof'] == proof
            pages = g['B']*g['H']*(g['S']//32)*(g['D']//32)
            mapped = [destination_page(i, g['B'], g['H'], g['S'], g['D'], g['direction']) for i in range(pages)]
            assert sorted(mapped) == list(range(pages))
            descriptor = component['descriptor']
            assert [x['source'] for x in descriptor['kernels']] == [x['cpp_source'] for x in emitted['kernels']]
            certified[stable(descriptor)] = dict(proof=proof, evidence=component)
    additions = []
    for root in roots:
        for index, op in enumerate(root['operations']):
            if op['type_type'] != 'GenericOp' or stable(op['type']['program']) not in certified:
                continue
            cert = certified[stable(op['type']['program'])]
            io = op['type']['io_tensors']
            assert len(io) == 2 and io[0]['global_id'] != io[1]['global_id']
            assert device_bytes(io[0]) == device_bytes(io[1]) == cert['proof']['total_write_bytes']
            key = generic_key(op)
            roles = dict(reads=[0], writes=[1], unused_ports=[])
            assert key not in known or known[key] == roles
            known[key] = roles
            additions.append(dict(operation=index, generic_signature=key, roles=roles,
                                  complete_raw_physical_tile_bijection=True, evidence=cert['evidence']))
    return additions


def main():
    out = M/'current-retention-analysis-4838'
    assert not out.exists()
    out.mkdir()
    cases = []
    for n, tag in enumerate(('qwen25', 'qwen3')):
        parent = M/f'{tag}-guarded-KV-prefix-plan-{4808+n}/RESULT.json'
        prepared = read(parent)
        program = read(prepared['program']['path'])
        # This wrapper adds discovery metadata only; numerical images, cells,
        # events, layouts and source identities stay pinned to the parent.
        wrapper = copy.deepcopy(prepared)
        wrapper['source'] = program['source']
        run = out/f'{tag}-RUN.json'
        save(run, wrapper)
        row = census(run, 99, 177)
        roots = [read(row[k]['metadata']['path'])['programs'][0] for k in ('producer', 'consumer')]
        known = qualified_contracts()
        additions = head_copy_contracts(prepared, roots, known)
        contracts = {i: dict(known[generic_key(op)], write_only_full_physical_tile_output=True)
                     for i, op in enumerate(roots[0]['operations'][:row['first_distinct_producer_operation']])
                     if op['type_type'] == 'GenericOp' and generic_key(op) in known}
        generic = [i for i, op in enumerate(roots[0]['operations'][:row['first_distinct_producer_operation']]) if op['type_type'] == 'GenericOp']
        assert set(generic) == set(contracts), ('UNKNOWN_PREFIX_GENERIC', sorted(set(generic)-set(contracts)))
        independent = []
        for block in row['caller_generations']:
            for pair in block['pairs']:
                value = local_prove(roots[0], row['first_distinct_producer_operation'], contracts, set(pair['same_root_cell_ports']))
                independent.append(dict(block=block['block'], producer_event=pair['producer_event'], consumer_event=pair['consumer_event'], proof=value))
        generations = generation_prove(row, known)
        assert generations['all_intervening_writes_disjoint'], generations['violations'][:3]
        ports = plan_ports(row, known)
        same = set(row['caller_generations'][0]['pairs'][0]['same_root_cell_ports'])
        needed_roots = [port for port in sorted(same) if roots[0]['inputs'][port]['global_id'] in independent[0]['proof']['reads']]
        assert needed_roots
        negative = False
        try:
            local_prove(roots[0], row['first_distinct_producer_operation'], contracts, same-{needed_roots[0]})
        except AssertionError:
            negative = True
        assert negative, 'CHANGED_INPUT_GENERATION_WAS_NOT_REJECTED'
        case = dict(parent=pin(parent), census=row, minimal_ports=ports, prefix_value_proofs=independent,
                    current_actual_recurrent_generation_proof=generations, literal_head_transport_certificates=additions,
                    changed_input_generation_rejected=True, no_allocator_readonly_alias_or_retirement_permission=True,
                    actual_retention_memory_cost_and_peak_and_time_saved='UNKNOWN;NO_RETAINED_EXECUTION_YET')
        save(out/f'{tag}-ANALYSIS.json', case)
        cases.append(dict(model=prepared['model'], analysis=pin(out/f'{tag}-ANALYSIS.json'),
                          elided_numerical_operations=ports['literal_elided_numerical_operations'],
                          seams=len(ports['seams']), typed_retention_upper_per_layer_bytes=ports['typed_retention_upper_per_layer_bytes'],
                          current_recurrent_generation_checks=len(generations['pairs'])))
        print('CURRENT_RETENTION_HOST_PROOF', tag, cases[-1], flush=True)
    save(out/'RESULT.json', dict(status='CURRENT_LITERAL_RETENTION_VALUE_GENERATION_AND_PORT_PROOFS_PASS;NO_DEVICE_RETENTION_OR_FIT_ACCEPTANCE',
         cases=cases, producer=pin(Path(__file__)), prior_qualified_method=pin(R/'decoder_prefix_value_proof_4065.py'),
         no_hardware_jobs_or_numerical_kernel_or_production_changes=True,
         next='Use current module timing and actual physical resource accounting to decide whether a significant retention candidate is justified;do not fan out retained-layer counts.'))


if __name__ == '__main__':
    main()
