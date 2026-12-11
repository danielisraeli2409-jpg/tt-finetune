"""Apply the existing exact-value proof to arbitrary captured module pairs.

This is HOST planning only. It grants no execution, physical alias permission,
reference acceptance, or numerical change. Existing proof rules are preserved.
"""
import argparse
import copy
import inspect
import json
from pathlib import Path

import check_backward_concat_4726 as existing
import decoder_retention_effects_4068 as existing_effects
from backward_shared_concat_4725 import plan, graph, refs, swiglu_contract, ordinary_dma_roles
from decoder_retention_effects_4068 import qualified_contracts, generic_key, summarize
from decoder_prefix_write_contracts_4063 import contract as existing_writer_contract
from modular_phase_resource_geometry_001 import device_bytes
from qualify_reporting_followup import save, sha

R = Path(__file__).resolve().parent
pin = lambda p: dict(path=str(p), sha256=sha(p))
read = lambda p: json.loads(Path(p).read_text())

# Input-bearing cached initializer programs are opaque calls, not constants.
# Keep possible aliases AND writes; this adds conservatism, never reuse credit.
effect_source = inspect.getsource(existing_effects.summarize)
old_effect = "assert not p['inputs'];value={('constant',p['program_hash'],gid)}"
assert effect_source.count(old_effect) == 1
effect_source = effect_source.replace(old_effect, """if p['inputs']:
                    value=parents|fresh;writes.update(parents)
                    opaque.append(dict(operation=i,kind='OPAQUE_INPUT_BEARING_CACHED_CALL'))
                else:value={('constant',p['program_hash'],gid)}""")
effect_namespace = dict(vars(existing_effects))
exec(compile(effect_source, str(Path(__file__).resolve()), 'exec'), effect_namespace)
summarize = effect_namespace['summarize']

# Generalize only the module lookup. The preserved effect/generation walk,
# conservative opaque owners, entry/steady phi handling and negative stay exact.
source = inspect.getsource(existing.guard)
old = 'producer_root=docs[179]'
assert source.count(old) == 1
namespace = dict(vars(existing), summarize=summarize)
exec(compile(source.replace(old, "producer_root=docs[proposal['producer_binary_id']]"),
             str(Path(__file__).resolve()), 'exec'), namespace)
guard = namespace['guard']


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--producer', type=int, required=True)
    cli.add_argument('--consumer', type=int, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    assert not args.output.exists()
    run = read(args.run)
    assert pin(run['program']['path']) == run['program']
    program = read(run['program']['path'])
    modules = {m['image']['binary_id']: m for m in program['modules']}
    docs = {bid: read(mod['metadata']['path']) for bid, mod in modules.items()}
    known = qualified_contracts()
    additional_roles = []
    for bid, doc in docs.items():
        for program_index, root in enumerate(doc['programs']):
            for operation_index, op in enumerate(root['operations']):
                if op['type_type'] != 'GenericOp' or generic_key(op) in known:
                    continue
                try:
                    proof = existing_writer_contract(op)
                except (AssertionError, KeyError, AttributeError, TypeError, ValueError, IndexError):
                    continue
                key = generic_key(op)
                known[key] = {name: proof[name] for name in ('reads', 'writes', 'unused_ports')}
                additional_roles.append(dict(binary_id=bid, program=program_index,
                    operation=operation_index, source_bound_DMA_contract=proof))
    namespace['qualified_contracts'] = lambda: dict(known)
    producer, consumer = [docs[i]['programs'][0] for i in (args.producer, args.consumer)]
    grouped = {block: existing.pairs(events, args.producer, args.consumer)
               for block, events in program['blocks'].items()
               if any(e.get('binary_id') == args.producer for e in events)}
    first = grouped['first'][0]
    pa, cb = [program['blocks']['first'][first[k]] for k in ('producer_event', 'consumer_event')]
    reuse = plan(producer, consumer, pa['inputs'], cb['inputs'])
    assert reuse['elided_numeric_operations'].get('MatmulOp', 0) > 0
    pattern = existing.alias_pattern(pa['inputs'], cb['inputs'])
    for block, pairs in grouped.items():
        for pair in pairs:
            a, b = [program['blocks'][block][pair[k]] for k in ('producer_event', 'consumer_event')]
            assert existing.alias_pattern(a['inputs'], b['inputs']) == pattern
    ga = graph(producer, pa['inputs'], 'producer')
    protected = existing.source_roots(ga, reuse['producer_exports'])
    for repeated in reuse['repeated_Generic_ops'].values():
        destination = repeated['prior']['output_cell']
        protected.update(g for g, cell in ga['root_cells'].items() if cell == destination)
    proposal = dict(model=run['model'], run=pin(args.run), program=run['program'],
        producer_binary_id=args.producer, consumer_binary_id=args.consumer,
        producer=modules[args.producer], consumer=modules[args.consumer], reuse=reuse,
        pairs_by_block=grouped, protected_producer_input_global_ids=sorted(protected),
    source_generation_pattern=pattern,
        retained_typed_upper_bytes=sum(device_bytes({'desc': s['descriptor']}) for s in reuse['seams']))
    positive = guard(program, proposal, docs)
    negative = guard(program, proposal, docs, inject_conflict=True)
    if not positive['all_intervening_writes_disjoint']:
        path = args.output.with_name(args.output.name + '-GENERATION_DECLINE.json')
        save(path, dict(status='HOST_PROOF_DECLINED;NO_HARDWARE_EXECUTION_PERMISSION',
            producer=pin(Path(__file__)), proposal=proposal, generation_guard=positive,
            additional_source_bound_DMA_roles=additional_roles))
        raise AssertionError(positive['violations'][:3])
    assert negative['injected'] and negative['violations']
    lookup = {r['global_id']: r for r in refs(consumer)}
    expected = copy.deepcopy(consumer)
    before_inputs = len(consumer['inputs'])
    expected['inputs'] += [lookup[g] for g in reuse['consumer_imports']]
    removed = set(reuse['consumer_drop_ops'])
    expected['operations'] = [o for i, o in enumerate(consumer['operations']) if i not in removed]
    for op in expected['operations']:
        if op['type_type'] == 'GenericOp':
            roles = swiglu_contract(op) or ordinary_dma_roles(op)
            if roles:
                known[generic_key(op)] = dict(reads=roles['reads'], writes=roles['writes'], unused_ports=[])
    effects = summarize(expected, known)
    conflicts = [w for w in effects['writes'] if w[0] == 'arg' and w[1] >= before_inputs]
    assert not conflicts, conflicts
    first_matmul = next(i for i in reuse['consumer_drop_ops'] if consumer['operations'][i]['type_type'] == 'MatmulOp')
    changed = copy.deepcopy(consumer)
    changed['operations'][first_matmul]['type']['compute_config']['math_fidelity'] = 'HiFi2'
    assert first_matmul not in plan(producer, changed, pa['inputs'], cb['inputs'])['consumer_drop_ops']
    gb = graph(consumer, cb['inputs'], 'consumer')
    operation = consumer['operations'][first_matmul]['type']
    roots = existing.source_roots(gb, [operation[k]['global_id'] for k in ('a', 'b')])
    root, = sorted(roots)[:1]
    position = next(i for i, value in enumerate(consumer['inputs']) if value['global_id'] == root)
    changed_inputs = cb['inputs'][:]
    changed_inputs[position] = max(pa['inputs'] + cb['inputs']) + 1000000
    assert first_matmul not in plan(producer, consumer, pa['inputs'], changed_inputs)['consumer_drop_ops']
    args.output.mkdir()
    save(args.output / 'EXPECTED_CONSUMER.json', expected)
    report = dict(status='CURRENT_CAPTURED_MODEL_SHARED_VALUE_AND_GENERATION_HOST_PROOF_PASS;DEVICE_UNTESTED',
        proposal=proposal, generation_guard=positive, intervening_mutation_negative=negative,
        imported_values_not_written_by_remaining_consumer=True,
        precision_change_and_input_generation_negatives_rejected=True,
        expected_consumer=pin(args.output / 'EXPECTED_CONSUMER.json'),
        additional_source_bound_DMA_roles=additional_roles,
        source_files=[pin(R / name) for name in ('inspect_shared_backward_model_5829.py',
            'backward_shared_values_4710.py', 'backward_shared_concat_4725.py',
            'check_backward_concat_4726.py', 'decoder_retention_effects_4068.py',
            'decoder_prefix_write_contracts_4063.py')],
        no_numerical_kernel_reference_runtime_or_hardware_change=True,
        actual_physical_fit_and_performance='UNKNOWN_UNTIL_MEASURED')
    save(args.output / 'HOST_PROOF.json', report)
    print('SHARED_BACKWARD_HOST_PASS', run['model'], dict(reuse['elided_numeric_operations']),
          'seams', len(reuse['seams']), 'typed_per_pair_bytes', proposal['retained_typed_upper_bytes'],
          'intervening_pairs', len(positive['pairs']), flush=True)


if __name__ == '__main__':
    main()
