"""Conservative fixed-word, full-tile, read-only HOST conversion reuse census.

Unknown operations remain MAY_WRITE. This is a plan/proof, not permission to
share arbitrary inputs or to elide a numerical copy/pack boundary.
"""
import argparse, collections, copy, hashlib, json
from pathlib import Path
from decoder_retention_effects_4068 import summarize, instantiate, qualified_contracts
from literal_aligned_CPU_values11771 import aligned_literal_key
from source_variant_schedule10911 import schedule

read = lambda p: json.loads(Path(p).read_text())
def pin(p):
    p = Path(p).resolve()
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def census(program):
    docs = {m['image']['binary_id']: read(m['metadata']['path']) for m in program['modules']}
    known = qualified_contracts()
    # Reuse existing source-and-descriptor-bound complete-writer contracts.
    # Unknown Generic kernels still conservatively write every IO port.
    from pure_tiled_writer_contract10630 import activate
    activate()
    from full_word_value_contracts_5964 import contract
    from decoder_retention_effects_4068 import generic_key
    for doc in docs.values():
        for root in doc['programs']:
            for op in root['operations']:
                writer = contract(op)
                if writer:
                    key = generic_key(op)
                    roles = {k: writer[k] for k in ('reads', 'writes', 'unused_ports')}
                    assert key not in known or known[key] == roles
                    known[key] = roles
    effects = {(bid, i): summarize(root, known) for bid, doc in docs.items()
               for i, root in enumerate(doc['programs']) if not root.get('private', False)}
    layouts = {x['label']: docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']
               for x in program['layouts']}
    origins, host_values, mutated, conversions = {}, {}, set(), {}
    for epoch, (block, bindings) in enumerate(schedule(program, 3)):
        previous, previous_host = dict(origins), dict(host_values)
        for binding in bindings:
            dst = binding['destination']
            if binding['kind'] == 'cell':
                origins[dst] = set(previous[binding['source']])
                if binding['source'] in previous_host:
                    host_values[dst] = previous_host[binding['source']]
                else:
                    host_values.pop(dst, None)
            else:
                origins[dst] = set()
                host_values.pop(dst, None)
        for index, event in enumerate(program['blocks'][block]):
            kind = event['kind']
            outputs = event['outputs']
            if kind.startswith('create_'):
                literal = aligned_literal_key(program, event)
                key = digest(literal) if literal and event['data_type_enum'] == 2 else None
                for out in outputs:
                    origins[out] = {key} if key else set()
                    if key:
                        host_values[out] = (key, event['bytes'])
                    else:
                        host_values.pop(out, None)
            elif kind == 'toLayout':
                assert len(event['inputs']) == len(outputs) == 1
                src, dst = event['inputs'][0], outputs[0]
                origins[dst] = set(origins[src])
                host_values.pop(dst, None)
                if src in host_values and block != 'initialization':
                    source_key, size = host_values[src]
                    desc = layouts[event['layout']]
                    memory = desc['layout']['memory_desc']
                    if size >= 64 << 20 and memory.get('storage_type') == 'Device' and memory.get('data_type') == 'BFloat16' and memory.get('tile_shape') == dict(x=32, y=32):
                        group = digest([source_key, desc, event['retain_option']])
                        row = dict(block=block, event=index, source_cell=src, output_cell=dst,
                                   literal_words_key=source_key, group=group, original_logical_bytes=size,
                                   descriptor=desc, retain_option=event['retain_option'])
                        identity = (block, index)
                        assert identity not in conversions or conversions[identity] == row
                        conversions[identity] = row
            elif kind == 'to_host':
                for dst in outputs:
                    origins[dst] = set()
                    host_values.pop(dst, None)
            else:
                assert kind == 'submit', kind
                args = [origins[cell] for cell in event['inputs']]
                effect = effects[event['binary_id'], event['program']]
                mutated.update(instantiate(effect['writes'], args, (epoch, block, index)))
                values = [instantiate(x, args, (epoch, block, index)) for x in effect['results']]
                # Nonliteral generated origins do not need to be retained in
                # this fixed-constant-only proof. Literal keys are strings.
                assert len(values) == len(outputs)
                for dst, value in zip(outputs, values, strict=True):
                    origins[dst] = {x for x in value if isinstance(x, str)}
                    host_values.pop(dst, None)
    groups = collections.defaultdict(list)
    for row in conversions.values():
        groups[row['group']].append(row)
    accepted, rejected = [], []
    for group, rows in groups.items():
        if len(rows) < 2 or len({r['block'] for r in rows}) < 2:
            continue
        literal, = {r['literal_words_key'] for r in rows}
        record = dict(group=group, literal_words_key=literal, conversions=rows,
                      duplicate_logical_bytes=(len(rows)-1)*rows[0]['original_logical_bytes'])
        (rejected if literal in mutated else accepted).append(record)
    return dict(all_readonly_conversions=[r for r in conversions.values() if r["literal_words_key"] not in mutated], accepted=accepted, rejected_due_to_original_future_writes=rejected,
                same_initializer_words_shape_dtype_stride_and_full_tile_geometry=True,
                source_entry_and_three_evolving_variant_cycles_checked=True,
                unknown_Generic_and_unknown_operations_remain_MAY_WRITE=True,
                no_new_device_execution_or_general_alias_permission=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    binding = read(args.binding)
    assert pin(binding['program']['path']) == binding['program']
    result = census(read(binding['program']['path']))
    result.update(parent=pin(args.binding), original_program=binding['program'], producer=pin(__file__),
                  status='HOST_READONLY_CONSTANT_STAGING_CENSUS;NO_HARDWARE_ACCEPTANCE')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print('ACCEPTED_READONLY_GROUPS', len(result['accepted']), 'DUPLICATE_LOGICAL_BYTES',
          sum(x['duplicate_logical_bytes'] for x in result['accepted']),
          'MUTATING_GROUPS_REJECTED', len(result['rejected_due_to_original_future_writes']), flush=True)

if __name__ == '__main__':
    main()
