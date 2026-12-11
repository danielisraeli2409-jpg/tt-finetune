"""Compose the original distributed-KV, query-packet and column-dQ linkers."""

import argparse
from inspect import getsource
from pathlib import Path
from textwrap import dedent

from native_engine.attention_statistics_rematerialization import checked
from native_engine.optimization import pin, read, save
from native_engine.original_optimizer_loader import original_module, original_namespace
from native_engine.probe import WORKER_TOPOLOGY


_ORIGINAL_WORKER_TOPOLOGY_SHA256 = '562e74c02eca153164da10d3bd39411cf6b60305da088647ff49de6816b1b79f'


def _matching_worker_topology(parent):
    workers = parent.get(WORKER_TOPOLOGY)
    if workers is None:
        return None
    # Bind the same artifact used by the original helper to emit kX and kY.
    authority = dict(path=str(original_module('peer_L1_explicit_source_3391').MAP),
                     sha256=_ORIGINAL_WORKER_TOPOLOGY_SHA256)
    observed = read(checked(authority))
    if (observed['status'] != 'ACTUAL110_LOGICAL_WORKER_VIRTUAL_NOC_MAP_PASS'
            or len(observed['workers']) != 110):
        raise ValueError('Original distributed KV worker coordinate authority is invalid')
    return authority if workers == observed['workers'] else None


def _bound_program(binding):
    return read(checked(read(binding)['program']))


def _has_component_shapes(run, resources):
    ports = original_module("resident_pair_program_linker_3177").ports

    internal = read(resources/'internal-KV-compiled-regions-3410/RESULT.json')['cases']
    for role, field, module_key, outs in (
        ('statistics_correction', 'whole_query_statistics_review', 'full_module', 4),
        ('dq', 'whole_query_DQ_review', 'resident_DQ', 1),
    ):
        module = read(checked(run[field]))[module_key]
        metadata = read(checked(module['metadata']))
        abi = ports(metadata, 8, outs)
        shape = abi['logical_descriptors'][0]['shape']

        def matches(row):
            geometry = row['geometry']
            return [geometry[key] for key in ('batch_size', 'heads', 'tokens', 'dimension')] == shape

        if sum(row['role'] == role and matches(row) for row in internal) != 1:
            return False
        if role == 'dq':
            for folder in ('query-packet-DQ-regions-4515', 'column-DQ-regions-4906'):
                if sum(matches(row) for row in read(resources/folder/'RESULT.json')['cases']) != 1:
                    return False
    return True


def _public_abi(module, ordinal):
    program = read(checked(module['metadata']))['programs'][ordinal]
    ids = {}

    def descriptor(port):
        return port['desc'], ids.setdefault(port['global_id'], len(ids))

    return tuple(map(descriptor, program['inputs'])), tuple(map(descriptor, program['outputs']))


def restore(pipeline, parent, binding):
    """Select the original module variants using the emitted Source contracts."""
    run = read(binding)
    resources = pipeline.source_root/'modular-compiled-training-20261028-001'
    if not _has_component_shapes(run, resources):
        return None
    topology = _matching_worker_topology(parent)
    if topology is None:
        return None
    output = pipeline.directory/'original-resident-backward-transport'
    output.mkdir()
    wrapper = Path(__file__).resolve()
    distributed = output/'distributed-kv'
    pipeline.command(wrapper, 'distributed', '--source-root', pipeline.source_root,
                     '--parent', binding, '--output', distributed)
    if (distributed/'DECLINED.json').is_file():
        return None
    source = distributed/'RUN.json'
    packet_input = output/'PACKET_REQUEST.json'
    save(packet_input, dict(program=read(source)['program'], source_run=pin(source)))
    packet = output/'query-packet'
    pipeline.command('prepare_raw_token_query_packet_DQ_4525.py', '--parent', packet_input, '--output', packet)
    column = output/'column-dq'
    pipeline.command(wrapper, 'column', '--source-root', pipeline.source_root,
                     '--parent', packet/'RESULT.json', '--output', column)
    run = column/'RUN.json'
    linked = _bound_program(run)

    # The original layout lookup table is ordinal-based. Validate the actual
    # public ABI and alias pattern against every affected submit and layout.
    before = {module['image']['binary_id']: module for module in parent['modules']}
    after = {module['image']['binary_id']: module for module in linked['modules']}
    if before.keys() != after.keys() or parent['blocks'] != linked['blocks']:
        return None
    changed = {binary for binary in before if before[binary] != after[binary]}
    if len(changed) != 2:
        raise ValueError('Original backward transport did not replace its two selected modules')
    submits = {(op['binary_id'], op['program']) for block in parent['blocks'].values()
               for op in block if op['kind'] == 'submit' and op['binary_id'] in changed}
    layouts = {(row['binary_id'], row['program']) for row in parent['layouts'] if row['binary_id'] in changed}
    if any(_public_abi(before[binary], ordinal) != _public_abi(after[binary], ordinal)
           for binary, ordinal in submits | layouts):
        return None
    for field in ('layouts', 'variant_schedule', 'owner_completion_retirement', 'completion_keep_cells',
                  WORKER_TOPOLOGY):
        if parent[field] != linked[field]:
            raise ValueError(f'Original backward transport changed {field}')
    if parent['experimental_owned_forward']['phase_plan'] != linked['experimental_owned_forward']['phase_plan']:
        raise ValueError('Original backward transport changed the phase boundaries')
    report = output/'REVIEW.json'
    save(report, dict(distributed=pin(distributed/'DISTRIBUTED_KV_REVIEW.json'),
        query_packet=pin(packet/'QUERY_PACKET_DQ_REVIEW.json'), column_dq=pin(column/'COLUMN_DQ_REVIEW.json'),
        original_worker_topology=topology,
        program=read(run)['program'], checked_public_programs=sorted(submits | layouts),
        original_event_layout_and_ownership_tables_exact=True, hardware_numerical_acceptance=False))
    return linked, run, report


class DeclinedCopyCone(Exception):
    pass


def _distributed(args):
    original = args.source_root/'prepare_distributed_KV_training_3411.py'
    main = original_namespace(original)['main']
    scope = main.__globals__
    link = dedent(getsource(scope['link']))
    check = "assert len(changes)==216,'Expected both existing owners across all real decoder generations'"
    if link.count(check) != 1:
        raise ValueError('Original distributed-KV site checker changed')
    # The original fixture had 216 sites. Require exactly all selected submit
    # sites in the current graph while keeping the original typed cone checks.
    expected = '[(block,index) for block,seq in parent["blocks"].items() for index,event in enumerate(seq) '
    expected += 'if event["kind"]=="submit" and event["binary_id"] in replacements]'
    verified = 'assert changes and [(row["block"],row["event"]) for row in changes]==' + expected
    combined = link.replace(check, verified)
    namespace = dict(scope)
    exec(compile(combined, str(original), 'exec'), namespace)

    def apply(parent, replacements):
        try:
            return namespace['link'](parent, replacements)
        except (AssertionError, KeyError) as error:
            raise DeclinedCopyCone(str(error)) from error

    import sys
    sys.argv = [str(original), '--parent', str(args.parent), '--output', str(args.output)]
    scope['link'] = apply
    try:
        main()
    except DeclinedCopyCone as error:
        args.output.mkdir()
        save(args.output/'DECLINED.json', dict(original=pin(original), input=pin(args.parent),
             reason=str(error), original_port_or_lifetime_proof_not_available=True))


def _column(args):
    original = args.source_root/'prepare_column_DQ_training_4907.py'
    packet = read(args.parent)
    checked(packet['program'])
    review = read(checked(packet['query_packet_DQ_review']))
    identifier = review['candidate']['image']['binary_id']
    export = args.source_root/'modular-compiled-training-20261028-001/column-DQ-regions-4906/RESULT.json'
    regions = read(export)
    if regions['status'] != 'EXACT_COMPONENT_COLUMN_DQ_EXPORTED;FULL_MODEL_PENDING':
        raise ValueError('Original Column DQ component status changed')

    text = original.read_text()
    begin = "        original=read(prepared['program']['path']);p=copy.deepcopy(original);bid=2**62+35"
    end = "        out=M/f'{tag}-column-DQ-plan-{4908+n}'"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError('Original Column DQ linker interface changed')
    # Reuse the original transformations, component checks, inverse graph
    # check and lifetime simulations. Bind only the current module label.
    statements = dedent(text[text.index(begin):text.index(end)]).replace('bid=2**62+35', 'bid=bound_identifier')
    scope = original_namespace(original)
    scope.update(prepared=packet, bound_identifier=identifier, export=regions)
    if read(packet['program']['path'])['variant_schedule']['startup']:
        # The original column fixture had no startup variants. Simulate the
        # actual first, startup, cyclic and final bindings with the existing
        # variant-aware retirement proof used by the preceding attention links.
        from native_engine.original_streamed_owner_lifetimes import simulate

        scope['simulate'] = simulate
    exec(compile(statements, str(original), 'exec'), scope)
    args.output.mkdir()
    program = args.output/'PROGRAM.json'
    save(program, scope['p'])
    report = args.output/'COLUMN_DQ_REVIEW.json'
    save(report, dict(original_linker=pin(original), parent=pin(args.parent), export=pin(export),
        old_module=scope['old'], new_module=scope['candidate'], program=pin(program),
        graph_changes=scope['changes'], lifetime_simulations=scope['simulations'],
        full_training_physical_and_numerical_acceptance=False))
    save(args.output/'RUN.json', dict(packet, program=pin(program), column_dq_review=pin(report)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('distributed', 'column'))
    for argument in ('source-root', 'parent', 'output'):
        parser.add_argument('--'+argument, type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'distributed':
        _distributed(args)
    else:
        _column(args)


if __name__ == '__main__':
    main()
