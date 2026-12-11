"""Partition an existing RMSNorm tail without changing its reduction order.

Each worker repeats the literal ordered correlation reduction for one token
tile, then computes a disjoint interval of independent derivative columns.
This trades extra correlation reads/work for tail parallelism. No NoC exchange,
new CB, altered floating expression, or allocator alias is introduced.
"""
import copy, inspect, re
from pathlib import Path
import prepare_attention_output_tile_workers11124 as lowering

CONTRACT = 'SOURCE_LITERAL_ORDERED_RMSNORM_REDUCTION_WITH_INDEPENDENT_COLUMN_TAIL_PARTITIONS_V1'


def transform(descriptor):
    old = copy.deepcopy(descriptor)
    ks = descriptor['kernels']
    if len(ks) != 3 or descriptor['semaphores']:
        return None
    if [k['config_type'] for k in ks] != ['ReaderKernelConfig','ComputeKernelConfig','WriterKernelConfig']:
        return None
    if any(k['source_type'] != 'SOURCE_CODE' or k['rt_args'] for k in ks):
        return None
    sources = [k['source'] for k in ks]
    if not sources[0].startswith('// Exact resident RMSNorm-backward reader for one 32-token row per core.'):
        return None
    if not sources[1].startswith('// Exact StableHLO RMSNorm input derivative with explicit FP32/BF16 edges.'):
        return None
    if not sources[2].startswith('// Final-only BF16 writer for resident RMSNorm backward.'):
        return None
    if len(descriptor['cbs']) != 21:
        return None
    cores = ks[0]['core_ranges']
    if any(k['core_ranges'] != cores for k in ks):
        return None
    ranges = cores['core_ranges']
    if len(ranges) != 1 or ranges[0]['start_coord'] != dict(x=0,y=0):
        return None
    gx,gy = ranges[0]['end_coord']['x']+1,ranges[0]['end_coord']['y']+1
    if any(cb['core_range'] != cores for cb in descriptor['cbs']):
        return None
    geometry = []
    for s in sources:
        h = re.search(r'constexpr uint32_t hidden_tiles = (\d+);',s)
        t = re.search(r'constexpr uint32_t token_tiles = (\d+);',s)
        if not h or not t:
            return None
        geometry.append((int(h[1]),int(t[1])))
    if len(set(geometry)) != 1:
        return None
    hidden,rows = geometry[0]
    if not rows or hidden < 32:
        return None
    workers = min(8, gx*gy//rows, hidden)
    if workers < 2:
        return None
    node = f'get_absolute_logical_y() * {gx} + get_absolute_logical_x();'
    if any(node not in s for s in sources):
        return None
    old_return = '    if (node >= token_tiles) return;'
    new_return = f'''    constexpr uint32_t row_workers = {workers};
    const uint32_t source_row = node / row_workers;
    const uint32_t row_worker = node % row_workers;
    if (source_row >= token_tiles) return;
    constexpr uint32_t tail_chunk = (hidden_tiles + row_workers - 1) / row_workers;
    const uint32_t tail_begin = row_worker * tail_chunk;
    const uint32_t tail_limit = tail_begin + tail_chunk;
    const uint32_t tail_end = tail_limit < hidden_tiles ? tail_limit : hidden_tiles;'''
    edits = [[] for _ in ks]
    def edit(i,before,after,expected=1):
        assert sources[i].count(before) == expected, (i,before)
        sources[i] = sources[i].replace(before,after)
        edits[i].append(dict(before=before,after=after,count=expected))
    for i in range(3):
        edit(i,old_return,new_return)
    edit(0,'const uint32_t page = node * hidden_tiles + tile;',
         'const uint32_t page = source_row * hidden_tiles + tile;',2)
    loop = 'for (uint32_t tile = 0; tile < hidden_tiles; ++tile)'
    tail = 'for (uint32_t tile = tail_begin; tile < tail_end; ++tile)'
    for i in (0,1):
        assert sources[i].count(loop) == 2
        at = sources[i].rindex(loop)
        before = sources[i]
        sources[i] = before[:at]+tail+before[at+len(loop):]
        edits[i].append(dict(before=loop,after=tail,last_occurrence_only=True))
    edit(2,loop,tail)
    edit(2,'node * output_column_tiles +','source_row * output_column_tiles +')
    for k,s in zip(ks,sources):
        k['source'] = s
    inverse = copy.deepcopy(descriptor)
    for i,k in enumerate(inverse['kernels']):
        for e in reversed(edits[i]):
            assert k['source'].count(e['after']) == e.get('count',1)
            k['source'] = k['source'].replace(e['after'],e['before'])
    assert inverse == old
    chunk = (hidden+workers-1)//workers
    assignments = [(row,tile) for row in range(rows) for w in range(workers)
                   for tile in range(w*chunk,min(hidden,(w+1)*chunk))]
    assert sorted(assignments) == [(row,tile)for row in range(rows)for tile in range(hidden)]
    assert len(set(assignments)) == rows*hidden
    assert descriptor['cbs'] == old['cbs']
    return dict(contract=CONTRACT, hidden_tiles=hidden, token_tiles=rows,
        workers_per_token_tile=workers, active_workers=rows*workers,
        total_grid_cores=gx*gy, correlation_read_and_compute_replication=workers,
        original_ordered_correlation_reduction_unchanged=True,
        every_output_tile_exactly_one_owner=True,
        tail_floating_expressions_rounding_and_precision_literal=True,
        CBs_semaphores_ports_and_per_core_L1_unchanged=True,
        writer_reader_compute_completion_fences_preserved=True,
        extra_HOST_boundaries_or_new_intercore_communication=False,
        per_core_CB_bytes=sum(cb['total_size']for cb in descriptor['cbs']),
        edits=edits, hardware_and_numerical_acceptance='PENDING')


def main():
    body = inspect.getsource(lowering.main)
    for before,after in (
        ('OUTPUT_WORKERS_REVIEW.json','ROW_REPLICA_REVIEW.json'),
        ('output_workers_parent','row_replica_parent'),
        ('output_workers_review','row_replica_review'),
        ('HOST_DISJOINT_ROW_TILE_OWNERSHIP_ONLY;HARDWARE_AND_NUMERICAL_PENDING',
         'HOST_ORDERED_REDUCTION_AND_DISJOINT_TAIL_PROOF;HARDWARE_AND_NUMERICAL_PENDING'),
        ('BACKWARD_OUTPUT_TILE_WORKERS_PREPARED','RMS_BACKWARD_ROW_REPLICAS_PREPARED')):
        assert before in body
        body = body.replace(before,after)
    marker = "    pp=a.output/'PROGRAM.json'"
    assert body.count(marker) == 1
    body = body.replace(marker, '''    # The existing numerical source was modified. Never inherit a false
    # unchanged-payload declaration; only a dedicated candidate runtime may
    # admit this explicitly bounded, separately verified capability.
    target_ports={}
    for change in changes:
        doc=read(change['before']['metadata']['path'])
        by_program={}
        for proof in change['program_proofs']:
            root=doc['programs'][proof['program']]
            op=root['operations'][proof['operation']]['type']
            assert len(op['io_tensors'])==6
            output=op['io_tensors'][5]['global_id']
            ports=[i for i,v in enumerate(root['inputs'])if v['global_id']==output]
            assert len(ports)==1,'PRIVATE_OR_AMBIGUOUS_TARGET_NOT_YET_CERTIFIED'
            by_program.setdefault(str(proof['program']),set()).add(ports[0])
        target_ports[str(change['before']['image']['binary_id'])]={k:sorted(v)for k,v in by_program.items()}
    plan['original_numerical_payloads_modified']=True
    plan['experimental_source_exact_RMS_row_replicas']=dict(
        contract=CONTRACT, target_input_ports=target_ports, actual_target_disjointness_required=True,
        ordered_correlation_and_float_helpers_literal=True,
        disjoint_tail_ownership=True, original_CB_and_completion_protocol=True,
        no_alias_or_early_retirement_credit=True,
        numerical_and_physical_acceptance='PENDING;EXPERIMENTAL_ONLY')
''' + marker)
    namespace = dict(vars(lowering), __file__=str(Path(__file__).resolve()),
                     transform=transform, CONTRACT=CONTRACT)
    exec(compile(body,str(Path(__file__).resolve()),'exec'),namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
