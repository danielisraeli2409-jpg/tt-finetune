"""Prove read-before-write independence of differing destination tags.

This is a region-local proof only. Intervening writes, physical ownership,
retention budget and actual peak remain separate gates. No graph is rewritten.
"""
import copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from modular_shared_value_analysis_002 import tensor_ids,stable
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
PURE={'SliceOp','ToLayoutOp','ConcatOp','ReshapeOp','PermuteOp','RotaryEmbeddingOp',
    'ScaledDotProductAttentionOp','ConcatenateHeadsOp'}

def prove(root,cut,contracts,same_ports,*,propagate_optional_alias=True):
    inputs={r['global_id']:i for i,r in enumerate(root['inputs'])}
    known={gid for gid,port in inputs.items()if port in same_ports};writes=set();reads=set()
    for i,op in enumerate(root['operations'][:cut]):
        p=op['type'];kind=op['type_type'];out=tensor_ids(p.get('out',[]))+tensor_ids(p.get('outputs',[]))
        if kind in ('DeallocateOp','GetDeviceOp'):continue
        if kind=='EmptyOp':
            for gid in out:known.discard(gid)
            continue
        if kind=='GenericOp':
            c=contracts[i];assert c['write_only_full_physical_tile_output']
            incoming=[p['io_tensors'][at]['global_id']for at in c['reads']]
            outgoing=[p['io_tensors'][at]['global_id']for at in c['writes']]
        elif kind in ('MatmulOp','LinearOp'):
            incoming=[p[k]['global_id']for k in ('a','b','bias')if isinstance(p.get(k),dict)]
            outgoing=list(out)
            if p.get('optional_output_tensor')is not None:
                aliases=tensor_ids(p['optional_output_tensor']);assert len(aliases)==1
                if propagate_optional_alias:outgoing+=aliases
        else:
            assert kind in PURE,('UNQUALIFIED_PREFIX_OPERATION',kind)
            incoming=[g for g in tensor_ids(p)if g not in out];outgoing=out
        assert set(incoming)<=known,('READS_UNPROVEN_DESTINATION_OR_CHANGED_PARAMETER',i,kind,sorted(set(incoming)-known))
        reads.update(incoming)
        for gid in outgoing:
            assert inputs.get(gid)not in same_ports,('SHARED_PARAMETER_OR_INPUT_MUTATED_BY_PREFIX',i,gid)
            known.add(gid);writes.add(gid)
    return dict(known=sorted(known),reads=sorted(reads),writes=sorted(writes),
        differing_initial_destination_contents_never_read=True,shared_root_parameter_contents_never_written=True,
        optional_output_tensor_updates_its_existing_alias=True)

def main():
    census_path=M/'DECODER_PREFIX_RETENTION_CENSUS_4060.json';contracts_path=M/'DECODER_PREFIX_WRITE_CONTRACTS_4063.json'
    census=read(census_path);checked=read(contracts_path);rows=[]
    for row,owners in zip(census['cases'],checked['cases'],strict=True):
        assert owners['all_prefix_Generic_contracts_known']
        root=read(row['producer']['metadata']['path'])['programs'][0]
        by_index={v['operation']:v for v in owners['verified_Generic_writers']}
        results=[]
        for block in row['caller_generations']:
            for pair in block['pairs']:
                proved=prove(root,row['first_distinct_producer_operation'],by_index,set(pair['same_root_cell_ports']))
                results.append(dict(block=block['block'],producer_event=pair['producer_event'],consumer_event=pair['consumer_event'],
                    same_root_cell_ports=pair['same_root_cell_ports'],value_independence=proved))
        same=set(row['caller_generations'][0]['pairs'][0]['same_root_cell_ports']);negative_alias=False;negative_parameter=False
        try:prove(root,row['first_distinct_producer_operation'],by_index,same,propagate_optional_alias=False)
        except AssertionError:negative_alias=True
        # The hidden input is a known semantic input, not a fresh destination.
        read_ids=set(results[0]['value_independence']['reads'])
        missing=next(port for port in sorted(same)if root['inputs'][port]['global_id']in read_ids)
        try:prove(root,row['first_distinct_producer_operation'],by_index,same-{missing})
        except AssertionError:negative_parameter=True
        assert negative_alias and negative_parameter
        rows.append(dict(checkpoint=row['model'],run=row['run'],pairs=results,
            missing_optional_alias_rejected=negative_alias,changed_input_generation_rejected=negative_parameter,
            source_contract='LITERAL_PAIRED_OPERATION_STREAM_AND_QUALIFIED_FULL_WRITER_DMAS',
            global_intervening_mutation_and_physical_lifetime_proof='PENDING',retention_accepted=False))
    save(M/'DECODER_PREFIX_VALUE_PROOF_4065.json',dict(status='PREFIX_DESTINATION_TAG_INDEPENDENCE_AND_OPTIONAL_ALIAS_DATAFLOW_PROVED;GLOBAL_RETENTION_GATES_PENDING',
        census=pin(census_path),contracts=pin(contracts_path),cases=rows,producer=pin(Path(__file__)),
        no_execution_rewrite_no_allocator_readonly_or_alias_permission=True))
    for row in rows:print(row['checkpoint'],len(row['pairs']),'MATCHED_PREFIX_REGIONS;GLOBAL_RETENTION_NOT_ACCEPTED')
if __name__=='__main__':main()
