"""Literal MT counters in registers for bounded probability-tile producers."""
import argparse,copy,json,subprocess
from pathlib import Path
from prepare_ordinal_pair_copy10415 import read,pin,canonical,escaped
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'


def rewrite(source):
    marker='template<class Accessor>\nstatic inline void prepare_ordinal_probability('
    assert source.count(marker)==1 and source.count('prepare_ordinal_probability(')==2
    changed=source.replace(marker,(R/'ordinal_probability_register_cursor10454.hpp').read_text()+'\n'+marker,1)
    edits=[
        ('        noc.async_read_barrier();ordinal_skip(page,key_tile*32u);',
         '        noc.async_read_barrier();'),
        ('    output.reserve_back(1);\n    volatile tt_l1_ptr uint32_t* words=',
         '    OrdinalProbabilityCursor cursor(page,training);\n'
         '    if(training)cursor.skip(key_tile*32u);\n    output.reserve_back(1);\n    volatile tt_l1_ptr uint32_t* words='),
        ('((ordinal_word(page)&0xffffffu)>=keep_threshold?gain_bits:0u)',
         '((cursor.word()&0xffffffu)>=keep_threshold?gain_bits:0u)'),
        ('if(training && r+1u<32u)ordinal_skip(page,tokens-32u);',
         'if(training && r+1u<32u)cursor.skip(tokens-32u);')]
    for old,new in edits:
        assert changed.count(old)==1,old;changed=changed.replace(old,new,1)
    # Commit before any dead-state reuse or publication, retaining terminal bytes.
    anchor='    // The writer-only MT page is dead' if '    // The writer-only MT page is dead' in changed else '    output.push_back(1);'
    assert changed.count(anchor)==1
    changed=changed.replace(anchor,'    if(training)cursor.commit();\n'+anchor,1)
    inverse=changed.replace('    if(training)cursor.commit();\n','',1)
    for old,new in reversed(edits):inverse=inverse.replace(new,old,1)
    inverse=inverse.replace((R/'ordinal_probability_register_cursor10454.hpp').read_text()+'\n'+marker,marker,1)
    assert inverse==source
    return changed


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--image',type=Path,required=True);ap.add_argument('--metadata',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    root=a.output.resolve();root.mkdir();bp=M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json';binding=read(bp)
    for k in ('flatc','raw_BFBS','runtime'):assert pin(binding[k]['path'])==binding[k]
    flatc,schema=binding['flatc']['path'],binding['raw_BFBS']['path']
    def decode(binary):
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(root),schema,'--',str(binary)],check=True)
        return read(root/(binary.stem+'.json'))
    def encode(name,doc):
        p=root/(name+'.json');p.open('x').write(json.dumps(doc,indent=2)+'\n');subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(root),schema,str(p)],check=True);return root/(name+'.ttnn')
    original=decode(a.image);assert canonical(decode(encode('unchanged-roundtrip',original)))==canonical(original)
    changed=copy.deepcopy(original);op,=[o for p in changed['programs']for o in p['operations']if o['type_type']=='GenericOp']
    kernels=op['type']['program']['kernels'];selected=[k for k in kernels if k['source'].count('prepare_ordinal_probability(')==2];assert len(selected)==1
    kernel=selected[0];assert kernel['config_type']in ('ReaderKernelConfig','WriterKernelConfig')
    before=kernel['source'];after=rewrite(before);kernel['source']=after
    assert op['debug_info'].count(escaped(before))==1;op['debug_info']=op['debug_info'].replace(escaped(before),escaped(after),1)
    candidate=encode('probability-register-cursor',changed);assert canonical(decode(candidate))==canonical(changed)
    inverse=copy.deepcopy(changed);io,=[o for p in inverse['programs']for o in p['operations']if o['type_type']=='GenericOp'];next(k for k in io['type']['program']['kernels']if k['config_type']==kernel['config_type'])['source']=before;io['debug_info']=next(o for p in original['programs']for o in p['operations']if o['type_type']=='GenericOp')['debug_info'];assert canonical(inverse)==canonical(original)
    metadata=read(a.metadata);metadata['programs']=changed['programs'];metadata['original_runtime_JSON']=pin(root/'probability-register-cursor.json');mp=root/'module.json';mp.open('x').write(json.dumps(metadata,indent=2)+'\n')
    report=dict(status='HOST_LITERAL_PROBABILITY_REGISTER_CURSOR_PASS;DEVICE_UNTESTED',original_image=pin(a.image),original_metadata=pin(a.metadata),candidate_image=pin(candidate),candidate_metadata=pin(mp),schema_binding=pin(bp),producer=pin(__file__),cursor_header=pin(R/'ordinal_probability_register_cursor10454.hpp'),
        no_op_roundtrip_all_attributes_signed_floats_raw_payloads_exact=True,inverse_only_one_dataflow_source_and_matching_debug_exact=True,all_compute_sources_operands_CBs_semaphores_unchanged=True,original_MT_integer_operations_word_order_thresholds_and_FIFO_publications_preserved=True,private_cursor_counters_committed_before_publication_or_dead_state_reuse=True,new_device_buffers=0,new_L1_bytes=0,no_hardware_or_performance_acceptance=True)
    (root/'RESULT.json').open('x').write(json.dumps(report,indent=2)+'\n');print('HOST_PROBABILITY_REGISTER_CURSOR_READY;NOT_DEVICE_ACCEPTANCE')


if __name__=='__main__':main()
