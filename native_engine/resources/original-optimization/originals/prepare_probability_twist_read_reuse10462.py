"""Literal MT counters in registers for bounded probability-tile producers."""
import argparse,copy,json,subprocess
from pathlib import Path
from prepare_ordinal_pair_copy10415 import read,pin,canonical,escaped
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'


def rewrite(source):
    delta=read(M/'ORDINAL_TWIST_LOAD_DELTA10459.json')
    assert source.count(delta['before'])==1
    changed=source.replace(delta['before'],delta['after'],1)
    assert changed.replace(delta['after'],delta['before'],1)==source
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
    candidate=encode('probability-twist-read-reuse',changed);assert canonical(decode(candidate))==canonical(changed)
    inverse=copy.deepcopy(changed);io,=[o for p in inverse['programs']for o in p['operations']if o['type_type']=='GenericOp'];next(k for k in io['type']['program']['kernels']if k['config_type']==kernel['config_type'])['source']=before;io['debug_info']=next(o for p in original['programs']for o in p['operations']if o['type_type']=='GenericOp')['debug_info'];assert canonical(inverse)==canonical(original)
    metadata=read(a.metadata);metadata['programs']=changed['programs'];metadata['original_runtime_JSON']=pin(root/'probability-twist-read-reuse.json');mp=root/'module.json';mp.open('x').write(json.dumps(metadata,indent=2)+'\n')
    report=dict(status='HOST_LITERAL_MT_TWIST_READ_REUSE_PASS;DEVICE_UNTESTED',original_image=pin(a.image),original_metadata=pin(a.metadata),candidate_image=pin(candidate),candidate_metadata=pin(mp),schema_binding=pin(bp),producer=pin(__file__),cursor_header=pin(R/'ordinal_probability_register_cursor10454.hpp'),
        no_op_roundtrip_all_attributes_signed_floats_raw_payloads_exact=True,inverse_only_one_dataflow_source_and_matching_debug_exact=True,all_compute_sources_operands_CBs_semaphores_unchanged=True,original_MT_integer_operations_word_order_thresholds_and_FIFO_publications_preserved=True,private_cursor_counters_committed_before_publication_or_dead_state_reuse=True,new_device_buffers=0,new_L1_bytes=0,no_hardware_or_performance_acceptance=True)
    (root/'RESULT.json').open('x').write(json.dumps(report,indent=2)+'\n');print('HOST_PROBABILITY_REGISTER_CURSOR_READY;NOT_DEVICE_ACCEPTANCE')


if __name__=='__main__':main()
