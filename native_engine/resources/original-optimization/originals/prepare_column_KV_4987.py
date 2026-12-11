"""Three-arm current/prefix/column component using the existing guarded CLI."""
from pathlib import Path
from qualify_reporting_followup import save,sha
from column_packet_KV_4986 import ColumnPacketKV,program
from collapsed_causal_KV_prefix_4978 import CollapsedCausalKVPrefix
from guarded_KV_prefix_builder_4800 import build
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'


def main():
    cases=[]
    for b,h,s,d,qt in ((2,3,96,64,32),(1,4,160,64,32),(1,4,384,128,128),(1,16,4096,128,128),(1,32,4096,128,128)):
        g=QueryChunkGeometry(b,h,s,d,query_tokens=qt,score_scale=d**-.5);plan=ColumnPacketKV(g,'dkdv')
        p,proof=program(plan);old=CollapsedCausalKVPrefix(g,'dkdv').program()
        assert p['cb_configs']==old['cb_configs'] and p['semaphores']==old['semaphores']
        for marker in ('void resident_kv_update()', 'void resident_kv_publish()'):
            def fn(s):
                a=s.index(marker);return s[a:block_end(s,s.index('{',a))]
            assert fn(p['kernels'][1]['cpp_source'])==fn(old['kernels'][1]['cpp_source'])
        cases.append(dict(geometry=vars(g),proof=proof))
    source=(R/'collapsed_KV_control_4981.py').read_text()
    source=source.replace('collapsed_KV_allocator_4982.py','column_KV_allocator_4989.py')
    marker="    v['source_files'].update({str(p):base.sha(p)for p in files})"
    assert source.count(marker)==1
    source=source.replace(marker,"    files.extend([R/'column_packet_KV_4986.py',R/'prepare_column_KV_4987.py',R/'column_KV_control_4988.py',R/'column_KV_allocator_4989.py',M/'COLUMN_KV_HOST_4987.json'])\n"+marker)
    source=source.replace('from collapsed_causal_KV_prefix_4978 import CollapsedCausalKVPrefix,program',
                          'from collapsed_causal_KV_prefix_4978 import CollapsedCausalKVPrefix\n    from column_packet_KV_4986 import ColumnPacketKV,program')
    source=source.replace("candidate=CollapsedCausalKVPrefix(g,'dkdv')","candidate=ColumnPacketKV(g,'dkdv')")
    source=source.replace("baseline=build(GuardedCausalKVPrefix(g,'dkdv')),candidate=build(candidate)",
                          "baseline=build(GuardedCausalKVPrefix(g,'dkdv')),prefix=build(CollapsedCausalKVPrefix(g,'dkdv')),candidate=build(candidate)")
    marker="            diag_checks={key:compare(a,z)for key,a,z in zip(('dk','dv'),observed['candidate'],diagnostic_words,strict=True)}"
    source=source.replace(marker,marker+"\n            prefix_checks={key:compare(a,z)for key,a,z in zip(('dk','dv'),observed['baseline'],observed['prefix'],strict=True)}\n            assert all(x['bit_exact']for x in prefix_checks.values()),prefix_checks")
    source=source.replace("for name in ('baseline','candidate','candidate','baseline'):","for name in ('baseline','prefix','candidate','candidate','prefix','baseline'):")
    source=source.replace("DEVICE_global_guard=allowed,DEVICE_local_decisions=decisions,","prefix_control_comparison=prefix_checks,DEVICE_global_guard=allowed,DEVICE_local_decisions=decisions,")
    source=source.replace('COLLAPSED_CAUSAL_KV_PREFIX_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN','COLUMN_PACKET_KV_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN')
    control=R/'column_KV_control_4988.py';compile(source,str(control),'exec')
    with control.open('x')as f:f.write(source)
    source=(R/'collapsed_KV_allocator_4982.py').read_text().replace('collapsed_KV_control_4981','column_KV_control_4988')
    with(R/'column_KV_allocator_4989.py').open('x')as f:f.write(source)
    import inspect
    assert 'def probe'in inspect.getsource(build(plan)._ttl_program)
    save(M/'COLUMN_KV_HOST_4987.json',dict(status='HOST_KV_COLUMN_PACKET_LITERAL_EPOCH_AND_RESOURCE_PASS;DEVICE_WORD_TEST_REQUIRED',cases=cases,
        sources={str(R/n):sha(R/n)for n in ('column_packet_KV_4986.py','prepare_column_KV_4987.py','column_KV_control_4988.py','column_KV_allocator_4989.py')}))
    print('COLUMN_KV_HOST_READY',len(cases))


if __name__=='__main__':main()
