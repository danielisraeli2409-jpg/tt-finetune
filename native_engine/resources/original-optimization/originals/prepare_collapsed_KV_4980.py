"""Host proof and reuse of the owned current-KV component controller."""
from pathlib import Path
from collapsed_causal_KV_prefix_4978 import CollapsedCausalKVPrefix, program
from guarded_causal_KV_prefix_4799 import GuardedCausalKVPrefix
from guarded_KV_prefix_builder_4800 import build
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
from qualify_reporting_followup import save, sha

R = Path(__file__).resolve().parent
M = R / 'modular-compiled-training-20261028-001'


def function(s, marker):
    a = s.index(marker)
    return s[a:block_end(s, s.index('{', a))]


def main():
    cases = []
    for b, h, s, d, qt in ((2,3,96,64,32), (1,4,160,64,32),
                           (1,4,256,64,128), (1,4,384,128,128),
                           (1,16,4096,128,128), (1,32,4096,128,128)):
        g = QueryChunkGeometry(b,h,s,d,query_tokens=qt,score_scale=d**-.5)
        plan = CollapsedCausalKVPrefix(g,'dkdv')
        old = GuardedCausalKVPrefix(g,'dkdv').program()
        p, proof = program(plan)
        assert {k:v for k,v in p.items() if k!='kernels'} == {k:v for k,v in old.items() if k!='kernels'}
        assert p['kernels'][0] == old['kernels'][0] and p['kernels'][2] == old['kernels'][2]
        assert p['kernels'][1]['kernel_config'] == old['kernels'][1]['kernel_config']
        for marker in ('void resident_kv_initial_state()', 'void resident_kv_update()',
                       'void resident_kv_publish()', 'void guarded_kv_zero_prefix_partials()'):
            assert function(p['kernels'][1]['cpp_source'],marker) == function(old['kernels'][1]['cpp_source'],marker)
        st, nt, epochs = s//32, qt//32, s//qt
        skipped = 0
        for keyblock in range((st+1)//2):
            key = keyblock*2
            leading = key//nt
            assert 0 <= leading < epochs
            assert [e for e in range(epochs) if (e+1)*nt<=key] == list(range(leading))
            # The original state after n zero transitions is +0 in bank parity
            # n. Remaining transitions use absolute original epoch indices.
            assert (leading&1) == sum(1 for e in range(epochs) if (e+1)*nt<=key)%2
            assert list(range(leading,epochs)) == [e for e in range(epochs) if (e+1)*nt>key]
            skipped += leading
        assert sum(c['total_size'] for c in p['cb_configs'])+131072 <= 1395968
        cases.append(dict(geometry=vars(g),skipped_zero_transitions_per_head=skipped,
                          original_transitions_per_head=((st+1)//2)*epochs,
                          CB_bytes_per_core=sum(c['total_size'] for c in p['cb_configs']),proof=proof))
    controller = (R/'guarded_KV_prefix_control_4802.py').read_text()
    controller = controller.replace('guarded_KV_prefix_allocator_4803.py','collapsed_KV_allocator_4982.py')
    marker="    v['source_files'].update({str(p):base.sha(p)for p in files})"
    assert controller.count(marker)==1
    controller=controller.replace(marker,"    files.extend([R/'collapsed_causal_KV_prefix_4978.py',R/'prepare_collapsed_KV_4980.py',R/'collapsed_KV_control_4981.py',R/'collapsed_KV_allocator_4982.py',M/'COLLAPSED_CAUSAL_KV_HOST_4980.json'])\n"+marker)
    a=controller.index('    small=dict(');z=controller.index('    v.update(cases=cases',a)
    controller=controller[:a]+'''    small=dict(B=1,H=4,S=256,D=64,QT=128)
    specs=([dict(small,mode='finite'),dict(B=2,H=3,S=96,D=64,QT=32,mode='finite'),
            dict(B=1,H=4,S=160,D=64,QT=32,mode='finite'),
            dict(B=1,H=4,S=384,D=128,QT=128,mode='finite'),
            dict(small,mode='zero_dy'),dict(small,mode='range_reject'),dict(small,mode='nonfinite_metadata'),
            dict(small,mode='negative_inverse'),
            dict(B=1,H=16,S=4096,D=128,QT=128,mode='finite')]
           if card==0 else[dict(B=1,H=32,S=4096,D=128,QT=128,mode='finite')])
    cases=[dict(spec,generation=gen)for spec in specs for gen in range(2)]
'''+controller[z:]
    controller=controller.replace('ORIGINAL_EVERY_EPOCH_SCALE_PACK_ADD_RETAINED','ONLY_POSITIVE_ZERO_PREFIX_TRANSITIONS_ELIDED;ACTIVE_EPOCH_ORDER_LITERAL')
    controller=controller.replace('UNCHANGED_CURRENT_TWO_KEY_QUERY_PACKET_KV_ON_IDENTICAL_DEVICE_INPUTS','UNCHANGED_CURRENT_GUARDED_CAUSAL_KV_ON_IDENTICAL_DEVICE_INPUTS')
    marker='    from guarded_causal_KV_prefix_4799 import GuardedCausalKVPrefix,program'
    assert controller.count(marker)==1
    controller=controller.replace(marker,'    from guarded_causal_KV_prefix_4799 import GuardedCausalKVPrefix\n    from collapsed_causal_KV_prefix_4978 import CollapsedCausalKVPrefix,program')
    controller=controller.replace("candidate=GuardedCausalKVPrefix(g,'dkdv')","candidate=CollapsedCausalKVPrefix(g,'dkdv')")
    controller=controller.replace("baseline=build_query_chunk(TwoKeyQueryPacketKV(g,'dkdv'))","baseline=build(GuardedCausalKVPrefix(g,'dkdv'))")
    controller=controller.replace('manual_seed(4788000+index*71)','manual_seed(4981000+index*71)')
    marker='            args=args4+(mx,iv,c)'
    assert controller.count(marker)==1
    controller=controller.replace(marker,"            if spec['mode']=='negative_inverse':\n                bad=iv.cpu().contiguous();bad[:,0].neg_();iv,=retire(bad.to(device))\n"+marker)
    controller=controller.replace("('range_reject','nonfinite_metadata')","('range_reject','nonfinite_metadata','negative_inverse')")
    controller=controller.replace('GUARDED_CAUSAL_KV_PREFIX_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN','COLLAPSED_CAUSAL_KV_PREFIX_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN')
    control=R/'collapsed_KV_control_4981.py';compile(controller,str(control),'exec')
    with control.open('x')as f:f.write(controller)
    allocator=(R/'guarded_KV_prefix_allocator_4803.py').read_text().replace('guarded_KV_prefix_control_4802','collapsed_KV_control_4981')
    with (R/'collapsed_KV_allocator_4982.py').open('x')as f:f.write(allocator)
    import inspect
    op=build(plan);diag=build(plan,True)
    assert op.programs==diag.programs and 'def probe' in inspect.getsource(op._ttl_program)
    save(M/'COLLAPSED_CAUSAL_KV_HOST_4980.json',dict(status='HOST_KV_PREFIX_PARITY_AND_FULL_CAPACITY_CURSOR_PROOF_PASS;DEVICE_WORD_TEST_REQUIRED',
        cases=cases,source_cases=6,additional_CB_or_DRAM_bytes=0,
        sources={str(R/n):sha(R/n) for n in ('collapsed_causal_KV_prefix_4978.py','prepare_collapsed_KV_4980.py','collapsed_KV_control_4981.py','collapsed_KV_allocator_4982.py')},
        not_new_numerical_or_performance_acceptance=True))
    print('COLLAPSED_KV_HOST_READY',len(cases))


if __name__=='__main__':main()
