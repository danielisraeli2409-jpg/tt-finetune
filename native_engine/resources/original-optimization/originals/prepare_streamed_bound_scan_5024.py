"""Exact bound-predicate host checks and owned current-owner component CLI."""
import random
from pathlib import Path
from streamed_bound_scan_5018 import StreamedBoundKV,program
from guarded_KV_prefix_builder_4800 import build
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'


def main():
    old=[i for i in range(1024)if i%16==0 and (i//256)%2==0]
    new=[(r//16)*512+(r%16)*16 for r in range(32)];assert old==new
    rng=random.Random(5024000);cases=0
    for mode in range(200):
        words=[rng.getrandbits(32)for _ in range(1024)]
        if mode<150:words=[rng.choice((0,0x80000000,0x3f800000,0xbf800000,0x47800000,0xc7800000))for _ in words]
        if mode%7==0:words[rng.randrange(1024)]=0x47800001
        for column in (False,True):
            for nonnegative in (False,True):
                wanted=all((bits&0x7fffffff)<=0x47800000 and not(nonnegative and i in old and bits&0x80000000)
                           for i,bits in enumerate(words)if not column or i in old)
                indices=new if column else range(1024)
                invalid=any((words[i]&0x7fffffff)>0x47800000 for i in indices)
                invalid|=nonnegative and any(words[i]&0x80000000 for i in new)
                assert wanted==(not invalid);cases+=1
    g=QueryChunkGeometry(1,32,4096,128,query_tokens=128,score_scale=128**-.5);plan=StreamedBoundKV(g,'dkdv');p,proof=program(plan)
    import inspect
    assert 'def probe'in inspect.getsource(build(plan)._ttl_program)
    source=(R/'column_KV_control_4988.py').read_text().replace('column_KV_allocator_4989.py','streamed_bound_allocator_5020.py')
    marker="    v['source_files'].update({str(p):base.sha(p)for p in files})";assert source.count(marker)==1
    source=source.replace(marker,"    files.extend([R/'streamed_bound_scan_5018.py',R/'prepare_streamed_bound_scan_5024.py',R/'streamed_bound_control_5019.py',R/'streamed_bound_allocator_5020.py',M/'STREAMED_BOUND_HOST_5024.json'])\n"+marker)
    source=source.replace('from column_packet_KV_4986 import ColumnPacketKV,program',
                          'from column_packet_KV_4986 import ColumnPacketKV\n    from streamed_bound_scan_5018 import StreamedBoundKV,program')
    source=source.replace("candidate=ColumnPacketKV(g,'dkdv')","candidate=StreamedBoundKV(g,'dkdv')")
    source=source.replace("baseline=build(GuardedCausalKVPrefix(g,'dkdv')),prefix=build(CollapsedCausalKVPrefix(g,'dkdv')),candidate=build(candidate)",
                          "baseline=build(ColumnPacketKV(g,'dkdv')),candidate=build(candidate)")
    source=source.replace("            prefix_checks={key:compare(a,z)for key,a,z in zip(('dk','dv'),observed['baseline'],observed['prefix'],strict=True)}\n            assert all(x['bit_exact']for x in prefix_checks.values()),prefix_checks\n",'')
    source=source.replace('prefix_control_comparison=prefix_checks,','')
    source=source.replace("('baseline','prefix','candidate','candidate','prefix','baseline')","('baseline','candidate','candidate','baseline')")
    source=source.replace("dict(small,mode='negative_inverse'),","dict(small,mode='negative_inverse'),dict(small,mode='positive_boundary'),dict(small,mode='negative_boundary'),dict(small,mode='unused_stats_padding'),")
    marker="            if spec['mode']=='range_reject':host[0][0,0]=65537."
    assert source.count(marker)==1
    source=source.replace(marker,marker+"\n            if spec['mode']=='positive_boundary':host[0][0,0]=65536.\n            if spec['mode']=='negative_boundary':host[0][0,0]=-65536.")
    marker='            args=args4+(mx,iv,c)';assert source.count(marker)==1
    source=source.replace(marker,"            if spec['mode']=='unused_stats_padding':\n                altered=[]\n                for item in (mx,iv,c):\n                    bad=item.cpu().contiguous();bad[:,1:]=float('nan');altered.append(retire(bad.to(device))[0])\n                mx,iv,c=altered\n"+marker)
    source=source.replace('COLUMN_PACKET_KV_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN','STREAMED_BOUND_SCAN_KV_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN')
    control=R/'streamed_bound_control_5019.py';compile(source,str(control),'exec')
    with control.open('x')as f:f.write(source)
    source=(R/'column_KV_allocator_4989.py').read_text().replace('column_KV_control_4988','streamed_bound_control_5019')
    with(R/'streamed_bound_allocator_5020.py').open('x')as f:f.write(source)
    save(M/'STREAMED_BOUND_HOST_5024.json',dict(status='EXACT_CONSUMED_WORD_INTEGER_PREDICATE_HOST_PASS;DEVICE_REQUIRED',cases=cases,
        statistic_consumed_word_indices=new,proof=proof,CB_bytes_per_core=sum(c['total_size']for c in p['cb_configs']),
        sources={str(R/n):sha(R/n)for n in ('streamed_bound_scan_5018.py','prepare_streamed_bound_scan_5024.py','streamed_bound_control_5019.py','streamed_bound_allocator_5020.py')}))
    print('STREAMED_BOUND_HOST_READY',cases)


if __name__=='__main__':main()
