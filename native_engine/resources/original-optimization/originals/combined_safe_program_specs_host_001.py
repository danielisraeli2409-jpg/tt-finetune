"""Pure HOST specification for the actual recorded safe-attention geometry.

No build_query_chunk, compiler, model or device call. Actual emitted IR/ELFs and
allocation callbacks must separately match these complete typed CB layouts.
"""
import argparse
import json
from pathlib import Path
import sys
from qualify_reporting_followup import sha,save,inventory

def guard():
    modules=[n for n in sys.modules if n.startswith(('torch_xla','pjrt_plugin_tt','ttnn','tt_torch'))]
    fds=[]
    for p in Path('/proc/self/fd').iterdir():
        try:target=str(p.resolve(strict=True))
        except FileNotFoundError:continue
        if target.startswith('/dev/tenstorrent/'):fds.append(target)
    maps=[s for s in Path('/proc/self/maps').read_text().splitlines()
        if any(n in s for n in ('libtt_metal.so','libTTMLIRRuntime.so','pjrt_plugin_tt.so'))]
    assert not modules and not fds and not maps
    return dict(TT_modules=modules,device_fds=fds,TT_maps=maps)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    before=guard();r=Path(__file__).resolve().parent;c=r.parent/'tt-finetune-release'
    seal=r/'source492-public-resource-rank-001/SOURCE_492_001.json';s=json.loads(seal.read_text())
    assert inventory(c)==s['inventory']
    m=json.loads((a.stage/'train/training_metrics.json').read_text())
    owners=m['execution']['streamed_compiled_replay']['attention_owners']
    arch=m['architecture']['architecture'];head,dim=arch['attention_heads'],arch['head_dimension']
    seq=owners[0]['sequence_length'];rows={}
    from tt_finetune.kernels.tt_lang_two_axis_query_chunk import (
        QueryChunkGeometry,QueryChunkForwardPlan,QueryChunkBackwardPlan,CONTRACT)
    for outer in owners:
        assert outer['sequence_length']==seq
        for owner in outer['delegate_owners']:
            for chunk in owner['chunks']:
                g=QueryChunkGeometry(1,head,seq,dim,query_tokens=chunk['query_tokens'],
                    query_start=chunk['start'],score_scale=owner['scale'])
                plans=[QueryChunkForwardPlan(g)]+[QueryChunkBackwardPlan(g,phase)
                    for phase in ('row_correction','dq','dkdv')]
                for plan in plans:
                    identity='tt_finetune.experimental.'+CONTRACT+'.'+plan.identity()
                    if identity in rows:continue
                    program=plan.program()
                    rows[identity]=dict(geometry=vars(g),phase=getattr(plan,'phase','forward'),
                        core_range=program['core_range'],CB_configs=program['cb_configs'],CB_bytes=plan.cb_bytes)
    assert len(rows)==4*((seq+127)//128)
    imported={name:dict(path=str(Path(module.__file__).resolve()),sha256=sha(module.__file__))
        for name,module in sys.modules.items() if name.startswith('tt_finetune')
        and getattr(module,'__file__',None) and Path(module.__file__).suffix=='.py'}
    after=guard();assert inventory(c)==s['inventory']
    out=a.stage/'SAFE_TYPED_CB_LAYOUTS_HOST_001.json'
    save(out,dict(source_sha256=s['sha256'],actual_recorded_native_metrics=dict(path=str(a.stage/'train/training_metrics.json'),sha256=sha(a.stage/'train/training_metrics.json')),
        programs=rows,before=before,after=after,imported_source=imported,
        no_program_builders_compilers_models_or_hardware=True,hardware_or_numerical_acceptance=False,
        producer=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__))))
    print('SAFE_TYPED_CB_LAYOUTS_HOST',len(rows),'totals',sorted({v['CB_bytes'] for v in rows.values()}),flush=True)

if __name__=='__main__':main()
