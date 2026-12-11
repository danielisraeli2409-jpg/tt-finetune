"""Replay the historical compact-token-row case from actual pinned inputs."""
import hashlib,json,os,sys,traceback
from pathlib import Path
import torch
from tt_finetune import FastTTModel,TokenRowsConfig,TrainingArguments,DataConfig,SFTTrainer
from native_engine.request import TrainingRequest,RequestContext,prepare_context_data
from tt_finetune.runtime.native_source_capture import _source_frame
from tt_finetune.runtime.native_embedding_rebuild_candidate import CANDIDATE
from tt_finetune.runtime.native_qualified_sdk_repairs import policy_identity,validate

history,out,baseline=map(Path,sys.argv[1:]);out=out.resolve()
from safetensors.torch import load_file
assert 'TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE' not in os.environ
assert 'TT_FINETUNE_PORTABLE_COMPILER_PROBE' not in os.environ
new='c8996a9625f576e571b6a7d3dad541cb66ce2dd2aafdb96617c7f6a250f1ab83'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def pin(item):
    p=Path(item['path']).resolve(strict=True);assert sha(p)==item['sha256'],p;return p

ref=history/'next-installed-saved-row-native5-14407'
assert sha(ref/'COLD_INSTALLED_NATIVE5.json')=='a260f7fcb343415013d0e10a0b8d82da7fc797a5bb10cefa1c78c32238172599'
original=read(ref/'COLD_INSTALLED_NATIVE5.json')
metrics_ref=read(pin(original['metrics']))
# The historical fixture had five evolving updates; refuse mismatched horizon.
steps=metrics_ref.get('optimizer_step')
losses=metrics_ref.get('train_losses')
assert steps==5 and isinstance(losses,list) and len(losses)==5, (steps,list(metrics_ref))
binding=read(ref/'BINDING.json'); req=binding['request']
for p,digest in req['model']['local_checkpoint_files'].items():assert sha(p)==digest,p
adapter=TokenRowsConfig.from_object(req['adapter'])
assert adapter.token_contract_sha256==req['adapter']['token_contract_sha256']
model=FastTTModel.from_pretrained(req['model']['name_or_path'],dtype=req['model']['dtype'],max_seq_length=req['training']['max_seq_length'])
config=DataConfig(**req['data'])
opts=dict(req['training']);opts['max_steps']=steps;opts['auto_smoke']=False;opts['compile_cache_dir']=str(out/'compile-cache')
capture=pin(binding['compilation_capture']['source_result']).parent
old_request=read(capture/'request.json')
batchpath=Path(old_request['batches'])
if not batchpath.is_absolute():batchpath=capture/batchpath
frames=torch.load(batchpath,map_location='cpu',weights_only=True)
assert len(frames)>=steps and all(isinstance(f,dict) for f in frames[:steps])
print('Historical frame keys:',sorted(frames[0]),flush=True)
# Discover actual historical dataset, or reconstruct explicit pretokenized rows
# from the retained frames. Either way, the real data planner must reproduce all
# input fields before hardware execution is allowed.
rows=[]
for f in frames[:steps]:
    record={}
    for k in ('input_ids','labels','attention_mask','position_ids','token_type_ids'):
        if k not in f:continue
        t=f[k];assert isinstance(t,torch.Tensor) and t.ndim in (1,2)
        if t.ndim==2:assert t.shape[0]==1;t=t[0]
        record[k]=t.tolist()
    assert {'input_ids','labels'}<=record.keys();rows.append(record)
candidates=[('saved-frames',rows)]
fixture=history/'next-corrected-token-row-public-native5-14352'
for p in sorted(fixture.glob('*')):
    if not p.is_file() or p.stat().st_size>8*1024**2 or p.suffix not in ('.json','.jsonl'):continue
    try:
        data=read(p) if p.suffix=='.json' else [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        if isinstance(data,list) and data and isinstance(data[0],dict) and 'input_ids'in data[0]:candidates.insert(0,(str(p),data))
    except (ValueError,OSError):continue
chosen=None
for index,(name,dataset) in enumerate(candidates):
    try:
        args=TrainingArguments(output_dir=str(out/f'preflight-{index}'),**opts)
        context=RequestContext(TrainingRequest(model=model,args=args,adapter_config=adapter,data_config=config,train_dataset=dataset))
        plan=prepare_context_data(context,stop_after=steps)
        with plan.batches(epoch=0) as batches:
            for expected in frames[:steps]:
                actual=_source_frame(next(batches),plan,())
                assert actual.keys()==expected.keys(),(actual.keys(),expected.keys())
                assert all(actual[k].dtype==expected[k].dtype and actual[k].shape==expected[k].shape and torch.equal(actual[k],expected[k]) for k in actual)
    except Exception as error:
        print('DATA CANDIDATE DECLINED:',name,type(error).__name__,str(error)[:500],flush=True)
    else:
        chosen=dataset;print('FIVE HISTORICAL INPUT FRAMES: EXACT',name,flush=True);break
assert chosen is not None,'No dataset reproduced all historical input frames; refusing a different training comparison'
policy=policy_identity();assert 'experimental_qualification_candidate' not in policy
selected=[v for v in policy['accepted_authorities'] if v['kind']=='embedding_backward_descriptor']
assert len(selected)==1 and selected[0]['repair_dso_sha256']==new
args=TrainingArguments(output_dir=str(out/'training'),**opts)
trainer=SFTTrainer(model=model,args=args,adapter_config=adapter,data_config=config,train_dataset=chosen)
trainer.train()
metrics=read(out/'training/training_metrics.json');ex=metrics['execution']
assert metrics['status']=='completed' and metrics['optimizer_step']==steps
assert metrics['train_losses']==losses,(metrics['train_losses'],losses)
assert metrics['device_closed'] is True and ex['actual_executor']=='native_device_owned' and ex['fallback'] is None
assert ex['HOST_numerical_submissions_during_device_execution']==0
assert sha(ex['runtime']['path'])==ex['runtime']['sha256']=='3f9b2deb8df50390230a128062b3661043aee69ccb32f3b9660503b8778dffcf'
# Compare the complete physical state to the known matching Direct Native baseline.
for m in (metrics,):
    st=m['physical_state'];p=Path(st['path']);assert sha(p)==st['sha256'];assert p.stat().st_size==49152
assert metrics['physical_state']['sha256']=='2c823d2ad8355c42be699e4d3975994e3b2cce3c9e606a3a39ecdaed3f0bfad6'
print('FIVE LOSSES AND 49152 DIRECT BASELINE STATE BYTES: EXACT',flush=True)
control=read(baseline/'DIRECT_BASELINE_COMPARISON.json')
assert control['physical_state_exact_vs_candidate'] and control['exports_exact_vs_candidate']
assert control['baseline_state_sha256']==control['candidate_state_sha256']==metrics['physical_state']['sha256']
a=load_file(str(baseline/'training/token_rows/token_row_model.safetensors'))
b=load_file(str(out/'training/token_rows/token_row_model.safetensors'))
assert a.keys()==b.keys() and all(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and
    torch.equal(a[k].contiguous().view(torch.uint8),b[k].contiguous().view(torch.uint8)) for k in a)
print('EXPORTED TOKEN ROWS: BIT-EXACT VS DIRECT BASELINE',flush=True)
actual_binding=read(ex['binding'])
assert actual_binding['source_free_preparation'] is True and actual_binding['source_optimizer_updates']==0
identity=actual_binding.get('source_qualified_sdk_repairs')
if identity is None:identity=actual_binding.get('compilation_capture',{}).get('source_qualified_sdk_repairs')
assert identity is not None,'No real qualified-repair binding recorded in training'
value=validate(identity);row=value['repairs']['embedding_backward_descriptor'];from tt_finetune.runtime.native_sdk_descriptor_repair import load
assert load(row)['dso']['sha256']==new
proofs=[]
roots=[Path(ex['binding']).parent,out/'training',out/'compile-cache']
seen=set()
for root in roots:
    for p in root.rglob('SDK_DESCRIPTOR_REPAIR.json'):
        p=p.resolve()
        if p in seen:continue
        seen.add(p)
        try:v=read(p)
        except (OSError,ValueError):continue
        if v.get('actual_dso',{}).get('sha256')==new and v.get('global_symbol_binds_to_exact_repair_DSO') is True and v.get('actual_descriptor_calls',0)>0:
            proofs.append(dict(path=str(p),sha256=sha(p),calls=v['actual_descriptor_calls']))
receipt={'status':'NORMAL_MODE_SCOPED_DIRECT_EXACT','automatic_bounded_policy_used':True,'candidate_dso_sha256':new,'portable_authority':selected[0]['authority_sha256'],'historical_input_frames_exact':steps,'direct_baseline_losses_exact':steps,'physical_bytes_exact':49152,'exports_exact':True,'source_optimizer_updates':0,'physical_sha256':metrics['physical_state']['sha256'],'metrics':dict(path=str(out/'training/training_metrics.json'),sha256=sha(out/'training/training_metrics.json')),'actual_repair_binding':identity,'positive_descriptor_call_proofs':proofs}
(out/'integrated-evidence.json').write_text(json.dumps(receipt,indent=2)+'\n')
assert proofs, 'Ordinary-mode execution did not produce a positive descriptor call receipt'
print('ORDINARY MODE DIRECT NATIVE: EXACT PASS; positive descriptor call receipts:',len(proofs),flush=True)

