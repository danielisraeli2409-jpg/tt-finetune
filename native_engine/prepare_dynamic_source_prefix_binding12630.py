"""Lower only source-defined dense tag initialization; preserve all training operations."""
import argparse,copy,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())

def candidate(old,modules,threshold):
 p=copy.deepcopy(old);assert 'experimental_device_prefix_initializers'not in p
 available={(tuple(x['shape']),x['dtype']):x for x in modules};layouts={x['label']:x for x in p['layouts']};images={m['image']['binary_id']:m for m in p['modules']};selected=[];used={};nextid=(1<<63)
 for block,events in p['blocks'].items():
  creators={};seen=set()
  for index,e in enumerate(events):
   if e['kind']=='toLayout'and len(e['inputs'])==1:
    c=creators.get(e['inputs'][0]);init=p['initializers'].get(c.get('initializer'),{})if c else{}
    if c and e['inputs'][0]not in seen and c['kind']=='create_borrowed_host'and 'dynamic_role'not in c and init.get('kind')in('source_defined_dense_identity_v1','source_defined_streamed_identity_v1')and c['bytes']>=threshold:
     dtype='BFloat16'if c['data_type_enum']==2 else'Float32';key=(tuple(c['shape']),dtype);assert key in available,'NO_QUALIFIED_PREFIX_SHAPE_MODULE'
     m=available[key];layout=layouts[e['layout']];meta=read(images[layout['binary_id']]['metadata']['path']);desc=meta['programs'][layout['program']]['inputs'][layout['port']]['desc'];new=read(m['metadata']['path'])['programs'][0]['outputs'][0]['desc'];assert desc==new,'EXACT_ORIGINAL_SOURCE_LAYOUT_DESCRIPTOR_REQUIRED'
     if key not in used:
      while nextid in images:nextid+=1
      used[key]=dict(binary_id=nextid,image=m['image'],shape=c['shape'],dtype=c['data_type_enum']);nextid+=1
     tag=dict(binary_id=used[key]['binary_id'],factory=copy.deepcopy(c),initializer=c['initializer']);e['experimental_device_prefix_initializer']=tag;selected.append(dict(block=block,event=index,original_creator=c,annotation=tag,logical_HOST_source_bytes=c['bytes'],physical_output_bytes=m['physical_bytes']))
   seen.update(e['inputs'])
   for cell in e['outputs']:
    creators.pop(cell,None);seen.discard(cell)
    if e['kind']in('create_owned_host','create_borrowed_host'):creators[cell]=e
 assert selected
 p['experimental_device_prefix_initializers']=dict(contract='EXACT_SOURCE_DEFINED_DYNAMIC_PREFIX_DEVICE_INITIALIZATION_V3',original_retirement_completion_and_training_math_unchanged=True,modules=list(used.values()))
 inverse=copy.deepcopy(p);inverse.pop('experimental_device_prefix_initializers')
 for es in inverse['blocks'].values():
  for e in es:e.pop('experimental_device_prefix_initializer',None)
 assert inverse==old
 return p,selected

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--module-build',type=Path,action='append',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--threshold-bytes',type=int,default=1<<30);a=ap.parse_args();assert not a.output.exists();b=read(a.binding);assert pin(b['program']['path'])==b['program'];mods=[read(p)for p in a.module_build];p,selected=candidate(read(b['program']['path']),mods,a.threshold_bytes);a.output.mkdir();pp=a.output/'PROGRAM.json';pp.write_text(json.dumps(p,indent=2)+'\n');review=a.output/'HOST_REVIEW.json';review.write_text(json.dumps(dict(parent_binding=pin(a.binding),parent_program=b['program'],program=pin(pp),modules=[pin(x)for x in a.module_build],threshold_bytes=a.threshold_bytes,selected=selected,total_original_HOST_upload_bytes=sum(x['logical_HOST_source_bytes']for x in selected),tiny_HOST_upload_bytes=sum(8192*x['original_creator']['itemsize']for x in selected),all_numerical_modules_initializers_data_ports_and_lifetimes_unchanged=True,source_initializer_representation_unchanged=True,producer=pin(__file__),no_hardware_or_numerical_acceptance=True),indent=2)+'\n');b.update(program=pin(pp),source_prefix_parent=pin(a.binding),source_prefix_review=pin(review));(a.output/'RESULT.json').write_text(json.dumps(b,indent=2)+'\n');print('SOURCE_PREFIX_LOWERING_READY',len(selected),'ORIGINAL_UPLOAD_BYTES',sum(x['logical_HOST_source_bytes']for x in selected),'NO_HARDWARE_ACCEPTANCE')
