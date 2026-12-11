"""HOST census only: exact-generation repeated outer conversions; no alias permission."""
import json,subprocess,collections,time
from pathlib import Path
from pure_tiled_writer_contract10630 import activate
activate()
from exact_caller_values_5967 import ExactCallerValues
from qualify_reporting_followup import sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
binding=M/'gptneo125-post50-FP32-layout-flow10648/RUN.json';b=read(binding);p=read(b['program']['path']);docs={x['image']['binary_id']:read(x['metadata']['path'])for x in p['modules']}
helper=read(M/'literal-numeric-attributes-reader-5961/BUILD.json');assert pin(helper['helper']['path'])==helper['helper']
for mod in p['modules']:
 bid=mod['image']['binary_id'];raw=json.loads(subprocess.check_output([helper['helper']['path'],mod['image']['path']],text=True))
 for row in raw['rows']:
  o=docs[bid]['programs'][row['program']]['operations'][row['operation']];assert o['type_type']==row['kind'];o['type']['_exact_scalar_bits']={k:v for k,v in row.items()if k not in ('program','operation','kind','output')}
state=ExactCallerValues(p,docs);pairs=[]
schedule=[('initialization',[]),('first',[])]+[(v['block'],v.get('entry_bindings',v['bindings']))for v in p['variant_schedule']['cycle']]
for epoch,(block,bindings)in enumerate(schedule):
 state.bind(bindings,epoch);pool={}
 for index,e in enumerate(p['blocks'][block]):
  state.execute(e,(epoch,block,index))
  if e['kind']!='toLayout':continue
  cell=e['outputs'][0];value=state.values[cell];previous=pool.get(value)
  if previous is not None and state.values[previous['cell']]==value:
   pairs.append(dict(block=block,producer_event=previous['event'],consumer_event=index,producer_cell=previous['cell'],consumer_input=e['inputs'][0],consumer_output=cell,source_exact_generation=value,retain_option=e['retain_option']))
  else:pool[value]=dict(cell=cell,event=index)
report=dict(binding=pin(binding),producer=pin(__file__),pairs=pairs,counts_by_block=dict(collections.Counter(x['block']for x in pairs)),scope='EXACT_VALUE_CENSUS_ONLY;NO_ALIAS_LIFETIME_OR_REUSE_PERMISSION')
(M/'GPTNEO125_POST50_REPEATED_LAYOUT_CENSUS10667.json').open('x').write(json.dumps(report,indent=2)+'\n')
print(report['counts_by_block']);print(pairs[:8])
