"""HOST census only: exact-generation repeated outer conversions; no alias permission."""
import json,subprocess,collections,time
from pathlib import Path
from pure_tiled_writer_contract10630 import activate
activate()
from exact_caller_values_5967 import ExactCallerValues
from prepare_outer_layout_generation_reuse10668 import exact_docs
from qualify_reporting_followup import sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
def census(binding):
 b=read(binding);p=read(b['program']['path']);docs=exact_docs(p)
 state=ExactCallerValues(p,docs);pairs=[]
 from source_variant_schedule10911 import schedule as source_schedule
 schedule=source_schedule(p)
 for epoch,(block,bindings)in enumerate(schedule):
  state.bind(bindings,epoch);pool={}
  for index,e in enumerate(p['blocks'][block]):
   state.execute(e,(epoch,block,index))
   if e['kind']!='toLayout':continue
   cell=e['outputs'][0];value=state.values[cell];previous=pool.get(value)
   if previous is not None and state.values[previous['cell']]==value:
    pairs.append(dict(block=block,producer_event=previous['event'],consumer_event=index,producer_cell=previous['cell'],consumer_input=e['inputs'][0],consumer_output=cell,source_exact_generation=value,retain_option=e['retain_option']))
   else:pool[value]=dict(cell=cell,event=index)
 return dict(binding=pin(binding),producer=pin(__file__),pairs=pairs,counts_by_block=dict(collections.Counter(x['block']for x in pairs)),scope='EXACT_VALUE_CENSUS_ONLY;NO_ALIAS_LIFETIME_OR_REUSE_PERMISSION')

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();assert not args.output.exists()
 result=census(args.binding);args.output.open('x').write(json.dumps(result,indent=2)+'\n');print('EXACT_LAYOUT_VALUE_CENSUS',result['counts_by_block'],flush=True)
if __name__=='__main__':main()
