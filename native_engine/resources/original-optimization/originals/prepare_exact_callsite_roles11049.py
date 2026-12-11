"""Give independent caller interfaces to literal exact-value consumers.

This changes only module identities. All image bytes, input/output cells,
dependencies, completions, precision and numerical operations remain literal.
No alias or retention permission is granted here.
"""
import argparse,copy,json
from pathlib import Path
from prepare_outer_layout_generation_reuse10668 import read,pin

def build(census):
    binding=read(census['binding']['path']);old=read(binding['program']['path'])
    modules={x['image']['binary_id']:x for x in old['modules']}
    grouped={}
    for row in census['pairs']:
        assert row['producer_event']<row['consumer_event']
        grouped.setdefault((row['block'],row['consumer_event']),[]).append(row)
    selected=[];consumers=set()
    for key,rows in sorted(grouped.items()):
        usable=[x for x in rows if (x['block'],x['producer_event'])not in consumers]
        if not usable:continue
        selected.extend(usable);consumers.add(key)
    assert selected and not({(x['block'],x['producer_event'])for x in selected}&consumers)
    new=copy.deepcopy(old);fresh=max(modules)+1;aliases={};changes=[]
    for block,index in sorted(consumers):
        event=new['blocks'][block][index];bid=event['binary_id'];assert event['kind']=='submit' and event['program']==0
        key=f'{block}:{index}';aliases[key]=fresh
        clone=copy.deepcopy(modules[bid]);clone['image']['binary_id']=fresh;new['modules'].append(clone)
        changes.append(dict(block=block,event=index,original_binary=bid,consumer_binary=fresh));event['binary_id']=fresh;fresh+=1
    return binding,old,new,aliases,changes,selected

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--census',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    c=read(a.census);assert c['binding']==pin(c['binding']['path']);binding,old,new,aliases,changes,selected=build(c);a.output.mkdir()
    pp=a.output/'PROGRAM.json';pp.write_text(json.dumps(new,indent=2)+'\n')
    report=dict(parent=c['binding'],parent_program=binding['program'],candidate_program=pin(pp),census=pin(a.census),producer=pin(__file__),aliases=aliases,changes=changes,no_numerical_image_or_arithmetic_change=True,not_execution_permission=True)
    rp=a.output/'ROLE_REVIEW.json';rp.write_text(json.dumps(report,indent=2)+'\n');binding.update(program=pin(pp),caller_role_parent=c['binding'],caller_role_review=pin(rp));bp=a.output/'RUN.json';bp.write_text(json.dumps(binding,indent=2)+'\n')
    newc=copy.deepcopy(c);newc.update(binding=pin(bp),pairs=[dict(row,consumer_binary=aliases[f"{row['block']}:{row['consumer_event']}"])for row in selected],binary_pairs=sorted({(row['producer_binary'],aliases[f"{row['block']}:{row['consumer_event']}"])for row in selected}),role_source_census=pin(a.census),producer=pin(__file__))
    (a.output/'CENSUS.json').write_text(json.dumps(newc,indent=2)+'\n')
    print('EXACT_CALLSITE_ROLES',len(aliases),'literal consumer roles;',len(selected),'source-exact pairs;NOT execution permission')
if __name__=='__main__':main()
