"""Conservative FP32 layout propagation across real recurrent cell bindings.

Reuse the literal input-port linker. Separate layout descriptions from numeric
callee ABIs, retain all numerical operations and original phi assignments, and
reject a region when an unchanged producer/consumer cannot satisfy its layout.
This HOST construction is not numerical or physical acceptance.
"""
import argparse,copy,ctypes,json,os,subprocess
from pathlib import Path
from prepare_native_FP32_handoffs10564 import proof,read,pin,R,M
from prepare_generic_packed_window_701 import signed_json
from prepare_packed_window_candidate_663 import semantics


def blocks(p):
    return ['initialization','first']+list(dict.fromkeys(x['block']for x in p['variant_schedule']['startup']+p['variant_schedule']['cycle']))


def plan(p,docs,selected):
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def join(x,y):
        a,b=find(x),find(y)
        if a!=b:parent[b]=a
    bindings=p['first_bindings']+p['steady_bindings']+p['first_step_final_bindings']+p['final_bindings']
    for v in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:
        bindings+=v['bindings']+v.get('entry_bindings',[])+v.get('final_bindings',[])
    for x in bindings:
        if x['kind']=='cell':join(x['source'],x['destination'])
    layouts={x['label']:docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']for x in p['layouts']}
    def tiled(d):
        m=d['layout']['memory_desc'];s=d['shape']
        return m['data_type']=='Float32'and m['storage_type']=='Device'and m['memory_config']==dict(buffer_type='DRAM',tensor_memory_layout='Interleaved')and len(s)>=2 and all(n>0 for n in s)and s[-1]%32==s[-2]%32==0
    rejected=[]
    while selected:
        ports={(bid,0,x['port'])for bid,v in selected.items()for x in v['ports']};wanted=set();seeds={}
        for block in blocks(p):
            for i,e in enumerate(p['blocks'][block]):
                if e['kind']=='submit':
                    for j,c in enumerate(e['inputs']):
                        key=(e['binary_id'],e['program'],j)
                        if key in ports:root=find(c);wanted.add(root);seeds.setdefault(root,set()).add(key)
        bad={};changes=[]
        protected=set(p['bootstrap_cache_input_cells_retained_through_device_close'])
        for c in protected:
            if find(c)in wanted:bad[find(c)]='OPAQUE_CACHE_INPUT_ROOT_REQUIRES_SEPARATE_PROOF'
        for block in blocks(p):
            for i,e in enumerate(p['blocks'][block]):
                for j,c in enumerate(e['inputs']):
                    root=find(c)
                    if root not in wanted:continue
                    if e['kind']=='submit':
                        d=docs[e['binary_id']]['programs'][e['program']]['inputs'][j]['desc']
                        is_changed=(e['binary_id'],e['program'],j)in ports
                        if not tiled(d)or(not is_changed and d['layout']['memory_desc']['tile_shape']!=dict(x=32,y=32)):bad[root]='UNADAPTED_CONSUMER_REQUIRES_DIFFERENT_LAYOUT_OR_PRECISION'
                    elif e['kind']!='toLayout':bad[root]='NONLAYOUT_HOST_OR_UNQUALIFIED_CONSUMER'
                for j,c in enumerate(e['outputs']):
                    root=find(c)
                    if root not in wanted:continue
                    if e['kind']=='toLayout':
                        d=layouts[e['layout']]
                        if not tiled(d):bad[root]='LAYOUT_DEFINITION_NOT_ALIGNED_DEVICE_FP32';continue
                        target=copy.deepcopy(d);target['layout']['memory_desc']['tile_shape']=dict(x=32,y=32)
                        if target!=d:changes.append(dict(block=block,event=i,old_layout=e['layout'],descriptor=target,cluster=root))
                    elif e['kind']=='submit':
                        d=docs[e['binary_id']]['programs'][e['program']]['outputs'][j]['desc']
                        if not tiled(d)or d['layout']['memory_desc']['tile_shape']!=dict(x=32,y=32):bad[root]='PRODUCER_REQUIRES_NEW_TILE_WRITE_CAPABILITY'
                    else:bad[root]='SOURCE_DEFINITION_REQUIRES_NEW_TRANSPORT_CAPABILITY'
        if not bad:return selected,changes,rejected
        remove=set().union(*(seeds.get(x,set())for x in bad));assert remove
        for root,reason in bad.items():rejected.append(dict(cluster=root,reason=reason,ports=sorted(seeds.get(root,set()))))
        for bid,_,port in remove:
            if bid in selected:
                selected[bid]['ports']=[x for x in selected[bid]['ports']if x['port']!=port]
                if not selected[bid]['ports']:selected.pop(bid)
    return {},[],rejected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists();run=read(a.parent);old=read(run['program']['path']);new=copy.deepcopy(old)
    docs={x['image']['binary_id']:read(x['metadata']['path'])for x in old['modules']};selected={}
    for bid,d in docs.items():
        if len(d['programs'])==1:
            x=proof(d['programs'][0])
            if x:selected[bid]=x
    selected,conversions,rejected=plan(old,docs,selected);a.output.mkdir()
    (a.output/'HOST_LAYOUT_FLOW.json').open('x').write(json.dumps(dict(selected=selected,conversion_changes=conversions,rejected=rejected,scope='TYPE_AND_ORIGINAL_BINDING_CLOSURE_ONLY;NOT_BYTE_OR_OWNERSHIP_ACCEPTANCE',no_phi_assignment_removed=True),indent=2)+'\n')
    assert selected and conversions,'NO_CLOSED_SOURCE_FP32_LAYOUT_REGION'
    toolp=M/'raw-input-layout-tool-3102/BUILD.json';tool=read(toolp)
    for k in ('source','helper','raw_clone','schema','header'):assert pin(tool[k]['path'])==tool[k]
    mt=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');lib=ctypes.CDLL(mt['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    changes=[]
    for row in new['modules']:
        bid=row['image']['binary_id']
        if bid not in selected:continue
        before=copy.deepcopy(row);sp=a.output/f'proof-{bid}.json';sp.open('x').write(json.dumps(selected[bid],indent=2)+'\n');image=a.output/f'binary-{bid}.ttnn';done=subprocess.run([tool['helper']['path'],row['image']['path'],str(image),tool['schema']['path'],str(sp)],capture_output=True,text=True);(a.output/f'link-{bid}.log').open('x').write(done.stdout+done.stderr);assert done.returncode==0,done.stderr
        expected=copy.deepcopy(docs[bid]);root=expected['programs'][0];ops=copy.deepcopy(root['operations']);drop=set()
        for x in selected[bid]['ports']:root['inputs'][x['port']]=copy.deepcopy(ops[x['to_layout_operation']]['type']['out']);drop.add(x['to_layout_operation']);drop.update(x['deallocation_operations'])
        root['operations']=[o for i,o in enumerate(ops)if i not in drop];assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report());assert signed_json(semantics(actual))==signed_json(semantics(expected))
        mp=image.with_suffix('.json');mp.open('x').write(json.dumps(actual,indent=2)+'\n');row['image'].update(pin(image));row['metadata']=pin(mp);changes.append(dict(before=before,after=copy.deepcopy(row),proof=pin(sp),removed_operations=sorted(drop)))
    # A descriptor-only binary retains old layout labels independently of a
    # numerical callee ABI. It is never submitted or compiled as training math.
    descs=[]
    def port(d):
        for i,x in enumerate(descs):
            if x==d:return i
        descs.append(copy.deepcopy(d));return len(descs)-1
    old_layouts={x['label']:docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']for x in old['layouts']}
    registry_id=max(x['image']['binary_id']for x in new['modules'])+1
    for row in new['layouts']:
        if row['binary_id']in selected:row.update(binary_id=registry_id,program=0,port=port(old_layouts[row['label']]))
    label=max(max(x['label']for x in old['layouts']),max(old['cell_labels']))+1;new_labels={}
    for x in conversions:
        key=json.dumps(signed_json(x['descriptor']),sort_keys=True,separators=(',',':'))
        if key not in new_labels:
            new_labels[key]=label;new['layouts'].append(dict(label=label,binary_id=registry_id,program=0,port=port(x['descriptor'])));label+=1
        new['blocks'][x['block']][x['event']]['layout']=new_labels[key]
    schema_pin=M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json';schema=read(schema_pin)
    for k in ('flatc','raw_BFBS','runtime'):assert pin(schema[k]['path'])==schema[k]
    source=old['modules'][0]['image']['path'];subprocess.run([schema['flatc']['path'],'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(a.output),schema['raw_BFBS']['path'],'--',source],check=True,capture_output=True);container=read(a.output/(Path(source).stem+'.json'));root=copy.deepcopy(container['programs'][0]);root.update(name='tt_finetune_layout_specifications_10567',inputs=[dict(global_id=i,desc=d)for i,d in enumerate(descs)],outputs=[],operations=[],private=False,dylibs=[],semaphore_inputs=[]);container['programs']=[root]
    jp=a.output/'layout-specifications.json';jp.open('x').write(json.dumps(container,indent=2)+'\n');subprocess.run([schema['flatc']['path'],'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(a.output),schema['raw_BFBS']['path'],str(jp)],check=True,capture_output=True);image=jp.with_suffix('.ttnn');assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report());assert actual['programs'][0]['inputs']==root['inputs']and not actual['programs'][0]['outputs']and not actual['programs'][0]['operations'];mp=a.output/'layout-specifications-metadata.json';mp.open('x').write(json.dumps(actual,indent=2)+'\n');registry=dict(image=dict(pin(image),binary_id=registry_id),metadata=pin(mp));new['modules'].append(registry)
    for events in new['blocks'].values():assert all(e.get('binary_id')!=registry_id for e in events),'LAYOUT_SPECIFICATION_MUST_NEVER_EXECUTE'
    new['image_replacement_scope']=old['image_replacement_scope']+';SOURCE_PROVEN_FP32_LAYOUT_FLOW_WITH_ORIGINAL_PHI;ALL_ARITHMETIC_LITERAL'
    pp=a.output/'PROGRAM.json';pp.open('x').write(json.dumps(new,indent=2)+'\n');report=dict(status='HOST_CLOSED_FP32_LAYOUT_FLOW;HARDWARE_UNTESTED',parent=pin(a.parent),parent_program=run['program'],candidate_program=pin(pp),changes=changes,layout_registry=registry,HOST_flow=pin(a.output/'HOST_LAYOUT_FLOW.json'),schema_binding=pin(schema_pin),raw_linker_build=pin(toolp),producer=pin(__file__),selector=pin(R/'prepare_native_FP32_handoffs10564.py'),no_arithmetic_dtype_padding_RNG_or_phi_assignment_change=True,no_alias_or_early_retirement_permission=True)
    rp=a.output/'FP32_LAYOUT_FLOW_REVIEW.json';rp.open('x').write(json.dumps(report,indent=2)+'\n');run.update(program=pin(pp),FP32_flow_parent=pin(a.parent),FP32_flow_review=pin(rp));(a.output/'RUN.json').open('x').write(json.dumps(run,indent=2)+'\n');print('CLOSED_FP32_LAYOUT_FLOW_READY',len(changes),'modules',len(conversions),'conversion edges',len(descs),'descriptor ports',flush=True)


if __name__=='__main__':main()
