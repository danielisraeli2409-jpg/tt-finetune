"""Keep proven FP32 inputs tiled through unchanged reshape/slice-only modules.

Source-driven selection only. Preserve every arithmetic op/constant/kernel and
all caller ownership, schedules and completion points. No BF16 zero assumption.
"""
import argparse,copy,ctypes,json,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def refs(value):
    if isinstance(value,dict):
        if 'global_id'in value and 'desc'in value:return [value]
        return [r for v in value.values()for r in refs(v)]
    if isinstance(value,list):return [r for v in value for r in refs(v)]
    return []

def proof(program):
    allowed={'ToLayoutOp','DeallocateOp','ReshapeOp','SliceOp'}
    if not program['inputs']or not program['outputs']or any(o['type_type']not in allowed for o in program['operations']):return None
    ports=[];ops=program['operations'];public_outputs={r['global_id']for r in program['outputs']}
    for port,input in enumerate(program['inputs']):
        x=input['global_id'];shape=input['desc']['shape'];mem=input['desc']['layout']['memory_desc']
        if (mem['data_type']!='Float32' or len(shape)<2 or any(d<=0 for d in shape)or any(d%32 for d in shape[-2:])or
            mem['storage_type']!='Device'or mem['tile_shape']!=dict(x=1,y=1)or
            mem.get('memory_config')!=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved')):continue
        uses=[(i,o)for i,o in enumerate(ops)if any(r['global_id']==x for r in refs(o['type']))]
        conversions=[(i,o)for i,o in uses if o['type_type']=='ToLayoutOp'and o['type']['in']['global_id']==x]
        if len(conversions)!=1 or any(o['type_type']not in ('ToLayoutOp','DeallocateOp')for _,o in uses):continue
        index,conversion=conversions[0];data=conversion['type'];out=data['out'];y=out['global_id'];target=out['desc']['layout']['memory_desc']
        if x in public_outputs or y in public_outputs or data['layout']!='Tile'or data.get('dtype')is not None:continue
        if target!=dict(data_type='Float32',memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'),storage_type='Device',tile_shape=dict(x=32,y=32)):continue
        if any(out['desc'][k]!=input['desc'][k]for k in ('shape','local_shape','mesh_shape','shard_status')):continue
        consumers=[(i,o)for i,o in enumerate(ops)if i!=index and any(r['global_id']==y for r in refs(o['type']))]
        if any(o['type_type']not in ('DeallocateOp','ReshapeOp','SliceOp')for _,o in consumers):continue
        if any(o['type_type']=='EltwiseBinaryOp'and (o['type']['out']['global_id']==y or
            o['type']['type']not in ('Add','Subtract','Multiply','Divide'))for _,o in consumers):continue
        if any(o['type_type']=='LoadCachedOp'and any(r['global_id']in (x,y)for r in refs(o['type']))for o in ops):continue
        if any(o['type_type']in ('ReshapeOp','SliceOp') and o['type']['out']['global_id']==y for _,o in consumers):continue
        dealloc=[i for i,o in enumerate(ops)if o['type_type']=='DeallocateOp'and o['type']['in']['global_id']in (x,y)]
        if any(ops[i]['type']['force']for i in dealloc):continue
        ports.append(dict(port=port,original_id=x,tiled_id=y,to_layout_operation=index,deallocation_operations=dealloc))
    if not ports:return None
    assert len({r['tiled_id']for r in ports})==len(ports)
    return dict(contract='DIRECT_FP32_INPUT_TILIZE_ONLY_READ_CONSUMERS_V1',program=0,ports=ports)

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--parent',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);a=cli.parse_args()
    assert a.parent.is_absolute()and a.output.is_absolute()and not a.output.exists();run=read(a.parent)
    assert run['schema']=='short_complete_training_profile_v1'and pin(run['program']['path'])==run['program']
    program=read(run['program']['path']);tool=read(M/'raw-input-layout-tool-3102/BUILD.json')
    for key in ('source','helper','raw_clone','schema','header'):assert pin(tool[key]['path'])==tool[key]
    extractor=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(extractor['helper']['path'])==extractor['helper']
    lib=ctypes.CDLL(extractor['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    a.output.mkdir();changed=[]
    for module in program['modules']:
        assert pin(module['metadata']['path'])==module['metadata'];doc=read(module['metadata']['path']);selected=proof(doc['programs'][0])
        if not selected:continue
        bid=module['image']['binary_id'];original=copy.deepcopy(module);assert pin(module['image']['path'])=={k:module['image'][k]for k in ('path','sha256')}
        spec=a.output/f'proof-{bid}.json';save(spec,selected);image=a.output/f'binary-{bid}.ttnn'
        subprocess.run([tool['helper']['path'],module['image']['path'],str(image),tool['schema']['path'],str(spec)],check=True,stdout=subprocess.DEVNULL)
        expected=copy.deepcopy(doc);body=expected['programs'][0];old_ops=copy.deepcopy(body['operations']);remove=set()
        for row in selected['ports']:
            body['inputs'][row['port']]=copy.deepcopy(old_ops[row['to_layout_operation']]['type']['out'])
            remove.add(row['to_layout_operation']);remove.update(row['deallocation_operations'])
        body['operations']=[o for i,o in enumerate(old_ops)if i not in remove]
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual))==signed_json(semantics(expected)),'UNPLANNED_NUMERICAL_METADATA_CHANGE'
        meta=image.with_suffix('.json');save(meta,actual);module['image'].update(pin(image));module['metadata']=pin(meta)
        changed.append(dict(binary_id=bid,original=original,candidate=copy.deepcopy(module),proof=pin(spec),ports=selected['ports'],
            all_arithmetic_constants_kernels_and_other_metadata_signed_exact=True,
            only_input_Tile_ports_and_proven_layout_dealloc_ops_changed=True))
    assert changed;save(a.output/'PROGRAM.json',program)
    review=dict(status='GENERIC_FP32_LAYOUT_ONLY_INPUT_TILE_PORT_AND_READONLY_USE_PROOF_PASS;DEVICE_UNTESTED',parent_run=pin(a.parent),
        program=pin(a.output/'PROGRAM.json'),producer=pin(Path(__file__)),tool=tool,changed=changed,
        caller_all_inputs_MAY_READ_WRITE_and_ownership_retirement_preserved=True,
        no_arithmetic_precision_reduction_constant_or_instruction_change=True,
        no_model_name_or_binary_id_dispatch=True,no_speed_or_final_accuracy_claim=True)
    save(a.output/'LAYOUT_ONLY_FP32_REVIEW.json',review);run.update(program=pin(a.output/'PROGRAM.json'),layout_only_fp32_review=pin(a.output/'LAYOUT_ONLY_FP32_REVIEW.json'))
    save(a.output/'RUN.json',run);print('GENERIC_FP32_LAYOUT_ONLY_INPUT_CANDIDATE_READY',len(changed),'modules',sum(len(x['ports'])for x in changed),'ports')
if __name__=='__main__':main()
