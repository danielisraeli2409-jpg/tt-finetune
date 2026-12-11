"""Bounded-memory reader-only binding using the existing qualified raw cloner.

An independent comment roundtrip provides a canonical binary; undoing the
candidate must produce those same bytes, including scalar bit patterns.
No runtime library, compiler or device is loaded by this preparation.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from attention_mask_page_cache13692 import cache_mask_pages
from prepare_query_job_schedule13673 import module_region

R=Path(__file__).resolve().parent
M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
def pin(path):
    path=Path(path).resolve();digest=hashlib.sha256()
    with path.open('rb')as stream:
        for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
    return dict(path=str(path),sha256=digest.hexdigest())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--binding',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();assert not args.output.exists()
    component=M/'attention-mask-cache-card1-13697'
    report,execution=read(component/'SPLIT_COMPONENT_RESULT.json'),read(component/'EXECUTION.json')
    assert execution['observed']['exit_code']==0 and execution['source_runtime_inputs_unchanged']
    assert execution['observed']['safety_event']is None
    assert report['actual_mask_cache_images']==5
    assert all(c['independent_original_words_exact']and not c['ATen_delta']for c in report['checks'])
    tool_path=M/'literal-reader-tool12935/BUILD.json';tool=read(tool_path)
    assert tool['exit_code']==0 and tool['only_exact_source_string_replaced_no_descriptor_mutation']
    for key in ('helper','source','schema','raw_clone','qualified_schema'):
        assert pin(tool[key]['path'])==tool[key]
    binding=read(args.binding);assert pin(binding['program']['path'])==binding['program']
    original=Path(binding['program']['path']);start,end,old_text,rows=module_region(original)
    args.output.mkdir();changes=[]
    def rewrite(source,target,before,after):
        subprocess.run([tool['helper']['path'],str(source),str(target),tool['schema']['path'],str(before),str(after)],
            check=True,stdout=subprocess.DEVNULL)
    for row in rows:
        before_doc=read(row['metadata']['path']);expected=copy.deepcopy(before_doc);selected=[]
        for pi,program in enumerate(expected['programs']):
            for oi,op in enumerate(program['operations']):
                if op['type_type']!='GenericOp':continue
                desc=op['type']['program'];kernels=desc['kernels']
                if len(kernels)!=3 or len(op['type']['io_tensors'])!=6 or desc['semaphores']:continue
                if 'attention_output_tile_worker'not in kernels[0]['source']:continue
                skeleton=dict(num_tensors=6,num_pipe_sync_semaphores=0,kernels=[
                    dict(thread_type='compute'if k['config_type']=='ComputeKernelConfig'else'noc',cpp_source=k['source'])for k in kernels])
                transformed,proof=cache_mask_pages(skeleton)
                if not proof['eligible']:continue
                assert transformed['kernels'][1:]==skeleton['kernels'][1:]
                old_source=kernels[0]['source'];kernels[0]['source']=transformed['kernels'][0]['cpp_source']
                selected.append((pi,oi,old_source,kernels[0]['source'],proof))
        if not selected:continue
        assert len(selected)==1
        pi,oi,old_source,new_source,proof=selected[0]
        old=copy.deepcopy(row);folder=args.output/f'module-{row["image"]["binary_id"]}';folder.mkdir()
        before,after,comment=folder/'before.cpp',folder/'after.cpp',folder/'comment.cpp'
        before.write_text(old_source);after.write_text(new_source)
        comment.write_text(old_source+'\n// Canonical raw-clone identity roundtrip only.\n')
        assert pin(row['image']['path'])['sha256']==row['image']['sha256']
        image,undo=folder/'candidate.ttnn',folder/'undo.ttnn'
        temporary,canonical=folder/'canonical-comment.ttnn',folder/'canonical-original.ttnn'
        rewrite(row['image']['path'],image,before,after)
        rewrite(image,undo,after,before)
        rewrite(row['image']['path'],temporary,before,comment)
        rewrite(temporary,canonical,comment,before)
        assert undo.read_bytes()==canonical.read_bytes(),'NON_READER_BITS_CHANGED'
        assert new_source.encode()in image.read_bytes()
        meta=folder/'candidate.json';meta.write_text(json.dumps(expected,indent=2)+'\n')
        row['image'].update(pin(image));row['metadata']=pin(meta)
        changes.append(dict(original=old,candidate=copy.deepcopy(row),reader_before=pin(before),reader_after=pin(after),
            inverse_image=pin(undo),canonical_original_image=pin(canonical),
            canonical_comment_source=pin(comment),canonical_comment_image=pin(temporary),geometry_proof=proof,
            all_non_reader_fields_raw_bit_exact=True,metadata_provenance='ORIGINAL_QUALIFIED_EXPORT_PLUS_LITERAL_READER_DELTA;RAW_BINARY_INVERSE_BYTE_PROOF'))
    assert changes
    new_text=('  "modules": '+json.dumps(rows,indent=2).replace('\n','\n  ')).encode()
    path=args.output/'PROGRAM.json'
    with original.open('rb')as src,path.open('xb')as dst:
        remaining=start
        while remaining:
            block=src.read(min(8<<20,remaining));assert block;dst.write(block);remaining-=len(block)
        dst.write(new_text);src.seek(end);shutil.copyfileobj(src,dst,8<<20)
    inverse=copy.deepcopy(rows)
    for change in changes:inverse[inverse.index(change['candidate'])]=change['original']
    assert inverse==json.loads(b'{'+old_text+b'}')['modules']
    s2,e2,_,actual=module_region(path);assert s2==start and actual==rows
    with original.open('rb')as old,path.open('rb')as new:
        remaining=start
        while remaining:
            n=min(8<<20,remaining);assert old.read(n)==new.read(n);remaining-=n
        old.seek(end);new.seek(e2)
        while True:
            a,b=old.read(8<<20),new.read(8<<20);assert a==b
            if not a:break
    proof_path=args.output/'MASK_CACHE_PROOF.json'
    proof_path.write_text(json.dumps(dict(parent=pin(args.binding),original_program=binding['program'],program=pin(path),
        changes=changes,tool_build=pin(tool_path),producer=pin(__file__),
        transformer=pin(R/'attention_mask_page_cache13692.py'),
        component=pin(component/'SPLIT_COMPONENT_RESULT.json'),component_execution=pin(component/'EXECUTION.json'),
        HOST_proof=pin(M/'ATTENTION_MASK_CACHE_HOST13694.json'),
        all_non_module_plan_bytes_identical=True,module_inverse_exact=True,
        no_model_name_dispatch=True,full_step_numerical_physical_and_speed_acceptance='PENDING'),indent=2)+'\n')
    binding.update(program=pin(path),mask_cache_parent=pin(args.binding),mask_cache_proof=pin(proof_path))
    (args.output/'RESULT.json').write_text(json.dumps(binding,indent=2)+'\n')
    print('MASK_CACHE_READER_IMAGES_READY',len(changes),'FULL_STEP_GAIN_PENDING',flush=True)

if __name__=='__main__':main()
