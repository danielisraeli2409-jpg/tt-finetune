"""Raw scalar-preserving input-vector/operation-vector substitution tool.

The emitter never round-trips numerical constants through JSON/object APIs.
Only explicitly proven input ports and layout/deallocation operations change.
"""
import json,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
pin=lambda p:dict(path=str(p),sha256=sha(p))
def main():
    target=M/'raw-input-layout-tool-3102';assert not target.exists();target.mkdir()
    parent=json.loads((M/'attention-reader-tool-3009/BUILD.json').read_text())
    for key in ('source','helper','raw_clone','header'):assert pin(parent[key]['path'])==parent[key]
    header=R/'modular_raw_vector_override_3102.h';assert not header.exists()
    text=Path(parent['raw_clone']['path']).read_text()
    before='inline std::map<const String *, std::string> string_overrides;'
    after=before+'\ninline std::map<std::pair<const Table*,voffset_t>,uoffset_t> vector_overrides;'
    assert text.count(before)==1;text=text.replace(before,after)
    before='''      auto *v=table.GetPointer<const Vector<Offset<Table>> *>(f->offset());'''
    after='''      auto replacement=vector_overrides.find({&table,f->offset()});
      if(replacement!=vector_overrides.end()){
        offsets.push_back(replacement->second);continue;
      }
'''+before
    assert text.count(before)==1;text=text.replace(before,after);header.write_text(text)
    source=R/'rewrite_fp32_input_layouts_3103.cpp';helper=target/'rewrite_fp32_input_layouts'
    command=[str(source)if x==parent['source']['path']else str(helper)if x==parent['helper']['path']else x for x in parent['command']]
    with (target/'BUILD.log').open('x')as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    save(target/'BUILD.json',dict(status='HOST_BUILD_PASS;DEVICE_UNQUALIFIED',source=pin(source),helper=pin(helper),header=parent['header'],
        raw_clone=pin(header),schema=parent['schema'],producer=pin(Path(__file__)),command=command,
        vector_fields_only_overrides=True,all_other_scalars_and_presence_raw_preserved=True))
    print('RAW_VECTOR_OVERRIDE_TOOL_BUILT;NOT_ACCEPTANCE')
if __name__=='__main__':main()
