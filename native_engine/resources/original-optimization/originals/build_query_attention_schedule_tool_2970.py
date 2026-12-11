"""Small HOST-only tool, linked to the existing qualified FlatBuffers schema."""
import json
from pathlib import Path
import subprocess
from qualify_reporting_followup import save, sha

R=Path(__file__).resolve().parent
M=R/'modular-compiled-training-20261028-001'
T=M/'ttnn-opaque-programs-001'
pin=lambda p:dict(path=str(p),sha256=sha(p))
out=M/'query-attention-schedule-tool-2970'
assert not out.exists();out.mkdir()
parent=json.loads((T/'COMPACT_RUNTIME_BUILD_2836.json').read_text())
includes=[]
for i,word in enumerate(parent['command']):
    if word=='-I':includes.extend(['-I',parent['command'][i+1]])
source=R/'rewrite_query_attention_rows_2968.cpp';helper=out/'rewrite_query_attention_rows'
command=['g++','-std=c++20','-O2','-I',str(R),'-I',str(T),*includes,str(source),'-o',str(helper)]
with (out/'build.log').open('x') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
save(out/'BUILD.json',dict(status='HOST_BUILD_PASS;HARDWARE_UNQUALIFIED',source=pin(source),helper=pin(helper),
    schema=pin(T/'qualified_schema.bfbs'),raw_clone=pin(R/'modular_flatbuffer_raw_string_override_736.h'),
    header=pin(T/'qualified_schema_ordered_002.h'),command=command,producer=pin(Path(__file__))))
print('RAW_SCHEMA_PRESERVING_SCHEDULE_TOOL_BUILT',flush=True)
