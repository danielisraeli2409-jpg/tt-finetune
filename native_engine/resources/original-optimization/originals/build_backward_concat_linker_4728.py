"""Reuse literal graph overlay with explicit source-bound extra result ports."""
import json,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
pin=lambda p:dict(path=str(p),sha256=sha(p))


def main():
    parent=R/'decoder_retained_ports_linker_4072.cpp';s=parent.read_text()
    old=' auto pure=[&](const nn::Operation*o){'
    assert s.count(old)==1
    s=s.replace(old,old+'''
  if(auto*x=o->type_as_EmptyOp()){add(x->out());return true;}
  if(auto*x=o->type_as_FullOp()){add(x->out());return true;}
  if(auto*x=o->type_as_TypecastOp()){add(x->out());return true;}
  if(auto*x=o->type_as_PermuteOp()){add(x->out());return true;}
  if(auto*x=o->type_as_GenericOp()){for(auto*t:*x->io_tensors())add(t);return false;}
''')
    old=' need(extra_out.empty(),"decoder lowering reuses existing forward exports only");'
    assert s.count(old)==1
    s=s.replace(old,' need(patch.at("contract")=="ADJACENT_EXACT_BACKWARD_VALUE_REUSE_V1","explicit checked value-reuse contract required");')
    s=s.replace(' auto pure=[&](const nn::Operation*o){',' auto pure=[&](const nn::Operation*o){\n  if(auto*x=o->type_as_ConcatOp()){add(x->out());return true;}')
    s=s.replace('LITERAL_SHARED_PORT_OVERLAY_HOST_ONLY','ADJACENT_BACKWARD_LITERAL_PORT_OVERLAY_HOST_ONLY')
    source=R/'backward_concat_ports_linker_4728.cpp';assert not source.exists();source.write_text(s)
    prior=json.loads((M/'head-tile-linker-4685/BUILD.json').read_text());out=M/'backward-concat-linker-4728';out.mkdir();helper=out/'backward_shared_ports_linker'
    command=prior['command'][:];command[command.index(prior['source']['path'])]=str(source);command[-1]=str(helper)
    done=subprocess.run(command,capture_output=True,text=True);log=out/'BUILD.log';log.write_text(done.stdout+done.stderr)
    assert done.returncode==0,done.stderr
    report=dict(status='LITERAL_ADJACENT_BACKWARD_EXTRA_PORT_LINKER_BUILD_PASS',source=pin(source),helper=pin(helper),parent_source=pin(parent),command=command,producer=pin(Path(__file__)),log=pin(log))
    for k in ('header','raw_clone','schema'):report[k]=prior[k]
    save(out/'BUILD.json',report);print(report['status'])


if __name__=='__main__':main()
