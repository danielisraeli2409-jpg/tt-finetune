"""Explicit compiler workspaces, distinct from historical captured creators.

Extend only zero-initialization provenance. Numerical dispatch, completion,
exceptions, ownership, RNG and AdamW code remain the accepted3080 implementation.
"""
import json,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
pin=lambda p:dict(path=str(p),sha256=sha(p))
def changes(text):
    substitutions=[]
    def replace(old,new):
        nonlocal text
        assert text.count(old)==1,old;text=text.replace(old,new);substitutions.append((old,new))
    marker='bool qualified_recurrent_prefix_2803(const J &initializer){'
    validator='''bool compiler_zero_workspace3237(const J &j){
 if(j.at("kind")!="compiler_zero_workspace_v1")return false;
 const auto dims=j.at("physical_shape").get<std::vector<uint64_t>>();
 need(dims.size()==2&&dims[0]>=32&&dims[1]>=32&&dims[0]%32==0&&dims[1]%32==0,
      "compiler workspace aligned rank-two geometry");
 need(dims[0]<=(1ULL<<31)&&dims[1]<=(1ULL<<31)&&dims[0]*dims[1]<=(1ULL<<60),"workspace byte overflow");
 need(j.at("bytes").get<uint64_t>()==dims[0]*dims[1]*4&&j.at("offset")==0&&j.at("data_type_enum")==0,
      "compiler workspace physical FP32 extent");
 need(j.at("origin")=="COMPILER_DECLARED_ZERO_WORKSPACE;NEVER_TRAINING_VALUES"&&
      j.at("source_protocol")=="COMPILER_ZERO_WORKSPACE_V1"&&j.at("literal_prefix_bytes")==64&&
      j.at("lifetime")=="EXISTING_GENUINE_CQ_OWNER_COMPLETION"&&j.at("compiler_generated")==true,
      "compiler workspace provenance/lifetime contract");
 const std::string role=j.at("role");
 need(role=="attention_unused"||role=="attention_maximum"||role=="attention_inverse"||role=="attention_correction",
      "unqualified compiler workspace role");
 const auto prefix=j.at("literal_prefix").get<std::vector<uint32_t>>();
 need(prefix.size()==64&&std::all_of(prefix.begin(),prefix.end(),[](auto v){return v==0;}),"workspace prefix must be zero");
 return true;
}
'''
    replace(marker,validator+marker+'\n if(compiler_zero_workspace3237(initializer))return true;')
    replace('qualified_recurrent_prefix_2803(j)&&j.at("source_protocol")=="STREAMED_DESTINATION_IDENTITY_TAG_V1"&&',
        'qualified_recurrent_prefix_2803(j)&&(j.at("source_protocol")=="STREAMED_DESTINATION_IDENTITY_TAG_V1"||compiler_zero_workspace3237(j))&&')
    replace('const std::string kind=j.at("kind");need(kind=="zero"||kind=="CPU_creator_segment"||kind=="source_defined_dense_identity_v1"||kind=="original_literal_prefix_zero_tail_v1","non-CPU initializer forbidden");',
        'const std::string kind=j.at("kind");const bool workspace=compiler_zero_workspace3237(j);need(workspace||kind=="zero"||kind=="CPU_creator_segment"||kind=="source_defined_dense_identity_v1"||kind=="original_literal_prefix_zero_tail_v1","non-CPU initializer forbidden");')
    replace('need(j.at("origin")=="ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS","initializer origin mismatch");',
        'need(workspace||j.at("origin")=="ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS","initializer origin mismatch");')
    replace('Initializer value{kind=="zero",j.at("offset"),j.at("bytes")};',
        'Initializer value{workspace||kind=="zero",j.at("offset"),j.at("bytes")};\n   if(workspace)value.literal_prefix.assign(64,std::byte{0});')
    replace('{"all_CPU_source_segments_are_original_HOST_creators",true}',
        '{"all_nonworkspace_CPU_source_segments_are_original_HOST_creators",true},{"compiler_workspace_initializers_explicitly_distinct",true}')
    inverse=text
    for old,new in reversed(substitutions):assert inverse.count(new)==1;inverse=inverse.replace(new,old)
    return text,inverse,substitutions
def main():
    parent_path=M/'ttnn-opaque-programs-001/COMPACT_RUNTIME_BUILD_3080.json';parent=json.loads(parent_path.read_text())
    for k in('source','helper'):assert pin(parent[k]['path'])==parent[k]
    original=Path(parent['source']['path']).read_text();text,inverse,substitutions=changes(original);assert inverse==original
    target=M/'compiler-workspace-runtime-3237';assert not target.exists();target.mkdir()
    source=R/'modular_runtime_compiler_workspaces_3237.cpp';assert not source.exists();source.write_text(text)
    helper=target/'compiler_workspace_runtime.so'
    command=[str(source)if x==parent['source']['path']else str(helper)if x==parent['helper']['path']else x for x in parent['command']]
    with(target/'BUILD.log').open('x')as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    value=dict(parent);value.update(source=pin(source),helper=pin(helper),producer=pin(Path(__file__)),command=command,
        status='HOST_BUILD_PASS;WORKSPACE_EXTENSION_DEVICE_UNQUALIFIED',compiler_workspace_parent_build=pin(parent_path),
        inverse_to_accepted_3080_source_exact=True,substitution_count=len(substitutions),numerical_dispatch_and_all_completion_retirement_code_unchanged=True)
    save(target/'BUILD.json',value);print('EXPLICIT_COMPILER_WORKSPACE_RUNTIME_BUILT;NOT_DEFAULT')
if __name__=='__main__':main()
