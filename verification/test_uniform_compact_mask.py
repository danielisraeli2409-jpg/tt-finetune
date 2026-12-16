"""Compare literal reader mask code against the scalar face loop for mixed edges."""
import subprocess

import torch

from tt_finetune.kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan
from tt_finetune.kernels.tt_lang_compact_bf16_tiles import specialize_bf16_mask
from tt_finetune.kernels.tt_lang_two_axis_bf16_threefry_dropout import BF16FunctionalThreeFryAttentionPlan, PhasedDropoutSite
from tt_finetune.kernels.tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan, CanonicalBF16BackwardPlan
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan


def test_exact_partial_and_full_mask_tiles(tmp_path):
    source = ['#include <cstdint>', '#include <cstring>', '#include <cassert>',
              'uint32_t compact_query_segment[32],compact_key_segment[32],compact_key_live[32];']
    geom = TwoAxisEagerPlan(1, 8, 128, 64, window=96, mask_fill=torch.finfo(torch.bfloat16).min)
    site = PhasedDropoutSite("probability","forward",0,0.1,(1,8,128,128),'bf16','functional_dropout')
    for phase in ('forward','row_correction','dq','dkdv'):
        parent = CanonicalBF16ForwardPlan(geom) if phase == "forward" else CanonicalBF16BackwardPlan(geom,phase)
        plan = BF16FunctionalThreeFryAttentionPlan(parent,(('mul',0.125,torch.bfloat16),),site,True)
        reader = CompactAttentionMaskPlan(plan).program()["kernels"][0]["cpp_source"]
        left = reader.index("volatile tt_l1_ptr uint16_t*", reader.index("compact_key_segment[r]="))
        right = reader.index("canonical_bf16_scalar_tile(",left)
        body = reader[left:right].replace("tt_l1_ptr ","").replace(".get_write_ptr()","")
        assert "const bool blocked" in body
        unrecognized = reader[:reader.index("const uint32_t lo = ki*32u;")] + body[body.index("for (uint32_t i=0;i<1024;++i)"):]
        other = unrecognized.replace('65407u;', '65408u;')
        assert specialize_bf16_mask(other) == other
        source.append('void '+phase+'(uint32_t qi,uint32_t ki,bool causal,uint32_t window,'
                      'uint32_t*mask,uint32_t*retained_mask){'+body+'}')
    source.append("""
    int main() {
      const uint32_t windows[]={0,1,32,33,63,64,128,4096,0xfffffff0u};
      for(unsigned k=0;k<4;k++)for(unsigned q=0;q<4;q++)
      for(unsigned w:windows)for(int c=0;c<2;++c)for(int h=0;h<5;h++){
        for(unsigned j=0;j<32;++j){
          compact_query_segment[j]=h==2?j/5:1;
          compact_key_segment[j]=h==3?2:h==2?j/3:1;
          compact_key_live[j]=h==4?0:h!=1||j<13;
        }
        uint32_t a[512],b[512],expected[512]={};
        for(unsigned i=0;i<1024;++i){
          unsigned r=32*q+i/512*16+(i%256)/16, t=32*k+i/256%2*16+i%16;
          bool yes=(!c||t<=r)&&(!w||t+w>r)&&compact_key_live[t%32]&&
               compact_query_segment[r%32]==compact_key_segment[t%32];
          expected[i/2] |= (yes?0u:65407u) << ((i%2)*16);
        }
        for(auto fn: {forward,row_correction,dq,dkdv}){
          memset(a,0x13,sizeof a);memset(b,0x14,sizeof b);
          fn(q,k,c,w,a,b);
          assert(!memcmp(a,expected,sizeof a));
          if(fn==dq||fn==dkdv)assert(!memcmp(b,expected,sizeof b));
        }
      }
    }
    """)
    cpp = tmp_path / "mask.cpp"
    cpp.write_text("#include <initializer_list>\n" + "\n".join(source))
    out = tmp_path / "mask"
    subprocess.run(["c++", "-O3", "-std=c++17", cpp, "-o", out],check=True)
    subprocess.run([out],check=True)
