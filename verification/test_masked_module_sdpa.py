import unittest

import torch

from tt_finetune.runtime.dense_masked_module_sdpa import (
    MaskedModuleFrame, MaskedModuleGeometry, module_masked_sdpa_forward, module_masked_sdpa_backward,
)
from tt_finetune.runtime.interleaved_dram import tiled_interleaved_dram_bytes


class MaskedModuleTests(unittest.TestCase):
    def test_explicit_repeat_owner_reservations_follow_graph(self):
        geo=MaskedModuleGeometry(1,32,8,1568,64,1,"repeat_kv")
        info=geo.visible_workspace(bank_count=8,alignment_bytes=64)
        score=tiled_interleaved_dram_bytes((1,32,1568,1568),torch.float32,bank_count=8,alignment_bytes=64)
        self.assertEqual(info["probability_clone_bytes"],2*score)
        self.assertEqual(info["destination_bytes"]["0.0.dp"],score)
        self.assertEqual(info["destination_bytes"]["0.0.p"],score)
        self.assertEqual(info["destination_bytes"]["group.k"],info["destination_bytes"]["group.v"])
        self.assertFalse(info["full_device_admission"])

    def test_shared_mask_and_per_head_masks_keep_distinct_bindings(self):
        shared=MaskedModuleGeometry(1,32,32,2144,96,1,"mha")
        self.assertEqual(shared.physical_head_group,32)
        full=MaskedModuleGeometry(3,32,32,800,64,32,"mha")
        self.assertEqual(full.physical_head_group,32)
        names=[name for name,_,_ in full.destination_specs()]
        self.assertEqual(len(names),3*6)
        self.assertEqual(len(names),len(set(names)))
        self.assertNotIn("group.k",names)
        self.assertIn("2.0.p",names)
        by_name={name:shape for name,shape,_ in full.destination_specs()}
        self.assertEqual(by_name["2.0.p"],(1,32,800,800))
        info=full.visible_workspace(bank_count=8,alignment_bytes=64)
        self.assertEqual(info["physical_mask_bytes"],3*32*800*800*2)
        self.assertEqual(info["probability_clone_bytes"],2*32*800*800*4)

    def test_reject_partial_head_mask_before_ttl_compilation(self):
        from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability
        for heads in (0, 2, 16, True):
            with self.assertRaisesRegex(ValueError,"Probability mask"):
                build_compiled_probability(heads=8,tokens=128,head_dimension=64,mask_heads=heads)

    def test_actual_model_binds_mask_and_compact_head_order(self):
        from transformers import GraniteConfig
        from transformers.models.granite.modeling_granite import GraniteAttention
        from tt_finetune.runtime.dense_attention_semantics import observe_attention_execution_contract

        config=GraniteConfig(hidden_size=256,num_attention_heads=4,num_key_value_heads=2,
                            attention_multiplier=1/64,attention_dropout=0.0)
        config._attn_implementation="sdpa"
        with torch.device("meta"):
            attention=GraniteAttention(config,layer_idx=0)
        mask=torch.tensor([[[[True,False],[True,False]]]])
        options=dict(projection_attributes={"q":"q_proj","k":"k_proj","v":"v_proj"},
                     query_heads=4,kv_heads=2,head_dimension=64,hidden_dimension=256,rotary_dimension=64,
                     probe_attention_mask=mask,require_original_boolean_mask=True)
        contract=observe_attention_execution_contract(attention,**options)
        call=dict(contract.sdpa_source_call)
        self.assertEqual(contract.score_scale,1/64)
        self.assertEqual(call["observed_kv_mode"],"repeat_kv")
        self.assertTrue(call["original_boolean_mask_operand"])
        self.assertFalse(call["is_causal"])
        from dataclasses import replace
        from tt_finetune.runtime.dense_frozen_block_inputs import DenseFrozenBlockInputPlan,_words_sha256
        frame=torch.ones((1,32),dtype=torch.int64)
        matrix=torch.ones((1,1,32,32),dtype=torch.bool).tril()
        def plan(words):
            return DenseFrozenBlockInputPlan(32,"test-producer",((_words_sha256(words),words),),
                ((0,(("attention_mask",("table",0)),)),),frame_mask_sha256=_words_sha256(frame))
        shape=MaskedModuleGeometry(1,4,2,32,64,1,"repeat_kv")
        common=dict(frame=frame,layer=0,geometry=shape,execution_contract=contract,device="cpu")
        with self.assertRaisesRegex(ValueError,"requires XLA"):
            MaskedModuleFrame.from_block_inputs(plan(matrix),**common)
        matrix[:,:,3]=False
        with self.assertRaisesRegex(ValueError,"empty query row"):
            MaskedModuleFrame.from_block_inputs(plan(matrix),**common)
        with self.assertRaisesRegex(ValueError,"exact prepared"):
            MaskedModuleFrame.from_block_inputs(plan(matrix),**dict(common,frame=torch.zeros_like(frame)))
        other=replace(contract,sdpa_source_call=tuple((key,"mha" if key=="observed_kv_mode" else value)
                                                       for key,value in contract.sdpa_source_call))
        with self.assertRaisesRegex(ValueError,"did not bind"):
            MaskedModuleFrame.from_block_inputs(plan(matrix),**dict(common,execution_contract=other))

    def test_reject_unobserved_geometry_and_cpu_selection(self):
        for args in [(1,4,1,128,64,1,"mha"),(1,4,1,128,64,2,"repeat_kv"),
                     (1,4,1,127,64,1,"repeat_kv"),(1,4,1,128,64,1,"enable_gqa")]:
            with self.assertRaises(ValueError):
                MaskedModuleGeometry(*args)
        q=torch.zeros((1,2,32,64),dtype=torch.bfloat16)
        mask=torch.ones((1,1,32,32),dtype=torch.bool)
        with self.assertRaisesRegex(ValueError,"XLA BF16"):
            module_masked_sdpa_forward(q,q,q,mask,scale=0.125,gqa_mode="mha")
        with self.assertRaisesRegex(ValueError,"XLA BF16"):
            module_masked_sdpa_backward(q,q,q,q,mask,scale=0.125,gqa_mode="mha",
                                       prefix="gradient",destinations=None)


if __name__=="__main__":
    unittest.main()
