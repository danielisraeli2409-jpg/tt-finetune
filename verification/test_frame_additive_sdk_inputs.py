import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import FalconConfig, FalconForCausalLM

from tt_finetune.runtime.dense_frozen_block_inputs import observe_dense_frozen_block_inputs
from tt_finetune.runtime.dense_module_sdk_forward import module_sdk_attention_inputs
from tt_finetune.runtime.dense_state import collect_dense_state


def test_head_bias_uses_the_actual_padded_frame_and_shared_native_sdpa_binding():
    config = FalconConfig(hidden_size=128, num_attention_heads=2, num_hidden_layers=2, vocab_size=32,
                         alibi=True, multi_query=False, parallel_attn=False, bias=True,
                         attention_dropout=0.0, hidden_dropout=0.0, attn_implementation="sdpa")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8847)
        model = get_peft_model(FalconForCausalLM(config), LoraConfig(r=4, target_modules="all-linear")).bfloat16()
    canonical = collect_dense_state(model)
    frame = (torch.arange(32)[None, :] < torch.tensor([32, 27, 19])[:, None]).long()
    plan = observe_dense_frozen_block_inputs(model, canonical, tokens=32, batch_size=3, attention_mask=frame,
                                           observed_arguments=("attention_mask",))
    bias = plan.argument(0, "attention_mask", attention_mask=frame)
    assert plan.argument(1, "attention_mask", attention_mask=frame) is bias
    assert bias.shape == (3, 2, 32, 32) and bias.dtype == torch.bfloat16
    assert bias[1, 0, -1, 26] != bias[1, 1, -1, 26]
    assert torch.all(bias[1, :, -1, 27:] == torch.finfo(torch.bfloat16).min)

    actual = {}

    def observe_call(module, args, kwargs):
        actual["mask"] = kwargs["attention_mask"]

    layer = model.get_submodule(canonical.mapping.layers[0].path)
    with layer.self_attention.register_forward_pre_hook(observe_call, with_kwargs=True), torch.no_grad():
        model(input_ids=torch.zeros_like(frame), attention_mask=frame, use_cache=False)
    assert torch.equal(bias.view(torch.int16), actual["mask"].view(torch.int16))
    plan.validate_integrity(attention_mask=frame.clone())
    with pytest.raises(ValueError, match="exact prepared"):
        plan.argument(0, "attention_mask", attention_mask=frame.roll(1, 1))
    with pytest.raises(ValueError, match="exact prepared"):
        plan.validate_integrity()
    with pytest.raises(KeyError):
        plan.argument(0, "position_embeddings", attention_mask=frame)
    gen = torch.Generator().manual_seed(926)
    heads = tuple(torch.randn(3, 2, 32, 64, dtype=torch.bfloat16, generator=gen) for _ in range(3))
    bound = module_sdk_attention_inputs(*heads, bias, gqa_mode="mha")
    assert all(a is b for a, b in zip(bound, (*heads, bias), strict=True))
    for wrong in (bias[:1], bias[..., :1], bias[:, :1].expand(-1, 3, -1, -1), bias.bool(), bias.float()):
        with pytest.raises(ValueError, match="explicit-mask"):
            module_sdk_attention_inputs(*heads, wrong, gqa_mode="mha")
