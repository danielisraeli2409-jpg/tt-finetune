import pytest
import torch

from tt_finetune.runtime.dense_masked_module_sdpa import MaskedModuleGeometry
from tt_finetune.runtime.dense_windowed_module_sdpa import (
    WindowSDPAFrame, _WindowedModulePort, verify_window_frame,
)


@pytest.mark.parametrize("window", [17, 64, 127])
def test_real_windowed_module_caller_and_physical_frame(window):
    from transformers import Phi3Config
    from transformers.models.phi3.modeling_phi3 import Phi3Attention, create_sliding_window_causal_mask
    from tt_finetune.runtime.dense_projection import DenseDestinations

    geometry = MaskedModuleGeometry(1, 2, 2, 64, 96, 1, "mha")
    config = Phi3Config(hidden_size=192, num_attention_heads=2, num_key_value_heads=2,
                        intermediate_size=384, num_hidden_layers=1, sliding_window=window)
    config._attn_implementation = "sdpa"
    module = Phi3Attention(config, layer_idx=0).bfloat16()
    pos = torch.arange(64)
    rows = (pos < 57).long()[None]
    hidden = torch.zeros(1, 64, 192, dtype=torch.bfloat16)
    mask = create_sliding_window_causal_mask(config=config, input_embeds=hidden, attention_mask=rows,
                     cache_position=pos, past_key_values=None, position_ids=pos[None])
    assert verify_window_frame(mask, rows, window=window) is mask
    corrupted = mask.clone()
    corrupted[0, 0, 63, 57] = True
    with pytest.raises(ValueError, match="physical sliding"):
        verify_window_frame(corrupted, rows, window=window)
    with pytest.raises(ValueError, match="accelerator"):
        WindowSDPAFrame.from_host(mask, rows, window=window, device="cpu")
    scope = _WindowedModulePort(mask=mask, geometry=geometry, scale=module.scaling,
                                destinations=DenseDestinations("cpu", namespace=17), prefix="masked")
    tables = (torch.ones(1, 64, 96, dtype=torch.bfloat16), torch.zeros(1, 64, 96, dtype=torch.bfloat16))
    with scope, pytest.raises(ValueError, match="XLA BF16 operands"):
        module(hidden, tables, attention_mask=mask)
    with scope, pytest.raises(ValueError, match="unchanged input mask"):
        module(hidden, tables, attention_mask=mask.clone())


def test_distinct_slices_preserve_original_projection_adjoint():
    from tt_finetune.runtime.dense_qkv import FusedQKVLayout

    layout = FusedQKVLayout("concat_qkv", 2, 2, 96)
    fused = torch.ones(1, 32, 576, dtype=torch.bfloat16, requires_grad=True)
    parts = (fused[..., :192], fused[..., 192:384], fused[..., 384:])
    gradients = tuple(torch.full_like(v, -0.) for v in parts)
    actual, = torch.autograd.grad(parts, fused, gradients)
    stored = layout.join(*(v.reshape(1, 32, 2, 96) for v in gradients))
    assert torch.signbit(stored).all() and not torch.signbit(actual).any()


def test_observe_actual_fused_unscaled_rms_window_decoder():
    from peft import LoraConfig, get_peft_model
    from transformers import Phi3Config, Phi3ForCausalLM
    from tt_finetune.runtime.dense_sequential_rms_state import bind_sequential_rms_state
    from tt_finetune.runtime.dense_state import collect_dense_state
    from tt_finetune.runtime.dense_windowed_module_sdpa import WindowedDecoderBinding

    config = Phi3Config(hidden_size=384, intermediate_size=768, num_hidden_layers=1,
                        num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
                        bos_token_id=1, eos_token_id=2, pad_token_id=0, sliding_window=17)
    config._attn_implementation = "sdpa"
    model = get_peft_model(Phi3ForCausalLM(config),
                          LoraConfig(r=47, lora_alpha=47, target_modules="all-linear")).bfloat16()
    canonical, _ = bind_sequential_rms_state(model, collect_dense_state(model))
    result = WindowedDecoderBinding.observe(model, canonical, layer=0, tokens=64)
    assert result.window == 17 and result.geometry == MaskedModuleGeometry(1, 4, 4, 64, 96, 1, "mha")
    assert result.scale == 96**-.5


def test_projection_ports_preserve_real_original_fused_lora_gradients():
    from peft import LoraConfig, get_peft_model
    from transformers import Phi3Config, Phi3ForCausalLM
    from transformers.models.phi3.modeling_phi3 import create_sliding_window_causal_mask
    from tt_finetune.runtime.dense_projected_attention_ports import ProjectedAttentionPorts

    config = Phi3Config(hidden_size=192, intermediate_size=384, num_hidden_layers=1, num_attention_heads=2,
                        num_key_value_heads=2, vocab_size=128, bos_token_id=1, eos_token_id=2,
                        pad_token_id=0, sliding_window=17)
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(499173)
        model = get_peft_model(Phi3ForCausalLM(config),
                LoraConfig(r=47, lora_alpha=47, target_modules="all-linear")).bfloat16()
        attention = model.base_model.model.model.layers[0].self_attn
        trainable = tuple(p for p in attention.parameters() if p.requires_grad)
        assert len(trainable) == 4
        with torch.no_grad():
            for p in trainable:
                p.normal_(std=0.03)
        pos = torch.arange(32)[None]
        h = torch.randn(1, 32, 192, dtype=torch.bfloat16).requires_grad_()
        cos, sin = model.base_model.model.model.rotary_emb(h, pos)
        key = (pos < 27).long()
        mask = create_sliding_window_causal_mask(config=config, input_embeds=h, attention_mask=key,
                    cache_position=pos[0], past_key_values=None, position_ids=pos)
        dy = torch.randn_like(h)
        dy[..., ::11] = -0.
        expected, _ = attention(h, (cos,sin), attention_mask=mask)
        grads = torch.autograd.grad(expected, (h,*trainable),dy)
        def original_port(view, value):
            return view(value,(cos,sin),attention_mask=mask)
        ports = ProjectedAttentionPorts(attention,fused_attribute="qkv_proj",output_attribute="o_proj")
        actual = attention.o_proj(ports.run(h,attention.qkv_proj(h),execute=original_port))
        actual_grads = torch.autograd.grad(actual,(h,*trainable),dy)
        for a,b in zip((expected,*grads),(actual,*actual_grads),strict=True):
            assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
