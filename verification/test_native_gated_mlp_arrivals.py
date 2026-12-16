import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import GraniteConfig, GraniteForCausalLM

from tt_finetune.runtime.dense_gated_mlp import DenseGatedMLP
from tt_finetune.runtime.dense_state import collect_dense_state


@pytest.mark.parametrize('seed', (37, 59))
def test_gated_pre_norm_replays_actual_bf16_projection_arrivals(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = GraniteConfig(
            hidden_size=256, intermediate_size=512, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
            residual_multiplier=0.22, attention_multiplier=0.015625,
        )
        model = get_peft_model(
            GraniteForCausalLM(config),
            LoraConfig(r=39, lora_alpha=39, target_modules='all-linear'),
        ).bfloat16().train()
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in parameters.items():
                if 'lora_B' in name:
                    value.normal_(std=0.02)
        original = model.base_model.model.model.layers[0].mlp
        hidden = torch.randn(1, 32, 256, dtype=torch.bfloat16, requires_grad=True)
        top = torch.randn_like(hidden)

    expected = original(hidden)
    expected.backward(top)
    owner = DenseGatedMLP(collect_dense_state(model), layer=0, tokens=32, device='cpu')
    owner.refresh(parameters)
    physical_hidden, physical_top = (value.detach().reshape(32, 256) for value in (hidden, top))

    def words(value):
        return value.detach().reshape(-1).contiguous().view(torch.int16)

    legacy_output = owner.forward(physical_hidden)
    legacy_dx, legacy_named = owner.backward(physical_top)
    ordered_output = owner.forward(physical_hidden)
    ordered_dx, ordered_named = owner.backward(physical_top, adapter_gradient_first=True)

    assert torch.equal(words(expected), words(legacy_output))
    assert torch.equal(words(expected), words(ordered_output))
    assert not torch.equal(words(hidden.grad), words(legacy_dx))
    assert torch.equal(words(hidden.grad), words(ordered_dx))
    assert ordered_named.keys() == legacy_named.keys()
    for name in ordered_named:
        assert torch.equal(words(parameters[name].grad), words(ordered_named[name]))
        assert torch.equal(words(legacy_named[name]), words(ordered_named[name]))
