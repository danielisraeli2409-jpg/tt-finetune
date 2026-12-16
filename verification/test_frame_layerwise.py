"""Exercise the actual frozen frame producer without checkpoints, compilation or training."""
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, FalconConfig, GraniteConfig, Phi3Config, MistralConfig, PhiConfig

from tt_finetune.runtime.dense_frame_layerwise import explicit_frame_semantics, frame_inputs
from tt_finetune.runtime.dense_state import collect_dense_state


def observed(config_type, **kwargs):
    config = config_type(num_hidden_layers=2, num_attention_heads=4, hidden_size=128,
                         intermediate_size=256, vocab_size=128, pad_token_id=0, bos_token_id=1,
                         eos_token_id=2, **kwargs)
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        model = get_peft_model(AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16),
                               LoraConfig(r=11, lora_alpha=11, target_modules="all-linear")).bfloat16().train()
    state = collect_dense_state(model)
    return model, state, explicit_frame_semantics(config, state.architecture)


@pytest.mark.parametrize("kind, factory, args, batch", [
    ("boolean_scaled", GraniteConfig, dict(num_key_value_heads=1, attention_multiplier=0.05,
                                           residual_multiplier=0.25), 1),
    ("boolean_window", Phi3Config, dict(num_key_value_heads=4, sliding_window=27), 1),
    ("boolean_window", MistralConfig, dict(num_key_value_heads=2, sliding_window=27), 1),
    ("additive_per_head", FalconConfig, dict(alibi=True, multi_query=False, parallel_attn=False), 3),
])
def test_original_frame_changes_with_validity_not_shape(kind, factory, args, batch):
    model, state, spec = observed(factory, **args)
    assert spec == kind
    keys = torch.ones(batch, 64, dtype=torch.long)
    keys[:, 55:] = 0
    original, inputs = frame_inputs(model, state, keys, spec)
    original.validate_integrity(attention_mask=keys)
    keys[0, 46:] = 0
    changed, fresh = frame_inputs(model, state, keys, spec)
    assert original.frame_mask_sha256 != changed.frame_mask_sha256
    assert not torch.equal(inputs["attention_mask"], fresh["attention_mask"])
    with pytest.raises(ValueError):
        original.validate_integrity(attention_mask=keys)
    if batch > 1:
        assert torch.equal(inputs["attention_mask"][1:], fresh["attention_mask"][1:])
    else:
        for a, b in zip(inputs["position_embeddings"], fresh["position_embeddings"], strict=True):
            assert torch.equal(a, b)


def test_frame_plan_installs_selected_affine_norm_without_replacing_parameters():
    from types import SimpleNamespace
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    from tt_finetune.runtime.dense_frame_layerwise import plan_frame_layers

    model, _, spec = observed(FalconConfig, alibi=True, multi_query=False, parallel_attn=False)
    before = {name: layer for name, layer in model.named_modules() if isinstance(layer, torch.nn.LayerNorm)}
    assert before
    cfg = SimpleNamespace(batch_size=3, max_length=63, use_tt=True, training_model_type="lora",
                          adapter_type="lora", dtype=torch.bfloat16, lora_r=11)
    _, admission = plan_frame_layers(model, cfg, dict(explicit_mask=spec, batch_size=3))
    assert admission.admitted
    for name, original in before.items():
        selected = model.get_submodule(name)
        assert isinstance(selected, StableLayerNorm)
        assert selected.weight is original.weight and selected.bias is original.bias
        assert selected.eps == original.eps


def test_vjp_partition_returns_go_to_the_original_worker_only():
    from contextvars import Context
    from tt_finetune.runtime import worker_fences as fences
    seen = []
    with fences.scope(seen.append):
        worker = fences.current_observer()
        def vjp():
            with fences.inherit_observer(worker):
                fences.observe_partition(1)
        Context().run(vjp)
        vjp()
        assert fences.current_observer() is worker
    assert seen == ["local-partition-return"] * 2
    assert fences.current_observer() is None
    with fences.scope(lambda _: None), pytest.raises(ValueError, match="different worker"):
        vjp()


def test_existing_full_causal_and_stochastic_contracts_keep_precedence():
    assert observed(GraniteConfig, num_key_value_heads=1, attention_multiplier=32 ** -0.5)[2] is None
    assert observed(Phi3Config, num_key_value_heads=4, sliding_window=27, attention_dropout=0.25)[2] is None
    assert observed(FalconConfig, alibi=False, multi_query=False, parallel_attn=False)[2] is None


def test_deterministic_parallel_batch_preserves_shared_partial_positions_and_distinct_key_masks():
    from types import SimpleNamespace
    from tt_finetune.runtime.dense_frame_layerwise import plan_frame_layers
    config = PhiConfig(num_hidden_layers=2, hidden_size=256, intermediate_size=512,
                       num_attention_heads=4, num_key_value_heads=4, partial_rotary_factor=0.5,
                       vocab_size=128, pad_token_id=0, bos_token_id=1, eos_token_id=2, resid_pdrop=0.0)
    config._attn_implementation = "sdpa"
    model = get_peft_model(AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16),
                           LoraConfig(r=11, lora_alpha=11, target_modules="all-linear")).bfloat16().train()
    state = collect_dense_state(model)
    spec = explicit_frame_semantics(config, state.architecture)
    assert spec == "boolean_causal"
    cfg = SimpleNamespace(batch_size=2, max_length=53, use_tt=True, training_model_type="lora",
                          adapter_type="lora", dtype=torch.bfloat16, lora_r=11)
    assert plan_frame_layers(model, cfg, dict(explicit_mask=spec, batch_size=2))[1].admitted
    keys = torch.ones(2, 64, dtype=torch.long)
    keys[0, 53:] = 0
    keys[1, 47:] = 0
    _, frame = frame_inputs(model, state, keys, spec)
    assert all(t.shape == (1, 64, 32) for t in frame["position_embeddings"])
    assert not torch.equal(*frame["attention_mask"])
    config.resid_pdrop = 0.1
    assert explicit_frame_semantics(config, state.architecture) is None
