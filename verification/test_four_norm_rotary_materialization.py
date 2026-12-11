from types import SimpleNamespace

import pytest

from tt_finetune.runtime import execution_runtime
from tt_finetune.runtime.dense_four_norm_profile import DenseFourNormCompiledProfile
from tt_finetune.runtime.dense_four_norm_rotary_materialization import bind_four_norm_rotary_placement
from tt_finetune.runtime.compiled_fp32_rotary_materialization import (
    SAFE_BRANCH_CONTRACT,
    bind_dense_fp32_rotary_placement,
)


@pytest.mark.parametrize("device_constant", [False, True])
def test_four_norm_rotary_uses_the_selected_initializer_once(monkeypatch, device_constant):
    width = 256
    sequence = 1056
    descriptor = SimpleNamespace(rope=SimpleNamespace(rotary_dimension=width), hidden_size=2304)
    canonical = SimpleNamespace(architecture=descriptor, mapping=SimpleNamespace(decoder_path="model"))
    profile = DenseFourNormCompiledProfile.__new__(DenseFourNormCompiledProfile)
    profile.canonical = canonical
    profile.sequence_buckets = (sequence,)
    profile.batch_size = 1
    memory = dict(contract="four_boundary_softcap_physical_update_loss_retained_caches_v1",
                  physical_sequence_buckets=[sequence], physical_batch_size=1,
                  device_budget_unchanged=True, estimated_device_bytes=3_000_000_000,
                  budget_bytes=30_000_000_000)
    rotary = object()
    monkeypatch.setattr(execution_runtime, "_rotary_owner", lambda model, decoder_path: rotary)

    def previous(tokens):
        return "eager", tokens

    def device_tables(tokens):
        return "device", tokens

    device_tables.compiled_frozen_rotary_provenance = {"contract": "test-device"}
    calls = []

    def materialize(owner, previous_tables, **kwargs):
        assert owner is rotary and previous_tables is previous
        calls.append(kwargs)
        return device_tables

    options = {"enable_const_eval_on_cpu": not device_constant}
    selected, audit = bind_four_norm_rotary_placement(
        object(), canonical, previous, profile, device="xla:0",
        compile_options=options, memory_admission=memory, materialize=materialize,
    )

    assert selected(32) == ("eager", 32)
    if device_constant:
        assert calls == [dict(descriptor=descriptor, sequence_buckets=(sequence,),
                              batch_size=1, compile_options=options)]
        assert selected(sequence) == ("device", sequence)
        assert audit["dense_four_norm_frozen_rotary_factory"] == {"contract": "test-device"}
    else:
        assert not calls
        assert selected is previous


def test_symbolic_branch_rotary_requires_the_leased_initializer(monkeypatch):
    from tt_finetune.runtime import segmented_resident_engine

    rotary = object()
    canonical = SimpleNamespace(architecture=SimpleNamespace(head_dimension=64, hidden_size=256),
                                mapping=SimpleNamespace(decoder_path="model"))
    monkeypatch.setattr(execution_runtime, "_rotary_owner", lambda *_: rotary)
    monkeypatch.setattr(segmented_resident_engine, "building_symbolic_streamed_graph", lambda: True)
    options = {"enable_const_eval_on_cpu": False}
    memory = dict(numerical_engine_contract=SAFE_BRANCH_CONTRACT, physical_sequence_buckets=[160],
                  physical_batch_size=2, estimated_device_bytes=3_000_000_000,
                  budget_bytes=30_000_000_000, runtime_reserve_bytes=1 << 30)

    def previous(tokens):
        return tokens

    def frozen(tokens):
        return tokens

    frozen.compiled_frozen_rotary_provenance = {"contract": "test-leased-fp32"}
    calls = []

    def materialize(owner, previous_tables, **kwargs):
        assert owner is rotary and previous_tables is previous
        calls.append(kwargs)
        return frozen

    request = dict(device="xla:0", numerical_contract=SAFE_BRANCH_CONTRACT, compile_options=options,
                   sequence_buckets=(160,), memory_admission=memory, batch_size=2)
    with pytest.raises(ValueError, match="leased frozen initializer"):
        bind_dense_fp32_rotary_placement(object(), canonical, previous, previous, **request)

    selected, audit = bind_dense_fp32_rotary_placement(object(), canonical, previous, previous,
                                                     materializer=materialize, **request)
    assert selected is frozen
    assert calls == [dict(descriptor=canonical.architecture, sequence_buckets=(160,),
                          batch_size=2, compile_options=options)]
    assert audit["dense_frozen_rotary_factory"] == frozen.compiled_frozen_rotary_provenance
def test_observed_shared_bf16_position_keeps_forward_and_adjoint_words():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import GraniteConfig, GraniteForCausalLM
    from transformers.models.granite.modeling_granite import apply_rotary_pos_emb

    from tt_finetune.runtime.dense_executor import dense_rotary_provider
    from tt_finetune.runtime.dense_scaled_pre_norm_layer import DenseScaledPreNormLayer
    from tt_finetune.runtime.dense_sequential_rms_state import bind_sequential_rms_state
    from tt_finetune.runtime.dense_state import collect_dense_state

    config = GraniteConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=128, attention_multiplier=0.015625,
        residual_multiplier=0.22, logits_scaling=8.0, embedding_multiplier=12.0)
    model = get_peft_model(GraniteForCausalLM(config),
                           LoraConfig(r=8, lora_alpha=8, target_modules="all-linear")).bfloat16()
    state, _ = bind_sequential_rms_state(model, collect_dense_state(model))
    cosine, sine = dense_rotary_provider(model, state)(32)
    layer = DenseScaledPreNormLayer.from_model(model, state, layer=0, tokens=32, device="cpu",
                                               cosine=cosine, sine=sine)
    attention = layer.logical_head_attention
    generator = torch.Generator().manual_seed(43)
    q = torch.randn((32, 4 * 64), generator=generator, dtype=torch.bfloat16)
    k = torch.randn((32, 2 * 64), generator=generator, dtype=torch.bfloat16)
    q[0, :2] = torch.tensor([0.0, -0.0], dtype=q.dtype)
    k[0, :2] = torch.tensor([-0.0, 0.0], dtype=k.dtype)
    q.requires_grad_()
    k.requires_grad_()
    qr, kr = apply_rotary_pos_emb(
        q.reshape(1, 32, 4, 64).transpose(1, 2),
        k.reshape(1, 32, 2, 64).transpose(1, 2), cosine, sine)
    dq = torch.randn(qr.shape, generator=generator, dtype=torch.bfloat16)
    dk = torch.randn(kr.shape, generator=generator, dtype=torch.bfloat16)
    ref_q, ref_k = torch.autograd.grad((qr, kr), (q, k), (dq, dk))

    for owner, matrix, expected, gradient, expected_gradient in (
        (attention.query_position, q, qr, dq, ref_q),
        (attention.key_position, k, kr, dk, ref_k),
    ):
        actual = owner.forward(matrix, name="forward")
        actual_gradient = owner.backward(gradient, name="backward")
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
        assert torch.equal(actual_gradient.contiguous().view(torch.int16),
                           expected_gradient.contiguous().view(torch.int16))


@pytest.mark.parametrize("window,decline", [
    (None, "qualified ordinary training adjoint"),
    (64, "actual local-attention mask"),
])
def test_sequential_rms_observes_norm_and_fused_projections_before_attention_admission(window, decline):
    from peft import LoraConfig, get_peft_model
    from transformers import Phi3Config, Phi3ForCausalLM

    from tt_finetune.runtime.dense_executor import dense_rotary_provider
    from tt_finetune.runtime.dense_ordinary_layer import DenseOrdinaryLayer
    from tt_finetune.runtime.dense_sequential_rms_state import bind_sequential_rms_state
    from tt_finetune.runtime.dense_state import collect_dense_state
    from tt_finetune.runtime.dense_unscaled_rms_block import DenseUnscaledRMSBlockContract

    config = Phi3Config(hidden_size=384, intermediate_size=768, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, sliding_window=window)
    config._attn_implementation = "sdpa"
    model = get_peft_model(Phi3ForCausalLM(config),
                           LoraConfig(r=8, lora_alpha=8, target_modules="all-linear")).bfloat16()
    state, (residual,) = bind_sequential_rms_state(model, collect_dense_state(model))
    assert isinstance(residual, DenseUnscaledRMSBlockContract)
    assert all(norm.native_caller is not None for norm in
               (state.layers[0].input_norm, state.layers[0].post_norm, state.final_norm))
    assert state.architecture.attention_window == window
    bindings = DenseOrdinaryLayer.observe_numerical_bindings(model, state, layer=0, tokens=32)
    assert bindings.block == residual
    assert bindings.fused_qkv.head_dimension == 96
    assert bindings.fused_mlp is not None
    cosine, sine = dense_rotary_provider(model, state)(32)
    with pytest.raises(NotImplementedError, match=decline):
        DenseOrdinaryLayer.from_model(model, state, layer=0, tokens=32, device="cpu",
                                      cosine=cosine, sine=sine)
