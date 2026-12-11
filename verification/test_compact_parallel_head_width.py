"""Exercise parallel-affine selection beyond the legacy head widths on HOST."""

from types import SimpleNamespace

import pytest
from peft import LoraConfig, get_peft_model
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from tt_finetune.runtime.dense_compiled_parallel_replay import CONTRACT
from tt_finetune.runtime.dense_executor import dense_rotary_provider, preflight_dense_layers
from tt_finetune.runtime.dense_numerical_contracts import (
    admit_compiled_parallel_memory,
    select_dense_numerical_contract,
)
from tt_finetune.runtime.dense_ordinary_layer import DenseOrdinaryLayer
from tt_finetune.runtime.dense_state import collect_dense_state
from tt_finetune.runtime.dense_two_axis_compiled_fp32_attention import POLICY_ENV
from tt_finetune.runtime.public_attention_memory_policy import public_native_attention_memory_scope


def test_tiled_parallel_heads_use_the_scoped_compact_owner(monkeypatch):
    monkeypatch.delenv(POLICY_ENV, raising=False)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(
        hidden_size=512, num_attention_heads=2, num_hidden_layers=1,
        intermediate_size=256, vocab_size=128, rotary_pct=0.25,
        use_parallel_residual=True, hidden_dropout=0.0, attention_dropout=0.0,
    ))
    model = get_peft_model(model, LoraConfig(r=48, lora_alpha=48, target_modules='all-linear')).bfloat16()
    state = collect_dense_state(model)
    rotary = dense_rotary_provider(model, state)
    contracts = preflight_dense_layers(model, state, rotary_provider=rotary)
    observed = DenseOrdinaryLayer.observe_numerical_bindings(
        model, state, layer=0, tokens=32, rotary_dtype=rotary(32)[0].dtype)
    assert observed.attention == contracts[0]
    assert observed.fused_qkv is not None
    options = dict(attention_contracts=contracts, sequence_buckets=(768,), device='xla', batch_size=2)

    assert select_dense_numerical_contract(state, **options).contract is None
    with public_native_attention_memory_scope(SimpleNamespace(use_tt=True, lora_backend='native_experimental')):
        selected = select_dense_numerical_contract(state, **options)
        assert selected.contract == CONTRACT
        assert selected.probability_workspace_bytes == 0
        budget = admit_compiled_parallel_memory(
            state, selected, base_estimated_device_bytes=1 << 20, budget_bytes=1 << 30,
        )
        assert budget['attention_workspaces'][768][0]['position_kind'] == 'aligned_partial_bf16'
        assert budget['quadratic_attention_storage_bytes'] == 0

    with pytest.raises(MemoryError):
        admit_compiled_parallel_memory(
            state, selected, base_estimated_device_bytes=1 << 20, budget_bytes=1 << 20,
        )
