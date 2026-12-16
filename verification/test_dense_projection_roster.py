"""HOST invariants for partially targeted, magnitude-bearing adapters."""

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from tt_finetune.architecture import grouped_lora_target_geometry
from tt_finetune.integration.streamed_public import plan_streamed_public_candidate
from tt_finetune.runtime.dense_executor import validate_dense_plan
from tt_finetune.runtime.dense_packed_state import pack_dense_adapters
from tt_finetune.runtime.dense_state import bind_dense_trainable_plan, collect_dense_state, frozen_projection_only
from tt_finetune.runtime.execution_planner import LoRATargetGeometry, plan_execution


@pytest.mark.parametrize("roles,rank", [(["q_proj", "v_proj"], 16), (["k_proj", "o_proj", "up_proj"], 9)])
def test_partial_dora_projection_roster(roles, rank):
    config = Qwen2Config(hidden_size=128, intermediate_size=256, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, vocab_size=256,
                         max_position_embeddings=512)
    model = get_peft_model(Qwen2ForCausalLM(config).bfloat16(),
                           LoraConfig(r=rank, lora_alpha=rank, target_modules=roles, use_dora=True),
                           autocast_adapter_dtype=False).bfloat16()
    declines = []
    request = SimpleNamespace(lora_backend="native_experimental", adapter_type="lora", lora_r=rank, batch_size=1, max_length=128)
    assert plan_streamed_public_candidate(model, request, declines=declines) is None
    assert "DoRA magnitude" in declines[-1][1]
    canonical = collect_dense_state(model, allow_projection_expressions=True)
    owned = [p for p in canonical.projections if not frozen_projection_only(p)]
    assert len(owned) == len(roles)
    assert all(p.logical_rank == rank and p.dora_magnitude is not None for p in owned)
    targets = grouped_lora_target_geometry(canonical.mapping, selected_paths=[p.path for p in owned])
    plan = plan_execution(canonical.architecture, rank=rank, batch_size=1, sequence_length=128,
                          lora_targets=tuple(LoRATargetGeometry(*t) for t in targets))
    bound = bind_dense_trainable_plan(canonical, plan)
    validate_dense_plan(canonical, bound)
    state = canonical.logical_state()
    assert bound.lora_parameter_count == sum(t.numel() for t in state.values())
    assert len(state) == len(roles) * 3
    packed = pack_dense_adapters(canonical, sequence_length=128)
    assert packed.shape.logical_ranks == (rank,) * len(roles)
    assert set(packed.logical_state()) == set(state)
    assert all(torch.equal(packed.logical_state()[k], v) for k, v in state.items())
    assert torch.equal(packed.pack_logical_gradients(state), packed.trainable_pages)
    frozen = next(p for p in canonical.projections if frozen_projection_only(p))
    frozen.frozen_source_module.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="rank"):
        validate_dense_plan(canonical, bound)
