from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import XGLMConfig, XGLMForCausalLM

from tt_finetune.kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan
from tt_finetune.kernels.tt_lang_two_axis_canonical_bf16_softmax import CanonicalBF16SoftmaxAttentionPlan
from tt_finetune.runtime.dense_dropout import DenseDropoutController
from tt_finetune.runtime.dense_eager_layer_attention import DenseEagerLayerAttention
from tt_finetune.runtime.dense_ordinary_layer import DenseOrdinaryLayer
from tt_finetune.runtime.dense_projection import DenseDestinations
from tt_finetune.runtime.dense_state import collect_dense_state
from tt_finetune.runtime.dense_two_axis_bf16_softmax_eager_attention import CanonicalBF16SoftmaxDropoutTwoAxisAttention
from tt_finetune.runtime.public_attention_memory_policy import public_native_attention_memory_scope


def test_observed_finite_floor_composes_with_stochastic_bf16_softmax():
    config = XGLMConfig(vocab_size=512, d_model=256, ffn_dim=256, num_layers=1,
                        attention_heads=2, attention_dropout=0.1)
    model = get_peft_model(XGLMForCausalLM(config), LoraConfig(r=8, lora_alpha=8, target_modules="all-linear"))
    model = model.bfloat16()
    dropout = DenseDropoutController(seed=15)
    observed = DenseOrdinaryLayer.observe_numerical_bindings(
        model, collect_dense_state(model), layer=0, tokens=64, dropout_controller=dropout,
    )
    with public_native_attention_memory_scope(SimpleNamespace(use_tt=True, lora_backend="native_experimental")):
        attention = DenseEagerLayerAttention(
            query_heads=2, kv_heads=2, dimension=128, tokens=64,
            contract=observed.attention, mask_contract=observed.mask,
            destinations=DenseDestinations("xla:0", namespace=11),
            device="xla:0", dropout_controller=dropout,
        ).owner

    assert type(attention) is CanonicalBF16SoftmaxDropoutTwoAxisAttention
    for plan in (attention.forward_plan, attention.correction_plan, *attention.backward_plans.values()):
        assert plan.score_mask_operation == "additive_maximum"
        control = CanonicalBF16SoftmaxAttentionPlan(plan.parent, plan.score_operations)
        compact = CompactAttentionMaskPlan(plan).program()
        assert compact["cb_configs"] == control.program()["cb_configs"]
        reader, compute, _ = (kernel["cpp_source"] for kernel in compact["kernels"])
        assert "?0u:65407u;" in reader
        assert "compact_query_segment[row%32]==compact_key_segment[col%32]" in reader
        assert "binary_max_tile(0,1,0)" in compute
        if plan.phase in ("dq", "dkdv"):
            assert "retained_mask" not in reader
            assert compute.count("cb_push_back(23,1)") == compute.count("cb_pop_front(23,1)") == 1
            assert "eq_binary_tile(1,2,3)" in compute and "lt_binary_tile(1,2,3)" in compute


def test_direct_splitmix_tape_uses_the_same_mask_and_probability_words():
    from tt_finetune.runtime.dense_dropout import DenseDropoutFrame, DenseDropoutSite, RNG_CONTRACT
    from tt_finetune.runtime.dense_splitmix_dropout_tiles import SplitMixTileGeometry
    from tt_finetune.runtime.native_splitmix_inputs import (
        DIRECT_CONTRACT, attach_auxiliary, direct_splitmix_port_specs,
    )

    residual = DenseDropoutSite("layer.residual", 0.1)
    probability = DenseDropoutSite("layer.attention.probability", 0.2)
    geometry = SplitMixTileGeometry((128, 64))
    document = {
        "contract": DIRECT_CONTRACT,
        "identity": dict(seed=7, rng_contract=RNG_CONTRACT, physical_sequence_buckets=[64],
                         microstep_contract="optimizer-step-b1-no-accumulation-v1",
                         sites=[residual.provenance(), probability.provenance()]),
        "matrix_shape": [64, 32],
        "ordered_site_slices": [[0, 0], [0, 32]],
        "ordered_probability_metadata": [[1, *geometry.full_shape]],
        "verified_compiled_updates": 2,
        "bytes_per_update": 8192,
    }
    program = dict(geometry={"B": 1, "S": 64}, original_splitmix_inputs=document)
    specs = direct_splitmix_port_specs(document)
    active = SimpleNamespace(ports=[
        (role, spec["data_type_enum"], spec["itemsize"], spec["shape"], spec["stride"], spec["bytes"])
        for role, spec in specs.items()
    ])
    tape = attach_auxiliary(program, lambda _: {})
    prepared = []
    for update in (13, 14):
        frame = DenseDropoutFrame(7, update)
        value = tape.for_update(None, active, optimizer_update=update, microbatch_index=0)
        tile = value["splitmix_probability_000000"]
        assert tile.dtype == torch.int32
        assert torch.equal(tile, geometry.metadata(frame, probability, row_start=0, column_start=0))
        for index, row in enumerate((0, 32)):
            assert torch.equal(value[f"splitmix_mask_{index:06d}"],
                               frame.binary_mask(residual, full_shape=(64, 32), row_start=row, rows=32))
        prepared.append(tile)
    assert not torch.equal(*prepared)
    with pytest.raises(ValueError, match="stochastic ABI"):
        tape.for_update(None, SimpleNamespace(ports=active.ports[:-1]), optimizer_update=13, microbatch_index=0)
