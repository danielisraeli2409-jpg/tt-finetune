from types import SimpleNamespace

import torch

from tt_finetune.runtime.dense_compiled_bf16_attention import _finite_causal_mask
from tt_finetune.runtime.dense_compiled_padded_bf16_attention import DenseCompiledPaddedBF16Attention
from tt_finetune.runtime.dense_compiled_prenorm_profile import CompiledTTPreNormDropoutController
from tt_finetune.runtime.dense_head_geometry import DenseHeadGeometry, DenseHeadTransport
from tt_finetune.runtime.dense_ordinary_layer import _AttentionContext
from tt_finetune.runtime.dense_projection import DenseDestinations
from tt_finetune.runtime.physical_memory_policy import allocator_driven_training_scope, bind_allocator_observation


def test_probability_storage_follows_measured_capacity():
    def plan(available):
        controller = CompiledTTPreNormDropoutController.__new__(CompiledTTPreNormDropoutController)
        controller.batch_size, controller.sequence_length = 3, 1952
        controller.layer_geometries = ((32, 64, 2048),) * 24
        controller.probability_checkpoint_plan = None
        with allocator_driven_training_scope():
            if available is not None:
                bind_allocator_observation(dict(available_bytes=available))
            controller.select_probability_checkpoint_storage(execution_reserved_bytes=1_073_741_824)
        return controller.probability_checkpoint_plan

    assert plan(None) is None
    assert plan(60_000_000_000) is None
    pressured = plan(34_217_131_008)
    assert pressured["retained_probability_descriptor_bytes"] == 52_673_642_496
    assert pressured["physical_fit_verified"] is False


def test_replaying_completed_probabilities_preserves_batched_forward_and_adjoint_words():
    batch, tokens, heads, dimension = 3, 32, 2, 32
    generator = torch.Generator().manual_seed(13)
    query, key, value, gradient = (
        torch.randn((batch, tokens, heads, dimension), generator=generator, dtype=torch.bfloat16)
        for _ in range(4)
    )
    value, gradient = value.transpose(1, 2), gradient.transpose(1, 2)

    # Use the real boundary and adjoint, substituting HOST matmul and identity
    # device retirement for a focused topology regression.
    def run(replay):
        owner = DenseCompiledPaddedBF16Attention.__new__(DenseCompiledPaddedBF16Attention)
        owner._set_probability_checkpoint_policy(replay)
        owner.query_geometry = DenseHeadGeometry.tiled(heads=heads, logical_dimension=dimension)
        owner.device, owner.scale = torch.device("cpu"), 1.0
        owner.plan, owner.tokens = SimpleNamespace(batch=batch), tokens
        owner.query_transport = owner.kv_transport = DenseHeadTransport(
            owner.query_geometry, tokens=owner.rows, device=owner.device,
            destinations=DenseDestinations(owner.device, namespace=1))
        owner.causal_mask = _finite_causal_mask(tokens)
        owner._retire = lambda *values: values
        owner.query_scale = lambda value, **_: value
        matmuls = []

        def matmul(left, right, *, role, transpose_a=False, transpose_b=False):
            matmuls.append(role)
            return (left.transpose(-2, -1) if transpose_a else left) @ (right.transpose(-2, -1) if transpose_b else right)

        owner._matmul = matmul
        context = _AttentionContext()
        output = owner.forward(context, query, key, value, owner.scale)
        assert len(context.saved_tensors) == (3 if replay else 5)
        return (output, *owner.backward(context, gradient)), matmuls

    retained, retained_matmuls = run(False)
    replayed, replayed_matmuls = run(True)
    assert retained_matmuls == ["qk", "pv", "dv", "dp", "dq", "dk"]
    assert replayed_matmuls == ["qk", "pv", "qk", "dv", "dp", "dq", "dk"]
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
               for a, b in zip(retained, replayed, strict=True))
