"""Single autograd owner for exact native SwiGLU LoRA MLP training."""

from __future__ import annotations

import torch

from .tt_lang_scalable_full_mlp_backward import (
    build_tt_lang_scalable_full_mlp_backward,
)
from .tt_lang_scalable_full_mlp_forward import (
    build_tt_lang_scalable_full_mlp_forward,
)


class NativeResidentFullMLPFunction(torch.autograd.Function):
    """Own gate/up forward and the complete seven-output MLP backward."""

    @staticmethod
    def forward(
        ctx,
        inputs,
        gate_weight,
        gate_a,
        gate_b,
        up_weight,
        up_a,
        up_b,
        gate_up_scale,
        gate_up_base_phase,
        stream_grouped_dh,
        down_weight,
        down_weight_t,
        down_a,
        down_b,
        down_scale,
        gate_forward_arena,
        up_forward_arena,
        gate_forward_seed,
        up_forward_seed,
        product_forward_seed,
        down_forward_arena,
        forward_output_seed,
        gate_checkpoint_seed,
        up_checkpoint_seed,
        product_recompute_seed,
        activation_backward_seed,
        input_gradient_output,
        gate_a_gradient_output,
        gate_b_gradient_output,
        up_a_gradient_output,
        up_b_gradient_output,
        down_a_gradient_output,
        down_b_gradient_output,
        gate_rank_checkpoint_seed,
        up_rank_checkpoint_seed,
    ):
        tokens, hidden = inputs.shape
        intermediate = gate_weight.shape[0]
        logical_rank = int(gate_a.shape[0])
        physical_rank = ((logical_rank + 31) // 32) * 32
        forward_owner = build_tt_lang_scalable_full_mlp_forward(
            tokens=tokens,
            hidden_features=hidden,
            intermediate_features=intermediate,
            logical_rank=logical_rank,
            physical_rank=physical_rank,
            gate_up_scale=float(gate_up_scale),
            down_scale=float(down_scale),
        )
        (
            output,
            down_checkpoint,
            gate,
            up,
            gate_rank_checkpoint,
            up_rank_checkpoint,
        ) = forward_owner(
            inputs,
            gate_weight.transpose(0, 1).contiguous(), gate_a, gate_b,
            up_weight.transpose(0, 1).contiguous(), up_a, up_b,
            down_weight_t, down_a, down_b,
            gate_forward_arena,
            up_forward_arena,
            gate_forward_seed,
            up_forward_seed,
            product_forward_seed,
            forward_output_seed,
            down_forward_arena,
            gate_checkpoint_seed,
            up_checkpoint_seed,
            gate_rank_checkpoint_seed,
            up_rank_checkpoint_seed,
        )
        ctx.save_for_backward(
            inputs,
            gate,
            up,
            gate_weight,
            gate_a,
            gate_b,
            up_weight,
            up_a,
            up_b,
            down_weight,
            down_a,
            down_b,
            product_recompute_seed,
            down_checkpoint,
            gate_rank_checkpoint,
            up_rank_checkpoint,
            input_gradient_output,
            gate_a_gradient_output,
            gate_b_gradient_output,
            up_a_gradient_output,
            up_b_gradient_output,
            down_a_gradient_output,
            down_b_gradient_output,
        )
        ctx.gate_up_scale = float(gate_up_scale)
        ctx.down_scale = float(down_scale)
        ctx.stream_grouped_dh = bool(stream_grouped_dh)
        ctx.logical_rank = logical_rank
        ctx.physical_rank = physical_rank
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            inputs,
            gate,
            up,
            gate_weight,
            gate_a,
            gate_b,
            up_weight,
            up_a,
            up_b,
            down_weight,
            down_a,
            down_b,
            product_recompute_seed,
            down_checkpoint,
            gate_rank_checkpoint,
            up_rank_checkpoint,
            input_gradient_output,
            gate_a_gradient_output,
            gate_b_gradient_output,
            up_a_gradient_output,
            up_b_gradient_output,
            down_a_gradient_output,
            down_b_gradient_output,
        ) = ctx.saved_tensors
        tokens = inputs.shape[0]
        hidden = gate_weight.shape[1]
        intermediate = gate_weight.shape[0]
        operation = build_tt_lang_scalable_full_mlp_backward(
            tokens=tokens,
            hidden_features=hidden,
            intermediate_features=intermediate,
            logical_rank=ctx.logical_rank,
            physical_rank=ctx.physical_rank,
            down_scale=ctx.down_scale,
            gate_up_scale=ctx.gate_up_scale,
        )
        result = operation(
            inputs, gate, up, output_gradient, down_weight, down_a,
            down_b, gate_weight, gate_a, gate_b, up_weight, up_a, up_b,
            product_recompute_seed, down_checkpoint,
            gate_rank_checkpoint, up_rank_checkpoint,
            input_gradient_output, gate_a_gradient_output,
            gate_b_gradient_output, up_a_gradient_output,
            up_b_gradient_output, down_a_gradient_output,
            down_b_gradient_output,
        )
        (
            input_gradient,
            gate_a_gradient,
            gate_b_gradient,
            up_a_gradient,
            up_b_gradient,
            down_a_gradient,
            down_b_gradient,
        ) = result
        return (
            input_gradient,       # inputs
            None,                 # gate_weight
            gate_a_gradient,      # gate_a
            gate_b_gradient,      # gate_b
            None,                 # up_weight
            up_a_gradient,        # up_a
            up_b_gradient,        # up_b
            None,                 # gate_up_scale
            None,                 # gate_up_base_phase
            None,                 # stream_grouped_dh
            None,                 # down_weight
            None,                 # down_weight_t
            down_a_gradient,      # down_a
            down_b_gradient,      # down_b
            None,                 # down_scale
            None,                 # gate_forward_arena
            None,                 # up_forward_arena
            None,                 # gate_forward_seed
            None,                 # up_forward_seed
            None,                 # product_forward_seed
            None,                 # down_forward_arena
            None,                 # forward_output_seed
            None,                 # gate_checkpoint_seed
            None,                 # up_checkpoint_seed
            None,                 # product_recompute_seed
            None,                 # activation_backward_seed
            None,                 # input_gradient_output
            None,                 # gate_a_gradient_output
            None,                 # gate_b_gradient_output
            None,                 # up_a_gradient_output
            None,                 # up_b_gradient_output
            None,                 # down_a_gradient_output
            None,                 # down_b_gradient_output
            None,                 # gate_rank_checkpoint_seed
            None,                 # up_rank_checkpoint_seed
        )


def native_resident_full_mlp(
    inputs: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_a: torch.Tensor,
    gate_b: torch.Tensor,
    up_weight: torch.Tensor,
    up_a: torch.Tensor,
    up_b: torch.Tensor,
    gate_up_scale: float,
    gate_up_base_phase: int,
    stream_grouped_dh: bool,
    down_weight: torch.Tensor,
    down_weight_t: torch.Tensor,
    down_a: torch.Tensor,
    down_b: torch.Tensor,
    down_scale: float,
    gate_forward_arena: torch.Tensor,
    up_forward_arena: torch.Tensor,
    gate_forward_seed: torch.Tensor,
    up_forward_seed: torch.Tensor,
    product_forward_seed: torch.Tensor,
    down_forward_arena: torch.Tensor,
    forward_output_seed: torch.Tensor,
    gate_checkpoint_seed: torch.Tensor,
    up_checkpoint_seed: torch.Tensor,
    product_recompute_seed: torch.Tensor,
    activation_backward_seed: torch.Tensor,
    input_gradient_output: torch.Tensor,
    gate_a_gradient_output: torch.Tensor,
    gate_b_gradient_output: torch.Tensor,
    up_a_gradient_output: torch.Tensor,
    up_b_gradient_output: torch.Tensor,
    down_a_gradient_output: torch.Tensor,
    down_b_gradient_output: torch.Tensor,
    gate_rank_checkpoint_seed: torch.Tensor,
    up_rank_checkpoint_seed: torch.Tensor,
) -> torch.Tensor:
    return NativeResidentFullMLPFunction.apply(
        inputs,
        gate_weight,
        gate_a,
        gate_b,
        up_weight,
        up_a,
        up_b,
        float(gate_up_scale),
        int(gate_up_base_phase),
        bool(stream_grouped_dh),
        down_weight,
        down_weight_t,
        down_a,
        down_b,
        float(down_scale),
        gate_forward_arena,
        up_forward_arena,
        gate_forward_seed,
        up_forward_seed,
        product_forward_seed,
        down_forward_arena,
        forward_output_seed,
        gate_checkpoint_seed,
        up_checkpoint_seed,
        product_recompute_seed,
        activation_backward_seed,
        input_gradient_output,
        gate_a_gradient_output,
        gate_b_gradient_output,
        up_a_gradient_output,
        up_b_gradient_output,
        down_a_gradient_output,
        down_b_gradient_output,
        gate_rank_checkpoint_seed,
        up_rank_checkpoint_seed,
    )
