"""Opt-in Transformers attention interface with one resident backward owner."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from tt_finetune.kernels.native_attention_autograd import (
    attach_resident_attention_backward,
)
from tt_finetune.kernels.native_composed_attention_autograd import (
    NativeComposedAttentionArena,
    NativeComposedAttentionArenaGroup,
    NativeStreamedComposedAttentionArena,
    make_native_composed_attention_arena,
    native_composed_attention,
)
from tt_finetune.kernels.native_qk_rmsnorm_autograd import (
    native_qk_rmsnorm,
)
from tt_finetune.kernels.native_qkv_projection_autograd import (
    attach_native_qkv_projection_backward,
)
from tt_finetune.kernels.native_full_attention_autograd import (
    attach_full_attention_backward,
    full_attention_qkv_projection_support_error,
    monolithic_output_attention_qkv_support_error,
    split_qkv_projection_support_error,
    split_qkv_projection_buffer_shapes,
)
from tt_finetune.kernels.native_full_attention_forward_autograd import (
    resident_full_attention_forward,
)
from tt_finetune.kernels.full_attention_forward_planner import (
    plan_full_attention_forward,
)
from tt_finetune.kernels.tt_lang_qkv_resident_backward import (
    qkv_resident_backward_arena_shape,
    select_qkv_resident_backward_schedule,
)
from tt_finetune.kernels.tt_lang_output_attention_resident_backward import (
    full_attention_backward_arena_shape,
    output_attention_arena_shape,
    output_attention_support_error,
)
from tt_finetune.runtime.peft_scaling import validated_module_lora_scale


ATTENTION_INTERFACE_NAME = "tt_resident_attention_backward"
_ATTENTION_ARENA_NONCES = itertools.count(512)


def _attention_arena_nonce(code: int) -> float:
    """Return a unique exactly representable negative BF16 graph identity."""

    exponent, mantissa = divmod(code, 128)
    return -math.ldexp(1.0 + mantissa / 128.0, exponent)


def _repeat_kv(hidden_states: torch.Tensor, groups: int) -> torch.Tensor:
    batch, kv_heads, sequence, head_dim = hidden_states.shape
    if groups == 1:
        return hidden_states
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, kv_heads, groups, sequence, head_dim)
        .reshape(batch, kv_heads * groups, sequence, head_dim)
    )


def _exact_eager_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **_kwargs,
):
    groups = int(module.num_key_value_groups)
    expanded_key = _repeat_kv(key, groups)
    expanded_value = _repeat_kv(value, groups)
    probability = torch.matmul(query, expanded_key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        probability = probability + attention_mask[
            :, :, :, : expanded_key.shape[-2]
        ]
    probability_fp32 = F.softmax(
        probability, dim=-1, dtype=torch.float32
    )
    probability = probability_fp32.to(query.dtype)
    probability = F.dropout(
        probability, p=dropout, training=module.training
    )
    head_output = torch.matmul(probability, expanded_value)

    supported = (
        bool(getattr(module, "_tt_resident_attention_enabled", False))
        and query.dtype in {torch.float32, torch.bfloat16}
        and query.shape[0] == 1
        and query.shape[-2] == 128
        and query.shape[-1] % 32 == 0
        and query.shape[1] % key.shape[1] == 0
        and (
            (query.shape[1] // key.shape[1]) % 2 == 1
            or bool(
                getattr(
                    module,
                    "_tt_resident_output_attention_enabled",
                    False,
                )
            )
        )
        and query.shape[1] * 4 + key.shape[1] * 4 <= 110
        and float(dropout) == 0.0
    )
    if supported and bool(
        getattr(module, "_tt_resident_attention_block_enabled", False)
    ):
        # The outer module wrapper owns o_proj and the projection tails. Keep
        # the exact forward tensors private until o_proj has produced the
        # final module output; do not attach the smaller core-only owner.
        module._tt_pending_full_attention = (
            probability_fp32,
            query,
            key,
            value,
            head_output.transpose(1, 2).contiguous(),
        )
    elif supported:
        arena = module._tt_resident_attention_gradient_arena
        head_output = attach_resident_attention_backward(
            head_output,
            probability_fp32,
            query,
            key,
            value,
            scale=float(scaling),
            gradient_arena=arena,
            resident_backward=bool(
                getattr(module, "_tt_resident_attention_native", True)
            ),
        )
    return head_output.transpose(1, 2).contiguous(), probability


def _attention_adapter_parts(
    projection: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Return frozen weight and one ordinary PEFT adapter, allowing bias."""

    active = getattr(projection, "active_adapter", "default")
    if not isinstance(active, str):
        active = tuple(active)
        if len(active) != 1:
            raise ValueError("full attention owner requires one adapter")
        active = active[0]
    try:
        weight = projection.base_layer.weight
        lora_a = projection.lora_A[active].weight
        lora_b = projection.lora_B[active].weight
        scale = validated_module_lora_scale(projection, active)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("attention projection is not a PEFT LoRA linear") from error
    dropout = projection.lora_dropout[active]
    if float(getattr(dropout, "p", 0.0)) != 0.0:
        raise ValueError("full attention owner requires zero LoRA dropout")
    use_dora = getattr(projection, "use_dora", {})
    if bool(use_dora.get(active, False)):
        raise ValueError("full attention owner does not support DoRA")
    return weight, lora_a, lora_b, scale


def _attention_active_adapter(projection: nn.Module) -> str:
    active = getattr(projection, "active_adapter", "default")
    if isinstance(active, str):
        return active
    active = tuple(active)
    if len(active) != 1:
        raise ValueError("full attention owner requires one adapter")
    return active[0]


def _capture_attention_lora_hidden(
    owner: nn.Module, name: str
):
    """Create a hook that keeps an already-produced rank-space activation."""

    def capture(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        owner._tt_pending_lora_hidden[name] = output

    return capture


def _full_attention_module_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    cache_position=None,
    **kwargs,
):
    """Wrap the unchanged Transformers forward with full backward ownership."""

    if bool(getattr(module, "_tt_resident_attention_enabled", False)) and bool(
        getattr(module, "_tt_resident_attention_forward_enabled", False)
    ):
        if past_key_values is not None:
            raise RuntimeError("resident attention forward does not support KV cache")
        if attention_mask is None:
            raise RuntimeError("resident attention forward requires a causal mask")
        if bool(kwargs.get("output_attentions", False)):
            raise RuntimeError(
                "resident attention forward does not materialize attention weights"
            )
        cosine, sine = position_embeddings
        query_heads = int(module.num_key_value_groups) * int(
            getattr(module, "num_key_value_heads", 0)
            or module.k_proj.out_features // module.head_dim
        )
        kv_heads = query_heads // int(module.num_key_value_groups)
        output = resident_full_attention_forward(
            hidden_states,
            q_parts=_attention_adapter_parts(module.q_proj),
            k_parts=_attention_adapter_parts(module.k_proj),
            v_parts=_attention_adapter_parts(module.v_proj),
            o_parts=_attention_adapter_parts(module.o_proj),
            q_weight_t=module._tt_forward_q_weight_t,
            k_weight_t=module._tt_forward_k_weight_t,
            v_weight_t=module._tt_forward_v_weight_t,
            o_weight_t=module._tt_forward_o_weight_t,
            q_bias_tiled=module._tt_forward_q_bias_tiled,
            k_bias_tiled=module._tt_forward_k_bias_tiled,
            v_bias_tiled=module._tt_forward_v_bias_tiled,
            cosine=cosine,
            sine=sine,
            mask=attention_mask,
            forward_arena=module._tt_resident_attention_forward_arena,
            backward_arena=module._tt_resident_output_attention_arena,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=int(module.head_dim),
            attention_scale=float(module.scaling),
            has_bias=bool(module._tt_forward_has_bias),
            o_lora_k_tiles_per_phase=(
                module._tt_forward_o_lora_k_tiles_per_phase
            ),
            dedicated_o_rank_producer=bool(
                module._tt_forward_dedicated_o_rank_producer
            ),
            canonical_native_o_path=bool(
                module._tt_forward_canonical_native_o_path
            ),
            exact_attention_tail=bool(
                module._tt_forward_exact_attention_tail
            ),
            canonical_bf16_attention=bool(
                module._tt_forward_canonical_bf16_attention
            ),
        )
        return output, None

    module._tt_pending_full_attention = None
    module._tt_pending_lora_hidden = {}
    result = module._tt_full_attention_original_forward(
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=past_key_values,
        cache_position=cache_position,
        **kwargs,
    )
    pending = module._tt_pending_full_attention
    lora_hidden = module._tt_pending_lora_hidden
    module._tt_pending_full_attention = None
    module._tt_pending_lora_hidden = {}
    if pending is None:
        return result
    if past_key_values is not None:
        # Cache mutation changes K/V ownership and is not part of the training
        # contract. The interface should have failed closed before this point.
        raise RuntimeError("full resident attention does not support KV cache")
    output, attention_weights = result
    probability, query, key, value, head_output = pending
    resident_output_attention = bool(
        getattr(module, "_tt_resident_output_attention_enabled", False)
    )
    if resident_output_attention and "o" not in lora_hidden:
        # Never substitute a recomputed rank activation into an exact fused
        # backward. Fall back to the separately qualified path for this
        # invocation if another forward owner bypassed the capture hook.
        resident_output_attention = False
    o_hidden = lora_hidden.get("o", head_output)
    if all(name in lora_hidden for name in ("q", "k", "v")):
        q_hidden = lora_hidden["q"]
        k_hidden = lora_hidden["k"]
        v_hidden = lora_hidden["v"]
    elif bool(
        getattr(module, "_tt_resident_attention_projection_enabled", False)
    ):
        # A different experimental forward owner may bypass the lora_A
        # modules and therefore their capture hooks. Fail closed to the same
        # exact recomputation used by stage 1 instead of crashing or using a
        # stale activation. The benchmark avoids this combination so accepted
        # performance measurements never include duplicate work.
        _, q_a, _, _ = _attention_adapter_parts(module.q_proj)
        _, k_a, _, _ = _attention_adapter_parts(module.k_proj)
        _, v_a, _, _ = _attention_adapter_parts(module.v_proj)
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        q_hidden = flat_hidden @ q_a.transpose(0, 1)
        k_hidden = flat_hidden @ k_a.transpose(0, 1)
        v_hidden = flat_hidden @ v_a.transpose(0, 1)
    else:
        # Disabled stage-2 code never consumes these tensor placeholders.
        q_hidden = hidden_states
        k_hidden = hidden_states
        v_hidden = hidden_states
    cosine, sine = position_embeddings
    output = attach_full_attention_backward(
        output,
        hidden_states,
        probability,
        query,
        key,
        value,
        cosine,
        sine,
        head_output.reshape(*hidden_states.shape[:-1], -1),
        o_hidden,
        q_hidden,
        k_hidden,
        v_hidden,
        q_parts=_attention_adapter_parts(module.q_proj),
        k_parts=_attention_adapter_parts(module.k_proj),
        v_parts=_attention_adapter_parts(module.v_proj),
        o_parts=_attention_adapter_parts(module.o_proj),
        attention_scale=float(module.scaling),
        gradient_arena=module._tt_resident_attention_gradient_arena,
        resident_core=bool(module._tt_resident_attention_native),
        kv_projection_arena=getattr(
            module, "_tt_resident_attention_kv_projection_arena", None
        ),
        resident_kv_projection=bool(
            getattr(module, "_tt_resident_attention_projection_enabled", False)
            and not getattr(
                module,
                "_tt_resident_attention_split_projection_enabled",
                False,
            )
        ),
        split_qkv_buffers=getattr(
            module, "_tt_resident_attention_split_qkv_buffers", ()
        ),
        resident_split_qkv_projection=bool(
            getattr(
                module,
                "_tt_resident_attention_split_projection_enabled",
                False,
            )
        ),
        output_attention_arena=getattr(
            module, "_tt_resident_output_attention_arena", None
        ),
        resident_output_attention=resident_output_attention,
    )
    return output, attention_weights


def _normalization_epsilon(module: nn.Module) -> float:
    for name in ("variance_epsilon", "eps", "epsilon"):
        value = getattr(module, name, None)
        if value is not None:
            epsilon = float(value)
            if epsilon > 0.0:
                return epsilon
    raise ValueError("Q/K normalization exposes no positive epsilon")


def _nonce_composed_arena(arena):
    """Give every DPS destination a stable, unique graph identity."""

    def nonce_arena(value):
        return type(value)(**{
            name: torch.full_like(
                tensor,
                _attention_arena_nonce(next(_ATTENTION_ARENA_NONCES)),
            )
            for name, tensor in vars(value).items()
        })

    if isinstance(arena, NativeComposedAttentionArenaGroup):
        return NativeComposedAttentionArenaGroup(tuple(
            nonce_arena(value) for value in arena.chunks
        ))
    return nonce_arena(arena)


def _dynamic_composed_resources(
    module: nn.Module,
    query_projection: torch.Tensor,
    key_projection: torch.Tensor,
    value_projection: torch.Tensor,
):
    """Provision one persistent arena set per observed physical bucket."""

    batch, sequence, _ = query_projection.shape
    cache = module._tt_composed_dynamic_resources
    cached = cache.get(sequence)
    if cached is not None:
        return cached
    head_dim = int(module.head_dim)
    query_heads = int(module._tt_composed_query_heads)
    kv_heads = int(module._tt_composed_kv_heads)
    query = query_projection.reshape(
        batch, sequence, query_heads, head_dim
    )
    key = key_projection.reshape(batch, sequence, kv_heads, head_dim)
    value = value_projection.reshape(
        batch, sequence, kv_heads, head_dim
    ).transpose(1, 2).contiguous()
    arena = _nonce_composed_arena(
        make_native_composed_attention_arena(query, key, value)
    )
    q_gradient = torch.full(
        (sequence, int(module.q_proj.out_features)),
        _attention_arena_nonce(next(_ATTENTION_ARENA_NONCES)),
        dtype=query.dtype,
        device=query.device,
    )
    k_gradient = torch.full(
        (sequence, int(module.k_proj.out_features)),
        _attention_arena_nonce(next(_ATTENTION_ARENA_NONCES)),
        dtype=key.dtype,
        device=key.device,
    )
    hidden_features = int(module.q_proj.in_features)
    kv_features = int(module.k_proj.out_features)
    fused_error = full_attention_qkv_projection_support_error(
        tokens=sequence,
        hidden_features=hidden_features,
        kv_features=kv_features,
    )
    split_error = split_qkv_projection_support_error(
        tokens=sequence,
        hidden_features=hidden_features,
        kv_features=kv_features,
    )
    qkv_arena = None
    split_buffers: tuple[torch.Tensor, ...] = ()
    if not bool(module._tt_composed_projection_preowned):
        fused_schedule = (
            select_qkv_resident_backward_schedule(
                tokens=sequence,
                hidden_features=hidden_features,
                kv_features=kv_features,
            )
            if fused_error is None else None
        )
        if fused_schedule is not None and fused_schedule != "serial_diagnostic":
            qkv_arena = torch.full(
                qkv_resident_backward_arena_shape(
                    tokens=sequence,
                    hidden_features=hidden_features,
                    kv_features=kv_features,
                ),
                _attention_arena_nonce(next(_ATTENTION_ARENA_NONCES)),
                dtype=query_projection.dtype,
                device=query_projection.device,
            )
        elif split_error is None:
            split_buffers = tuple(
                torch.full(
                    shape,
                    _attention_arena_nonce(next(_ATTENTION_ARENA_NONCES)),
                    dtype=query_projection.dtype,
                    device=query_projection.device,
                )
                for shape in split_qkv_projection_buffer_shapes(
                    tokens=sequence,
                    hidden_features=hidden_features,
                    kv_features=kv_features,
                )
            )
        else:
            raise RuntimeError(
                "no native dynamic Q/K/V projection owner for physical "
                f"geometry S={sequence}, H={hidden_features}, "
                f"KV={kv_features}: fused={fused_error}; split={split_error}"
            )
    cached = {
        "arena": arena,
        "q_gradient": q_gradient,
        "k_gradient": k_gradient,
        "qkv_arena": qkv_arena,
        "qkv_split_buffers": split_buffers,
    }
    cache[sequence] = cached
    return cached


class _ComposedAttentionLifetimeFunction(torch.autograd.Function):
    """Keep every resident producer live through its final consumer.

    TT-XLA lowers the composed owner lazily.  If Python releases an
    intermediate destination-passing tensor before the module result becomes
    an execution root, the allocator can recycle a same-shaped arena even
    though a later custom call still consumes it.  This identity autograd
    boundary records the producer lifetimes without copying or changing the
    gradient graph: the first input owns the real dependency, while the
    remaining inputs are liveness-only references.
    """

    @staticmethod
    def forward(ctx, result, *lifetimes):
        ctx.save_for_backward(*lifetimes)
        return result

    @staticmethod
    def backward(ctx, output_gradient):
        return output_gradient, *(None for _ in ctx.saved_tensors)


def _native_composed_attention_module_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    cache_position=None,
    **kwargs,
):
    """Own Q/K RMSNorm, RoPE and causal GQA by structural semantics.

    Projection modules remain ordinary PEFT call sites so the separately
    qualified grouped projection owners can be installed independently.  This
    boundary is therefore reusable for any separate-QKV module exposing the
    same semantic attributes; it contains no model or checkpoint routing.
    """

    if past_key_values is not None:
        raise RuntimeError("native composed attention does not support KV cache")
    if bool(kwargs.get("output_attentions", False)):
        raise RuntimeError(
            "native composed attention does not materialize attention weights"
        )
    batch, sequence, _hidden = hidden_states.shape
    dynamic_sequence = bool(getattr(
        module, "_tt_composed_dynamic_sequence", False
    ))
    sequence_supported = (
        sequence <= module._tt_composed_sequence_length
        and sequence % 32 == 0
        if dynamic_sequence
        else sequence == module._tt_composed_sequence_length
    )
    if batch != 1 or not sequence_supported:
        raise RuntimeError(
            "native composed attention received an unqualified physical shape: "
            f"B={batch}, S={sequence}"
        )
    head_dim = int(module.head_dim)
    query_heads = int(module._tt_composed_query_heads)
    kv_heads = int(module._tt_composed_kv_heads)
    query_projection = module.q_proj(hidden_states)
    key_projection = module.k_proj(hidden_states)
    value_projection = module.v_proj(hidden_states)
    dynamic_resources = (
        _dynamic_composed_resources(
            module,
            query_projection,
            key_projection,
            value_projection,
        )
        if dynamic_sequence else None
    )
    debug = {} if bool(getattr(module, "_tt_composed_debug_capture", False)) else None
    if debug is not None:
        debug.update({
            "q_projection": query_projection,
            "k_projection": key_projection,
            "v_projection": value_projection,
        })
    if not bool(getattr(module, "_tt_composed_projection_preowned", False)):
        query_projection, key_projection, value_projection = (
            attach_native_qkv_projection_backward(
                query_projection,
                key_projection,
                value_projection,
                hidden_states,
                q_parts=_attention_adapter_parts(module.q_proj),
                k_parts=_attention_adapter_parts(module.k_proj),
                v_parts=_attention_adapter_parts(module.v_proj),
                arena=(
                    dynamic_resources["qkv_arena"]
                    if dynamic_resources is not None
                    else getattr(module, "_tt_composed_qkv_arena", None)
                ),
                split_buffers=(
                    dynamic_resources["qkv_split_buffers"]
                    if dynamic_resources is not None
                    else
                    tuple(
                        getattr(module, name)
                        for name in module._tt_composed_qkv_split_buffer_names
                    )
                    if hasattr(module, "_tt_composed_qkv_split_buffer_names")
                    else None
                ),
                qk_gradient_buffers=(
                    (
                        module._tt_composed_q_gradient_boundary,
                        module._tt_composed_k_gradient_boundary,
                    )
                    if hasattr(module, "_tt_composed_q_gradient_boundary")
                    else None
                ),
            )
        )
    query = query_projection.reshape(batch, sequence, query_heads, head_dim)
    key = key_projection.reshape(batch, sequence, kv_heads, head_dim)
    value = value_projection.reshape(
        batch, sequence, kv_heads, head_dim
    ).transpose(1, 2).contiguous()
    query = native_qk_rmsnorm(
        query,
        module.q_norm.weight,
        epsilon=module._tt_composed_q_epsilon,
        bf16_seed=module._tt_composed_bf16_seed,
        fp32_seed=module._tt_composed_fp32_seed,
        token_major_heads=True,
        arena_nonce_base=1024,
        backward_output=(
            dynamic_resources["q_gradient"]
            if dynamic_resources is not None
            else module._tt_composed_q_gradient_boundary
        ),
    )
    key = native_qk_rmsnorm(
        key,
        module.k_norm.weight,
        epsilon=module._tt_composed_k_epsilon,
        bf16_seed=module._tt_composed_bf16_seed,
        fp32_seed=module._tt_composed_fp32_seed,
        token_major_heads=True,
        arena_nonce_base=2048,
        backward_output=(
            dynamic_resources["k_gradient"]
            if dynamic_resources is not None
            else module._tt_composed_k_gradient_boundary
        ),
    )
    if debug is not None:
        debug.update({"q_norm": query, "k_norm": key, "value": value})
    cosine, sine = position_embeddings
    composed_arena = (
        dynamic_resources["arena"]
        if dynamic_resources is not None
        else
        NativeStreamedComposedAttentionArena(
            inverse_rope=module._tt_composed_arena_inverse_rope,
        )
        if getattr(module, "_tt_composed_streamed", False)
        else NativeComposedAttentionArenaGroup(tuple(
            NativeComposedAttentionArena(**{
                field: getattr(module, name)
                for field, name in chunk_names
            })
            for chunk_names in module._tt_composed_arena_chunk_names
        ))
        if hasattr(module, "_tt_composed_arena_chunk_names")
        else NativeComposedAttentionArena(
            prefix=module._tt_composed_arena_prefix,
            head=module._tt_composed_arena_head,
            probability=module._tt_composed_arena_probability,
            gradients=module._tt_composed_arena_gradients,
            inverse_rope=module._tt_composed_arena_inverse_rope,
        )
    )
    if attention_mask is None and not isinstance(
        composed_arena, NativeStreamedComposedAttentionArena
    ):
        raise RuntimeError(
            "native decomposed attention requires an explicit causal mask"
        )
    head_output = native_composed_attention(
        query,
        key,
        value,
        cosine,
        sine,
        (
            attention_mask[..., :sequence, :sequence]
            if attention_mask is not None else None
        ),
        scale=float(module.scaling),
        arena=composed_arena,
    )
    if debug is not None:
        debug["head"] = head_output
    output = (
        head_output.transpose(1, 2)
        .contiguous()
        .reshape(batch, sequence, query_heads * head_dim)
    )
    result = module.o_proj(output)
    raw_result = result
    result = _ComposedAttentionLifetimeFunction.apply(
        raw_result,
        query_projection,
        key_projection,
        value_projection,
        query,
        key,
        value,
        head_output,
        output,
    )
    # Keep ordinary Python references to the normalized Q/K and head-major V
    # until the next synchronized training invocation.  TT-XLA's live-tensor
    # accounting does not treat SavedVariable-only references as external
    # roots; without these three pins it can recycle their destination-passing
    # arenas while the compiled attention backward still consumes them.
    # Resident execution currently admits one microbatch per synchronized
    # step, so overwriting the tuple on the next forward is after the prior
    # graph has completed.
    module._tt_composed_lifetime_anchor = (query, key, value)
    if debug is not None:
        debug.update({"merged": output, "result": result})
        module._tt_composed_debug_tensors = debug
    return result, None


@dataclass(frozen=True)
class NativeComposedAttentionInstallReport:
    installed_paths: tuple[str, ...]
    skipped: dict[str, str]

    @property
    def installed_count(self) -> int:
        return len(self.installed_paths)


def install_native_composed_attention(
    model: nn.Module,
    *,
    sequence_length: int = 128,
    dynamic_sequence: bool = False,
) -> NativeComposedAttentionInstallReport:
    """Install the exact QK-normalized composed middle-attention owner.

    Admission is derived only from module semantics and physical tensor
    geometry.  Unsupported modules are left unchanged and reported explicitly.
    """

    installed: list[str] = []
    skipped: dict[str, str] = {}
    for path, module in tuple(model.named_modules()):
        if not path or not all(
            hasattr(module, name)
            for name in (
                "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm",
                "num_key_value_groups", "head_dim", "scaling",
            )
        ):
            continue
        try:
            if sequence_length <= 0 or sequence_length % 32:
                raise ValueError("composed attention requires tiled sequence length")
            if float(getattr(module, "attention_dropout", 0.0)) != 0.0:
                raise ValueError("composed attention requires zero dropout")
            if getattr(module, "sliding_window", None) not in (None, 0):
                raise ValueError("composed attention requires full causal attention")
            head_dim = int(module.head_dim)
            query_heads = int(module.q_proj.out_features) // head_dim
            kv_heads = int(module.k_proj.out_features) // head_dim
            if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
                raise ValueError("Q/K head geometry is incompatible")
            if int(module.v_proj.out_features) != kv_heads * head_dim:
                raise ValueError("K/V projection geometry must match")
            if int(module.o_proj.in_features) != query_heads * head_dim:
                raise ValueError("O projection does not consume all query heads")
            projection_parts = tuple(
                _attention_adapter_parts(getattr(module, name))
                for name in ("q_proj", "k_proj", "v_proj")
            )
            projection_ranks = {
                int(parts[1].shape[0]) for parts in projection_parts
            }
            projection_scales = {
                float(parts[3]) for parts in projection_parts
            }
            if len(projection_ranks) != 1 or not (
                0 < next(iter(projection_ranks)) <= 32
            ):
                raise ValueError(
                    "composed Q/K/V projection requires one logical rank <= 32"
                )
            if len(projection_scales) != 1:
                raise ValueError(
                    "composed Q/K/V projection requires one adapter scale"
                )
            projection_preowned = all(
                hasattr(projection, "_tt_scalable_projection_original_forward")
                and bool(getattr(
                    projection, "_tt_scalable_projection_owns_base", False
                ))
                for projection in (module.q_proj, module.k_proj, module.v_proj)
            )
            if projection_preowned:
                fused_projection_error = split_projection_error = None
            elif dynamic_sequence:
                # Runtime data buckets are deliberately independent of the
                # user context ceiling.  Admit this semantic owner here and
                # select the fused or split Q/K/V schedule from the observed
                # physical token geometry in _dynamic_composed_resources.
                fused_projection_error = split_projection_error = None
            else:
                fused_projection_error = full_attention_qkv_projection_support_error(
                    tokens=sequence_length,
                    hidden_features=int(module.q_proj.in_features),
                    kv_features=int(module.k_proj.out_features),
                )
                split_projection_error = split_qkv_projection_support_error(
                    tokens=sequence_length,
                    hidden_features=int(module.q_proj.in_features),
                    kv_features=int(module.k_proj.out_features),
                )
                if (
                    fused_projection_error is not None
                    and split_projection_error is not None
                ):
                    raise ValueError(
                        "no composed Q/K/V projection owner: "
                        f"fused={fused_projection_error}; "
                        f"split={split_projection_error}"
                    )
            parameter = next(module.parameters())
            if parameter.dtype != torch.bfloat16:
                raise ValueError("composed attention requires BF16 parameters")
            if tuple(module.q_norm.weight.shape) != (head_dim,):
                raise ValueError("Q norm gamma does not match head dimension")
            if tuple(module.k_norm.weight.shape) != (head_dim,):
                raise ValueError("K norm gamma does not match head dimension")
            arena = None
            if not dynamic_sequence:
                prototype_query = torch.zeros(
                    (1, sequence_length, query_heads, head_dim),
                    dtype=parameter.dtype,
                    device=parameter.device,
                )
                prototype_key = torch.zeros(
                    (1, sequence_length, kv_heads, head_dim),
                    dtype=parameter.dtype,
                    device=parameter.device,
                )
                prototype_value = torch.zeros(
                    (1, kv_heads, sequence_length, head_dim),
                    dtype=parameter.dtype,
                    device=parameter.device,
                )
                arena = _nonce_composed_arena(
                    make_native_composed_attention_arena(
                        prototype_query, prototype_key, prototype_value
                    )
                )
            projection_schedule = (
                "preowned_scalable"
                if projection_preowned
                else "dynamic_geometry"
                if dynamic_sequence
                else select_qkv_resident_backward_schedule(
                    tokens=sequence_length,
                    hidden_features=int(module.q_proj.in_features),
                    kv_features=int(module.k_proj.out_features),
                )
                if fused_projection_error is None
                else "serial_diagnostic"
            )
            if (
                projection_schedule == "serial_diagnostic"
                and split_projection_error is not None
            ):
                raise ValueError(split_projection_error)
            if projection_schedule == "serial_diagnostic":
                split_buffer_names = []
                for index, shape in enumerate(
                    split_qkv_projection_buffer_shapes(
                        tokens=sequence_length,
                        hidden_features=int(module.q_proj.in_features),
                        kv_features=int(module.k_proj.out_features),
                    )
                ):
                    name = f"_tt_composed_qkv_split_{index}"
                    nonce_code = next(_ATTENTION_ARENA_NONCES)
                    module.register_buffer(
                        name,
                        torch.full(
                            shape,
                            _attention_arena_nonce(nonce_code),
                            dtype=parameter.dtype,
                            device=parameter.device,
                        ),
                        persistent=False,
                    )
                    split_buffer_names.append(name)
                module._tt_composed_qkv_split_buffer_names = tuple(
                    split_buffer_names
                )
            elif projection_schedule not in {
                "preowned_scalable", "dynamic_geometry"
            }:
                qkv_arena_shape = qkv_resident_backward_arena_shape(
                    tokens=sequence_length,
                    hidden_features=int(module.q_proj.in_features),
                    kv_features=int(module.k_proj.out_features),
                )
                nonce_code = next(_ATTENTION_ARENA_NONCES)
                module.register_buffer(
                    "_tt_composed_qkv_arena",
                    torch.full(
                        qkv_arena_shape,
                        _attention_arena_nonce(nonce_code),
                        dtype=parameter.dtype,
                        device=parameter.device,
                    ),
                    persistent=False,
                )
            if not dynamic_sequence:
                for suffix, shape in (
                    ("q", (sequence_length, int(module.q_proj.out_features))),
                    ("k", (sequence_length, int(module.k_proj.out_features))),
                ):
                    nonce_code = next(_ATTENTION_ARENA_NONCES)
                    module.register_buffer(
                        f"_tt_composed_{suffix}_gradient_boundary",
                        torch.full(
                            shape,
                            _attention_arena_nonce(nonce_code),
                            dtype=parameter.dtype,
                            device=parameter.device,
                        ),
                        persistent=False,
                    )
            module.register_buffer(
                "_tt_composed_bf16_seed",
                torch.zeros(
                    (32, head_dim),
                    dtype=torch.bfloat16,
                    device=parameter.device,
                ),
                persistent=False,
            )
            module.register_buffer(
                "_tt_composed_fp32_seed",
                torch.zeros(
                    (32, head_dim),
                    dtype=torch.float32,
                    device=parameter.device,
                ),
                persistent=False,
            )
            if isinstance(arena, NativeComposedAttentionArenaGroup):
                chunk_names = []
                for chunk_index, chunk_arena in enumerate(arena.chunks):
                    fields = []
                    for field, tensor in vars(chunk_arena).items():
                        name = (
                            f"_tt_composed_arena_{chunk_index}_{field}"
                        )
                        module.register_buffer(name, tensor, persistent=False)
                        fields.append((field, name))
                    chunk_names.append(tuple(fields))
                module._tt_composed_arena_chunk_names = tuple(chunk_names)
            elif arena is not None:
                for name, tensor in vars(arena).items():
                    module.register_buffer(
                        f"_tt_composed_arena_{name}", tensor, persistent=False
                    )
            module._tt_composed_streamed = isinstance(
                arena, NativeStreamedComposedAttentionArena
            )
            module._tt_composed_projection_preowned = projection_preowned
            module._tt_composed_dynamic_sequence = bool(dynamic_sequence)
            module._tt_composed_dynamic_resources = {}
            module._tt_composed_sequence_length = sequence_length
            module._tt_composed_query_heads = query_heads
            module._tt_composed_kv_heads = kv_heads
            module._tt_composed_q_epsilon = _normalization_epsilon(module.q_norm)
            module._tt_composed_k_epsilon = _normalization_epsilon(module.k_norm)
            module._tt_composed_original_forward = module.forward
            module.forward = MethodType(
                _native_composed_attention_module_forward, module
            )
            installed.append(path)
        except (ValueError, AttributeError, StopIteration) as error:
            skipped[path] = str(error)
    return NativeComposedAttentionInstallReport(tuple(installed), skipped)


@dataclass(frozen=True)
class ResidentAttentionInstallReport:
    installed_paths: tuple[str, ...]
    skipped: dict[str, str]
    fallbacks: dict[str, str]
    previous_implementation: str

    @property
    def installed_count(self) -> int:
        return len(self.installed_paths)


def install_resident_attention_backward(
    model: nn.Module,
    *,
    sequence_length: int = 128,
    native_backward: bool = True,
    full_block_backward: bool = False,
    native_projection_backward: bool = False,
    native_output_attention_backward: bool = False,
    native_full_forward: bool = False,
    o_lora_k_tiles_per_phase: int | None = None,
    dedicated_o_rank_producer: bool = False,
    canonical_native_o_path: bool = False,
    exact_attention_tail: bool = False,
    canonical_bf16_attention: bool = False,
) -> ResidentAttentionInstallReport:
    """Install the exact candidate behind a Transformers attention key."""

    ALL_ATTENTION_FUNCTIONS.register(
        ATTENTION_INTERFACE_NAME, _exact_eager_forward
    )
    # Mask construction is selected independently from attention arithmetic.
    # Without this registration Transformers treats the custom key like a
    # backend that owns masking and passes ``None`` here, silently removing the
    # causal mask.  The resident owner intentionally preserves eager forward
    # arithmetic, so it must also preserve the eager mask contract.
    ALL_MASK_ATTENTION_FUNCTIONS.register(
        ATTENTION_INTERFACE_NAME,
        ALL_MASK_ATTENTION_FUNCTIONS["eager"],
    )
    if native_full_forward:
        native_output_attention_backward = True
        native_projection_backward = True
        native_backward = True
    if native_output_attention_backward:
        full_block_backward = True
    installed: list[str] = []
    skipped: dict[str, str] = {}
    fallbacks: dict[str, str] = {}
    for path, module in tuple(model.named_modules()):
        if not path or not all(
            hasattr(module, name)
            for name in (
                "q_proj", "k_proj", "v_proj", "o_proj",
                "num_key_value_groups", "head_dim",
            )
        ):
            continue
        query_heads = int(module.num_key_value_groups) * int(
            getattr(module, "num_key_value_heads", 0)
            or module.k_proj.out_features // module.head_dim
        )
        kv_heads = query_heads // int(module.num_key_value_groups)
        group = query_heads // kv_heads
        workers = query_heads * (sequence_length // 32)
        reducers = kv_heads * (sequence_length // 32)
        if (
            sequence_length != 128
            or int(module.head_dim) % 32
            or (group % 2 != 1 and not native_output_attention_backward)
            or workers + reducers > 110
        ):
            skipped[path] = (
                f"unsupported resident geometry qh={query_heads}, "
                f"kvh={kv_heads}, s={sequence_length}, d={module.head_dim}"
            )
            continue
        parameter = next(module.parameters())
        arena_rows = (query_heads + 2 * kv_heads) * sequence_length
        arena_nonce_code = next(_ATTENTION_ARENA_NONCES)
        module.register_buffer(
            "_tt_resident_attention_gradient_arena",
            torch.full(
                (arena_rows, int(module.head_dim)),
                _attention_arena_nonce(arena_nonce_code),
                dtype=parameter.dtype,
                device=parameter.device,
            ),
            persistent=False,
        )
        module._tt_resident_attention_arena_nonce_code = arena_nonce_code
        module._tt_resident_attention_enabled = True
        module._tt_resident_attention_native = bool(native_backward)
        module._tt_resident_attention_block_enabled = bool(
            full_block_backward
        )
        module._tt_resident_attention_projection_enabled = False
        module._tt_resident_attention_monolithic_enabled = False
        module._tt_resident_attention_split_projection_enabled = False
        module._tt_resident_output_attention_enabled = False
        module._tt_resident_attention_forward_enabled = False
        if full_block_backward:
            try:
                for projection_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    _attention_adapter_parts(getattr(module, projection_name))
            except ValueError as error:
                skipped[path] = str(error)
                module._tt_resident_attention_enabled = False
                module._tt_resident_attention_block_enabled = False
                continue
            if native_output_attention_backward:
                hidden_features = int(module.q_proj.in_features)
                qkv_projection_supported = (
                    native_projection_backward
                    and monolithic_output_attention_qkv_support_error(
                        tokens=sequence_length,
                        hidden_features=hidden_features,
                        kv_features=int(module.k_proj.out_features),
                    )
                    is None
                )
                error = (
                    "resident output+attention requires native backward"
                    if not native_backward
                    else output_attention_support_error(
                        sequence_length=sequence_length,
                        hidden_features=hidden_features,
                        query_heads=query_heads,
                        kv_heads=kv_heads,
                        head_dim=int(module.head_dim),
                        physical_rank=32,
                    )
                )
                if error is not None:
                    fallbacks[path] = error
                else:
                    output_arena_nonce_code = next(_ATTENTION_ARENA_NONCES)
                    module.register_buffer(
                        "_tt_resident_output_attention_arena",
                        torch.full(
                            (
                                full_attention_backward_arena_shape(
                                    tokens=sequence_length,
                                    hidden_features=hidden_features,
                                    kv_features=int(module.k_proj.out_features),
                                )
                                if qkv_projection_supported
                                else output_attention_arena_shape(
                                    tokens=sequence_length,
                                    hidden_features=hidden_features,
                                    query_heads=query_heads,
                                    kv_heads=kv_heads,
                                    head_dim=int(module.head_dim),
                                )
                            ),
                            _attention_arena_nonce(output_arena_nonce_code),
                            dtype=parameter.dtype,
                            device=parameter.device,
                        ),
                        persistent=False,
                    )
                    module._tt_resident_output_attention_arena_nonce_code = (
                        output_arena_nonce_code
                    )
                    module._tt_resident_output_attention_enabled = True
                    module._tt_resident_attention_monolithic_enabled = bool(
                        qkv_projection_supported
                    )
            if native_projection_backward:
                hidden_features = int(module.q_proj.in_features)
                kv_features = int(module.k_proj.out_features)
                error = full_attention_qkv_projection_support_error(
                    tokens=sequence_length,
                    hidden_features=hidden_features,
                    kv_features=kv_features,
                )
                if error is not None:
                    skipped[path] = error
                    module._tt_resident_attention_enabled = False
                    module._tt_resident_attention_block_enabled = False
                    continue
                split_projection = bool(
                    module._tt_resident_output_attention_enabled
                    and not module._tt_resident_attention_monolithic_enabled
                )
                if split_projection:
                    split_buffers = []
                    for index, shape in enumerate(
                        split_qkv_projection_buffer_shapes(
                            tokens=sequence_length,
                            hidden_features=hidden_features,
                            kv_features=kv_features,
                        )
                    ):
                        nonce_code = next(_ATTENTION_ARENA_NONCES)
                        name = f"_tt_resident_attention_split_qkv_{index}"
                        module.register_buffer(
                            name,
                            torch.full(
                                shape,
                                _attention_arena_nonce(nonce_code),
                                dtype=parameter.dtype,
                                device=parameter.device,
                            ),
                            persistent=False,
                        )
                        split_buffers.append(getattr(module, name))
                    module._tt_resident_attention_split_qkv_buffers = tuple(
                        split_buffers
                    )
                    module._tt_resident_attention_split_projection_enabled = (
                        True
                    )
                else:
                    kv_arena_nonce_code = next(_ATTENTION_ARENA_NONCES)
                    module.register_buffer(
                        "_tt_resident_attention_kv_projection_arena",
                        torch.full(
                            qkv_resident_backward_arena_shape(
                                tokens=sequence_length,
                                hidden_features=hidden_features,
                                kv_features=kv_features,
                            ),
                            _attention_arena_nonce(kv_arena_nonce_code),
                            dtype=parameter.dtype,
                            device=parameter.device,
                        ),
                        persistent=False,
                    )
                    module._tt_resident_attention_kv_arena_nonce_code = (
                        kv_arena_nonce_code
                    )
                module._tt_resident_attention_projection_enabled = True
            if native_full_forward:
                hidden_features = int(module.q_proj.in_features)
                kv_features = int(module.k_proj.out_features)
                q_bias = getattr(module.q_proj.base_layer, "bias", None)
                k_bias = getattr(module.k_proj.base_layer, "bias", None)
                v_bias = getattr(module.v_proj.base_layer, "bias", None)
                bias_presence = tuple(
                    bias is not None for bias in (q_bias, k_bias, v_bias)
                )
                if len(set(bias_presence)) != 1:
                    fallbacks[path] = "Q/K/V bias presence must match"
                elif getattr(module.o_proj.base_layer, "bias", None) is not None:
                    fallbacks[path] = "resident O projection requires no bias"
                elif float(getattr(module, "attention_dropout", 0.0)) != 0.0:
                    fallbacks[path] = "resident attention forward requires zero dropout"
                elif not module._tt_resident_output_attention_enabled:
                    fallbacks[path] = "full forward requires accepted v90 backward"
                elif not module._tt_resident_attention_projection_enabled:
                    fallbacks[path] = "full forward requires resident Q/K/V backward"
                else:
                    forward_plan = plan_full_attention_forward(
                        tokens=sequence_length,
                        hidden_features=hidden_features,
                        kv_features=kv_features,
                        query_heads=query_heads,
                        kv_heads=kv_heads,
                        head_dim=int(module.head_dim),
                        physical_rank=32,
                        qkv_bias=bool(bias_presence[0]),
                    )
                    for short_name, projection in (
                        ("q", module.q_proj), ("k", module.k_proj),
                        ("v", module.v_proj), ("o", module.o_proj),
                    ):
                        weight = projection.base_layer.weight.detach()
                        module.register_buffer(
                            f"_tt_forward_{short_name}_weight_t",
                            weight.transpose(0, 1).contiguous(),
                            persistent=False,
                        )
                    for short_name, projection in (
                        ("q", module.q_proj), ("k", module.k_proj),
                        ("v", module.v_proj),
                    ):
                        bias = getattr(projection.base_layer, "bias", None)
                        if bias is None:
                            bias = torch.zeros(
                                projection.out_features,
                                dtype=parameter.dtype,
                                device=parameter.device,
                            )
                        module.register_buffer(
                            f"_tt_forward_{short_name}_bias_tiled",
                            bias.detach().reshape(1, -1).expand(32, -1).contiguous(),
                            persistent=False,
                        )
                    forward_nonce = next(_ATTENTION_ARENA_NONCES)
                    module.register_buffer(
                        "_tt_resident_attention_forward_arena",
                        torch.full(
                            forward_plan.arena.physical_shape,
                            _attention_arena_nonce(forward_nonce),
                            dtype=parameter.dtype,
                            device=parameter.device,
                        ),
                        persistent=False,
                    )
                    module._tt_forward_has_bias = bool(bias_presence[0])
                    module._tt_forward_o_lora_k_tiles_per_phase = (
                        o_lora_k_tiles_per_phase
                    )
                    module._tt_forward_dedicated_o_rank_producer = bool(
                        dedicated_o_rank_producer
                    )
                    module._tt_forward_canonical_native_o_path = bool(
                        canonical_native_o_path
                    )
                    module._tt_forward_exact_attention_tail = bool(
                        exact_attention_tail
                    )
                    module._tt_forward_canonical_bf16_attention = bool(
                        canonical_bf16_attention
                    )
                    module._tt_resident_attention_forward_enabled = True
            module._tt_full_attention_original_forward = module.forward
            module._tt_pending_lora_hidden = {}
            for projection_name, short_name in (
                ("q_proj", "q"), ("k_proj", "k"),
                ("v_proj", "v"), ("o_proj", "o")
            ):
                projection = getattr(module, projection_name)
                active = _attention_active_adapter(projection)
                projection.lora_A[active].register_forward_hook(
                    _capture_attention_lora_hidden(module, short_name)
                )
            module.forward = MethodType(_full_attention_module_forward, module)
        installed.append(path)

    previous = str(getattr(model.config, "_attn_implementation", "eager"))
    if installed:
        model.config._attn_implementation = ATTENTION_INTERFACE_NAME
    return ResidentAttentionInstallReport(
        installed_paths=tuple(installed),
        skipped=skipped,
        fallbacks=fallbacks,
        previous_implementation=previous,
    )
