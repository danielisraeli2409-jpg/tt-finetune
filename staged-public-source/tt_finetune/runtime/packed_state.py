"""Canonical packed state for the experimental resident runtime Transformer runtime.

The resident multi-layer TT-Metal schedule does not consume a Python list of
PEFT Parameters.  It consumes two dense tile-page tensors:

* immutable/frozen layer data, addressed through per-layer page offsets; and
* mutable LoRA state, ordered exactly like the optimizer gradient arena.

This module is the model-facing ABI between those representations.  Keeping
the map here (rather than in a benchmark) is important: the packed tensor must
remain the canonical state updated by the resident AdamW owner, while exports,
fallbacks and numerical audits still need stable logical parameter names.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from tt_finetune.kernels.optimizer_gradient_arena_planner import (
    MultiLayerGradientArenaPlan,
    plan_multi_layer_optimizer_gradient_arena,
)
from tt_finetune.kernels.tt_lang_lora import pad_lora_weights, padded_rank
from tt_finetune.runtime.peft_scaling import validated_module_lora_scale
from tt_finetune.runtime.dense_attention_semantics import observed_uniform_attention_scale


_PROJECTIONS = ("q", "k", "v", "o", "gate", "up", "down")
_PACKED_STATE_ORDER = (
    "o_a", "o_b", "q_a", "k_a", "v_a", "q_b", "k_b", "v_b",
    "gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b",
)


def layer_lora_roles(shape, layer: int) -> tuple[str, ...]:
    """Actual projection ownership; frozen layers still execute their VJPs."""
    if type(layer) is not int or not 0 <= layer < shape.layers:
        raise ValueError("LoRA topology requires an actual layer index")
    union = shape.active_lora_roles
    table = getattr(shape, "layer_active_lora_roles", ())
    if (type(union) is not tuple or union != tuple(role for role in _PROJECTIONS if role in union)
            or type(table) is not tuple):
        raise ValueError("LoRA topology requires canonical unique projection roles")
    if table:
        if (len(table) != shape.layers or any(type(row) is not tuple
                or row != tuple(role for role in _PROJECTIONS if role in row) for row in table)
                or union != tuple(role for role in _PROJECTIONS if any(role in row for row in table))):
            raise ValueError("LoRA topology must represent every actual layer and its role union")
        return table[layer]
    return union


@dataclass(frozen=True)
class ResidentModelShape:
    layers: int
    batch_size: int
    sequence_length: int
    hidden_features: int
    intermediate_features: int
    kv_features: int
    query_heads: int
    kv_heads: int
    head_dim: int
    logical_rank: int
    physical_rank: int
    lora_scale: float
    attention_scale: float
    rmsnorm_epsilon: float
    has_bias: bool
    # Canonical semantic projections that own real trainable LoRA state.
    # The packed ABI keeps fixed physical slots for all seven roles, but the
    # execution compiler must be able to omit arithmetic for zero/inactive
    # slots.  Keeping the topology beside the geometry makes that decision
    # semantic and model-name independent.
    active_lora_roles: tuple[str, ...] = _PROJECTIONS
    qk_norm_epsilons: tuple[float, float] | None = None
    norm_kind: str = "rms_norm"
    rotary_dimension: int | None = None
    # Empty preserves the historical homogeneous RoPE contract. Mixed modes
    # are populated only from actual observed Q/K consumers, never names.
    layer_position_modes: tuple[str, ...] = ()
    # Empty preserves the historical uniform ABI. Explicit per-layer masks
    # include genuinely frozen layers without inventing zero adapter branches.
    layer_active_lora_roles: tuple[tuple[str, ...], ...] = ()

    def roles_for_layer(self, layer: int) -> tuple[str, ...]:
        return layer_lora_roles(self, layer)

    def position_mode(self, layer: int) -> str:
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise ValueError('position mode requires an actual layer index')
        if self.layer_position_modes and (len(self.layer_position_modes) != self.layers
                or any(mode not in ('split_half_rope', 'none') for mode in self.layer_position_modes)):
            raise ValueError('packed position modes must represent every actual layer')
        return self.layer_position_modes[layer] if self.layer_position_modes else 'split_half_rope'

    @property
    def query_features(self) -> int:
        return self.query_heads * self.head_dim


@dataclass(frozen=True)
class PackedStateRegion:
    """One logical LoRA matrix inside the dense packed state."""

    layer: int
    short_name: str
    # ``None`` denotes an inactive projection represented by an all-zero
    # physical slot.  The resident program has a fixed seven-projection ABI,
    # while ordinary PEFT configurations may target only a semantic subset
    # (for example Q/V).  Zero A and B matrices make that slot mathematically
    # absent; it must not appear in checkpoints, exports, audits, or logical
    # optimizer state.
    parameter_name: str | None
    logical_shape: tuple[int, int]
    physical_shape: tuple[int, int]
    page_offset: int
    page_count: int


@dataclass(frozen=True)
class PackedTransformerStack:
    """Host-side materialization of the resident stack ABI."""

    shape: ResidentModelShape
    frozen_pages: torch.Tensor
    trainable_pages: torch.Tensor
    block_page_offsets: tuple[tuple[int, ...], ...]
    block_template: tuple[torch.Tensor, ...]
    gradient_plan: MultiLayerGradientArenaPlan
    regions: tuple[PackedStateRegion, ...]
    abi_version: str = "resident_v1"
    frozen_slot_names: tuple[str, ...] = ()
    rotary_pages: torch.Tensor | None = None
    # Reduction order is independent of physical optimizer/gradient layout.
    # Record actual framework enumeration, not an architecture-name convention.
    norm_parameter_order: tuple[str, ...] = ()
    position_contracts: tuple[object, ...] = ()
    # Explicitly placed Native graph operands consume the original row-major
    # matrices. They do not need the eager layerwise tiled upload arena.
    row_major_frozen: tuple[tuple[torch.Tensor, ...], ...] = ()

    def global_norm_scalar_order(self) -> tuple[int, ...]:
        logical = {region.parameter_name:index for index,region in enumerate(self.regions)
                   if region.parameter_name is not None}
        order = self.norm_parameter_order
        if not logical and not order:
            return ()  # A frozen partition has no local optimizer reduction.
        if (not order or len(order) != len(logical) or len(set(order)) != len(order)
                or set(order) != set(logical)):
            raise ValueError("global norm requires complete framework parameter order metadata")
        # Only actual framework trainables participate in the compact total
        # norm. Inactive physical ABI slots remain explicitly represented in
        # state, but never extend the numerical reduction vector.
        return tuple(logical[name] for name in order)

    def frozen_matrix(self, layer: int, name: str) -> torch.Tensor:
        """Return one named matrix in row-major order without numeric conversion."""
        if not 0 <= layer < self.shape.layers:
            raise ValueError("frozen layer index is out of range")
        try:
            index = self.frozen_slot_names.index(name)
        except ValueError as exc:
            raise KeyError(name) from exc
        if self.row_major_frozen:
            return self.row_major_frozen[layer][index]
        rows, columns = self.block_template[index].shape
        offset = self.block_page_offsets[layer][index]
        pages = self.frozen_pages[offset*32:(offset+rows*columns//1024)*32]
        return pages.reshape(rows//32, columns//32, 32, 32).permute(
            0, 2, 1, 3).reshape(rows, columns)

    def region_by_parameter(self) -> Mapping[str, PackedStateRegion]:
        return {
            region.parameter_name: region
            for region in self.regions
            if region.parameter_name is not None
        }

    def logical_state(self, packed: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Return logical, unpadded matrix views keyed by model parameter name."""

        source = self.trainable_pages if packed is None else packed
        pages = source.reshape(-1, 32, 32)
        result: dict[str, torch.Tensor] = {}
        for region in self.regions:
            if region.parameter_name is None:
                continue
            rows, columns = region.physical_shape
            row_tiles, column_tiles = rows // 32, columns // 32
            matrix = pages[
                region.page_offset : region.page_offset + region.page_count
            ].reshape(row_tiles, column_tiles, 32, 32).permute(
                0, 2, 1, 3
            ).reshape(rows, columns)
            logical_rows, logical_columns = region.logical_shape
            result[region.parameter_name] = matrix[
                :logical_rows, :logical_columns
            ]
        return result

    def logical_gradients(self, arena: torch.Tensor) -> dict[str, torch.Tensor]:
        """Decode the packed backward arena using the canonical state names."""

        if tuple(arena.shape) != self.gradient_plan.physical_shape:
            raise ValueError(
                "gradient arena has the wrong physical shape: "
                f"{tuple(arena.shape)} != {self.gradient_plan.physical_shape}"
            )
        pages = arena.reshape(-1, 32, 32)
        result: dict[str, torch.Tensor] = {}
        for region in self.regions:
            if region.parameter_name is None:
                continue
            gradient_slice = self.gradient_plan.slice(
                region.layer, region.short_name
            )
            rows, columns = region.physical_shape
            row_tiles, column_tiles = rows // 32, columns // 32
            matrix = pages[
                gradient_slice.page_offset : gradient_slice.page_stop
            ].reshape(row_tiles, column_tiles, 32, 32).permute(
                0, 2, 1, 3
            ).reshape(rows, columns)
            logical_rows, logical_columns = region.logical_shape
            result[region.parameter_name] = matrix[
                :logical_rows, :logical_columns
            ]
        return result

    def pack_logical_gradients(
        self, values: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Pack logical gradients on their current device into the arena ABI."""

        expected = {
            region.parameter_name
            for region in self.regions
            if region.parameter_name is not None
        }
        if values.keys() != expected:
            missing = sorted(expected - values.keys())
            extra = sorted(values.keys() - expected)
            raise ValueError(
                f"gradient names differ; missing={missing}, extra={extra}"
            )
        first = next(iter(values.values()))
        chunks = [
            first.new_zeros((self.gradient_plan.scratch_pages * 32, 32))
        ]
        page_cursor = self.gradient_plan.scratch_pages
        for region in self.regions:
            if region.parameter_name is None:
                logical = first.new_zeros(region.logical_shape)
            else:
                logical = values[region.parameter_name]
                if tuple(logical.shape) != region.logical_shape:
                    raise ValueError(
                        f"{region.parameter_name} gradient shape changed: "
                        f"{tuple(logical.shape)} != {region.logical_shape}"
                    )
            physical_rows, physical_columns = region.physical_shape
            padded = F.pad(
                logical,
                (
                    0, physical_columns - logical.shape[1],
                    0, physical_rows - logical.shape[0],
                ),
            )
            row_tiles = physical_rows // 32
            column_tiles = physical_columns // 32
            tiled = (
                padded.reshape(row_tiles, 32, column_tiles, 32)
                .permute(0, 2, 1, 3)
                .reshape(-1, 32)
            )
            target = self.gradient_plan.slice(
                region.layer, region.short_name
            )
            if target.page_offset != page_cursor:
                raise RuntimeError(
                    "gradient arena is not a dense canonical stream"
                )
            if tiled.shape[0] != target.page_count * 32:
                raise RuntimeError("packed gradient page count changed")
            chunks.append(tiled)
            page_cursor = target.page_stop
        arena = torch.cat(chunks, dim=0)
        if tuple(arena.shape) != self.gradient_plan.physical_shape:
            raise RuntimeError("packed gradient arena shape changed")
        return arena


def partition_packed_transformer_stack(
    packed: PackedTransformerStack,
    *,
    layers_per_partition: int,
) -> tuple[PackedTransformerStack, ...]:
    """Split a homogeneous packed stack without changing logical state.

    A full-depth resident custom call repeats the same physical layer program
    hundreds of times inside one compiler object.  That is useful after an
    executable exists, but makes compiler work and IR size proportional to
    model depth.  A segmented executor instead compiles one bounded-depth
    owner and invokes it over several device-resident partitions.

    This helper creates the exact packed ABI for those partitions.  Frozen
    blocks and trainable pages are copied into dense local streams, while
    logical PEFT parameter names are preserved.  Consequently checkpoint and
    export code can merge partition ``logical_state`` dictionaries without a
    checkpoint-name or model-family route.
    """

    if layers_per_partition <= 0:
        raise ValueError("layers_per_partition must be positive")
    if packed.shape.layers <= 0:
        raise ValueError("packed stack must contain at least one layer")
    if packed.row_major_frozen:
        raise ValueError("Segmented execution requires the tiled frozen upload arena")
    if not packed.block_template or not packed.block_page_offsets:
        raise ValueError(
            "segmented resident execution requires packed frozen layer blocks"
        )
    if len(packed.block_page_offsets) != packed.shape.layers:
        raise ValueError("packed frozen offsets do not match model depth")

    block_page_counts = tuple(
        _packed_tile_pages(tensor).shape[0] // 32
        for tensor in packed.block_template
    )
    if any(
        len(offsets) != len(block_page_counts)
        for offsets in packed.block_page_offsets
    ):
        raise ValueError("packed frozen block ABI changes between layers")

    rows_per_layer = packed.gradient_plan.layer_gradient_pages * 32
    expected_rows = packed.shape.layers * rows_per_layer
    if tuple(packed.trainable_pages.shape) != (expected_rows, 32):
        raise ValueError("packed trainable stream is not dense by layer")

    result: list[PackedTransformerStack] = []
    for layer_start in range(0, packed.shape.layers, layers_per_partition):
        layer_stop = min(
            packed.shape.layers, layer_start + layers_per_partition
        )
        local_layers = layer_stop - layer_start
        local_plan = plan_multi_layer_optimizer_gradient_arena(
            layer_count=local_layers,
            tokens=packed.shape.batch_size * packed.shape.sequence_length,
            hidden_features=packed.shape.hidden_features,
            intermediate_features=packed.shape.intermediate_features,
            kv_features=packed.shape.kv_features,
            physical_rank=packed.shape.physical_rank,
            query_features=packed.shape.query_features,
        )

        frozen_chunks: list[torch.Tensor] = []
        local_offsets: list[tuple[int, ...]] = []
        next_page = 0
        for global_layer in range(layer_start, layer_stop):
            offsets: list[int] = []
            for source_page, page_count in zip(
                packed.block_page_offsets[global_layer],
                block_page_counts,
                strict=True,
            ):
                offsets.append(next_page)
                row_start = source_page * 32
                row_stop = (source_page + page_count) * 32
                frozen_chunks.append(
                    packed.frozen_pages[row_start:row_stop]
                )
                next_page += page_count
            local_offsets.append(tuple(offsets))

        state_row_start = layer_start * rows_per_layer
        state_row_stop = layer_stop * rows_per_layer
        local_regions = tuple(
            replace(
                region,
                layer=region.layer - layer_start,
                page_offset=(
                    region.page_offset
                    - layer_start * packed.gradient_plan.layer_gradient_pages
                ),
            )
            for region in packed.regions
            if layer_start <= region.layer < layer_stop
        )
        local_names = {region.parameter_name for region in local_regions}
        local_roles = packed.shape.layer_active_lora_roles[layer_start:layer_stop]
        local_union = (tuple(role for role in _PROJECTIONS if any(role in row for row in local_roles))
                       if local_roles else packed.shape.active_lora_roles)
        result.append(PackedTransformerStack(
            shape=replace(packed.shape, layers=local_layers,
                active_lora_roles=local_union,layer_active_lora_roles=local_roles,
                layer_position_modes=packed.shape.layer_position_modes[layer_start:layer_stop]),
            frozen_pages=torch.cat(frozen_chunks),
            trainable_pages=packed.trainable_pages[
                state_row_start:state_row_stop
            ].contiguous(),
            block_page_offsets=tuple(local_offsets),
            block_template=packed.block_template,
            gradient_plan=local_plan,
            regions=local_regions,
            abi_version=packed.abi_version,
            frozen_slot_names=packed.frozen_slot_names,
            rotary_pages=packed.rotary_pages,
            norm_parameter_order=tuple(name for name in packed.norm_parameter_order
                if name in local_names),
            position_contracts=packed.position_contracts[layer_start:layer_stop],
        ))
    return tuple(result)


@dataclass(frozen=True)
class _Projection:
    weight: torch.Tensor
    weight_t: torch.Tensor
    bias: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    logical_a_shape: tuple[int, int]
    logical_b_shape: tuple[int, int]
    a_name: str | None
    b_name: str | None
    scale: float
    active: bool


def _active_adapter(projection: nn.Module) -> str:
    active = getattr(projection, "active_adapter", "default")
    if isinstance(active, str):
        return active
    values = tuple(active)
    if len(values) != 1:
        raise ValueError("resident runtime requires exactly one active LoRA adapter")
    return values[0]


def _projection(
    projection: nn.Module,
    *,
    path: str,
    dtype: torch.dtype,
    logical_rank: int,
    lora_scale: float,
    materialize_transpose: bool = True,
) -> _Projection:
    """Return one fixed-ABI projection, zero-filling an untargeted linear.

    PEFT replaces only selected modules.  The resident Transformer program has
    one physical A/B slot for every canonical projection, so an ordinary
    frozen linear is represented by exact all-zero A and B matrices.  Because
    both factors start at zero, its LoRA output, dX, dA and dB remain zero and
    the physical slot is a semantic no-op.
    """

    active = hasattr(projection, "lora_A")
    base_layer = getattr(projection, "base_layer", projection)
    try:
        weight = base_layer.weight.detach()
        in_features = int(projection.in_features)
        out_features = int(projection.out_features)
    except (AttributeError, TypeError) as exc:
        raise ValueError(f"{path} is not a linear projection") from exc

    if active:
        adapter = _active_adapter(projection)
        try:
            a_parameter = projection.lora_A[adapter].weight
            b_parameter = projection.lora_B[adapter].weight
            scale = validated_module_lora_scale(projection, adapter)
            dropout = projection.lora_dropout[adapter]
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path} is not an ordinary PEFT LoRA linear") from exc
        if float(getattr(dropout, "p", 0.0)) != 0.0:
            raise ValueError(f"{path} has nonzero LoRA dropout")
        if bool(getattr(projection, "use_dora", {}).get(adapter, False)):
            raise ValueError(f"{path} uses unsupported DoRA")
        if tuple(a_parameter.shape) != (logical_rank, in_features):
            raise ValueError(
                f"{path} rank/input geometry changed: {tuple(a_parameter.shape)}"
            )
        if tuple(b_parameter.shape) != (out_features, logical_rank):
            raise ValueError(
                f"{path} output/rank geometry changed: {tuple(b_parameter.shape)}"
            )
        if scale != lora_scale:
            raise ValueError(
                f"{path} has LoRA scale {scale}, expected {lora_scale}"
            )
        a_name: str | None = f"{path}.lora_A.{adapter}.weight"
        b_name: str | None = f"{path}.lora_B.{adapter}.weight"
    else:
        a_parameter = torch.zeros(
            (logical_rank, in_features), dtype=dtype, device=weight.device
        )
        b_parameter = torch.zeros(
            (out_features, logical_rank), dtype=dtype, device=weight.device
        )
        scale = lora_scale
        a_name = None
        b_name = None

    if weight.dtype != dtype or a_parameter.dtype != dtype or b_parameter.dtype != dtype:
        raise ValueError(f"{path} must use {dtype} weights and adapters")
    a, b = pad_lora_weights(a_parameter.detach(), b_parameter.detach())
    bias = getattr(base_layer, "bias", None)
    if bias is None:
        bias = torch.zeros(
            projection.out_features, dtype=dtype, device=weight.device
        )
    elif bias.dtype != dtype:
        raise ValueError(f"{path} bias must use {dtype}")
    return _Projection(
        weight=weight,
        weight_t=weight.T.contiguous() if materialize_transpose else weight.T,
        bias=bias.detach().reshape(1, -1).expand(32, -1).contiguous(),
        a=a,
        b=b,
        logical_a_shape=tuple(a_parameter.shape),
        logical_b_shape=tuple(b_parameter.shape),
        a_name=a_name,
        b_name=b_name,
        scale=scale,
        active=active,
    )


def _packed_tile_pages(*tensors: torch.Tensor) -> torch.Tensor:
    pages = []
    for tensor in tensors:
        if tensor.ndim != 2 or tensor.shape[0] % 32 or tensor.shape[1] % 32:
            raise ValueError(
                f"resident runtime tensor is not tile aligned: {tuple(tensor.shape)}"
            )
        row_tiles, column_tiles = tensor.shape[0] // 32, tensor.shape[1] // 32
        pages.append(
            tensor.reshape(row_tiles, 32, column_tiles, 32)
            .permute(0, 2, 1, 3)
            .reshape(row_tiles * column_tiles, 32, 32)
        )
    return torch.cat(pages).reshape(-1, 32).contiguous()


def _stream_packed_tile_pages(tensors, *, output_allocator=None) -> torch.Tensor:
    """Pack host frozen state with one output allocation, no full tiled copy.

    The legacy implementation retains every tiled weight before concatenating
    a second full stream. On a 32GiB host that can stop a fitting model before
    its first device program. Copy a strided tile view directly into the same
    page order instead. This is storage movement only, no arithmetic or cast.
    """
    tensors = tuple(tensors)
    if not tensors:
        return torch.empty((0,32), dtype=torch.bfloat16)
    first = tensors[0]
    for tensor in tensors:
        if (tensor.ndim != 2 or tensor.shape[0] % 32 or tensor.shape[1] % 32
                or tensor.dtype != first.dtype or tensor.device != first.device):
            raise ValueError("streamed frozen tensors must share tiled geometry, dtype and device")
    shape=(sum(t.numel() for t in tensors)//32,32)
    output=(torch.empty(shape,dtype=first.dtype,device=first.device) if output_allocator is None else
            output_allocator(shape,dtype=first.dtype,device=first.device))
    if (not isinstance(output,torch.Tensor) or tuple(output.shape)!=shape
            or output.dtype!=first.dtype or output.device!=first.device
            or not output.is_contiguous() or output.requires_grad
            or any(output.untyped_storage()._cdata==tensor.untyped_storage()._cdata for tensor in tensors)):
        raise ValueError('streamed frozen allocator must retain complete contiguous page geometry/dtype/device')
    cursor = 0
    for tensor in tensors:
        row_tiles, column_tiles = tensor.shape[0]//32, tensor.shape[1]//32
        rows = tensor.numel()//32
        target = output[cursor:cursor+rows].view(row_tiles,column_tiles,32,32)
        target.copy_(tensor.reshape(row_tiles,32,column_tiles,32).permute(0,2,1,3))
        cursor += rows
    return output


def _decoder_layers(model: nn.Module) -> tuple[tuple[str, nn.Module], ...]:
    candidates = (
        "base_model.model.model.layers",
        "model.model.layers",
        "model.layers",
        "layers",
    )
    for prefix in candidates:
        value: object = model
        try:
            for component in prefix.split("."):
                value = getattr(value, component)
        except AttributeError:
            continue
        if isinstance(value, (nn.ModuleList, list, tuple)) and value:
            return tuple(
                (f"{prefix}.{index}", layer)
                for index, layer in enumerate(value)
            )
    raise ValueError("could not locate decoder layers on the model")


def _matrix(value: torch.Tensor, *, rows: int, columns: int, name: str) -> torch.Tensor:
    value = value.detach()
    if value.numel() != rows * columns:
        raise ValueError(
            f"{name} has {value.numel()} values, expected {rows * columns}"
        )
    return value.reshape(rows, columns).contiguous()


def pack_transformer_stack(
    model: nn.Module,
    *,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    attention_mask: torch.Tensor | None,
    batch_size: int = 1,
    sequence_length: int = 128,
    logical_rank: int | None = None,
    physical_rank: int | None = None,
    include_frozen_state: bool = True,
    abi_version: str = "resident_v1",
    rotary_dimension: int | None = None,
    frozen_host_allocator=None,
    position_contracts=(),
    borrow_frozen_matrices: bool = False,
) -> PackedTransformerStack:
    """Pack a homogeneous PEFT decoder stack for the resident runtime.

    The function performs no device transfer and registers no duplicate model
    state.  Callers decide whether the returned host tensors become persistent
    device buffers or are used only for an exactness oracle.
    """

    if abi_version not in {"resident_v1", "streamed_v2"}:
        raise ValueError(f"unknown packed ABI: {abi_version}")
    streamed = abi_version == "streamed_v2"
    if (type(borrow_frozen_matrices) is not bool or borrow_frozen_matrices
            and (not streamed or not include_frozen_state or frozen_host_allocator is not None)):
        raise ValueError("Borrowed frozen matrices require the explicit streamed CPU operand ABI")
    if frozen_host_allocator is not None and (not streamed or not callable(frozen_host_allocator)):
        raise ValueError('frozen host allocator requires its explicit streamed storage interface')
    if streamed and attention_mask is not None:
        raise ValueError("streamed packed ABI uses internal causality, not a dense attention mask")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    if sequence_length <= 0 or sequence_length % 32:
        raise ValueError("sequence length must be a positive tile multiple")
    layers = _decoder_layers(model)
    if position_contracts:
        from .streamed_position_observation import StreamedPositionContract
        if (not streamed or len(position_contracts) != len(layers)
                or any(not isinstance(contract, StreamedPositionContract)
                    or contract.mode not in ('split_half_rope', 'none') for contract in position_contracts)):
            raise ValueError('actual per-layer position contracts require the complete streamed ABI')
    dtype = torch.bfloat16
    first_path, first = layers[0]
    if not all(
        hasattr(first, name)
        for name in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm")
    ):
        raise ValueError(f"{first_path} is not a supported decoder layer")
    hidden = int(first.self_attn.q_proj.in_features)
    intermediate = int(first.mlp.gate_proj.out_features)
    head_dim = int(first.self_attn.head_dim)
    if any(contract.rotary_dimension != (0 if contract.mode == 'none' else
            head_dim if rotary_dimension is None else rotary_dimension) for contract in position_contracts):
        raise ValueError('per-layer observed position dimension differs from the packed rotary geometry')
    query_features = int(first.self_attn.q_proj.out_features)
    query_heads = int(first.self_attn.q_proj.out_features) // head_dim
    kv_features = int(first.self_attn.k_proj.out_features)
    kv_heads = kv_features // head_dim
    def norm_contract(module):
        if hasattr(module, "variance_epsilon"):
            kind, epsilon = "rms_norm", float(module.variance_epsilon)
        elif hasattr(module, "normalized_shape") and hasattr(module, "eps"):
            kind, epsilon = "layer_norm", float(module.eps)
        else:
            raise ValueError("packed stack has an unrepresented normalization module")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("packed stack normalization epsilon must be finite and positive")
        if kind != "rms_norm" and not streamed:
            raise ValueError("legacy resident ABI does not represent LayerNorm")
        return kind, epsilon
    norm_kinds = {norm_contract(norm)[0] for _,layer in layers
                  for norm in (layer.input_layernorm,layer.post_attention_layernorm)}
    if len(norm_kinds) != 1:
        raise ValueError("packed stack requires homogeneous normalization kinds")
    norm_kind = next(iter(norm_kinds))
    if rotary_dimension is not None and (
            not streamed or isinstance(rotary_dimension,bool) or not isinstance(rotary_dimension,int)
            or rotary_dimension <= 0 or rotary_dimension % 2 or rotary_dimension > head_dim):
        raise ValueError("partial rotary geometry requires the explicit streamed ABI")
    if any(value <= 0 or value % 32 for value in (hidden, intermediate, kv_features, head_dim)):
        raise ValueError("resident runtime model dimensions must be positive tile multiples")
    # The older packed owner has no Q/K-normalizer slots and assumes square
    # query/O interfaces. Do not silently discard semantics when a diagnostic
    # or future planner bypasses the current qualification inventory. Broader
    # attention owners must supply a new explicit ABI for these capabilities.
    qk_norms = []
    for layer_path, layer in layers:
        attention = layer.self_attn
        has_qk_norm = any(
            getattr(attention, name, None) is not None
            and not isinstance(getattr(attention, name), nn.Identity)
            for name in ("q_norm", "k_norm")
        )
        if has_qk_norm and not streamed:
            raise ValueError(
                f"{layer_path}: packed resident ABI does not carry Q/K normalization; "
                "use an owner that explicitly represents these weights"
            )
        if not streamed and (
            int(attention.q_proj.out_features) != hidden
            or int(attention.o_proj.in_features) != hidden
        ):
            raise ValueError(
                f"{layer_path}: packed resident ABI requires query width equal to "
                "hidden width; expanded query projections need an explicit owner"
            )
        if (query_features % head_dim or kv_features % head_dim
                or query_heads % kv_heads
                or int(attention.q_proj.out_features) != query_features
                or int(attention.o_proj.in_features) != query_features
                or int(attention.o_proj.out_features) != hidden):
            raise ValueError(f"{layer_path}: inconsistent query/head/O geometry")
        pair = []
        if has_qk_norm:
            for name in ("q_norm", "k_norm"):
                norm = getattr(attention, name, None)
                epsilon = getattr(norm, "variance_epsilon", None)
                weight = getattr(norm, "weight", None)
                if (epsilon is None or not math.isfinite(float(epsilon))
                        or float(epsilon) <= 0 or weight is None
                        or tuple(weight.shape) != (head_dim,)
                        or weight.dtype != dtype or getattr(norm, "bias", None) is not None):
                    raise ValueError(f"{layer_path}.{name}: expected BF16 per-head RMSNorm")
                # Q/K owner consumes one logical gamma row with zero tile
                # padding, not a 32-row broadcast copy.
                gamma = F.pad(weight.detach().reshape(1, head_dim), (0, 0, 0, 31))
                pair.append((gamma, float(epsilon)))
        qk_norms.append(tuple(pair))
    qk_contracts = {tuple(epsilon for _, epsilon in pair) for pair in qk_norms}
    if len(qk_contracts) != 1:
        raise ValueError("packed stack requires homogeneous Q/K normalization semantics")

    attention_scale = observed_uniform_attention_scale((layer.self_attn for _, layer in layers), head_dim)
    cosine_matrix = _matrix(
        cosine, rows=sequence_length, columns=head_dim, name="cosine"
    ).to(dtype=dtype)
    sine_matrix = _matrix(
        sine, rows=sequence_length, columns=head_dim, name="sine"
    ).to(dtype=dtype)
    if include_frozen_state and not streamed:
        if attention_mask is None:
            raise ValueError("resident frozen state requires an attention mask")
        mask_matrix = _matrix(
            attention_mask,
            rows=sequence_length,
            columns=sequence_length,
            name="attention_mask",
        ).to(dtype=dtype)
    else:
        # The scalable update-only path owns no model forward state.  Avoid
        # constructing or replicating an SxS causal mask merely to discover
        # and pack LoRA parameters for clipping/AdamW.
        mask_matrix = None

    projection_modules_by_layer: list[dict[str, nn.Module]] = []
    active_ranks: set[int] = set()
    active_scales: set[float] = set()
    active_role_signatures: list[tuple[str, ...]] = []
    for layer_path, layer in layers:
        attention, mlp = layer.self_attn, layer.mlp
        modules = {
            "q": attention.q_proj,
            "k": attention.k_proj,
            "v": attention.v_proj,
            "o": attention.o_proj,
            "gate": mlp.gate_proj,
            "up": mlp.up_proj,
            "down": mlp.down_proj,
        }
        active_roles: list[str] = []
        for role, module in modules.items():
            if not hasattr(module, "lora_A"):
                continue
            adapter = _active_adapter(module)
            try:
                a_parameter = module.lora_A[adapter].weight
                scale = validated_module_lora_scale(module, adapter)
            except (AttributeError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"{layer_path}.{role}_proj is not an ordinary PEFT LoRA linear"
                ) from exc
            active_roles.append(role)
            active_ranks.add(int(a_parameter.shape[0]))
            active_scales.add(scale)
        active_role_signatures.append(tuple(active_roles))
        projection_modules_by_layer.append(modules)
    if len(active_ranks) != 1 or len(active_scales) != 1:
        raise ValueError(
            "resident runtime requires one uniform logical rank and LoRA scale"
        )
    discovered_rank = next(iter(active_ranks))
    if logical_rank is None:
        logical_rank = discovered_rank
    elif logical_rank != discovered_rank:
        raise ValueError(
            f"requested logical rank {logical_rank} differs from PEFT rank "
            f"{discovered_rank}"
        )
    lora_scale = next(iter(active_scales))

    blocks: list[tuple[torch.Tensor, ...]] = []
    projection_maps: list[dict[str, _Projection]] = []
    epsilons: set[float] = set()
    scales: set[float] = set()
    bias_contracts: set[bool] = set()
    for layer_index, ((layer_path, layer), projection_modules) in enumerate(
        zip(layers, projection_modules_by_layer, strict=True)
    ):
        attention, mlp = layer.self_attn, layer.mlp
        projections = {
            name: _projection(
                module, path=f"{layer_path}.{'self_attn' if name in ('q', 'k', 'v', 'o') else 'mlp'}.{name}_proj",
                dtype=dtype,
                logical_rank=logical_rank,
                lora_scale=lora_scale,
                materialize_transpose=not streamed,
            )
            for name, module in projection_modules.items()
        }
        if (
            int(attention.q_proj.in_features) != hidden
            or int(mlp.gate_proj.out_features) != intermediate
            or int(attention.k_proj.out_features) != kv_features
            or int(attention.head_dim) != head_dim
        ):
            raise ValueError(f"{layer_path} changes the homogeneous resident runtime shape")
        layer_rank = logical_rank
        if physical_rank is None:
            physical_rank = padded_rank(layer_rank)
        if layer_rank <= 0 or layer_rank > physical_rank:
            raise ValueError(
                f"{layer_path} logical rank {layer_rank} does not fit "
                f"physical rank {physical_rank}"
            )
        layer_scales = {projection.scale for projection in projections.values()}
        if len(layer_scales) != 1:
            raise ValueError(f"{layer_path} has nonuniform LoRA scales")
        scales.update(layer_scales)
        qkv_bias = tuple(
            getattr(
                getattr(projection_modules[name], "base_layer", projection_modules[name]),
                "bias",
                None,
            ) is not None
            for name in ("q", "k", "v")
        )
        if len(set(qkv_bias)) != 1:
            raise ValueError(f"{layer_path} has mixed Q/K/V bias presence")
        if getattr(
            getattr(
                projection_modules["o"], "base_layer", projection_modules["o"]
            ),
            "bias",
            None,
        ) is not None:
            raise ValueError(f"{layer_path} has unsupported O bias")
        bias_contracts.add(qkv_bias[0])
        input_gamma = layer.input_layernorm.weight.detach().reshape(
            1, hidden
        ).expand(32, hidden).contiguous()
        post_gamma = layer.post_attention_layernorm.weight.detach().reshape(
            1, hidden
        ).expand(32, hidden).contiguous()
        if input_gamma.dtype != dtype or post_gamma.dtype != dtype:
            raise ValueError(f"{layer_path} RMSNorm weights must use {dtype}")
        packed_post = None
        if include_frozen_state and not streamed:
            assert mask_matrix is not None
            grouped_weight_t = torch.cat(
                (projections["gate"].weight, projections["up"].weight), dim=0
            ).T.contiguous()
            packed_post = _packed_tile_pages(
                post_gamma,
                mask_matrix,
                grouped_weight_t,
                projections["gate"].a,
                projections["gate"].b,
                projections["up"].a,
                projections["up"].b,
                projections["down"].weight_t,
                projections["down"].a,
                projections["down"].b,
            )
        q, k, v, o = (projections[name] for name in ("q", "k", "v", "o"))
        gate, up, down = (projections[name] for name in ("gate", "up", "down"))
        if include_frozen_state and streamed:
            named = [(f"{name}_weight", projections[name].weight) for name in _PROJECTIONS]
            named += [(f"{name}_bias", projections[name].bias) for name in ("q", "k", "v")]
            named += [("input_gamma", input_gamma), ("post_gamma", post_gamma)]
            if norm_kind == "layer_norm":
                for slot,norm in (("input_beta",layer.input_layernorm),("post_beta",layer.post_attention_layernorm)):
                    beta = getattr(norm,"bias",None)
                    if beta is None:
                        beta = torch.zeros(hidden,dtype=dtype)
                    if beta.dtype != dtype or tuple(beta.shape) != (hidden,):
                        raise ValueError(f"{layer_path}: LayerNorm bias geometry/dtype mismatch")
                    named.append((slot,beta.detach().reshape(1,hidden).expand(32,hidden).contiguous()))
            if qk_norms[layer_index]:
                named += [("q_gamma", qk_norms[layer_index][0][0]),
                          ("k_gamma", qk_norms[layer_index][1][0])]
            blocks.append(tuple(value for _, value in named))
            frozen_slot_names = tuple(name for name, _ in named)
        elif include_frozen_state:
            assert mask_matrix is not None and packed_post is not None
            block = (
                q.weight_t, q.bias, q.a, q.b,
                k.weight_t, k.bias, k.a, k.b,
                v.weight_t, v.bias, v.a, v.b,
                o.weight_t, o.a, o.b,
                cosine_matrix, sine_matrix, mask_matrix, input_gamma, packed_post,
                gate.a, gate.b, up.a, up.b, down.a, down.b,
                post_gamma,
                o.weight, q.weight, k.weight, v.weight,
                down.weight, gate.weight, up.weight,
            )
            if len(block) != 34:
                raise AssertionError("resident runtime static block ABI changed")
            blocks.append(block)
        projection_maps.append(projections)
        epsilons.add(norm_contract(layer.input_layernorm)[1])
        epsilons.add(norm_contract(layer.post_attention_layernorm)[1])

    if len(scales) != 1 or len(epsilons) != 1 or len(bias_contracts) != 1:
        raise ValueError("resident runtime requires uniform scale, RMS epsilon and bias ABI")
    assert physical_rank is not None
    shape = ResidentModelShape(
        layers=len(layers),
        batch_size=batch_size,
        sequence_length=sequence_length,
        hidden_features=hidden,
        intermediate_features=intermediate,
        kv_features=kv_features,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        logical_rank=logical_rank,
        physical_rank=physical_rank,
        lora_scale=next(iter(scales)),
        attention_scale=attention_scale,
        rmsnorm_epsilon=next(iter(epsilons)),
        has_bias=next(iter(bias_contracts)),
        active_lora_roles=tuple(role for role in _PROJECTIONS if any(role in row for row in active_role_signatures)),
        layer_active_lora_roles=(tuple(active_role_signatures) if len(set(active_role_signatures)) > 1 else ()),
        qk_norm_epsilons=(next(iter(qk_contracts)) or None),
        norm_kind=norm_kind,
        rotary_dimension=rotary_dimension,
        layer_position_modes=(tuple(contract.mode for contract in position_contracts)
            if any(contract.mode == 'none' for contract in position_contracts) else ()),
    )
    plan = plan_multi_layer_optimizer_gradient_arena(
        layer_count=len(layers),
        tokens=batch_size * sequence_length,
        hidden_features=hidden,
        intermediate_features=intermediate,
        kv_features=kv_features,
        physical_rank=physical_rank,
        query_features=query_features,
    )

    frozen_chunks: list[torch.Tensor] = []
    block_offsets: list[tuple[int, ...]] = []
    next_frozen_page = 0
    for block in blocks:
        offsets = []
        for tensor in block:
            offsets.append(next_frozen_page)
            if streamed:
                next_frozen_page += tensor.numel() // 1024
            else:
                packed = _packed_tile_pages(tensor)
                frozen_chunks.append(packed)
                next_frozen_page += packed.shape[0] // 32
        block_offsets.append(tuple(offsets))

    if borrow_frozen_matrices:
        if any(tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.requires_grad
               or tensor.dtype != dtype or tensor.ndim != 2 or any(size % 32 for size in tensor.shape)
               for block in blocks for tensor in block):
            raise ValueError("Borrowed frozen matrices require exact contiguous CPU BF16 tile geometry")
        streamed_frozen = torch.empty((0, 32), dtype=dtype)
    else:
        streamed_frozen = (_stream_packed_tile_pages((tensor for block in blocks for tensor in block),
                           output_allocator=frozen_host_allocator)
                           if streamed else None)

    state_chunks: list[torch.Tensor] = []
    regions: list[PackedStateRegion] = []
    next_state_page = 0
    for layer_index, projections in enumerate(projection_maps):
        values = {
            f"{name}_a": projection.a
            for name, projection in projections.items()
        }
        values.update({
            f"{name}_b": projection.b
            for name, projection in projections.items()
        })
        for short_name in _PACKED_STATE_ORDER:
            projection_name, side = short_name.rsplit("_", 1)
            projection = projections[projection_name]
            value = values[short_name]
            packed = _packed_tile_pages(value)
            page_count = packed.shape[0] // 32
            regions.append(PackedStateRegion(
                layer=layer_index,
                short_name=short_name,
                parameter_name=(
                    projection.a_name if side == "a" else projection.b_name
                ),
                logical_shape=(
                    projection.logical_a_shape
                    if side == "a" else projection.logical_b_shape
                ),
                physical_shape=tuple(value.shape),
                page_offset=next_state_page,
                page_count=page_count,
            ))
            state_chunks.append(packed)
            next_state_page += page_count

    trainable_pages = torch.cat(state_chunks)
    expected_rows = len(layers) * plan.layer_gradient_pages * 32
    if tuple(trainable_pages.shape) != (expected_rows, 32):
        raise RuntimeError(
            "packed trainable state does not match the optimizer arena: "
            f"{tuple(trainable_pages.shape)} != {(expected_rows, 32)}"
        )
    region_names = {region.parameter_name for region in regions}
    return PackedTransformerStack(
        shape=shape,
        frozen_pages=(
            streamed_frozen if streamed else torch.cat(frozen_chunks)
            if frozen_chunks else torch.empty((0, 32), dtype=dtype)
        ),
        trainable_pages=trainable_pages,
        block_page_offsets=tuple(block_offsets),
        block_template=blocks[0] if blocks else (),
        gradient_plan=plan,
        regions=tuple(regions),
        abi_version=abi_version,
        frozen_slot_names=(frozen_slot_names if streamed and include_frozen_state else ()),
        rotary_pages=(_packed_tile_pages(cosine_matrix, sine_matrix)
                      if streamed and include_frozen_state else None),
        norm_parameter_order=(tuple(name for name,_ in model.named_parameters()
            if name in region_names) if streamed else ()),
        position_contracts=(tuple(position_contracts)
            if any(contract.mode == 'none' for contract in position_contracts) else ()),
        row_major_frozen=tuple(blocks) if borrow_frozen_matrices else (),
    )


__all__ = [
    "ResidentModelShape",
    "PackedTransformerStack",
    "PackedStateRegion",
    "pack_transformer_stack",
    "partition_packed_transformer_stack",
]
