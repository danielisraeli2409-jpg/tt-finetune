"""Physical storage accounting for the homogeneous streamed_v2 owners.

This is NOT semantic admission, a complete peak-memory budget, or a reason to
delete the generic executable-copy reserve. It counts the actual padded ABI,
not logical PEFT parameters. Activation/loss/runtime-cache lifetimes and L1/NoC
budgets must be added before this can select a public execution path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from tt_finetune.kernels.optimizer_gradient_arena_planner import (
    plan_multi_layer_optimizer_gradient_arena,
)


_ROLES = ("q", "k", "v", "o", "gate", "up", "down")
_TILE_BYTES_BF16 = 32 * 32 * 2


def _destination_dram_bytes(shape, dtype):
    """Actual eight-bank TILE allocation reserve, not useful payload bytes."""
    if dtype not in ('bfloat16', 'float32'):
        raise ValueError('unrepresented streamed destination precision')
    import torch
    from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
    return tiled_interleaved_dram_bytes(tuple(shape),
        torch.bfloat16 if dtype == 'bfloat16' else torch.float32,
        bank_count=8, alignment_bytes=64)


def _fold_storage(arena, matrices, scratch):
    return dict(
        previous_accumulator=arena,
        unpacked_previous_and_current_matrices=2 * matrices,
        logical_fold_result=matrices,
        repack_padded_and_transposed_matrices=2 * matrices,
        repack_scratch_seed=_destination_dram_bytes((scratch * 32, 32), "bfloat16") if scratch else 0,
        concatenated_and_materialized_accumulator=2 * arena,
    )

def dense_gradient_window(shapes, maximum):
    """The dense LoRA ABI pads each A/B separately, with zero prefix pages."""
    if type(maximum) is not int or maximum < 2:
        raise ValueError("Dense accumulation requires a positive multi-frame bound")
    from collections import Counter
    tiles = Counter(tuple((d + 31) // 32 * 32 for d in shape) for shape in shapes)
    if not tiles or any(min(shape) <= 0 for shape in tiles):
        raise ValueError("Missing dense gradient matrix geometry")
    pages = sum(rows * cols // 1024 * n for (rows, cols), n in tiles.items())
    matrices = sum(n * _destination_dram_bytes(shape, "bfloat16") for shape, n in tiles.items())
    storage = _fold_storage(_destination_dram_bytes((pages * 32, 32), "bfloat16"), matrices, 0)
    return dict(max_microbatches=maximum, phase="gradient_window_fold", storage=storage,
                padded_matrices=sorted([*shape, count] for shape, count in tiles.items()),
                reserve_bytes=sum(storage.values()))


def verify_dense_gradient_window(model, packed):
    """Bind the preflight matrix census to the actual packed owner before device use."""
    reservation = getattr(model, "_tt_native_dense_gradient_window", None)
    if reservation is None:
        return
    import torch
    if (packed.abi_version != "dense_adapters_v1" or packed.trainable_pages.dtype != torch.bfloat16
            or packed.gradient_plan.scratch_pages or packed.gradient_plan.row_norm_indices):
        raise ValueError("Dense Layerwise accumulation requires a packed BF16 matrix owner")
    actual = dense_gradient_window((s.logical_shape for s in packed.gradient_plan.slices),
                                   reservation["max_microbatches"])
    if actual != reservation:
        raise ValueError("Packed Layerwise gradients differ from the admitted window")


def reported_replay_survivor_bytes(geometry):
    """Conservative actual reported inputs/final-hidden handoff reservation.

    Completed reported cache roots are retired before the replay bank starts.
    Safe local replay must retain every reported layer input and final hidden;
    reserve each independently, without assuming aliases or zero-cost views.
    The active replay FW/checkpoint bank belongs to the ordinary base ledger.
    """
    return (geometry.layers + 1) * _destination_dram_bytes(
        (getattr(geometry,'batch_size',1)*geometry.sequence_length, geometry.hidden_features), 'bfloat16')


@dataclass(frozen=True)
class StreamedStorageGeometry:
    layers: int
    hidden_features: int
    intermediate_features: int
    query_features: int
    kv_features: int
    head_dimension: int
    logical_rank: int
    physical_rank: int
    sequence_length: int
    batch_size: int = 1
    norm_kind: str = "rms_norm"
    qk_norm: bool = False
    rotary_layers: int | None = None

    def __post_init__(self):
        dimensions = (self.layers, self.hidden_features, self.intermediate_features,
            self.query_features, self.kv_features, self.head_dimension,
            self.logical_rank, self.physical_rank, self.sequence_length, self.batch_size)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("streamed storage dimensions must be positive integers, not booleans")
        tiled = (self.hidden_features, self.intermediate_features, self.query_features,
            self.kv_features, self.head_dimension, self.physical_rank, self.sequence_length)
        if any(value % 32 for value in tiled):
            raise ValueError("streamed storage requires actual tiled physical geometry")
        if not 1 <= self.logical_rank <= self.physical_rank:
            raise ValueError("streamed rank ABI requires logical rank to fit tiled physical storage")
        if (self.query_features % self.head_dimension or self.kv_features % self.head_dimension
                or self.query_features % self.kv_features):
            raise ValueError("streamed storage requires represented MHA/MQA/GQA head geometry")
        if self.norm_kind not in ("rms_norm", "layer_norm") or type(self.qk_norm) is not bool:
            raise ValueError("unrepresented streamed normalization storage")
        if self.rotary_layers is not None and (type(self.rotary_layers) is not int
                or not 0 <= self.rotary_layers <= self.layers):
            raise ValueError("rotary storage must count actual observed layer owners")

    @classmethod
    def from_descriptor(cls, descriptor, *, rank: int, physical_rank: int,
                        sequence_length: int, batch_size: int = 1):
        """Static storage facts only; never a substitute for actual consumers."""
        if (descriptor.moe is not None or descriptor.layer_geometries
                or descriptor.qkv_projection_layout != "separate"
                or descriptor.gate_up_layout != "separate"
                or descriptor.mlp_kind != "swiglu"
                or descriptor.attention_qk_norm not in (None, "rms_norm")
                or descriptor.block_norm_placement != "sequential_pre_norm"
                or descriptor.dtype not in ("bfloat16", "bf16")):
            raise ValueError("descriptor does not represent homogeneous BF16 streamed_v2 storage")
        return cls(layers=descriptor.layer_count, hidden_features=descriptor.hidden_size,
            intermediate_features=descriptor.intermediate_size, query_features=descriptor.query_width,
            kv_features=descriptor.kv_width, head_dimension=descriptor.head_dimension,
            logical_rank=rank, physical_rank=physical_rank, sequence_length=sequence_length,
            batch_size=batch_size, norm_kind=descriptor.norm_kind,
            qk_norm=descriptor.attention_qk_norm is not None,
            rotary_layers=descriptor.layer_count if descriptor.rope.uses_rope else 0)

    @classmethod
    def from_packed(cls, packed):
        """Verify actual host packing without reading/copying tensor values."""
        if packed.abi_version != "streamed_v2":
            raise ValueError("physical storage accounting requires streamed_v2")
        shape = packed.shape
        result = cls(layers=shape.layers, hidden_features=shape.hidden_features,
            intermediate_features=shape.intermediate_features, query_features=shape.query_features,
            kv_features=shape.kv_features, head_dimension=shape.head_dim,
            logical_rank=shape.logical_rank, physical_rank=shape.physical_rank,
            sequence_length=shape.sequence_length, batch_size=shape.batch_size,
            norm_kind=shape.norm_kind, qk_norm=shape.qk_norm_epsilons is not None,
            rotary_layers=sum(shape.position_mode(index) != "none" for index in range(shape.layers)))
        names = packed.frozen_slot_names
        if len(set(names)) != len(names):
            raise ValueError("duplicate frozen storage slots")
        actual = dict(zip(names, (tuple(value.shape) for value in packed.block_template), strict=True))
        expected = result.frozen_slot_shapes()
        if actual != expected:
            raise ValueError("actual frozen slots differ from the streamed storage contract")
        for value in (*packed.block_template, packed.frozen_pages, packed.trainable_pages):
            if str(value.dtype) != "torch.bfloat16":
                raise ValueError("streamed physical storage accounting requires BF16 tensors")
        frozen_bytes = packed.frozen_pages.numel() * packed.frozen_pages.element_size()
        if packed.row_major_frozen:
            if frozen_bytes or len(packed.row_major_frozen) != shape.layers:
                raise ValueError("Borrowed frozen matrices must own all layers without a tiled copy")
            for block in packed.row_major_frozen:
                if (len(block) != len(names)
                        or any(tuple(value.shape) != expected[name] or str(value.dtype) != "torch.bfloat16"
                               or value.device.type != "cpu" or not value.is_contiguous()
                               for name, value in zip(names, block, strict=True))):
                    raise ValueError("Borrowed frozen operands differ from the streamed owner contract")
                frozen_bytes += sum(value.numel() * value.element_size() for value in block)
        if frozen_bytes != result.frozen_bytes:
            raise ValueError("actual frozen page count differs from storage geometry")
        if packed.trainable_pages.numel() * packed.trainable_pages.element_size() != result.adapter_bytes:
            raise ValueError("actual physical adapter page count differs from storage geometry")
        if packed.gradient_plan.physical_shape != result.gradient_plan().physical_shape:
            raise ValueError("actual gradient arena differs from storage geometry")
        return result

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        h, i, q, k = self.hidden_features, self.intermediate_features, self.query_features, self.kv_features
        return dict(q=(q, h), k=(k, h), v=(k, h), o=(h, q), gate=(i, h), up=(i, h), down=(h, i))

    def frozen_slot_shapes(self) -> dict[str, tuple[int, int]]:
        result = {role + "_weight": shape for role, shape in self.projection_shapes().items()}
        # The ABI stores these tiled slots EVEN when actual projection bias is
        # absent. Zero values do not remove their allocated physical storage.
        result.update({role + "_bias": (32, self.projection_shapes()[role][0]) for role in ("q", "k", "v")})
        result.update(input_gamma=(32, self.hidden_features), post_gamma=(32, self.hidden_features))
        if self.norm_kind == "layer_norm":
            result.update(input_beta=(32, self.hidden_features), post_beta=(32, self.hidden_features))
        if self.qk_norm:
            result.update(q_gamma=(32, self.head_dimension), k_gamma=(32, self.head_dimension))
        return result

    @property
    def frozen_bytes(self) -> int:
        return self.layers * sum(rows * columns * 2 for rows, columns in self.frozen_slot_shapes().values())

    @property
    def adapter_bytes(self) -> int:
        return self.layers * self.physical_rank * sum(rows + columns for rows, columns in self.projection_shapes().values()) * 2

    @property
    def largest_frozen_slot_bytes(self) -> int:
        return max(rows * columns * 2 for rows, columns in self.frozen_slot_shapes().values())

    @property
    def rotary_operand_bytes(self) -> int:
        layers = self.layers if self.rotary_layers is None else self.rotary_layers
        return layers * 2 * self.sequence_length * self.head_dimension * 2

    def gradient_plan(self):
        return plan_multi_layer_optimizer_gradient_arena(layer_count=self.layers,
            tokens=self.batch_size * self.sequence_length, hidden_features=self.hidden_features,
            intermediate_features=self.intermediate_features, kv_features=self.kv_features,
            physical_rank=self.physical_rank, query_features=self.query_features)

    @property
    def gradient_arena_bytes(self) -> int:
        return self.gradient_plan().total_pages * _TILE_BYTES_BF16

    def gradient_window_workspace(self) -> dict[str, int]:
        """Storage of the ordered packed accumulator at materialization."""
        plan = self.gradient_plan()
        arena = _destination_dram_bytes(plan.physical_shape, "bfloat16")
        matrices = self.layers * sum(
            _destination_dram_bytes(shape, "bfloat16")
            for outputs, inputs in self.projection_shapes().values()
            for shape in ((self.physical_rank, inputs), (outputs, self.physical_rank))
        )
        return _fold_storage(arena, matrices, plan.scratch_pages)

    def scheduled_optimizer_workspace(self) -> dict[str, int]:
        """Reserve the visible operands of the original scheduled BF16 owner."""
        shapes = tuple(
            shape for outputs, inputs in self.projection_shapes().values()
            for shape in ((self.logical_rank, inputs), (outputs, self.logical_rank))
        )
        padded = self.layers * sum(
            _destination_dram_bytes(((rows + 31) // 32 * 32, (columns + 31) // 32 * 32), "bfloat16")
            for rows, columns in shapes
        )
        flat = tuple(((rows * columns + 1023) // 1024 * 32, 32) for rows, columns in shapes)
        source_packs = self.layers * sum(_destination_dram_bytes(shape, "bfloat16") for shape in flat)
        work = self.layers * sum(_destination_dram_bytes(shape, "float32") for shape in flat)
        state = _destination_dram_bytes((3 * (self.adapter_bytes // 64), 32), "bfloat16")
        return dict(
            publication_destination=state,
            cloned_state_and_writeback_overlap=2 * state,
            concatenated_state=state,
            unpacked_parameters_moments_and_gradients=4 * padded,
            logical_matrix_writeback_and_repacking=3 * state,
            source_pack_transforms_and_inputs=8 * source_packs,
            decay_first_moment_and_second_moment=4 * work,
            bias_corrected_moments_sqrt_denominator_and_update=7 * work,
        )

    def optimizer_initial_components(self) -> dict[str, int]:
        """Default PackedUpdateEngine destinations BEFORE post-step aliasing.

        Debug split/zero-gradient modes are deliberately not implied here.
        The FP32 clip seed is conservatively reserved even if an owner omits it.
        Staging temporarily retains old fields until atomic replacement.
        """
        buffers = self.packed_update_workspace().provenance()['persistent_buffers']
        sizes = {name: spec['physical_DRAM_bytes'] for name, spec in buffers.items()}
        return dict(canonical_parameters_and_moments=sizes['optimizer_state'],
            moments_destination=sizes['moments_template'], denominator_fp32_destination=sizes['denominator_template'],
            optimizer_ping_pong_destinations=sizes['optimizer_output0'] + sizes['optimizer_output1'],
            clipped_gradient_destination=sizes['clipped_gradient_output'],
            norm_templates=sizes['clip_norm_template'] + sizes['clip_norm_output_template'],
            clip_scalar_templates=sum(sizes[n] for n in ('clip_scaler', 'clip_constants', 'clip_coefficient_template')),
            # Keep the historical conservative seed even without a spill.
            clip_fp32_seed=_destination_dram_bytes((32,32), 'float32'))

    def packed_update_workspace(self):
        """Same actual physical rows, staged norm spool and three private clones."""
        from .packed_update_memory import PackedUpdateWorkspace, packed_clip_spill_shape
        from .adamw_template_storage import selected_compact_adamw_templates
        plan = self.gradient_plan()
        spill = packed_clip_spill_shape(plan)
        return PackedUpdateWorkspace(self.adapter_bytes // 64, plan.total_pages, len(plan.slices), spill,
            compact_templates=selected_compact_adamw_templates())

    @property
    def optimizer_staging_operand_reservation_bytes(self) -> int:
        components = self.optimizer_initial_components()
        # Only state/moments/denominator/ping-pong fields are staged. Every new
        # staged destination can coexist with its old field until final rebind.
        staged = ('canonical_parameters_and_moments', 'moments_destination',
            'denominator_fp32_destination', 'optimizer_ping_pong_destinations')
        return sum(components.values()) + sum(components[n] for n in staged)

    def layer_destination_shapes(self, *, rotary: bool = True,
                                 include_backward: bool = True) -> dict[str, tuple[tuple[int, int], str]]:
        """Named DPS destinations of the actual homogeneous RMS layer owner.

        These are logical tensor shapes, including logical-R backward outputs.
        ``destination_bytes`` accounts for their padded device tiles. This is
        NOT the kernel-private working set, attention scratch, or saved-tensor
        footprint. Centered LayerNorm has a different owner and fails closed.
        """
        if self.norm_kind != "rms_norm":
            raise ValueError("centered normalization needs its own destination ownership ledger")
        if type(rotary) is not bool or type(include_backward) is not bool:
            raise ValueError("destination owner selections must be booleans")
        s, h, i, q, k = (self.batch_size*self.sequence_length, self.hidden_features,
            self.intermediate_features, self.query_features, self.kv_features)
        outputs: dict[str, tuple[tuple[int, int], str]] = {}

        def add(name, rows, columns, dtype="bfloat16"):
            outputs[name] = ((rows, columns), dtype)

        def norm(name, rows, columns, *, backward=False):
            for start in range(0, rows, 110 * 32):
                count = min(rows - start, 110 * 32)
                if backward:
                    add(f"backward.{name}.{start}.rstd", count, columns, "float32")
                    add(f"backward.{name}.{start}.dx", count, columns)
                else:
                    add(f"{name}.{start}", count, columns)

        for name in ("input_norm", "post_norm"):
            norm(name, s, h)
        for role, (out_features, in_features) in self.projection_shapes().items():
            add(role + ".output", s, out_features)
            add(role + ".rank", s, self.physical_rank)
            if include_backward:
                add("backward." + role + ".dx", s, in_features)
                add("backward." + role + ".da", self.logical_rank, in_features)
                add("backward." + role + ".db", out_features, self.logical_rank)
        if rotary:
            add("inverse_rope", s * (q + k) // self.head_dimension, self.head_dimension)
        for name in ("attention_residual", "output"):
            add(name, s, h)
        if self.qk_norm:
            for name, width in (("q", q), ("k", k)):
                norm(name + "_norm", s * width // self.head_dimension, self.head_dimension)
                if include_backward:
                    norm(name, s * width // self.head_dimension, self.head_dimension, backward=True)
        block_rows = (110 * 32 // (i // 32)) * 32
        if block_rows < 32:
            raise ValueError("intermediate width exceeds the bounded activation destination owner")
        for start in range(0, s, block_rows):
            count = min(s - start, block_rows)
            add(f"product.{start}", count, i)
            if include_backward:
                add(f"backward.activation_pair.{start}", 2 * count, i)
        if include_backward:
            for name in ("input", "post"):
                norm(name, s, h, backward=True)
            for name in ("residual", "input"):
                add("backward." + name, s, h)
        return outputs

    def destination_bytes(self, *, rotary: bool = True, include_backward: bool = True) -> int:
        # A logical R73 output is still R96 physical tiled storage. Never use
        # Tensor.numel alone for a tile-layout destination with a tail rank.
        return sum(((rows + 31) // 32) * ((columns + 31) // 32) * 1024
            * (2 if dtype == "bfloat16" else 4)
            for (rows, columns), dtype in self.layer_destination_shapes(
                rotary=rotary, include_backward=include_backward).values())

    def bucket_initial_components(self) -> dict[str, int]:
        rotary_layers = self.layers if self.rotary_layers is None else self.rotary_layers
        trainable = self.layers * sum(_destination_dram_bytes((self.physical_rank, inputs), 'bfloat16')
            + _destination_dram_bytes((outputs, self.physical_rank), 'bfloat16')
            for outputs, inputs in self.projection_shapes().values())
        return dict(trainable_operand_destinations=trainable,
            rotary_operands=rotary_layers * 2 * _destination_dram_bytes(
                (self.sequence_length, self.head_dimension), 'bfloat16'),
            layer_dtype_seeds=self.layers * (_destination_dram_bytes((32,32), 'bfloat16')
                + _destination_dram_bytes((32,32), 'float32')))

    def destination_lifetime_components(self, *, rotary: bool = True) -> dict[str, int]:
        """Actual cache roles: FW persists, named gradients survive until pack.

        Completed backward cache roots are dropped after the existing
        synchronous layer boundary. Removing their dictionary entries does
        NOT remove returned parameter-gradient references from the chain.
        Count bank-rounded destinations conservatively without alias credit.
        """
        result = dict(forward_destinations=0, returned_parameter_gradient_destinations=0,
            completed_backward_scratch_destinations=0)
        for name, (shape, dtype) in self.layer_destination_shapes(rotary=rotary).items():
            role = ('forward_destinations' if not name.startswith('backward.') else
                'returned_parameter_gradient_destinations' if name.endswith(('.da','.db')) else
                'completed_backward_scratch_destinations')
            result[role] += _destination_dram_bytes(shape, dtype)
        return result

    def bucket_backward_components(self) -> dict[str, int]:
        parts = self.destination_lifetime_components(rotary=False)
        return dict(returned_parameter_gradient_destinations=self.layers * parts['returned_parameter_gradient_destinations'],
            active_backward_scratch_destinations=parts['completed_backward_scratch_destinations'])

    def bucket_persistent_components(self) -> dict[str, int]:
        rotary_layers = self.layers if self.rotary_layers is None else self.rotary_layers
        destinations = (rotary_layers * self.destination_lifetime_components(rotary=True)['forward_destinations']
            + (self.layers - rotary_layers) * self.destination_lifetime_components(rotary=False)['forward_destinations'])
        # Concatenated norm/product outputs and materialized head/RoPE state
        # are not all DPS destinations. Reserve separate BF16 operands even
        # where an idle owner may already have retired them. This reservation
        # is conservative, not an assertion that every tensor is independent.
        width = (2 * self.hidden_features + self.intermediate_features
            + 3 * self.query_features + self.kv_features)
        if self.qk_norm:
            width += self.query_features + self.kv_features
        return dict(**self.bucket_initial_components(),
            forward_dps_destinations=destinations,
            saved_forward_operand_reservation=self.layers * 2 * self.batch_size * self.sequence_length * width)

    def bucket_evolved_components(self) -> dict[str, int]:
        """One bucket's persistent bank plus its active backward upper bound."""
        parts = self.bucket_persistent_components()
        destinations = parts.pop('forward_dps_destinations') + sum(self.bucket_backward_components().values())
        return dict(**parts, forward_backward_dps_destinations=destinations)

    def to_dict(self) -> dict[str, Any]:
        return dict(contract="streamed_v2_physical_storage_components_v1", geometry=asdict(self),
            frozen_slot_shapes=self.frozen_slot_shapes(), frozen_bytes=self.frozen_bytes,
            physical_adapter_bytes=self.adapter_bytes, gradient_arena_bytes=self.gradient_arena_bytes,
            rotary_operand_bytes=self.rotary_operand_bytes,
            largest_frozen_slot_bytes=self.largest_frozen_slot_bytes,
            optimizer_initial_components=self.optimizer_initial_components(),
            optimizer_staging_operand_reservation_bytes=self.optimizer_staging_operand_reservation_bytes,
            completed_backward_lifetime=(self.destination_lifetime_components()
                if self.norm_kind == 'rms_norm' else None),
            admission_budget_complete=False,
            missing_peak_owners=["activation/checkpoint and bucket-private state", "attention workspaces",
                "causal edges/loss", "runtime layout/cache/transient lifetimes", "L1/CB/NoC resource plan"])


@dataclass(frozen=True)
class StreamedOperandPhaseLedger:
    """Known-operand phase ledger, deliberately NOT public memory admission.

    Constructor bulk frozen upload and optimizer layout staging do not happen
    concurrently in StreamedTrainingEngine. Neither can be treated as zero.
    The canonical gradient arena is sized by the initial packed bucket, not
    independently rebuilt for every bucket. Frozen device weights are shared.
    The admitted serial adapter bank can also share trainable destinations.
    Rotary operands and other geometry-specific destinations remain private.
    """

    initial: StreamedStorageGeometry
    physical_sequences: tuple[int, ...]
    vocabulary_size: int
    embedding_head_tied: bool
    host_lookup_only_causal_edges: bool = False
    share_bucket_trainables: bool = False

    def __post_init__(self):
        if (type(self.physical_sequences) is not tuple or not self.physical_sequences
                or any(type(s) is not int or s <= 0 or s % 32 for s in self.physical_sequences)
                or tuple(sorted(set(self.physical_sequences))) != self.physical_sequences
                or self.initial.sequence_length not in self.physical_sequences):
            raise ValueError("phase ledger requires distinct sorted actual physical buckets including initial S")
        if (type(self.vocabulary_size) is not int or self.vocabulary_size <= 0
                or self.vocabulary_size % 32 or type(self.embedding_head_tied) is not bool):
            raise ValueError("phase ledger requires represented tiled causal-edge geometry and observed tying")
        if type(self.host_lookup_only_causal_edges) is not bool:
            raise ValueError("Causal-edge storage selection must be boolean")
        if type(self.share_bucket_trainables) is not bool or (self.share_bucket_trainables and (
                not self.host_lookup_only_causal_edges or self.initial.batch_size != 1
                or len(self.physical_sequences) < 2)):
            raise ValueError("Shared streamed adapter bank requires an admitted variable-width B1 chain")
        if self.initial.norm_kind != "rms_norm":
            raise ValueError("phase ledger does not represent centered normalization")

    @property
    def causal_edge_bytes(self) -> int:
        matrix = self.vocabulary_size * self.initial.hidden_features * 2
        if self.host_lookup_only_causal_edges:
            # Public Layerwise gathers from the HOST table and its original
            # head replay consumes the canonical LM-head weight.
            return matrix + 2 * self.initial.hidden_features
        return (2 if self.embedding_head_tied else 3) * matrix + 2 * self.initial.hidden_features

    def bucket_persistent_bytes(self) -> int:
        from dataclasses import replace

        total = 0
        for sequence in self.physical_sequences:
            parts = replace(self.initial, sequence_length=sequence).bucket_initial_components()
            if self.share_bucket_trainables and sequence != self.initial.sequence_length:
                parts.pop('trainable_operand_destinations')
            total += sum(parts.values())
        return total

    def phase_components(self) -> dict[str, dict[str, int]]:
        from dataclasses import replace

        g = self.initial
        initial_bucket = g.bucket_initial_components()
        update = sum(g.optimizer_initial_components().values())
        views = [replace(g, sequence_length=s) for s in self.physical_sequences]
        # Count every constructed persistent operand according to its owner.
        # Completed training AND inference retire their FW cache
        # roots; checkpoints and named gradients belong to ONE active bucket.
        # Keep the whole active bank, all saved operands and all-layer named
        # gradients, plus one completed-layer BW scratch upper bound. Do not
        # claim alias credit or multiply serial buckets' activation banks.
        persistent = self.bucket_persistent_bytes()
        active = max(sum(v.bucket_evolved_components().values())
            - sum(v.bucket_initial_components().values()) for v in views)
        evolved_buckets = persistent + active
        return {
            "frozen_bulk_upload": dict(frozen_upload_source=g.frozen_bytes,
                materialized_frozen_destinations=g.frozen_bytes, **initial_bucket),
            "optimizer_layout_staging": dict(materialized_frozen=g.frozen_bytes,
                **initial_bucket, update_destinations_and_old_new_overlap=g.optimizer_staging_operand_reservation_bytes),
            "causal_edge_upload": dict(materialized_frozen=g.frozen_bytes,
                **initial_bucket, update_destinations=update, causal_edge_operands=self.causal_edge_bytes),
            "evolved_bucket_operands": dict(shared_materialized_frozen=g.frozen_bytes,
                bucket_private_operands=evolved_buckets, canonical_update_destinations=update,
                causal_edge_operands=self.causal_edge_bytes,
                raw_gradient_and_pack_reservation=2 * g.gradient_arena_bytes),
        }

    def to_dict(self) -> dict[str, Any]:
        phases = self.phase_components()
        totals = {name: sum(parts.values()) for name, parts in phases.items()}
        peak = max(totals, key=totals.get)
        return dict(contract="streamed_v2_known_operand_phases_v1",
            initial_geometry=asdict(self.initial), physical_sequences=list(self.physical_sequences),
            vocabulary_size=self.vocabulary_size, embedding_head_tied=self.embedding_head_tied,
            phases=phases, known_operand_totals=totals, largest_known_operand_phase=peak,
            destination_lifetime_contract='streamed_completed_forward_and_backward_cache_roots_v2',
            simultaneous_backward_buckets=1, simultaneous_backward_scratch_layers=1,
            returned_parameter_gradients_retained_for_all_layers_until_pack=True,
            all_constructed_forward_banks_and_saved_checkpoints_reserved=False,
            all_constructed_trainable_rotary_and_seed_operands_reserved=True,
            one_active_bucket_full_forward_banks_and_saved_checkpoints_reserved=True,
            completed_inference_and_training_forward_cache_roots_retired=True,
            destination_reserves_bank_rounded_without_alias_credit=True,
            largest_known_operand_bytes=totals[peak], admission_budget_complete=False,
            public_admission_ready=False,
            missing_peak_owners=["kernel-private DRAM and attention transient workspaces", "causal loss workspaces",
                "runtime layout/cache/transient lifetimes", "L1/CB/NoC resource plan"],
            evidence_scope="source-derived known operand reservations; NOT allocation high-water or capacity proof")
