"""Bounded-compilation native executor for deep resident decoder stacks.

The original resident executor composes every decoder-layer program into one
custom-call payload.  That preserves an excellent device-resident boundary,
but makes compiler IR and cold compilation proportional to model depth.  This
module retains native ownership while scheduling a small, geometry-derived
layer owner repeatedly.  No framework Transformer or autograd path is used.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import os
import re
from typing import Callable

import torch

from .causal_lm import CausalLMDeviceEdges, CausalLMNativeWorkspace
from .packed_state import (
    PackedTransformerStack,
    partition_packed_transformer_stack,
)
from .resident_engine import (
    AdamWScalars,
    PackedUpdateEngine,
    ResidentStackEngine,
    ResidentStepResult,
)
from .resident_partition import (
    ResidentLayerPartition,
    plan_resident_layer_partitions,
)
from tt_finetune.kernels.tt_lang_arena_page_copy import (
    build_tt_lang_arena_page_copy,
)


_compiler_boundaries = ContextVar("streamed_compiler_boundaries", default=None)


@contextmanager
def symbolic_streamed_boundaries(boundary, initialized_input, seed_input=None, *,
                                 input_frame=None, auxiliary_outputs=None, raw_gqa_initialization=None,
                                 fixed_lookup_input=None):
    """Use graph boundaries in an isolated compiler worker."""
    if Path("/dev/tenstorrent").exists() or _compiler_boundaries.get() is not None:
        raise RuntimeError("Symbolic boundaries require an isolated HOST compiler worker")
    token = _compiler_boundaries.set((
        boundary, initialized_input, seed_input, input_frame, auxiliary_outputs, raw_gqa_initialization,
        fixed_lookup_input,
    ))
    try:
        yield
    finally:
        _compiler_boundaries.reset(token)


def stream_initialized_input(name, tensor, device):
    build = _compiler_boundaries.get()
    if build is not None and torch.device(device).type == 'xla':
        if tensor.device.type == 'cpu':
            return build[1](name, tensor)
        if tensor.device != torch.device(device):
            raise ValueError('Symbolic initialization cannot transfer an existing device tensor')
        return tensor
    return tensor.to(device)


def stream_fixed_lookup_input(plan, index, value, device):
    """Keep the original frozen constant-index producer at a symbolic boundary."""
    build = _compiler_boundaries.get()
    if build is not None and build[6] is not None and torch.device(device).type == 'xla':
        from .native_frozen_inputs import fixed_lookup_record

        return build[6](plan.lookups[index][0], value, fixed_lookup_record(plan, index))
    return stream_initialized_input(plan.lookups[index][0], value, device)


def symbolic_device_seed(shape, dtype, nonce, *, prefix=None):
    build = _compiler_boundaries.get()
    if build is None or build[2] is None:
        return None
    if prefix is not None:
        return build[2](f"dense.seed.{nonce}", shape, dtype, prefix)
    prefix = (float(nonce) / 128.0,) if nonce else ()
    return build[2](f"optimizer.seed.{nonce}", shape, dtype, prefix)


def symbolic_frame_input(role, shape, dtype):
    build = _compiler_boundaries.get()
    if build is None:
        return None
    if build[3] is None:
        raise ValueError('Compiler has no declared binding for the training input')
    return build[3](role, shape, dtype)


def bind_symbolic_auxiliary_outputs(tensors):
    """Include the other destinations of an in-flight operation at its existing fence."""
    build = _compiler_boundaries.get()
    if build is not None:
        if build[4] is None:
            raise ValueError('Compiler has no completion binding for written destination aliases')
        build[4](tensors)


def symbolic_raw_gqa_initialization(model, canonical, previous, profile, *, compile_options, memory_admission):
    build = _compiler_boundaries.get()
    if build is None:
        return None
    if build[5] is None:
        raise ValueError("Raw GQA graph is missing its original leased frozen initialization owner")
    return build[5](model, canonical, previous, profile,
                    compile_options=compile_options, memory_admission=memory_admission)


def building_symbolic_streamed_graph():
    return _compiler_boundaries.get() is not None


def _device_sync(tensors: tuple[torch.Tensor, ...]) -> None:
    """Close one bounded PJRT graph without syncing unrelated live tensors.

    ``torch_xla.sync`` submits every live lazy tensor.  A partitioned executor
    intentionally keeps many later partitions alive; globally syncing them
    launches hundreds of unrelated host-layout transfers concurrently and can
    fill TT-Metal's dispatch queue before the current partition retires.  Sync
    only the outputs that establish this partition boundary.
    """

    import torch_xla

    if not tensors:
        raise ValueError("a segmented device boundary needs an authority tensor")
    from time import perf_counter_ns
    from .worker_fences import observe_partition
    started = perf_counter_ns()
    torch_xla._XLAC._xla_sync_multi(
        list(tensors), devices=[], wait=True, sync_xla_data=True
    )
    observe_partition(perf_counter_ns() - started)


def _is_single_device_data_root(ir: str) -> bool:
    """Fail closed unless the XLA dump is precisely one device-data root."""
    return re.fullmatch(
        r"\s*IR\s*\{\s*%0\s*=\s*[^\n]+?\s+xla::device_data\(\),"
        r"[^\n]*\bROOT=0\s*\}\s*", ir
    ) is not None


def _device_data_leaves(
    tensors: tuple[torch.Tensor, ...], *, allow_materialized_aliases: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Synchronize results and return wrappers rooted at device data only.

    TT-XLA can keep a materialized multi-output tensor's historical IR on the
    original Python wrapper.  Reusing that wrapper as the next partition's
    input then retraces the already-executed producer.  Resolve the concrete
    device-data nodes explicitly and validate the tensor-id correspondence so
    a segmented boundary is an actual executable boundary, not just a wait.
    """

    build = _compiler_boundaries.get()
    if build is not None:
        return build[0](tensors)
    import torch_xla

    _device_sync(tensors)
    tensor_ids = tuple(
        int(torch_xla._XLAC._xla_get_tensor_id(tensor)) for tensor in tensors
    )
    data_ids, data_values = torch_xla._XLAC._get_tensors_xla_device_data_node(
        list(tensors)
    )
    by_id = {
        int(tensor_id): value
        for tensor_id, value in zip(data_ids, data_values, strict=True)
    }
    if allow_materialized_aliases:
        # XLAData metadata records one TensorID even when clone/view wrappers
        # alias the same materialized buffer (documented in dynamo_bridge).
        # Never infer identity from shape or positional order. A missing-ID
        # wrapper may survive only if its entire IR is already a device-data
        # root, with no hidden producer or view computation left to execute.
        for tensor_id, tensor in zip(tensor_ids, tensors, strict=True):
            if tensor_id not in by_id and _is_single_device_data_root(
                torch_xla._XLAC._get_xla_tensors_text([tensor])
            ):
                by_id[tensor_id] = tensor
    missing = tuple(tensor_id for tensor_id in tensor_ids if tensor_id not in by_id)
    if missing:
        if os.environ.get("TT_FINETUNE_DEBUG_PHASE_MARKERS") == "1":
            print("TT_FINETUNE_DEVICE_LEAF_IDS", tensor_ids, tuple(data_ids), flush=True)
            for tensor_id, tensor in zip(tensor_ids, tensors, strict=True):
                if tensor_id in missing:
                    print(torch_xla._XLAC._get_xla_tensors_text([tensor]), flush=True)
        raise RuntimeError(
            "segmented boundary did not resolve to device-data leaves: "
            f"missing tensor ids {missing}"
        )
    return tuple(by_id[tensor_id] for tensor_id in tensor_ids)


def partition_optimizer_state(
    state: torch.Tensor,
    *,
    parameter_rows: int,
    row_ranges: tuple[tuple[int, int], ...],
) -> tuple[torch.Tensor, ...]:
    """Create local ``[parameter|m|v]`` views from canonical packed state."""

    if tuple(state.shape) != (3 * parameter_rows, 32):
        raise ValueError("canonical optimizer state has the wrong packed shape")
    result: list[torch.Tensor] = []
    cursor = 0
    for row_start, row_stop in row_ranges:
        if row_start != cursor or not row_start < row_stop <= parameter_rows:
            raise ValueError("optimizer partitions are not a dense row cover")
        result.append(torch.cat((
            state[row_start:row_stop],
            state[parameter_rows + row_start : parameter_rows + row_stop],
            state[2 * parameter_rows + row_start : 2 * parameter_rows + row_stop],
        )))
        cursor = row_stop
    if cursor != parameter_rows:
        raise ValueError("optimizer partitions do not cover all parameter rows")
    return tuple(result)


def merge_partition_gradient_arenas(
    arenas: tuple[torch.Tensor, ...],
    *,
    local_scratch_rows: tuple[int, ...],
    full_scratch_rows: int,
    expected_shape: tuple[int, int],
) -> torch.Tensor:
    """Merge local native gradients into the canonical global packed ABI."""

    if not arenas or len(arenas) != len(local_scratch_rows):
        raise ValueError("gradient partitions and scratch layouts differ")
    if local_scratch_rows[0] < full_scratch_rows:
        raise ValueError("first partition cannot seed the global scratch prefix")
    chunks = [arenas[0][:full_scratch_rows]]
    for arena, scratch_rows in zip(
        arenas, local_scratch_rows, strict=True
    ):
        if scratch_rows < 0 or scratch_rows > arena.shape[0]:
            raise ValueError("local gradient scratch prefix is invalid")
        chunks.append(arena[scratch_rows:])
    result = torch.cat(chunks)
    if tuple(result.shape) != expected_shape:
        raise ValueError(
            "segmented gradient merge changed the packed arena shape: "
            f"{tuple(result.shape)} != {expected_shape}"
        )
    return result


class SegmentedResidentStackEngine:
    """Run a deep packed stack through reusable bounded-depth native owners.

    Partition boundaries are explicit PJRT/device scheduling boundaries.  The
    hidden state, checkpoints, gradients, parameters and optimizer state all
    remain accelerator tensors; synchronization exists only to prevent PJRT
    from flattening every layer's serialized TT-Metal programs back into one
    enormous compilation unit.
    """

    def __init__(
        self,
        packed: PackedTransformerStack,
        *,
        source_bundle: str | Path,
        descriptor_bundle: str | Path,
        device: torch.device,
        maximum_partition_layers: int = 4,
        minimum_partition_layers: int = 2,
        grouped_norms: bool = True,
        compact_forward: bool = True,
        canonical_exact_attention: bool = True,
        o_lora_k_tiles_per_phase: int | None = None,
        synchronize_partitions: bool = True,
    ) -> None:
        self.packed = packed
        self.device = device
        self.synchronize_partitions = bool(synchronize_partitions)
        self.partitions = plan_resident_layer_partitions(
            packed.shape.layers,
            maximum_partition_layers=maximum_partition_layers,
            minimum_partition_layers=minimum_partition_layers,
        )
        partition_depth = self.partitions[0].layer_count
        local_packed = partition_packed_transformer_stack(
            packed, layers_per_partition=partition_depth
        )
        actual_boundaries = tuple(
            ResidentLayerPartition(
                sum(item.shape.layers for item in local_packed[:index]),
                sum(item.shape.layers for item in local_packed[: index + 1]),
            )
            for index in range(len(local_packed))
        )
        if actual_boundaries != self.partitions:
            raise AssertionError(
                "packed-state partitions differ from the geometry plan"
            )
        self.packed_partitions = local_packed
        diagnostic_stage_partition_text = os.environ.get(
            "TT_FINETUNE_DIAGNOSTIC_SEGMENT_ATTENTION_STAGE_PARTITION"
        )
        diagnostic_stage_partition = (
            None if diagnostic_stage_partition_text is None
            else int(diagnostic_stage_partition_text)
        )
        if diagnostic_stage_partition is not None and (
            not 0 <= diagnostic_stage_partition < len(local_packed)
            or not os.environ.get("TT_FINETUNE_DIAGNOSTIC_SEGMENT_ATTENTION_STAGE")
        ):
            raise ValueError("diagnostic stage partition requires a valid partition and stage")
        segment_engines: list[ResidentStackEngine] = []
        for index, item in enumerate(local_packed):
            self._debug_partition("construct", index, "started")
            diagnostic_hidden_only = os.environ.get(
                "TT_FINETUNE_DIAGNOSTIC_SEGMENT_HIDDEN_INPUT_ONLY", "0"
            ).strip().lower() in {"1", "true", "yes", "on"}
            diagnostic_mlp_direct = os.environ.get(
                "TT_FINETUNE_DIAGNOSTIC_SEGMENT_MLP_DIRECT", "0"
            ).strip().lower() in {"1", "true", "yes", "on"}
            diagnostic_attention_stage = os.environ.get(
                "TT_FINETUNE_DIAGNOSTIC_SEGMENT_ATTENTION_STAGE"
            ) or None
            if diagnostic_stage_partition is not None and index != diagnostic_stage_partition:
                diagnostic_attention_stage = None
            if diagnostic_hidden_only and diagnostic_attention_stage:
                raise ValueError(
                    "choose either hidden-input or attention-stage diagnostics"
                )
            segment_engines.append(ResidentStackEngine(
                item,
                source_bundle=source_bundle,
                descriptor_bundle=None,
                device=device,
                grouped_norms=grouped_norms,
                stack_only=True,
                compact_forward=compact_forward,
                canonical_exact_attention=canonical_exact_attention,
                o_lora_k_tiles_per_phase=o_lora_k_tiles_per_phase,
                diagnostic_top_mlp_only=(
                    os.environ.get(
                        "TT_FINETUNE_DIAGNOSTIC_SEGMENT_MLP_ONLY", "0"
                    ).strip().lower() in {"1", "true", "yes", "on"}
                ),
                diagnostic_top_mlp_direct=diagnostic_mlp_direct,
                diagnostic_top_attention_stage=(
                    "hidden_input" if diagnostic_hidden_only
                    else diagnostic_attention_stage
                ),
            ))
            self._debug_partition("construct", index, "completed")
        self.segment_engines = tuple(segment_engines)
        self.compiled_backward_recompute = all(e.compiled_backward_recompute for e in self.segment_engines)
        self._debug_partition("construct-update", 0, "started")
        self.update_engine = PackedUpdateEngine(
            packed,
            descriptor_bundle=descriptor_bundle,
            device=device,
            grouped_norms=grouped_norms,
            compiled_norm_math=self.compiled_backward_recompute,
        )
        self._debug_partition("construct-update", 0, "completed")
        rows_per_layer = packed.gradient_plan.layer_gradient_pages * 32
        self._state_row_ranges = tuple(
            (item.layer_start * rows_per_layer, item.layer_stop * rows_per_layer)
            for item in self.partitions
        )
        self._segment_states_current = True
        self._device_state_materialized = False
        self._pending_segment_inputs: tuple[torch.Tensor, ...] | None = None
        self.native_bounded_causal_lm_edge = False
        self._native_causal_lm_workspace: CausalLMNativeWorkspace | None = None

    @staticmethod
    def _debug_partition(phase: str, index: int, state: str) -> None:
        if os.environ.get(
            "TT_FINETUNE_DEBUG_PHASE_MARKERS", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            print(
                "TT_FINETUNE_SEGMENT_PARTITION "
                f"{phase} {index} {state}",
                flush=True,
            )

    def materialize_device_state(self) -> None:
        """Upload persistent buffers one bounded owner at a time.

        This is an initialization boundary, not a training-step host
        round-trip.  It prevents the first unrelated global XLA marker (for
        example scalar-schedule setup) from batching every partition's host
        tensors into one dispatch burst that can saturate the command queue.
        """

        if self._device_state_materialized:
            return
        # A single two-layer owner still has dozens of large host-backed
        # tensors.  Submitting them as one multi-output graph can enqueue more
        # than ten thousand tilize/write programs before TT-Metal gets a
        # retirement boundary, exhausting the dispatch ring.  Conversely,
        # compiling/synchronizing every tensor independently makes a 24-layer
        # Qwen admission spend tens of minutes before its first executable
        # owner can be qualified.  Use a small fixed batch: it preserves a
        # strict queue lifetime bound while amortizing PJRT graph admission.
        materialization_batch = int(os.environ.get(
            "TT_FINETUNE_MATERIALIZATION_BATCH", "4"
        ))
        if not 1 <= materialization_batch <= 8:
            raise ValueError(
                "TT_FINETUNE_MATERIALIZATION_BATCH must be within 1..8"
            )

        def materialize(
            values: tuple[torch.Tensor, ...]
        ) -> tuple[torch.Tensor, ...]:
            leaves: list[torch.Tensor] = []
            for start in range(0, len(values), materialization_batch):
                leaves.extend(_device_data_leaves(
                    values[start : start + materialization_batch]
                ))
            return tuple(leaves)

        for index, engine in enumerate(self.segment_engines):
            self._debug_partition("materialize", index, "started")
            values = engine.device_state_tensors()
            engine.rebind_device_state_tensors(materialize(values))
            engine.stage_device_layout(self._sync_partition)
            self._debug_partition("materialize", index, "completed")
        skip_update = os.environ.get(
            "TT_FINETUNE_DEBUG_SKIP_UPDATE_MATERIALIZATION", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not skip_update:
            self._debug_partition("materialize-update", 0, "started")
            values = self.update_engine.device_state_tensors()
            self.update_engine.rebind_device_state_tensors(materialize(values))
            self.update_engine.stage_adamw_device_layout(self._sync_partition)
            self._debug_partition("materialize-update", 0, "completed")
        self._device_state_materialized = True

    def canonicalize_device_tensors(
        self, *tensors: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Materialize small runtime inputs and return device-only wrappers."""

        return self._sync_partition(*tensors)

    @property
    def optimizer_state(self) -> torch.Tensor:
        return self.update_engine.optimizer_state

    @property
    def clipped_gradient_output(self) -> torch.Tensor:
        """Expose the global update owner's current clipping result for audit."""
        return self.update_engine.clipped_gradient_output

    @optimizer_state.setter
    def optimizer_state(self, value: torch.Tensor) -> None:
        expected = tuple(self.update_engine.optimizer_state.shape)
        if tuple(value.shape) != expected:
            raise ValueError(
                "segmented optimizer state shape differs: "
                f"{tuple(value.shape)} != {expected}"
            )
        self.update_engine.optimizer_state = value
        self._segment_states_current = False

    @property
    def partition_layer_counts(self) -> tuple[int, ...]:
        return tuple(item.layer_count for item in self.partitions)

    @property
    def public_custom_calls_per_step(self) -> int:
        return sum(
            engine.public_custom_calls_per_step
            for engine in self.segment_engines
        ) + 1 + int(getattr(self.update_engine,'_gradient_clipping_enabled',True))

    @property
    def physical_program_breakdown(self) -> dict[str, int]:
        return {
            "resident_forward": sum(
                int(engine.forward_owner.physical_programs)
                for engine in self.segment_engines
            ),
            "final_hidden_publication": len(self.segment_engines),
            "resident_backward": sum(
                int(engine.backward_owner.physical_programs)
                for engine in self.segment_engines
            ),
            "gradient_clipping": (int(self.update_engine.clip_owner.physical_programs)
                if getattr(self.update_engine,'_gradient_clipping_enabled',True) else 0),
            "adamw": int(self.update_engine.adamw_owner.physical_programs),
        }

    @property
    def physical_programs_per_step(self) -> int:
        return sum(self.physical_program_breakdown.values())

    @property
    def maximum_compiled_programs(self) -> int:
        """Largest physical-program payload in any one compilation graph."""

        segment_payloads = tuple(
            max(
                int(engine.forward_owner.physical_programs) + 1,
                int(engine.backward_owner.physical_programs),
            )
            for engine in self.segment_engines
        )
        return max(
            *segment_payloads,
            (int(self.update_engine.clip_owner.physical_programs) if getattr(self.update_engine,'_gradient_clipping_enabled',True) else 0)
            + int(self.update_engine.adamw_owner.physical_programs),
        )

    def _sync_partition(
        self, *tensors: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        if self.synchronize_partitions:
            return _device_data_leaves(tuple(tensors))
        return tuple(tensors)

    def _debug_host_fence(self, value: torch.Tensor, label: str) -> None:
        if os.environ.get(
            "TT_FINETUNE_DEBUG_SEGMENT_HOST_FENCE", "0"
        ).strip().lower() not in {"1", "true", "yes", "on"}:
            return
        copy = build_tt_lang_arena_page_copy(
            rows=32, columns=32, source_page_offset=0
        )
        destination = torch.zeros((32, 32), dtype=value.dtype).to(value.device)
        sample = self._sync_partition(copy(value, destination))[0]
        sample.detach().cpu()
        print(
            f"TT_FINETUNE_SEGMENT_HOST_FENCE {label} completed",
            flush=True,
        )

    def _refresh_segment_states(self) -> None:
        if self._segment_states_current:
            return
        full_state = self.update_engine.optimizer_state
        full_rows = self.packed.trainable_pages.shape[0]
        states = partition_optimizer_state(
            full_state,
            parameter_rows=full_rows,
            row_ranges=self._state_row_ranges,
        )
        # Compile/execute the small state-view graph separately.  Otherwise
        # lazy XLA tracing would pull all segment owners into one graph again.
        states = self._sync_partition(*states)
        for engine, state in zip(
            self.segment_engines, states, strict=True
        ):
            engine.optimizer_state = state
        self._segment_states_current = True

    def forward_hidden(self, initial_hidden: torch.Tensor) -> torch.Tensor:
        if self._pending_segment_inputs is not None:
            raise RuntimeError(
                "segmented resident forward cannot overwrite pending checkpoints"
            )
        return self._forward_hidden(initial_hidden, recompute=False)

    def recompute_hidden(self, initial_hidden: torch.Tensor) -> torch.Tensor:
        if self._pending_segment_inputs is None:
            raise RuntimeError("segmented resident recomputation requires a preceding forward")
        try:
            return self._forward_hidden(initial_hidden, recompute=True)
        except Exception:
            self._pending_segment_inputs = None
            for engine in self.segment_engines:
                engine._pending_checkpoints = None
            raise

    def _forward_hidden(self, initial_hidden: torch.Tensor, *, recompute: bool) -> torch.Tensor:
        self._refresh_segment_states()
        hidden = initial_hidden
        inputs: list[torch.Tensor] = []
        for index, engine in enumerate(self.segment_engines):
            inputs.append(hidden)
            self._debug_partition("forward", index, "started")
            hidden = (engine.recompute_hidden(hidden) if recompute
                      else engine.forward_hidden(hidden))
            if engine._pending_checkpoints is None:
                raise AssertionError(
                    "resident partition did not publish backward checkpoints"
                )
            # The final-hidden extraction consumes only one parity arena.  A
            # sync on ``hidden`` alone therefore leaves the other multi-output
            # checkpoint lazy, pinning this forward custom call in every later
            # backward graph.  Materialize both saved arenas at the explicit
            # partition boundary so reverse owners receive plain device-data
            # operands and the same bounded executable can be reused.
            materialized = self._sync_partition(
                hidden, *engine._pending_checkpoints
            )
            hidden = materialized[0]
            # ``ResidentStackEngine.forward_hidden`` also retains the original
            # lazy result wrapper in this diagnostic/publication field.  If it
            # is not rebound, synchronizing the visible hidden/checkpoints is
            # insufficient: that stale wrapper still owns the entire forward
            # graph and its compiler-managed private L1 allocations.  Keep
            # every engine-visible handle on the same concrete device leaf.
            engine.final_hidden_output = hidden
            engine._pending_checkpoints = (
                materialized[1], materialized[2]
            )
            engine.checkpoints[:] = engine._pending_checkpoints
            self._debug_partition("forward", index, "completed")
        self._pending_segment_inputs = tuple(inputs)
        return hidden

    def backward_raw(
        self,
        initial_hidden: torch.Tensor,
        top_gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del initial_hidden  # exact per-segment inputs were captured in forward
        if self._pending_segment_inputs is None:
            raise RuntimeError(
                "segmented resident backward requires a preceding forward"
            )
        # Canonicalize the loss-edge gradient just like every inter-partition
        # dHidden.  Otherwise the top reverse graph absorbs the causal-loss
        # producer while lower partitions see a device-data operand, creating
        # two executable/resource lifecycles for one geometry.
        gradient = self._sync_partition(top_gradient)[0]
        local_arenas_reverse: list[torch.Tensor] = []
        # Consume reverse checkpoints with a shrinking live set.  Retaining a
        # tuple of every forward activation here pins every materialized XLA
        # graph (and therefore every executable's compiler-owned L1 tensors)
        # until the *last* partition finishes.  The reverse traversal only
        # needs one partition input at a time, so retire each handle as soon
        # as its backward owner has synchronized.
        segment_inputs: list[torch.Tensor | None] = list(
            self._pending_segment_inputs
        )
        self._pending_segment_inputs = None
        capture_path = os.environ.get("TT_FINETUNE_DEBUG_SEGMENT_BACKWARD_CHECKPOINT_PATH")
        if capture_path:
            self._diagnostic_backward_invocations = getattr(
                self, "_diagnostic_backward_invocations", 0
            ) + 1
            requested_invocation = int(os.environ.get(
                "TT_FINETUNE_DEBUG_SEGMENT_BACKWARD_CHECKPOINT_INVOCATION", "1"
            ))
            if requested_invocation < 1:
                raise ValueError("backward capture invocation must be positive")
            if self._diagnostic_backward_invocations != requested_invocation:
                capture_path = None
        capture_segment = int(os.environ.get(
            "TT_FINETUNE_DEBUG_SEGMENT_BACKWARD_CHECKPOINT_SEGMENT",
            str(len(self.segment_engines) - 1),
        )) if capture_path else -1
        if capture_path and not 0 <= capture_segment < len(self.segment_engines):
            raise ValueError("backward capture segment is out of range")
        for index in reversed(range(len(self.segment_engines))):
            engine = self.segment_engines[index]
            segment_input = segment_inputs[index]
            if segment_input is None:
                raise AssertionError("resident segment input retired too early")
            self._debug_partition("backward", index, "started")
            capture_here = bool(capture_path and index == capture_segment)
            incoming_host = gradient.detach().cpu() if capture_here else None
            forward_capture = None
            if capture_here:
                forward_capture = {
                    "layers": engine.packed.shape.layers,
                    "layer_allocated_pages": engine.layer_allocated_pages,
                    "layout": engine.diagnostic_forward_layout,
                    "arenas": [arena.detach().cpu() for arena in engine.checkpoints],
                    "parameters": engine.packed.logical_state(
                        engine.optimizer_state.detach().cpu()[:engine.packed.trainable_pages.shape[0]]
                    ),
                }
            capture_stage = os.environ.get(
                "TT_FINETUNE_DEBUG_SEGMENT_BACKWARD_CAPTURE_STAGE"
            ) if capture_here else None
            previous_owner = engine.backward_owner if capture_stage else None
            if capture_stage:
                # Replace only the selected invocation's diagnostic consumer.
                # Earlier training steps and upper partitions retain their
                # original owner; checkpoint compatibility is never bypassed.
                from tt_finetune.kernels.tt_lang_multi_layer_gradient_arena_schedule import (
                    build_tt_lang_multi_layer_gradient_arena_schedule,
                )
                engine.backward_owner = build_tt_lang_multi_layer_gradient_arena_schedule(
                    **{**engine._backward_owner_kwargs,
                       "debug_top_attention_stage": capture_stage}
                )
            try:
                arena, gradient = engine.backward_raw(segment_input, gradient)
                arena, gradient = self._sync_partition(arena, gradient)
            finally:
                if previous_owner is not None:
                    engine.backward_owner = previous_owner
            if capture_here:
                path = Path(capture_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "segment": index,
                    "backward_invocation": self._diagnostic_backward_invocations,
                    "capture_stage": capture_stage,
                    "forward": forward_capture,
                    "incoming_gradient": incoming_host,
                    "returned_gradient": gradient.detach().cpu(),
                    "arena": arena.detach().cpu(),
                    "gradient_plan": self.packed_partitions[index].gradient_plan,
                }, path)
                raise RuntimeError(f"resident segment backward diagnostic captured at {path}")
            self._debug_host_fence(arena, f"backward_{index}")
            self._debug_host_fence(gradient, f"backward_dx_{index}")
            engine.gradient_output = arena
            engine.final_input_gradient_output = gradient
            # The forward output is dead once this partition's reverse owner
            # has consumed its checkpoints and incoming gradient.  Do not pin
            # one materialized activation per segment through the global
            # clipping/optimizer boundary.
            engine.final_hidden_output = None
            local_arenas_reverse.append(arena)
            segment_inputs[index] = None
            del segment_input
            self._debug_partition("backward", index, "completed")

        local_arenas = tuple(reversed(local_arenas_reverse))
        full_arena = merge_partition_gradient_arenas(
            local_arenas,
            local_scratch_rows=tuple(
                item.gradient_plan.scratch_pages * 32
                for item in self.packed_partitions
            ),
            full_scratch_rows=self.packed.gradient_plan.scratch_pages * 32,
            expected_shape=self.packed.gradient_plan.physical_shape,
        )
        # The merge is a device-side concatenation of every local arena.  If
        # left lazy, clipping/AdamW inherits all partition result graphs and
        # recreates an unbounded full-stack executable at the update edge.
        # Retire it as one canonical packed device buffer first.
        full_arena = self._sync_partition(full_arena)[0]
        self._debug_host_fence(full_arena, "gradient_merge")
        return full_arena, gradient

    def configure_gradient_clipping(self,maximum):
        if (self._pending_segment_inputs is not None or
                any(engine._pending_checkpoints is not None for engine in self.segment_engines)):
            raise RuntimeError('gradient policy requires an idle training owner')
        self.update_engine.configure_gradient_clipping(maximum)

    def clip_adamw(
        self,
        gradients: torch.Tensor,
        scalars: AdamWScalars,
    ) -> torch.Tensor:
        updated = self.update_engine.clip_adamw(
            gradients,
            scalars,
            # Keep the global reduction barrier on device, but do not let the
            # AdamW graph inherit the segmented merge and clipping programs.
            clipped_boundary=lambda value: self._sync_partition(value)[0],
            # Initial uploads, scalar construction and the previous AdamW
            # result have all already executed at this point.  Replace their
            # Python wrappers with canonical device-data leaves so the next
            # update contains only the four descriptor-owned AdamW programs.
            adamw_input_boundary=self._sync_partition,
        )
        # The returned wrapper still owns the custom-call result graph even
        # though the DPS destination is materialized.  Canonicalize it here,
        # before callers log, checkpoint, or construct the next partitioned
        # step, and make that leaf the one authoritative packed state handle.
        updated = self._sync_partition(updated)[0]
        self.update_engine.optimizer_state = updated
        # The owner toggled the next-output index when it submitted AdamW.
        # Replace the just-written DPS destination wrapper too: retaining its
        # old wrapper alongside the new state produces different tensor IDs
        # for the same XLAData at the next step's input boundary.
        outputs = list(self.update_engine._optimizer_outputs)
        outputs[self.update_engine._optimizer_output_index ^ 1] = updated
        self.update_engine._optimizer_outputs = tuple(outputs)
        self.update_engine.optimizer_output = updated
        self._segment_states_current = False
        return updated

    def backward_clip_adamw(
        self,
        initial_hidden: torch.Tensor,
        top_gradient: torch.Tensor,
        scalars: AdamWScalars,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gradients, final_input_gradient = self.backward_raw(
            initial_hidden, top_gradient
        )
        return self.clip_adamw(gradients, scalars), final_input_gradient

    def step(
        self,
        initial_hidden: torch.Tensor,
        loss_and_top_gradient: Callable[
            [torch.Tensor], tuple[torch.Tensor, torch.Tensor]
        ],
        scalars: AdamWScalars,
    ) -> ResidentStepResult:
        final_hidden = self.forward_hidden(initial_hidden)
        loss, top_gradient = loss_and_top_gradient(final_hidden)
        state, final_input_gradient = self.backward_clip_adamw(
            initial_hidden, top_gradient, scalars
        )
        return ResidentStepResult(
            loss=loss,
            final_hidden=final_hidden,
            final_input_gradient=final_input_gradient,
            optimizer_state=state,
        )

    def step_tokens(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        edges: CausalLMDeviceEdges,
        scalars: AdamWScalars,
    ) -> ResidentStepResult:
        shape = self.packed.shape
        expected_tokens = (1, shape.sequence_length)
        if tuple(input_ids.shape) != expected_tokens:
            raise ValueError(
                f"resident runtime input_ids must have shape {expected_tokens}"
            )
        if tuple(labels.shape) != expected_tokens:
            raise ValueError(
                f"resident runtime labels must have shape {expected_tokens}"
            )
        if edges.hidden_features != shape.hidden_features:
            raise ValueError("causal-LM edges do not match the resident stack")
        initial_hidden = edges.embed(input_ids)
        return self.step(
            initial_hidden,
            lambda final_hidden: edges.loss_and_top_gradient(
                final_hidden, labels
            ),
            scalars,
        )


__all__ = [
    "SegmentedResidentStackEngine",
    "merge_partition_gradient_arenas",
    "partition_optimizer_state",
]
