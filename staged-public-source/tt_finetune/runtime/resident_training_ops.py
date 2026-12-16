"""Public training-loop adapter for the packed resident causal-LM executor."""

from __future__ import annotations

from .dense_lora_input_dropout import dropout_state_controller

import hashlib
import os
from pathlib import Path
from time import perf_counter
import math
from typing import Any, Sequence

import torch

from .execution_runtime import ResidentCausalLMExecutor
from .resident_engine import AdamWScalars


def _full_tile(
    value: float, *, dtype: torch.dtype, device: torch.device,
) -> torch.Tensor:
    # A host-backed XLA input keeps the scalar as runtime data rather than a
    # value-specialized executable constant.
    from .segmented_resident_engine import stream_initialized_input
    return stream_initialized_input("optimizer.scalar_tile", torch.full((32, 32), value, dtype=dtype), device)


def _adamw_scalars(
    *,
    step: torch.Tensor,
    learning_rate: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float,
    device: torch.device,
) -> AdamWScalars:
    """Match the accepted capturable torch.optim.AdamW scalar spelling."""

    correction1 = 1 - beta1**step
    correction2 = 1 - beta2**step
    negative_step_size = -(learning_rate / correction1)
    denominator_scale = correction2.sqrt() * negative_step_size
    scaled_epsilon = epsilon / negative_step_size
    scalar_tile = torch.ones((32, 32), dtype=torch.float32, device=device)
    return AdamWScalars(
        _full_tile(
            1.0 - learning_rate * weight_decay,
            dtype=torch.bfloat16,
            device=device,
        ),
        scalar_tile * denominator_scale,
        scalar_tile * scaled_epsilon,
    )


def _adamw_schedule_steps(count: int, *, device: torch.device) -> list[torch.Tensor]:
    """Preserve capturable AdamW's first-step versus evolving-step contract.

    The initial zero step is a lazy constant in the safe optimizer. Subsequent
    steps consume its materialized device state. Folding every step's bias
    correction on the host instead changes TTNN power/divide rounding, even
    when gradients and both updated moments are identical. Use host-backed
    tensor operands for the later integer counters so their scalar arithmetic
    actually runs on the accelerator. This prepares only a schedule; it does
    not introduce a host read or a scalar compile into the training loop.
    """
    if count < 0:
        raise ValueError("AdamW schedule length must be nonnegative")
    if count == 0:
        return []
    first = torch.tensor(0.0, dtype=torch.float32, device=device) + 1.0
    if count == 1:
        return [first]
    # A vector remains a data input to XLA, unlike its special scalar 0/1
    # constants. Every later step retains the reference's explicit +1.
    from .segmented_resident_engine import stream_initialized_input
    previous_steps = stream_initialized_input("optimizer.previous_steps",
                                              torch.arange(max(32, count), dtype=torch.float32), device)
    return [first] + [previous_steps[index] + 1.0 for index in range(1, count)]


def _validate_resident_logical_ceiling(batch,*,logical_ceiling,physical_ceiling,ignored_index,
                                       pad_to_multiple_of=1):
    """Validate an already padded HOST data batch, never rewrite its targets.

    Used only for an explicitly admitted irregular context. Existing aligned
    and frozen resident contracts do not enter this additional boundary.
    """
    from .physical_geometry import SequenceGeometry
    geometry=SequenceGeometry(logical_ceiling, pad_to_multiple_of)
    if not geometry.padding or physical_ceiling!=geometry.physical_sequence_length:
        raise ValueError('logical tail requires its exact prepared physical envelope')
    ids,labels=batch.get('input_ids'),batch.get('labels')
    if (not isinstance(ids,torch.Tensor) or not isinstance(labels,torch.Tensor)
            or ids.device.type!='cpu' or labels.device.type!='cpu'
            or ids.ndim!=2 or labels.ndim!=2 or ids.shape[0]!=labels.shape[0]
            or ids.shape[1]<=0 or ids.shape[1]>physical_ceiling
            or labels.shape[1] not in (ids.shape[1],ids.shape[1]-1)):
        raise ValueError('logical tail requires the actual host input and label rows')
    length=int(ids.shape[1]);shift=length-int(labels.shape[1])
    if length>logical_ceiling:
        if bool((labels[:,logical_ceiling-shift:]!=int(ignored_index)).any()):
            raise ValueError('physical padding past the logical ceiling must have ignored labels')
        mask=batch.get('attention_mask')
        if mask is not None:
            if (not isinstance(mask,torch.Tensor) or mask.device.type!='cpu' or mask.shape!=ids.shape
                    or bool((mask[:,logical_ceiling:]!=0).any())):
                raise ValueError('physical padding past the logical ceiling must be masked')
    return min(length,logical_ceiling)


def _select_resident_geometry(executor,batch):
    """Bind the actual idle B/S and matching head for training or inference."""
    engine=executor.engine
    physical_batch,physical_sequence=executor.plan.batch_size,executor.plan.sequence_length
    select_geometry=getattr(engine,'select_geometry',None)
    select_bucket=getattr(engine,'select_sequence_bucket',None)
    if callable(select_geometry)or callable(select_bucket):
        ids=batch.get('input_ids')
        if ids is None or ids.ndim!=2:raise ValueError('resident execution requires rank-2 input_ids')
        if callable(select_geometry):
            select_geometry(int(ids.shape[0]),int(ids.shape[1]))
            physical_batch=engine.selected_batch_size
        else:select_bucket(int(ids.shape[1]))
        physical_sequence=engine.selected_sequence_bucket
    bind_geometry=getattr(executor.edges,'bind_execution_geometry',None)
    if callable(bind_geometry):bind_geometry(engine)
    return physical_batch,physical_sequence


def _normalize_resident_batch(
    batch: Any,
    *,
    physical_batch: int,
    physical_sequence: int,
    ignored_index: int,
    dynamic_position_ids: bool = False,
) -> tuple[dict[str, Any], int]:
    """Map a compatible logical token bucket onto one physical executable.

    The qualified resident owners are shape-static.  A smaller right-padded
    causal-text bucket can nevertheless share the largest executable without
    changing the useful-token computation: the suffix has ignored labels and
    real causal rows cannot attend to later padded tokens.  Keeping this
    normalization explicit makes the logical/physical boundary independently
    testable and prevents an accidental executable rebuild per data bucket.
    """

    normalized = dict(batch)
    input_ids = normalized.get("input_ids")
    labels = normalized.get("labels")
    if (
        input_ids is None
        or labels is None
        or input_ids.ndim != 2
        or labels.ndim != 2
    ):
        raise ValueError(
            "resident execution requires rank-2 input_ids and labels"
        )
    logical_batch, logical_sequence = map(int, input_ids.shape)
    if logical_batch != physical_batch:
        raise ValueError(
            "resident batch size differs from its executable: "
            f"{logical_batch} != {physical_batch}"
        )
    if (
        logical_sequence <= 0
        or logical_sequence > physical_sequence
        or logical_sequence % 32
    ):
        raise ValueError(
            "resident logical sequence bucket must be a positive 32-token "
            f"multiple no larger than {physical_sequence}; got {logical_sequence}"
        )

    position_ids = normalized.get("position_ids")
    if position_ids is not None:
        if tuple(position_ids.shape) != (physical_batch, logical_sequence):
            raise ValueError(
                "resident position_ids must match the logical input geometry"
            )
        expected_positions = torch.arange(
            logical_sequence,
            device=position_ids.device,
            dtype=position_ids.dtype,
        ).reshape(1, -1).expand(physical_batch, -1)
        if not dynamic_position_ids and not bool(torch.equal(position_ids, expected_positions)):
            raise ValueError(
                "resident execution currently requires canonical position_ids"
            )

    attention_mask = normalized.get("attention_mask")
    if attention_mask is not None and tuple(attention_mask.shape) != (
        physical_batch,
        logical_sequence,
    ):
        raise ValueError(
            "resident attention_mask must match the logical input geometry"
        )

    # Some internal exact-reference fixtures carry already-shifted S-1
    # targets.  Reconstruct the canonical unshifted label row before applying
    # the same right-padding rule used by ordinary dataset batches.
    if tuple(labels.shape) == (physical_batch, logical_sequence - 1):
        labels = torch.nn.functional.pad(
            labels, (1, 0), value=int(ignored_index)
        )
    elif tuple(labels.shape) != (physical_batch, logical_sequence):
        raise ValueError(
            "resident labels differ from the logical sequence bucket: "
            f"labels={tuple(labels.shape)}, input={tuple(input_ids.shape)}"
        )

    suffix = physical_sequence - logical_sequence
    if suffix:
        normalized["input_ids"] = torch.nn.functional.pad(
            input_ids, (0, suffix), value=0
        )
        labels = torch.nn.functional.pad(
            labels, (0, suffix), value=int(ignored_index)
        )
        if attention_mask is not None:
            normalized["attention_mask"] = torch.nn.functional.pad(
                attention_mask, (0, suffix), value=0
            )
        if position_ids is not None:
            normalized["position_ids"] = (torch.nn.functional.pad(position_ids,(0,suffix),value=0)
                if dynamic_position_ids else torch.arange(physical_sequence,device=position_ids.device,
                    dtype=position_ids.dtype).reshape(1,-1).expand(physical_batch,-1))
    normalized["labels"] = labels
    return normalized, logical_sequence


class ResidentOptimizerCheckpoint:
    """Small optimizer-shaped object consumed by the existing checkpoint API."""

    def __init__(self, operations: "ResidentTrainingOps") -> None:
        self.operations = operations
        self.param_groups = [{"lr": operations.current_learning_rate}]

    def state_dict(self) -> dict[str, Any]:
        return {
            **self.operations.executor.packed_state_dict(),
            "optimizer_step": self.operations.optimizer_steps,
            "learning_rate_index": self.operations.optimizer_steps,
            "completed_micro_steps": self.operations.completed_micro_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        controller=dropout_state_controller(self.operations.executor.engine)
        step=state.get("optimizer_step",0)
        micro=state.get("completed_micro_steps",step)
        if type(step)is not int or type(micro)is not int or not 0<=step<=micro:
            raise ValueError("resident checkpoint has invalid optimizer/microstep clocks")
        if step>=len(self.operations.learning_rates):
            raise ValueError("resident checkpoint optimizer step is outside the scheduler horizon")
        if controller is not None:
            frame=controller.validate_state_dict(state.get('dense_dropout_state'))
            if frame.microstep!=micro:
                raise ValueError('native dropout microstep differs from completed microbatch clock')
        self.operations.executor.load_packed_state_dict(state)
        if getattr(self.operations,'_uses_optimizer_data_inputs',False):
            # The restored immutable input must be a real completed device
            # owner before capture/launch, rather than a deferred HOST upload
            # first encountered inside optimizer execution. Reuse the existing
            # canonical boundary; no new optimizer arithmetic or shadow state.
            engine=self.operations.executor.engine
            value,=engine.canonicalize_device_tensors(engine.optimizer_state)
            if isinstance(value,tuple):
                from .dense_projection import DenseDestinations
                retained=[];restored=[]
                for index,lane in enumerate(value):
                    destinations=DenseDestinations(lane.device,namespace=139581+index)
                    if lane.dtype==torch.float32:
                        from ..kernels.tt_lang_fp32_physical_state_merge import FP32PhysicalStateMergePlan as Plan,build_fp32_physical_state_merge as build
                    else:
                        from ..kernels.tt_lang_physical_state_merge import PhysicalStateMergePlan as Plan,build_physical_state_merge as build
                    copy=build(Plan(lane.shape[0],()))
                    destination=destinations.buffer('restored_optimizer_input',tuple(lane.shape),dtype=lane.dtype)
                    restored.append(engine.canonicalize_device_tensors(copy(lane,lane,destination))[0])
                    retained.append((destinations,copy))
                engine.optimizer_state=tuple(restored)
                self.operations._restored_optimizer_input_owner=tuple(retained)
                self.operations.set_micro_step(micro);self.operations.set_optimizer_step(step)
                return
            from ..kernels.tt_lang_physical_state_merge import PhysicalStateMergePlan,build_physical_state_merge
            from .dense_projection import DenseDestinations
            destinations=DenseDestinations(value.device,namespace=139581)
            if value.dtype==torch.float32:
                from ..kernels.tt_lang_fp32_physical_state_merge import FP32PhysicalStateMergePlan,build_fp32_physical_state_merge
                copy=build_fp32_physical_state_merge(FP32PhysicalStateMergePlan(value.shape[0],()))
            else:copy=build_physical_state_merge(PhysicalStateMergePlan(value.shape[0],()))
            destination=destinations.buffer('restored_optimizer_input',tuple(value.shape),dtype=value.dtype)
            engine.optimizer_state,=engine.canonicalize_device_tensors(copy(value,value,destination))
            self.operations._restored_optimizer_input_owner=(destinations,copy)
        self.operations.set_micro_step(micro)
        self.operations.set_optimizer_step(step)

    def zero_grad(self, *args: Any, **kwargs: Any) -> None:
        return None


class ResidentTrainingOps:
    """Expose the frozen resident owner through :class:`TrainingLoop`.

    The resident engine already owns backward, clipping and AdamW.  This class
    maps the public loop's phase methods onto that owner without materializing
    logical gradients or parameters between steps.
    """

    def __init__(
        self,
        *,
        executor: ResidentCausalLMExecutor,
        device_manager: Any,
        learning_rates: Sequence[float],
        beta1: float,
        beta2: float,
        epsilon: float,
        weight_decay: float,
        initial_step: int = 0,
        initial_micro_step: int | None = None,
        profile_phases: bool = False,
        audit_gradients: bool = False,
        audit_device_inputs: bool = False,
        max_grad_norm: float | None = 1.0,
        allow_dynamic_optimizer_inputs: bool = False,
        lora_plus_lr_ratio: float | None = None,
        optimizer_schedule_changes: bool = False,
        execution_graph_layout: str = "auto",
        prepared_dense_update_geometries: tuple[tuple[int, int], ...] | None = None,
        prepared_dense_training_horizon: int | None = None,
        prepared_dense_frame_windows: tuple[tuple[tuple[int, int], ...], ...] | None = None,
    ) -> None:
        if not learning_rates:
            raise ValueError("resident training requires at least one learning rate")
        self.executor = executor
        self._dense_frame_bounds = None
        if prepared_dense_frame_windows is not None:
            from itertools import accumulate
            if (prepared_dense_update_geometries is not None or not prepared_dense_frame_windows
                    or not all(prepared_dense_frame_windows)):
                raise ValueError("Expected one nonempty prepared frame list per optimizer step")
            self._dense_frame_bounds = tuple(accumulate(map(len, prepared_dense_frame_windows), initial=0))
            prepared_dense_update_geometries = tuple(
                frame for frames in prepared_dense_frame_windows for frame in frames)
        self._prepared_dense_update_geometries = prepared_dense_update_geometries
        self._dense_geometry_last_use = {}
        self._completed_dense_chain = None
        if prepared_dense_update_geometries is not None:
            from .dense_buckets import BucketedDenseTrainingEngine

            engine = executor.engine
            steps = len(prepared_dense_frame_windows or prepared_dense_update_geometries)
            if (not isinstance(engine, BucketedDenseTrainingEngine) or initial_step != 0
                    or not 1 <= steps <= len(learning_rates)
                    or any(type(batch) is not int or batch != engine.selected_batch_size
                           or sequence not in engine.sequence_buckets
                           for batch, sequence in prepared_dense_update_geometries)):
                raise ValueError('Dense scratch retirement requires the admitted prepared update cadence')
            # Scheduler values can include the rate after the last committed update.
            if (prepared_dense_training_horizon is not None and initial_micro_step in (None, 0)
                    and steps == prepared_dense_training_horizon
                    and engine.supports_completed_chain_retirement()):
                self._dense_geometry_last_use = {
                    geometry: index for index, geometry in enumerate(prepared_dense_update_geometries, 1)}
        self.dense_chain_retirement = {
            'enabled': bool(self._dense_geometry_last_use),
            'retired_count': 0,
            'retired_sequence_buckets': [],
            'backward_layer_scratch': {},
        }
        if execution_graph_layout not in ("auto","phase_split","monolithic"):
            raise ValueError("Unknown Native execution graph layout")
        self.execution_graph_layout=execution_graph_layout
        if max_grad_norm is not None and (type(max_grad_norm) not in (int,float) or not math.isfinite(max_grad_norm) or max_grad_norm<=0):
            raise ValueError('selected resident gradient policy requires positive finite maximum or None')
        self.max_grad_norm=max_grad_norm
        configure=getattr(executor.engine,'configure_gradient_clipping',None)
        if callable(configure):configure(max_grad_norm)
        elif max_grad_norm != 1.0:
            raise RuntimeError('selected engine has no explicit raw-gradient processing owner')
        self.device_manager = device_manager
        self.learning_rates = tuple(float(value) for value in learning_rates)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.weight_decay = float(weight_decay)
        self.profile_phases = bool(profile_phases)
        self.debug_phase_markers = os.environ.get(
            "TT_FINETUNE_DEBUG_PHASE_MARKERS", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.audit_gradients = bool(audit_gradients)
        self.audit_device_inputs = bool(audit_device_inputs)
        self.phase_seconds: dict[str, list[float]] = {}
        self.optimizer_steps = 0
        if initial_micro_step is not None and (type(initial_micro_step)is not int or initial_micro_step<initial_step):
            raise ValueError("resident initial microstep must cover all completed updates")
        self._completed_micro_steps = initial_step if initial_micro_step is None else initial_micro_step
        self._microstep_clock_explicit = initial_micro_step is not None
        self._loss_divisor = 1
        self._gradient_window = None
        self._update_window_prefix = None
        self.current_learning_rate = self.learning_rates[0]
        self.set_optimizer_step(initial_step)
        self.optimizer = ResidentOptimizerCheckpoint(self)

        self._initial_hidden: torch.Tensor | None = None
        self._top_gradient: torch.Tensor | None = None
        self._raw_gradients: torch.Tensor | None = None
        self._pending_loss: torch.Tensor | None = None
        self._update_window_losses = []
        self._audited_micro_loss_values = {}
        self._clip_requested = False
        self.gradient_audit: dict[str, Any] | None = None
        self.evolving_audit: list[dict[str, Any]] = []
        self._audited_loss_value: float | None = None
        self._audited_loss_identity: int | None = None
        self.last_gradient_norm: float | None = None
        self.last_clip_coefficient: float | None = None
        self.last_gradient_multiplier: float | None = None
        self.last_gradient_diagnostics: list[dict[str, Any]] = []
        self.last_host_batch_signature: str | None = None
        self.last_device_batch_signature: str | None = None
        self.logical_sequence_lengths_seen: set[int] = set()
        self.physical_sequence_lengths_seen: set[int] = set()
        self.physical_sequence_length = int(executor.plan.sequence_length)
        self.tt_clip_mode = "disabled_raw_passthrough" if max_grad_norm is None else "resident_packed_exact_norm"

        materialize_device_state = getattr(
            self.executor.engine, "materialize_device_state", None
        )
        if callable(materialize_device_state):
            materialize_device_state()

        # Preserve the accepted accelerator-side scalar evaluation.  The
        # small runtime tiles are prepared once and reused; no per-step host
        # scalar graph or value-specialized compile is introduced.
        device = self.executor.engine.device
        self._scalar_schedule: list[AdamWScalars | None] = []
        self._dynamic_optimizer_inputs=None
        self._optimizer_input_receipts=[]
        self._optimizer_input_generation=None
        plural_state=executor.packed.abi_version=='plural_typed_matrix_parameters_v1'
        state_fp32=(any(lane.trainable_pages.dtype==torch.float32 for lane in executor.packed.typed_lanes.lanes)
            if plural_state else executor.packed.trainable_pages.dtype==torch.float32)
        source_coefficient_fp32=(getattr(executor.engine,'lora_input_dropout_runtime',None)is not None and state_fp32)
        self._uses_optimizer_data_inputs=((allow_dynamic_optimizer_inputs is True or source_coefficient_fp32 or plural_state)and
            (optimizer_schedule_changes is True or lora_plus_lr_ratio is not None or len(set(self.learning_rates))>1
             or state_fp32 or plural_state
             or executor.packed.abi_version=='typed_matrix_parameters_v1'
             or any(value==0 for value in self.learning_rates)
             or (not plural_state and any(hasattr(region,'parameter_shape')for region in executor.packed.regions))
             or self.beta1!=.9 or self.beta2!=.999 or self.epsilon!=1e-8))
        if self._uses_optimizer_data_inputs:
            if any(not math.isfinite(rate)or rate<0 for rate in self.learning_rates):
                raise ValueError('source-typed optimizer requires finite nonnegative learning rates')
            from .native_optimizer_inputs import scheduled_parameter_multipliers

            multipliers = (scheduled_parameter_multipliers(executor.model, lora_plus_lr_ratio)
                           if lora_plus_lr_ratio is not None else dict.fromkeys(executor.packed.logical_state(), 1.0))
            executor.engine.update_engine.configure_scheduled_optimizer(multipliers=multipliers,
                beta1=self.beta1,beta2=self.beta2,epsilon=self.epsilon,weight_decay=self.weight_decay)
            self._scalar_schedule=[None]*len(self.learning_rates)
            return
        schedule_steps = _adamw_schedule_steps(len(self.learning_rates), device=device)
        for step_value, learning_rate in zip(schedule_steps, self.learning_rates):
            if learning_rate == 0:
                # Schedulers also report a rate after the last update. Leave a
                # zero entry unprepared and reject it only if an update uses it.
                self._scalar_schedule.append(None)
                continue
            self._scalar_schedule.append(_adamw_scalars(
                step=step_value,
                learning_rate=learning_rate,
                beta1=self.beta1,
                beta2=self.beta2,
                epsilon=self.epsilon,
                weight_decay=self.weight_decay,
                device=device,
            ))
        canonicalize = getattr(
            self.executor.engine, "canonicalize_device_tensors", None
        )
        if callable(canonicalize):
            self._scalar_schedule = [
                None if scalars is None else AdamWScalars(*canonicalize(
                    scalars.decay_factor,
                    scalars.denominator_scale,
                    scalars.scaled_epsilon,
                ))
                for scalars in self._scalar_schedule
            ]
        else:
            import torch_xla

            scalar_tensors = [
                value
                for scalars in self._scalar_schedule
                if scalars is not None
                for value in (
                    scalars.decay_factor,
                    scalars.denominator_scale,
                    scalars.scaled_epsilon,
                )
            ]
            for scalar in scalar_tensors:
                torch_xla._XLAC._xla_sync_multi(
                    [scalar], devices=[], wait=True, sync_xla_data=True
                )

    def set_optimizer_step(self, step: int) -> None:
        if step < 0 or step >= len(self.learning_rates):
            raise ValueError(
                f"resident optimizer step {step} is outside the scheduler horizon"
            )
        self.optimizer_steps = int(step)
        controller=dropout_state_controller(self.executor.engine)
        if controller is not None:
            controller.set_microstep(self.completed_micro_steps if getattr(self,'_microstep_clock_explicit',False) else int(step))
        self.current_learning_rate = self.learning_rates[step]
        if hasattr(self, "optimizer"):
            self.optimizer.param_groups[0]["lr"] = self.current_learning_rate

    @property
    def completed_micro_steps(self):
        controller=dropout_state_controller(self.executor.engine)
        if hasattr(self,'_completed_micro_steps'):return self._completed_micro_steps
        return controller.state_dict()['microstep'] if controller is not None else self.optimizer_steps

    def set_micro_step(self,micro):
        if type(micro)is not int or micro<0:
            raise ValueError("resident completed microstep must be a nonnegative integer")
        self._completed_micro_steps=micro
        self._microstep_clock_explicit=True
        controller=dropout_state_controller(self.executor.engine)
        if controller is not None:controller.set_microstep(micro)

    def _record(self, name: str, started: float) -> None:
        if self.profile_phases:
            self.phase_seconds.setdefault(name, []).append(
                perf_counter() - started
            )

    def _debug_phase(self, name: str, state: str) -> None:
        """Emit an opt-in marker around a synchronized resident phase.

        This deliberately remains independent of phase profiling: it is used
        to identify the exact device boundary that has not returned when a
        first execution is compiling or waiting on silicon.
        """

        if self.debug_phase_markers:
            print(
                f"TT_FINETUNE_RESIDENT_PHASE {name} {state}",
                flush=True,
            )

    def _device_barrier(self, *tensors: torch.Tensor, terminal=False) -> None:
        """Submit one accepted resident phase and wait for completion.

        The qualified five-call schedule is materially faster on the current
        PJRT/TT-Metal stack than asking XLA to co-lower all resident owners and
        the generic causal edge into one large executable.  These are device
        execution boundaries, not host tensor round-trips; packed parameters,
        checkpoints and gradients remain device resident throughout.
        """

        if (getattr(self,"execution_graph_layout","auto")=="monolithic" and not terminal
                and not self.profile_phases and self._gradient_window is None):
            # Internal layer/NoC/lifetime canonicalization remains mandatory.
            # Only redundant public phase materialization is deferred.
            return
        import torch_xla
        if (hasattr(self.executor.engine, "partition_layer_counts")
                or getattr(self.executor.engine, "synchronize_phase_outputs_only", False) is True):
            authority = tuple(tensors) or (
                self.executor.engine.optimizer_state,
            )
            def leaves(values):
                return [leaf for item in values for leaf in(leaves(item)if isinstance(item,tuple)else[item])]
            torch_xla._XLAC._xla_sync_multi(
                leaves(authority),
                devices=[],
                wait=True,
                sync_xla_data=True,
            )
        else:
            torch_xla.sync(wait=True)

    @staticmethod
    def _signature(batch: Any) -> str:
        digest = hashlib.sha256()
        for name in ("input_ids", "labels"):
            value = batch.get(name)
            if value is None:
                continue
            host = value.detach().cpu().contiguous()
            digest.update(name.encode())
            digest.update(str(tuple(host.shape)).encode())
            digest.update(host.numpy().tobytes())
        return digest.hexdigest()[:20]

    @staticmethod
    def _tensor_hash(value: torch.Tensor) -> str:
        host = value.detach().cpu().contiguous()
        return hashlib.sha256(
            host.reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    @classmethod
    def _logical_hashes(
        cls, values: dict[str, torch.Tensor],
    ) -> dict[str, str]:
        return {
            name: cls._tensor_hash(value)
            for name, value in sorted(values.items())
        }

    def zero_grad(self) -> None:
        started = perf_counter()
        if any(value is not None for value in (
            self._initial_hidden,
            self._top_gradient,
            self._raw_gradients,
            self._pending_loss,
        )):
            raise RuntimeError("resident step state was not fully consumed")
        self._clip_requested = False
        self._record("zero_grad", started)

    def begin_update_window(self, actual_microbatches: int) -> None:
        from .loss_backward import require_loss_divisor
        require_loss_divisor(actual_microbatches)
        bounds = getattr(self, "_dense_frame_bounds", None)
        if bounds is not None and (bounds[self.optimizer_steps:self.optimizer_steps + 2] !=
                                   (self.completed_micro_steps, self.completed_micro_steps + actual_microbatches)):
            raise RuntimeError("Dense update differs from the prepared microbatch cadence")
        self._require_optimizer_rate()
        if (getattr(self, '_gradient_window', None) is not None
                or getattr(self,'_update_window_prefix',None)is not None or any(
                value is not None for value in (self._initial_hidden, self._top_gradient,
                                                self._raw_gradients, self._pending_loss))):
            raise RuntimeError('New update window requires all previous training consumers retired')
        from ..training_control import TrainingUpdatePrefix
        prefix=TrainingUpdatePrefix(self.optimizer_steps,self.completed_micro_steps,actual_microbatches)
        self._loss_divisor = actual_microbatches
        self._update_window_losses = []
        self._audited_micro_loss_values = {}
        if actual_microbatches > 1:
            from .native_gradient_window import PackedGradientWindow
            self._gradient_window = PackedGradientWindow(self.executor.engine,
                microbatches=actual_microbatches)
        self._update_window_prefix=prefix

    def _require_optimizer_rate(self) -> None:
        if self.learning_rates[self.optimizer_steps] == 0 and not self._uses_optimizer_data_inputs:
            raise ValueError(
                "A zero learning rate requires the zero-safe scheduled AdamW owner. "
                "The selected packed update divides epsilon by the learning rate."
            )

    def _prepare_optimizer_data_inputs(self):
        step=self.optimizer_steps
        if self._optimizer_input_generation==step:return
        from .native_optimizer_inputs import source_values,field_identity,scheduled_adamw_inputs
        values=source_values(step,self.learning_rates[step]);prepared={};fields=[]
        observer=getattr(self,'_native_optimizer_input_mark',None)
        for role,value in values.items():
            if observer is not None:observer(role,'begin')
            prepared[role],=self.executor.engine.canonicalize_device_tensors(value.to(self.executor.engine.device))
            if observer is not None:observer(role,'end')
            fields.append(field_identity(role,value))
        self._dynamic_optimizer_inputs=scheduled_adamw_inputs(
            prepared,initial_update=step==0,device=self.executor.engine.device)
        self._optimizer_input_generation=step
        self._optimizer_input_receipts.append(dict(previous_optimizer_step=step,fields=fields,
            literal_first_counter=step==0,source_numerical_arithmetic_unchanged=True))

    def _prepare_batch_with_initial_hidden(self, batch: Any,*,training=True):
        prefix=getattr(self,'_update_window_prefix',None)
        if training and prefix is not None:
            prefix.require_position(optimizer_step=self.optimizer_steps,completed_microstep=self.completed_micro_steps)
            if prefix.completed>=prefix.microbatches:
                raise RuntimeError('Finish the actual optimizer update before preparing another microbatch')
        runtime=getattr(self.executor.engine,'lora_input_dropout_runtime',None)
        if runtime is not None:
            actual_B,actual_S=map(int,batch['input_ids'].shape)
            self.executor.engine.select_geometry(actual_B,actual_S)
            runtime.prepare(sequence=actual_S,batch_size=actual_B,microstep=self.completed_micro_steps,training=training)
        if training and getattr(self,'_uses_optimizer_data_inputs',False):
            self._prepare_optimizer_data_inputs()
        frame_owner = getattr(self.executor.engine, "attention_frames", None)
        if frame_owner is not None:
            if not training or 'attention_mask' not in batch:
                raise ValueError("Frame-bound attention requires the actual training key mask")
            frame_owner.prepare(batch["attention_mask"])
        prepare_hidden = getattr(self.executor.edges, "prepare_initial_hidden", None)
        if callable(prepare_hidden)and getattr(self.executor.edges,'requires_native_module_input',False):
            controller=dropout_state_controller(self.executor.engine)
            if controller is not None:
                controller.set_microstep(getattr(self,'_completed_micro_steps',self.optimizer_steps))
            prepared=self.device_manager.prepare_batch(dict(batch))
            position_options=(dict(position_ids=batch['position_ids'],device_position_ids=prepared['position_ids'])
                if 'position_ids'in batch and getattr(self.executor.edges,'supports_dynamic_position_ids',False)else{})
            initial_hidden=prepare_hidden(batch['input_ids'],training=training,
                device_input_ids=prepared['input_ids'],**position_options)
            from .native_rotary_inputs import bind_dynamic_rotary
            bind_dynamic_rotary(self.executor,initial_hidden,prepared)
            return prepared,initial_hidden
        if callable(prepare_hidden):
            # Dense input owners gather frozen token rows on CPU, but own
            # positional/scalar/normalization operations on the device.
            # Do not transfer an already-device hidden tensor a second time.
            options=(dict(position_ids=batch['position_ids']) if 'position_ids'in batch and
                getattr(self.executor.edges,'supports_dynamic_position_ids',False) else {})
            controller=dropout_state_controller(self.executor.engine)
            if controller is not None:
                controller.set_microstep(getattr(self, '_completed_micro_steps', self.optimizer_steps))
            if (getattr(self.executor.engine,'dropout_controller',None)is not None
                    or getattr(self.executor.edges,'requires_training_lifetime',False)):
                initial_hidden=prepare_hidden(batch['input_ids'],training=training,**options)
            else:
                # Projection-only coefficient inputs do not change frozen
                # input-edge signatures, RNG or arithmetic.
                initial_hidden=prepare_hidden(batch['input_ids'],**options)
            prepared = self.device_manager.prepare_batch(dict(batch))
            from .native_rotary_inputs import bind_dynamic_rotary
            bind_dynamic_rotary(self.executor,initial_hidden,prepared)
            return prepared, initial_hidden
        # Preserve the accepted plain-lookup transfer path and ordering.
        transfer = dict(batch)
        transfer["_tt_resident_initial_hidden"] = self.executor.edges.embed_host(batch["input_ids"])
        prepared = self.device_manager.prepare_batch(transfer)
        initial_hidden=prepared.pop("_tt_resident_initial_hidden")
        from .native_rotary_inputs import bind_dynamic_rotary
        bind_dynamic_rotary(self.executor,initial_hidden,prepared)
        return prepared,initial_hidden

    def _dense_frame_cursor(self, *, before_forward):
        bounds = getattr(self, "_dense_frame_bounds", None)
        start = self.optimizer_steps if bounds is None else bounds[self.optimizer_steps]
        window = getattr(self, "_gradient_window", None)
        cursor = start + (window.completed if window is not None else 0)
        if cursor != self.completed_micro_steps:
            raise RuntimeError("Dense chain retirement lost its prepared frame cursor")
        if window is not None:
            if before_forward:
                window.require_next_microbatch(self.executor.engine)
            else:
                window.require_owner()
        return cursor

    def _remember_completed_chain(self, active):
        # Only after the owning accumulator has materialized the logical fold
        # (or AdamW consumed the final frame) may a retired chain be unbound.
        cursor = self.completed_micro_steps
        engine = self.executor.engine
        if (cursor < len(self._prepared_dense_update_geometries)
                and engine.chain is not engine._initial_chain and engine._ordinary_chain(engine.chain)
                and self._dense_geometry_last_use[active] == cursor):
            chain = engine.chain
            self._completed_dense_chain = (cursor, chain, engine.completed_chain_generation(chain))

    def _select_training_geometry(self, batch):
        if not self._dense_geometry_last_use:
            return _select_resident_geometry(self.executor, batch)
        engine = self.executor.engine
        cadence = self._prepared_dense_update_geometries
        completed = self._dense_frame_cursor(before_forward=True)
        ids = batch.get('input_ids')
        if (ids is None or not 0 <= completed < len(cadence)
                or tuple(ids.shape) != cadence[completed]):
            raise RuntimeError('Dense chain retirement requires the exact next prepared update')
        receipt = self._completed_dense_chain
        expires = False
        if completed:
            previous = (engine.selected_batch_size, engine.selected_sequence_bucket)
            if previous != cadence[completed - 1]:
                raise RuntimeError('Dense chain retirement lost the last committed geometry')
            expires = (engine.chain is not engine._initial_chain and engine._ordinary_chain(engine.chain)
                       and self._dense_geometry_last_use[previous] == completed)
        if expires or receipt is not None:
            if (not expires or receipt is None or receipt[0] != completed
                    or receipt[1] is not engine.chain
                    or engine.completed_chain_generation(receipt[1]) != receipt[2]):
                raise RuntimeError('Dense chain retirement lost its completed generation')
        chosen = _select_resident_geometry(self.executor, batch)
        if receipt is not None:
            engine.retire_completed_chain(receipt[1], receipt[2])
            self._completed_dense_chain = None
            self.dense_chain_retirement['retired_count'] += 1
            self.dense_chain_retirement['retired_sequence_buckets'].append(previous[1])
        return chosen

    def _last_use_backward_options(self, divisor):
        if not self._dense_geometry_last_use:
            return {}
        engine = self.executor.engine
        cadence = self._prepared_dense_update_geometries
        committed = self._dense_frame_cursor(before_forward=False)
        window = getattr(self, "_gradient_window", None)
        active = (engine.selected_batch_size, engine.selected_sequence_bucket)
        if (divisor != (window.microbatches if window is not None else 1)
                or not 0 <= committed < len(cadence) or active != cadence[committed]):
            raise RuntimeError('Dense backward scratch retirement requires its exact prepared microbatch cursor')
        if self._dense_geometry_last_use[active] != committed + 1 or not engine._ordinary_chain(engine.chain):
            return {}
        report = self.dense_chain_retirement['backward_layer_scratch'].setdefault(
            str(active[1]), {'released_layers': 0, 'released_destination_entries': 0})

        def record_release(entries):
            report['released_layers'] += 1
            report['released_destination_entries'] += entries

        return {'on_layer_scratch_retired': record_release}

    def forward_loss(self, batch: Any) -> torch.Tensor:
        from .worker_fences import observe
        observe("forward", self.optimizer_steps)
        started = perf_counter()
        logical_tail=None
        ceiling=getattr(self.executor.engine,'logical_sequence_ceiling',None)
        if ceiling is not None:
            logical_tail=_validate_resident_logical_ceiling(batch,logical_ceiling=ceiling,
                physical_ceiling=self.executor.engine.max_seq_length,ignored_index=self.executor.edges.ignored_index,
                pad_to_multiple_of=getattr(self.executor.engine,'sequence_padding_multiple',1))
        physical_batch,physical_sequence=self._select_training_geometry(batch)
        batch, logical_sequence = _normalize_resident_batch(
            batch,
            physical_batch=physical_batch,
            physical_sequence=physical_sequence,
            ignored_index=int(self.executor.edges.ignored_index),
            dynamic_position_ids=bool(getattr(self.executor.edges,"supports_dynamic_position_ids",False)or
                getattr(self.executor.engine,"native_dynamic_rotary_inputs",None)is not None),
        )
        if logical_tail is not None:logical_sequence=logical_tail
        self.logical_sequence_lengths_seen.add(logical_sequence)
        self.physical_sequence_length = int(physical_sequence)
        self.physical_sequence_lengths_seen.add(int(physical_sequence))
        self.last_host_batch_signature = self._signature(batch)
        # The vocabulary table is frozen and embedding is an exact row
        # selection.  Gather those rows on the host, then transfer the compact
        # activation with the ordinary deterministic batch boundary.  This
        # avoids compiling a standalone vocabulary-scale XLA gather before
        # every new Qwen executable while preserving every selected BF16 bit.
        self._debug_phase("batch_transfer", "started")
        prepared, initial_hidden = self._prepare_batch_with_initial_hidden(batch)
        from .native_batch_context import bind_prepared_attention_context
        bind_prepared_attention_context(self.executor,prepared)
        self._debug_phase("batch_transfer", "completed")
        if self.audit_device_inputs:
            # Device auditing is intentionally opt-in: copying the real batch
            # back to the host is a synchronization boundary and must never be
            # hidden in the ordinary steady-state measurement.
            self.last_device_batch_signature = self._signature(prepared)
            if self.last_host_batch_signature != self.last_device_batch_signature:
                raise RuntimeError(
                    "TT input transfer changed the resident training batch"
                )
        else:
            self.last_device_batch_signature = None
        input_ids = prepared["input_ids"]
        labels = prepared["labels"]
        expected = (
            physical_batch,
            physical_sequence,
        )
        if tuple(input_ids.shape) != expected or tuple(labels.shape) != expected:
            raise ValueError(
                "resident batch geometry differs from its executable: "
                f"input={tuple(input_ids.shape)}, labels={tuple(labels.shape)}, "
                f"expected={expected}"
            )
        phase_started = perf_counter()
        self._debug_phase("embedding", "started")
        # ``initial_hidden`` was materialized together with this exact batch;
        # this barrier is retained as an explicit profiling/ownership edge.
        self._device_barrier(initial_hidden)
        self._debug_phase("embedding", "completed")
        self._record("embedding", phase_started)

        phase_started = perf_counter()
        self._debug_phase("resident_forward", "started")
        if os.environ.get(
            "TT_FINETUNE_DEBUG_SKIP_FORWARD", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            final_hidden = initial_hidden
            self.executor.engine._pending_checkpoints = tuple(
                self.executor.engine.checkpoints
            )
        else:
            final_hidden = self.executor.engine.forward_hidden(initial_hidden)
        self._device_barrier(final_hidden)
        self._debug_phase("resident_forward", "completed")
        self._record("resident_forward", phase_started)

        diagnostic_path = os.environ.get(
            "TT_FINETUNE_DEBUG_FORWARD_CHECKPOINT_PATH"
        )
        diagnostic_step_text = os.environ.get(
            "TT_FINETUNE_DEBUG_FORWARD_CHECKPOINT_STEP"
        )
        diagnostic_step = (
            None if diagnostic_step_text is None else int(diagnostic_step_text)
        )
        current_step = self.optimizer_steps + 1
        if diagnostic_path and (
            diagnostic_step is None or diagnostic_step == current_step
        ):
            original_forward_hidden = None
            recomputed_logits = None
            if os.environ.get("TT_FINETUNE_DIAGNOSTIC_RECOMPUTE_FORWARD", "0") == "1":
                original_forward_hidden = final_hidden.detach().cpu()
                final_hidden = self.executor.engine.recompute_hidden(initial_hidden)
                self._device_barrier(final_hidden)
                edges=self.executor.edges
                recomputed_logits = (edges.project_logits(final_hidden) if hasattr(edges,'project_logits') else
                    torch.nn.functional.linear(edges.final_norm(final_hidden),edges.lm_head_weight)).detach().cpu()
            path = Path(diagnostic_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            segments = getattr(self.executor.engine, "segment_engines", ())
            diagnostic_engine = segments[0] if segments else self.executor.engine
            torch.save(
                {
                    "step": current_step,
                    "preceding_evolving_audit": list(self.evolving_audit),
                    "consumed_parameter_hashes": self._logical_hashes(
                        self.executor.packed.logical_state(
                            self.executor.bounded_to_cpu(
                                self.executor.engine.optimizer_state
                            )[:self.executor.packed.trainable_pages.shape[0]]
                        )
                    ),
                    "input_ids": batch["input_ids"].detach().cpu(),
                    "labels": batch["labels"].detach().cpu(),
                    "host_initial_hidden": host_initial_hidden,
                    "initial_hidden": initial_hidden.detach().cpu(),
                    "checkpoint_hidden": final_hidden.detach().cpu(),
                    "original_forward_hidden": original_forward_hidden,
                    "recomputed_logits": recomputed_logits,
                    "checkpoint_arena": (
                        self.executor.bounded_to_cpu(diagnostic_engine.checkpoints[0])
                    ),
                    "checkpoint_layout": (
                        diagnostic_engine.diagnostic_forward_layout
                    ),
                    "logical_sequence_length": logical_sequence,
                    "segments": [
                        {
                            "layers": engine.packed.shape.layers,
                            "layer_allocated_pages": engine.layer_allocated_pages,
                            "layout": engine.diagnostic_forward_layout,
                            "arenas": [
                                self.executor.bounded_to_cpu(arena)
                                for arena in engine.checkpoints
                            ],
                        }
                        for engine in (segments or (diagnostic_engine,))
                    ],
                },
                path,
            )
            raise RuntimeError(
                f"resident forward checkpoint diagnostic captured at {path}"
            )

        phase_started = perf_counter()
        self._debug_phase("causal_loss_and_top_gradient", "started")
        replay_kwargs = {}
        divisor = getattr(self, '_loss_divisor', 1)
        if divisor != 1:
            replay_kwargs['loss_divisor'] = divisor
        if getattr(self.executor.engine, "compiled_backward_recompute", False):
            def prepare_backward_hidden():
                hidden = self.executor.engine.recompute_hidden(initial_hidden)
                self._device_barrier(hidden)
                return hidden

            nll = getattr(self.executor.engine, "public_bf16_nll_binding", None)
            if nll is not None and nll.loss_before_decoder_replay:
                replay_kwargs["deferred_backward_hidden"] = prepare_backward_hidden
            else:
                replay_kwargs["backward_hidden"] = prepare_backward_hidden()
            replay_kwargs["compiled_backward_math"] = True
        loss, top_gradient = self.executor.edges.loss_and_top_gradient(
            final_hidden, labels, loss_contract="public_logits", **replay_kwargs
        )
        canonicalize = getattr(
            self.executor.engine, "canonicalize_device_tensors", None
        )
        if callable(canonicalize):
            loss, top_gradient = canonicalize(loss, top_gradient)
        else:
            self._device_barrier(loss, top_gradient)
        self._debug_phase("causal_loss_and_top_gradient", "completed")
        self._record("causal_loss_and_top_gradient", phase_started)
        self._initial_hidden = initial_hidden
        self._top_gradient = top_gradient
        self._pending_loss = loss
        self._record("resident_forward_and_loss", started)
        return loss

    @torch.no_grad()
    def evaluation_loss(self,batch: Any) -> torch.Tensor:
        if (getattr(self,'_gradient_window',None)is not None
                or getattr(self.executor.engine,'_gradient_window',None)is not None):
            raise RuntimeError('finish the complete gradient window before resident validation')
        if any(v is not None for v in (self._initial_hidden,self._top_gradient,
                                       self._raw_gradients,self._pending_loss)):
            raise RuntimeError("finish the training step before resident validation")
        engine = self.executor.engine
        if not callable(getattr(engine,"forward_inference",None)):
            raise ValueError("this resident executor has no qualified inference-only forward")
        ceiling=getattr(engine,'logical_sequence_ceiling',None)
        if ceiling is not None:
            _validate_resident_logical_ceiling(batch,logical_ceiling=ceiling,
                physical_ceiling=engine.max_seq_length,ignored_index=self.executor.edges.ignored_index,
                pad_to_multiple_of=getattr(engine,'sequence_padding_multiple',1))
        ids = batch.get("input_ids")
        if ids is None or ids.ndim != 2:
            raise ValueError("resident validation requires rank-2 input_ids")
        physical_batch,physical_sequence=_select_resident_geometry(self.executor,batch)
        normalized,_ = _normalize_resident_batch(batch,physical_batch=physical_batch,
            physical_sequence=physical_sequence,ignored_index=self.executor.edges.ignored_index,
            dynamic_position_ids=bool(getattr(self.executor.edges,"supports_dynamic_position_ids",False)or
                getattr(self.executor.engine,"native_dynamic_rotary_inputs",None)is not None))
        prepared, initial_hidden = self._prepare_batch_with_initial_hidden(normalized,training=False)
        from .causal_lm import causal_evaluation_loss
        from .native_batch_context import bind_prepared_attention_context
        bind_prepared_attention_context(self.executor,prepared)
        hidden = engine.forward_inference(initial_hidden)
        return causal_evaluation_loss(self.executor.edges, hidden, prepared["labels"],
                                      materialize=self._device_barrier)

    def backward(self, loss: torch.Tensor, divisor: int) -> None:
        from .worker_fences import observe
        observe("backward", self.optimizer_steps)
        started = perf_counter()
        if divisor != getattr(self, '_loss_divisor', 1):
            raise ValueError('Backward divisor differs from the pre-differentiation update window')
        prefix=getattr(self,'_update_window_prefix',None)
        if prefix is not None:
            prefix.require_position(optimizer_step=self.optimizer_steps,completed_microstep=self.completed_micro_steps)
            if prefix.completed>=prefix.microbatches:raise RuntimeError('Training update received an extra backward')
        if loss is not self._pending_loss:
            raise RuntimeError("resident backward received an unrelated loss")
        if self._initial_hidden is None or self._top_gradient is None:
            raise RuntimeError("resident backward requires a preceding forward")
        self._debug_phase("resident_backward", "started")
        if os.environ.get(
            "TT_FINETUNE_DEBUG_SKIP_BACKWARD", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            gradients = self.executor.engine.gradient_template
            input_gradient = None
        else:
            gradients, input_gradient = self.executor.engine.backward_raw(
                self._initial_hidden, self._top_gradient, **self._last_use_backward_options(divisor)
            )
        self._device_barrier(gradients)
        backward_capture_path = os.environ.get(
            "TT_FINETUNE_DEBUG_BACKWARD_CHECKPOINT_PATH"
        )
        if backward_capture_path:
            path = Path(backward_capture_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            raw_host = self.executor.bounded_to_cpu(gradients)
            torch.save({
                "loss": float(loss.detach().cpu().item()),
                "top_gradient": self._top_gradient.detach().cpu(),
                "input_gradient": (
                    input_gradient.detach().cpu() if input_gradient is not None else None
                ),
                "logical_gradients": self.executor.packed.logical_gradients(raw_host),
            }, path)
            raise RuntimeError(f"resident backward diagnostic captured at {path}")
        if os.environ.get(
            "TT_FINETUNE_DEBUG_MATERIALIZE_BACKWARD_OUTPUT", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            gradients[:1].detach().cpu()
        self._debug_phase("resident_backward", "completed")
        if os.environ.get(
            "TT_FINETUNE_DEBUG_EXIT_AFTER_BACKWARD", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            print(
                "TT_FINETUNE_DEBUG_EXIT_AFTER_BACKWARD completed",
                flush=True,
            )
            os._exit(0)
        if os.environ.get(
            "TT_FINETUNE_DEBUG_DROP_BACKWARD_OUTPUTS", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            gradients = self.executor.engine.gradient_template
            self.executor.engine.gradient_output = gradients
            self.executor.engine.final_input_gradient_output = (
                self.executor.engine.hidden_template
            )
        window = getattr(self, '_gradient_window', None)
        self._raw_gradients = gradients if window is None else window.accumulate(gradients)
        self._top_gradient = None
        completed=getattr(self,'_completed_micro_steps',self.optimizer_steps)+1
        if prefix is not None:
            self._update_window_prefix=prefix.complete_backward(
                optimizer_step=self.optimizer_steps,completed_microstep=completed)
        self._completed_micro_steps=completed
        if window is not None:
            if self._dense_geometry_last_use and not window.bound:
                engine = self.executor.engine
                self._remember_completed_chain((engine.selected_batch_size, engine.selected_sequence_bucket))
            self._update_window_losses.append(loss)
            self._initial_hidden = self._pending_loss = None
        self._record("resident_backward", started)
        if self.profile_phases:
            from .streamed_phase_attribution import record_completed_backward

            record_completed_backward()

    def sync(self) -> None:
        started = perf_counter()
        self._device_barrier(self.executor.engine.optimizer_state,
            **({"terminal":True}if self.execution_graph_layout=="monolithic"else{}))
        self._record("resident_sync", started)

    def audit_gradient_state(self) -> None:
        if not self.audit_gradients or self.gradient_audit is not None:
            return
        if self._raw_gradients is None:
            raise RuntimeError("resident gradient audit has no packed gradient")
        packed=self.executor.packed
        plural=getattr(packed,'abi_version',None)=='plural_typed_matrix_parameters_v1'
        if plural:
            packed.validate_lanes(self._raw_gradients,planes=1)
            raw=self._raw_gradients
            finite=torch.stack(tuple(torch.isfinite(value.float()).all()for value in raw)).all()
            nonzero=torch.stack(tuple(value.count_nonzero()>0 for value in raw)).any()
            regions=tuple(region for lane in packed.typed_lanes.lanes for region in lane.regions)
        else:
            finite = torch.isfinite(self._raw_gradients.float()).all()
            nonzero = self._raw_gradients.count_nonzero() > 0
            regions=packed.regions
        import torch_xla

        torch_xla._XLAC._xla_sync_multi(
            [finite, nonzero], devices=[], wait=True, sync_xla_data=True
        )
        self.gradient_audit = {
            "boundary": "resident_packed_pre_clip",
            "logical_tensor_count": sum(
                region.parameter_name is not None
                for region in regions
            ),
            "physical_slot_count": len(regions),
            "finite": bool(finite.cpu().item()),
            "nonzero": bool(nonzero.cpu().item()),
        }
        if plural:self.gradient_audit['physical_lanes']=[dict(dtype=str(value.dtype),shape=list(value.shape))for value in raw]

    def clip_grad_norm(self, maximum: float) -> None:
        if self.max_grad_norm is None or maximum != self.max_grad_norm:
            raise ValueError(
                "clipping call must match the selected resident gradient policy"
            )
        self._clip_requested = True

    def optimizer_step(self) -> None:
        from .worker_fences import observe
        observe("adamw", self.optimizer_steps)
        started = perf_counter()
        if self._raw_gradients is None:
            raise RuntimeError("resident optimizer has no packed gradients")
        prefix=getattr(self,'_update_window_prefix',None)
        if prefix is not None:prefix.require_complete(optimizer_step=self.optimizer_steps,completed_microstep=self.completed_micro_steps)
        window = getattr(self, '_gradient_window', None)
        if window is not None and (not window.bound or len(self._update_window_losses) != window.microbatches):
            raise RuntimeError('Optimizer requires all actual microbatch losses and accumulated gradients')
        if self.max_grad_norm is not None and not self._clip_requested:
            raise RuntimeError(
                "resident optimizer requires its exact packed clipping phase"
            )
        if self.optimizer_steps >= len(self._scalar_schedule):
            raise RuntimeError("resident optimizer exceeded its compiled schedule")
        self._require_optimizer_rate()
        geometries = self._prepared_dense_update_geometries
        if geometries is not None:
            bounds = getattr(self, "_dense_frame_bounds", None)
            index = (bounds[self.optimizer_steps+1] if bounds else self.optimizer_steps+1) - 1
            if self.completed_micro_steps != index + 1:
                raise RuntimeError("Dense optimizer boundary requires the entire prepared window")
            engine = self.executor.engine
            active = (engine.selected_batch_size, engine.selected_sequence_bucket)
            if index >= len(geometries) or geometries[index] != active:
                raise RuntimeError('Dense optimizer boundary differs from the prepared physical geometry')
            if index + 1 == len(geometries) or geometries[index + 1] != active:
                engine.chain.retire_completed_bucket_scratch()
        self._debug_phase("resident_clip_adamw", "started")
        self.executor.engine.clip_adamw(
            self._raw_gradients,
            (self._dynamic_optimizer_inputs if getattr(self,'_uses_optimizer_data_inputs',False)
             else self._scalar_schedule[self.optimizer_steps]),
        )
        self._device_barrier(self.executor.engine.optimizer_state,
            **({"terminal":True}if self.execution_graph_layout=="monolithic"else{}))
        self._debug_phase("resident_clip_adamw", "completed")
        if self.audit_gradients:
            raw_host = self.executor.bounded_to_cpu(self._raw_gradients)
            clipped_host = self.executor.bounded_to_cpu(
                self._raw_gradients if self.max_grad_norm is None else self.executor.engine.clipped_gradient_output
            )
            state_host = self.executor.bounded_to_cpu(
                self.executor.engine.optimizer_state
            )
            if self.executor.packed.abi_version=='plural_typed_matrix_parameters_v1':
                planes=self.executor.packed.logical_planes(state_host)
            else:
                rows = self.executor.packed.trainable_pages.shape[0]
                planes=tuple(self.executor.packed.logical_state(state_host[index*rows:(index+1)*rows])for index in range(3))
            if window is None:
                loss_value = float(self._pending_loss.detach().cpu().item())
                loss_hash = self._tensor_hash(self._pending_loss)
                self._audited_loss_value = loss_value
                self._audited_loss_identity = id(self._pending_loss)
            else:
                # Source reports an ordered HOST sum of completed BF16 loss
                # scalars divided by the actual window count. Preserve each
                # signed scalar, not a newly rounded BF16 device mean.
                values = [float(item.detach().cpu().item()) for item in self._update_window_losses]
                loss_hash = [self._tensor_hash(item) for item in self._update_window_losses]
                loss_value = sum(values) / window.microbatches
                self._audited_micro_loss_values = dict(zip(map(id,self._update_window_losses),values,strict=True))
            self.evolving_audit.append({
                "step": self.optimizer_steps + 1,
                "loss": loss_hash,
                "loss_value": loss_value,
                "raw_gradients": self._logical_hashes(
                    self.executor.packed.logical_gradients(raw_host)
                ),
                "gradient_processing": self.tt_clip_mode,
                "clipped_gradients": self._logical_hashes(
                    self.executor.packed.logical_gradients(clipped_host)
                ),
                "parameters": self._logical_hashes(
                    planes[0]
                ),
                "first_moment": self._logical_hashes(
                    planes[1]
                ),
                "second_moment": self._logical_hashes(
                    planes[2]
                ),
            })
            clip_capture = os.environ.get("TT_FINETUNE_DIAGNOSTIC_PACKED_CLIP_CAPTURE")
            if clip_capture and self.optimizer_steps + 1 == int(os.environ.get(
                "TT_FINETUNE_DIAGNOSTIC_PACKED_CLIP_CAPTURE_STEP", "1"
            )):
                # Reuse already-fenced audit copies; no extra device graph or
                # hooks may change the clipping expression being diagnosed.
                path = Path(clip_capture)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "step": self.optimizer_steps + 1,
                    "raw_arena": raw_host,
                    "clipped_arena": clipped_host,
                    "raw_gradients": self.executor.packed.logical_gradients(raw_host),
                    "clipped_gradients": self.executor.packed.logical_gradients(clipped_host),
                    "shape": vars(self.executor.packed.shape),
                }, path)
        self.optimizer_steps += 1
        self._update_window_prefix=None
        window = getattr(self, '_gradient_window', None)
        if window is not None:
            window.finish_update()
            self._gradient_window = None
        controller=dropout_state_controller(self.executor.engine)
        if controller is not None:
            controller.set_microstep(getattr(self, '_completed_micro_steps', self.optimizer_steps))
        self._initial_hidden = None
        self._raw_gradients = None
        self._pending_loss = None
        self._update_window_losses = []
        if self._dense_geometry_last_use:
            self._remember_completed_chain(active)
        self._record("resident_clip_adamw", started)

    def scheduler_step(self) -> None:
        if self.optimizer_steps < len(self.learning_rates):
            self.current_learning_rate = self.learning_rates[self.optimizer_steps]
            self.optimizer.param_groups[0]["lr"] = self.current_learning_rate

    def loss_value(self, loss: torch.Tensor) -> float:
        if id(loss) in getattr(self, '_audited_micro_loss_values', {}):
            return self._audited_micro_loss_values[id(loss)]
        if self._audited_loss_identity == id(loss):
            assert self._audited_loss_value is not None
            return self._audited_loss_value
        return float(loss.detach().cpu().item())

    def learning_rate(self) -> float:
        return self.current_learning_rate

    def sync_model_for_checkpoint(self) -> None:
        self.executor.sync_logical_model()

    def load_checkpoint_state(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state)


__all__ = ["ResidentOptimizerCheckpoint", "ResidentTrainingOps"]
