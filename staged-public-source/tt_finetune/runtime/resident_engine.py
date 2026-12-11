"""Execution bridge for the experimental resident runtime resident stack.

This owner deliberately separates *model edges* from the resident Transformer
core.  Embedding, final normalization, LM head and causal loss may initially
remain ordinary device operations.  A callback converts the final resident
hidden state into ``(loss, dHidden)``; the latter feeds the packed resident
backward/clip/AdamW pipeline without a host transfer or per-layer PJRT tensor.

The safe trainer remains the default.  This class is an explicit experimental
backend and fails construction for any shape that is not represented by a
qualified source/optimizer descriptor bundle.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import math
from pathlib import Path
from typing import Callable

import torch

from tt_finetune.kernels.tt_lang_adamw_descriptor_owner import (
    build_tt_lang_adamw_descriptor_owner,
)
from tt_finetune.kernels.tt_lang_adamw_descriptor_phase import (
    build_tt_lang_adamw_descriptor_phase,
)
from tt_finetune.kernels.tt_lang_arena_page_copy import (
    build_tt_lang_arena_page_copy,
)
from tt_finetune.kernels.tt_lang_multi_layer_gradient_arena_schedule import (
    build_tt_lang_multi_layer_gradient_arena_schedule,
)
from tt_finetune.kernels.tt_lang_output_attention_resident_backward import (
    full_attention_backward_arena_shape,
)
from tt_finetune.kernels.tt_lang_packed_gradient_clip_owner import (
    build_tt_lang_packed_gradient_clip_owner,
)
from tt_finetune.kernels.tt_lang_resident_layer_forward_trainable_owner import (
    build_tt_lang_resident_layer_forward_trainable_owner,
)
from tt_finetune.kernels.tt_lang_resident_layer_forward_compact_owner import (
    build_tt_lang_resident_layer_forward_compact_owner,
)

from .packed_state import PackedTransformerStack
from .adamw_template_storage import selected_compact_adamw_templates, bind_compact_adamw_templates
from .causal_lm import (
    CausalLMDeviceEdges,
    CausalLMNativeWorkspace,
)


@dataclass(frozen=True)
class AdamWScalars:
    decay_factor: torch.Tensor
    denominator_scale: torch.Tensor
    scaled_epsilon: torch.Tensor


@dataclass(frozen=True)
class ResidentStepResult:
    loss: torch.Tensor
    final_hidden: torch.Tensor
    final_input_gradient: torch.Tensor
    optimizer_state: torch.Tensor


def _initialize_typed_optimizer_lane(parameters, device, *, role):
    from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input

    first_moment = torch.zeros_like(parameters)
    second_moment = torch.zeros_like(parameters)
    if building_symbolic_streamed_graph():
        return torch.cat((
            stream_initialized_input(f"{role}.initial_parameters", parameters, device),
            stream_initialized_input(f"{role}.initial_first_moment", first_moment, device),
            stream_initialized_input(f"{role}.initial_second_moment", second_moment, device),
        ))
    return torch.cat((parameters, first_moment, second_moment)).to(device)


def _configure_gradient_clipping(owner,maximum):
    if getattr(owner,'_pending_checkpoints',None) is not None:
        raise RuntimeError('gradient policy requires completed forward/backward checkpoints')
    if maximum is not None and (type(maximum) not in (int,float) or not math.isfinite(maximum) or maximum<=0):
        raise ValueError('gradient maximum must be positive finite or explicit None')
    normalized=None if maximum is None else float(maximum)
    if hasattr(owner,'_gradient_clipping_enabled'):
        previous=getattr(owner,'_gradient_clipping_maximum',1.0 if owner._gradient_clipping_enabled else None)
        if previous!=normalized:raise RuntimeError('gradient policy cannot change after owner selection')
        return
    if getattr(owner,'_source_typed_state_policy',None)=='source_mixed_lanes_v1':
        from .dense_mixed_lane_update import MixedSourceTypedGradientClip
        owner.clip_owner=MixedSourceTypedGradientClip(owner.packed.typed_lanes,normalized,
            source_norm_parameter_order=owner.packed.source_norm_parameter_order)
        owner._gradient_clipping_maximum=normalized
        owner._gradient_clipping_enabled=normalized is not None
        return
    if getattr(owner,'_source_typed_state_policy',None)in ('source_fp32_v1','source_bf16_modules_v1'):
        from .source_typed_gradient_clip import SourceTypedGradientClip
        owner.clip_owner=SourceTypedGradientClip(owner.packed,normalized,
            allow_bf16_modules=getattr(owner,'_source_typed_state_policy',None)=='source_bf16_modules_v1')
        owner._gradient_clipping_maximum=normalized
        owner._gradient_clipping_enabled=normalized is not None
        return
    if normalized not in (None,1.0):
        spec=getattr(owner,'_clip_owner_kwargs',{})
        if not spec.get('bf16_rounding_contract',False):
            raise NotImplementedError('nonunit maximum needs its source-qualified BF16 total-norm owner; legacy canonical precision is unchanged')
        if owner.clip_constants.dtype!=torch.bfloat16:
            raise ValueError('source-rounded coefficient requires BF16 constant storage')
        replacement=build_tt_lang_packed_gradient_clip_owner(**spec,source_reciprocal_product=True)
        from .segmented_resident_engine import stream_initialized_input
        constants=stream_initialized_input("optimizer.clip_constants.configured",
            torch.cat([torch.full((32,32),value,dtype=torch.bfloat16)
                       for value in (1e-6,normalized,1.0)]), owner.clip_constants.device)
        owner.clip_owner=replacement;owner.clip_constants=constants
    owner._gradient_clipping_maximum=normalized
    owner._gradient_clipping_enabled=normalized is not None


def _selected_gradient_clipping(owner):
    # First legacy update seals its historical default. An owner cannot run
    # enabled updates and later reinterpret that same state as unconfigured.
    if not hasattr(owner,'_gradient_clipping_enabled'):
        owner._gradient_clipping_enabled=True;owner._gradient_clipping_maximum=1.0
    return owner._gradient_clipping_enabled


class PackedUpdateEngine:
    """Rank-scalable exact clipping/AdamW fallback for generic autograd.

    This keeps the canonical packed state and device-side update path when a
    Transformer shape has not yet been admitted by the resident forward and
    backward owners.  It deliberately owns no model math and is therefore a
    safe fallback rather than a second numerical implementation.
    """

    def configure_gradient_clipping(self,maximum):
        _configure_gradient_clipping(self,maximum)

    def __init__(
        self,
        packed: PackedTransformerStack,
        *,
        descriptor_bundle: str | Path,
        device: torch.device,
        grouped_norms: bool = True,
        compiled_norm_math: bool = False,
        scalar_power_norm_math: bool = False,
        bf16_rounding_contract: bool = False,
        gradient_layout=None,
        prepared_state: torch.Tensor | None = None,
    ) -> None:
        self.packed = packed
        from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input
        if prepared_state is not None and (
            not building_symbolic_streamed_graph() or packed.abi_version != "streamed_v2"
            or prepared_state.shape != (3 * packed.trainable_pages.shape[0], 32)
            or prepared_state.dtype != torch.bfloat16 or prepared_state.device != torch.device(device)
        ):
            raise ValueError("Prepared packed state requires its symbolic streamed BF16 owner")
        from .native_execution_policy import current_policy
        self._requested_optimizer_policy=current_policy()
        if packed.abi_version=='plural_typed_matrix_parameters_v1':
            self._initialize_source_mixed_state(device)
            return
        # Select precision before any LoRA/rank geometry or BF16 descriptor is
        # constructed. FP32 trainables remain distinct from BF16 activations.
        if (packed.trainable_pages.dtype==torch.float32
                or packed.abi_version=='typed_matrix_parameters_v1'):
            self._initialize_source_typed_state(device)
            return
        shape = packed.shape
        partial_norms=any(region.parameter_name is None for region in packed.regions)
        if partial_norms and not bf16_rounding_contract:
            raise ValueError("partial target clipping requires the actual active BF16 norm contract")
        from .native_clip_l1_capacity import grouped_clip_l1_budget

        clip_budget = grouped_clip_l1_budget(
            use_normal_ceiling=compiled_norm_math and (grouped_norms or gradient_layout is not None))
        self._clip_owner_kwargs = dict(
            layer_count=shape.layers,
            sequence_length=shape.batch_size * shape.sequence_length,
            hidden_features=shape.hidden_features,
            intermediate_features=shape.intermediate_features,
            kv_features=shape.kv_features,
            physical_rank=shape.physical_rank,
            query_features=shape.query_features,
            grouped_norms=grouped_norms,
            multiply_sqrt_contract=compiled_norm_math,
            scalar_power_contract=scalar_power_norm_math,
            bf16_rounding_contract=bf16_rounding_contract,
            global_norm_order=(packed.global_norm_scalar_order()
                if bf16_rounding_contract and not partial_norms and (getattr(packed,"abi_version",None) == "streamed_v2"
                                               or gradient_layout is not None)
                else None),
            **({"active_global_norm_order":packed.global_norm_scalar_order()} if partial_norms else {}),
            **({"gradient_layout":gradient_layout} if gradient_layout is not None else {}),
            **({"l1_budget_bytes": clip_budget} if clip_budget is not None else {}),
        )
        self.clip_owner = build_tt_lang_packed_gradient_clip_owner(**self._clip_owner_kwargs)
        self.compact_adamw_templates = (self._requested_optimizer_policy.custom_optimizer
            or selected_compact_adamw_templates())
        from .adamw_range_storage import selected_range_rows,build_range_descriptor_owner
        from ..kernels.adamw_descriptor_bundle import load_exact_adamw_descriptor_bundle
        # Only resolve descriptors here when the distinct private-range policy
        # is actually selected. Existing constructors and mocks keep their
        # literal old calls, including full private geometry and cache identity.
        from .public_training_memory_policy import selected_training_storage,ADAMW
        from .adamw_range_storage import bounded_private_budget
        bounded = bounded_private_budget(selected_training_storage(ADAMW,'').strip()) is not None
        chunk = None
        if bounded:
            full_descriptor = load_exact_adamw_descriptor_bundle(str(descriptor_bundle))
            chunk = selected_range_rows(packed.trainable_pages.shape[0],granularity=full_descriptor.granularity)
        if self._requested_optimizer_policy.custom_optimizer:
            from .adamw_range_storage import build_public_optimizer_group_owner
            self.adamw_owner=build_public_optimizer_group_owner(str(descriptor_bundle),packed,self._requested_optimizer_policy)
        elif chunk is not None:
            self.adamw_owner = build_range_descriptor_owner(str(descriptor_bundle),chunk)
        elif self.compact_adamw_templates:
            self.adamw_owner = build_tt_lang_adamw_descriptor_owner(
                descriptor_bundle=str(descriptor_bundle), compact_templates=True
            )
        else:
            self.adamw_owner = build_tt_lang_adamw_descriptor_owner(
                descriptor_bundle=str(descriptor_bundle)
            )
        self._debug_split_adamw = os.environ.get(
            "TT_FINETUNE_DEBUG_SPLIT_ADAMW", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._debug_zero_adamw = os.environ.get(
            "TT_FINETUNE_DEBUG_ADAMW_ZERO_GRADIENT", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if self.compact_adamw_templates and (self._debug_split_adamw or self._debug_zero_adamw):
            raise ValueError('compact AdamW storage does not reserve diagnostic extra buffers')
        self._adamw_phase_owners = (
            {
                phase: build_tt_lang_adamw_descriptor_phase(
                    descriptor_bundle=str(descriptor_bundle), phase=phase
                )
                for phase in ("moments", "denominator", "epsilon", "parameter")
            }
            if self._debug_split_adamw else None
        )
        rows = packed.trainable_pages.shape[0]
        if (
            self.adamw_owner.rows != rows
            or self.adamw_owner.gradient_page_offset
            != packed.gradient_plan.scratch_pages
            or self.adamw_owner.gradient_pages
            != (packed.gradient_plan.total_pages-packed.gradient_plan.scratch_pages)
        ):
            raise ValueError("AdamW descriptor does not match packed rank")
        bf16 = torch.bfloat16
        self.optimizer_state = prepared_state if prepared_state is not None else torch.cat((
            stream_initialized_input("optimizer.initial_parameters", packed.trainable_pages, device),
            stream_initialized_input("optimizer.initial_first_moment", torch.zeros_like(packed.trainable_pages), device),
            stream_initialized_input("optimizer.initial_second_moment", torch.zeros_like(packed.trainable_pages), device),
        ))
        self.clip_scaler = stream_initialized_input("optimizer.clip_scaler", torch.cat((
            torch.ones((32, 32), dtype=bf16),
            torch.full((32, 32), 0.5, dtype=bf16),
        )), device)
        norm_rows = len(packed.gradient_plan.slices) * 32
        self.clip_norm_template = _device_seed(
            (norm_rows, 32), dtype=bf16, device=device, nonce=41
        )
        self.clip_norm_output_template = _device_seed(
            (norm_rows, 32), dtype=bf16, device=device, nonce=42
        )
        self.clip_constants = stream_initialized_input("optimizer.clip_constants", torch.cat((
            torch.full((32, 32), 1.0e-6, dtype=bf16),
            torch.ones((32, 32), dtype=bf16),
            torch.ones((32, 32), dtype=bf16),
        )), device)
        self.clip_coefficient_template = _device_seed(
            (32, 32), dtype=bf16, device=device, nonce=43
        )
        self.clipped_gradient_output = _device_seed(
            packed.gradient_plan.physical_shape,
            dtype=bf16, device=device, nonce=44,
        )
        self.clip_row_dtype_seed=(_device_seed((32,32),dtype=torch.float32,device=device,nonce=54)
            if getattr(self.clip_owner,'requires_fp32_seed',False) else None)
        self._adamw_zero_gradient = (
            _device_seed(
                packed.gradient_plan.physical_shape,
                dtype=bf16,
                device=device,
            )
            if self._debug_zero_adamw else None
        )
        self.moments_template = _device_seed(
            ((32,32) if self.compact_adamw_templates else (4 * rows, 32)), dtype=bf16, device=device, nonce=45
        )
        self.denominator_template = _device_seed(
            ((32,32) if self.compact_adamw_templates else (rows, 32)), dtype=torch.float32, device=device, nonce=46
        )
        self._denominator_raw_output = (
            _device_seed(
                (rows, 32), dtype=torch.float32, device=device, nonce=49
            )
            if self._debug_split_adamw else None
        )
        self._denominator_output = (
            _device_seed(
                (rows, 32), dtype=torch.float32, device=device, nonce=50
            )
            if self._debug_split_adamw else None
        )
        # The AdamW owner is destination-passing: its output tensor is a real
        # device buffer, not merely an abstract result shape.  Reusing that
        # same buffer as both the next invocation's input and output creates
        # an undocumented in-place alias.  The Metal program reads old
        # parameter/moment pages while writing new pages, so the alias makes
        # results depend on program/core scheduling from step two onward.
        # Keep two persistent destinations and alternate them explicitly.
        self._optimizer_outputs = (
            _device_seed(
                (3 * rows, 32), dtype=bf16, device=device, nonce=47
            ),
            _device_seed(
                (3 * rows, 32), dtype=bf16, device=device, nonce=48
            ),
        )
        self._optimizer_output_index = 0
        self.optimizer_output = self._optimizer_outputs[0]

        if self.compact_adamw_templates:
            self.adamw_template_storage = bind_compact_adamw_templates(self)

    def _initialize_source_typed_state(self,device):
        from .source_typed_gradient_clip import SourceTypedGradientClip
        self.packed.global_norm_scalar_order()
        self._source_typed_state_policy=('source_fp32_v1'if self.packed.trainable_pages.dtype==torch.float32
            else 'source_bf16_modules_v1')
        self.optimizer_state = _initialize_typed_optimizer_lane(
            self.packed.trainable_pages, device, role="optimizer",
        )
        self.clipped_gradient_output=_device_seed(self.packed.gradient_plan.physical_shape,
            dtype=self.packed.trainable_pages.dtype,device=device,nonce=14067)
        self.clip_owner=SourceTypedGradientClip(self.packed,1.,
            allow_bf16_modules=self._source_typed_state_policy=='source_bf16_modules_v1')
        self.compact_adamw_templates=False
        self._optimizer_outputs=()
        self.optimizer_output=None
        # These diagnostic BF16-descriptor templates have no role in the
        # source-typed functional graph; never construct misleading dummies.
        self._debug_split_adamw=self._debug_zero_adamw=False

    def _initialize_source_mixed_state(self,device):
        from .dense_mixed_lane_update import MixedSourceTypedGradientClip
        self._source_typed_state_policy='source_mixed_lanes_v1'
        self.optimizer_state = tuple(
            _initialize_typed_optimizer_lane(lane.trainable_pages, device, role=f"optimizer.lane{index}")
            for index, lane in enumerate(self.packed.typed_lanes.lanes)
        )
        self.clipped_gradient_output=tuple(_device_seed(lane.gradient_plan.physical_shape,
            dtype=lane.trainable_pages.dtype,device=device,nonce=14600+index)
            for index,lane in enumerate(self.packed.typed_lanes.lanes))
        self.clip_owner=MixedSourceTypedGradientClip(self.packed.typed_lanes,1.,
            source_norm_parameter_order=self.packed.source_norm_parameter_order)
        self.compact_adamw_templates=False;self._optimizer_outputs=();self.optimizer_output=None
        self._debug_split_adamw=self._debug_zero_adamw=False

    def device_state_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return the persistent device buffers needed by the update owner."""

        if getattr(self,'_source_typed_state_policy',None)=='source_mixed_lanes_v1':
            return (*self.optimizer_state,*self.clipped_gradient_output)

        if getattr(self,'_source_typed_state_policy',None)in ('source_fp32_v1','source_bf16_modules_v1'):
            return self.optimizer_state,self.clipped_gradient_output

        result = (
            self.optimizer_state,
            self.clip_scaler,
            self.clip_norm_template,
            self.clip_norm_output_template,
            self.clip_constants,
            self.clip_coefficient_template,
            self.clipped_gradient_output,
            self.moments_template,
            self.denominator_template,
            *self._optimizer_outputs,
        )
        if self._debug_split_adamw:
            assert self._denominator_raw_output is not None
            assert self._denominator_output is not None
            result += (
                self._denominator_raw_output,
                self._denominator_output,
            )
        if self._debug_zero_adamw:
            assert self._adamw_zero_gradient is not None
            result += (self._adamw_zero_gradient,)
        if getattr(self,'clip_row_dtype_seed',None) is not None:
            result += (self.clip_row_dtype_seed,)
        return result

    def rebind_device_state_tensors(
        self, leaves: tuple[torch.Tensor, ...]
    ) -> None:
        """Atomically replace uploaded state with device-data leaf wrappers.

        Synchronizing a lazy XLA tensor does not necessarily replace the
        original Python wrapper.  Keeping that wrapper makes a later AdamW
        invocation treat hundreds of MiB of already-uploaded state as fresh
        host input.  Rebind every persistent tensor together so the packed
        state and both destination-passing outputs retain their alias and
        ping-pong semantics.
        """

        previous = self.device_state_tensors()
        if len(leaves) != len(previous):
            raise ValueError(
                "packed update state leaf count differs: "
                f"{len(leaves)} != {len(previous)}"
            )
        if getattr(self,'_source_typed_state_policy',None)=='source_mixed_lanes_v1':
            if any(old.shape!=new.shape or old.dtype!=new.dtype or old.device!=new.device
                    for old,new in zip(previous,leaves,strict=True)):
                raise ValueError('Mixed update rebind changed original physical lane metadata')
            count=len(self.packed.typed_lanes.lanes)
            self.optimizer_state=tuple(leaves[:count]);self.clipped_gradient_output=tuple(leaves[count:])
            return
        if getattr(self,'_source_typed_state_policy',None)in ('source_fp32_v1','source_bf16_modules_v1'):
            if any(old.shape!=new.shape or old.dtype!=new.dtype or old.device!=new.device
                   for old,new in zip(previous,leaves,strict=True)):
                raise ValueError('source-typed update rebind changed tensor metadata')
            self.optimizer_state,self.clipped_gradient_output=leaves
            return
        replacements = {
            id(source): target
            for source, target in zip(previous, leaves, strict=True)
        }

        def rebound(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return replacements.get(id(value), value)

        for name in (
            "optimizer_state",
            "clip_scaler",
            "clip_norm_template",
            "clip_norm_output_template",
            "clip_constants",
            "clip_coefficient_template",
            "clipped_gradient_output",
            "clip_row_dtype_seed",
            "moments_template",
            "denominator_template",
            "_denominator_raw_output",
            "_denominator_output",
            "_adamw_zero_gradient",
        ):
            setattr(self, name, rebound(getattr(self, name, None)))
        self._optimizer_outputs = tuple(
            rebound(value) for value in self._optimizer_outputs
        )
        self.optimizer_output = rebound(self.optimizer_output)
        rebound_values = self.device_state_tensors()
        if len(rebound_values) != len(leaves) or any(
            current is not leaf
            for current, leaf in zip(rebound_values, leaves, strict=True)
        ):
            raise AssertionError("packed update state was not rebound exactly")

    def stage_adamw_device_layout(
        self,
        boundary: Callable[..., tuple[torch.Tensor, ...]],
    ) -> None:
        """Place large persistent AdamW operands in device-tiled DRAM.

        A device-data XLA leaf can still wrap host-layout storage.  Letting the
        eight-input AdamW executable convert all large leaves concurrently can
        enqueue more than 400 MiB of writes before the dispatch queue retires
        any of them.  Copy each persistent operand through one bounded TT
        program during initialization, then retain only its device-layout
        result.  This changes placement, not values or the update arithmetic.
        """

        if getattr(self,'_source_typed_state_policy',None)=='source_mixed_lanes_v1':
            staged=[]
            for nonce,value in enumerate(self.device_state_tensors(),14610):
                if value.device.type in('cpu','meta'):
                    staged.append(boundary(value)[0]);continue
                if value.dtype==torch.float32:
                    from ..kernels.tt_lang_fp32_physical_state_merge import FP32PhysicalStateMergePlan as Plan,build_fp32_physical_state_merge as build
                else:
                    from ..kernels.tt_lang_physical_state_merge import PhysicalStateMergePlan as Plan,build_physical_state_merge as build
                rows=value.shape[0];copy=build(Plan(rows,((0,rows,32,rows,32),)))
                destination=_device_seed(tuple(value.shape),dtype=value.dtype,device=value.device,nonce=nonce)
                staged.append(boundary(copy(value,value,destination))[0])
            self.rebind_device_state_tensors(tuple(staged));return
        if getattr(self,'_source_typed_state_policy',None)in ('source_fp32_v1','source_bf16_modules_v1'):
            if self.optimizer_state.device.type in ('cpu','meta'):
                # HOST structural tests have no device layout to prepare.
                # This grants no physical placement/ownership acceptance.
                self.rebind_device_state_tensors(tuple(boundary(value)[0]for value in self.device_state_tensors()))
                return
            if self.packed.trainable_pages.dtype==torch.float32:
                from ..kernels.tt_lang_fp32_physical_state_merge import (
                    FP32PhysicalStateMergePlan as Plan,build_fp32_physical_state_merge as build)
            else:
                from ..kernels.tt_lang_physical_state_merge import (
                    PhysicalStateMergePlan as Plan,build_physical_state_merge as build)
            staged=[]
            for nonce,value in enumerate(self.device_state_tensors(),14068):
                rows=value.shape[0]
                copy=build(Plan(rows,((0,rows,32,rows,32),)))
                destination=_device_seed(tuple(value.shape),dtype=value.dtype,device=value.device,nonce=nonce)
                staged.append(boundary(copy(value,value,destination))[0])
            self.rebind_device_state_tensors(tuple(staged))
            return

        fields: list[tuple[str, int | None]] = [
            ("optimizer_state", None),
            ("moments_template", None),
            ("denominator_template", None),
        ]
        if self._debug_split_adamw:
            fields.extend((
                ("_denominator_raw_output", None),
                ("_denominator_output", None),
            ))
        if self._debug_zero_adamw:
            fields.append(("_adamw_zero_gradient", None))
        fields.extend(
            ("_optimizer_outputs", index) for index in range(2)
        )
        replacements: dict[int, torch.Tensor] = {}
        for nonce, (name, index) in enumerate(fields, 61):
            container = getattr(self, name)
            value = container if index is None else container[index]
            if value is None:
                continue
            if value.ndim != 2 or int(value.shape[1]) != 32:
                raise ValueError(
                    f"AdamW staging tensor {name} has unsupported shape "
                    f"{tuple(value.shape)}"
                )
            owner = build_tt_lang_arena_page_copy(
                rows=int(value.shape[0]), columns=32, source_page_offset=0
            )
            destination = _device_seed(
                tuple(value.shape),
                dtype=value.dtype,
                device=value.device,
                nonce=nonce,
            )
            staged = boundary(owner(value, destination))[0]
            replacements[id(value)] = staged

        def rebound(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return replacements.get(id(value), value)

        self.optimizer_state = rebound(self.optimizer_state)
        self.moments_template = rebound(self.moments_template)
        self.denominator_template = rebound(self.denominator_template)
        self._denominator_raw_output = rebound(self._denominator_raw_output)
        self._denominator_output = rebound(self._denominator_output)
        self._adamw_zero_gradient = rebound(self._adamw_zero_gradient)
        self._optimizer_outputs = tuple(
            rebound(value) for value in self._optimizer_outputs
        )
        self.optimizer_output = rebound(self.optimizer_output)

    def configure_scheduled_optimizer(self,*,multipliers,beta1,beta2,epsilon,weight_decay):
        from .scheduled_packed_adamw import ScheduledPackedAdamW
        if hasattr(self,'_scheduled_optimizer'):
            raise RuntimeError('scheduled optimizer authority is already configured')
        policy=getattr(self,'_requested_optimizer_policy',None)
        options=(dict(execution_policy=policy)if policy is not None and policy.custom_optimizer else{})
        if getattr(self,'_source_typed_state_policy',None)=='source_mixed_lanes_v1':
            if set(multipliers)!=set(self.packed.norm_parameter_order):
                raise ValueError('Mixed optimizer requires every original source parameter group')
            self._scheduled_optimizer=tuple(ScheduledPackedAdamW(lane,
                multipliers={name:multipliers[name]for name in lane.norm_parameter_order},
                beta1=beta1,beta2=beta2,epsilon=epsilon,weight_decay=weight_decay,**options)
                for lane in self.packed.typed_lanes.lanes)
            return
        self._scheduled_optimizer=ScheduledPackedAdamW(self.packed,multipliers=multipliers,
            beta1=beta1,beta2=beta2,epsilon=epsilon,weight_decay=weight_decay,**options)

    def clip_adamw(
        self,
        gradients: torch.Tensor,
        scalars: AdamWScalars,
        *,
        clipped_boundary: Callable[[torch.Tensor], torch.Tensor] | None = None,
        adamw_input_boundary: (
            Callable[..., tuple[torch.Tensor, ...]] | None
        ) = None,
    ) -> torch.Tensor:
        if getattr(self,'_source_typed_state_policy',None)=='source_mixed_lanes_v1':
            return self._source_mixed_clip_adamw(gradients,scalars,
                clipped_boundary=clipped_boundary,adamw_input_boundary=adamw_input_boundary)
        if getattr(self,'_source_typed_state_policy',None)in ('source_fp32_v1','source_bf16_modules_v1'):
            return self._source_typed_clip_adamw(gradients,scalars,
                clipped_boundary=clipped_boundary,adamw_input_boundary=adamw_input_boundary)
        if tuple(gradients.shape) != self.packed.gradient_plan.physical_shape:
            raise ValueError("raw gradient arena has the wrong physical shape")
        debug_boundaries = os.environ.get(
            "TT_FINETUNE_DEBUG_OPTIMIZER_BOUNDARIES", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        debug_host_fence = os.environ.get(
            "TT_FINETUNE_DEBUG_ADAMW_HOST_FENCE", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}

        def host_fence(value: torch.Tensor, label: str) -> None:
            if not debug_host_fence:
                return
            sample_copy = build_tt_lang_arena_page_copy(
                rows=32, columns=32, source_page_offset=0
            )
            sample_destination = _device_seed(
                (32, 32), dtype=value.dtype, device=value.device, nonce=77
            )
            sample = sample_copy(value, sample_destination)
            if clipped_boundary is not None:
                sample = clipped_boundary(sample)
            sample.detach().cpu()
            print(
                f"TT_FINETUNE_RESIDENT_PHASE {label}_host_fence completed",
                flush=True,
            )
        if debug_boundaries:
            print("TT_FINETUNE_RESIDENT_PHASE gradient_clip submit", flush=True)
        if not _selected_gradient_clipping(self):
            # Raw source arena, including signed words/padding. Never use a
            # preseeded destination or debug template as the gradient input.
            clipped=gradients
        else:
            clip_operands=(
                gradients, self.clip_scaler, self.clip_norm_template,
                self.clip_norm_output_template, self.clip_constants,
                self.clip_coefficient_template, self.clipped_gradient_output,
            )
            row_seed=getattr(self,'clip_row_dtype_seed',None)
            clipped=(self.clip_owner(*clip_operands[:-1],row_seed,clip_operands[-1])
                if row_seed is not None else self.clip_owner(*clip_operands))
        if clipped_boundary is not None:
            clipped = clipped_boundary(clipped)
        host_fence(clipped, "gradient_clip")
        if debug_boundaries:
            print("TT_FINETUNE_RESIDENT_PHASE gradient_clip completed", flush=True)

        from .scheduled_packed_adamw import ScheduledAdamWInputs
        if isinstance(scalars,ScheduledAdamWInputs):
            if not hasattr(self,'_scheduled_optimizer'):
                raise RuntimeError('source-typed optimizer inputs lack their configured authority')
            state,step,lr=self.optimizer_state,scalars.previous_step,scalars.learning_rate
            if adamw_input_boundary is not None:
                # Preserve literal first-zero counter IR inside its first
                # numerical body. Its evolving device-data form is already
                # prepared explicitly on later updates.
                state,lr=adamw_input_boundary(state,lr)
            result,_=self._scheduled_optimizer(state,clipped,step,lr)
            self.clipped_gradient_output=clipped
            self._optimizer_output_index^=1;self.optimizer_output=result
            return result

        # A synchronized XLA wrapper can still retain its historical upload or
        # producer IR.  That is normally harmless in the monolithic executor,
        # but a segmented stack must make the update edge a true bounded graph
        # boundary.  Let the segmented scheduler replace every persistent
        # AdamW operand with its concrete device-data leaf before the owner is
        # traced.  Rebind both ping-pong destinations together so their alias
        # and selection semantics remain unchanged across evolving steps.
        if adamw_input_boundary is not None:
            boundary_inputs = (
                self.optimizer_state,
                scalars.decay_factor,
                scalars.denominator_scale,
                scalars.scaled_epsilon,
                self.moments_template,
                self.denominator_template,
                *self._optimizer_outputs,
            )
            if self._debug_split_adamw:
                assert self._denominator_raw_output is not None
                assert self._denominator_output is not None
                boundary_inputs += (
                    self._denominator_raw_output,
                    self._denominator_output,
                )
            if self._debug_zero_adamw:
                assert self._adamw_zero_gradient is not None
                boundary_inputs += (self._adamw_zero_gradient,)
            leaves = adamw_input_boundary(*boundary_inputs)
            expected_leaves = (
                8
                + (2 if self._debug_split_adamw else 0)
                + (1 if self._debug_zero_adamw else 0)
            )
            if len(leaves) != expected_leaves:
                raise RuntimeError(
                    "AdamW input boundary returned the wrong tensor count"
                )
            (
                self.optimizer_state,
                decay_factor,
                denominator_scale,
                scaled_epsilon,
                self.moments_template,
                self.denominator_template,
                output0,
                output1,
            ) = leaves[:8]
            if self._debug_split_adamw:
                self._denominator_raw_output = leaves[8]
                self._denominator_output = leaves[9]
            if self._debug_zero_adamw:
                self._adamw_zero_gradient = leaves[
                    10 if self._debug_split_adamw else 8
                ]
            self._optimizer_outputs = (output0, output1)
            scalars = AdamWScalars(
                decay_factor=decay_factor,
                denominator_scale=denominator_scale,
                scaled_epsilon=scaled_epsilon,
            )
        output = self._optimizer_outputs[self._optimizer_output_index]
        self._optimizer_output_index ^= 1
        self.optimizer_output = output
        state_input = (
            self._optimizer_outputs[1]
            if os.environ.get(
                "TT_FINETUNE_DEBUG_ADAMW_SEEDED_STATE", "0"
            ).strip().lower() in {"1", "true", "yes", "on"}
            else self.optimizer_state
        )
        adamw_gradient = (
            self._adamw_zero_gradient if self._debug_zero_adamw else clipped
        )
        assert adamw_gradient is not None
        if debug_boundaries:
            print("TT_FINETUNE_RESIDENT_PHASE adamw submit", flush=True)
        if self._debug_split_adamw:
            assert self._adamw_phase_owners is not None
            assert self._denominator_raw_output is not None
            assert self._denominator_output is not None
            moments = self._adamw_phase_owners["moments"](
                state_input,
                adamw_gradient,
                scalars.decay_factor,
                self.moments_template,
            )
            if clipped_boundary is not None:
                moments = clipped_boundary(moments)
            host_fence(moments, "adamw_moments")
            print("TT_FINETUNE_RESIDENT_PHASE adamw_moments completed", flush=True)
            denominator_raw = self._adamw_phase_owners["denominator"](
                moments,
                scalars.denominator_scale,
                scalars.scaled_epsilon,
                self._denominator_raw_output,
            )
            if clipped_boundary is not None:
                denominator_raw = clipped_boundary(denominator_raw)
            host_fence(denominator_raw, "adamw_denominator")
            print(
                "TT_FINETUNE_RESIDENT_PHASE adamw_denominator completed",
                flush=True,
            )
            denominator = self._adamw_phase_owners["epsilon"](
                denominator_raw,
                scalars.scaled_epsilon,
                scalars.denominator_scale,
                self._denominator_output,
            )
            if clipped_boundary is not None:
                denominator = clipped_boundary(denominator)
            host_fence(denominator, "adamw_epsilon")
            print("TT_FINETUNE_RESIDENT_PHASE adamw_epsilon completed", flush=True)
            updated = self._adamw_phase_owners["parameter"](
                moments,
                denominator,
                scalars.decay_factor,
                output,
            )
            if clipped_boundary is not None:
                updated = clipped_boundary(updated)
            host_fence(updated, "adamw_parameter")
            print("TT_FINETUNE_RESIDENT_PHASE adamw_parameter completed", flush=True)
        else:
            updated = self.adamw_owner(
                state_input, adamw_gradient, scalars.decay_factor,
                scalars.denominator_scale, scalars.scaled_epsilon,
                self.moments_template, self.denominator_template, output,
            )
        if getattr(self,'_gradient_clipping_enabled',True):self.clipped_gradient_output = clipped
        self.optimizer_state = updated
        return updated

    def _source_typed_clip_adamw(self,gradients,scalars,*,clipped_boundary,adamw_input_boundary):
        from .scheduled_packed_adamw import ScheduledAdamWInputs
        if (not isinstance(scalars,ScheduledAdamWInputs)or not hasattr(self,'_scheduled_optimizer')):
            raise ValueError('Typed update requires its configured source-typed optimizer inputs')
        if (gradients.dtype!=self.packed.trainable_pages.dtype or gradients.device!=self.optimizer_state.device
                or tuple(gradients.shape)!=self.packed.gradient_plan.physical_shape):
            raise ValueError('Typed raw gradient arena differs from its actual state lane')
        # The immutable selection also preserves None as actual raw passthrough.
        _selected_gradient_clipping(self)
        clipped,_,_=self.clip_owner(gradients)
        if clipped_boundary is not None:clipped=clipped_boundary(clipped)
        state,lr=self.optimizer_state,scalars.learning_rate
        if adamw_input_boundary is not None:state,lr=adamw_input_boundary(state,lr)
        result,_=self._scheduled_optimizer(state,clipped,scalars.previous_step,lr)
        self.clipped_gradient_output=clipped
        self.optimizer_state=result
        self.optimizer_output=result
        return result

    def _source_mixed_clip_adamw(self,gradients,scalars,*,clipped_boundary,adamw_input_boundary):
        from .scheduled_packed_adamw import ScheduledAdamWInputs
        if not isinstance(scalars,ScheduledAdamWInputs)or not hasattr(self,'_scheduled_optimizer'):
            raise ValueError('Mixed update requires its configured original optimizer and FP32 scalar inputs')
        self.packed.validate_lanes(gradients,planes=1)
        state_device=self.packed.validate_lanes(self.optimizer_state,planes=3)
        if self.packed.validate_lanes(gradients,planes=1)!=state_device:
            raise ValueError('Mixed gradient and state lanes changed execution device')
        _selected_gradient_clipping(self)
        clipped,_,_=self.clip_owner(gradients)
        if clipped_boundary is not None:clipped=clipped_boundary(clipped)
        state,lr=self.optimizer_state,scalars.learning_rate
        if adamw_input_boundary is not None:state,lr=adamw_input_boundary(state,lr)
        # Construct every original-precision result before publishing ANY
        # state lane. The sole engine owns the shared completed generation.
        results=tuple(owner(current,gradient,scalars.previous_step,lr)[0]
            for owner,current,gradient in zip(self._scheduled_optimizer,state,clipped,strict=True))
        self.packed.validate_lanes(results,planes=3)
        self.clipped_gradient_output=clipped;self.optimizer_state=results;self.optimizer_output=results
        return results

    def update_logical_gradients(
        self,
        gradients: dict[str, torch.Tensor],
        scalars: AdamWScalars,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Device-pack logical gradients and apply the exact packed update."""

        arena = self.packed.pack_logical_gradients(gradients)
        return arena, self.clip_adamw(arena, scalars)


def _device_seed(
    shape: tuple[int, ...], *, dtype: torch.dtype, device: torch.device,
    nonce: int = 0,
) -> torch.Tensor:
    from .segmented_resident_engine import symbolic_device_seed
    symbolic = symbolic_device_seed(shape, dtype, nonce)
    if symbolic is not None:
        return symbolic
    value = torch.zeros(shape, dtype=dtype)
    if nonce:
        value.reshape(-1)[0] = float(nonce) / 128.0
    return value.to(device)


class ResidentStackEngine:
    """Stateful forward→loss-seed→backward→clip→AdamW device bridge."""

    def configure_gradient_clipping(self,maximum):
        _configure_gradient_clipping(self,maximum)

    def __init__(
        self,
        packed: PackedTransformerStack,
        *,
        source_bundle: str | Path,
        descriptor_bundle: str | Path | None,
        device: torch.device,
        grouped_norms: bool = True,
        stack_only: bool = False,
        compact_forward: bool = False,
        canonical_exact_attention: bool = False,
        o_lora_k_tiles_per_phase: int | None = None,
        native_bounded_causal_lm_edge: bool = False,
        diagnostic_top_full_backward: bool = False,
        diagnostic_top_mlp_only: bool = False,
        diagnostic_top_mlp_direct: bool = False,
        diagnostic_top_attention_parameter_source: str = "packed",
        diagnostic_top_attention_stage: str | None = None,
        backward_direct_public_checkpoints: bool | None = None,
        diagnostic_forward_separate_parameters: bool = False,
        diagnostic_forward_checkpoint_layer: int | None = None,
    ) -> None:
        if packed.abi_version != "resident_v1":
            raise ValueError("legacy resident owner cannot consume the streamed packed ABI")
        self.packed = packed
        self.device = device
        self.stack_only = bool(stack_only)
        source_bundle = Path(source_bundle)
        descriptor_bundle = (
            None if descriptor_bundle is None else Path(descriptor_bundle)
        )
        if not (source_bundle / "manifest.json").is_file():
            raise ValueError(
                f"missing accepted resident runtime source manifest: {source_bundle}"
            )
        if not self.stack_only and descriptor_bundle is None:
            raise ValueError(
                "resident update execution requires an AdamW descriptor bundle"
            )
        if (
            descriptor_bundle is not None
            and not (descriptor_bundle / "manifest.json").is_file()
        ):
            raise ValueError(
                f"missing accepted AdamW descriptor manifest: {descriptor_bundle}"
            )

        shape = packed.shape
        if shape.layer_active_lora_roles and len(set(shape.layer_active_lora_roles)) > 1:
            raise ValueError("heterogeneous LoRA layers require the per-layer streamed owner")
        if shape.batch_size != 1:
            raise ValueError(
                "the frozen resident runtime resident specialization requires batch 1"
            )
        if backward_direct_public_checkpoints is None:
            # Both qualified checkpoint layouts carry raw FP32 halves inside
            # a BF16 arena.  A semantic private import may preserve ordinary
            # BF16 pages while canonicalizing those raw halves, which first
            # appears as a small Q/K/V backward divergence.  Consume the
            # device-produced parity arenas directly; the backward builder
            # still reserves the legacy private tensor IDs so the qualified
            # reverse L1 address plan is unchanged.
            backward_direct_public_checkpoints = True
        common = dict(
            layer_count=shape.layers,
            block_page_offsets=packed.block_page_offsets,
            source_bundle=str(source_bundle),
            sequence_length=shape.sequence_length,
            hidden_features=shape.hidden_features,
            intermediate_features=shape.intermediate_features,
            kv_features=shape.kv_features,
            query_heads=shape.query_heads,
            kv_heads=shape.kv_heads,
            head_dim=shape.head_dim,
            physical_rank=shape.physical_rank,
            lora_scale=shape.lora_scale,
            attention_scale=shape.attention_scale,
            rmsnorm_epsilon=shape.rmsnorm_epsilon,
            has_bias=shape.has_bias,
            active_lora_roles=shape.active_lora_roles,
            o_lora_k_tiles_per_phase=o_lora_k_tiles_per_phase,
        )
        if canonical_exact_attention and not compact_forward:
            raise ValueError(
                "canonical exact attention requires compact_forward=True"
            )
        exact_schedule = dict(
            canonical_exact_attention=canonical_exact_attention,
            logical_rank=shape.logical_rank,
        )
        self.compiled_backward_recompute = os.environ.get(
            "TT_FINETUNE_DIAGNOSTIC_COMPILED_BACKWARD", "0"
        ) == "1"
        self._forward_owner_kwargs = dict(
            **common,
            **exact_schedule,
            # The compiled primal uses one SiLU op, independently of rank.
            # Its reverse replay retains the separate FP32 sigmoid schedule.
            # Preserve the legacy default contract when this path is off.
            compiled_forward_activation=self.compiled_backward_recompute,
            compact_forward=compact_forward,
            reuse_backward_scratch=True,
            execution_phase="forward",
            debug_forward_checkpoint_only=(
                diagnostic_forward_checkpoint_layer is not None
            ),
            debug_forward_checkpoint_layer=(
                -1
                if diagnostic_forward_checkpoint_layer is None
                else diagnostic_forward_checkpoint_layer
            ),
            debug_forward_checkpoint_separate_parameters=(
                diagnostic_forward_separate_parameters
            ),
        )
        forward_phase_text = os.environ.get("TT_FINETUNE_DIAGNOSTIC_FORWARD_PROJECTION_PHASES")
        forward_phases = None if forward_phase_text is None else tuple(
            int(v) for v in forward_phase_text.split(",")
        )
        self.forward_owner = build_tt_lang_multi_layer_gradient_arena_schedule(
            **self._forward_owner_kwargs,
            forward_projection_k_phases=forward_phases,
        )
        self._recompute_forward_owner = None
        diagnostic_top_hidden_input_only = (
            diagnostic_top_attention_stage == "hidden_input"
        )
        self._backward_owner_kwargs = dict(
            **common,
            compiled_backward_math=self.compiled_backward_recompute,
            logical_rank=shape.logical_rank,
            execution_phase="backward",
            debug_top_full_backward=diagnostic_top_full_backward,
            debug_top_stop_after_mlp=diagnostic_top_mlp_only,
            debug_top_skip_hidden_copy=diagnostic_top_mlp_direct,
            debug_top_attention_stage=(
                None
                if diagnostic_top_hidden_input_only
                else diagnostic_top_attention_stage
            ),
            debug_top_hidden_input_only=diagnostic_top_hidden_input_only,
            backward_direct_public_checkpoints=(
                backward_direct_public_checkpoints
            ),
            debug_top_attention_parameter_source=(
                diagnostic_top_attention_parameter_source
            ),
            debug_reverse_layer_limit=(
                int(os.environ["TT_FINETUNE_DEBUG_REVERSE_LAYER_LIMIT"])
                if "TT_FINETUNE_DEBUG_REVERSE_LAYER_LIMIT" in os.environ
                else -1
            ),
            reverse_handoff_storage=os.environ.get(
                "TT_FINETUNE_DEBUG_BACKWARD_HANDOFF_STORAGE", "private_l1"
            ),
            # Qwen's biased/rank-16 backward has a one-layer delayed TTNN
            # consumer on the private attention scratch.  Consecutively
            # reusing one DPS/L1 group lets the next layer overwrite that
            # storage before the prior consumer has retired.  Ping-pong the
            # two groups; bias-free Smol keeps the smaller one-group plan.
            reuse_backward_scratch=(
                min(4, shape.layers) if shape.has_bias else True
            ),
        )
        self.backward_owner = build_tt_lang_multi_layer_gradient_arena_schedule(
            **self._backward_owner_kwargs
        )
        self._clip_owner_kwargs = dict(
                layer_count=shape.layers,
                sequence_length=shape.sequence_length,
                hidden_features=shape.hidden_features,
                intermediate_features=shape.intermediate_features,
                kv_features=shape.kv_features,
                physical_rank=shape.physical_rank,
                grouped_norms=grouped_norms,
                multiply_sqrt_contract=self.compiled_backward_recompute,
        )
        self.clip_owner = (
            None
            if self.stack_only else
            build_tt_lang_packed_gradient_clip_owner(
                layer_count=shape.layers,
                sequence_length=shape.sequence_length,
                hidden_features=shape.hidden_features,
                intermediate_features=shape.intermediate_features,
                kv_features=shape.kv_features,
                physical_rank=shape.physical_rank,
                grouped_norms=grouped_norms,
                multiply_sqrt_contract=self.compiled_backward_recompute,
            )
        )
        from .native_execution_policy import current_policy
        self._requested_optimizer_policy=current_policy()
        if not self.stack_only and self._requested_optimizer_policy.custom_optimizer:
            from .adamw_range_storage import build_public_optimizer_group_owner
            self.adamw_owner=build_public_optimizer_group_owner(str(descriptor_bundle),packed,self._requested_optimizer_policy)
        else:
            self.adamw_owner = (
                None
                if self.stack_only else
                build_tt_lang_adamw_descriptor_owner(
                    descriptor_bundle=str(descriptor_bundle)
                )
            )
        self._debug_split_adamw = os.environ.get(
            "TT_FINETUNE_DEBUG_SPLIT_ADAMW", "0"
        ).strip().lower() in {"1", "true", "yes", "on"} and not self.stack_only
        self._adamw_phase_owners = (
            {
                phase: build_tt_lang_adamw_descriptor_phase(
                    descriptor_bundle=str(descriptor_bundle), phase=phase
                )
                for phase in ("moments", "denominator", "epsilon", "parameter")
            }
            if self._debug_split_adamw else None
        )
        optimizer_rows = packed.trainable_pages.shape[0]
        if not self.stack_only and (
            self.adamw_owner is None
            or
            self.adamw_owner.rows != optimizer_rows
            or self.adamw_owner.gradient_page_offset
            != packed.gradient_plan.scratch_pages
            or self.adamw_owner.gradient_pages
            != shape.layers * packed.gradient_plan.layer_gradient_pages
        ):
            raise ValueError(
                "AdamW descriptor does not match the real model's packed state"
            )

        per_layer_forward_builder = (
            build_tt_lang_resident_layer_forward_compact_owner
            if compact_forward
            else build_tt_lang_resident_layer_forward_trainable_owner
        )
        exact_forward_kwargs = (
            {
                "canonical_native_o_path": True,
                "exact_attention_tail": True,
                # Match the accepted per-layer autograd oracle.  Its Smol
                # rank-32+ path keeps the original FP32 attention tail and
                # ordinary per-projection LoRA schedule; only rank 8 uses the
                # packed Q/V/K specialization.
                "canonical_bf16_attention": False,
                "fused_exact_attention_owner": (
                    os.environ.get(
                        "TT_FINETUNE_FUSED_EXACT_ATTENTION_OWNER", "0"
                    ) == "1"
                ),
                "fused_exact_mlp_owner": (
                    os.environ.get(
                        "TT_FINETUNE_FUSED_EXACT_MLP_OWNER", "0"
                    ) == "1"
                ),
                "canonical_grouped_qkv_rank": bool(
                    not shape.has_bias and shape.logical_rank == 8
                ),
                # Retained only as an explicit diagnostic/fallback contract.
                # The production biased rank-8 path now reproduces the
                # framework's fused [Q|K|V] geometry and reduction schedule.
                "canonical_separate_qkv_rank": bool(
                    shape.has_bias and shape.logical_rank == 8
                    and os.environ.get(
                        "TT_FINETUNE_SEPARATE_QKV_RANK8_REFERENCE", "0"
                    ) == "1"
                ),
                "logical_rank": shape.logical_rank,
            }
            if canonical_exact_attention else {}
        )
        topology_forward_kwargs = (
            {"active_lora_roles": shape.active_lora_roles}
            if compact_forward else {}
        )
        per_layer_forward = per_layer_forward_builder(
            sequence_length=shape.sequence_length,
            hidden_features=shape.hidden_features,
            intermediate_features=shape.intermediate_features,
            kv_features=shape.kv_features,
            query_heads=shape.query_heads,
            kv_heads=shape.kv_heads,
            head_dim=shape.head_dim,
            physical_rank=shape.physical_rank,
            lora_scale=shape.lora_scale,
            attention_scale=shape.attention_scale,
            has_bias=shape.has_bias,
            input_rmsnorm_epsilon=shape.rmsnorm_epsilon,
            post_attention_rmsnorm_epsilon=shape.rmsnorm_epsilon,
            hidden_page_base=0,
            publish_layer_output_at_page_zero=False,
            o_lora_k_tiles_per_phase=o_lora_k_tiles_per_phase,
            **topology_forward_kwargs,
            **exact_forward_kwargs,
        )
        final_layer = (
            shape.layers - 1
            if diagnostic_forward_checkpoint_layer is None
            else diagnostic_forward_checkpoint_layer
        )
        diagnostic_checkpoint_stage = os.environ.get(
            "TT_FINETUNE_DEBUG_FORWARD_CHECKPOINT_STAGE", "layer_output"
        )
        diagnostic_columns = shape.hidden_features
        if (
            diagnostic_forward_checkpoint_layer is not None
            and diagnostic_checkpoint_stage != "layer_output"
        ):
            diagnostic_slice = per_layer_forward.forward_plan.arena.slice(
                diagnostic_checkpoint_stage
            )
            if diagnostic_slice.pages_per_tile != 1:
                raise ValueError(
                    "forward checkpoint diagnostic cannot expose raw multi-page "
                    f"tiles: {diagnostic_checkpoint_stage!r}"
                )
            sequence_tiles = shape.sequence_length // 32
            if diagnostic_slice.logical_tiles % sequence_tiles:
                raise ValueError(
                    "forward checkpoint diagnostic stage is not token-major: "
                    f"{diagnostic_checkpoint_stage!r}"
                )
            diagnostic_columns = (
                diagnostic_slice.logical_tiles // sequence_tiles
            ) * 32
            diagnostic_page_offset = diagnostic_slice.page_offset
        else:
            diagnostic_page_offset = per_layer_forward.layer_output_page_offset
        final_page_offset = (
            (
                (final_layer // 2) * per_layer_forward.layer_allocated_pages
                if diagnostic_forward_checkpoint_layer is None else 0
            )
            + diagnostic_page_offset
        )
        self.final_checkpoint_parity = (
            final_layer % 2
            if diagnostic_forward_checkpoint_layer is None else 0
        )
        self.layer_checkpoint_rows = per_layer_forward.output_shape[0]
        self.layer_checkpoint_columns = per_layer_forward.output_shape[1]
        self.layer_allocated_pages = per_layer_forward.layer_allocated_pages
        self.layer_output_page_offset = (
            per_layer_forward.layer_output_page_offset
        )
        self.final_hidden_copy = build_tt_lang_arena_page_copy(
            rows=shape.sequence_length,
            columns=diagnostic_columns,
            source_page_offset=final_page_offset,
        )
        self.diagnostic_forward_checkpoint = (
            diagnostic_forward_checkpoint_layer is not None
        )
        self.diagnostic_forward_checkpoint_columns = diagnostic_columns
        self.diagnostic_forward_layout = {
            "attention": {
                region.name: {
                    "page_offset": region.page_offset,
                    "page_count": region.page_count,
                    "logical_tiles": region.logical_tiles,
                    "pages_per_tile": region.pages_per_tile,
                    "dtype": region.dtype,
                }
                for region in per_layer_forward.forward_plan.arena.slices
            },
            "layer_output": {
                "page_offset": per_layer_forward.layer_output_page_offset,
                "page_count": (
                    shape.sequence_length // 32
                ) * (shape.hidden_features // 32),
                "dtype": "bfloat16",
            },
            "mlp_gate": {
                "page_offset": per_layer_forward.mlp_gate_page_offset,
                "page_count": (
                    shape.sequence_length // 32
                ) * (shape.intermediate_features // 32),
                "dtype": "bfloat16",
            },
            "mlp_up": {
                "page_offset": per_layer_forward.mlp_up_page_offset,
                "page_count": (
                    shape.sequence_length // 32
                ) * (shape.intermediate_features // 32),
                "dtype": "bfloat16",
            },
        }
        if per_layer_forward.input_rmsnorm_debug_page_offset is not None:
            self.diagnostic_forward_layout["input_rmsnorm"] = {
                "page_offset": (
                    per_layer_forward.input_rmsnorm_debug_page_offset
                ),
                "page_count": (
                    shape.sequence_length // 32
                ) * (shape.hidden_features // 32),
                "dtype": "bfloat16",
            }

        bf16 = torch.bfloat16
        hidden_shape = (shape.sequence_length, shape.hidden_features)
        attention_shape = full_attention_backward_arena_shape(
            tokens=shape.sequence_length,
            hidden_features=shape.hidden_features,
            kv_features=shape.kv_features,
        )
        mlp_shapes = (
            (32, shape.hidden_features),
            (shape.intermediate_features, 32),
            (32, shape.hidden_features),
            (shape.intermediate_features, 32),
            (32, shape.intermediate_features),
            (shape.hidden_features, 32),
        )
        self.fp32_seed_a = _device_seed(
            hidden_shape, dtype=torch.float32, device=device
        )
        self.fp32_seed_b = _device_seed(
            hidden_shape, dtype=torch.float32, device=device, nonce=1
        )
        self.bf16_seed = _device_seed(hidden_shape, dtype=bf16, device=device)
        self.checkpoint_template = _device_seed(
            per_layer_forward.output_shape, dtype=bf16, device=device
        )
        self.hidden_template = _device_seed(
            hidden_shape, dtype=bf16, device=device, nonce=2
        )
        self.attention_template = _device_seed(
            attention_shape, dtype=bf16, device=device, nonce=3
        )
        self.mlp_templates = tuple(
            _device_seed(shape_, dtype=bf16, device=device, nonce=4 + index)
            for index, shape_ in enumerate(mlp_shapes)
        )
        self.gradient_template = _device_seed(
            packed.gradient_plan.physical_shape,
            dtype=bf16,
            device=device,
            nonce=10,
        )
        self.frozen = packed.frozen_pages.to(device)
        parameters = packed.trainable_pages.to(device)
        self.optimizer_state = torch.cat((
            parameters,
            torch.zeros_like(parameters),
            torch.zeros_like(parameters),
        ))
        self.block_templates = tuple(value.to(device) for value in packed.block_template)

        # Forward is also destination-passing.  The checkpoint arenas contain
        # the complete autograd state consumed by backward, including raw
        # FP32 halves carried in BF16 pages.  Reusing the just-produced arena
        # as the destination of the next invocation made unwritten/padding
        # pages and runtime buffer lifetimes part of the numerical result.
        # Alternate complete arena pairs so a forward never publishes into
        # the same physical destination used by the preceding forward.
        self._checkpoint_outputs = tuple(
            tuple(
                _device_seed(
                    arena_shape,
                    dtype=bf16,
                    device=device,
                    nonce=20 + output_index * 2 + arena_index,
                )
                for arena_index, arena_shape in enumerate(
                    self.forward_owner.checkpoint_arena_shapes
                )
            )
            for output_index in range(2)
        )
        self._checkpoint_output_index = 0
        self.checkpoints = list(self._checkpoint_outputs[0])
        self._final_hidden_outputs = (
            _device_seed(
                (shape.sequence_length, diagnostic_columns),
                dtype=bf16, device=device, nonce=24
            ),
            _device_seed(
                (shape.sequence_length, diagnostic_columns),
                dtype=bf16, device=device, nonce=25
            ),
        )
        self._final_hidden_output_index = 0
        self.final_hidden_output = self._final_hidden_outputs[0]
        self.gradient_output = _device_seed(
            packed.gradient_plan.physical_shape,
            dtype=bf16, device=device, nonce=26,
        )
        self.final_input_gradient_output = _device_seed(
            hidden_shape, dtype=bf16, device=device, nonce=27
        )
        if self.stack_only:
            # A segment consumes the canonical [parameter|m|v] ABI so its
            # compiled input shape is identical to a complete resident owner,
            # but it delegates all update storage to one global owner.  Do not
            # replicate clip and AdamW workspaces once per layer partition.
            self.clip_scaler = None
            self.clip_norm_template = None
            self.clip_norm_output_template = None
            self.clip_constants = None
            self.clip_coefficient_template = None
            self.clipped_gradient_output = None
            self.moments_template = None
            self.denominator_template = None
            self._denominator_raw_output = None
            self._denominator_output = None
            self._optimizer_outputs: tuple[torch.Tensor, ...] = ()
            self._optimizer_output_index = 0
            self.optimizer_output = self.optimizer_state
        else:
            self.clip_scaler = torch.cat((
                torch.ones((32, 32), dtype=bf16),
                torch.full((32, 32), 0.5, dtype=bf16),
            )).to(device)
            norm_rows = len(packed.gradient_plan.slices) * 32
            self.clip_norm_template = _device_seed(
                (norm_rows, 32), dtype=bf16, device=device, nonce=25
            )
            self.clip_norm_output_template = _device_seed(
                (norm_rows, 32), dtype=bf16, device=device, nonce=26
            )
            self.clip_constants = torch.cat((
                torch.full((32, 32), 1.0e-6, dtype=bf16),
                torch.ones((32, 32), dtype=bf16),
                torch.ones((32, 32), dtype=bf16),
            )).to(device)
            self.clip_coefficient_template = _device_seed(
                (32, 32), dtype=bf16, device=device, nonce=27
            )
            self.clipped_gradient_output = _device_seed(
                packed.gradient_plan.physical_shape,
                dtype=bf16,
                device=device,
                nonce=28,
            )
            self.moments_template = _device_seed(
                ((32,32)if self._requested_optimizer_policy.custom_optimizer else(4 * optimizer_rows, 32)), dtype=bf16, device=device, nonce=29
            )
            self.denominator_template = _device_seed(
                ((32,32)if self._requested_optimizer_policy.custom_optimizer else(optimizer_rows, 32)), dtype=torch.float32, device=device, nonce=30
            )
            self._denominator_raw_output = (
                _device_seed(
                    (optimizer_rows, 32),
                    dtype=torch.float32,
                    device=device,
                    nonce=33,
                )
                if self._debug_split_adamw else None
            )
            self._denominator_output = (
                _device_seed(
                    (optimizer_rows, 32),
                    dtype=torch.float32,
                    device=device,
                    nonce=34,
                )
                if self._debug_split_adamw else None
            )
            # AdamW is a destination-passing operation.  A single destination
            # becomes the authoritative input after step one; passing it as the
            # next destination too is an unsafe read/write alias.  Ping-pong two
            # device buffers so every invocation reads a complete immutable state
            # while publishing its successor.
            self._optimizer_outputs = (
                _device_seed(
                    (3 * optimizer_rows, 32), dtype=bf16, device=device, nonce=31
                ),
                _device_seed(
                    (3 * optimizer_rows, 32), dtype=bf16, device=device, nonce=32
                ),
            )
            self._optimizer_output_index = 0
            self.optimizer_output = self._optimizer_outputs[0]
        self._pending_checkpoints: tuple[torch.Tensor, torch.Tensor] | None = None
        self.compact_forward = bool(compact_forward)
        self.canonical_exact_attention = bool(canonical_exact_attention)
        self.native_bounded_causal_lm_edge = bool(
            native_bounded_causal_lm_edge
        )
        if self.stack_only and self.native_bounded_causal_lm_edge:
            raise ValueError(
                "a stack-only partition cannot own the global causal-LM edge"
            )
        self._native_causal_lm_workspace: (
            CausalLMNativeWorkspace | None
        ) = None

    def device_state_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return this owner's persistent buffers without creating a graph.

        A segmented executor uses this inventory to materialize one bounded
        partition at a time.  Otherwise a later global XLA step marker sees
        every host-backed partition simultaneously and emits thousands of
        redundant layout-transfer programs before any resident owner runs.
        """

        values: list[torch.Tensor] = [
            self.fp32_seed_a,
            self.fp32_seed_b,
            self.bf16_seed,
            self.checkpoint_template,
            self.hidden_template,
            self.attention_template,
            *self.mlp_templates,
            self.gradient_template,
            self.frozen,
            self.optimizer_state,
            *self.block_templates,
            *(
                tensor
                for pair in self._checkpoint_outputs
                for tensor in pair
            ),
            *self._final_hidden_outputs,
            self.gradient_output,
            self.final_input_gradient_output,
        ]
        for value in (
            self.clip_scaler,
            self.clip_norm_template,
            self.clip_norm_output_template,
            self.clip_constants,
            self.clip_coefficient_template,
            self.clipped_gradient_output,
            self.moments_template,
            self.denominator_template,
            self._denominator_raw_output,
            self._denominator_output,
            *self._optimizer_outputs,
        ):
            if value is not None:
                values.append(value)
        # The public list may contain aliases (for example the current output
        # and one ping-pong destination).  Submit each lazy tensor once.
        unique: list[torch.Tensor] = []
        seen: set[int] = set()
        for value in values:
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
            unique.append(value)
        return tuple(unique)

    def rebind_device_state_tensors(
        self, leaves: tuple[torch.Tensor, ...]
    ) -> None:
        """Replace every persistent owner tensor with its device-data leaf."""

        previous = self.device_state_tensors()
        if len(leaves) != len(previous):
            raise ValueError(
                "resident owner state leaf count differs: "
                f"{len(leaves)} != {len(previous)}"
            )
        replacements = {
            id(source): target
            for source, target in zip(previous, leaves, strict=True)
        }

        def rebound(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return replacements.get(id(value), value)

        for name in (
            "fp32_seed_a",
            "fp32_seed_b",
            "bf16_seed",
            "checkpoint_template",
            "hidden_template",
            "attention_template",
            "gradient_template",
            "frozen",
            "optimizer_state",
            "gradient_output",
            "final_input_gradient_output",
            "clip_scaler",
            "clip_norm_template",
            "clip_norm_output_template",
            "clip_constants",
            "clip_coefficient_template",
            "clipped_gradient_output",
            "moments_template",
            "denominator_template",
            "_denominator_raw_output",
            "_denominator_output",
        ):
            setattr(self, name, rebound(getattr(self, name, None)))
        self.mlp_templates = tuple(rebound(value) for value in self.mlp_templates)
        self.block_templates = tuple(
            rebound(value) for value in self.block_templates
        )
        self._checkpoint_outputs = tuple(
            tuple(rebound(value) for value in pair)
            for pair in self._checkpoint_outputs
        )
        self._final_hidden_outputs = tuple(
            rebound(value) for value in self._final_hidden_outputs
        )
        self._optimizer_outputs = tuple(
            rebound(value) for value in self._optimizer_outputs
        )
        self.checkpoints = [rebound(value) for value in self.checkpoints]
        if self._pending_checkpoints is not None:
            self._pending_checkpoints = tuple(
                rebound(value) for value in self._pending_checkpoints
            )
        self.final_hidden_output = rebound(self.final_hidden_output)
        self.optimizer_output = rebound(self.optimizer_output)

        rebound_values = self.device_state_tensors()
        if len(rebound_values) != len(leaves) or any(
            current is not leaf
            for current, leaf in zip(rebound_values, leaves, strict=True)
        ):
            raise AssertionError("resident owner state was not rebound exactly")

    def stage_device_layout(
        self,
        boundary: Callable[..., tuple[torch.Tensor, ...]],
    ) -> None:
        """Place persistent stack operands in device-tiled storage.

        ``_xla_sync_multi`` turns lazy wrappers into device-data leaves, but a
        TT PJRT leaf may still own host-layout storage.  A later resident owner
        then tries to convert every large frozen/checkpoint operand while one
        executable is being admitted, which can fill the dispatch ring before
        any program retires.  Stage each tensor through one bounded page-copy
        owner and retain only the resulting device-layout leaf.

        This is deliberately value- and model-agnostic: the resident ABI is a
        collection of tile-aligned rank-2 tensors, and geometry alone selects
        each copy program.
        """

        # Do not compile one XLA graph per persistent tensor.  That made a
        # partition with several distinct arena geometries spend minutes in
        # serial TTIR/TTNN lowering before its first resident owner could run.
        # A small graph of page-copy owners is still bounded (and therefore
        # cannot recreate the original unbounded host-layout upload burst),
        # while allowing the compiler to lower independent copies together.
        stage_batch = 4
        staged: list[torch.Tensor] = []
        pending: list[torch.Tensor] = []
        values = self.device_state_tensors()
        for nonce, value in enumerate(values, 101):
            if value.ndim != 2:
                raise ValueError(
                    "resident staging requires rank-2 tensors, got "
                    f"{tuple(value.shape)}"
                )
            rows, columns = map(int, value.shape)
            if rows % 32 or columns % 32:
                raise ValueError(
                    "resident staging requires tile-aligned tensors, got "
                    f"{tuple(value.shape)}"
                )
            owner = build_tt_lang_arena_page_copy(
                rows=rows, columns=columns, source_page_offset=0
            )
            destination = _device_seed(
                (rows, columns),
                dtype=value.dtype,
                device=value.device,
                nonce=nonce,
            )
            pending.append(owner(value, destination))
            if len(pending) == stage_batch:
                staged.extend(boundary(*pending))
                pending.clear()
        if pending:
            staged.extend(boundary(*pending))
        if len(staged) != len(values):
            raise AssertionError(
                "resident layout staging changed the persistent tensor count"
            )
        self.rebind_device_state_tensors(tuple(staged))

    @property
    def public_custom_calls_per_step(self) -> int:
        # Forward, final-hidden extraction, backward, clipping, AdamW.  Generic
        # final norm/head/loss operations are reported separately by StableHLO.
        if self.stack_only:
            return 3
        return (7 if self.native_bounded_causal_lm_edge else 5) - int(not getattr(self,'_gradient_clipping_enabled',True))

    @property
    def physical_programs_per_step(self) -> int:
        return sum(self.physical_program_breakdown.values())

    @property
    def physical_program_breakdown(self) -> dict[str, int]:
        """Expose the actual device-program composition of one resident step."""

        result = {
            "resident_forward": int(self.forward_owner.physical_programs),
            "final_hidden_publication": 1,
            "resident_backward": int(self.backward_owner.physical_programs),
        }
        if not self.stack_only:
            assert self.clip_owner is not None
            assert self.adamw_owner is not None
            result.update({
                "gradient_clipping": int(self.clip_owner.physical_programs) if getattr(self,'_gradient_clipping_enabled',True) else 0,
                "adamw": int(self.adamw_owner.physical_programs),
            })
        return result

    def forward_hidden(self, initial_hidden: torch.Tensor) -> torch.Tensor:
        return self._run_forward_hidden(initial_hidden, self.forward_owner)

    def recompute_hidden(self, initial_hidden: torch.Tensor) -> torch.Tensor:
        """Replace backward checkpoints under the explicit FP32 replay contract.

        Original forward hidden/loss values remain owned by the caller. The
        existing alternate checkpoint/output destinations are reused, and the
        packed parameter/state tensors are not rebuilt or copied. Admission
        and all cache identities include the different activation contract.
        """
        if self._pending_checkpoints is None:
            raise RuntimeError("resident recomputation requires pending forward checkpoints")
        if self._recompute_forward_owner is None:
            # Diagnostic only: observed reference grouping can change QKV's
            # K-reduction schedule independently of O. Explicitly pass both
            # phases through cached builder identities; never route by model.
            phase_text = os.environ.get("TT_FINETUNE_DIAGNOSTIC_RECOMPUTE_PROJECTION_PHASES")
            projection_phases = None if phase_text is None else tuple(int(v) for v in phase_text.split(","))
            self._recompute_forward_owner = build_tt_lang_multi_layer_gradient_arena_schedule(
                **self._forward_owner_kwargs,
                compiled_backward_activation=True,
                compiled_backward_attention=True,
                recompute_projection_k_phases=projection_phases,
            )
            if (self._recompute_forward_owner.checkpoint_arena_shapes
                    != self.forward_owner.checkpoint_arena_shapes):
                self._recompute_forward_owner = None
                raise RuntimeError("recomputation changed the resident checkpoint ABI")
        try:
            return self._run_forward_hidden(initial_hidden, self._recompute_forward_owner)
        except Exception:
            # A partial replay must never be mistaken for the old valid
            # backward generation after an execution/admission failure.
            self._pending_checkpoints = None
            raise

    def _run_forward_hidden(self, initial_hidden: torch.Tensor, owner) -> torch.Tensor:
        shape = self.packed.shape
        flat = initial_hidden.reshape(shape.sequence_length, shape.hidden_features)
        checkpoint_destinations = self._checkpoint_outputs[
            self._checkpoint_output_index
        ]
        self._checkpoint_output_index ^= 1
        checkpoints = owner(
            flat,
            self.bf16_seed,
            self.fp32_seed_a,
            self.fp32_seed_b,
            self.bf16_seed,
            self.checkpoint_template,
            self.hidden_template,
            self.attention_template,
            *self.mlp_templates,
            self.gradient_template,
            self.frozen,
            self.optimizer_state,
            *self.block_templates,
            checkpoint_destinations[0],
            checkpoint_destinations[1],
        )
        self.checkpoints[:] = checkpoints
        self._pending_checkpoints = checkpoints
        final_hidden_destination = self._final_hidden_outputs[
            self._final_hidden_output_index
        ]
        self._final_hidden_output_index ^= 1
        final_hidden = self.final_hidden_copy(
            checkpoints[self.final_checkpoint_parity],
            final_hidden_destination,
        )
        self.final_hidden_output = final_hidden
        if self.diagnostic_forward_checkpoint:
            return final_hidden.reshape(
                initial_hidden.shape[0],
                shape.sequence_length,
                self.diagnostic_forward_checkpoint_columns,
            )
        return final_hidden.reshape_as(initial_hidden)

    def backward_clip_adamw(
        self,
        initial_hidden: torch.Tensor,
        top_gradient: torch.Tensor,
        scalars: AdamWScalars,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gradients, final_input_gradient = self.backward_raw(
            initial_hidden, top_gradient
        )
        updated = self.clip_adamw(gradients, scalars)
        return updated, final_input_gradient

    def backward_raw(
        self,
        initial_hidden: torch.Tensor,
        top_gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the resident reverse stack and expose only its packed ABI."""

        if self._pending_checkpoints is None:
            raise RuntimeError("resident runtime backward requires a preceding forward")
        shape = self.packed.shape
        gradients, final_input_gradient = self.backward_owner(
            initial_hidden.reshape(shape.sequence_length, shape.hidden_features),
            top_gradient.reshape(shape.sequence_length, shape.hidden_features),
            self.fp32_seed_a,
            self.fp32_seed_b,
            self.bf16_seed,
            self._pending_checkpoints[0],
            self._pending_checkpoints[1],
            self.attention_template,
            *self.mlp_templates,
            self.gradient_template,
            self.frozen,
            self.optimizer_state,
            *self.block_templates,
            self.gradient_output,
            self.final_input_gradient_output,
        )
        self.gradient_output = gradients
        self.final_input_gradient_output = final_input_gradient
        self._pending_checkpoints = None
        # The returned checkpoint handles are materialized XLA results, not
        # merely views of the persistent DPS destination templates.  Keeping
        # them in ``self.checkpoints`` after backward pins the forward graph
        # and its compiler-owned L1 tensors.  A deep segmented stack then has
        # every forward executable resident while reverse executables are
        # admitted, eventually stalling TT-Metal's dispatch queue.  Backward
        # is the final consumer; release these graph handles immediately.
        self.checkpoints.clear()
        return gradients, final_input_gradient

    def clip_adamw(
        self,
        gradients: torch.Tensor,
        scalars: AdamWScalars,
    ) -> torch.Tensor:
        """Consume one raw packed arena and evolve the persistent state."""

        if self.stack_only:
            raise RuntimeError(
                "stack-only resident partitions delegate clipping and AdamW "
                "to their global packed update owner"
            )
        assert self.clip_owner is not None
        assert self.adamw_owner is not None

        if tuple(gradients.shape) != self.packed.gradient_plan.physical_shape:
            raise ValueError("raw gradient arena has the wrong physical shape")
        skip_clip = os.environ.get(
            "TT_FINETUNE_DEBUG_SKIP_CLIP", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not _selected_gradient_clipping(self):
            clipped=gradients
        else:
            clipped = (
                self.gradient_template
                if skip_clip else
                self.clip_owner(
                    gradients,
                    self.clip_scaler,
                    self.clip_norm_template,
                    self.clip_norm_output_template,
                    self.clip_constants,
                    self.clip_coefficient_template,
                    self.clipped_gradient_output,
                )
            )
        if os.environ.get(
            "TT_FINETUNE_DEBUG_OPTIMIZER_BOUNDARIES", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            print("TT_FINETUNE_RESIDENT_PHASE gradient_clip submit", flush=True)
            import torch_xla

            torch_xla.sync(wait=True)
            print("TT_FINETUNE_RESIDENT_PHASE gradient_clip completed", flush=True)
        adamw_gradient = (
            self.gradient_template
            if os.environ.get(
                "TT_FINETUNE_DEBUG_ADAMW_ZERO_GRADIENT", "0"
            ).strip().lower() in {"1", "true", "yes", "on"}
            else clipped
        )
        output = self._optimizer_outputs[self._optimizer_output_index]
        self._optimizer_output_index ^= 1
        self.optimizer_output = output
        state_input = (
            self._optimizer_outputs[1]
            if os.environ.get(
                "TT_FINETUNE_DEBUG_ADAMW_SEEDED_STATE", "0"
            ).strip().lower() in {"1", "true", "yes", "on"}
            else self.optimizer_state
        )
        if self._debug_split_adamw:
            assert self._adamw_phase_owners is not None
            assert self._denominator_raw_output is not None
            assert self._denominator_output is not None
            import torch_xla

            moments = self._adamw_phase_owners["moments"](
                state_input,
                adamw_gradient,
                scalars.decay_factor,
                self.moments_template,
            )
            torch_xla.sync(wait=True)
            print("TT_FINETUNE_RESIDENT_PHASE adamw_moments completed", flush=True)
            denominator_raw = self._adamw_phase_owners["denominator"](
                moments,
                scalars.denominator_scale,
                scalars.scaled_epsilon,
                self._denominator_raw_output,
            )
            torch_xla.sync(wait=True)
            print(
                "TT_FINETUNE_RESIDENT_PHASE adamw_denominator completed",
                flush=True,
            )
            denominator = self._adamw_phase_owners["epsilon"](
                denominator_raw,
                scalars.scaled_epsilon,
                scalars.denominator_scale,
                self._denominator_output,
            )
            torch_xla.sync(wait=True)
            print("TT_FINETUNE_RESIDENT_PHASE adamw_epsilon completed", flush=True)
            updated = self._adamw_phase_owners["parameter"](
                moments,
                denominator,
                scalars.decay_factor,
                output,
            )
            torch_xla.sync(wait=True)
            print("TT_FINETUNE_RESIDENT_PHASE adamw_parameter completed", flush=True)
        else:
            updated = self.adamw_owner(
                state_input,
                adamw_gradient,
                scalars.decay_factor,
                scalars.denominator_scale,
                scalars.scaled_epsilon,
                self.moments_template,
                self.denominator_template,
                output,
            )
        if os.environ.get(
            "TT_FINETUNE_DEBUG_OPTIMIZER_BOUNDARIES", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            print("TT_FINETUNE_RESIDENT_PHASE adamw submit", flush=True)
        if getattr(self,'_gradient_clipping_enabled',True):self.clipped_gradient_output = clipped
        self.optimizer_state = updated
        return updated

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
        """Run a real causal-LM step without exposing a synthetic dHidden.

        The public method is intentionally narrow while resident runtime remains
        experimental: batch one, the qualified fixed sequence length, and a
        frozen causal-LM edge contract.  Unsupported shapes fail before any
        device program is submitted and callers retain their safe trainer.
        """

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
        if self.native_bounded_causal_lm_edge:
            if self._native_causal_lm_workspace is None:
                self._native_causal_lm_workspace = (
                    edges.allocate_native_workspace(shape.sequence_length)
                )
            loss_edge = lambda final_hidden: (
                edges.native_bounded_loss_and_top_gradient(
                    final_hidden,
                    labels,
                    self._native_causal_lm_workspace,
                )
            )
        else:
            loss_edge = lambda final_hidden: edges.loss_and_top_gradient(
                final_hidden, labels
            )
        return self.step(
            initial_hidden,
            loss_edge,
            scalars,
        )


__all__ = [
    "AdamWScalars",
    "PackedUpdateEngine",
    "ResidentStackEngine",
    "ResidentStepResult",
]
