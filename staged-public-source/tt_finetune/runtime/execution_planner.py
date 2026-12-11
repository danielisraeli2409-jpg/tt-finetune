"""Architecture-driven Blackhole planning for dense decoder-only causal LMs.

architecture deliberately leaves the frozen native planner unchanged.  This
planner consumes a canonical semantic descriptor, derives all size-dependent
geometry, and selects only implementations whose structural capability and
qualification constraints match.
"""

from __future__ import annotations
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, public_physical_memory_report)

from dataclasses import dataclass, replace
import math
import os
import hashlib
import json
from typing import Any

from tt_finetune.architecture import (
    ArchitectureCapabilityReport,
    CanonicalArchitectureDescriptor,
    architecture_capabilities,
)


TILE_SIZE = 32
SEQUENCE_BLOCK = 128


def _hidden_checkpoint_baseline_bytes(descriptor, geometry, batch_size):
    sequence = (geometry.physical_sequence_length if geometry.extends_tile_envelope
                else geometry.logical_sequence_length)
    dtype_bytes = 2 if descriptor.dtype in {"bfloat16", "float16"} else 4
    return batch_size * sequence * descriptor.hidden_size * dtype_bytes * 6


@dataclass(frozen=True)
class HardwareCapabilities:
    architecture: str = "blackhole"
    worker_cores: int = 110
    l1_bytes_per_core: int = 1_500_000
    l1_usable_fraction: float = 0.75
    dram_bytes: int = 24 * 1024**3
    native_sdpa_backward: bool = True

    @property
    def usable_l1_bytes_per_core(self) -> int:
        return int(self.l1_bytes_per_core * self.l1_usable_fraction)

    def validate(self) -> None:
        if self.architecture != "blackhole":
            raise ValueError("architecture currently targets Blackhole")
        if self.worker_cores <= 0 or self.l1_bytes_per_core <= 0:
            raise ValueError("worker-core and L1 capacities must be positive")
        if not 0.0 < self.l1_usable_fraction < 1.0:
            raise ValueError("L1 usable fraction must be in (0, 1)")
        if self.dram_bytes <= 0:
            raise ValueError("DRAM capacity must be positive")


@dataclass(frozen=True)
class PrimitiveSelection:
    primitive: str
    implementation: str
    qualification: str
    fallback: str | None
    reason: str


@dataclass(frozen=True)
class LoRATargetGeometry:
    role: str
    input_features: int
    output_features: int
    instances: int

    def parameter_count(self, rank: int) -> int:
        return self.instances * rank * (self.input_features + self.output_features)


@dataclass(frozen=True)
class ProjectionGeometry:
    role: str
    input_features: int
    output_features: int
    instances: int


@dataclass(frozen=True)
class TypedTrainableGeometry:
    name: str
    shape: tuple[int,...]
    dtype: str
    semantic_role: str

    def __post_init__(self):
        if (not isinstance(self.name,str)or not self.name or type(self.shape)is not tuple
                or self.semantic_role not in ('ia3_scale','module_parameter')
                or len(self.shape)not in(1,2) or any(type(n)is not int or n<1 for n in self.shape)
                or self.dtype not in('torch.bfloat16','torch.float32')):
            raise ValueError('Typed geometry requires actual BF16/FP32 module roots or IA3 scales')
        if self.semantic_role=='ia3_scale'and(len(self.shape)!=2 or min(self.shape)!=1 or self.dtype!='torch.float32'):
            raise ValueError('Typed IA3 geometry requires its actual FP32 matrix scale, name and orientation')

    @property
    def parameter_count(self):return math.prod(self.shape)

    @property
    def itemsize(self):return 4 if self.dtype=='torch.float32' else 2


@dataclass(frozen=True)
class ExecutionMemoryPlan:
    """Planner-visible residency and arena policy for one execution plan."""

    tile_alignment: int
    l1_bytes_per_core: int
    usable_l1_bytes_per_core: int
    aggregate_usable_l1_bytes: int
    frozen_parameter_placement: str
    trainable_state_placement: str
    activation_placement: str
    attention_scratch_placement: str
    optimizer_state_placement: str
    arena_policy: str
    double_buffered: bool

    def to_dict(self) -> dict[str, Any]:
        return vars(self)


@dataclass(frozen=True)
class ExecutionPlan:
    architecture: CanonicalArchitectureDescriptor
    capabilities: ArchitectureCapabilityReport
    rank: int | None
    rank_tiles: int | None
    physical_rank: int | None
    rank_tail: int | None
    batch_size: int
    sequence_length: int
    sequence_blocks: int
    sequence_tail: int
    logical_tokens: int
    physical_tokens: int
    lora_targets: tuple[LoRATargetGeometry, ...]
    lora_parameter_count: int
    estimated_base_parameter_count: int
    estimated_device_bytes: int
    moe_expert_weight_bytes: int
    moe_routed_scratch_bytes: int
    moe_router_weight_bytes: int
    moe_shared_expert_weight_bytes: int
    moe_selected_activation_bytes: int
    moe_routing_workspace_bytes: int
    moe_expert_lora_state_bytes: int
    moe_execution_schedule: str | None
    moe_capacity_per_expert: int | None
    moe_packed_assignment_slots: int | None
    moe_weight_replication_avoided_bytes: int
    moe_sparse_compute_ratio: float | None
    memory_admitted: bool
    memory_plan: ExecutionMemoryPlan
    attention_materializes_full_sxs_dram: bool
    checkpoint_strategy: str
    loss_strategy: str
    selections: tuple[PrimitiveSelection, ...]
    selected_stack_backend: str
    safe_fallback: bool
    admission_reason: str
    device_schedule: dict[str, Any] | None = None
    adapter_kind: str = 'lora'
    typed_trainables: tuple[TypedTrainableGeometry,...] = ()
    projection_targets: tuple[ProjectionGeometry,...] = ()
    sequence_padding_multiple: int = 1

    @property
    def sequence_geometry(self):
        from .physical_geometry import SequenceGeometry

        return SequenceGeometry(self.sequence_length, self.sequence_padding_multiple)

    @property
    def hidden_checkpoint_baseline_bytes(self):
        """The checkpoint term included in the original execution estimate."""
        return _hidden_checkpoint_baseline_bytes(self.architecture, self.sequence_geometry, self.batch_size)

    def bind_device_schedule(self, program, phase_partitions, **resources):
        """Refine this same plan after lowering, without changing its kernels."""
        schedule = plan_device_schedule(program, phase_partitions, **resources)
        geometry = schedule["geometry"]
        sequence = self.sequence_length
        if self.sequence_padding_multiple != 1:
            sequence = self.sequence_geometry.physical_sequence_length
        if (geometry["R"], geometry["B"], geometry["actual_S"]) != (
            self.rank, self.batch_size, sequence
        ):
            raise ValueError("lowered execution schedule differs from the model geometry")
        return replace(self, device_schedule=schedule)

    def selection(self, primitive: str) -> PrimitiveSelection:
        matches = [item for item in self.selections if item.primitive == primitive]
        if len(matches) != 1:
            raise KeyError(f"plan has no unique selection for {primitive}")
        return matches[0]

    def require_admitted(self) -> None:
        self.capabilities.require_supported()
        if not self.memory_admitted:
            raise ValueError(self.admission_reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture.to_dict(),
            "capabilities": self.capabilities.to_dict(),
            "rank": self.rank,
            "rank_tiles": self.rank_tiles,
            "physical_rank": self.physical_rank,
            "rank_tail": self.rank_tail,
            "batch_size": self.batch_size,
            "sequence_length": self.sequence_length,
            "sequence_blocks": self.sequence_blocks,
            "sequence_tail": self.sequence_tail,
            "logical_tokens": self.logical_tokens,
            "physical_tokens": self.physical_tokens,
            "lora_targets": [vars(item) for item in self.lora_targets],
            "lora_parameter_count": self.lora_parameter_count,
            "estimated_base_parameter_count": self.estimated_base_parameter_count,
            "estimated_device_bytes": self.estimated_device_bytes,
            "moe_expert_weight_bytes": self.moe_expert_weight_bytes,
            "moe_routed_scratch_bytes": self.moe_routed_scratch_bytes,
            "moe_router_weight_bytes": self.moe_router_weight_bytes,
            "moe_shared_expert_weight_bytes": (
                self.moe_shared_expert_weight_bytes
            ),
            "moe_selected_activation_bytes": (
                self.moe_selected_activation_bytes
            ),
            "moe_routing_workspace_bytes": self.moe_routing_workspace_bytes,
            "moe_expert_lora_state_bytes": self.moe_expert_lora_state_bytes,
            "moe_execution_schedule": self.moe_execution_schedule,
            "moe_capacity_per_expert": self.moe_capacity_per_expert,
            "moe_packed_assignment_slots": self.moe_packed_assignment_slots,
            "moe_weight_replication_avoided_bytes": (
                self.moe_weight_replication_avoided_bytes
            ),
            "moe_sparse_compute_ratio": self.moe_sparse_compute_ratio,
            "memory_admitted": self.memory_admitted,
            **(dict(memory_admission_policy=public_physical_memory_report()) if public_physical_memory_report() is not None else {}),
            "memory_plan": self.memory_plan.to_dict(),
            "attention_materializes_full_sxs_dram": (
                self.attention_materializes_full_sxs_dram
            ),
            "checkpoint_strategy": self.checkpoint_strategy,
            "loss_strategy": self.loss_strategy,
            "selections": [vars(item) for item in self.selections],
            "selected_stack_backend": self.selected_stack_backend,
            "safe_fallback": self.safe_fallback,
            "admission_reason": self.admission_reason,
            **(dict(adapter_kind=self.adapter_kind,
                typed_trainables=[vars(item)for item in self.typed_trainables],
                projection_targets=[vars(item)for item in self.projection_targets])if self.adapter_kind!='lora'else{}),
            **({"device_schedule": self.device_schedule} if self.device_schedule is not None else {}),
            **({"sequence_padding_multiple": self.sequence_padding_multiple}
               if self.sequence_padding_multiple != 1 else {}),
        }



from native_engine.planning import bounded_input_policy

from native_engine.planning import plan_device_schedule


@dataclass(frozen=True)
class ResidentQualification:
    """One frozen full-stack contract, keyed only by semantics and geometry.

    Bundle paths are execution artifacts, not model-family routing.  A renamed
    or independently published checkpoint with the same canonical fingerprint
    and R/B/S geometry resolves to this same qualification.
    """

    semantic_fingerprint: str
    rank: int
    batch_size: int
    sequence_length: int
    target_signature: tuple[tuple[str, int], ...]
    contract: str
    source_bundle: str
    descriptor_bundle: str
    physical_sequence_length: int | None = None


# These are structural fingerprints of the frozen resident runtime contracts. Model
# names are intentionally absent. A renamed checkpoint with identical semantic
# architecture receives the same decision.
_RESIDENT_QUALIFICATIONS = (
    ResidentQualification(
        "738434b016f9144dce8cc44c", 7, 1, 128,
        tuple((role, 30) for role in ("q", "k", "v", "o", "gate", "up", "down")),
        "smol_geometry_r7_evolving_candidate",
        "generated/smollm2_resident_layer_backward_sequence_v8",
        "generated/adamw_descriptors_smollm2_30layer_exact_v1",
    ),
    ResidentQualification(
        "738434b016f9144dce8cc44c", 8, 1, 128,
        tuple((role, 30) for role in ("q", "k", "v", "o", "gate", "up", "down")),
        "smol_geometry_20_step_exact",
        "generated/smollm2_resident_layer_backward_sequence_v8",
        "generated/adamw_descriptors_smollm2_30layer_exact_v1",
    ),
    ResidentQualification(
        "738434b016f9144dce8cc44c", 32, 1, 128,
        tuple((role, 30) for role in ("q", "k", "v", "o", "gate", "up", "down")),
        "smol_geometry_r32_evolving_candidate",
        "generated/smollm2_resident_layer_backward_sequence_v8",
        "generated/adamw_descriptors_smollm2_30layer_exact_v1",
    ),
    ResidentQualification(
        "491a95b4f0dc7ec66c77a07a", 16, 1, 128,
        tuple((role, 24) for role in ("q", "k", "v", "o", "gate", "up", "down")),
        "qwen_geometry_20_step_exact",
        "generated/qwen_resident_layer_backward_sequence_v12",
        "generated/adamw_descriptors_qwen_24layer_exact_v1",
    ),
    ResidentQualification(
        "491a95b4f0dc7ec66c77a07a", 8, 1, 32,
        tuple((role, 24) for role in ("q", "k", "v", "o", "gate", "up", "down")),
        "qwen_geometry_r8_s32_on_resident_s128_candidate",
        "generated/qwen_resident_layer_backward_sequence_v12",
        "generated/adamw_descriptors_qwen_24layer_exact_v1",
        128,
    ),
    ResidentQualification(
        "e6c7fa8ca7522702e2e6a919", 8, 1, 32,
        tuple((role, 36) for role in ("q", "k", "v", "o", "gate", "up", "down")),
        "qwen25_medium_r8_s32_on_resident_s128_candidate",
        "generated/qwen25_medium_resident_layer_backward_sequence_v1",
        "generated/adamw_descriptors_qwen25_medium_36layer_exact_v1",
        128,
    ),
    ResidentQualification(
        "491a95b4f0dc7ec66c77a07a", 32, 1, 128,
        tuple((role, 24) for role in ("q", "k", "v", "o", "gate", "up", "down")),
        "qwen_geometry_r32_evolving_candidate",
        "generated/qwen_resident_layer_backward_sequence_v12",
        "generated/adamw_descriptors_qwen_24layer_exact_v1",
    ),
)


# Native long-attention is admitted by tensor geometry. These two head layouts
# are the native silicon-qualified contracts; new layouts remain safe until a
# matching evolving qualification is added.
_NATIVE_ATTENTION_GEOMETRIES = frozenset({
    (64, 9, 3),
    (64, 14, 2),
})


def _lora_geometries(
    descriptor: CanonicalArchitectureDescriptor,
) -> tuple[LoRATargetGeometry, ...]:
    if descriptor.layer_geometries:
        grouped = {}
        for index in range(descriptor.layer_count):
            single = replace(descriptor.for_layer(index), layer_count=1,
                             local_attention_layers=())
            for target in _lora_geometries(single):
                key = (target.role, target.input_features, target.output_features)
                grouped[key] = grouped.get(key, 0) + target.instances
        return tuple(LoRATargetGeometry(*key, instances) for key, instances in grouped.items())
    h = descriptor.hidden_size
    q = descriptor.attention_heads * descriptor.head_dimension
    kv = descriptor.kv_heads * descriptor.head_dimension
    i = descriptor.intermediate_size
    layers = descriptor.layer_count
    if descriptor.qkv_projection_layout == "separate":
        attention = (
            LoRATargetGeometry("q", h, q, layers),
            LoRATargetGeometry("k", h, kv, layers),
            LoRATargetGeometry("v", h, kv, layers),
            LoRATargetGeometry("o", q, h, layers),
        )
    elif descriptor.qkv_projection_layout == "q_plus_fused_kv":
        attention = (
            LoRATargetGeometry("q", h, q, layers),
            LoRATargetGeometry("kv", h, 2 * kv, layers),
            LoRATargetGeometry("o", q, h, layers),
        )
    elif descriptor.qkv_projection_layout == "fused_qk_plus_v":
        attention = (
            LoRATargetGeometry("qk", h, q + kv, layers),
            LoRATargetGeometry("v", h, kv, layers),
            LoRATargetGeometry("o", q, h, layers),
        )
    else:
        attention = (
            LoRATargetGeometry("qkv", h, q + 2 * kv, layers),
            LoRATargetGeometry("o", q, h, layers),
        )
    dense_layers = (
        len(descriptor.moe.dense_layer_indices)
        if descriptor.moe is not None else layers
    )
    if descriptor.mlp_kind == "ordinary":
        mlp = (
            LoRATargetGeometry("mlp_up", h, i, dense_layers),
            LoRATargetGeometry("mlp_down", i, h, dense_layers),
        )
    elif descriptor.gate_up_layout == "fused":
        mlp = (
            LoRATargetGeometry("gate_up", h, 2 * i, dense_layers),
            LoRATargetGeometry("down", i, h, dense_layers),
        )
    else:
        mlp = (
            LoRATargetGeometry("gate", h, i, dense_layers),
            LoRATargetGeometry("up", h, i, dense_layers),
            LoRATargetGeometry("down", i, h, dense_layers),
        )
    mlp = tuple(item for item in mlp if item.instances > 0)
    if descriptor.moe is None:
        return attention + mlp
    moe = descriptor.moe
    expert_instances = len(moe.moe_layer_indices) * moe.expert_count
    expert_roles = set(moe.expert_lora_roles)
    if "expert_gate_up" in expert_roles:
        expert = (
            LoRATargetGeometry(
                "expert_gate_up", h, 2 * moe.expert_intermediate_size,
                expert_instances,
            ),
            LoRATargetGeometry(
                "expert_down", moe.expert_intermediate_size, h,
                expert_instances,
            ),
        )
    elif "expert_gate" in expert_roles:
        expert = (
            LoRATargetGeometry(
                "expert_gate", h, moe.expert_intermediate_size,
                expert_instances,
            ),
            LoRATargetGeometry(
                "expert_up", h, moe.expert_intermediate_size,
                expert_instances,
            ),
            LoRATargetGeometry(
                "expert_down", moe.expert_intermediate_size, h,
                expert_instances,
            ),
        )
    else:
        expert = (
            LoRATargetGeometry(
                "expert_up", h, moe.expert_intermediate_size, expert_instances
            ),
            LoRATargetGeometry(
                "expert_down", moe.expert_intermediate_size, h, expert_instances
            ),
        )
    shared_instances = (
        len(moe.moe_layer_indices) * moe.shared_expert_count
    )
    if not shared_instances:
        shared: tuple[LoRATargetGeometry, ...] = ()
    elif moe.shared_expert_mlp_kind == "ordinary":
        shared_i = moe.shared_expert_intermediate_size
        assert shared_i is not None
        shared = (
            LoRATargetGeometry(
                "shared_expert_up", h, shared_i, shared_instances
            ),
            LoRATargetGeometry(
                "shared_expert_down", shared_i, h, shared_instances
            ),
        )
    elif moe.shared_expert_storage_layout == "fused":
        shared_i = moe.shared_expert_intermediate_size
        assert shared_i is not None
        shared = (
            LoRATargetGeometry(
                "shared_expert_gate_up", h, 2 * shared_i,
                shared_instances,
            ),
            LoRATargetGeometry(
                "shared_expert_down", shared_i, h, shared_instances
            ),
        )
    else:
        shared_i = moe.shared_expert_intermediate_size
        assert shared_i is not None
        shared = (
            LoRATargetGeometry(
                "shared_expert_gate", h, shared_i, shared_instances
            ),
            LoRATargetGeometry(
                "shared_expert_up", h, shared_i, shared_instances
            ),
            LoRATargetGeometry(
                "shared_expert_down", shared_i, h, shared_instances
            ),
        )
    return attention + mlp + expert + shared


def _base_parameter_estimate(descriptor: CanonicalArchitectureDescriptor) -> int:
    if descriptor.layer_geometries:
        # Sum real layer widths. Global embeddings/head/final norm occur ONCE,
        # not once per geometry group. No maximum executes in place of a layer.
        h, e = descriptor.hidden_size, descriptor.embedding_dimension
        globals_count = (descriptor.vocabulary_size * e * (1 if descriptor.tied_embeddings else 2)
                         + (2 * h * e if e != h else 0)
                         + (h if descriptor.final_norm else 0))
        return globals_count + sum(
            _base_parameter_estimate(replace(descriptor.for_layer(index), layer_count=1,
                                            local_attention_layers=())) - globals_count
            for index in range(descriptor.layer_count)
        )
    h = descriptor.hidden_size
    q = descriptor.attention_heads * descriptor.head_dimension
    kv = descriptor.kv_heads * descriptor.head_dimension
    i = descriptor.intermediate_size
    if descriptor.qkv_projection_layout == "separate":
        attention_weights = h * (q + 2 * kv) + q * h
    else:
        attention_weights = h * (q + 2 * kv) + q * h
    dense_mlp_weights = (
        2 * h * i
        if descriptor.mlp_kind == "ordinary"
        else 3 * h * i
    )
    if descriptor.moe is None:
        dense_layers = descriptor.layer_count
        moe_layers = 0
        expert_weights = 0
        shared_weights = 0
        router_weights = 0
        shared_gate_weights = 0
    else:
        dense_layers = len(descriptor.moe.dense_layer_indices)
        moe_layers = len(descriptor.moe.moe_layer_indices)
        expert_i = descriptor.moe.expert_intermediate_size
        per_expert = (
            2 * h * expert_i
            if descriptor.moe.expert_mlp_kind == "ordinary"
            else 3 * h * expert_i
        )
        expert_weights = descriptor.moe.expert_count * per_expert
        shared_i = descriptor.moe.shared_expert_intermediate_size or 0
        shared_per_expert = (
            2 * h * shared_i
            if descriptor.moe.shared_expert_mlp_kind == "ordinary"
            else 3 * h * shared_i
        )
        shared_weights = (
            descriptor.moe.shared_expert_count * shared_per_expert
        )
        router_weights = h * descriptor.moe.expert_count
        shared_gate_weights = (
            h if descriptor.moe.shared_expert_gate else 0
        )
    norms = 2 * h
    if descriptor.attention_qk_norm is not None:
        norms += 2 * descriptor.head_dimension
    biases = (
        (q if descriptor.biases.query else 0)
        + (kv if descriptor.biases.key else 0)
        + (kv if descriptor.biases.value else 0)
        + (h if descriptor.biases.output else 0)
        + (i if descriptor.biases.mlp_input else 0)
        + (h if descriptor.biases.mlp_output else 0)
    )
    embedding_dimension = descriptor.embedding_dimension
    embedding = descriptor.vocabulary_size * embedding_dimension
    head = 0 if descriptor.tied_embeddings else embedding
    embedding_projections = (
        2 * h * embedding_dimension
        if embedding_dimension != h else 0
    )
    return (
        descriptor.layer_count * (attention_weights + norms + biases)
        + dense_layers * dense_mlp_weights
        + moe_layers * (
            expert_weights + shared_weights + router_weights
            + shared_gate_weights
        )
        + embedding + head + embedding_projections
        + (h if descriptor.final_norm else 0)
    )


def _resident_qualification(
    descriptor: CanonicalArchitectureDescriptor,
    rank: int,
    batch_size: int,
    sequence_length: int,
    lora_targets: tuple[LoRATargetGeometry, ...],
) -> ResidentQualification | None:
    if rank is None:
        return None
    target_signature = tuple(sorted(
        (item.role, item.instances) for item in lora_targets
    ))
    qualifications = _RESIDENT_QUALIFICATIONS
    if (os.environ.get("TT_FINETUNE_DIAGNOSTIC_RESIDENT_RANK_REUSE") == "1"
            and 0 < rank <= TILE_SIZE):
        # Qualification-only: reuse an existing physical one-rank-tile ABI.
        # Sequence, architecture, batch and targets still match below. This
        # must never silently broaden normal public numerical admission.
        qualifications = qualifications + tuple(
            replace(item, rank=rank, contract="diagnostic_rank_reuse_unqualified")
            for item in qualifications
            if 0 < item.rank <= TILE_SIZE and item.rank != rank
        )
    geometry_matches = (
        item for item in qualifications
        if item.semantic_fingerprint == descriptor.semantic_fingerprint
        and item.rank == rank
        and item.batch_size == batch_size
        and item.sequence_length == sequence_length
    )
    requested = dict(target_signature)
    for item in geometry_matches:
        physical = dict(item.target_signature)
        # The qualified resident program has a fixed slot for all seven
        # canonical projections.  A semantic subset is executable by packing
        # all-zero A/B factors into inactive slots; those slots produce no
        # output or gradient and never enter logical checkpoints/exports.
        # Instance counts must still match exactly so partial-layer targeting
        # cannot be mistaken for this safe fixed-ABI representation.
        if requested and all(
            role in physical and physical[role] == instances
            for role, instances in requested.items()
        ):
            if tuple(sorted(item.target_signature)) == target_signature:
                return item
            return ResidentQualification(
                semantic_fingerprint=item.semantic_fingerprint,
                rank=item.rank,
                batch_size=item.batch_size,
                sequence_length=item.sequence_length,
                target_signature=target_signature,
                contract=f"{item.contract}_zero_inactive_targets",
                source_bundle=item.source_bundle,
                descriptor_bundle=item.descriptor_bundle,
                physical_sequence_length=item.physical_sequence_length,
            )
    return None


def resident_qualification_for_plan(
    plan: ExecutionPlan,
) -> ResidentQualification | None:
    """Resolve the frozen resident bundle for an already-derived plan."""

    qualification = _resident_qualification(
        plan.architecture,
        plan.rank,
        plan.batch_size,
        plan.sequence_length,
        plan.lora_targets,
    )
    if qualification is not None and plan.sequence_padding_multiple != 1 and (
            qualification.physical_sequence_length or qualification.sequence_length
            ) != plan.sequence_geometry.physical_sequence_length:
        return None
    return qualification


def plan_execution(
    descriptor: CanonicalArchitectureDescriptor,
    *,
    rank: int | None,
    batch_size: int,
    sequence_length: int,
    lora_targets: tuple[LoRATargetGeometry, ...] | None = None,
    hardware: HardwareCapabilities | None = None,
    framework_attention_reason: str | None = None,
    adapter_kind: str = 'lora',
    typed_trainables: tuple[TypedTrainableGeometry,...] = (),
    projection_targets: tuple[ProjectionGeometry,...] = (),
    sequence_padding_multiple: int = 1,
) -> ExecutionPlan:
    """Plan a model from semantic capabilities and geometry only."""

    descriptor.validate()
    hardware = hardware or HardwareCapabilities()
    hardware.validate()
    if framework_attention_reason is not None and (
        not isinstance(framework_attention_reason, str) or not framework_attention_reason.strip()
    ):
        raise ValueError("framework attention requires an explicit observed interface reason")
    framework_attention = framework_attention_reason is not None and sequence_length > SEQUENCE_BLOCK
    if adapter_kind not in('lora','ia3','modules'):
        raise ValueError('Adapter geometry must identify its actual represented semantic')
    if adapter_kind=='lora'and(type(rank)is not int or rank<=0 or typed_trainables or projection_targets):
        raise ValueError('LoRA planning requires positive actual rank and canonical LoRA target geometry')
    if adapter_kind in('ia3','modules')and(rank is not None or lora_targets or descriptor.moe is not None
            or not typed_trainables or any(type(item)is not TypedTrainableGeometry for item in typed_trainables)
            or len({item.name for item in typed_trainables})!=len(typed_trainables)
            or (adapter_kind=='ia3'and not any(item.semantic_role=='ia3_scale'for item in typed_trainables))
            or (adapter_kind=='modules'and any(item.semantic_role!='module_parameter'for item in typed_trainables))
            or not projection_targets or any(type(item)is not ProjectionGeometry for item in projection_targets)
            or any(not isinstance(item.role,str)or not item.role or any(type(n)is not int or n<1
                for n in(item.input_features,item.output_features,item.instances))for item in projection_targets)):
        raise ValueError('Non-LoRA planning requires actual typed roots/projections and no LoRA rank')
    if type(batch_size)is not int or type(sequence_length)is not int or batch_size <= 0 or sequence_length <= 0:
        raise ValueError("rank, batch size and sequence length must be positive")
    capabilities = architecture_capabilities(
        descriptor, sequence_length=sequence_length
    )

    from .physical_geometry import RankGeometry, SequenceGeometry
    sequence_geometry = SequenceGeometry(sequence_length, sequence_padding_multiple)
    physical_sequence = sequence_geometry.physical_sequence_length
    extra_collation = sequence_geometry.extends_tile_envelope
    rank_geometry = RankGeometry(rank)if adapter_kind=='lora'else None
    rank_tiles = rank_geometry.rank_tiles if rank_geometry else None
    physical_rank = rank_geometry.physical_rank if rank_geometry else None
    rank_tail = rank_geometry.rank_tail if rank_geometry else None
    sequence_blocks = math.ceil(sequence_length / SEQUENCE_BLOCK)
    sequence_tail = sequence_length - (sequence_blocks - 1) * SEQUENCE_BLOCK
    logical_tokens = batch_size * sequence_length
    physical_tokens = sequence_geometry.planned_projection_rows(batch_size)
    targets = (lora_targets or _lora_geometries(descriptor))if adapter_kind=='lora'else()
    if adapter_kind=='lora'and not targets:
        raise ValueError("at least one canonical LoRA target is required")
    if any(
        item.input_features <= 0
        or item.output_features <= 0
        or item.instances <= 0
        for item in targets
    ):
        raise ValueError("LoRA target geometry must be positive")
    lora_parameters = sum(item.parameter_count(rank) for item in targets)
    typed_state_bytes=sum(item.parameter_count*item.itemsize*4 for item in typed_trainables)
    base_parameters = _base_parameter_estimate(descriptor)
    dtype_bytes = 2 if descriptor.dtype in {"bfloat16", "float16"} else 4
    # Frozen base weights + LoRA parameter/gradient + FP32 Adam moments + a
    # conservative six hidden-state checkpoint epochs.
    estimated_device_bytes = (
        base_parameters * dtype_bytes
        + lora_parameters * (2 + 2 + 4 + 4)
        + typed_state_bytes
        + _hidden_checkpoint_baseline_bytes(descriptor, sequence_geometry, batch_size)
    )
    if descriptor.moe is None:
        moe_expert_weight_bytes = 0
        moe_routed_scratch_bytes = 0
        moe_router_weight_bytes = 0
        moe_shared_expert_weight_bytes = 0
        moe_selected_activation_bytes = 0
        moe_routing_workspace_bytes = 0
        moe_expert_lora_state_bytes = 0
        moe_execution_schedule = None
        moe_capacity_per_expert = None
        moe_packed_assignment_slots = None
        moe_weight_replication_avoided_bytes = 0
        moe_sparse_compute_ratio = None
    else:
        moe = descriptor.moe
        moe_capacity_per_expert = None
        moe_packed_assignment_slots = None
        moe_weight_replication_avoided_bytes = 0
        expert_i = moe.expert_intermediate_size
        per_expert_factor = 2 if moe.expert_mlp_kind == "ordinary" else 3
        expert_parameters = (
            moe.expert_count * per_expert_factor
            * descriptor.hidden_size * expert_i
        )
        moe_layers = len(moe.moe_layer_indices)
        moe_expert_weight_bytes = (
            moe_layers * expert_parameters * dtype_bytes
        )
        shared_i = moe.shared_expert_intermediate_size or 0
        shared_factor = (
            2 if moe.shared_expert_mlp_kind == "ordinary" else 3
        )
        moe_shared_expert_weight_bytes = (
            moe_layers * moe.shared_expert_count * shared_factor
            * descriptor.hidden_size * shared_i * dtype_bytes
        )
        moe_router_weight_bytes = (
            moe_layers * descriptor.hidden_size
            * (moe.expert_count + (1 if moe.shared_expert_gate else 0))
            * dtype_bytes
        )
        assignments = logical_tokens * moe.top_k
        per_assignment_weights = (
            per_expert_factor * descriptor.hidden_size * expert_i
        )
        selected_intermediate_width = (
            expert_i if moe.expert_mlp_kind == "ordinary" else 2 * expert_i
        )
        capacity_bucketed = (
            moe.expert_capacity_factor is not None
            and moe.overflow_policy in {"drop", "residual"}
        )
        dynamic_no_capacity = (
            not capacity_bucketed
            and moe.expert_capacity_factor is None
            and descriptor.dtype == "bfloat16"
            and logical_tokens % TILE_SIZE == 0
            and descriptor.hidden_size % TILE_SIZE == 0
            and expert_i % TILE_SIZE == 0
            and moe.expert_count <= 32
            and moe.top_k <= 8
        )
        maximum_blocks_per_expert = math.ceil(logical_tokens / TILE_SIZE)
        initially_occupied_experts = min(assignments, moe.expert_count)
        maximum_assignment_blocks = min(
            moe.expert_count * maximum_blocks_per_expert,
            initially_occupied_experts
            + (assignments - initially_occupied_experts) // TILE_SIZE,
        )
        maximum_projection_factor = (
            2
            if moe.expert_mlp_kind == "swiglu"
            and moe.expert_storage_layout == "fused"
            else 1
        )
        maximum_block_weight_view_bytes = (
            maximum_assignment_blocks
            * maximum_projection_factor
            * descriptor.hidden_size
            * expert_i
            * dtype_bytes
        )
        block_batched_no_capacity = (
            dynamic_no_capacity
            and maximum_block_weight_view_bytes <= 256 * 1024 * 1024
        )
        if capacity_bucketed:
            capacity = int(math.ceil(
                moe.expert_capacity_factor
                * assignments / moe.expert_count
            ))
            if moe.expert_min_capacity is not None:
                capacity = max(capacity, moe.expert_min_capacity)
            capacity = max(1, capacity)
            packed_slots = moe.expert_count * capacity
            # The current graph candidate represents dispatch as a compact
            # boolean [expert, slot, assignment] tensor. Expert matrices stay
            # [expert, out, in] and are consumed once by strided batched GEMM.
            moe_routed_scratch_bytes = (
                packed_slots * assignments
                + assignments * descriptor.hidden_size * dtype_bytes
            )
            moe_selected_activation_bytes = (
                packed_slots
                * (2 * descriptor.hidden_size + selected_intermediate_width)
                * dtype_bytes
            )
            # One-hot prefix positions use bool + int32 [assignment, expert].
            moe_routing_workspace_bytes = assignments * moe.expert_count * 5
            moe_execution_schedule = "expert_capacity_bucketed"
            moe_capacity_per_expert = capacity
            moe_packed_assignment_slots = packed_slots
            moe_weight_replication_avoided_bytes = (
                assignments * per_assignment_weights * dtype_bytes
            )
        elif block_batched_no_capacity:
            # Homogeneous selected-expert blocks are distributed as ordinary
            # full-tile BMM work.  The current lowering materializes one
            # frozen-weight view per bounded block, so admission includes that
            # representation rather than claiming the native reader already
            # avoids it.
            packed_slots = maximum_assignment_blocks * TILE_SIZE
            dispatch_elements = assignments * packed_slots
            block_weight_view_bytes = (
                maximum_assignment_blocks
                * per_assignment_weights
                * dtype_bytes
            )
            moe_routed_scratch_bytes = (
                dispatch_elements * 5
                + assignments * descriptor.hidden_size * dtype_bytes
                + block_weight_view_bytes
            )
            moe_selected_activation_bytes = (
                packed_slots
                * (2 * descriptor.hidden_size + selected_intermediate_width)
                * dtype_bytes
            )
            moe_routing_workspace_bytes = (
                packed_slots * 4 + assignments * (8 + 8)
            )
            moe_execution_schedule = "dynamic_selected_block_batched"
            moe_packed_assignment_slots = packed_slots
            moe_weight_replication_avoided_bytes = max(
                0,
                (
                    assignments - maximum_assignment_blocks
                ) * per_assignment_weights * dtype_bytes,
            )
        elif dynamic_no_capacity:
            # Each expert owns one deterministic slot per token. This is an
            # exact no-drop bound because top-k cannot select the same expert
            # twice for a token. Only occupied 32-row blocks enter sparse
            # matmul; the physical slot tensor is bounded and no expert weight
            # is gathered per routed assignment.
            packed_slots = logical_tokens * moe.expert_count
            dispatch_elements = assignments * packed_slots
            moe_routed_scratch_bytes = (
                dispatch_elements * dtype_bytes
                + assignments * descriptor.hidden_size * dtype_bytes
            )
            moe_selected_activation_bytes = (
                packed_slots
                * (2 * descriptor.hidden_size + selected_intermediate_width)
                * dtype_bytes
            )
            # Boolean assignment map plus compact inverse/position metadata.
            moe_routing_workspace_bytes = (
                dispatch_elements
                + packed_slots * 4
                + assignments * (8 + 8)
            )
            moe_execution_schedule = "dynamic_native_expert_bucketed"
            moe_packed_assignment_slots = packed_slots
            moe_weight_replication_avoided_bytes = (
                assignments * per_assignment_weights * dtype_bytes
            )
        else:
            # Unsupported dynamic geometries retain the exact selected-
            # assignment fallback. Never truncate them to make a plan fit.
            moe_routed_scratch_bytes = (
                assignments * per_assignment_weights * dtype_bytes
            )
            moe_selected_activation_bytes = (
                assignments
                * (2 * descriptor.hidden_size + selected_intermediate_width)
                * dtype_bytes
            )
            moe_routing_workspace_bytes = 0
            moe_execution_schedule = "assignment_weight_gather"
        moe_routing_workspace_bytes += logical_tokens * (
            moe.expert_count * 4
            + moe.top_k * (4 + 8 + 1)
            + (moe.expert_group_count or 0) * 4
        )
        moe_expert_lora_parameters = sum(
            item.parameter_count(rank)
            for item in targets
            if item.role.startswith(("expert_", "shared_expert_"))
        )
        moe_expert_lora_state_bytes = moe_expert_lora_parameters * 12
        moe_sparse_compute_ratio = moe.top_k / moe.expert_count
        estimated_device_bytes += (
            moe_routed_scratch_bytes
            + moe_selected_activation_bytes
            + moe_routing_workspace_bytes
        )
    if framework_attention:
        # The original framework reference can retain dense score/probability/
        # gradient tensors. Never describe this route as the bounded native
        # schedule or grant it that schedule's memory estimate.
        estimated_device_bytes += 25 * batch_size * sequence_length**2 * sum(
            descriptor.geometry_for_layer(i).attention_heads for i in range(descriptor.layer_count)
        )  # six conservative FP32 matrices plus Boolean mask per layer
    memory_admitted = not estimated_memory_rejected(estimated_device_bytes,hardware.dram_bytes)

    resident = _resident_qualification(
        descriptor, rank, batch_size, sequence_length, targets
    )
    if extra_collation and resident is not None and (
            resident.physical_sequence_length or resident.sequence_length) != physical_sequence:
        resident = None
    if framework_attention and resident is not None:
        raise ValueError("observed framework interface cannot overwrite a sealed resident contract")
    if resident is not None:
        memory_plan = ExecutionMemoryPlan(
            tile_alignment=TILE_SIZE,
            l1_bytes_per_core=hardware.l1_bytes_per_core,
            usable_l1_bytes_per_core=hardware.usable_l1_bytes_per_core,
            aggregate_usable_l1_bytes=(
                hardware.worker_cores * hardware.usable_l1_bytes_per_core
            ),
            frozen_parameter_placement="packed_dram_streamed_to_owned_cores",
            trainable_state_placement="packed_dram_with_resident_l1_working_sets",
            activation_placement="two_parity_checkpoint_arenas_with_l1_handoffs",
            attention_scratch_placement="per_group_l1_noc_resident",
            optimizer_state_placement="packed_dram_streamed_by_descriptor",
            arena_policy="frozen_resident_stack_abi",
            double_buffered=True,
        )
    elif sequence_length > SEQUENCE_BLOCK and not framework_attention:
        memory_plan = ExecutionMemoryPlan(
            tile_alignment=TILE_SIZE,
            l1_bytes_per_core=hardware.l1_bytes_per_core,
            usable_l1_bytes_per_core=hardware.usable_l1_bytes_per_core,
            aggregate_usable_l1_bytes=(
                hardware.worker_cores * hardware.usable_l1_bytes_per_core
            ),
            frozen_parameter_placement="dram_layer_streamed",
            trainable_state_placement=("packed_dram_with_l1_rank_blocks"if adapter_kind=='lora'else"source_typed_matrix_dram"),
            activation_placement="layerwise_recompute_and_bounded_checkpoints",
            attention_scratch_placement="query_block_l1_no_full_sxs_dram",
            optimizer_state_placement="packed_dram_prefetched_per_pack",
            arena_policy="sequence_blocked_streamed",
            double_buffered=True,
        )
    else:
        memory_plan = ExecutionMemoryPlan(
            tile_alignment=TILE_SIZE,
            l1_bytes_per_core=hardware.l1_bytes_per_core,
            usable_l1_bytes_per_core=hardware.usable_l1_bytes_per_core,
            aggregate_usable_l1_bytes=(
                hardware.worker_cores * hardware.usable_l1_bytes_per_core
            ),
            frozen_parameter_placement="framework_managed_dram",
            trainable_state_placement="tile_packed_dram_bounded_packs",
            activation_placement="framework_saved_activations",
            attention_scratch_placement=(
                "framework_full_attention_and_saved_activations"
                if framework_attention else
                "bounded_dense_tiled_scratch_and_routed_expert_dram"
                if descriptor.moe is not None else "bounded_dense_tiled_scratch"
            ),
            optimizer_state_placement="tile_packed_dram_bounded_packs",
            arena_policy="safe_framework_full_attention" if framework_attention else "safe_framework_tiled",
            double_buffered=False,
        )
    selections: list[PrimitiveSelection] = []
    safe_fallback = True
    if resident is not None:
        stack_backend = "resident_exact"
        selections.append(PrimitiveSelection(
            "transformer_stack", stack_backend, resident.contract,
            "safe_torch_xla_autograd",
            ("explicit unqualified logical-rank reuse of a matching physical ABI"
             if resident.contract.startswith("diagnostic_rank_reuse_unqualified")
             else "semantic fingerprint and R/B/S exactly match a frozen resident contract"),
        ))
    else:
        stack_backend = "safe_torch_xla_autograd"
        selections.append(PrimitiveSelection(
            "transformer_stack", stack_backend, "architecture_safe_contract",
            None,
            "no faster full-stack implementation is qualified for this geometry",
        ))

    complete_blocks = sequence_tail == SEQUENCE_BLOCK
    native_head_geometry = all((geometry.head_dimension, geometry.attention_heads, geometry.kv_heads)
        in _NATIVE_ATTENTION_GEOMETRIES for geometry in
        (descriptor.geometry_for_layer(index) for index in range(descriptor.layer_count)))
    local_attention_active = (
        descriptor.attention_window is not None
        and sequence_length > descriptor.attention_window
    )
    if framework_attention:
        attention_impl = "safe_framework_attention"
        full_sxs = True
        attention_qualification = "observed_framework_attention_interface"
        attention_reason = framework_attention_reason
    elif sequence_length <= SEQUENCE_BLOCK:
        attention_impl = (
            "resident_dense_causal" if resident is not None else "safe_dense_causal"
        )
        full_sxs = False
        attention_qualification = (
            resident.contract if resident is not None else "dense_safe_reference"
        )
        attention_reason = "sequence fits one dense qualification block"
    elif (
        hardware.native_sdpa_backward
        and descriptor.dtype == "bfloat16"
        and complete_blocks
        and native_head_geometry
        and not local_attention_active
    ):
        attention_impl = "native_streamed_causal"
        full_sxs = False
        attention_qualification = "native_streamed_head_geometry"
        attention_reason = "head geometry and block schedule are silicon-qualified"
    elif descriptor.qkv_projection_layout == "separate" and not local_attention_active:
        attention_impl = "safe_streamed_causal"
        full_sxs = False
        attention_qualification = "canonical_safe_streamed_reference"
        attention_reason = (
            "streamed semantic is supported but native head geometry or tail is unqualified"
        )
    else:
        attention_impl = "safe_framework_attention"
        full_sxs = sequence_length > SEQUENCE_BLOCK
        attention_qualification = "huggingface_safe_reference"
        attention_reason = (
            "fused/local attention uses its architecture-defined safe implementation"
        )
    selections.append(PrimitiveSelection(
        "attention", attention_impl, attention_qualification,
        "safe_streamed_causal" if attention_impl == "native_streamed_causal" else None,
        attention_reason,
    ))
    selections.extend((
        PrimitiveSelection(
            "normalization",
            "resident_exact" if resident is not None else (
                "safe_explicit_layer_norm"
                if descriptor.norm_kind == "layer_norm"
                else "safe_torch_xla"
            ),
            resident.contract if resident is not None else (
                "explicit_fp32_moments_analytic_backward"
                if descriptor.norm_kind == "layer_norm"
                else "architecture_safe_contract"
            ),
            "safe_explicit_layer_norm" if resident is not None else None,
            (
                "generic Blackhole LayerNorm dX is numerically unstable; "
                "use explicit FP32 moments and analytic backward"
                if descriptor.norm_kind == "layer_norm" and resident is None
                else "selected by canonical norm semantic and qualified geometry"
            ),
        ),
        PrimitiveSelection(
            "mlp",
            "resident_exact" if resident is not None else "safe_torch_xla",
            resident.contract if resident is not None else "architecture_safe_contract",
            "safe_torch_xla" if resident is not None else None,
            "selected by canonical MLP semantic and qualified geometry",
        ),
        PrimitiveSelection(
            adapter_kind,
            "source_typed_module_exact"if adapter_kind=='modules'else
                "device_packed_resident" if resident is not None else "peft_device_exact",
            resident.contract if resident is not None else "canonical_role_map",
            "peft_device_exact" if resident is not None else None,
            ("canonical target roles and parametric rank determine adapter geometry"if adapter_kind=='lora'
             else"actual source-typed trainable roots and frozen projection topology determine geometry; LoRA rank does not apply"),
        ),
        PrimitiveSelection(
            "optimizer", "tile_packed_adamw", "parametric_exact",
            "torch_xla_adamw",
            "optimizer packing is independent of model-family naming",
        ),
    ))
    if descriptor.moe is not None:
        moe = descriptor.moe
        capacity_bucketed = (
            moe_execution_schedule == "expert_capacity_bucketed"
        )
        dynamic_no_capacity = (
            moe_execution_schedule in {
                "dynamic_selected_block_batched",
                "dynamic_native_expert_bucketed",
            }
        )
        sparse_geometry_qualified = (
            descriptor.dtype == "bfloat16"
            and descriptor.hidden_size % TILE_SIZE == 0
            and moe.expert_intermediate_size % TILE_SIZE == 0
            and moe.expert_count <= 32
            and moe.top_k <= 8
        )
        selections.append(PrimitiveSelection(
            "moe",
            (
                "device_sparse_selected_experts"
                if sparse_geometry_qualified else "safe_device_selected_experts"
            ),
            (
                "canonical_sparse_moe_dynamic_no_drop_v1"
                if sparse_geometry_qualified and dynamic_no_capacity else
                "canonical_sparse_moe_capacity_bucketed_v1"
                if sparse_geometry_qualified and capacity_bucketed else
                "canonical_sparse_moe_v1"
                if sparse_geometry_qualified else "architecture_safe_contract"
            ),
            (
                "safe_device_selected_experts"
                if sparse_geometry_qualified else None
            ),
            (
                "router and exact per-expert positions stay on device; one "
                "slot per token bounds every expert without capacity loss; "
                "only occupied 32-row expert blocks execute"
                if sparse_geometry_qualified and dynamic_no_capacity else
                "router, deterministic top-k, capacity packing, expert-batched "
                "matmuls and weighted combine stay on device; expert matrices "
                "are not replicated per assignment"
                if sparse_geometry_qualified and capacity_bucketed else
                "router, deterministic top-k, dispatch and weighted combine stay "
                "on device; only top-k expert assignments are evaluated"
                if sparse_geometry_qualified else
                "sparse semantics are supported but dtype/tile/expert geometry is "
                "outside the silicon-qualified generic schedule"
            ),
        ))
    dense_logits_bytes = logical_tokens * descriptor.vocabulary_size * 4
    loss_strategy = (
        "streamed_vocab_fp32_causal_loss"
        if dense_logits_bytes > 1024**3 else "dense_fp32_causal_loss"
    )
    checkpoint_strategy = (
        "resident_layer_checkpoints"
        if resident is not None
        else "layerwise_recompute_streamed"
        if sequence_length > SEQUENCE_BLOCK and not framework_attention
        else "framework_saved_activations"
    )
    admitted = capabilities.supported and memory_admitted
    if not capabilities.supported:
        reason = "architecture contains unsupported semantic primitives"
    elif not memory_admitted:
        reason = (
            f"estimated device footprint {estimated_device_bytes} exceeds "
            f"Blackhole DRAM budget {hardware.dram_bytes}"
        )
    else:
        reason = ("architecture capabilities admitted; actual allocator determines memory fit"
            if allocator_driven_public_training() else "architecture capabilities and estimated memory are admitted")
    return ExecutionPlan(
        architecture=descriptor,
        capabilities=capabilities,
        rank=rank,
        rank_tiles=rank_tiles,
        physical_rank=physical_rank,
        rank_tail=rank_tail,
        batch_size=batch_size,
        sequence_length=sequence_length,
        sequence_blocks=sequence_blocks,
        sequence_tail=sequence_tail,
        logical_tokens=logical_tokens,
        physical_tokens=physical_tokens,
        lora_targets=targets,
        lora_parameter_count=lora_parameters,
        estimated_base_parameter_count=base_parameters,
        estimated_device_bytes=estimated_device_bytes,
        moe_expert_weight_bytes=moe_expert_weight_bytes,
        moe_routed_scratch_bytes=moe_routed_scratch_bytes,
        moe_router_weight_bytes=moe_router_weight_bytes,
        moe_shared_expert_weight_bytes=moe_shared_expert_weight_bytes,
        moe_selected_activation_bytes=moe_selected_activation_bytes,
        moe_routing_workspace_bytes=moe_routing_workspace_bytes,
        moe_expert_lora_state_bytes=moe_expert_lora_state_bytes,
        moe_execution_schedule=moe_execution_schedule,
        moe_capacity_per_expert=moe_capacity_per_expert,
        moe_packed_assignment_slots=moe_packed_assignment_slots,
        moe_weight_replication_avoided_bytes=(
            moe_weight_replication_avoided_bytes
        ),
        moe_sparse_compute_ratio=moe_sparse_compute_ratio,
        memory_admitted=memory_admitted,
        memory_plan=memory_plan,
        attention_materializes_full_sxs_dram=full_sxs,
        checkpoint_strategy=checkpoint_strategy,
        loss_strategy=loss_strategy,
        selections=tuple(selections),
        selected_stack_backend=stack_backend,
        safe_fallback=safe_fallback,
        admission_reason=reason,
        adapter_kind=adapter_kind,typed_trainables=typed_trainables,projection_targets=projection_targets,
        sequence_padding_multiple=sequence_padding_multiple if extra_collation else 1,
    )


__all__ = [
    "ExecutionPlan",
    "HardwareCapabilities",
    "ExecutionMemoryPlan",
    "ResidentQualification",
    "LoRATargetGeometry",
    "PrimitiveSelection",
    "plan_execution",
    "plan_device_schedule",
    "resident_qualification_for_plan",
]
