"""Backend-neutral training runtime."""

from .loop import (
    LoopConfig,
    LoopState,
    OptimizerStep,
    TrainingLoop,
    TrainingOps,
)
from .packed_state import (
    ResidentModelShape,
    PackedTransformerStack,
    PackedStateRegion,
    pack_transformer_stack,
    partition_packed_transformer_stack,
)
from .resident_partition import (
    ResidentLayerPartition,
    plan_resident_layer_partitions,
)
from .resident_engine import (
    AdamWScalars,
    PackedUpdateEngine,
    ResidentStackEngine,
    ResidentStepResult,
)
from .segmented_resident_engine import SegmentedResidentStackEngine
from .causal_lm import (
    CausalLMDeviceEdges,
    CausalLMHostEdges,
)
from .geometry_planner import (
    GeometryPlan,
    GeometryHardwareLimits,
    ModelGeometry,
    RankPlan,
    model_geometry,
    plan_geometry,
    plan_rank_backend,
)
from .descriptor_cache import (
    descriptor_cache_path,
    resolve_descriptor_bundle,
)
from .execution_planner import (
    ExecutionPlan,
    HardwareCapabilities,
    ExecutionMemoryPlan,
    ResidentQualification,
    LoRATargetGeometry,
    PrimitiveSelection,
    plan_execution,
    resident_qualification_for_plan,
)
from .execution_runtime import (
    PublicResidentAdmission,
    ResidentBuildReport,
    ResidentCausalLMExecutor,
    build_resident_executor,
    public_resident_admission,
)
from .execution_compiler import (
    CompiledPhysicalPlan,
    bind_compiled_plan,
    compile_physical_training_plan,
)
from .memory_planner import MemoryEstimate, estimate_memory
from .autotuner import (
    CandidateMeasurement,
    DataShapeProfile,
    ExecutionGeometryCandidate,
    AutotuneProfile,
    PlannerContext,
    PlannerRequest,
    ExecutionProfileCache,
    generate_candidates,
    execution_candidate_from_dict,
    candidate_worker_arguments,
    plan_autotuned_execution,
    semantic_profile_key,
)
from .autotune_quality import (
    GeometryStressCase,
    adaptive_candidate_portfolio,
    aggregate_autotuner_quality,
    candidate_runtime_signature,
    default_geometry_stress_matrix,
    measurement_objective,
    qualify_autotuner_case,
    select_non_regressing_winner,
)
from .resident_training_ops import (
    ResidentOptimizerCheckpoint,
    ResidentTrainingOps,
)
from .native_coverage import (
    FULL_NATIVE_EXECUTORS,
    NON_NATIVE_EXECUTORS,
    NativeCoverageClassification,
    NativeCoverageState,
    classify_native_coverage,
)

__all__ = [
    "LoopConfig",
    "LoopState",
    "OptimizerStep",
    "TrainingLoop",
    "TrainingOps",
    "ResidentModelShape",
    "PackedTransformerStack",
    "PackedStateRegion",
    "pack_transformer_stack",
    "partition_packed_transformer_stack",
    "ResidentLayerPartition",
    "plan_resident_layer_partitions",
    "AdamWScalars",
    "PackedUpdateEngine",
    "ResidentStackEngine",
    "SegmentedResidentStackEngine",
    "ResidentStepResult",
    "CausalLMDeviceEdges",
    "CausalLMHostEdges",
    "RankPlan",
    "GeometryPlan",
    "GeometryHardwareLimits",
    "ModelGeometry",
    "model_geometry",
    "plan_geometry",
    "plan_rank_backend",
    "descriptor_cache_path",
    "resolve_descriptor_bundle",
    "ExecutionPlan",
    "HardwareCapabilities",
    "ExecutionMemoryPlan",
    "ResidentQualification",
    "LoRATargetGeometry",
    "PrimitiveSelection",
    "plan_execution",
    "resident_qualification_for_plan",
    "PublicResidentAdmission",
    "ResidentBuildReport",
    "ResidentCausalLMExecutor",
    "build_resident_executor",
    "public_resident_admission",
    "CompiledPhysicalPlan",
    "bind_compiled_plan",
    "compile_physical_training_plan",
    "MemoryEstimate",
    "estimate_memory",
    "CandidateMeasurement",
    "DataShapeProfile",
    "ExecutionGeometryCandidate",
    "AutotuneProfile",
    "PlannerContext",
    "PlannerRequest",
    "ExecutionProfileCache",
    "generate_candidates",
    "execution_candidate_from_dict",
    "candidate_worker_arguments",
    "plan_autotuned_execution",
    "semantic_profile_key",
    "GeometryStressCase",
    "adaptive_candidate_portfolio",
    "aggregate_autotuner_quality",
    "candidate_runtime_signature",
    "default_geometry_stress_matrix",
    "measurement_objective",
    "qualify_autotuner_case",
    "select_non_regressing_winner",
    "ResidentOptimizerCheckpoint",
    "ResidentTrainingOps",
    "FULL_NATIVE_EXECUTORS",
    "NON_NATIVE_EXECUTORS",
    "NativeCoverageClassification",
    "NativeCoverageState",
    "classify_native_coverage",
]
