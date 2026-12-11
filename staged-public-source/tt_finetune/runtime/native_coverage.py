"""Strict native-training coverage classification.

Planning admission, presence of a native microkernel, and an accepted native
full training executor are deliberately separate states.  This module keeps
that distinction machine-readable so compatibility reports cannot count a
safe outer autograd graph as native merely because one custom call appeared in
its StableHLO.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping


class NativeCoverageState(StrEnum):
    CAPACITY_EXCLUDED = "CAPACITY_EXCLUDED"
    UNSUPPORTED = "UNSUPPORTED"
    SAFE_FULL_STACK_FALLBACK = "SAFE_FULL_STACK_FALLBACK"
    NATIVE_UNQUALIFIED = "NATIVE_UNQUALIFIED"
    FALSE_NATIVE = "FALSE_NATIVE"
    NATIVE_ACCEPTED = "NATIVE_ACCEPTED"


FULL_NATIVE_EXECUTORS = frozenset({"resident_exact", "native_full_stack"})
NON_NATIVE_EXECUTORS = frozenset({
    "safe_torch_xla_autograd",
    "hybrid_native_owner_graph",
    "native_owner_lazy_xla_experimental",
})


@dataclass(frozen=True)
class NativeCoverageClassification:
    state: NativeCoverageState
    reason: str
    planner_backend: str | None
    actual_executor: str | None
    fallback: str | None
    evolving_steps: int
    installed_native_owner_count: int
    correctness_contract: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "reason": self.reason,
            "planner_backend": self.planner_backend,
            "actual_executor": self.actual_executor,
            "fallback": self.fallback,
            "evolving_steps": self.evolving_steps,
            "installed_native_owner_count": (
                self.installed_native_owner_count
            ),
            "correctness_contract": self.correctness_contract,
        }


def _evolving_steps(metrics: Mapping[str, Any]) -> int:
    for key in ("resident_evolving_audit", "safe_evolving_audit"):
        value = metrics.get(key)
        if isinstance(value, list):
            return max(len(value), 0)
    summary = metrics.get("step_e2e_summary") or {}
    return int(summary.get("sample_count") or 0)


def _native_owner_count(metrics: Mapping[str, Any]) -> int:
    total = 0
    for key in (
        "native_lora",
        "native_grouped_mlp",
        "resident_attention",
        "native_composed_attention",
    ):
        report = metrics.get(key) or {}
        total += int(report.get("installed_count") or 0)
    return total


def _finite_state(metrics: Mapping[str, Any]) -> bool:
    state = metrics.get("final_training_state") or {}
    required = ("trainable_finiteness", "optimizer_logical_finiteness")
    return all(bool((state.get(key) or {}).get("finite")) for key in required)


def classify_native_coverage(
    support: Mapping[str, Any],
    *,
    capacity_excluded: bool = False,
    metrics: Mapping[str, Any] | None = None,
    minimum_evolving_steps: int = 20,
) -> NativeCoverageClassification:
    """Classify one exact semantic/geometry request without name routing."""

    plan = support.get("compiled_plan") or {}
    planner_backend = (
        plan.get("execution_backend") or support.get("execution_path")
    )
    if capacity_excluded:
        return NativeCoverageClassification(
            state=NativeCoverageState.CAPACITY_EXCLUDED,
            reason="frozen single-P150a physical-capacity exclusion",
            planner_backend=planner_backend,
            actual_executor=None,
            fallback=None,
            evolving_steps=0,
            installed_native_owner_count=0,
            correctness_contract="capacity exclusion; not architecture failure",
        )
    if not bool(support.get("memory_admitted", True)):
        return NativeCoverageClassification(
            state=NativeCoverageState.UNSUPPORTED,
            reason=str(support.get("reason") or "request is not admitted"),
            planner_backend=planner_backend,
            actual_executor=None,
            fallback=None,
            evolving_steps=0,
            installed_native_owner_count=0,
            correctness_contract="not executed",
        )

    planner_native = str(planner_backend).startswith(("native", "resident"))
    if metrics is None:
        return NativeCoverageClassification(
            state=(
                NativeCoverageState.NATIVE_UNQUALIFIED
                if planner_native
                else NativeCoverageState.SAFE_FULL_STACK_FALLBACK
            ),
            reason=(
                "native full-stack plan lacks current evolving silicon evidence"
                if planner_native else
                "deterministic compiler selected the safe full-stack executor"
            ),
            planner_backend=planner_backend,
            actual_executor=None,
            fallback=None,
            evolving_steps=0,
            installed_native_owner_count=0,
            correctness_contract="planning evidence only",
        )

    execution = metrics.get("execution") or {}
    actual = execution.get("actual_executor")
    fallback = execution.get("fallback")
    steps = _evolving_steps(metrics)
    owners = _native_owner_count(metrics)
    status_ok = metrics.get("status") == "completed"
    exact_state = _finite_state(metrics)
    packing = (execution.get("resident") or {}).get("packing_audit") or {}
    packing_exact = packing.get("all_exact", True)

    if actual not in FULL_NATIVE_EXECUTORS or fallback is not None:
        return NativeCoverageClassification(
            state=NativeCoverageState.FALSE_NATIVE,
            reason=(
                "native components are present inside a non-native or fallback "
                "outer training executor"
            ),
            planner_backend=planner_backend,
            actual_executor=actual,
            fallback=fallback,
            evolving_steps=steps,
            installed_native_owner_count=owners,
            correctness_contract="component evidence is not full-stack acceptance",
        )
    if not status_ok or steps < minimum_evolving_steps or not exact_state:
        return NativeCoverageClassification(
            state=NativeCoverageState.NATIVE_UNQUALIFIED,
            reason=(
                "native executor has incomplete evolving correctness evidence"
            ),
            planner_backend=planner_backend,
            actual_executor=actual,
            fallback=fallback,
            evolving_steps=steps,
            installed_native_owner_count=owners,
            correctness_contract=(
                f"requires completed finite run with at least "
                f"{minimum_evolving_steps} evolving steps"
            ),
        )
    if not bool(packing_exact):
        return NativeCoverageClassification(
            state=NativeCoverageState.NATIVE_UNQUALIFIED,
            reason="logical PEFT to native packed-state mapping is not exact",
            planner_backend=planner_backend,
            actual_executor=actual,
            fallback=fallback,
            evolving_steps=steps,
            installed_native_owner_count=owners,
            correctness_contract="packed state mismatch",
        )
    return NativeCoverageClassification(
        state=NativeCoverageState.NATIVE_ACCEPTED,
        reason="full native executor passed evolving finite-state qualification",
        planner_backend=planner_backend,
        actual_executor=actual,
        fallback=None,
        evolving_steps=steps,
        installed_native_owner_count=owners,
        correctness_contract="full-stack evolving native qualification",
    )


__all__ = [
    "FULL_NATIVE_EXECUTORS",
    "NON_NATIVE_EXECUTORS",
    "NativeCoverageClassification",
    "NativeCoverageState",
    "classify_native_coverage",
]
