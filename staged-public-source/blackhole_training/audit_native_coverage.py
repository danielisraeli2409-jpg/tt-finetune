#!/usr/bin/env python3
"""Audit the frozen compatibility matrix against the public native planner.

This is deliberately not a silicon acceptance shortcut.  Planning-only native
rows remain ``NATIVE_UNQUALIFIED``.  Final ``NATIVE_ACCEPTED`` status can only
come from an indexed evolving public training qualification; hybrid graphs
with native microkernels remain explicitly ``FALSE_NATIVE``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_MATRIX = HERE / "fixtures" / "native_coverage_matrix.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_frozen_authority(matrix: dict[str, Any]) -> dict[str, Any]:
    """Prove the vendored target selection is the historical selection.

    The local fixture intentionally omits diagnostic fields such as Hub
    parameter estimates, but model identity, family, size band, immutable
    revision and architecture type must match the source authority exactly.
    A moved or unavailable development tree remains usable because the frozen
    rows are vendored; when the authority is present, any drift is fatal.
    """

    fields = (
        "id", "family", "band", "repo", "revision",
        "expected_model_type", "trust_remote_code",
    )
    source = Path(str(matrix.get("source_authority") or ""))
    historical = Path(str(matrix.get("historical_acceptance") or ""))
    result = {
        "source_path": str(source),
        "source_expected_sha256": matrix.get("source_authority_sha256"),
        "source_present": source.is_file(),
        "source_verified": False,
        "historical_path": str(historical),
        "historical_expected_sha256": matrix.get(
            "historical_acceptance_sha256"
        ),
        "historical_present": historical.is_file(),
        "historical_verified": False,
    }
    if source.is_file():
        actual_hash = _sha256(source)
        result["source_actual_sha256"] = actual_hash
        if actual_hash != result["source_expected_sha256"]:
            raise ValueError(
                "historical model-matrix authority hash changed: "
                f"{actual_hash} != {result['source_expected_sha256']}"
            )
        authority = json.loads(source.read_text(encoding="utf-8"))
        frozen_rows = matrix.get("models") or ()
        authority_rows = authority.get("models") or ()
        normalized_frozen = [
            {field: row.get(field, False if field == "trust_remote_code" else None)
             for field in fields}
            for row in frozen_rows
        ]
        normalized_authority = [
            {field: row.get(field, False if field == "trust_remote_code" else None)
             for field in fields}
            for row in authority_rows
        ]
        if normalized_frozen != normalized_authority:
            raise ValueError(
                "vendored native-coverage matrix differs from the frozen "
                "historical model selection"
            )
        result["source_verified"] = True
    if historical.is_file():
        actual_hash = _sha256(historical)
        result["historical_actual_sha256"] = actual_hash
        if actual_hash != result["historical_expected_sha256"]:
            raise ValueError(
                "historical acceptance authority hash changed: "
                f"{actual_hash} != {result['historical_expected_sha256']}"
            )
        result["historical_verified"] = True
    return result


def _projection_shapes(semantics: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """Return canonical adapter shapes without consulting checkpoint identity."""

    hidden = int(semantics["hidden_size"])
    intermediate = int(semantics["intermediate_size"])
    query = int(semantics["attention_heads"]) * int(
        semantics["head_dimension"]
    )
    key_value = int(semantics["kv_heads"]) * int(
        semantics["head_dimension"]
    )
    qkv_layout = str(semantics["qkv_projection_layout"])
    gate_up_layout = str(semantics["gate_up_layout"])
    result: dict[str, tuple[int, int]] = {"o": (query, hidden)}
    if qkv_layout == "separate":
        result.update({
            "q": (hidden, query),
            "k": (hidden, key_value),
            "v": (hidden, key_value),
        })
    elif qkv_layout in {"fused_linear", "fused_conv1d"}:
        result["qkv"] = (hidden, query + 2 * key_value)
    if gate_up_layout == "separate":
        result.update({
            "gate": (hidden, intermediate),
            "up": (hidden, intermediate),
            "down": (intermediate, hidden),
        })
    elif gate_up_layout == "fused":
        result.update({
            "gate_up": (hidden, 2 * intermediate),
            "down": (intermediate, hidden),
        })
    else:
        result.update({
            "mlp_up": (hidden, intermediate),
            "mlp_down": (intermediate, hidden),
        })
    return result


def _native_contract_audit(
    semantics: dict[str, Any], target_roles: list[str], *, logical_tokens: int,
) -> dict[str, Any]:
    """Probe reusable components without admitting a public native executor."""

    from tt_finetune.kernels.full_mlp_backward_planner import (
        full_mlp_backward_support_error,
    )
    from tt_finetune.kernels.model_workloads import (
        EXACT_BASE_DX_K_PHASES,
        EXACT_BASE_K_PHASES,
    )
    from tt_finetune.kernels.tt_lang_output_attention_resident_backward import (
        full_attention_projection_support_error,
    )

    shapes = _projection_shapes(semantics)
    missing_forward = sorted({
        shape for role, shape in shapes.items()
        if role in target_roles and shape not in EXACT_BASE_K_PHASES
    })
    missing_backward = sorted({
        shape for role, shape in shapes.items()
        if role in target_roles and shape not in EXACT_BASE_DX_K_PHASES
    })
    physical_tokens = 128
    hidden = int(semantics["hidden_size"])
    intermediate = int(semantics["intermediate_size"])
    semantic_gaps: list[str] = []
    if semantics.get("norm_kind") != "rms_norm":
        semantic_gaps.append("layer_norm_owner")
    if semantics.get("mlp_kind") != "swiglu":
        semantic_gaps.append("ordinary_mlp_owner")
    if semantics.get("qkv_projection_layout") != "separate":
        semantic_gaps.append(
            f"{semantics.get('qkv_projection_layout')}_qkv_owner"
        )
    if semantics.get("gate_up_layout") != "separate":
        semantic_gaps.append(
            f"{semantics.get('gate_up_layout')}_gate_up_owner"
        )
    if semantics.get("attention_qk_norm") is not None:
        semantic_gaps.append("attention_qk_norm_owner")
    rope_kind = (semantics.get("rope") or {}).get("kind")
    if rope_kind != "standard":
        semantic_gaps.append(f"{rope_kind}_position_owner")
    if semantics.get("attention_window") is not None:
        semantic_gaps.append("local_attention_owner")
    if semantics.get("block_norm_placement") != "sequential_pre_norm":
        semantic_gaps.append(
            f"{semantics.get('block_norm_placement')}_block_owner"
        )
    if {"embedding_in", "embedding_out"} & set(target_roles):
        semantic_gaps.append("embedding_adapter_owner")

    mlp_error = None
    attention_error = None
    if (
        semantics.get("mlp_kind") == "swiglu"
        and semantics.get("gate_up_layout") == "separate"
    ):
        mlp_error = full_mlp_backward_support_error(
            tokens=physical_tokens,
            hidden_features=hidden,
            intermediate_features=intermediate,
            physical_rank=32,
        )
        if mlp_error is not None:
            streamed = full_mlp_backward_support_error(
                tokens=physical_tokens,
                hidden_features=hidden,
                intermediate_features=intermediate,
                physical_rank=32,
                stream_grouped_dh=True,
            )
            if streamed is None:
                mlp_error = None
    if semantics.get("qkv_projection_layout") == "separate":
        attention_error = full_attention_projection_support_error(
            sequence_length=physical_tokens,
            hidden_features=hidden,
            query_heads=int(semantics["attention_heads"]),
            kv_heads=int(semantics["kv_heads"]),
            head_dim=int(semantics["head_dimension"]),
            physical_rank=32,
        )

    physical_gaps = []
    if missing_forward:
        physical_gaps.append("projection_forward_schedule")
    if missing_backward:
        physical_gaps.append("projection_backward_schedule")
    if mlp_error:
        physical_gaps.append("full_mlp_geometry")
    if attention_error:
        physical_gaps.append("full_attention_geometry")
    if logical_tokens != physical_tokens:
        physical_gaps.append("logical_to_physical_bucket_qualification")
    cluster = tuple(sorted(set(semantic_gaps + physical_gaps)))
    return {
        "authority": "audit_only_not_execution_admission",
        "logical_tokens": logical_tokens,
        "probed_physical_tokens": physical_tokens,
        "projection_shapes": {
            role: list(shape) for role, shape in sorted(shapes.items())
            if role in target_roles
        },
        "missing_forward_projection_schedules": [
            list(shape) for shape in missing_forward
        ],
        "missing_backward_projection_schedules": [
            list(shape) for shape in missing_backward
        ],
        "full_mlp_support_error": mlp_error,
        "full_attention_support_error": attention_error,
        "semantic_gaps": sorted(set(semantic_gaps)),
        "physical_gaps": sorted(set(physical_gaps)),
        "fallback_cluster": list(cluster) or ["full_stack_silicon_acceptance"],
    }


def _candidate(plan: dict[str, Any] | None) -> dict[str, Any]:
    return dict((plan or {}).get("execution_candidate") or {})


def _native_candidate_audit(profile: dict[str, Any] | None) -> list[dict]:
    rows = []
    for candidate in (profile or {}).get("candidate_audit") or ():
        strategy = str(candidate.get("peft_strategy") or "")
        if strategy.startswith("native"):
            rows.append({
                "candidate_id": candidate.get("candidate_id"),
                "peft_strategy": strategy,
                "attention_strategy": candidate.get("attention_strategy"),
                "admitted": bool(candidate.get("admitted")),
                "rejection_reasons": list(
                    candidate.get("rejection_reasons") or ()
                ),
            })
    return rows


def _historical_rows(matrix: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Load the frozen silicon result without treating it as current evidence."""

    path = Path(str(matrix.get("historical_acceptance") or ""))
    if not path.is_file():
        return {}
    artifact = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row["id"]): row
        for row in artifact.get("final_matrix") or ()
        if row.get("id")
    }


def audit_row(
    model: dict[str, Any],
    geometry: dict[str, Any],
    *,
    rslora: bool,
    capacity_excluded: bool = False,
    metrics: dict[str, Any] | None = None,
):
    from tt_finetune import TTTrainer
    from tt_finetune.runtime import classify_native_coverage

    result = TTTrainer.supports(
        model=model["repo"],
        revision=model["revision"],
        rank=int(geometry["rank"]),
        batch_size=int(geometry["batch_size"]),
        sequence_length=int(geometry["sequence_length"]),
        target_modules=geometry["target_modules"],
        use_rslora=rslora,
        precision=geometry["dtype"],
        trust_remote_code=bool(
            model.get(
                "qualification_trust_remote_code",
                model.get("trust_remote_code", False),
            )
        ),
        memory_mode="auto",
    ).to_dict()
    plan = result.get("compiled_plan") or {}
    candidate = _candidate(plan)
    backend = plan.get("execution_backend") or result.get("execution_path")
    classification = classify_native_coverage(
        result,
        capacity_excluded=capacity_excluded,
        metrics=metrics,
    )
    component_policies = dict(plan.get("component_policies") or {})
    target_roles = sorted({
        item.get("role")
        for item in (
            (plan.get("request_contract") or {}).get("adapter_topology")
            or ()
        )
        if item.get("role")
    })
    semantics = result.get("canonical_semantics") or {}
    return {
        **model,
        "semantic_fingerprint": plan.get("semantic_fingerprint"),
        "canonical_semantics": semantics,
        "geometry": dict(plan.get("geometry") or geometry),
        "target_roles": target_roles,
        "memory_mode": result.get("memory_mode_selected"),
        "memory_admitted": bool(result.get("memory_admitted")),
        "estimated_device_bytes": result.get("estimated_device_bytes"),
        "selected_execution_family": backend,
        "selected_attention_owner": component_policies.get("attention"),
        "selected_mlp_owner": component_policies.get("mlp"),
        "selected_peft_owner": component_policies.get("lora"),
        "selected_optimizer_owner": component_policies.get("optimizer"),
        "planner_peft_strategy": candidate.get("peft_strategy"),
        "compile_geometry": {
            "attention_query_block": candidate.get("attention_query_block"),
            "attention_kv_block": candidate.get("attention_kv_block"),
            "attention_cores": candidate.get("attention_cores"),
            "mlp_cores": candidate.get("mlp_cores"),
            "lora_cores": candidate.get("lora_cores"),
            "sequence_bucket": candidate.get("sequence_bucket"),
            "rank_tile_width": candidate.get("rank_tile_width"),
        },
        "native_candidate_audit": _native_candidate_audit(
            result.get("automatic_plan")
        ),
        "native_contract_audit": _native_contract_audit(
            semantics,
            target_roles,
            logical_tokens=(
                int(geometry["batch_size"])
                * int(geometry["sequence_length"])
            ),
        ),
        "coverage_classification": classification.to_dict(),
        "planner_state": classification.state.value,
        "actual_executor": classification.actual_executor,
        "installed_native_owners": (
            classification.installed_native_owner_count
        ),
        "silicon_acceptance_state": classification.state.value,
        "fallback_reason": (
            classification.reason
            if classification.state.value != "NATIVE_ACCEPTED" else None
        ),
        "support_reason": result.get("reason"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rslora", action="store_true")
    parser.add_argument(
        "--qualification-index",
        type=Path,
        help=(
            "optional JSON mapping checkpoint ids to current training_metrics "
            "artifacts; absent evidence is never inferred"
        ),
    )
    args = parser.parse_args()

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    authority_verification = _verify_frozen_authority(matrix)
    geometry = dict(matrix["geometry"])
    exclusions = set(matrix.get("capacity_exclusion_ids") or ())
    historical = _historical_rows(matrix)
    qualification_index: dict[str, Any] = {}
    if args.qualification_index is not None:
        qualification_index = json.loads(
            args.qualification_index.read_text(encoding="utf-8")
        ).get("cases", {})
    rows = []
    for model in matrix["models"]:
        qualification = qualification_index.get(model["id"]) or {}
        metrics_path = Path(str(qualification.get("metrics") or ""))
        metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.is_file() else None
        )
        row = audit_row(
            model,
            geometry,
            rslora=args.rslora,
            capacity_excluded=model["id"] in exclusions,
            metrics=metrics,
        )
        row["historical_capacity_exclusion"] = model["id"] in exclusions
        row["qualification_metrics"] = (
            str(metrics_path.resolve()) if metrics is not None else None
        )
        prior = historical.get(model["id"], {})
        prior_execution = prior.get("automatic_plan") or {}
        row["historical_safe_acceptance"] = {
            "result": prior.get("result"),
            "failure_category": prior.get("failure_category"),
            "failure_reason": prior.get("failure_reason"),
            "semantic_fingerprint": prior.get("descriptor_fingerprint"),
            "execution_backend": prior_execution.get("execution_backend"),
            "memory_mode": prior_execution.get("memory_mode"),
            "correctness": prior.get("correctness"),
        }
        rows.append(row)
        print(
            f"{model['id']}: {row['planner_state']} "
            f"({row['selected_execution_family']})",
            flush=True,
        )

    fitting = [row for row in rows if not row["historical_capacity_exclusion"]]
    families: dict[str, Counter] = defaultdict(Counter)
    fallback_clusters: Counter[tuple[str, ...]] = Counter()
    for row in fitting:
        families[row["family"]][row["planner_state"]] += 1
        if row["planner_state"] == "SAFE_FULL_STACK_FALLBACK":
            fallback_clusters[tuple(
                row["native_contract_audit"]["fallback_cluster"]
            )] += 1
    states = Counter(row["planner_state"] for row in fitting)
    all_states = Counter(row["planner_state"] for row in rows)
    report = {
        "format": "tt-finetune-native-coverage-audit-v1",
        "authority": {
            "matrix": str(args.matrix.resolve()),
            "source_authority": matrix.get("source_authority"),
            "historical_acceptance": matrix.get("historical_acceptance"),
            "selection_frozen": bool(matrix.get("selection_frozen")),
            "verification": authority_verification,
        },
        "adapter": "rslora" if args.rslora else "lora",
        "geometry": geometry,
        "summary": {
            "historical_target_models": len(rows),
            "capacity_exclusions": len(exclusions),
            "fitting_target_models": len(fitting),
            "planner_native_candidates": states["NATIVE_UNQUALIFIED"],
            "safe_full_stack_fallbacks": states["SAFE_FULL_STACK_FALLBACK"],
            "false_native": states["FALSE_NATIVE"],
            "native_silicon_accepted": states["NATIVE_ACCEPTED"],
            "capacity_classified": all_states["CAPACITY_EXCLUDED"],
            "claim_boundary": (
                "planning audit only; actual executor and installed-owner "
                "acceptance require evolving silicon qualification"
            ),
        },
        "coverage_by_family": {
            family: dict(counts) for family, counts in sorted(families.items())
        },
        "fallback_clusters": [
            {"missing_contracts": list(cluster), "model_count": count}
            for cluster, count in sorted(
                fallback_clusters.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
