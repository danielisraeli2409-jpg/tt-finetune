#!/usr/bin/env python3
"""Publish bounded evidence for native rsLoRA scaling qualification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CASES = {
    "qwen_r16_lora_equal_scale": (
        "native-coverage-lora-qwen25-r16-a64-equalscale-20-v14"
    ),
    "qwen_r16_rslora_equal_scale": (
        "native-coverage-rslora-qwen25-r16-a16-equalscale-20-v1"
    ),
    "smol_r8_rslora_attention": (
        "native-coverage-rslora-smol-r8-a16-attention-20"
    ),
    "smol_r8_rslora_mlp": "native-coverage-rslora-smol-r8-a24-mlp-20",
    "smol_r8_rslora": "native-coverage-rslora-smol-r8-a32-20",
    "smol_r8_rslora_repeat": "native-coverage-rslora-smol-r8-a32-20-repeat",
    "smol_r8_rslora_resume": "native-coverage-rslora-smol-r8-a32-resume",
    "smol_r8_rslora_reload": "native-coverage-rslora-smol-r8-a32-reload",
    "smol_r8_lora": "native-coverage-lora-smol-r8-a16-20",
    "smol_r8_rslora_safe": "native-coverage-rslora-smol-r8-a32-safe-20",
    "smol_r8_lora_safe": "native-coverage-lora-smol-r8-a16-safe-20",
    "smol_r32_rslora": "native-coverage-rslora-smol-r32-a32-20",
    "smol_r7_rslora": "native-coverage-rslora-smol-r7-a7-20",
    "qwen_r16_rslora": "native-coverage-rslora-qwen25-r16-a16-20",
    "qwen_matrix_r8_rslora": "native-coverage-matrix-qwen25-small-rslora-20",
    "qwen_matrix_r8_rslora_safe": (
        "native-coverage-matrix-qwen25-small-rslora-safe-20"
    ),
}


_EVOLVING_EXACT_FIELDS = (
    "loss",
    "loss_value",
    "raw_gradients",
    "clipped_gradients",
    "parameters",
    "first_moment",
    "second_moment",
)


def _load(root: Path, name: str) -> dict:
    path = root / name / "training_metrics.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(metrics: dict) -> dict:
    execution = metrics.get("execution") or {}
    final = metrics.get("final_training_state") or {}
    timing = metrics.get("steady_step_e2e_summary") or {}
    audit = (
        metrics.get("resident_evolving_audit")
        or metrics.get("safe_evolving_audit")
        or []
    )
    return {
        "status": metrics.get("status"),
        "executor": execution.get("actual_executor"),
        "fallback": execution.get("fallback"),
        "audit_steps": len(audit),
        "median_seconds": timing.get("median_seconds"),
        "p10_seconds": timing.get("p10_seconds"),
        "p90_seconds": timing.get("p90_seconds"),
        "final_loss": next(
            (value for value in reversed(metrics.get("step_losses") or [])
             if value is not None),
            None,
        ),
        "trainable_sha256": (final.get("trainable") or {}).get("sha256"),
        "optimizer_logical_sha256": (
            final.get("optimizer_logical") or {}
        ).get("sha256"),
        "trainable_finite": (
            final.get("trainable_finiteness") or {}
        ).get("finite"),
        "optimizer_finite": (
            final.get("optimizer_logical_finiteness") or {}
        ).get("finite"),
        "physical_sequence_bucket": (
            metrics.get("compile") or {}
        ).get("physical_sequence_bucket"),
        "logical_sequence_buckets": (
            metrics.get("compile") or {}
        ).get("logical_sequence_buckets"),
        "exported_adapter": bool(metrics.get("checkpoint")),
    }


def _equal_scale_evolving_comparison(
    ordinary: dict, rslora: dict,
) -> dict:
    ordinary_audit = ordinary.get("resident_evolving_audit") or []
    rslora_audit = rslora.get("resident_evolving_audit") or []
    compared_steps = min(len(ordinary_audit), len(rslora_audit))
    field_matches = {
        field: all(
            ordinary_audit[index].get(field)
            == rslora_audit[index].get(field)
            for index in range(compared_steps)
        )
        for field in _EVOLVING_EXACT_FIELDS
    }
    ordinary_final = ordinary.get("final_training_state") or {}
    rslora_final = rslora.get("final_training_state") or {}
    return {
        "contract": (
            "ordinary R16 alpha64 and rsLoRA R16 alpha16 both have exact "
            "effective scale 4.0; identical seed/data/topology must therefore "
            "produce identical evolving native state"
        ),
        "compared_steps": compared_steps,
        "expected_steps": len(ordinary_audit),
        "batch_identity_history_exact": (
            ordinary.get("batch_identity_history")
            == rslora.get("batch_identity_history")
        ),
        "initial_training_state_exact": (
            ordinary.get("initial_training_state")
            == rslora.get("initial_training_state")
        ),
        "field_matches": field_matches,
        "final_trainable_exact": (
            ordinary_final.get("trainable")
            == rslora_final.get("trainable")
        ),
        "final_optimizer_exact": (
            ordinary_final.get("optimizer_logical")
            == rslora_final.get("optimizer_logical")
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("generated"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw = {key: _load(args.root, value) for key, value in CASES.items()}
    cases = {key: _summary(value) for key, value in raw.items()}
    authority = cases["smol_r8_rslora"]
    repeat = cases["smol_r8_rslora_repeat"]
    resumed = cases["smol_r8_rslora_resume"]
    reloaded = cases["smol_r8_rslora_reload"]
    qwen_native = cases["qwen_matrix_r8_rslora"]
    qwen_safe = cases["qwen_matrix_r8_rslora_safe"]
    equal_scale = _equal_scale_evolving_comparison(
        raw["qwen_r16_lora_equal_scale"],
        raw["qwen_r16_rslora_equal_scale"],
    )
    equal_scale_accepted = bool(
        equal_scale["compared_steps"]
        == equal_scale["expected_steps"]
        and equal_scale["compared_steps"] >= 20
        and equal_scale["batch_identity_history_exact"]
        and equal_scale["initial_training_state_exact"]
        and all(equal_scale["field_matches"].values())
        and equal_scale["final_trainable_exact"]
        and equal_scale["final_optimizer_exact"]
    )
    acceptance = {
        "deterministic_repeat": (
            authority["trainable_sha256"] == repeat["trainable_sha256"]
            and authority["optimizer_logical_sha256"]
            == repeat["optimizer_logical_sha256"]
        ),
        "deterministic_resume": (
            authority["trainable_sha256"] == resumed["trainable_sha256"]
            and authority["optimizer_logical_sha256"]
            == resumed["optimizer_logical_sha256"]
        ),
        "peft_export_reload_continued_training": (
            reloaded["status"] == "completed"
            and reloaded["executor"] == "resident_exact"
            and reloaded["audit_steps"] >= 4
            and reloaded["trainable_finite"]
            and reloaded["optimizer_finite"]
        ),
        "target_topologies": {
            "attention": (
                cases["smol_r8_rslora_attention"]["executor"]
                == "resident_exact"
                and cases["smol_r8_rslora_attention"]["audit_steps"] >= 20
            ),
            "mlp": (
                cases["smol_r8_rslora_mlp"]["executor"]
                == "resident_exact"
                and cases["smol_r8_rslora_mlp"]["audit_steps"] >= 20
            ),
            "all_linear": authority["audit_steps"] >= 20,
        },
        "native_ranks": [7, 8, 16, 32],
        "native_architectures": ["SmolLM2", "Qwen2.5"],
        "qwen_matrix_speedup_vs_safe": (
            qwen_safe["median_seconds"] / qwen_native["median_seconds"]
        ),
        "all_finite": all(
            item["trainable_finite"] and item["optimizer_finite"]
            for item in cases.values()
        ),
        "equal_scale_native_equivalence": equal_scale_accepted,
    }
    report = {
        "format": "tt-finetune-native-rslora-qualification-v1",
        "contract": {
            "ordinary_lora_scale": "alpha / rank",
            "rslora_scale": "alpha / sqrt(rank)",
            "scale_specialized_in": [
                "forward owners",
                "attention backward owner",
                "MLP backward owner",
                "gradient clipping input",
                "packed AdamW state",
            ],
            "framework_comparison_boundary": (
                "resident and framework paths retain their pre-existing "
                "different BF16 reduction contracts; rsLoRA introduces no "
                "new weakening and ordinary LoRA remains the control"
            ),
        },
        "cases": cases,
        "equal_scale_native_equivalence": equal_scale,
        "acceptance": acceptance,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["acceptance"], indent=2))
    accepted = bool(
        acceptance["deterministic_repeat"]
        and acceptance["deterministic_resume"]
        and acceptance["peft_export_reload_continued_training"]
        and all(acceptance["target_topologies"].values())
        and acceptance["all_finite"]
        and acceptance["equal_scale_native_equivalence"]
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
