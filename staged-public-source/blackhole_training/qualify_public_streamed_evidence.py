"""Join completed reference comparisons to actual public evolving-state audits.

This is numerical/workflow evidence for one configuration, not a native-family,
performance, clean-install or custom-call-ownership acceptance shortcut.
"""
import argparse
import hashlib
import json
from pathlib import Path

from blackhole_training.compare_safe_native_evolving import compare
from blackhole_training.summarize_streamed_training import summarize


def qualify(reference, public, *, minimum_steps=20, require_model_order=False,
            separate_reference=False):
    if separate_reference:
        from blackhole_training.streamed_reference_only import summarize_reference_only
        authority = summarize_reference_only(reference, minimum_steps=minimum_steps)
        n = authority["reference_steps"]
        tensor_count = authority["reference_tensors_per_category"]
        audit_key = "reference_evolving_audit"
    else:
        authority = summarize(reference, minimum_steps=minimum_steps)
        n = authority["exact_steps"]
        tensor_count = authority["exact_tensors_per_category"]
        audit_key = "safe_evolving_audit"
    audits = reference.get(audit_key, [])
    if len(audits) != n:
        raise ValueError("completed reference comparisons lack a full evolving hash authority")
    for row, audit in zip(reference["steps"], audits, strict=True):
        if row["step"] != audit.get("step") or row["loss"] != audit.get("loss_value"):
            raise ValueError("reference audit does not match the compared step")
        for field, values in ({} if separate_reference else row["comparisons"]).items():
            if set(values) != set(audit.get(field, {})):
                raise ValueError("reference hashes omit compared tensors")
    equality = compare(reference, public, reference_audit_key=audit_key)
    execution = public.get("execution") or {}
    resident = execution.get("resident") or {}
    plan = (public.get("architecture") or {}).get("plan") or {}
    final = public.get("final_training_state") or {}
    checks = {
        "public_completed": public.get("status") == "completed",
        "same_step_count": public.get("global_steps") == n,
        "model_identity_matches": public.get("model_name") == reference["model"],
        "all_evolving_tensor_hashes_exact": equality["complete_audit_match"],
        "reported_streamed_executor_without_fallback": (
            execution.get("actual_executor") == "resident_exact"
            and execution.get("fallback") is None
            and resident.get("execution_family") == "streamed_resident"),
        "rank_and_context_match": (plan.get("rank") == reference["rank"]
            and plan.get("sequence_length") == reference.get("context_ceiling")),
        "actual_bucket_order_matches": public.get("step_sequence_lengths") == [
            [row["selected_sequence_bucket"]] for row in reference["steps"]],
        "useful_tokens_match": public.get("step_useful_tokens") == [
            row.get("useful_tokens") for row in reference["steps"]],
        "physical_tokens_match": public.get("step_padded_tokens") == [
            row.get("physical_tokens") for row in reference["steps"]],
        "initial_device_parameters_exact": (public.get("initial_training_state") or {}).get(
            "device_initial_state_exact") is True,
        "packing_covers_all_compared_tensors": (
            (resident.get("packing_audit") or {}).get("all_exact") is True
            and (resident.get("packing_audit") or {}).get("exact_tensors")
                == (resident.get("packing_audit") or {}).get("total_tensors")
                == tensor_count),
        "final_parameters_finite": (final.get("trainable_finiteness") or {}).get("finite") is True,
        "final_optimizer_finite": (final.get("optimizer_logical_finiteness") or {}).get("finite") is True,
    }
    order = reference.get("reference_parameter_order", "unrecorded")
    # Physical batch shapes alone do not identify the training examples.
    # Adding a rare bucket can reshuffle examples inside another bucket even
    # when all measured shapes stay the same. New authorities retain the full
    # deterministic plan so this is diagnosed as a data-contract mismatch.
    if "data_pipeline" in reference:
        reference_plan = reference["data_pipeline"].get("bucketing", {})
        public_plan = public.get("data_pipeline", {}).get("bucketing", {})
        checks["deterministic_data_plan_matches"] = (
            bool(reference_plan.get("epoch_order_hash"))
            and reference_plan.get("epoch_order_hash") == public_plan.get("epoch_order_hash")
            and reference_plan.get("boundaries") == public_plan.get("boundaries"))
    if require_model_order:
        checks["framework_parameter_order"] = order == "model"
    if separate_reference:
        checks["separate_reference_data_contract_matches"] = (
            bool(reference.get("data_pipeline", {}).get("contract_hash"))
            and reference["data_pipeline"]["contract_hash"]
                == public.get("data_pipeline", {}).get("contract_hash"))
        checks["separate_reference_compile_options_match"] = (
            bool(reference.get("compile_options")) and reference["compile_options"]
                == (public.get("streamed_compile_policy") or {}).get("options"))
    return dict(status="accepted" if all(checks.values()) else "rejected",
        scope="one_configuration_public_evolving_numerics", checks=checks,
        reference_parameter_order=order, framework_parameter_order_required=require_model_order,
        reference_execution_mode=("separate_process_bounded_oracle" if separate_reference else "paired_internal_exact"),
        exact_steps=n, tensors_per_category=tensor_count,
        physical_buckets=authority["executed_sequence_buckets"], equality=equality,
        reference_data_plan_recorded="data_pipeline" in reference,
        family_complete=False, performance_accepted=False, physical_call_ownership_accepted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-steps", type=int, default=20)
    parser.add_argument("--require-model-order", action="store_true",
                        help="reject a packed-order or unrecorded reference authority")
    parser.add_argument("--separate-reference", action="store_true",
                        help="explicitly join a completed reference-only trajectory to native public evidence")
    args = parser.parse_args()
    inputs = {name: path.read_bytes() for name, path in (
        ("reference", args.reference), ("public", args.public))}
    result = qualify(*(json.loads(inputs[name]) for name in ("reference", "public")),
                     minimum_steps=args.minimum_steps, require_model_order=args.require_model_order,
                     separate_reference=args.separate_reference)
    result["input_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "equality"}, indent=2))
    return 0 if result["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
