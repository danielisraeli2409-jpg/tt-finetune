"""Independent post-close comparison for the frozen installed roster's Full Resident cases."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from qualified_artifact_paths import ArtifactPaths

ROSTER_SHA = "1f1e762e39acd42595dcc5582f21e08236b40b5fa492ea998cd5000a7f14af58"
TIMING_FIELDS = ("contract", "warmup_steps", "measured_steps", "HOST_cpu",
    "actual_warmup_launch_CPU", "actual_measured_launch_CPU", "actual_terminal_completion_CPU",
    "HOST_coordination_between_measured_updates", "two_device_boundary_markers_per_step_cost_included")


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(pin):
    path = Path(pin["path"])
    if sha(path) != pin["sha256"] or ("bytes" in pin and path.stat().st_size != pin["bytes"]):
        raise ValueError(f"Pinned artifact changed: {path}")
    return path


def roster_case(name, inventory):
    roster = read(verified(dict(path=str(inventory), sha256=ROSTER_SHA)))
    row, = (r for r in roster["rows"] if r["case"] == name)
    return row


def evidence(path):
    metrics = read(path)
    runtime_path = Path(metrics["native_runtime_report"])
    native = read(runtime_path)
    physical = metrics["physical_state"]
    receipt = physical["receipt"]
    cursor = metrics["prepared_data_state"]["cursor"]
    losses = metrics["train_losses"]
    words = []
    published = []
    with runtime_path.with_name("NATIVE_STEP_WORDS.bin").open("rb") as raw:
        for index, (boundary, loss) in enumerate(zip(native["boundary_checks"], losses, strict=True), 1):
            size = boundary["bytes"]
            if (size not in (2, 4) or boundary["step"] != index or not math.isfinite(loss)
                    or not boundary["finite"]):
                raise ValueError("Unsupported or nonfinite scalar observation")
            word = struct.pack("<f", loss)
            if size == 2:
                if word[:2] != bytes(2):
                    raise ValueError("Published scalar is not an exact BF16 number")
                word = word[2:]
            hardware = raw.read(size)
            if len(hardware) != size:
                raise ValueError("Incomplete worker loss observation")
            words.append(hardware.hex())
            published.append(word.hex())
    guards = {
        "returned": metrics["status"] == "completed",
        "full_resident": metrics["execution"]["actual_executor"] == "native_device_owned",
        "complete_graph": native["complete_original_forward_loss_backward_remat_clipping_AdamW_graph_executed"],
        "device_owned": native["whole_invocation_device_owned_without_HOST_IO"],
        "retained_foreign_holders": native["all48_foreign_holders_preserved"],
        "complete_updates": metrics["execution"]["all_evolving_updates_complete"],
        "committed_horizon": len(losses) == metrics["invocation_steps"] == metrics["optimizer_step"]
                == native["device_epoch_counter_after_execution"] == receipt["steps"],
        "finite_terminal": receipt["all_physical_words_finite"],
        "physical_padding_preserved": receipt["includes_internal_rank_parameter_and_moment_padding"],
        "terminal_completion": receipt["observed_after_real_terminal_CQ_completion"],
        "native_device_closed": native["device_closed"] and metrics["device_closed"],
        "no_host_numerical_submissions": native["HOST_hardware_workload_submissions_during_execution"] == 0,
        "no_host_allocations": native["HOST_allocations_or_retirements_during_execution"] == 0,
        "no_host_input_io": native["HOST_input_IO_callbacks"] == 0,
        "no_interstep_HOST_decisions": native["no_interstep_HOST_decisions_within_measured20"],
        "public_losses_match_device_bytes": words == published,
    }
    return dict(metrics=str(path), runtime_sha256=sha(runtime_path), count=len(losses), raw_loss_words=words,
        cursor=cursor, guards=guards, state_path=physical["path"], state_sha256=physical["sha256"],
        state_receipt={k:receipt[k] for k in ("bytes","layout","shape","contract","itemsize")},
        timing=native.get("matched_HOST_wall4plus20_timing"), strategy=metrics["execution"]["actual_executor"],
        workspace_peak_routed_only=native.get("physical_workspace",{}).get("peak_live_routed_workspace_bytes_NOT_total_device_peak"))


def compare_outputs(reference_metrics, current_metrics):
    return compare_checkpoint_outputs(read(reference_metrics)["checkpoint"], current_metrics)


def compare_checkpoint_outputs(reference_checkpoint, current_metrics):
    import torch
    from safetensors import safe_open

    current = read(current_metrics)
    def checkpoint(path):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    old = checkpoint(reference_checkpoint)
    new = checkpoint(current["checkpoint"])
    def signed_equal(x,y):
        return (x.dtype == y.dtype and x.shape == y.shape
                and torch.equal(x.contiguous().reshape(-1).view(torch.uint8),
                                y.contiguous().reshape(-1).view(torch.uint8)))
    original_state = old["optimizer_state_dict"]
    state = new["optimizer_state_dict"]
    packed = state["optimizer_state"]
    clocks = ("optimizer_step", "learning_rate_index", "completed_micro_steps")
    checked_clock = {key: state[key] for key in clocks}
    params_old = {k.replace(".default.","."):v for k,v in old["model_state_dict"].items()}
    params = {k.replace(".default.","."):v for k,v in new["model_state_dict"].items()}
    run = Path(current_metrics).parent.parent
    public_result = run / "PUBLIC_FIT_RESULT.json"
    if public_result.is_file():
        result=read(public_result)
        directory=Path(result["export"]).resolve(strict=True)
        if not directory.is_relative_to(run.resolve()):
            raise ValueError("Public PEFT export is outside the current invocation")
    else:
        directory=Path(current_metrics).parent/"peft_adapter"
    config = read(directory / "adapter_config.json")
    matches = False
    with safe_open(directory / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
        if set(tensors.keys()) == set(params) and params:
            matches = all(signed_equal(tensors.get_tensor(name), value.float()) for name,value in params.items())
    return dict(checks=dict(
        packed_parameters_and_both_AdamW_moments_exact=signed_equal(packed, original_state["optimizer_state"]),
        checkpoint_clocks_exact=checked_clock == {k:original_state[k] for k in clocks}
            and state["optimizer_step"] == new["step"] == current.get("invocation_steps",current.get("global_steps")),
        all_checkpoint_adapter_words_exact=(bool(params) and params.keys()==params_old.keys()
            and all(signed_equal(value,params_old[name]) for name,value in params.items())),
        exported_PEFT_matches_checkpoint_words=matches, public_PEFT_type=config["peft_type"]=="LORA"),
        optimizer_clock=checked_clock,packed_checkpoint_bytes=packed.nbytes,
        adapter_tensors=len(params),export_rank=config["r"],export_alpha=config["lora_alpha"])


def requested_alpha(row):
    """Older roster rows omitted alpha. Recover it only from the pinned input."""
    geometry = row["geometry"]
    if "alpha" in geometry:
        return geometry["alpha"]
    adapter = read(verified(row["original_request"]))["adapter_config"]
    if adapter["r"] != geometry["R"] or adapter.get("lora_alpha") is None:
        raise ValueError("Frozen adapter rank or alpha missing or inconsistent")
    return adapter["lora_alpha"]


def numeric_comparison(row, metrics_path):
    reference_path=verified(row["original_metrics"])
    old=evidence(reference_path)
    new=evidence(metrics_path)
    raw=Path(new["state_path"])
    same_cursor={k:new["cursor"].get(k)==v for k,v in old["cursor"].items() if k!="fingerprint"}
    checks=dict(full_original_horizon=new["count"]==old["count"]==24,
        every_raw_loss_word=new["raw_loss_words"]==old["raw_loss_words"],
        raw_terminal_verified=raw.stat().st_size==new["state_receipt"]["bytes"] and sha(raw)==new["state_sha256"],
        complete_terminal_state=new["state_receipt"]==old["state_receipt"] and new["state_sha256"]==old["state_sha256"],
        source_reference_guard_checks=all(old["guards"].values()),
        fresh_installed_guard_checks=all(new["guards"].values()))
    checkpoint=compare_outputs(reference_path, metrics_path)
    checks.update(checkpoint["checks"])
    checks["requested_adapter_rank_and_alpha"]=(checkpoint["export_rank"]==row["geometry"]["R"]
        and checkpoint["export_alpha"]==requested_alpha(row))
    return dict(checks=checks,checkpoint=checkpoint,reference=old,current=new,
        cursor_field_comparison=same_cursor,dataset_fingerprint_identical=old["cursor"].get("fingerprint")==new["cursor"].get("fingerprint"))


def verified_timing_handoff(row, handoff):
    """Check a pinned later non-overlap receipt against the actual timer sources."""
    if not (handoff.get("status")=="PASS" and handoff.get("case")==row["case"]
            and handoff.get("measured_training_overlapped") is False
            and all(handoff.get(key) is True for key in (
                "exact_24_signed_losses", "exact_terminal_state", "exact_cursor", "physical_guards",
                "zero_Source_optimizer_updates", "zero_HOST_numerical_submissions",
                "zero_HOST_numerical_allocations"))):
        return False
    match=read(verified(handoff["match"]))
    if not (match["case"]==row["case"] and match["commit"]==handoff["commit"]
            and all(match["checks"].get(k) is True for k in (
                "same_model_and_geometry", "exact_24_signed_losses", "exact_terminal_state",
                "exact_data_cursor", "zero_source_updates", "physical_execution_guards"))
            and match["current"]["runtime"]==handoff["current_report"]
            and match["previous_optimized"]["evidence"]["runtime"]==handoff["original_report"]):
        return False
    current_path=verified(handoff["current_report"])
    verified(handoff["original_report"])
    peer_path=verified(handoff["peer_report"])
    current=read(current_path)
    peer=read(peer_path)
    measurement=current["matched_HOST_wall4plus20_timing"]
    first=current["direct_first_training_batch"]
    if not (measurement==match["current"]["matched_protocol"]
            and first["updates"]==measurement["warmup_steps"]==4
            and measurement["measured_steps"]==20
            and measurement["mean_full_step_wall_ms"]==handoff["current_ms_per_update"]
            and abs(measurement["measured20_wall_ms"]-20*measurement["mean_full_step_wall_ms"])<1e-6
            and handoff["reference_ms_per_update"]==match["reference_ms_per_update"]):
        return False
    opened=current["direct_preparation_monotonic_ns"]["runtime_device_opened"]
    ready=first["before_ready_publication"]
    warm=first["after_CQ_completion"]
    peer_open=peer["direct_preparation_monotonic_ns"]["runtime_device_opened"]
    if not (ready==handoff["clean_warmup_ready_ns"] and peer_open==handoff["peer_final_training_device_open_ns"]
            and opened<ready<warm<warm+round(measurement["measured20_wall_ms"]*1e6)<peer_open
            and peer_path.stat().st_mtime_ns>current_path.stat().st_mtime_ns==handoff["clean_post_run_report_mtime_ns"]):
        return False
    # Compare only differences within each clock domain. Require the peer to close
    # before the whole current device interval, including preparation and warmup.
    peer_stops=handoff["peer_prior_device_close"]
    if not peer_stops:
        return False
    for stop in peer_stops:
        path=verified(stop)
        supervision=read(path)
        if (supervision["returncode"]!=0 or supervision["safety_event"] is not None
                or current_path.stat().st_mtime_ns-path.stat().st_mtime_ns<=peer_open-opened):
            return False
    return True


def comparisons(row):
    pins=[]
    if row.get("exact_engine_acceptance"):
        pins.append((row["exact_engine_acceptance"], None))
    if row.get("engine_gate_comparison"):
        pins.append((row["engine_gate_comparison"],None))
    final=row.get("final_exact_qualification") or {}
    if final.get("comparison"):
        pins.append((final["comparison"],None))
    if row.get("engine_qualification"):
        handoff=read(verified(row["engine_qualification"]))
        # A later pinned acceptance may supply the originally missing peer timing evidence.
        approved_nonoverlap=(handoff.get("status")=="PASS" and handoff.get("matched_protocol") is True
            and handoff.get("measured_training_overlapped") is False
            and all(handoff.get(k) is True for k in ("exact_24_signed_losses","exact_terminal_state",
                "exact_cursor","physical_guards","zero_Source_optimizer_updates")))
        if handoff.get("comparison"):
            pins.append((handoff["comparison"],handoff if approved_nonoverlap else None))
        elif handoff.get("match") and verified_timing_handoff(row, handoff):
            pins.append((handoff["match"], handoff))
        elif (handoff.get("status")=="PASS" and handoff.get("case")==row["case"]
              and handoff.get("invocation") and handoff.get("current")
              and all(handoff.get("checks",{}).get(key) is True for key in
                      ("same_model_and_geometry","exact_24_signed_losses","exact_terminal_state",
                       "exact_data_cursor","zero_source_updates","physical_execution_guards","comparable_timing"))):
            pins.append((row["engine_qualification"],None))
    cur=row.get("current_attempt") or {}
    if cur.get("comparison"):
        pins.append((cur["comparison"],None))
    if row.get("optimized_performance_comparison"):
        pins.append((row["optimized_performance_comparison"],None))
    return pins


def within_release_budget(measured, reference):
    """User-approved inclusive slowdown on like-for-like measurements only."""
    return (all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (measured, reference))
            and measured <= reference * 1.01)


def timing_observation(authority, rate):
    slot=rate.get("observation_slot")
    if slot=="previous_optimized.evidence":
        return authority["previous_optimized"]["evidence"]
    if slot=="source_free":
        return authority["source_free"]
    return authority.get("current" if rate["kind"]=="accepted_development" else "reference",{})


def prior_development_rate(row, report, card):
    prior=row.get("prior_source_free_development") or {}
    if (prior.get("status")!="PASS" or prior.get("case")!=row["case"] or prior.get("model")!=row["checkpoint"]
            or prior.get("geometry")!=row["geometry"] or prior.get("committed_updates")!=24
            or prior.get("execution_mode")!="native_device_owned"):
        return None
    pin=prior["evidence"]
    authority=read(verified(pin))
    if "comparison" in authority and "invocation" in authority and authority.get("case")==row["case"]:
        if authority.get("status")!="PASS" or read(verified(authority["invocation"])).get("target_card")!=card:
            return None
        pin=authority["comparison"]
        authority=read(verified(pin))
        checks=authority.get("checks",{})
        if not all(checks.get(k) is True for k in ("completed_guarded_native24","same_model_geometry_and_work",
                                                    "exact_losses","exact_terminal_state","source_free")):
            return None
    elif authority.get("current_run_scope",{}).get("physical_card")==card:
        if not all(authority.get(k) is True for k in ("same_model_and_physical_geometry","exact_complete_terminal_bytes",
            "exact_raw_loss_words","exact_data_cursor_progress","all_execution_guards_passed",
            "zero_Source_optimizer_updates","matched_timing_protocol")):
            return None
    else:
        return None
    observed=authority.get("source_free",{})
    original=report["reference"]
    protocol=observed.get("matched_protocol",{})
    target=report["current"]["timing"]
    if (not observed.get("execution_guards_passed") or observed.get("terminal_state",{}).get("sha256")!=original["state_sha256"]
            or observed.get("raw_signed_loss_words")!="".join(original["raw_loss_words"])
            or not all(k in target and protocol.get(k)==target[k] for k in TIMING_FIELDS)
            or protocol.get("mean_full_step_wall_ms")!=prior["current_ms_per_update"]):
        return None
    return dict(**pin,kind="accepted_development",ms=protocol["mean_full_step_wall_ms"],observation_slot="source_free")


def _workspace_tape_owner(request, job, tape_path):
    """Prove an archived pre-update workspace retry reused its original job's tape."""
    retry = job["context"].get("observed_workspace_retry")
    if not retry or request.is_symlink():
        raise ValueError("Input tape belongs to a different job")
    root = tape_path.parent.parent
    if (root.parent != request.parent.parent or root.resolve() != root
            or tape_path != root / "inputs/tape.json" or tape_path.resolve() != tape_path
            or Path(retry["path"]).resolve() != root / "observed-workspace-retry/RETRY.json"):
        raise ValueError("Unrelated workspace retry tape")
    receipt = read(verified(retry))
    parent = verified(receipt["original_request"])
    supervision = verified(receipt["original_supervision"])
    if parent.resolve() != root / "request.json" or supervision.resolve() != root / "supervision.json":
        raise ValueError("Different workspace retry owner")
    old = read(parent)
    if ("observed_workspace_retry" in old["context"]
            or old["context"]["log_path"] != str(root / "runtime.log")
            or dict(old, context=dict(old["context"], log_path=str(request.parent / "runtime.log"),
                                     observed_workspace_retry=retry)) != job):
        raise ValueError("Workspace retry changed request or tape")
    stopped = read(supervision)
    done = read(request.parent / "supervision.json")
    if (stopped["returncode"] != 1 or stopped["safety_event"] is not None
            or verified(receipt["empty_observation"]).stat().st_size != 0
            or done["returncode"] != 0 or done["safety_event"] is not None):
        raise ValueError("Unverified zero-update workspace handoff")
    return str(parent), dict(retry=retry, request=str(request), sha256=sha(request),
                             original_request=receipt["original_request"])


def corroborate_archive_frames(paths, source, *, request_pin=None):
    """Read a relocated, count-only inventory with independent terminal-cursor and byte checks.

    The archive's later job fingerprint is for reproducibility. It is not an
    original per-file seal or an independent numerical reference.
    """
    metrics=paths.verified(source)
    output=metrics.parent
    if request_pin is not None:
        args = read(verified(request_pin))["args"]
        if (paths.authority or not args.get("compile_cache_dir")
                or Path(args.get("output_dir", "")).resolve() != output.resolve()):
            return None
        origin = Path(args["compile_cache_dir"])
        if not origin.is_absolute():
            return None
        jobs = origin / "native/jobs"
        authority = dict(original_request=request_pin, jobs=str(jobs))
    else:
        if (not paths.authority or paths.file_sha256 is not None
                or not metrics.resolve().is_relative_to(paths.archive)):
            return None
        jobs=output.parent/"compile-cache/native/jobs"
        origin=paths.archive
        authority=paths.authority
    completed=read(metrics)["prepared_data_state"]
    matches=[]
    retries=[]
    for request in jobs.glob("*/request.json"):
        if request.is_symlink() or not request.resolve().is_relative_to(origin.resolve()):
            raise ValueError("Job descriptor leaves verified archive")
        # The shared cache also holds abandoned jobs with empty descriptors.
        if request_pin is not None and request.stat().st_size == 0:
            continue
        job=read(request)
        if paths.physical(job.get("output","")).resolve()!=output or not job.get("inputs"):
            continue
        # Do not accept an arbitrary manifest, a payload from elsewhere, or an
        # offline generated tape not bound to the pinned terminal data state.
        root=request.parent.resolve()
        tape_path=paths.verified(job["inputs"])
        if tape_path.resolve()!=root/"inputs/tape.json":
            if request_pin is None:
                raise ValueError("Input tape belongs to a different job")
            retries.append(_workspace_tape_owner(request, job, tape_path))
            continue
        tape=read(tape_path)
        payload=tape["payload"]
        frames=paths.verified(payload)
        if frames.resolve()!=root/"inputs/frames.bin":
            raise ValueError("Input frames belong to a different job")
        if not (completed==tape["speculative_terminal_state"]
                and completed["completed_optimizer_updates"]==job["args"]["max_steps"]==tape["steps"]
                and tape["initial_state"]["completed_optimizer_updates"]==0
                and completed["cursor"]["optimizer_step"]==tape["steps"]
                and completed["cursor"]["accumulation_index"]==0
                and not job.get("resume") and not job.get("stop_after")):
            raise ValueError("Archived frame order is inconsistent with the sealed execution cursor")
        matches.append((frame_fields(tape),dict(archive=authority,job=str(request),
            job_digest_at_review=sha(request),input_tape=job["inputs"],frames=payload,
            terminal_cursor_matches_pinned_metrics=True,original_job_individually_hashed=False)))
    if len(matches)>1:
        raise ValueError("Ambiguous archived input frame attribution")
    if retries:
        if len(retries) != 1 or len(matches) != 1 or retries[0][0] != matches[0][1]["job"]:
            raise ValueError("Ambiguous workspace retry tape owner")
        matches[0][1]["verified_workspace_retry"] = retries[0][1]
    return matches[0] if matches else None


def frame_fields(tape):
    fields={k:tape[k] for k in ("steps","input_semantics","token_counts","optimizer_update_epochs",
                                 "checkpoint_updates","checkpoint_policy") if k in tape}
    fields["payload"]={k:tape["payload"][k] for k in ("bytes","sha256")}
    return fields


def input_tape(metrics_path, *, verify_payload, paths=None):
    paths = paths or ArtifactPaths()
    output = paths.physical(metrics_path).resolve().parent
    tapes={}
    for request_path in (output.parent/"compile-cache/native/jobs").glob("*/request.json"):
        job=paths.job_request(request_path)
        if not job or paths.physical(job.get("output","")).resolve()!=output or not job.get("inputs"):
            continue
        tape=read(paths.verified(job["inputs"]))
        payload=tape["payload"]
        if verify_payload:
            paths.verified(payload)
        fields=frame_fields(tape)
        tapes[json.dumps(fields,sort_keys=True)]=fields
    if len(tapes)>1:
        raise ValueError("Workers on the same output received conflicting input tapes")
    return next(iter(tapes.values()),None)


def verify_unpadded_frames(old_metrics, new_metrics, old_tape, actual):
    """A right-padding mask and an all-token contract coincide only on all-one frames."""
    from tt_finetune.runtime.native_prepared_data import NativeDataContract

    previous = frame_fields(old_tape)
    if (previous["input_semantics"] != {"attention_mask": "right_padding_causal"}
            or actual["input_semantics"] != {"attention_mask": "all_tokens", "capabilities": []}
            or dict(previous, input_semantics=actual["input_semantics"]) != actual):
        return None
    old = NativeDataContract.from_program(read(old_metrics.parent / "PROGRAM.json"), **previous["input_semantics"])
    new = NativeDataContract.from_program(read(new_metrics.parent / "PROGRAM.json"), **actual["input_semantics"])
    if (old.fingerprint != old_tape["contract"] or old.ports != new.ports
            or (old.batch_size, old.sequence_length) != (new.batch_size, new.sequence_length)):
        return None
    stride = sum(port[-1] for port in old.ports)
    pos = 0
    for role, code, width, shape, _, size in old.ports:
        if role == "attention_mask":
            break
        pos += size
    else:
        return None
    if code not in (12, 14) or stride * previous["steps"] != previous["payload"]["bytes"]:
        return None
    ones = (1).to_bytes(width, "little") * (size // width)
    with verified(old_tape["payload"]).open("rb") as handle:
        for index in range(previous["steps"]):
            handle.seek(index * stride + pos)
            if handle.read(size) != ones:
                return None
    return dict(equal_typed_ports=len(old.ports), mask_words_all_one=previous["steps"] * (size // width),
                old_contract=old.fingerprint, installed_contract=new.fingerprint)


def _explicit_empty_capabilities(old_metrics, new_metrics, old_tape, actual):
    """An absent capabilities argument defaults to the empty tuple in from_program."""
    from tt_finetune.runtime.native_prepared_data import NativeDataContract

    historical = frame_fields(old_tape)
    previous = historical["input_semantics"]
    if ("capabilities" in previous
            or dict(historical, input_semantics=dict(previous, capabilities=[])) != actual):
        return None
    old = NativeDataContract.from_program(read(old_metrics.parent / "PROGRAM.json"), **previous)
    new = NativeDataContract.from_program(read(new_metrics.parent / "PROGRAM.json"), **actual["input_semantics"])
    if (old.fingerprint != old_tape["contract"] or old.ports != new.ports
            or old.capabilities or new.capabilities or old.attention_mask != new.attention_mask
            or (old.batch_size, old.sequence_length) != (new.batch_size, new.sequence_length)
            or not set(old.input_value_ranges).issubset(new.input_value_ranges)):
        return None
    return dict(equal_typed_ports=len(old.ports), old_contract=old.fingerprint,
                installed_contract=new.fingerprint, existing_range_checks_preserved=True)


def compare_tapes(row, metrics_path, reference_state):
    actual=input_tape(metrics_path,verify_payload=True)
    paths=ArtifactPaths.from_row(row)
    sources=[row["original_metrics"]]
    for item,_supplement in comparisons(row):
        cmp=read(verified(item))
        current=cmp.get("current",{})
        if current.get("terminal_state",{}).get("sha256")==reference_state and current.get("metrics"):
            sources.append(current["metrics"])
    for source in sources:
        physical=paths.verified(source)
        historical=input_tape(physical,verify_payload=paths.inventory_pin(physical) is not None,paths=paths)
        extra={}
        if historical is None:
            corroborated=corroborate_archive_frames(paths,source)
            if not corroborated and source == row["original_metrics"] and row.get("original_request"):
                corroborated = corroborate_archive_frames(paths, source, request_pin=row["original_request"])
            if corroborated:
                historical,extra["archive_corroboration"]=corroborated
        if historical is not None:
            if actual and historical != actual and extra and not paths.authority:
                tape = read(verified(extra["archive_corroboration"]["input_tape"]))
                proof = verify_unpadded_frames(physical, metrics_path, tape, actual)
                if proof:
                    extra["verified_unpadded_frames"] = proof
                else:
                    proof = _explicit_empty_capabilities(physical, metrics_path, tape, actual)
                    if proof:
                        extra["verified_empty_capabilities"] = proof
            return dict(reference_metrics=source,historical=historical,current=actual,
                        exact=(actual==historical or "verified_unpadded_frames" in extra
                               or "verified_empty_capabilities" in extra),**extra)
    return dict(reference_metrics=None,historical=None,current=actual,exact=None)


def timing(row, report, card):
    target=report["current"]["timing"]
    if not target:
        return dict(status="OPEN",reason="Missing complete-update timing protocol")
    rates=[]
    paths=ArtifactPaths.from_row(row)
    for pin,supplement in comparisons(row):
        accepted=read(verified(pin))
        if accepted.get("status")!="PASS" and supplement is None:
            continue
        attempt=accepted.get("invocation")
        if not isinstance(attempt,dict):
            continue
        invocation=read(paths.verified(attempt))
        candidate=accepted.get("current",{})
        protocol=candidate.get("matched_protocol")
        if not protocol or invocation.get("card")!=card:
            continue
        if not all(protocol.get(k)==target.get(k) and k in target for k in TIMING_FIELDS):
            continue
        if (candidate.get("terminal_state",{}).get("sha256")!=report["reference"]["state_sha256"]
                or candidate.get("raw_signed_loss_words")!="".join(report["reference"]["raw_loss_words"])
                or not candidate.get("execution_guards_passed")):
            continue
        if supplement is not None and (
                supplement["current_ms_per_update"]!=protocol["mean_full_step_wall_ms"]
                or supplement["reference_ms_per_update"]!=accepted["reference_ms_per_update"]):
            raise ValueError("Supplemental timing receipt refers to different measurement windows")
        rates.append(dict(sha256=pin["sha256"],path=pin["path"],kind="accepted_development",
                         ms=protocol["mean_full_step_wall_ms"]))
        alternate=accepted.get("previous_optimized")
        if alternate:
            verified(alternate["acceptance"])
            previous=alternate["evidence"]
            if (accepted["case"]==row["case"] and previous["model"]==candidate["model"]
                    and previous["geometry"]==candidate["geometry"]
                    and previous["execution_guards_passed"]
                    and previous["terminal_state"]["sha256"]==report["reference"]["state_sha256"]
                    and previous["raw_signed_loss_words"]=="".join(report["reference"]["raw_loss_words"])
                    and all(previous["matched_protocol"].get(key)==target[key] for key in TIMING_FIELDS)
                    and previous["matched_protocol"]["mean_full_step_wall_ms"]==accepted["reference_ms_per_update"]):
                rates.append(dict(**pin,kind="accepted_matched_original",ms=accepted["reference_ms_per_update"],
                                  observation_slot="previous_optimized.evidence"))
        elif accepted.get("reference_ms_per_update"):
            rates.append(dict(sha256=pin["sha256"],path=pin["path"],kind="accepted_matched_original",
                             ms=accepted["reference_ms_per_update"]))
    earlier=prior_development_rate(row,report,card)
    if earlier is not None and earlier not in rates:
        rates.append(earlier)
    measured=target["mean_full_step_wall_ms"]
    if not rates:
        return dict(status="OPEN_MATCHED_BASELINE",measured_ms=measured,rates=[])
    best=min(r["ms"] for r in rates)
    if not all(math.isfinite(t) and t>0 for t in (measured,best)):
        raise ValueError("Invalid wall timing")
    return dict(status="WITHIN_1_PERCENT" if within_release_budget(measured, best) else "OPEN_PERFORMANCE",
        measured_ms=measured,best_qualified_ms=best,delta_percent=100*(measured/best-1),rates=rates,
        warmup=target["warmup_steps"],measured_steps=target["measured_steps"],timing_protocol=target["contract"])


def installed_identity(plan, row, metrics, manifest_path):
    manifest=read(manifest_path)
    revision=manifest["canonical_commit"]
    if manifest["version"] != "0.3.1":
        raise ValueError("Wrong distribution version")
    if (not metrics.resolve().is_relative_to(Path(plan["run_directory"]).resolve())
            or plan["source_commit"]!=revision or plan["installed_version"]!=manifest["version"]
            or not plan["fresh_compile_cache"] or plan["baseline_reference_visible_in_train"]
            or plan["case"]!=row["case"]):
        raise ValueError("Installed invocation does not satisfy the frozen launch protocol")
    if plan["manifest_sha256"] != sha(manifest_path):
        raise ValueError("Launch and verification manifests differ")
    provenance_path=verified(plan["pip_provenance"])
    installed=read(provenance_path)
    resolved=read(verified(plan["pip_report"]))
    installed_by_name={item["metadata"]["name"].lower().replace("_","-"):item
                       for item in resolved["install"]}
    for name,package in manifest["wheels"].items():
        artifact=installed_by_name[name]
        if (artifact["download_info"]["archive_info"]["hashes"]["sha256"]!=package["sha256"]
              or artifact["metadata"]["version"]!=manifest["version"]):
            raise ValueError("Installed wheel hash or version mismatch: "+name)
    if installed["canonical_commit"]!=revision or installed["status"]!="CLEAN_OFFLINE_PIP_PROVENANCE_PASS":
        raise ValueError("Standalone pip provenance missing")
    return installed


def recorded_public_evidence(trial, metrics_path, plan, staged):
    """Verify the actual device ledger before accepting a Full Resident comparison."""
    import sys
    from compare_reference import closed
    from compare_control import pin
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk_deferred_resources"))
    from verify_training_placement import audit_execution

    protocol, result = closed(trial, source=False)
    training = trial / "run/training"
    if (protocol != plan or result["status"] != "returned" or not result["public_train_called"]
            or result["case"] != plan["case"] or result["frozen_commit"] != plan["source_commit"]
            or result["request_sha256"] != staged["request_sha256"]
            or result["dataset_sha256"] != staged["dataset_sha256"]
            or Path(result["metrics"]) != metrics_path.resolve() or metrics_path.parent.resolve() != training
            or result["execution"]["requested"] != "auto" or not result["worker_modules"]
            or result["execution"]["selected_path"] != "native_device_owned"
            or any("source_worker" in name for name in result["worker_modules"])):
        raise ValueError("Unmatched installed public execution")
    bound = training / "recording/bound"
    tape = Path(read(bound / "INPUT.json")["inputs"]["path"])
    request = tape.parents[1] / "request.json"
    if not request.resolve(strict=True).is_relative_to(trial / "run"):
        raise ValueError("Foreign training worker request")
    accounting, _ = audit_execution(bound, training, request)
    if accounting["updates"] != result["expected_updates"] or not accounting["public_request"]:
        raise ValueError("Incomplete physical verification")
    return dict(physical=accounting, selected=result["execution"]["selected_path"],
                artifacts=[pin(path) for path in (
                    trial / "RUN_PROTOCOL.json", trial / "TERMINAL.json",
                    trial / "DEVICE_CLOSE.json", trial / "run/PUBLIC_FIT_RESULT.json",
                    request, bound / "APPROVED.json", metrics_path,
                    training / "execution/NATIVE_STEP_WORDS.bin.placement.json",
                    training / "execution/native_program_metrics.json")])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("metrics",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--control-card",help="Replay old evidence for verifier validation only")

    parser.add_argument("--inventory",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    options=parser.parse_args()
    manifest=read(options.manifest)
    if manifest['version']!='0.3.1':
        raise ValueError("Expected a 0.3.1 manifest")
    revision=manifest["canonical_commit"]
    row=roster_case(options.case,options.inventory)
    protocol_path=options.protocol
    report=numeric_comparison(row,options.metrics)
    if options.control_card:
        card=options.control_card
        report["scope"]="ARCHIVED_VERIFIER_REPLAY"
    else:
        plan=read(protocol_path)
        installed_identity(plan, row, options.metrics, options.manifest)
        stage_pin=verified(plan["input_pins"])
        staged=read(stage_pin)
        if "model_files" in staged:
            stage=stage_pin.parent
            request_path=verified(dict(path=str(stage/"REQUEST.json"),sha256=staged["request_sha256"]))
            public_request=read(request_path)
            dataset_pin=dict(path=str(stage/public_request["dataset"]),sha256=staged["dataset_sha256"])
            config_pin=dict(path=str(stage/staged["snapshot"]/"config.json"),**staged["model_files"]["config.json"])
        else:
            public_request=plan["request"]
            dataset_pin=staged["data"]
            config_pin=staged["model"]["config.json"]
        verified(dataset_pin)
        report["checks"]["raw_dataset_exact"]=dataset_pin["sha256"]==row["dataset"]["sha256"]
        binding=read(options.metrics.parent / "NATIVE_BINDING.json")
        request=binding["request"]
        model=request["model"]
        resolved=Path(binding["resolved_model"])
        expected_config=verified(config_pin)
        config=read(expected_config)
        raw_config=resolved/"config.json"
        report["loaded_model"]=dict(architecture_classes=config.get("architectures"),model_type=config.get("model_type"),
            auto_model_class=(config.get("auto_map") or {}).get("AutoModelForCausalLM"),
            actual_checkpoint_path=str(resolved),revision=model["revision"])
        name=public_request.get("checkpoint",public_request.get("model"))
        report["checks"]["loaded_checkpoint_and_revision"]=(name==model["name_or_path"]==row["checkpoint"]
            and public_request["revision"]==model["revision"]==row["revision"] and resolved.name==row["revision"]
            and raw_config.is_file() and sha(raw_config)==config_pin["sha256"])
        report["checks"]["automatic_execution_request"]=request["training"]["backend"]=="auto"
        original=read(verified(row["original_request"]))
        semantic_args=("learning_rate","weight_decay","max_grad_norm","lr_scheduler_type","seed",
                       "per_device_train_batch_size","max_seq_length","gradient_accumulation_steps")
        report["checks"]["bound_training_options"]=all(request["training"].get(k)==value
            for k,value in original["args"].items() if k in semantic_args)
        report["checks"]["bound_adapter_options"]=all(request["adapter"].get(k)==v
            for k,v in original["adapter_config"].items())
        fit=read(options.metrics.parent/"FIT_PREPARATION.json")
        report["checks"]["zero_Source_updates"]=fit["source_optimizer_updates"]==0
        report["cold_first_update"]=fit.get("time_to_first_update")
        report["cold_fit_seconds"]=fit.get("elapsed_seconds")
        report["scope"]="INSTALLED_HARDWARE_COMPONENT_COMPARISON"
        report["peer_context"]=plan.get("concurrent_peer")
        report["manifest_sha256"]=plan["manifest_sha256"]
        report["installed_recording"]=recorded_public_evidence(protocol_path.resolve().parent, options.metrics,
                                                                plan, staged)
        card=plan["stable_card"]
        report["ordered_input_frames"]=compare_tapes(row,options.metrics,report["reference"]["state_sha256"])
    report["timing_comparison"]=timing(row,report,card)
    report["case"]=row["case"]
    report["matching_numerical_evidence"]=all(report["checks"].values())
    # The ledger also requires verified input progression, standalone launch, and clean terminal leases.
    with options.output.open("x") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)
        handle.write("\n")
    print(json.dumps({"case":row["case"],"scope":report["scope"],"checks":report["checks"],
                      "timing":report["timing_comparison"]["status"]}))
    return 0 if report["matching_numerical_evidence"] else 1


if __name__=="__main__":
    raise SystemExit(main())
