"""Canonical synchronous Native runtime boundary; no numerical implementation."""
import hashlib
import json
import os
from pathlib import Path


def _verify_physical_state_transfer(result, *, bounded_phi, direct_phi_schedule, original_snapshot_policy):
    if bounded_phi:
        from .validate_bounded_physical_phi12837 import validate

        if direct_phi_schedule is not None:
            # Direct runtime emits an explicit record per recurrent body.
            # The original bounded permutation is admitted only for one
            # startup followed by one recurring body (command bank zero).
            variant = direct_phi_schedule
            records = result["physical_phi_dependency_schedule"]
            if (variant["startup"] or len(variant["cycle"]) != 1
                    or not isinstance(records, list) or len(records) != 1):
                raise ValueError("Direct bounded optimizer transfer requires one recorded recurring body")
            record, = records
            if (not isinstance(record, dict) or set(record) != {"block", "bank", "proof"}
                    or record["block"] != variant["cycle"][0]["block"]
                    or type(record["bank"]) is not int or record["bank"] != 0
                    or not isinstance(record["proof"], dict)):
                raise ValueError("Direct bounded optimizer transfer receipt has the wrong body or bank")
            result = dict(result, physical_phi_dependency_schedule=record["proof"])
        validate(result)
        return
    from .validate_optional_physical_phi9516 import validate

    if original_snapshot_policy and result["phi_snapshot_preallocation"]["enabled"] is not False:
        raise ValueError("Original retained state-transfer unexpectedly enabled an eager pool")
    validate(result)


def verify_prelaunch_allocation_observation(result, *, steps, device, committed_bytes):
    if (result["contract"] != "ORIGINAL_NATIVE_PRELAUNCH_ALLOCATION_OBSERVATION_V1"
            or result["status"] != "PRELAUNCH_ALLOCATION_OBSERVED"
            or result["device_closed"] is not True
            or result["device_close_failure_owners_quarantined"] is not False
            or result["observed_planned_steps"] != steps
            or result["completed_updates"] != 0 or result["device_epoch"] != 0
            or set(result["physical_device_fds"]) != {str(device)}
            or committed_bytes):
        raise ValueError("Allocation observation crossed its exact prelaunch scope")


def run_prepared_native_program(
    *, library, runtime_identity, program_identity, provider, device, output_dir,
    lease_descriptors, lease_paths, data_inputs=None, checkpoint_publisher=None,
    observe_prelaunch_allocations=False,
) -> dict:
    """Execute an already prepared program through the existing Native runtime.

    The launching controller must hold the inherited physical-card/reset leases
    and supervise this isolated worker. It verifies SDK, source, input and memory
    admission before loading the runtime. This boundary adds no numerical work,
    scheduling decisions, RNG advancement, model fallback, or device allocations.
    It does not select this experimental path for normal public training.
    """
    from tt_finetune.runtime.native_input_provider import (
        SequentialHostInputProvider, bind_native_input_abi,
    )
    import ctypes
    from tt_finetune.runtime.native_runtime_artifact import require_inherited_native_lease

    leases = require_inherited_native_lease(lease_descriptors, lease_paths)
    if not isinstance(provider, SequentialHostInputProvider):
        raise ValueError("prepared Native execution needs its owned input provider")
    for identity in (runtime_identity, program_identity):
        path = Path(identity["path"])
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != identity["sha256"]:
            raise ValueError(f"prepared Native execution identity mismatch: {path}")
    if Path(library._name).resolve() != Path(runtime_identity["path"]).resolve():
        raise ValueError("loaded Native runtime differs from the prepared runtime")
    if provider.calls or provider.error is not None:
        raise ValueError("prepared Native execution cannot reuse an input invocation")
    program = json.loads(Path(program_identity["path"]).read_text())
    if observe_prelaunch_allocations and (checkpoint_publisher is not None
            or "direct_placement_scope" not in program
            or program["device_schedule"]["mode"] != "full_step_resident"):
        raise ValueError("Native allocation observation needs the compiled Full Resident boundary")
    from .deferred_phi_reservation import PREPARED_RETIREMENT_POLICY, RETAINED_STATE_TRANSFER
    from .original_bounded_state_transfer import DRAM_PLACEMENT as BOUNDED_PHI_PLACEMENT, POLICY as BOUNDED_PHI

    bounded_phi = BOUNDED_PHI in program
    direct_phi_schedule = (program["variant_schedule"]
                           if bounded_phi and "direct_placement_scope" in program else None)
    fixed_offsets = "experimental_compiled_workspace_offsets" in program
    deferred_phi = (RETAINED_STATE_TRANSFER in program or PREPARED_RETIREMENT_POLICY in program
                    or (data_inputs is not None and 'original_deferred-phi_retirement_retry' in program))
    if (bounded_phi or deferred_phi or fixed_offsets) and not __debug__:
        raise RuntimeError("Original Native physical verification requires Python assertions")
    if bounded_phi:
        from .original_bounded_state_transfer import verify_prepared_policy

        verify_prepared_policy(program)
    if fixed_offsets:
        from .interval_workspace import fixed_workspace_plan, verify_actual_fixed_workspace

        placement = fixed_workspace_plan(program["experimental_compiled_workspace_offsets"])
    if data_inputs is not None:
        from tt_finetune.runtime.native_prepared_data import NativeDataContract, PreparedNativeInputs

        if (not isinstance(data_inputs, PreparedNativeInputs)
                or data_inputs.provider is not provider):
            raise ValueError("Native data cursor must own the actual input provider")
        actual_contract = NativeDataContract.from_program(
            program, attention_mask=data_inputs.contract.attention_mask,
            capabilities=data_inputs.contract.capabilities,
        )
        if actual_contract != data_inputs.contract:
            raise ValueError("Native data contract differs from the loaded program")
    bind_native_input_abi(library)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    words = output / "NATIVE_STEP_WORDS.bin"
    result = {}
    fit_placement = data_inputs is not None
    placement_key = "TT_FINETUNE_EXPERIMENTAL_WORKSPACE_PLACEMENT"
    previous_placement = os.environ.get(placement_key)
    try:
        if fixed_offsets:
            # The original fixed-offset plan specifies HIGH best-fit after its
            # recorded prefix. An ambient diagnostic setting cannot select it.
            os.environ[placement_key] = "best_high"
        elif fit_placement and bounded_phi:
            os.environ[placement_key] = BOUNDED_PHI_PLACEMENT
        elif fit_placement:
            # The development placement control is not an ordinary Fit input.
            os.environ.pop(placement_key, None)
        literal = ()
        if any(key in program for key in ('original_head_loss_owned_region', 'original_head_loss_owned_regions')):
            from .original_head_loss_owner import configure_runtime, recipes_for_program, validate_recipe_observation

            literal = configure_runtime(library, recipes_for_program(program))
        from .original_frozen_lookup import POLICY as FROZEN_POLICY, PROOF as FROZEN_PROOF, verify_physical_sharing

        frozen_sharing = {key: program[key] for key in (FROZEN_POLICY, FROZEN_PROOF) if key in program}
        del program
        arguments=(os.fsencode(program_identity['path']),provider.steps,os.fsencode(device),
                   os.fsencode(words),2 if observe_prelaunch_allocations else 0,provider.callback,None)
        if checkpoint_publisher is None:
            code=library.tt_modular_run_compact_training_v2(*arguments)
        else:
            from tt_finetune.runtime.native_checkpoint_policy import NativeCheckpointCallback
            entry=library.tt_modular_run_compact_training_checkpoint_v1
            entry.argtypes=[*library.tt_modular_run_compact_training_v2.argtypes,
                            NativeCheckpointCallback,ctypes.c_void_p]
            entry.restype=ctypes.c_int
            code=entry(*arguments,checkpoint_publisher.callback,None)
        result = json.loads(library.tt_modular_training_program_report())
        if (code != 0 or result.get("device_closed") is not True
                or result.get("device_close_failure_owners_quarantined", False)):
            if checkpoint_publisher is not None and checkpoint_publisher.error is not None:
                raise RuntimeError('Native checkpoint publication failed; previous checkpoints preserved')from checkpoint_publisher.error
            raise RuntimeError(f"Native program failed: {result}")
        if observe_prelaunch_allocations:
            verify_prelaunch_allocation_observation(result, steps=provider.steps, device=device,
                                                    committed_bytes=words.stat().st_size)
            provider.require_all_inputs_prepared()
            result["worker_status"] = "allocation_observed"
            return result
        if literal:
            observation = json.loads(library.tt_literal_regions_report())
            if len(literal) == 1:
                (binding, recipe, configuration), = literal
                validate_recipe_observation(observation, recipe, binding["binary_id"])
                result["original_head_loss_owner_observation"] = dict(configuration, actual=observation)
            else:
                observations = observation["recipe_results"]
                expected = [binding["binary_id"] for binding, _, _ in literal]
                if [entry["target_binary"] for entry in observations] != expected:
                    raise ValueError("Original literal loss dispatcher did not report each bound image")
                for observed, (binding, recipe, _) in zip(observations, literal, strict=True):
                    validate_recipe_observation(observed, recipe, binding["binary_id"])
                result["original_head_loss_owner_observation"] = dict(
                    configurations=[configuration for _, _, configuration in literal], actual=observation)
        if bounded_phi or deferred_phi:
            _verify_physical_state_transfer(result, bounded_phi=bounded_phi,
                                            direct_phi_schedule=direct_phi_schedule,
                                            original_snapshot_policy=deferred_phi)
        if fixed_offsets:
            result["original_fixed_workspace_verification"] = verify_actual_fixed_workspace(result, placement)
        verify_physical_sharing(frozen_sharing, result)
        if checkpoint_publisher is not None:checkpoint_publisher.require_complete()
        provider.require_all_inputs_prepared()
        if data_inputs is not None:
            data_inputs.commit_completed_run(result)
            result["prepared_data_state"] = data_inputs.state_dict()
            result["prepared_data_state_scope"] = (
                "COMMITTED_DATA_CURSOR_ONLY;NOT_A_MODEL_OR_OPTIMIZER_CHECKPOINT"
            )
        result["worker_status"] = "completed"
        return result
    except BaseException as error:
        result.update(worker_status="failed", worker_error=f"{type(error).__name__}: {error}")
        if str(result.get("error", "")).startswith("OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;"):
            # The runtime copies the allocation ledger before exceptional
            # teardown retires live owners. Keep it alongside the failed run.
            snapshot = getattr(library, "tt_owned_phase_failed_allocation_snapshot", None)
            if snapshot is not None:
                snapshot.argtypes = []
                snapshot.restype = ctypes.c_char_p
                payload = snapshot()
            else:
                payload = None
            if payload:
                path = output / "ALLOCATION_FAILURE_SNAPSHOT.json"
                try:
                    with path.open("xb") as stream:
                        stream.write(payload)
                        stream.write(b"\n")
                    result["allocator_failure_snapshot"] = {
                        "path": str(path), "sha256": hashlib.sha256(payload + b"\n").hexdigest(),
                    }
                except OSError as write_error:
                    result["allocator_failure_snapshot_error"] = str(write_error)
        raise
    finally:
        if fixed_offsets or fit_placement:
            if previous_placement is None:
                os.environ.pop(placement_key, None)
            else:
                os.environ[placement_key] = previous_placement
        # The synchronous runtime has returned; any live device/quarantined
        # owner uses its own C++ copy, never this borrowed Python frame.
        provider.release_after_runtime_return()
        result["prepared_program_worker"] = {
            "runtime": dict(runtime_identity), "program": dict(program_identity),
            "inherited_hardware_leases": leases,
            "prepared_input_frames": provider.calls,
            "retained_python_input_frames_after_runtime_return": 0,
            "input_preparation_is_not_update_acknowledgement": True,
            "new_independent_numerical_or_physical_acceptance": False,
            "default_public_selection_changed": False,
        }
        with (output / "native_program_metrics.json").open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")

