"""Bind ordinary training I/O to an existing sealed numerical program.

This changes observation/serialization policy, not numerical instructions,
initializers, state bindings, memory ownership, RNG, layouts or kernel images.
Constructing a program does not confer numerical or physical acceptance.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path


def prepare_training_program(template_identity, *, steps, output, profile_phases=False,evaluation_inputs=None,training_input_metadata=None,input_window_size=None,audit_initial_state=False,committed_progress=None,audit_first_gradient=False,benchmark_host_cpu=None,compiler_probe_steps=None,observed_workspace_retry=None,frozen_lookup_profile=None,direct_training_only_smoke=False,runtime_contract=None):
    """Give new data its own losses and completed state, with no fixture oracle.

    The compiler still owns construction/admission of the exact numerical
    template and its transitive dependencies. Historical qualification programs
    remain immutable and retain every original expected-word gate.
    """
    if type(audit_first_gradient)is not bool:raise ValueError('First gradient audit must be an explicit boolean')
    if type(audit_initial_state) is not bool:
        raise ValueError("Native initial state audit must be an explicit boolean")
    if type(steps) is not int or not 0 < steps <= 16777216:
        raise ValueError("Native invocation needs a positive bounded update count")
    source = Path(template_identity["path"]).resolve(strict=True)
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != template_identity["sha256"]:
        raise ValueError("Native numerical template identity differs")
    original = json.loads(payload)
    del payload
    owner = original["experimental_owned_forward"]
    direct = original.get("direct_placement_scope")
    if (type(direct_training_only_smoke) is not bool or (direct_training_only_smoke
            and (direct is None or evaluation_inputs is not None or compiler_probe_steps is not None))):
        raise ValueError("Training-only smoke requires a direct invocation without held-out inputs")
    if (original.get("trace_replay") is not False
            or original.get("all_submit_inputs_MAY_READ_WRITE") is not True
            or (direct is None and owner["contract"] != "EXPLICIT_SOURCE_SCHEDULED_MULTISTEP_OWNED_PROGRAM_V1")):
        raise ValueError("Native template is missing its original execution/ownership contract")
    optimized_attention = None
    direct_short = False
    direct_evaluation = False
    if direct is not None:
        from native_engine.direct_evaluation import TERMINAL_CONTRACT, verify_terminal_evaluation
        from native_engine.planning import (
            device_module_clock, verify_direct_attention_images, verify_direct_placement,
        )

        schedule = original["device_schedule"]
        variants = original["variant_schedule"]
        names = ["first", *(row["block"] for row in variants["startup"] + variants["cycle"])]
        phases = owner["phase_plan"]
        raw = Path(phases["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != phases["sha256"]:
            raise ValueError("Native placement phase partitions changed")
        blocks = {name: original["blocks"][name] for name in names}
        digest = verify_direct_placement(original, json.loads(raw)["phase_partitions"], blocks)
        policy = (training_input_metadata or {}).get("checkpoint_policy")
        direct_short = steps < len(names)
        terminal = original.get("terminal_evaluation")
        if terminal is not None:
            direct_evaluation = terminal.get("contract") == TERMINAL_CONTRACT
            if direct_evaluation:
                verify_terminal_evaluation(original)
        if direct_training_only_smoke and not direct_evaluation:
            raise ValueError("Training-only smoke must bind a verified direct terminal extension")
        from native_engine.direct_schedule import state_lanes

        if (schedule["ordered_blocks_sha256"] != digest
                or set(schedule["regions"]) != set(names)
                or tuple(owner["final_optimizer_state_cells"]) != state_lanes(
                    original["direct_physical_boundaries"]["terminal_optimizer_cells"][names[-1]])
                or (evaluation_inputs is not None) != (direct_evaluation and not direct_training_only_smoke)
                or (terminal is not None and (not direct_evaluation or
                                             (direct_short and not direct_training_only_smoke)))
                or audit_initial_state or audit_first_gradient
                or (original.get("initial_optimizer_step", 0) != 0
                    and "direct_optimizer_resume" not in original)
                or any(key in original for key in ("evaluation_schedule", "checkpoint_schedule"))):
            raise ValueError("Native invocation differs from its compiler-derived ownership scope")
        optimized_attention = verify_direct_attention_images(original, digest)
    if direct is None and any(key in original for key in (
            'geometry_variants', 'input_window_variants', 'source_execution_variants')):
        proof=original.get('source_geometry_schedule_proof',{})
        observed=proof.get('observed_steps',0);prefix=proof.get('prefix',0);period=proof.get('period',0)
        if (type(observed)is not int or type(prefix)is not int or type(period)is not int
                or observed<1 or prefix<1 or period<1):
            raise ValueError('Native geometry needs its exact observed source scope')
        if observed-prefix<2*period and steps>observed:
            raise ValueError('Native geometry repetition needs two fully witnessed source periods; finite prefix evidence is preserved')
    from native_engine.original_frozen_lookup import PROOF as FROZEN_LOOKUP_PROOF, bind_invocation

    # Only shared frozen lookup compares the invocation with the original
    # unmodified plan. The decoded plan is private to this preparation.
    program = deepcopy(original) if FROZEN_LOOKUP_PROOF in original else original
    if direct_training_only_smoke:
        from native_engine.direct_evaluation import evaluation_recordings

        extension = program.pop("terminal_evaluation")
        for recording in evaluation_recordings(extension).values():
            for frame in recording["frames"]:
                program["blocks"].pop(frame["block"])
    if optimized_attention is not None:
        program["direct_original_attention_composition"] = optimized_attention
    if direct is not None and profile_phases:
        program["experimental_device_module_clock"] = device_module_clock(blocks.values())
    if program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full") is not None:
        schedule = program["device_schedule"]
        if (schedule.get("mode") != "bounded_resident_regions"
                or schedule.get("command_storage_policy") != "HOST_STAGED_SINGLE_REGION_COMMANDS"):
            raise ValueError("Retained original Full requires its bounded recording schedule")
    from native_engine.original_bounded_state_transfer import SELECTION as BOUNDED_STATE_TRANSFER
    from native_engine.original_optimizer_loader import original_scope
    from native_engine.recorded_command_reservation import CONTRACT as COMMAND_RETRY
    from native_engine.structural import read

    command_reservation_retry = (observed_workspace_retry is not None
                                 and read(observed_workspace_retry["path"]).get("contract") == COMMAND_RETRY)
    verified_workspace_replay = (observed_workspace_retry is not None and not command_reservation_retry and
                                 "experimental_compiled_workspace_offsets" not in program)
    recording_retirement_rebind = False
    if verified_workspace_replay:
        from native_engine.recording_retirement import uses_recording_retirement

        recording_retirement_rebind = uses_recording_retirement(observed_workspace_retry)
        verified_workspace_replay = not recording_retirement_rebind
    bounded_workspace_rebind = (observed_workspace_retry is not None and not verified_workspace_replay
                                and not recording_retirement_rebind and BOUNDED_STATE_TRANSFER in program)
    if observed_workspace_retry is not None and not (verified_workspace_replay or recording_retirement_rebind
                                                      or command_reservation_retry):
        from native_engine.interval_workspace import bind_observed_workspace_retry
        if not bounded_workspace_rebind:
            with original_scope(program.get("original_optimizer_resources")):
                bind_observed_workspace_retry(program, template_identity, observed_workspace_retry)
    if 'experimental_source_exact_RMS_row_replicas' in program and compiler_probe_steps is not None:
        if type(compiler_probe_steps) is not int or compiler_probe_steps != steps:
            raise ValueError('RMS compiler verification must use the actual saved Source probe')
        program['native_RMS_replica_source_transport_probe'] = dict(
            contract='DISCARDED_SOURCE_TRANSPORT_VERIFICATION_V1', steps=steps,
            source=program['source_compilation_capture'])
    if 'source_evolving_module_input'in program:
        from .native_module_inputs import validate_document
        proof=program['source_evolving_module_input']
        if (proof.get('contract')!='SOURCE_EVOLVING_MODULE_INPUT_V1'
                or proof.get('original_ID_conversion_and_module_math_preserved')is not True
                or proof.get('generated_lookup_sources')is not False
                or proof.get('HOST_lookup_or_cached_hidden_input')is not False
                or 'experimental_device_frozen_lookup'in program):
            raise ValueError('Native source module input cannot use a frozen or cached hidden producer')
        receipt=Path(proof['binding']['path']).resolve(strict=True)
        raw=receipt.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=proof['binding']['sha256']:
            raise ValueError('Native evolving module input receipt changed')
        proof['validated_document']=validate_document(json.loads(raw))
    if input_window_size is not None:
        if type(input_window_size)is not int or not 1<=input_window_size<=1024:
            raise ValueError('Native input window needs an explicit positive bounded slot count')
        program['public_input_transport']=dict(
            contract='BOUNDED_SOURCE_TYPED_INPUT_IO_V1',window_size=input_window_size,
            original_logical_provider_ABI=2,original_source_and_RNG_unchanged=True,
            explicit_completed_update_input_IO=True,
            unrestricted_streaming=False,new_device_qualification=False)
    qualification_only = {}
    for name in ("experimental_terminal_state_reference", "experimental_terminal_state_references",
                 "experimental_clean_step_timing"):
        if name in program:
            qualification_only[name] = program.pop(name)
    for name in ("prior_qualified_forward_words", "existing_native_loss_words"):
        if name in program["experimental_owned_forward"]:
            qualification_only[name] = program["experimental_owned_forward"].pop(name)
    program["experimental_owned_forward"]["training_steps"] = steps
    original_ordinal = (training_input_metadata or {}).get("original_prelaunch_ordinal")
    if original_ordinal is not None:
        from native_engine.original_ordinal_prelaunch import selection

        expected = selection(program, steps=steps,
                             save_strategy=training_input_metadata["checkpoint_policy"]["strategy"])
        if original_ordinal != expected or input_window_size is not None:
            raise ValueError("Original prelaunch ordinal receipt differs from the selected program")
        program.pop("experimental_device_original_ordinal_rng")
        program.pop("public_input_transport", None)
        program["original_prelaunch_ordinal"] = original_ordinal
    from .native_checkpoint_policy import bind_direct_checkpoint_owners, checkpoint_schedule
    typed_terminal = "public_typed_optimizer_terminal_owners" in program
    if direct is not None and not typed_terminal and (direct_short or direct["period"] > 1
            or policy is not None and policy["strategy"] != "none"):
        bind_direct_checkpoint_owners(program)
    if typed_terminal:
        from .native_typed_terminal_program import bind_typed_terminal_owners
        bind_typed_terminal_owners(program, steps=steps)
    saves=checkpoint_schedule(program,training_input_metadata,steps=steps)
    if saves is not None and saves['events']:
        program['checkpoint_schedule']=saves
    if direct is not None and "original_source_completion_retention" in program:
        from native_engine.preparation_lifetimes import recorded_completion_contract

        if (steps < direct["prefix"] + direct["period"]
                or program["device_schedule"]["mode"] != "full_step_resident"
                or any(key in program for key in ("checkpoint_schedule", "evaluation_schedule",
                                                  "terminal_evaluation", "public_input_transport"))):
            # Early terminal observations require their original live snapshots.
            program.pop("original_source_completion_retention")
        elif recorded_completion_contract(program) != program["original_source_completion_retention"]:
            raise ValueError("Compiled recorded completion lost its verified fixed point")
    if 'evaluation_schedule'in program:
        from .native_evaluation_schedule import CONTRACT,bind_runtime_events
        from .native_evaluation import verify_evaluation_tape
        if training_input_metadata is not None:program=bind_runtime_events(program,training_input_metadata)
        evaluation=program['evaluation_schedule']
        if (evaluation['contract']!=CONTRACT or evaluation.get('runtime_optimizer_steps',evaluation['source_training_steps'])!=steps
                or evaluation['optimizer_updates']!=0 or evaluation['training_RNG_advances']!=0):
            raise ValueError('Evaluation events need their exact witnessed Source update schedule')
        if evaluation_inputs is None:
            raise ValueError('Evaluation events need actual separately prepared held-out inputs')
        document=verify_evaluation_tape(evaluation_inputs,program)
        for row,supplied in zip(evaluation['events'],document['events'],strict=True):
            for frame,actual in zip(row['frames'],supplied['frames'],strict=True):
                frame.update(input_tape=actual['input_tape'],supervised_tokens=actual['supervised_tokens'])
        evaluation['actual_input_tape']=dict(evaluation_inputs)
    if 'terminal_evaluation'in program:
        evaluation=program['terminal_evaluation']
        if (evaluation.get('optimizer_updates')!=0 or (not direct_evaluation
                and (evaluation.get('contract')!='SOURCE_TERMINAL_FORWARD_ONLY_EVALUATION_V1'
                     or evaluation.get('final_generation_bindings_are_full_source_tail_frontier')is not True))):
            raise ValueError('Native evaluation needs its original read-only source schedule')
        schedule=program['variant_schedule'];startup=schedule['startup']
        recording_boundary = steps
        if direct_evaluation and "periodic_policy" in evaluation:
            if input_window_size is not None:
                raise ValueError("Periodic Resident evaluation requires a finite device input tape")
            from native_engine.direct_evaluation import bind_periodic_events, evaluation_recordings

            resume_micro = program.get("resume_identity", {}).get("initial_micro_step")
            evaluation["events"] = bind_periodic_events(evaluation, training_input_metadata,
                steps=steps, initial=program.get("initial_optimizer_step", 0), prefix=len(startup)+1,
                cycle=schedule["cycle"], accumulation=program.get("gradient_accumulation_steps", 1),
                resume_micro=resume_micro)
            recording_boundary = evaluation["events"][-1]["after_local_updates"]
            if saves is not None and saves["events"]:
                by_update = {event["after_local_updates"]: event for event in saves["events"]}
                recordings = evaluation_recordings(evaluation)
                for event in evaluation["events"]:
                    checkpoint = by_update.get(event["after_local_updates"])
                    if checkpoint is None:
                        continue
                    body = event.get("entry_body", evaluation["entry_body"])
                    if (checkpoint["absolute_optimizer_step"] != event["absolute_optimizer_step"]
                            or checkpoint["absolute_micro_step"] != event["absolute_micro_step"]
                            or checkpoint["body"] != body
                            or checkpoint["state_label"] != recordings[body]["optimizer_state_cell"]):
                        raise ValueError("Coincident Native checkpoint and evaluation disagree on the committed state")
        if recording_boundary == 0:
            block = "initialization"; entry = []
        elif recording_boundary == 1:
            block='first';entry=schedule['startup_final_bindings_by_step']['1']
        elif recording_boundary <= len(startup) + 1:
            block = startup[recording_boundary - 2]['block']
            entry = schedule['startup_final_bindings_by_step'][str(recording_boundary)]
        else:
            selected = schedule['cycle'][(recording_boundary - len(startup) - 2) % len(schedule['cycle'])]
            block=selected['block'];entry=selected['final_bindings']
        if direct_evaluation and evaluation["entry_body"] != block:
            raise ValueError("Held-out recording differs from the compiled optimizer window")
        evaluation.update(after_optimizer_steps=recording_boundary,entry_body=block,entry_bindings=entry)
        if evaluation_inputs is not None:
            from .native_evaluation import verify_evaluation_tape
            document=verify_evaluation_tape(evaluation_inputs,program)
            for row,supplied in zip(evaluation['frames'],document['frames'],strict=True):
                row.update(input_tape=supplied['input_tape'],supervised_tokens=supplied['supervised_tokens'])
            evaluation['actual_input_tape']=dict(evaluation_inputs)
        elif not all('input_tape'in frame for frame in evaluation['frames']):
            raise ValueError('Native evaluation requires actual separately prepared held-out inputs')
    if not typed_terminal and "public_optimizer_terminal_owners" in program:
        ownership = program["public_optimizer_terminal_owners"]
        if (ownership["contract"] != "SOURCE_FINAL_EXPORT_PARALLEL_PHI_OWNER_BY_BLOCK_V1"
                or ownership["source_final_bindings_preserved"] is not True):
            raise ValueError("Native terminal state generation has no source binding")
        schedule = program["variant_schedule"]
        startup = schedule["startup"]
        if steps == 1:
            block = "first"
        elif steps <= len(startup) + 1:
            block = startup[steps - 2]["block"]
        else:
            block = schedule["cycle"][(steps - len(startup) - 2) % len(schedule["cycle"])]["block"]
        program["experimental_owned_forward"]["final_optimizer_state_cells"] = [ownership["owners"][block]]
    program["public_training_contract"] = {
        "contract": "PREPARED_NATIVE_PUBLIC_TRAINING_V1", "export_terminal_state": True,
        "template": {"path": str(source), "sha256": template_identity["sha256"]},
        "qualification_observations_are_not_required_training_inputs": True,
        "historical_qualification_program_unchanged": True,
        "profile_phases": bool(profile_phases),
        "new_independent_numerical_or_physical_acceptance": False,
    }
    if direct_short or 'geometry_variants' in program or 'input_window_variants' in program or 'source_execution_variants'in program:
        schedule = program['variant_schedule']
        bodies = ['first'] + [row['block'] for row in schedule['startup'] + schedule['cycle']]
        if steps < len(bodies):
            # Omit unreachable preparation bodies. Every executed body and its
            # terminal-state binding still comes from the complete exact source
            # schedule. Never fabricate unused inputs with another B/S shape.
            if 'public_optimizer_terminal_owners' not in program and not typed_terminal:
                raise ValueError('Short Native geometry invocation needs source-proven terminal owners')
            program['public_short_geometry_invocation'] = dict(
                contract='EXACT_SOURCE_PREFIX_WITH_UNREACHABLE_PROTOTYPES_OMITTED_V1',
                complete_source_bodies=bodies, prepared_source_bodies=bodies[:steps],
                actual_updates=steps, source_schedule_and_carry_proof_unchanged=True,
                inactive_input_frames_fabricated=False)
            if steps == 1 and 'experimental_epoch_disjoint_reset_targets' in program:
                policy = program['experimental_epoch_disjoint_reset_targets']
                if policy['cycle_block'] not in bodies[1:]:
                    raise ValueError('Epoch-reset ownership does not belong to an unreachable recurrent body')
                # The first body still uses its original typed uploads and
                # optimizer owner. The recurrent target donation is a runtime
                # protocol requiring a second recorded body, absent here.
                del program['experimental_epoch_disjoint_reset_targets']
                program.pop('experimental_compact_source_identity_resets',None)
    if committed_progress is not None:
        from .native_progress import progress_configuration
        checked=progress_configuration(output=Path(output).parent,
            initial=program.get('initial_optimizer_step',0),steps=steps,
            total=committed_progress['total_optimizer_steps'],logging_steps=committed_progress['logging_steps'])
        if checked!=committed_progress:
            raise ValueError('Native progress observation changed its actual invocation/output identity')
        program['public_committed_progress']=checked
    else:
        program.pop('public_committed_progress',None)
    if benchmark_host_cpu is not None:
        if (type(benchmark_host_cpu) is not int
                or benchmark_host_cpu not in os.sched_getaffinity(0)
                or steps != 24 or profile_phases or audit_initial_state or audit_first_gradient
                or any(key in program for key in ("public_input_transport", "checkpoint_schedule",
                    "evaluation_schedule", "terminal_evaluation", "public_committed_progress"))):
            raise ValueError("Original 4+20 benchmark requires an isolated 24-update timing invocation")
        program["experimental_clean_step_timing"] = dict(
            contract="FOUR_WARMUP_TWENTY_MEASURED_DEVICE_BOUNDARIES_V1",
            warmup_steps=4, measured_steps=20, selected_host_cpu=benchmark_host_cpu,
            split_after_four_warmup_updates=True, detailed_phase_and_module_probes_suppressed=True)
    if audit_first_gradient:
        from .native_first_gradient_audit import bind_first_gradient_audit
        bind_first_gradient_audit(program)
    elif 'source_first_gradient_observation'in program:
        raise ValueError('This template contains explicit first-gradient diagnostic Source boundaries; request its matching audit profile')
    if audit_initial_state:
        from .native_initial_audit import bind_initial_state_audit
        bind_initial_state_audit(program)
    from native_engine.final_domain_preparation import bind_invocation as bind_final_domain
    from native_engine.memory_policy import bind_command_reservation
    from native_engine.original_bounded_state_transfer import bind_invocation as bind_bounded_phi

    program = bind_final_domain(program)
    program = bind_command_reservation(program)
    program = bind_bounded_phi(program)
    if bounded_workspace_rebind:
        with original_scope(program.get("original_optimizer_resources")):
            bind_observed_workspace_retry(program, template_identity, observed_workspace_retry)
    output = Path(output).absolute()
    bind_invocation(original, program, directory=output.parent / "original-frozen-lookup",
                    profile=frozen_lookup_profile)
    if verified_workspace_replay:
        from native_engine.verified_workspace_replay import bind

        with original_scope(program.get("original_optimizer_resources")):
            bind(program, template_identity, observed_workspace_retry)
    if direct is not None:
        from native_engine.preparation_lifetimes import encode_direct_lifetimes

        program = encode_direct_lifetimes(program)
        del original
    if direct is not None and compiler_probe_steps is None:
        from native_engine.stock_metadata_workspace import FIELD, bind_finite_metadata_lifetimes
        from native_engine.stock_metadata_workspace import select as select_metadata_workspace

        with original_scope(program.get("original_optimizer_resources")):
            metadata_workspace = select_metadata_workspace(program, complete=True,
                sdk_libraries=(runtime_contract or {}).get("sdk_libraries"))
        if metadata_workspace is not None:
            from .native_literal_constants import cached_host_literal_functions

            metadata_workspace["cached_HOST_literal_functions"] = cached_host_literal_functions(program)
            program[FIELD] = metadata_workspace
            program = bind_finite_metadata_lifetimes(program)
    if recording_retirement_rebind:
        from native_engine.recording_retirement import bind as bind_recording_retirement

        # The failed recording contains the stock workspace and its finite lifetimes.
        with original_scope(program.get("original_optimizer_resources")):
            program = bind_recording_retirement(program, template_identity, observed_workspace_retry)
    format_options = dict(separators=(",", ":")) if direct is not None else dict(indent=2)
    if command_reservation_retry:
        from native_engine.recorded_command_reservation import bind as bind_recorded_command_reservation

        def program_fingerprint(candidate):
            encoded = (json.dumps(candidate, sort_keys=True, **format_options) + "\n").encode()
            return hashlib.sha256(encoded).hexdigest()

        bind_recorded_command_reservation(program, template_identity, observed_workspace_retry,
            program_fingerprint, runtime_contract=runtime_contract)
    encoded = (json.dumps(program, sort_keys=True, **format_options) + "\n").encode()
    # A preparation failure cannot overwrite an accepted plan or partial run.
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return {
        "path": str(output), "sha256": hashlib.sha256(encoded).hexdigest(),
        "template": dict(template_identity), "steps": steps,
        "qualification_only_observations": qualification_only,
        "numerical_instruction_or_initializer_or_state_binding_changes": False,
    }
