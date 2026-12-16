"""Reuse complete, measured Native allocation lifetimes on an observed invocation."""

import re
from pathlib import Path

from .compiler import save
from .segmented_workspace import reproject_original_intervals, verify_segmented_plan
from .structural import pin, read


CONTRACT = 'SOURCE_VERIFIED_FULL_BODY_ALLOCATION_REPLAY_V1'
OFFSETS = 'experimental_compiled_workspace_offsets'


def _checked(item):
    if pin(item['path']) != item:
        raise ValueError('Verified workspace replay dependency changed')
    return read(item['path'])


def _requests(receipts):
    # Root number and address are physical coordinates. Everything else must
    # match, including logical owner, allocation generation and retirement epoch.
    return [(*row[:7], *row[8:11], *row[12:]) for row in receipts]


def project(template, runtime, witness, failure, snapshot):
    """Project the complete Source-matched recording into the actual failed roots."""
    before = witness['prepared_program_worker']
    after = failure['prepared_program_worker']
    if (before['runtime'] != runtime or after['runtime'] != runtime
            or before['program']['template'] != template or after['program']['template'] != template
            or witness['worker_status'] != 'completed' or witness['device_closed'] is not True
            or witness['whole_invocation_device_owned_without_HOST_IO'] is not True
            or failure['status'] != 'FAILED'
            or failure['device_close_failure_owners_quarantined'] is not False
            or not before['program']['steps'] < after['program']['steps']):
        return None
    prefix = 'OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;'
    if not failure.get('error', '').startswith(prefix):
        return None
    fields = {key: int(value) for key, value in re.findall(r';([a-z_]+)=(\d+)', failure['error'])}
    required = fields['requested_aligned_per_bank']
    if not fields['largest_free_per_bank'] < required <= fields['free_per_bank']:
        return None
    complete = witness['physical_workspace']
    rows = complete['allocation_receipts']
    observed = snapshot['allocation_receipts']
    roots = complete['physical_segments_base_and_per_bank_bytes']
    target = snapshot['physical_segments_base_and_per_bank_bytes']
    if (len(roots) < 2 or len(roots) != len(target) or len(target) != fields['segments']
            or sum(size for _, size in target) != fields['reserved_per_bank']
            or snapshot['receipt_scope'] != complete['receipt_scope']
            or snapshot['allocation_receipt_blocks'] != complete['allocation_receipt_blocks']
            or not 0 < len(observed) < len(rows)
            or _requests(rows[:len(observed)]) != _requests(observed)):
        return None
    failed = rows[len(observed)]
    if (failed[0] != 0 or failed[8] != required or failed[10] != fields['alignment']
            or failed[6] != snapshot['SDK_allocations_routed'] + 1):
        return None
    last_at = max(i for i, row in enumerate(rows) if row[0] == 0)
    last = rows[last_at]
    request = dict(bytes_per_bank=last[8], alignment=last[10])
    original = dict(contract='SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1',
        segments_per_bank=[size for _, size in roots], source_snapshot=failure['allocator_failure_snapshot'],
        exact_SDK_free_sequence_retained=True, unknown_future_requests='ORIGINAL_HIGH_BEST_FIT',
        requests=[dict(generation=row[6], bytes_per_bank=row[8], alignment=row[10],
                       segment=row[11], offset_per_bank=row[7]-roots[row[11]][0])
                  for row in rows if row[0] == 0])
    if len(original['requests']) != complete['SDK_allocations_routed']:
        return None
    scope = dict(complete, allocation_receipts=rows[:last_at],
                 SDK_allocations_routed=len(original['requests'])-1)
    verify_segmented_plan(scope, original, request)
    measured = dict(scope, physical_segments_base_and_per_bank_bytes=target)
    placement = reproject_original_intervals(measured, request, original)
    if placement is None:
        return None
    checked = verify_segmented_plan(measured, placement, request)
    return placement, dict(independent_interval_check=checked, exact_measured_prefix=len(observed))


def _whole_probe(template, proof, failed_execution):
    transport = _checked(proof)
    execution = transport['execution']
    if (transport['status'] != 'SOURCE_TO_NATIVE_COMPILER_TRANSPORT_EXACT'
            or transport['all_losses_signed_words_exact'] is not True
            or transport['signed_zero_and_padding_included'] is not True
            or transport['all_physical_terminal_bytes_exact'] <= 0
            or execution['all_evolving_updates_complete'] is not True
            or execution['fallback'] is not None or execution['program']['template'] != template):
        return None
    if execution['runtime'] != failed_execution['prepared_program_worker']['runtime']:
        return None
    source = Path(execution['program']['path'])
    if pin(source)['sha256'] != execution['program']['sha256']:
        raise ValueError('Verified workspace replay lost the exact Source transport program')
    report = source.parent / 'execution/native_program_metrics.json'
    probe = read(report)
    if (probe['prepared_program_worker']['program'] != execution['program']
            or probe['model_training_steps'] != transport['evolving_steps']):
        raise ValueError('Verified workspace replay found a different compiler probe')
    return pin(report), probe


def _verify_roots(program, log, snapshot, *, metadata=False):
    from .interval_workspace import _observed_invocation_roots

    if pin(log['path']) != log:
        raise ValueError('Full workspace replay changed the runtime reservation log')
    roots = snapshot['physical_segments_base_and_per_bank_bytes']
    if _observed_invocation_roots(program, log['path'], roots, metadata=metadata) != roots:
        raise ValueError('Full workspace replay disagrees with the measured reservations')


def prepare(manifest, *, template, job, output, retained_output):
    """Select a whole-body placement only after a measured pre-update stop."""
    if not manifest or manifest.get('execution_scope') != 'full_step_resident':
        return None
    transport = manifest.get('source_transport_validation')
    if transport is None:
        return None
    path = output / 'execution/native_program_metrics.json'
    words = path.with_name('NATIVE_STEP_WORDS.bin')
    if (not path.is_file() or not words.is_file() or words.stat().st_size
            or any((output / name).exists() for name in ('training_metrics.json', 'checkpoints', 'adapter'))):
        return None
    failure = read(path)
    if (failure.get('compile_load_failure') is not None
            or 'allocator_failure_snapshot' not in failure or 'prepared_program_worker' not in failure):
        return None
    request = read(job / 'request.json')
    supervisor = read(job / 'supervision.json')
    if (supervisor['returncode'] <= 0 or supervisor['safety_event'] is not None
            or supervisor['device'] != request['context']['device']
            or request['output'] != str(output)):
        return None
    probe = _whole_probe(template, transport, failure)
    if probe is None:
        return None
    probe_pin, witness = probe
    snapshot = _checked(failure['allocator_failure_snapshot'])
    result = project(template, manifest['runtime'], witness, failure, snapshot)
    if result is None:
        return None
    placement, proof = result
    prepared = output / 'PROGRAM.json'
    identity = pin(prepared)
    expected = failure['prepared_program_worker']['program']
    if identity['path'] != expected['path'] or identity['sha256'] != expected['sha256']:
        raise ValueError('Full workspace completion cannot use a different prepared program')
    log = pin(job / 'runtime.log')
    _verify_roots(_checked(identity), log, snapshot)
    stage = job / 'verified-workspace-replay'
    stage.mkdir()
    plan = stage / 'OFFSET_PLAN.json'
    # The original directory moves atomically before the next worker opens.
    placement['source_snapshot'] = dict(failure['allocator_failure_snapshot'],
        path=str(retained_output / 'execution/ALLOCATION_FAILURE_SNAPSHOT.json'))
    save(plan, placement)
    receipt = stage / 'RETRY.json'
    save(receipt, dict(contract=CONTRACT, template=template, runtime=manifest['runtime'],
        transport=transport, witness=probe_pin,
        original_request=pin(job / 'request.json'), original_supervision=pin(job / 'supervision.json'),
        observed_runtime_log=log,
        failed_program=dict(identity, path=str(retained_output / prepared.name)),
        failed_execution=dict(pin(path), path=str(retained_output / 'execution' / path.name)),
        empty_observation=dict(pin(words), path=str(retained_output / 'execution' / words.name)),
        new_plan=pin(plan), **proof))
    return pin(receipt)


def bind(program, template, identity):
    """Independently replay the original physical planner on the sealed evidence."""
    receipt = _checked(identity)
    before = _checked(receipt['failed_program'])
    failure = _checked(receipt['failed_execution'])
    words = receipt['empty_observation']
    supervisor = _checked(receipt['original_supervision'])
    expected = failure['prepared_program_worker']['program']
    if (receipt['contract'] != CONTRACT or OFFSETS in program or receipt['template'] != template
            or receipt['failed_program']['sha256'] != expected['sha256'] or before != program
            or pin(words['path']) != words or Path(words['path']).stat().st_size
            or supervisor['returncode'] <= 0 or supervisor['safety_event'] is not None):
        raise ValueError('Full workspace replay changed the invocation or follows actual updates')
    probe = _whole_probe(template, receipt['transport'], failure)
    if probe is None or probe[0] != receipt['witness']:
        raise ValueError('Full workspace replay lost its verified short run')
    plan = _checked(receipt['new_plan'])
    snapshot_pin = plan['source_snapshot']
    if snapshot_pin['sha256'] != failure['allocator_failure_snapshot']['sha256']:
        raise ValueError('Full workspace replay changed the measured allocator evidence')
    snapshot = _checked(snapshot_pin)
    _verify_roots(program, receipt['observed_runtime_log'], snapshot)
    result = project(template, receipt['runtime'], probe[1], failure, snapshot)
    if result is None:
        raise ValueError('Full workspace plan cannot be reproduced')
    placement, proof = result
    placement['source_snapshot'] = snapshot_pin
    if plan != placement or any(receipt[key] != value for key, value in proof.items()):
        raise ValueError('Full workspace replay disagrees with the original physical planner')
    program[OFFSETS] = dict(contract='SOURCE_BOUND_FIXED_OFFSETS_ONLY_V1',
        offset_plan=receipt['new_plan'], no_lifetime_alias_math_or_capacity_change=True,
        planned_requests=len(plan['requests']))
    program['observed_workspace_retry'] = identity
