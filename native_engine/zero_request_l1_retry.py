"""Restore the original Small-L1 guards after an observed zero-request conflict."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .deferred_phi_reservation import plan_retained_deferred_phi
from .private_l1_preparation import bind_original_small_guards, prepare
from .structural import pin, read


def _observed_zero_requests(program, failure, worker_log):
    policy = program.get('experimental_adaptive_L1_workspace', {})
    if (not policy.get('observe_zero_request_ownership') or program.get('trace_replay') is not False
            or failure.get('status') != 'FAILED'
            or failure.get('device_close_failure_owners_quarantined') is not False
            or failure.get('error') != 'private L1 root conflicts with known whole-program CB frontier'
            or worker_log is None):
        return None
    if pin(worker_log['path']) != worker_log:
        raise ValueError('Native L1 failure log changed')
    lines = Path(worker_log['path']).read_text().splitlines()
    prefix = 'PRIVATE_L1_PREPARATION_REQUESTS '
    rows = [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]
    if len(rows) != 1 or not any(line.startswith('PRELAUNCH_MEMORY ') for line in lines):
        return None
    requests, = rows
    keys = ('requests', 'observed_L1_SMALL_requests', 'peak_rounded4096_bytes_per_core',
            'current_rounded4096_bytes_per_core', 'maximum_rounded4096_request_per_core')
    if any(requests.get(key) != 0 for key in keys):
        return None
    return requests


def _prepare_resource(program, directory):
    candidate = dict(program)
    del candidate['experimental_adaptive_L1_workspace']
    candidate['experimental_private_L1_workspace'] = prepare(candidate, directory=directory)
    return candidate


def _guard_authorities():
    resources = Path(__file__).parent/'resources'
    scope, = (row['small_L1_guard_proof'] for row in read(resources/'original-packed-reader-scopes.json')
              if 'small_L1_guard_proof' in row)
    return {name: dict(identity, path=str(resources/'private_l1'/identity['path']))
            for name, identity in scope.items()}


def _workspace_dependencies(log, authorities, policy, deferred):
    resource = read(policy['source_resource_report']['path'])
    dependencies = [log, *authorities.values(), policy['source_program'], policy['source_resource_report'],
                    resource['reused_physical_address_authority'], *resource['original_SDK_accounting_sources_unchanged']]
    if deferred is not None:
        dependencies.extend([deferred['retained_scope'], *deferred['original_implementations']])
    return dependencies


def _same_pinned_file(before, current):
    return (before['sha256'] == current['sha256']
            and pin(before['path']) == before and pin(current['path']) == current)


def original_zero_request_l1_retry(program, failure, worker_log, directory):
    observed = _observed_zero_requests(program, failure, worker_log)
    if observed is None:
        return None
    directory = Path(directory)
    directory.mkdir()
    candidate = _prepare_resource(program, directory/'source-resource')
    authorities = _guard_authorities()
    candidate = bind_original_small_guards(candidate, authorities, directory=directory/'original-guards',
                                           observed_normal_pool_conflict=True)
    policy = candidate['experimental_private_L1_workspace']
    candidate, deferred = plan_retained_deferred_phi(candidate, worker_log)
    receipt = dict(source=pin(__file__), worker_log=worker_log, observed_preparation_requests=observed,
                   authorities=authorities, placed_policy=policy,
                   workspace_dependencies=_workspace_dependencies(worker_log, authorities, policy, deferred))
    if deferred is not None:
        receipt['retained_deferred_phi'] = deferred
    return candidate, receipt


def replay_zero_request_l1_retry(prior, failure, receipt):
    log = receipt['worker_log']
    observed = _observed_zero_requests(prior, failure, log)
    current = _guard_authorities()
    authorities = receipt['authorities']
    if (observed is None or observed != receipt['observed_preparation_requests']
            or authorities.keys() != current.keys()
            or not all(_same_pinned_file(item, current[key]) for key, item in authorities.items())):
        raise ValueError('Original zero-request L1 proof changed')
    saved = receipt['placed_policy']
    for key in ('source_program','source_resource_report'):
        if pin(saved[key]['path']) != saved[key]:
            raise ValueError('Original Small-L1 preparation dependency changed')
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        candidate = _prepare_resource(prior, directory/'source-resource')
        policy = candidate['experimental_private_L1_workspace']
        actual_report = read(policy['source_resource_report']['path'])
        saved_report = read(saved['source_resource_report']['path'])
        geometry = 'reused_physical_address_authority'
        if not _same_pinned_file(saved_report[geometry], actual_report[geometry]):
            raise ValueError('Original Small-L1 geometry authority changed')
        actual_report[geometry] = saved_report[geometry]
        if (policy['source_program']['sha256'] != saved['source_program']['sha256']
                or actual_report.pop('program') != policy['source_program']
                or saved_report.pop('program') != saved['source_program']
                or actual_report != saved_report):
            raise ValueError('Original Small-L1 source CB frontier changed')
        policy.update(source_program=saved['source_program'], source_resource_report=saved['source_resource_report'])
        if policy != saved:
            raise ValueError('Original Small-L1 placement proof changed')
        candidate = bind_original_small_guards(candidate, authorities, directory=directory/'original-guards',
                                               observed_normal_pool_conflict=True)
        candidate, deferred = plan_retained_deferred_phi(candidate, log)
        if (receipt.get('retained_deferred_phi') != deferred
                or receipt['workspace_dependencies'] != _workspace_dependencies(log, authorities, policy, deferred)):
            raise ValueError('Original Small-L1 lifetime proof changed')
    return candidate, receipt
