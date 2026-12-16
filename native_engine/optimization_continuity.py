"""Verify original pass composition without inventing numerical owner rules.

The original preparers re-establish their own value/effect/negative proofs.
Their resulting binary images and runtime program must reproduce exactly.
The existing Source creator/ABI guard then verifies the unchanged input to
that composition. This is compiler integrity, not independent qualification.
"""
from copy import deepcopy
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


def _digest(path):
    with Path(path).open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _checked(item):
    if _digest(item['path'])!=item['sha256']:
        raise ValueError('Original optimization artifact changed: '+item['path'])
    return _read(item['path'])


def _canonical(value):
    # Preserve signed zero. Literal binary hashes separately bind encoded
    # scalar bits, including payloads absent from the SDK metadata view.
    return json.dumps(value,sort_keys=True,separators=(',',':'))


def _projection(program):
    result=deepcopy(program)
    result.pop('original_optimization_composition',None)
    if 'experimental_shared_backward_reuse'in result:
        result['experimental_shared_backward_reuse'].pop('proof',None)
    for module in result['modules']:
        if _digest(module['image']['path'])!=module['image']['sha256']:
            raise ValueError('Original optimization binary changed')
        module['image']={key:value for key,value in module['image'].items()if key!='path'}
        metadata=_checked(module['metadata'])
        module['metadata']=dict(schema_hash=metadata['schema_hash'],programs=metadata['programs'])
    owner = result.get('experimental_owned_forward')
    if owner is not None:
        owner['phase_plan'] = _relocated_file_identity(owner['phase_plan'])
    prefix = result.get('experimental_device_prefix_initializers', {})
    for module in prefix.get('modules', ()):
        for field in ('image', 'metadata'):
            module[field] = _relocated_file_identity(module[field])
    return _canonical(result)


def _relocated_file_identity(item):
    """Independently prepared artifacts may live in different directories."""
    if _digest(item['path']) != item['sha256']:
        raise ValueError('Original relocated preparation artifact changed: '+item['path'])
    return {key: value for key, value in item.items() if key != 'path'}


def _verify_recorded_retirement(final, emitted):
    scope = emitted.get('original_normalized_padded_identity_reset_scope', {})
    authority = scope.get('original_recorded_owner_retirement')
    preparation = final.get('experimental_compile_load_lifetimes', {})
    if (authority is None or emitted['owner_completion_retirement']['points']
            or preparation.get('contract') != 'COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1'
            or preparation.get('genuine_CQ_completion_before_release') is not True
            or preparation.get('initial_snapshot_and_all_opaque_cache_pins_still_owned') is not True):
        return False
    evidence = _checked(authority)
    if (evidence.get('inverse_owner_policy_only_exact') is not True
            or evidence.get('no_alias_or_readonly_credit') is not True):
        return False
    if 'bounded_initialization_retirement_contract' in preparation:
        from .bounded_initialization import CONTRACT, ORIGINAL_PENDING_BACKING_TARGET, transform
        from .original_compile_load_preparation import bind_initialization_observers, compile_stock_lifetimes

        if preparation['bounded_initialization_retirement_contract'] != CONTRACT:
            return False
        backing = scope.get('original_initializer_backing', {})
        backing_authority = backing.get('original_authority')
        if backing_authority is not None and _digest(backing_authority['path']) != backing_authority['sha256']:
            return False
        target = backing.get('target_pending_backing_bytes', ORIGINAL_PENDING_BACKING_TARGET)
        if type(target) is not int or target <= 0:
            return False
        # Recorded execution uses the stock lifetimes before HOST-only startup
        # cuts are added. Replay both stages against the actual linked graph.
        stock_input = dict(final, owner_completion_retirement=emitted['owner_completion_retirement'])
        stock = compile_stock_lifetimes(stock_input, phase_plan=final['experimental_owned_forward']['phase_plan'])
        bind_initialization_observers(stock_input, stock)
        replayed, _ = transform(dict(final, experimental_compile_load_lifetimes=stock), target)
        if _canonical(replayed) != _canonical(final):
            return False
        preparation = stock
    expected = dict(preparation['owner_policy'])
    expected.pop('preparation_only', None)
    expected.update(recorded_execution_candidate=True,
        ordered_retirement_mechanism='EXISTING_SINGLE_CQ_SERIAL_PROGRAM_ORDER;NO_HOST_FINISH_DURING_LAUNCH')
    if _canonical(final['owner_completion_retirement']) != _canonical(expected):
        return False
    from .preparation_lifetimes import simulate
    simulation = dict(final)
    simulation.setdefault('pre_backward_completion_retirement', dict(points=[]))
    for steps in (5, 24):
        simulate(simulation, steps)
    return True


def _verify_layered_retirement(final, emitted):
    item = final.get('original_layered_owner_retirement')
    scope = final.get('original_private_L1_resource_scope', {})
    authority = scope.get('original_layered_owner_retirement')
    if item is None or authority is None or emitted['owner_completion_retirement']['points']:
        return False
    receipt = _checked(item)
    if receipt.get('original') != authority:
        return False
    from .layered_owner_retirement import plan

    parent = dict(final, owner_completion_retirement=emitted['owner_completion_retirement'])
    if 'pre_backward_completion_retirement' not in emitted:
        parent.pop('pre_backward_completion_retirement', None)
    else:
        parent['pre_backward_completion_retirement'] = emitted['pre_backward_completion_retirement']
    parent.pop('original_layered_owner_retirement')
    replayed, proof = plan(parent, authority=authority)
    replayed['original_layered_owner_retirement'] = item
    return _canonical(proof) == _canonical(receipt) and _canonical(replayed) == _canonical(final)


def _verify_dependency_pressure(final, emitted):
    """Replay the original dependency cuts on the finalized typed layouts."""
    scope = final.get('original_private_L1_resource_scope', {})
    authority = scope.get('original_dependency_pressure_authority')
    if authority is None:
        from .preparation_lifetimes import original_static_tile_pressure_scope
        tiled_scope = original_static_tile_pressure_scope(final)
        if tiled_scope is None:
            return False
        authority, interval = tiled_scope
    else:
        if ('original_epoch_disjoint_reset_policy_proof' not in final
                or not final.get('experimental_compact_source_identity_resets')):
            return False
        interval = _checked(authority)['interval_bytes']
    item = final['original_dependency_pressure_proof']
    receipt = _checked(item)
    if receipt.get('historical_authority') != authority:
        return False
    if interval != receipt.get('original_interval_bytes'):
        return False
    from .ownership import original_pressure_retirement_retry

    before = dict(final, owner_completion_retirement=emitted['owner_completion_retirement'])
    del before['original_dependency_pressure_proof']
    replay = original_pressure_retirement_retry(before, interval_bytes=interval)
    if replay is None:
        return False
    program, proof = replay
    program['original_dependency_pressure_proof'] = item
    return (_canonical(dict(historical_authority=authority, **proof)) == _canonical(receipt)
            and _canonical(program) == _canonical(final))


def _verify_output_still_selected(final,emitted):
    """Later selection may use only its existing qualified-variant verifier."""
    if 'original_finite_reset_owner_retirement' in final:
        from .ownership import prepare_finite_reset_retirement
        original_owners = dict(final, owner_completion_retirement=emitted['owner_completion_retirement'])
        del original_owners['original_finite_reset_owner_retirement']
        if _canonical(prepare_finite_reset_retirement(original_owners)) != _canonical(final):
            raise ValueError('Original finite reset retirement did not reproduce the selected owners')
        final = original_owners
    old={row['image']['binary_id']:row for row in emitted['modules']}
    current={row['image']['binary_id']:row for row in final['modules']}
    if len(old)!=len(emitted['modules'])or len(current)!=len(final['modules'])or old.keys()!=current.keys():
        raise ValueError('Original optimized module population changed')
    variants={row['binary_id']:row for row in final.get('qualified_kernel_variants',())}
    if len(variants)!=len(final.get('qualified_kernel_variants',())):
        raise ValueError('A later module has duplicate qualified variants')
    verified_replacements=0
    for bid,source in old.items():
        target=current[bid]
        for row in (source,target):
            if _digest(row['image']['path'])!=row['image']['sha256']:
                raise ValueError('Original optimized module bytes changed')
        if source['image']['sha256']==target['image']['sha256']:
            left,right=_checked(source['metadata']),_checked(target['metadata'])
            if _canonical(dict(schema_hash=left['schema_hash'],programs=left['programs']))!=_canonical(
                    dict(schema_hash=right['schema_hash'],programs=right['programs'])):
                raise ValueError('Original optimized module ABI/operations changed')
        else:
            record=variants.get(bid)
            if record is None or record['source_image']['sha256']!=source['image']['sha256']:
                raise ValueError('A later module replacement has no original qualified variant')
            from tt_finetune.runtime.native_kernel_variants import verify_qualified_kernel_variant
            verify_qualified_kernel_variant(target,source['image']['path'],record)
            verified_replacements+=1
    if verified_replacements and final.get('numerical_images_modified') is not True:
        raise ValueError('A verified kernel replacement must report modified images')
    has_layered_policy = 'original_layered_owner_retirement' in final
    if has_layered_policy and not _verify_layered_retirement(final, emitted):
        raise ValueError('Original Source layered retirement did not reproduce its exact policy')
    has_pressure_policy = 'original_dependency_pressure_proof' in final
    if has_pressure_policy and not _verify_dependency_pressure(final, emitted):
        raise ValueError('Original dependency pressure did not reproduce its exact policy')
    from .preparation_lifetimes import PAGED_RECORDED_OWNERS, verify_original_recorded_observer_ownership

    has_paged_observers = PAGED_RECORDED_OWNERS in final
    if has_paged_observers:
        verify_original_recorded_observer_ownership(final, emitted)
    for key,value in emitted.items():
        if key in ('modules','original_optimization_composition'):
            continue
        if (key=='numerical_images_modified' and value is False
                and final.get(key) is True and verified_replacements):
            # This flag belongs to the existing later kernel-variant pass.
            # Permit it only after every replacement passed that pass's
            # original source/interface/binary/schedule verifier above.
            continue
        if _canonical(final.get(key))==_canonical(value):
            continue
        if key=='owner_completion_retirement' and _verify_recorded_retirement(final, emitted):
            continue
        if key=='owner_completion_retirement' and (has_layered_policy or has_pressure_policy or has_paged_observers):
            continue
        if key=='initializers' and _verify_startup_literals(final, emitted):
            continue
        if key=='experimental_owned_forward':
            from .planning import restore_measured_command_reservation
            expected=dict(value)
            restore_measured_command_reservation(dict(final, experimental_owned_forward=expected))
            # Exact inverse for the one prelaunch reservation. All other
            # ownership, numerical and runtime fields must still match.
            if _canonical(final.get(key))==_canonical(expected):
                continue
        raise ValueError('Original optimized runtime field changed after preparation: '+key)


def _verify_startup_literals(final, emitted):
    recipe = final.get('HOST_literal_storage_recipe', {})
    if 'exact_current_source_proof' not in recipe:
        return False
    from .bounded_initialization import verify_original_startup_literals
    from .source_prefix_initialization import original_retained_decoder_scope

    if original_retained_decoder_scope(final) is None:
        return False
    return verify_original_startup_literals(final, emitted, _checked(recipe['exact_current_source_proof']))


_RETIREMENT_RETRIES = ('source-prefix', 'pressure', 'pre-backward', 'pressure-followup', 'dense',
                       'dense-refined', 'dense-refined-2', 'dense-refined-3', 'capacity-dependency')


def _replay_compact_initialization(prior, program, failure, receipt):
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy
    from math import prod

    from .source_prefix_initialization import (
        _first_use_shapes, bind_compact_prefixes, compact_initialization_boundary, compact_source_modules,
        compose_scoped_prefix_retirement, source_prefix_threshold,
    )

    trigger = compact_initialization_boundary(prior, failure)
    if trigger is None:
        raise ValueError('Original compact initialization has no physical staging boundary')
    boundary, origin, measured_threshold = trigger
    threshold = measured_threshold
    if 'measured_threshold_bytes' in receipt:
        threshold, retained = source_prefix_threshold(prior, measured_threshold)
        if (receipt['measured_threshold_bytes'] != measured_threshold
                or receipt['original_retained_decoder_prefix_authority'] != retained):
            raise ValueError('Original compact initialization changed its retained Source cohort')
    if receipt['failed_phase'] != failure['phase'] or receipt['actual_bank_boundary'] != boundary:
        raise ValueError('Original compact initialization changed its recorded allocation boundary')
    if receipt.get('staging_allocation_origin', 'tilize') != origin or receipt['threshold_bytes'] != threshold:
        raise ValueError('Original compact initialization changed its physical trigger')
    pressure = receipt.get("original_dependency_pressure_before_compact_placement")
    if pressure is not None:
        prior, recomputed = compose_scoped_prefix_retirement(prior, boundary, origin)
        if recomputed is None or _canonical(recomputed) != _canonical(pressure):
            raise ValueError("Original dependency cuts no longer compose with compact initialization")
        if recomputed["source"] not in receipt["original_implementation_sources"]:
            raise ValueError("Compact initialization did not bind its original owner planner")
    actual = compact_source_modules(program)
    builds = []
    for row in actual:
        shape = row['shape']
        dtype, width = {0: ('Float32', 4), 2: ('BFloat16', 2)}[row['dtype']]
        for key in ('image', 'metadata'):
            if _digest(row[key]['path']) != row[key]['sha256']:
                raise ValueError('Original compact initializer artifact changed')
        physical_bytes = prod(shape[:-2]) * ((shape[-2] + 31) // 32) * ((shape[-1] + 31) // 32) * 1024 * width
        builds.append(dict(shape=shape, dtype=dtype, physical_bytes=physical_bytes,
                           image=row['image'], metadata=row['metadata']))
    unused = receipt.get('unselected_prefix_modules', [])
    for row in unused:
        for key in ('image', 'metadata'):
            if _digest(row[key]['path']) != row[key]['sha256']:
                raise ValueError('Original excluded initializer artifact changed')
        builds.append(row)
    if receipt.get('workspace_dependencies', []) != [r[k] for r in unused for k in ('image', 'metadata')]:
        raise ValueError('Original excluded initializer representation changed')
    declared = {(tuple(row['shape']), row['dtype']) for row in builds}
    available = _first_use_shapes(prior, threshold)
    if len(declared) != len(builds) or not declared or declared != available:
        raise ValueError('Original compact initializer shapes differ from the Source binding')
    replayed, selected, rejected = bind_compact_prefixes(prior, builds, threshold)
    if replayed is None or rejected != receipt.get('incompatible_source_conversions', []):
        raise ValueError('Original compact initializer descriptor exclusion changed')
    replayed_used = {row['image']['sha256'] for row in compact_source_modules(replayed)}
    if {row['image']['sha256'] for row in unused} != {row['image']['sha256'] for row in builds} - replayed_used:
        raise ValueError('Original excluded initializer roster changed')
    calls = [dict(block=row['block'], event=row['event'], source_call=row['original_creator']['source_call'])
             for row in selected]
    if (calls != receipt['selected_source_calls'] or sum(row['logical_HOST_source_bytes'] for row in selected)
            != receipt['original_large_upload_requested_bytes']):
        raise ValueError('Original compact initializer no longer follows the same Source creators')
    metadata = {row['binary_id']: row['metadata'] for row in actual}
    for row in compact_source_modules(replayed):
        row['metadata'] = metadata[row['binary_id']]
    from .preparation_lifetimes import prefix_epoch_reset_targets

    epoch_key = 'experimental_epoch_disjoint_reset_targets'
    effective, epoch_projection = prefix_epoch_reset_targets(replayed, prior.get(epoch_key))
    if epoch_projection != receipt.get('prefix_epoch_reset_projection'):
        raise ValueError('Original compact initializer epoch reset ownership changed')
    if epoch_projection is not None:
        replayed[epoch_key] = effective
    with tempfile.TemporaryDirectory() as directory:
        policy = prepare_l1_policy(replayed, directory)
    expected = program['experimental_adaptive_L1_workspace']['source_resource_report']
    _checked(expected)
    if policy['source_resource_report']['sha256'] != expected['sha256']:
        raise ValueError('Original compact initializer changed its L1 resource plan')
    policy['source_resource_report'] = expected
    replayed['experimental_adaptive_L1_workspace'] = {**prior['experimental_adaptive_L1_workspace'], **policy}
    return replayed, receipt


def _retry_keys(program):
    return tuple(key for key in program
                 if key.startswith('original_') and key.endswith('_retirement_retry'))


def _same_warm_forward_producer(before, current):
    names = {'original_warm_forward_retirement_retry', 'warm_forward_allocator_boundary', '_stock_dram_boundary'}

    def definitions(item):
        source = ast.parse(Path(item['path']).read_text())
        return {node.name: ast.dump(node) for node in source.body
                if isinstance(node, ast.FunctionDef) and node.name in names}

    original = definitions(before)
    return original.keys() == names and original == definitions(current)


def _replay_workspace_offsets(prior, program, failure, receipt):
    """Check the original placement independently over the observed lifetime trace."""
    from .check_actual_workspace_offsets10057 import check_actual
    from .original_optimizer_loader import original_module
    from .ownership import _owned_arena_boundary
    from .segmented_workspace import verify_segmented_plan

    fields = {key: int(value) for key, value in re.findall(r';([a-z_]+)=(\d+)', failure['error'])}
    request = dict(bytes_per_bank=fields['requested_aligned_per_bank'], alignment=fields['alignment'])
    source = failure['allocator_failure_snapshot']
    snapshot = _checked(source)
    capacities = [size for _, size in snapshot['physical_segments_base_and_per_bank_bytes']]
    field = program['experimental_compiled_workspace_offsets']
    plan = _checked(field['offset_plan'])
    if (_owned_arena_boundary(prior, failure) is None
            or not fields['largest_free_per_bank'] < request['bytes_per_bank'] <= fields['free_per_bank']
            or len(capacities) != fields['segments'] or sum(capacities) != fields['reserved_per_bank']
            or plan['source_snapshot'] != source or plan['segments_per_bank'] != capacities
            or plan['unknown_future_requests'] != 'ORIGINAL_HIGH_BEST_FIT'
            or tuple(receipt['workspace_dependencies'][:2]) != (source, field['offset_plan'])
            or receipt['failure'] != failure['error'] or receipt['phase'] != failure['phase']
            or receipt['arithmetic_and_ownership_retirement_unchanged'] is not True):
        raise ValueError('Original workspace placement does not match the physical failure')
    for dep in receipt['workspace_dependencies']:
        if _digest(dep['path']) != dep['sha256']:
            raise ValueError('Original workspace placement dependency changed')
    if len(capacities) == 1:
        check = original_module("check_workspace_intervals10050").check
        checked = check(snapshot, plan, request)
    else:
        segmented = receipt['original_multi_segment_placement']
        checked = verify_segmented_plan(snapshot, plan, request)
        previous = prior.get('experimental_compiled_workspace_offsets')
        if previous is None:
            replay = original_module("replay_workspace_placement9802").replay
            baseline = replay(snapshot, request, 'high')
            if baseline['fits'] or not baseline['all_original_saved_addresses_exact']:
                raise ValueError('Original workspace placement lacks an exact allocator baseline')
        else:
            baseline = check_actual(snapshot, _checked(previous['offset_plan']))
        if (_canonical(segmented['baseline']) != _canonical(baseline)
                or segmented['independent_segment_overlap_check'] != checked):
            raise ValueError('Original segmented workspace proof did not match the actual prefix')
    expected = dict(contract='SOURCE_BOUND_FIXED_OFFSETS_ONLY_V1', offset_plan=field['offset_plan'],
                    no_lifetime_alias_math_or_capacity_change=True, planned_requests=checked['requests'])
    if (_canonical(receipt['independent_interval_check']) != _canonical(checked)
            or checked['requests'] != snapshot['SDK_allocations_routed'] + 1 or field != expected):
        raise ValueError('Original workspace placement did not preserve the recorded lifetimes')
    return dict(prior, experimental_compiled_workspace_offsets=expected), receipt


def verify_retirement_failure_template(failure, template):
    """Bind the allocator's observation to the exact template the worker ran."""
    worker = failure.get('prepared_program_worker', {})
    if worker.get('program', {}).get('template') != template:
        raise ValueError('Original retirement failure belongs to a different Native template')


def _verify_retirement_retries(program, selection_pin):
    from . import ownership

    keys = _retry_keys(program)
    for index in range(len(keys) - 1, -1, -1):
        key = keys[index]
        kind = key.removeprefix('original_').removesuffix('_retirement_retry')
        retry = program[key]
        words = retry['empty_observation_stream']
        if Path(words['path']).stat().st_size or _digest(words['path']) != words['sha256']:
            raise ValueError('Original retirement retry must follow a prelaunch failure')
        prior = _checked(retry['prior_template'])
        failure = _checked(retry['failed_prelaunch_report'])
        verify_retirement_failure_template(failure, retry['prior_template'])
        receipt = _checked(retry['pass_receipt'])
        precommand_prefix = (kind == 'source-prefix'
                             and failure.get('status') == 'PRE_EXECUTION_WORKSPACE_DECLINED')
        if precommand_prefix:
            from .memory_policy import original_workspace_handoff

            saved = receipt['workspace_handoff']
            worker = failure['prepared_program_worker']
            closed = _checked(saved['supervision'])
            regenerated = original_workspace_handoff(
                failure=failure, report=retry['failed_prelaunch_report']['path'],
                words=words['path'], worker_log=saved['worker_log'], template=retry['prior_template'],
                runtime=worker['runtime'], lane={'device': closed['device']})
            if regenerated is None or saved != regenerated:
                raise ValueError('The original pre-command workspace handoff did not reproduce')
        if (_retry_keys(prior) != keys[:index] or prior.get('original_optimization_composition') != selection_pin
                or (failure.get('status') != 'FAILED' and not precommand_prefix)
                or failure.get('device_close_failure_owners_quarantined') is not False
                or _digest(receipt['source']['path']) != receipt['source']['sha256']):
            raise ValueError('Original retirement retry changed preparation lineage or failure boundary')
        if kind in ('source-prefix', 'source-prefix-expanded'):
            for item in receipt['original_implementation_sources']:
                if _digest(item['path']) != item['sha256']:
                    raise ValueError('Original compact initialization implementation changed')
            if kind == 'source-prefix':
                replayed = _replay_compact_initialization(prior, program, failure, receipt)
            else:
                from .source_prefix_initialization import (
                    preserve_expanded_source_prefix, source_prefix_expansion_parent,
                )
                expanded = source_prefix_expansion_parent(prior, failure)
                if expanded is not None:
                    parent, earlier = expanded
                    replacement = _replay_compact_initialization(parent, program, failure, receipt)
                    replayed = preserve_expanded_source_prefix(prior, earlier, *replacement)
                else:
                    replayed = None
        elif kind == 'final-domain':
            from .final_domain_preparation import original_final_domain_preparation

            control = receipt.get('source_mcast_control')
            replayed = original_final_domain_preparation(
                prior, failure, source_mcast_control=control['control'] if control is not None else None)
        elif kind in _RETIREMENT_RETRIES and kind.startswith('dense-refined'):
            parent = _checked(prior['original_dense_retirement_retry']['prior_template'])
            replayed = ownership.refine_original_dense_retirement(parent, prior, failure,
                                                                 tighten_interval=kind == 'dense-refined-3')
        elif re.fullmatch(r'workspace-interval-[1-9][0-9]*', kind):
            replayed = _replay_workspace_offsets(prior, program, failure, receipt)
        elif re.fullmatch(r'dense-capacity-[1-9][0-9]*', kind):
            from .interval_workspace import original_capacity_retirement_retry
            dense = (prior.get('original_dense_retirement_retry')
                     or prior.get('original_routed-l1-dense_retirement_retry')
                     or prior.get('original_dense-capacity-1_retirement_retry'))
            parent = None if dense is None else _checked(dense['prior_template'])
            replayed = original_capacity_retirement_retry(parent, prior, failure)
        elif kind == 'dependency-fragmentation':
            from .interval_workspace import original_fragmentation_retirement_retry
            replayed = original_fragmentation_retirement_retry(prior, failure)
        elif kind == 'interval-interface-debt':
            from .interval_workspace import original_interval_interface_retirement_retry
            replayed = original_interval_interface_retirement_retry(prior, failure)
        elif kind == 'warm-forward':
            worker_log, = receipt['workspace_dependencies']
            replayed = ownership.original_warm_forward_retirement_retry(prior, failure, worker_log)
            if replayed is not None:
                candidate, proof = replayed
                if (proof['source'] != receipt['source']
                        and _same_warm_forward_producer(receipt['source'], proof['source'])):
                    replayed = candidate, dict(proof, source=receipt['source'])
        elif re.fullmatch(r'metadata-allocation-[1-9][0-9]*', kind):
            repeated_template = retry['prior_template'] if 'repeated_stock_submit' in receipt else None
            replayed = ownership.original_metadata_allocator_retirement_retry(
                prior, failure, repeated_template=repeated_template)
            if replayed is not None:
                candidate, proof = replayed
                # Earlier receipts bind their archived, already checked
                # generator. Reproduce every other proof field and the plan.
                if ('measured_device_untilize' not in receipt and 'measured_device_untilize' not in proof
                        and Path(receipt['source']['path']).name == Path(proof['source']['path']).name == 'ownership.py'):
                    replayed = candidate, dict(proof, source=receipt['source'])
        elif kind == 'small-l1':
            from .zero_request_l1_retry import replay_zero_request_l1_retry
            replayed = replay_zero_request_l1_retry(prior, failure, receipt)
        elif kind == 'routed-l1':
            from .memory_policy import arena_capacity_receipt, original_routed_l1_retry

            replayed = original_routed_l1_retry(
                prior, arena_capacity_receipt(failure), attempt=None, words=words["path"])
        elif kind in ('routed-l1-dense', 'routed-l1-dense-refined'):
            from .memory_policy import arena_capacity_receipt, original_routed_l1_retirement

            replayed = original_routed_l1_retirement(prior, failure, arena_capacity_receipt(failure))
        elif kind == 'deferred-phi':
            from .deferred_phi_reservation import original_deferred_phi_retry
            replayed = original_deferred_phi_retry(
                prior, failure, receipt['worker_log'],
                fragmented='observed_largest_free_per_bank' in receipt,
            )
        elif kind == 'interface-debt':
            from .interface_owner_retirement import original_interface_retirement_retry
            replayed = original_interface_retirement_retry(prior, failure)
        elif kind in _RETIREMENT_RETRIES:
            function = 'pressure' if kind == 'pressure-followup' else kind.replace('-', '_')
            planner = getattr(ownership, f"original_{function}_retirement_retry")
            replayed = planner(prior, failure)
        else:
            raise ValueError('Unknown original retirement retry: ' + kind)
        if replayed is None:
            raise ValueError('Original retirement retry has no applicable failure proof')
        replayed_program, proof = replayed
        replayed_program[key] = retry
        if _canonical(proof) != _canonical(receipt) or _canonical(replayed_program) != _canonical(program):
            raise ValueError('Original retirement retry did not reproduce the final plan: ' + kind)
        program = prior
    if _retry_keys(program):
        raise ValueError('Original retirement retry chain has invalid order')
    return program


def verify_original_composition(program):
    if 'original_source_completion_retention' in program:
        from .preparation_lifetimes import recorded_completion_contract
        if recorded_completion_contract(program) != program['original_source_completion_retention']:
            raise ValueError('Recorded Source completion does not match its proven program')
    selection_pin=program['original_optimization_composition']
    selection=_checked(selection_pin)
    if selection.get('schema')!='ORIGINAL_CONTRACT_DRIVEN_OPTIMIZATION_COMPOSITION_V1':
        raise ValueError('Original optimization composition schema differs')
    before_binding=_checked(selection['input'])
    before=_checked(before_binding['program'])
    after_binding=_checked(selection['output'])
    emitted=_checked(after_binding['program'])
    from .interface_owner_retirement import EARLY_RETIREMENT, EARLY_STOCK
    if EARLY_RETIREMENT in before or EARLY_RETIREMENT in program or EARLY_STOCK in program:
        from .interface_owner_retirement import verify_before_linking

        if (EARLY_RETIREMENT not in before or EARLY_STOCK not in program
                or before[EARLY_RETIREMENT] != program.get(EARLY_RETIREMENT)
                or before[EARLY_RETIREMENT] != emitted.get(EARLY_RETIREMENT)):
            raise ValueError('Original pre-link retirement proof did not reach stock preparation')
        verify_before_linking(before)
    if 'original_packed_window_transport' in emitted:
        from .optimization import packed_window_runtime_contract
        source, = [row['result'] for row in selection['selections']
                  if row['pass_name']=='original_packed_window_before_layout']
        if emitted['original_packed_window_transport'] != packed_window_runtime_contract(emitted, _checked(source)):
            raise ValueError('Original packed-window runtime proof differs from the checked compiler pass')
    prior = _verify_retirement_retries(program, selection_pin)
    from .original_literal_pool import PROOF as LITERAL_POOL, verify as verify_original_literal_pool

    if LITERAL_POOL in prior:
        prior = verify_original_literal_pool(prior)
    if "original_prelaunch_state_transfer" in prior:
        from .deferred_phi_reservation import verify_original_state_transfer

        prior = verify_original_state_transfer(prior)
    from .final_domain_preparation import PROOF as FINAL_DOMAIN, verify_prelaunch as verify_final_domain

    if FINAL_DOMAIN in prior:
        prior = verify_final_domain(prior)
    from .source_prefix_initialization import FROZEN_PREFIX_PROOF, verify_original_frozen_source_prefix

    if FROZEN_PREFIX_PROOF in prior:
        prior = verify_original_frozen_source_prefix(prior)
    from .bf16_shared_slice_layout import PROOF as SHARED_SLICE, verify as verify_shared_slices

    if SHARED_SLICE in prior:
        prior = verify_shared_slices(prior)
    from .bf16_loss_layout import PROOF as BF16_LOSS_LAYOUT, verify as verify_bf16_loss_layout

    if BF16_LOSS_LAYOUT in prior:
        prior = verify_bf16_loss_layout(prior)
    from .preparation_lifetimes import FROZEN_RECORDED_OWNERS, verify_original_recorded_observer_ownership

    if FROZEN_RECORDED_OWNERS in prior:
        prior = verify_original_recorded_observer_ownership(prior, emitted)
    from .source_prefix_initialization import EPOCH_CAPACITY_PREFIX_PROOF, verify_epoch_capacity_prefix

    direct_epoch_prefix = EPOCH_CAPACITY_PREFIX_PROOF in prior and "direct_placement_scope" in prior
    if EPOCH_CAPACITY_PREFIX_PROOF in prior and not direct_epoch_prefix:
        prior = verify_epoch_capacity_prefix(prior)
    from .original_large_upload_lifetimes import PROOF_KEY, verify as verify_large_upload_lifetimes

    if PROOF_KEY in prior:
        prior = verify_large_upload_lifetimes(prior)
    if "original_prelaunch_resource_retirement" in prior:
        from .interface_owner_retirement import verify_prelaunch_retirement

        prior = verify_prelaunch_retirement(prior)
    if EARLY_STOCK in prior:
        from .interface_owner_retirement import verify_early_stock_preparation

        prior = verify_early_stock_preparation(prior)
    if "original_prelaunch_source_prefix" in prior:
        from .source_prefix_initialization import verify_original_source_prefix

        prior = verify_original_source_prefix(prior)
    _verify_output_still_selected(prior,emitted)
    implementations=selection.get('implementation_sources')
    if not implementations:
        raise ValueError('Original optimization implementation identity is absent')
    for item in implementations:
        if _digest(item['path'])!=item['sha256']:
            raise ValueError('Original optimization implementation changed: '+item['path'])
    for command in selection['commands']:
        if _digest(command['source']['path'])!=command['source']['sha256']or command['exit_code']!=0:
            raise ValueError('Original optimization producer did not complete unchanged')
    expected=_projection(emitted)
    key=hashlib.sha256(_canonical(dict(input=before_binding['program']['sha256'],
        output=after_binding['program']['sha256'],selection=selection_pin['sha256'],
        verifier=_digest(__file__),implementations=implementations)).encode()).hexdigest()
    cache=Path(selection_pin['path']).parent/'continuity'
    cache.mkdir(exist_ok=True)
    receipt=cache/(key+'.json')
    if receipt.is_file():
        proof=_read(receipt)
        if (proof.get('identity')!=key or proof.get('exact_original_runtime_program')is not True
                or proof.get('projection_sha256')!=hashlib.sha256(expected.encode()).hexdigest()):
            raise ValueError('Original optimization continuity cache changed')
    else:
        # A separate CPU worker avoids importing an accelerator client or
        # inheriting the Native preload in a compiler/linker subprocess.
        work=Path(tempfile.mkdtemp(prefix=key+'-',dir=cache))
        request=work/'request.json'
        source=selection.get('source_root') or str(Path(selection['commands'][0]['source']['path']).parent)
        replay_request=dict(program=before_binding['program'],
            source_root=str(source),output=str(work/'replay'),
            metadata_helper=selection.get('metadata_helper'),
            isolated_runtime=selection.get('isolated_runtime', True))
        package_binding=str(Path(source)/'PACKAGE_BINDING.json')
        if Path(package_binding).is_file():
            bindings = [item for item in implementations if item['path'] == package_binding]
            if len(bindings) != 1:
                raise ValueError('Original continuity replay lacks its sealed optimizer package binding')
            replay_request['original_optimizer_resources'] = bindings[0]
        request.write_text(_canonical(replay_request)+'\n')
        environment=dict(os.environ)
        environment.pop('LD_PRELOAD',None)
        environment.update(PJRT_DEVICE='CPU',TORCH_DEVICE_BACKEND_AUTOLOAD='0',USE_TORCH_XLA='0')
        from .launch import sdk_library_directories, supervise
        environment['LD_LIBRARY_PATH']=os.pathsep.join(sdk_library_directories())
        profile = selection.get('host_replay_guard', dict(timeout_seconds=600))
        done = supervise([sys.executable,'-B','-m','native_engine.optimization',
                          '--request',str(request),'--host-supervised'], environment=environment, descriptors=(),
                         job=work, lane=None, profile=profile)
        if done:
            raise RuntimeError('Original optimization continuity replay failed; '+str(work/'runtime.log'))
        replay=_read(work/'replay/OUTPUT.json')
        actual=_projection(replay)
        if actual!=expected:
            (work/'EXPECTED.json').write_text(expected+'\n')
            (work/'ACTUAL.json').write_text(actual+'\n')
            raise ValueError('Original preparers did not reproduce exact module bytes/runtime policies')
        proof=dict(identity=key,exact_original_runtime_program=True,
            projection_sha256=hashlib.sha256(expected.encode()).hexdigest(),
            module_count=len(emitted['modules']),selection=selection_pin,
            original_Source_guard_required=True,independent_numerical_or_physical_acceptance=False)
        with receipt.open('x')as stream:json.dump(proof,stream,indent=2);stream.write('\n')
    return before,dict(selection=selection_pin,receipt=dict(path=str(receipt),sha256=_digest(receipt)),
        exact_original_preparer_composition=True,numerical_and_resource_guards_preserved=True)
