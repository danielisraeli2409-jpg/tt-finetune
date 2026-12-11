"""Validate passive real-SDK observations without upgrading samples to a peak.

No device API is imported here. Mesh and physical-child allocator domains are
reported separately; arena views and mirrored addresses are never summed.
"""
CONTRACT = 'NATIVE_PASSIVE_ALLOCATOR_EVENT_OBSERVATION_V1'
_UINT64 = (1 << 64) - 1


def _uint(value, label, *, positive=False):
    if type(value) is not int or value < (1 if positive else 0) or value > _UINT64:
        raise ValueError(f'Invalid actual allocator {label}')
    return value


def _sample(value, *, allocator, pool, epoch=0, roles=None):
    if not isinstance(value, dict) or value.get('allocator_identity') != allocator or value.get('pool') != pool:
        raise ValueError('Actual allocator sample changed domain identity')
    if value.get('allocator_registration_epoch',0)!=epoch or ('registered_allocator_roles_at_sample'in value and value['registered_allocator_roles_at_sample']!=roles):
        raise ValueError('Allocator sample changed its actual registration epoch/roles')
    fields = ('bank_count', 'bank_extent_bytes', 'allocatable_bytes_per_bank',
              'allocated_bytes_per_bank', 'free_bytes_per_bank', 'largest_free_bytes_per_bank')
    banks, extent, capacity, used, free, largest = (_uint(value.get(name), name, positive=name == 'bank_count') for name in fields)
    if used + free != capacity or largest > free or capacity > extent or extent * banks > _UINT64:
        raise ValueError('Actual allocator bank statistics are inconsistent')
    if value.get('unavailable_bytes_within_bank_extent') != extent - capacity:
        raise ValueError('Allocator extent is not an independently measured board/safety reserve')
    return used * banks


def completed_allocator_observation(raw):
    """Return bounded observed maxima; exact peak is intentionally unknown."""
    if raw is None:
        return dict(status='NOT_PROVIDED_BY_RUNTIME', actual_device_memory_peak_bytes=None,
                    is_exact_whole_invocation_peak=False)
    if not isinstance(raw, dict) or raw.get('contract') != CONTRACT or type(raw.get('enabled')) is not bool:
        raise ValueError('Unknown Native allocator observation contract')
    if raw['enabled'] is False:
        return dict(status='DISABLED', actual_device_memory_peak_bytes=None, is_exact_whole_invocation_peak=False)
    if raw.get('actual_device_memory_peak_bytes') is not None or raw.get('is_exact_whole_invocation_peak') is not False:
        raise ValueError('Passive allocator sampling is not an exact invocation peak')
    if raw.get('status') == 'OBSERVER_METADATA_FAILURE':
        return dict(status=raw['status'], actual_device_memory_peak_bytes=None,
                    is_exact_whole_invocation_peak=False, raw_observation=raw)
    if raw.get('status') not in ('OBSERVER_INCOMPLETE', 'PASSIVE_ALLOCATOR_SAMPLES_RECORDED'):
        raise ValueError('Unknown passive allocator observation status')
    for name in ('sampling_atomic_with_original_allocator_mutation', 'changes_allocation_or_retirement_decisions'):
        if raw.get(name) is not False:
            raise ValueError('Unexpected allocator-observer execution semantics')
    for name in ('new_device_synchronizations', 'device_tensor_reads_or_writes'):
        if type(raw.get(name)) is not int or raw[name] != 0:
            raise ValueError('Passive allocator observer added device work')
    conditions=raw.get('exact_peak_conditions')
    required=('all_physical_mutators_observed','mutation_and_sample_atomic',
              'complete_baseline_for_every_physical_domain','mesh_child_alias_relation_fully_proven')
    if not isinstance(conditions,dict)or any(conditions.get(name)is not False for name in required):
        raise ValueError('This passive contract has no exact-peak coverage authority')
    domains=raw.get('domains')
    if not isinstance(domains,list) or len(domains)>256:
        raise ValueError('Allocator domain ledger is not bounded')
    rows=[];seen=set();mesh=[];mesh_identities=set()
    for domain in domains:
        if not isinstance(domain,dict):raise ValueError('Malformed allocator domain')
        identity=_uint(domain.get('allocator_identity'),'identity',positive=True);pool=domain.get('pool')
        epoch=_uint(domain.get('allocator_registration_epoch',0),'registration epoch')
        if pool not in ('DRAM','L1','L1_SMALL','TRACE') or (identity,pool,epoch) in seen:
            raise ValueError('Invalid/duplicate allocator domain')
        seen.add((identity,pool,epoch));roles=domain.get('roles')
        if not isinstance(roles,list) or any(not isinstance(role,str)for role in roles)or len(set(roles))!=len(roles):
            raise ValueError('Malformed actual allocator roles')
        _uint(domain.get('samples'),'samples',positive=True)
        baseline=_sample(domain.get('baseline'),allocator=identity,pool=pool,epoch=epoch,roles=roles)
        last=_sample(domain.get('last'),allocator=identity,pool=pool,epoch=epoch,roles=roles)
        maximum=_sample(domain.get('maximum_observed'),allocator=identity,pool=pool,epoch=epoch,roles=roles)
        if maximum<max(baseline,last) or domain.get('maximum_observed_domain_allocated_bytes')!=maximum:
            raise ValueError('Actual allocator maximum does not match observed physical banks')
        if pool=='DRAM'and 'leased_mesh_allocator'in roles:
            mesh.append(maximum);mesh_identities.add(identity)
        fragmentation={}
        if 'observed_bank_layout_and_capacity_invariant'in domain:
            stable=domain['observed_bank_layout_and_capacity_invariant']
            if type(stable)is not bool:raise ValueError('Allocator layout invariance is not observed metadata')
            free_row=domain.get('minimum_observed_free');largest_row=domain.get('minimum_observed_largest_free')
            _sample(free_row,allocator=identity,pool=pool,epoch=epoch,roles=roles)
            _sample(largest_row,allocator=identity,pool=pool,epoch=epoch,roles=roles)
            minimum_free=free_row['free_bytes_per_bank'];minimum_largest=largest_row['largest_free_bytes_per_bank']
            if minimum_free>min(domain['baseline']['free_bytes_per_bank'],domain['last']['free_bytes_per_bank'])or minimum_largest>min(domain['baseline']['largest_free_bytes_per_bank'],domain['last']['largest_free_bytes_per_bank']):
                raise ValueError('Fragmentation minima contradict actual endpoint samples')
            capacity=domain['baseline']['allocatable_bytes_per_bank']*domain['baseline']['bank_count'] if stable else None
            if domain.get('capacity_upper_bound_of_THIS_shared_allocator_domain_bytes')!=capacity:
                raise ValueError('Shared-domain capacity bound is not its measured bank capacity')
            if capacity is not None and maximum>capacity:raise ValueError('Observed allocator bytes exceed its own physical pool')
            if domain.get('capacity_bound_scope')!='SDK_SHARED_BANK_MANAGER_ALLOCATOR_ID0_ONLY;NOT_DEVICE_TOTAL_PEAK':
                raise ValueError('Allocator pool capacity is not a whole-device upper peak')
            fragmentation=dict(observed_bank_layout_and_capacity_invariant=stable,
                capacity_upper_bound_of_THIS_shared_allocator_domain_bytes=capacity,
                minimum_observed_free_bytes_per_bank=minimum_free,
                minimum_observed_largest_free_bytes_per_bank=minimum_largest,
                capacity_bound_scope=domain['capacity_bound_scope'])
        rows.append(dict(allocator_identity=identity,allocator_registration_epoch=epoch,pool=pool,roles=roles,
            **fragmentation,
            baseline_observed_allocated_bytes=baseline,last_observed_allocated_bytes=last,
            maximum_observed_allocated_bytes=maximum,bank_statistics=domain))
    # Two independently registered mesh allocators would make a one-card
    # invocation ambiguous. Never silently choose/sum them.
    if len(mesh_identities)>1:raise ValueError('Multiple mesh DRAM allocator authorities')
    expected=max(mesh,default=None)
    if raw.get('registered_mesh_DRAM_observed') is not bool(mesh) or raw.get('maximum_observed_registered_mesh_DRAM_allocated_bytes')!=expected:
        raise ValueError('Derived mesh allocator observation disagrees with actual domains')
    events=raw.get('bounded_event_prefix')
    if not isinstance(events,list)or len(events)>256 or raw.get('event_prefix_limit')!=256:
        raise ValueError('Allocator event prefix is not bounded')
    return dict(status=raw['status'],completed_native_invocation=raw.get('completed_native_invocation'),
        maximum_observed_registered_mesh_DRAM_allocated_bytes=expected,
        maxima_are_lower_bounds_NOT_exact_peaks=True,allocator_domains=rows,
        mesh_and_child_domain_maxima_are_NOT_summed=True,
        actual_device_memory_peak_bytes=None,is_exact_whole_invocation_peak=False,
        exact_peak_conditions=raw.get('exact_peak_conditions'),coverage=raw.get('coverage'),
        limitations=raw.get('limitations'),raw_observation=raw,
        independent_memory_or_ownership_acceptance=False)
