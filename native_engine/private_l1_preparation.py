"""Original per-core CB frontier and private normal-L1 policy preparation."""
from pathlib import Path
import collections
import json
import os
import subprocess
import sys
from .structural import pin, read

PHYSICAL_FRONTIER_PROOF = 'original_prelaunch_physical_small_L1_frontier'

def cb_occupancy(program):
    per_core={}
    for cb in program.get('cbs',[]):
        size=cb['total_size']
        assert type(size)is int and size>0
        cores=set()
        for r in cb['core_range']['core_ranges']:
            a,b=r['start_coord'],r['end_coord']
            assert a['x']<=b['x']and a['y']<=b['y']
            cores.update((x,y)for y in range(a['y'],b['y']+1)for x in range(a['x'],b['x']+1))
        # One descriptor can carry several CB indices sharing one allocation.
        # Charge that allocation once, not once per format/index.
        for core in cores:per_core[core]=per_core.get(core,0)+size
    return per_core

def normal_l1_output(op, *, binary, index, ordinal):
    out = op['type'].get('out')
    if not isinstance(out, dict):
        return None
    desc = out.get('desc', {})
    memory = desc.get('layout', {}).get('memory_desc', {})
    config = memory.get('memory_config', {})
    if config.get('buffer_type') != 'L1':
        return None
    return dict(binary_id=binary, program=index, operation=ordinal,
                kind=op['type_type'], shape=desc.get('shape'),
                dtype=memory.get('data_type'), memory=config)

def address_fit(cb_bytes_by_core,*,unreserved_base,physical_end,interleaved_top,port_pages):
    assert 0<=unreserved_base<interleaved_top<=physical_end and port_pages>=0
    baseline_end={core:unreserved_base+size for core,size in cb_bytes_by_core.items()}
    assert all(end<=physical_end for end in baseline_end.values()),'BASELINE_PHYSICAL_CB_BOUND_ALREADY_INVALID'
    # A global port allocated at preparation stays physically reserved across
    # every phase. Its logical data lifetime cannot move this frontier.
    frontier=interleaved_top-port_pages*4096 if port_pages else physical_end
    conflicts={core:end-frontier for core,end in baseline_end.items()if end>frontier}
    return dict(port_pages_per_bank=port_pages,port_bytes_per_bank=port_pages*4096,
        global_normal_L1_lowest_address=frontier if port_pages else None,
        largest_static_CB_end=max(baseline_end.values(),default=unreserved_base),
        conflicting_cores=len(conflicts),maximum_overlap_bytes=max(conflicts.values(),default=0),
        status='PHYSICAL_GLOBAL_PORT_AND_KNOWN_CB_ADDRESS_CONFLICT'if conflicts else'NO_KNOWN_CB_ADDRESS_CONFLICT;SDK_WORKSPACES_AND_ACTUAL_EXECUTION_PENDING',
        training_admission_rejection=False)

def _geometry():
    authority = Path(__file__).parent / 'resources/private_l1/geometry.json'
    document = read(authority)
    assert document['schema'] == 'ORIGINAL_BLACKHOLE_PRIVATE_L1_GEOMETRY_V1'
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    sdk = NativeRuntimeSource.packaged().runtime_root
    sources = []
    for item in document['sdk_accounting_sources']:
        relative = Path(item['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        source = sdk / relative
        identity = pin(source)
        assert identity['sha256'] == item['sha256'], 'ORIGINAL_L1_SDK_ACCOUNTING_SOURCE_CHANGED'
        sources.append(identity)
    return document['geometry'], pin(authority), sources


def original_zero_request_small_guard_proofs(checkpoint, geometry):
    """Restore the qualified Small-L1 guards for their original decoder topologies."""
    from .compile_context import (
        original_compact_alibi_guard_inputs,
        original_partial_rotary_squared_relu_compile_inputs,
    )

    if not (
        original_partial_rotary_squared_relu_compile_inputs(checkpoint, geometry)
        or original_compact_alibi_guard_inputs(checkpoint, geometry)
    ):
        return None
    catalog = Path(__file__).parent / 'resources/original-packed-reader-scopes.json'
    proofs, = (scope['small_L1_guard_proof'] for scope in read(catalog)
               if 'small_L1_guard_proof' in scope)
    return proofs


def prepare(program, *, directory):
    """Original6090/6098 preparation; static bounds are not measured L1 peak."""
    directory = Path(directory)
    directory.mkdir()
    source_program = directory / 'SOURCE_PROGRAM.json'
    source_program.write_text(json.dumps(program, indent=2) + '\n')
    blocks = ['first'] + [row['block'] for row in
        program['variant_schedule']['startup'] + program['variant_schedule']['cycle']]
    selected = {(op['binary_id'], op.get('program', 0))
        for block in blocks for op in program['blocks'][block] if op['kind'] == 'submit'}
    modules = {row['image']['binary_id']: row for row in program['modules']}
    for row in program.get('experimental_device_prefix_initializers', {}).get('modules', ()):
        binary = row['binary_id']
        assert binary not in modules
        modules[binary] = dict(image=dict(row['image'], binary_id=binary), metadata=row['metadata'])
        selected.add((binary, 0))
    peak, owners, unknown, cache, private = {}, {}, collections.Counter(), {}, []
    for binary, index in sorted(selected):
        module = modules[binary]
        if binary not in cache:
            assert pin(module['image']['path']) | dict(binary_id=binary) == module['image']
            assert pin(module['metadata']['path']) == module['metadata']
            cache[binary] = read(module['metadata']['path'])
        root = cache[binary]['programs'][index]
        for ordinal, op in enumerate(root['operations']):
            kind = op['type_type']
            if kind == 'GenericOp':
                for core, size in cb_occupancy(op['type']['program']).items():
                    if size > peak.get(core, 0):
                        peak[core] = size
                        owners[core] = dict(binary_id=binary, program=index,
                            operation=ordinal, image=module['image'])
            elif kind not in ('GetDeviceOp', 'EmptyOp', 'DeallocateOp', 'LoadCachedOp', 'ReshapeOp'):
                unknown[kind] += 1
            owner = normal_l1_output(op, binary=binary, index=index, ordinal=ordinal)
            if owner is not None:
                private.append(owner)
    geometry, authority, sdk_sources = _geometry()
    base, top, end = (geometry[key] for key in
        ('unreserved_CB_base', 'normal_L1_top_address', 'physical_L1_end'))
    choices = [address_fit(peak, unreserved_base=base, physical_end=end,
        interleaved_top=top, port_pages=pages) for pages in (0, 1, 2, 4, 8, 16, 17, 32)]
    largest = max(peak.values(), default=0)
    owner = owners[next(core for core, size in peak.items() if size == largest)] if peak else None
    report = directory / 'RESOURCE.json'
    report.write_text(json.dumps(dict(
        status='SOURCE_PRIVATE_L1_AND_ACTUAL_GENERIC_CB_ADDRESSES_INSPECTED;HOST_ONLY',
        program=pin(source_program), model=program['model'], geometry=program['geometry'],
        actual_scheduled_source_binary_program_pairs=len(selected),
        largest_known_CB_bytes_per_core=largest, largest_known_CB_owner=owner,
        private_L1_source_operations=private, **geometry,
        reused_physical_address_authority=authority,
        original_SDK_accounting_sources_unchanged=sdk_sources,
        global_L1_reservation_choices=choices, unknown_SDK_implementation_operations=dict(unknown),
        native_scalar_dynamic_program_and_SDK_hidden_workspaces='NOT_IN_THIS_STATIC_GENERIC_CB_BOUND',
        actual_L1_CB_peak_or_hardware_fit_acceptance=False,
        original_accounting_functions_and_policy_contract_preserved=True), indent=2) + '\n')
    return dict(contract='OBSERVED_REQUESTS_REAL_L1_ROOT_AND_SOURCE_CB_FRONTIER_V1',
        source_resource_report=pin(report), source_program=pin(source_program),
        largest_known_CB_bytes_per_core=largest, source_unreserved_CB_base=base,
        observed_normal_L1_top_address=top,
        SDK_hidden_CB_implementation_and_peak='UNKNOWN;ACTUAL_SDK_CAPACITY_GUARDS_REMAIN_ENABLED',
        use_L1_SMALL=False, arithmetic_and_source_operations_unchanged=True)


def restore_paged_workspace(program, *, directory):
    """Use the original private workspace after the paged Reader changes."""
    schedule = program["device_schedule"]
    recording = program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
    if recording is None:
        return program
    if (schedule["mode"] != "bounded_resident_regions"
            or schedule["command_storage_policy"] != "HOST_STAGED_SINGLE_REGION_COMMANDS"
            or "experimental_adaptive_L1_workspace" not in program
            or "experimental_private_L1_workspace" in program
            or "experimental_zero_request_sharded_small_L1_guards" in program):
        raise ValueError("Original paged private L1 requires a single normal-pool policy")
    if not __debug__:
        raise RuntimeError("Original private L1 capacity checks require Python assertions")
    candidate = dict(program)
    del candidate["experimental_adaptive_L1_workspace"]
    candidate["experimental_private_L1_workspace"] = prepare(candidate, directory=directory)
    return candidate


def paged_workspace_dependencies(program):
    """Seal the original private capacity report and its accounting inputs."""
    if "experimental_adaptive_L1_workspace" in program:
        raise ValueError("Original paged private L1 has a competing workspace policy")
    policy = program["experimental_private_L1_workspace"]
    resource = policy["source_resource_report"]
    if pin(resource["path"]) != resource:
        raise ValueError("Original paged private L1 report changed")
    report = read(resource["path"])
    if (report["program"] != policy["source_program"]
            or policy["largest_known_CB_bytes_per_core"] != report["largest_known_CB_bytes_per_core"]
            or policy["source_unreserved_CB_base"] != report["unreserved_CB_base"]
            or policy["observed_normal_L1_top_address"] != report["normal_L1_top_address"]
            or policy["use_L1_SMALL"] is not False):
        raise ValueError("Original paged private L1 report differs from its capacity policy")
    dependencies = (policy["source_program"], report["reused_physical_address_authority"],
                    *report["original_SDK_accounting_sources_unchanged"])
    if any(pin(item["path"]) != item for item in dependencies):
        raise ValueError("Original paged private L1 dependency changed")
    return (resource, *dependencies)


def prepare_original_guarded_frontier(program, *, directory):
    """Invoke original 12084 with the currently selected program and its CB report."""
    from .source_prefix_initialization import DIRECT_STREAMED_PASS, PREFIX_POLICY, SOURCE_PREFIX_PROOF

    direct_prefix = None
    if SOURCE_PREFIX_PROOF not in program:
        if ("direct_placement_scope" not in program or PREFIX_POLICY not in program
                or "original_optimization_composition" not in program):
            return None
        from .optimization import checked_reference

        composition = read(checked_reference(program["original_optimization_composition"])["path"])
        matches = [row["result"] for row in composition["selections"]
                   if row["pass_name"] == DIRECT_STREAMED_PASS]
        if not matches:
            return None
        direct_prefix, = matches
        prefix = read(checked_reference(direct_prefix)["path"])
        if (prefix["qualification_scope"] != "EXACT_ORIGINAL_TAG_BYTES_AND_TYPED_DEVICE_PORTS"
                or prefix["selected_sites"] <= 0):
            raise ValueError("Direct Small-L1 preparation requires the original typed scratch prefix")
    if not __debug__:
        raise RuntimeError('Original Small-L1 frontier checks require Python assertions')
    resources = Path(__file__).parent / 'resources/private_l1'
    component = resources / 'physical_frontier_component'
    host = resources / 'original-physical-frontier-HOST-review.json'
    directory = directory / 'original-physical-L1-frontier'
    # The guarded static frontier replaces adaptive normal-L1 placement.
    # If the frontier does not match, the caller keeps the original policy.
    candidate = dict(program)
    candidate.pop("experimental_adaptive_L1_workspace", None)
    policy = prepare(candidate, directory=directory)
    reviewed = next(row for row in read(host)['observations'] if row['name'] == 'source_CB')
    specification = reviewed['specification']
    if (policy['source_unreserved_CB_base'], policy['largest_known_CB_bytes_per_core']) != (
            specification['address'], specification['bytes']):
        return None
    binding = directory / 'ORIGINAL_FRONTIER_INPUT.json'
    with binding.open('x') as stream:
        json.dump(dict(program=policy['source_program'], private_L1_resource=policy['source_resource_report'],
                       model=program['model'], geometry=program['geometry'],
                       **({"direct_streamed_prefix": direct_prefix} if direct_prefix is not None else {})), stream)
    proof = directory / 'ORIGINAL_PHYSICAL_SMALL_L1_FRONTIER.json'
    selector = Path(__file__).with_name('prepare_physical_small_L1_frontier12084.py')
    environment = dict(os.environ)
    environment.pop('LD_PRELOAD', None)
    environment.pop('PYTHONOPTIMIZE', None)
    subprocess.run([sys.executable, '-B', str(selector), '--binding', str(binding),
        '--resource', policy['source_resource_report']['path'], '--component', str(component),
        '--HOST-review', str(host), '--output', str(proof)],
        env=environment, capture_output=True, text=True, check=True)
    candidate["experimental_private_L1_workspace"] = policy
    authorities = dict(component=pin(component / 'RESULT.json'), execution=pin(component / 'EXECUTION.json'),
                       HOST_review=pin(host))
    candidate = bind_original_small_guards(candidate, authorities, directory=directory / 'runtime-guards',
                                           observed_normal_pool_conflict=True)
    candidate[PHYSICAL_FRONTIER_PROOF] = pin(proof)
    return candidate


def original_guarded_frontier_dependencies(program):
    identity = program[PHYSICAL_FRONTIER_PROOF]
    if pin(identity['path']) != identity:
        raise ValueError('Original physical Small-L1 frontier proof changed')
    proof = read(identity['path'])
    policy = program['experimental_private_L1_workspace']
    guards = program['experimental_zero_request_sharded_small_L1_guards']
    if (proof['source_program'] != policy['source_program']
            or proof['source_L1_resource'] != policy['source_resource_report']
            or guards['source_resource_report'] != policy['source_resource_report']
            or proof['source_CB_end'] != policy['source_unreserved_CB_base'] + policy['largest_known_CB_bytes_per_core']
            or guards['normal_L1_pool_top'] != proof['normal_L1_pool_top']
            or guards['physical_L1_end'] != proof['physical_L1_end']):
        raise ValueError('Original physical Small-L1 frontier differs from its runtime guards')
    resource = read(policy['source_resource_report']['path'])
    binding = proof['source_binding']
    if pin(binding['path']) != binding:
        raise ValueError('Original guarded L1 source binding changed')
    direct = read(binding['path']).get('direct_streamed_prefix')
    direct_dependencies = () if direct is None else (direct,)
    return (identity, *direct_dependencies,
            *(proof[key] for key in ('source_program', 'source_L1_resource',
                'source_binding', 'component', 'component_execution', 'HOST_interval_review', 'producer')),
            resource['reused_physical_address_authority'], *resource['original_SDK_accounting_sources_unchanged'])



def bind_original_small_guards(program,proofs,*,directory,observed_normal_pool_conflict=False):
    """Original9009 zero-request inspection and9020 qualified guard binding."""
    if proofs is None:
        return program
    identities={}
    for name in ('component','execution','HOST_review'):
        identity=proofs[name]
        assert pin(identity['path'])==identity
        identities[name]=read(identity['path'])
    component,execution,host=identities['component'],identities['execution'],identities['HOST_review']
    assert execution['observed']['exit_code']==0 and execution['source_runtime_inputs_unchanged']
    assert execution['observed']['safety_event'] is None and component['device_closed']
    assert component['status']=='FULL_SIZE_SHARDED_SMALL_L1_PRIVATE_AND_FOREIGN_SIGNED_WORDS_EXACT'
    assert component['private_root_poisoned_and_compared_bytes']==component['foreign_holder_compared_bytes']==component['actual_L1_banks']*4096
    assert host['status']=='HOST_CB_INTERVAL_BOUNDARIES_AND_NEGATIVES_PASS'
    resource_identity=program['experimental_private_L1_workspace']['source_resource_report']
    assert pin(resource_identity['path'])==resource_identity
    resource=read(resource_identity['path'])
    assert not resource['private_L1_source_operations']
    rows=[]
    prefixes = program.get('experimental_device_prefix_initializers', {}).get('modules', ())
    for module in [*program['modules'], *prefixes]:
        metadata=module['metadata']
        assert pin(metadata['path'])==metadata
        def visit(value,path):
            if isinstance(value,dict):
                config=value.get('memory_config',{})
                if config.get('buffer_type')in('L1','L1Small','L1_SMALL'):
                    rows.append(dict(module=module.get('binary_id', module['image'].get('binary_id')),
                                     path=path,config=config))
                for key,child in value.items():
                    visit(child,path+'/'+str(key))
            elif isinstance(value,list):
                for index,child in enumerate(value):
                    visit(child,path+'/'+str(index))
        visit(read(metadata['path']),'')
    assert not rows,('SOURCE_L1_TENSOR_DESCRIPTORS_REQUIRE_ANOTHER_POLICY',rows[:4])
    cb_end=resource['unreserved_CB_base']+resource['largest_known_CB_bytes_per_core']
    normal_top,physical_end=resource['normal_L1_top_address'],resource['physical_L1_end']
    assert 0<cb_end and normal_top<physical_end
    if observed_normal_pool_conflict:
        segment, = component['private_root']['physical_segments_base_and_per_core_bytes']
        first, size = segment
        second = component['foreign_address_per_core']
        assert size==component['foreign_bytes_per_core']==4096
        assert normal_top<=min(first,second) and max(first,second)+size<=physical_end
        assert abs(first-second)>=size and cb_end<=min(first,second)
    else:
        assert cb_end<=normal_top
    assert physical_end-normal_top>=2*4096
    key='experimental_zero_request_sharded_small_L1_guards'
    assert key not in program
    program[key]=dict(contract='ZERO_REQUEST_SHARDED_SMALL_L1_GUARDS_V1',
        source_resource_report=resource_identity,source_static_L1_and_small_tensor_outputs_absent=True,
        normal_L1_pool_top=normal_top,physical_L1_end=physical_end)
    directory=Path(directory);directory.mkdir()
    with(directory/'ORIGINAL_SMALL_GUARD_BINDING.json').open('x')as stream:
        json.dump(dict(proofs=proofs,source_resource_report=resource_identity,
            metadata_modules_checked=len(program['modules'])+len(prefixes),
            source_CB_end=cb_end,normal_L1_pool_top=normal_top,physical_L1_end=physical_end,
            actual_CB_and_runtime_zero_request_guards_preserved=True,new_hardware_acceptance=False,ready=False),stream,indent=2)
        stream.write('\n')
    return program
