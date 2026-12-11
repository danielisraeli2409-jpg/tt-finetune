"""Metadata census of actual complete projection roots, not allocator proof."""
import torch


def full_projection_destination_census(projection):
    from .dense_full_module_projection import DenseFullModuleProjection
    from .dense_projection import DenseDestinations
    from .dense_trainable_modules import trainable_module_memory,TrainableModuleOwner
    from .native_source_storage_owner import SourceStorageModuleLifecycle
    from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
    if not isinstance(projection,DenseFullModuleProjection)or not isinstance(projection.destinations,DenseDestinations):
        raise ValueError('Complete projection census needs its actual module/cache owner')
    owner=projection.owner
    if not isinstance(owner,(TrainableModuleOwner,SourceStorageModuleLifecycle)):
        raise ValueError('Complete projection census cannot infer an unknown source lifecycle')
    observation=owner.observation;expression=observation.expression
    groups={};rows={};missing=[]
    def register(name,value,*,role=None):
        if not isinstance(value,torch.Tensor)or value.device!=projection.device:
            raise ValueError('Complete projection retains a non-owned device tensor')
        if role is not None:
            index=expression.root_names.index(role)
            if tuple(value.shape)!=expression.root_shapes[index]or value.dtype!=expression.root_dtypes[index]:
                raise ValueError('Complete projection root differs from its actual source port')
        group=groups.setdefault(id(value),len(groups));shape=tuple(value.shape)
        rows[name]=dict(shape=list(shape),dtype=str(value.dtype),device=str(value.device),
            tensor_wrapper_group=group,source_dtype_bank_reserve_estimate_bytes=tiled_interleaved_dram_bytes(
                (1,)*max(0,2-value.ndim)+shape,value.dtype,bank_count=8,alignment_bytes=64))
    def mapping(prefix,values):
        for role,value in values.items():register(prefix+role,value,role=role)
    mapping('frozen.',owner.frozen)
    current=owner.replay.current
    expected=set(expression.root_names)-{'input','output_gradient',*expression.runtime_input_names}
    if current is None:missing.extend('current.'+name for name in sorted(expected))
    else:
        if set(current)!=expected:raise ValueError('Complete projection census lost an actual current root')
        mapping('current.',current)
    for name,value in(('weight',projection.weight),('bias',projection.bias)):
        if value is not None:register('projection.'+name,value)
    if projection.coefficient is not None:register('projection.coefficient',projection.coefficient,role='dropout_coefficient')
    elif expression.runtime_input_names:missing.extend(expression.runtime_input_names)
    if isinstance(owner,SourceStorageModuleLifecycle):
        binding=owner.parameter_binding
        if binding is not None and binding.inputs is not None:
            binding.require_current(binding.inputs)
            for index,(root,value)in enumerate(zip(binding.roots,binding.inputs,strict=True)):
                register('private_parameter.'+str(index),root)
                register('parameter_input.'+str(index),value)
        runtime=owner.runtime_binding
        if runtime is not None and runtime.inputs is not None:
            runtime.require_current(runtime.inputs)
            mapping('runtime_buffer.',runtime.roots);mapping('runtime_input.',runtime.inputs)
        for group,values in(('completed_frozen',owner._completed_frozen_views),
                             ('completed_runtime',owner._completed_runtime_views)):
            for index,value in enumerate(values):register(group+'.'+str(index),value)
        if owner.pending is not None:
            owner.pending.verify()
            for index,value in enumerate(owner.pending.tensors):register('saved_source_graph.'+str(index),value)
    elif owner.pending is not None:
        pending=owner.pending
        if pending.generation!=projection.generation or pending.expression_sha256!=owner.observation.expression.sha256:
            raise ValueError('Complete projection census lost the actual saved generation')
        for index,value in pending.bindings:register('saved_expression.'+str(index),value)
    cache=projection.destinations;prefixes=[]
    while hasattr(cache,'parent'):prefixes.append(cache.prefix);cache=cache.parent
    prefix='.'.join(reversed(prefixes));prefix=prefix+'.'if prefix else''
    created={}
    for absolute,value in cache.values.items():
        if not absolute.startswith(prefix):continue
        name=absolute[len(prefix):];identity=cache._identities.get(absolute)
        if identity is None or tuple(value.shape)!=tuple(identity[1])or value.dtype!=identity[2]:
            raise ValueError('Complete projection cache lost its actual destination metadata')
        register('cache.'+name,value);created[name]=rows['cache.'+name]
    return dict(contract='complete_source_module_known_roots_and_destinations_v1',expression_sha256=expression.sha256,
        namespace=cache.namespace,scope_prefix=prefix,projection_rows=projection.tokens,
        inputs=projection.inputs,outputs=projection.outputs,logical_rank=projection.logical_rank,
        actual_source_parameter_order=observation.source_parameter_order,runtime_ports=observation.runtime_ports,
        owned_tensor_references=rows,owned_tensor_reference_count=len(rows),distinct_retained_tensor_wrappers=len(groups),
        all_reference_reserve_bytes=sum(row['source_dtype_bank_reserve_estimate_bytes']for row in rows.values()),
        declared_expression_workspace=trainable_module_memory(observation),created_destinations=created,
        persistent_destination_bytes=sum(row['source_dtype_bank_reserve_estimate_bytes']for row in created.values()),
        expected_fixed_DPS_destinations=0,missing_owned_roots=sorted(missing),missing_destinations=[],
        unrepresented_cached_names=sorted(created),complete_five_destination_cache=False,
        five_destination_contract_applicable=False,known_tensor_root_census_complete=not missing,
        complete_projection_ownership_census=not missing and not(
            isinstance(owner,SourceStorageModuleLifecycle)and owner.pending is not None),
        saved_original_autograd_internal_tensors_NOT_individually_enumerated=(
            isinstance(owner,SourceStorageModuleLifecycle)and owner.pending is not None),
        saved_generation=None if owner.pending is None else owner.pending.generation,
        source_compiler_private_temporary_allocations_NOT_enumerated=True,
        source_dtype_reservation_NOT_observed_BFP_storage=True,physical_alias_credit_bytes=0,
        physical_allocation_NOT_proven_by_census=True,metadata_only_no_tensor_reads_or_allocations=True,
        actual_allocator_peak='UNKNOWN',full_physical_ownership_acceptance=False)
