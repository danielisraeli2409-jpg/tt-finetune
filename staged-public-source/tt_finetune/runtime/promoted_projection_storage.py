"""Owned promoted-projection destinations, not a measured allocator peak.

The FP32-base/BF16-adapter projection caches five distinct BF16 destinations.
Use their actual rectangular geometry, including physical rank/bank padding.
Saved source/rank checkpoints and active FP32 base arithmetic remain separate
reserves. No allocation, tensor read, alias credit or numerical operation here.
"""
from dataclasses import dataclass

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .physical_geometry import RankGeometry


CONTRACT = 'promoted_projection_five_owned_BF16_destinations_v1'


@dataclass(frozen=True)
class PromotedProjectionDestinations:
    tokens: int
    inputs: int
    outputs: int
    logical_rank: int

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 or n % 32
               for n in (self.tokens, self.inputs, self.outputs)):
            raise ValueError('promoted destination storage needs actual tiled rows/features')
        RankGeometry(self.logical_rank)

    @property
    def shapes(self):
        return dict(delta=(self.tokens, self.outputs),
            rank=(self.tokens, RankGeometry(self.logical_rank).physical_rank),
            dx_adapter=(self.tokens, self.inputs),
            da=(self.logical_rank, self.inputs),
            db=(self.outputs, self.logical_rank))

    def provenance(self):
        destinations = {name: dict(shape=list(shape), dtype=str(torch.bfloat16),
            physical_tiled_bank_aligned_bytes=tiled_interleaved_dram_bytes(
                shape, torch.bfloat16, bank_count=8, alignment_bytes=64))
            for name, shape in self.shapes.items()}
        total = sum(row['physical_tiled_bank_aligned_bytes'] for row in destinations.values())
        return dict(contract=CONTRACT, projection_rows=self.tokens, inputs=self.inputs,
            outputs=self.outputs, logical_rank=self.logical_rank,
            physical_rank=RankGeometry(self.logical_rank).physical_rank,
            destinations=destinations, persistent_destination_bytes=total,
            five_distinct_owned_destinations=True, checkpoint_or_frozen_weight_alias_credit_bytes=0,
            active_FP32_base_and_saved_checkpoint_storage_NOT_included=True,
            actual_allocator_peak='UNKNOWN')


def layer_projection_destination_storage(layer, *, tokens):
    """One reservation for each actual canonical projection, no role guesses."""
    rows = []
    for projection in layer.projections:
        weight = projection.weight_out_in
        if (not isinstance(weight, torch.Tensor) or weight.ndim != 2
                or weight.dtype != torch.bfloat16 or weight.requires_grad):
            raise ValueError('promoted destination storage needs the actual frozen BF16 matrix')
        outputs, inputs = weight.shape
        if getattr(projection,'trainable_source_module',None)is not None:
            rows.append(dict(role=projection.role,contract='complete_source_module_destinations_v1',
                projection_rows=tokens,inputs=inputs,outputs=outputs,
                logical_rank=projection.logical_rank,persistent_destination_bytes=0,
                fixed_five_DPS_contract_applicable=False,
                source_expression_workspace_accounted_in_joint_projection_workspace=True,
                actual_compiler_private_physical_peak='UNKNOWN'))
            continue
        item = PromotedProjectionDestinations(tokens, inputs, outputs, projection.logical_rank).provenance()
        rows.append(dict(role=projection.role, **item))
    if not rows or len({row['role'] for row in rows}) != len(rows):
        raise ValueError('promoted destination storage needs distinct actual projection roles')
    return dict(contract=CONTRACT, projections=rows,
        persistent_destination_bytes=sum(row['persistent_destination_bytes'] for row in rows),
        alias_credit_bytes=0, source_owned_geometry_NOT_physical_peak=True)


def projection_destination_census(projection):
    """Inspect created cache metadata without allocating or reading any values.

    Empty/partial caches are explicitly incomplete. Extra replay destinations
    are reported as unrepresented, never hidden inside a five-buffer claim.
    This is not proof of physical allocation or deduplication of tensor aliases.
    """
    from .dense_projection import DenseDestinations, DenseProjectionOwner
    from .dense_promoted_lora_projection import PromotedLoRAProjection
    from .dense_lora_input_dropout import DenseLoRAInputDropoutProjection
    from .dense_joint_stochastic import JointTypedProjectionPort
    if isinstance(projection,JointTypedProjectionPort):projection=projection.owner
    from .dense_first_bf16_parallel_block import FirstBF16Projection
    if isinstance(projection,FirstBF16Projection):projection=projection.owner
    from .dense_mixed_sequential_block import MixedBF16Projection
    if isinstance(projection,MixedBF16Projection):projection=projection.owner
    if type(projection) is DenseProjectionOwner:
        return _ordinary_projection_destination_census(projection)
    from .dense_fp32_rank_lora import FP32RankLoRAProjection
    if isinstance(projection,FP32RankLoRAProjection):
        return _mixed_projection_destination_census(projection)
    from .dense_dora_projection import DenseDoRAProjection
    from .dense_full_module_projection import DenseFullModuleProjection
    if isinstance(projection,DenseFullModuleProjection):
        from .dense_full_projection_census import full_projection_destination_census
        return full_projection_destination_census(projection)
    if isinstance(projection,(DenseLoRAInputDropoutProjection,DenseDoRAProjection)):
        return _typed_projection_destination_census(projection)
    if (not isinstance(projection, PromotedLoRAProjection)
            or not isinstance(projection.destinations, DenseDestinations)):
        raise ValueError('promoted destination census requires its actual typed projection/cache')
    plan = PromotedProjectionDestinations(
        projection.tokens, projection.inputs, projection.outputs, projection.rank)
    cache = projection.destinations
    prefixes = []
    while hasattr(cache, 'parent'):
        prefixes.append(cache.prefix)
        cache = cache.parent
    prefix = '.'.join(reversed(prefixes))
    if prefix:
        prefix += '.'
    values = {key[len(prefix):]: value for key, value in cache.values.items() if key.startswith(prefix)}
    found = {}
    for name, shape in plan.shapes.items():
        if name not in values:
            continue
        value = values[name]
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.dtype != torch.bfloat16 or value.device != projection.device):
            raise ValueError('created promoted destination differs from its owned shape/dtype/device')
        found[name] = dict(shape=list(value.shape), dtype=str(value.dtype), device=str(value.device))
    missing = sorted(set(plan.shapes)-set(found))
    extra = sorted(set(values)-set(plan.shapes))
    return dict(**plan.provenance(), namespace=cache.namespace, scope_prefix=prefix,
        created_destinations=found, missing_destinations=missing, unrepresented_cached_names=extra,
        complete_five_destination_cache=not missing and not extra,
        metadata_only_no_tensor_reads_or_allocations=True, physical_allocation_NOT_proven_by_census=True)


def _ordinary_projection_destination_census(projection):
    """Report an actual BF16 owner's cache, without a promoted DPS claim.

    Mixed-precision chains contain ordinary BF16 first-layer projections.
    Their numerical owner is unchanged; the promoted five-buffer schema does
    not describe their actual names or checkpoint roots.
    """
    from .dense_projection import DenseDestinations
    cache=projection.destinations
    if not isinstance(cache,DenseDestinations):
        raise ValueError('ordinary projection census needs its actual owned cache')
    prefixes=[projection.projection.path]
    while hasattr(cache,'parent'):
        prefixes.append(cache.prefix);cache=cache.parent
    prefix='.'.join(reversed(prefixes))+'.'
    created={}
    for name,value in cache.values.items():
        if not name.startswith(prefix):continue
        identity=cache._identities.get(name)
        if (identity is None or not isinstance(value,torch.Tensor)
                or tuple(value.shape)!=identity[1] or value.dtype!=identity[2]
                or value.device!=projection.device):
            raise ValueError('ordinary projection cache differs from its owned identity')
        created[name[len(prefix):]]=dict(shape=list(value.shape),dtype=str(value.dtype),
            device=str(value.device),physical_tiled_bank_aligned_bytes=tiled_interleaved_dram_bytes(
                tuple(value.shape),value.dtype,bank_count=8,alignment_bytes=64))
    return dict(contract='ordinary_BF16_projection_owned_destination_metadata_v1',
        namespace=cache.namespace,scope_prefix=prefix,projection_rows=projection.tokens,
        inputs=projection.inputs,outputs=projection.outputs,logical_rank=projection.logical_rank,
        created_destinations=created,persistent_destination_bytes=sum(
            row['physical_tiled_bank_aligned_bytes']for row in created.values()),
        missing_destinations=[],unrepresented_cached_names=[],
        complete_five_destination_cache=False,five_destination_contract_applicable=False,
        complete_projection_ownership_census=False,
        ownership_scope='CREATED_CACHE_METADATA_ONLY;LIVE_PARAMETER_AND_CHECKPOINT_ROOTS_NOT_CENSUSED',
        physical_alias_credit_bytes=0,physical_allocation_NOT_proven_by_census=True,
        metadata_only_no_tensor_reads_or_allocations=True,actual_allocator_peak='UNKNOWN')


def _mixed_projection_destination_census(projection):
    """Report existing phased-owner cache metadata without a five-DPS claim."""
    from .dense_projection import DenseDestinations
    cache=projection.destinations
    if not isinstance(cache,DenseDestinations):
        raise ValueError('mixed projection census needs its actual owned cache')
    prefixes=[]
    while hasattr(cache,'parent'):
        prefixes.append(cache.prefix);cache=cache.parent
    prefix='.'.join(reversed(prefixes));prefix=prefix+'.'if prefix else''
    created={}
    for name,value in cache.values.items():
        if not name.startswith(prefix):continue
        identity=cache._identities.get(name)
        if (identity is None or not isinstance(value,torch.Tensor)
                or tuple(value.shape)!=identity[1] or value.dtype!=identity[2]
                or value.device!=projection.device):
            raise ValueError('mixed projection cache differs from its owned identity')
        created[name[len(prefix):]]=dict(shape=list(value.shape),dtype=str(value.dtype),
            device=str(value.device),physical_tiled_bank_aligned_bytes=tiled_interleaved_dram_bytes(
                tuple(value.shape),value.dtype,bank_count=8,alignment_bytes=64))
    return dict(contract='mixed_precision_projection_owned_destination_metadata_v1',
        namespace=cache.namespace,scope_prefix=prefix,projection_rows=projection.tokens,
        inputs=projection.inputs,outputs=projection.outputs,logical_rank=projection.logical_rank,
        created_destinations=created,persistent_destination_bytes=sum(
            row['physical_tiled_bank_aligned_bytes']for row in created.values()),
        missing_destinations=[],unrepresented_cached_names=[],
        complete_five_destination_cache=False,five_destination_contract_applicable=False,
        complete_projection_ownership_census=False,
        ownership_scope='CREATED_CACHE_METADATA_ONLY;LIVE_PARAMETER_AND_CHECKPOINT_ROOTS_NOT_CENSUSED',
        physical_alias_credit_bytes=0,physical_allocation_NOT_proven_by_census=True,
        metadata_only_no_tensor_reads_or_allocations=True,actual_allocator_peak='UNKNOWN')


def _typed_projection_destination_census(projection):
    """Actual expression roots, saved generations and every scoped cache entry.

    Typed replay has no five-buffer DPS contract. Its frozen operands, live
    adapter roots, original coefficient and saved expression bindings are
    reported explicitly instead. Tensor-wrapper grouping is not storage-alias
    or physical allocator evidence, and gives no physical alias credit.
    """
    from .dense_projection import DenseDestinations
    from .dense_projection_expression import ProjectionExpressionOwner,projection_expression_memory
    cache=projection.destinations
    if not isinstance(cache,DenseDestinations)or not isinstance(projection.replay,ProjectionExpressionOwner):
        raise ValueError('typed projection census requires its actual typed owner/cache')
    expression=projection.expression;prefixes=[]
    while hasattr(cache,'parent'):
        prefixes.append(cache.prefix);cache=cache.parent
    prefix='.'.join(reversed(prefixes));prefix=prefix+'.'if prefix else''
    values={key[len(prefix):]:value for key,value in cache.values.items()if key.startswith(prefix)}
    groups={};rows={};missing=[]
    def register(name,value,shape,dtype):
        if (not isinstance(value,torch.Tensor)or tuple(value.shape)!=tuple(shape)
                or value.dtype!=dtype or value.device!=projection.device):
            raise ValueError('created typed projection root differs from its owned shape/dtype/device')
        group=groups.setdefault(id(value),len(groups));padded=(1,)*max(0,2-value.ndim)+tuple(value.shape)
        rows[name]=dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device),
            tensor_wrapper_group=group,physical_tiled_bank_aligned_bytes=tiled_interleaved_dram_bytes(
                padded,value.dtype,bank_count=8,alignment_bytes=64))
    def root(name,value):
        index=expression.root_names.index(name)
        register(name,value,expression.root_shapes[index],expression.root_dtypes[index])
    # The physical frozen owner uses canonical out/in storage. The expression
    # state below separately reports the actual source-oriented root/view.
    weight=projection.projection.weight_out_in
    register('owner.frozen_weight',projection.weight,weight.shape,weight.dtype)
    if projection.bias is not None:
        bias_index=expression.root_names.index('bias')
        register('owner.bias',projection.bias,expression.root_shapes[bias_index],expression.root_dtypes[bias_index])
    expected=set(expression.root_names)-{'input','output_gradient',*expression.runtime_input_names}
    current=projection.replay.current
    if current is None:missing.extend('state.'+name for name in sorted(expected))
    else:
        if set(current)!=expected:raise ValueError('typed projection state census differs from every declared root')
        for name,value in current.items():
            index=expression.root_names.index(name)
            register('state.'+name,value,expression.root_shapes[index],expression.root_dtypes[index])
        if projection.a is not current['a']or projection.b is not current['b']:
            raise ValueError('typed projection adapter aliases differ from current generation authority')
    if 'dropout_coefficient'in expression.runtime_input_names:
        if projection.coefficient is None:missing.append('dropout_coefficient')
        else:root('dropout_coefficient',projection.coefficient)
    elif projection.coefficient is not None:
        raise ValueError('Typed source owner cannot retain an undeclared coefficient root')
    if 'magnitude'in expected and current is not None and projection.magnitude is not current['magnitude']:
        raise ValueError('Typed DoRA magnitude alias differs from its evolving parameter authority')
    pending=projection.replay.pending
    if pending is not None:
        if (pending.generation!=projection.generation or pending.expression_sha256!=expression.sha256
                or tuple(index for index,_ in pending.bindings)!=expression.saved_indices):
            raise ValueError('typed projection saved census differs from actual expression/generation')
        nodes={node.index:node for node in(*expression.forward_nodes,*expression.backward_nodes)}
        for index,value in pending.bindings:
            if index in nodes:shape,dtype=nodes[index].shape,nodes[index].dtype
            else:shape,dtype=expression.root_shapes[index],expression.root_dtypes[index]
            register('saved.'+str(index),value,shape,dtype)
    created={}
    for name,value in values.items():
        absolute=prefix+name;identity=cache._identities.get(absolute)
        if identity is None:raise ValueError('typed projection cache root has no owned identity metadata')
        register('cache.'+name,value,identity[1],identity[2]);created[name]=rows['cache.'+name]
    reference_bytes=sum(row['physical_tiled_bank_aligned_bytes']for row in rows.values())
    return dict(contract='typed_projection_expression_owned_roots_and_destinations_v1',
        expression_sha256=expression.sha256,namespace=cache.namespace,scope_prefix=prefix,
        projection_rows=projection.tokens,inputs=projection.inputs,outputs=projection.outputs,
        logical_rank=projection.logical_rank,created_destinations=created,
        expected_fixed_DPS_destinations=0,persistent_destination_bytes=sum(
            row['physical_tiled_bank_aligned_bytes']for row in created.values()),
        owned_tensor_references=rows,owned_tensor_reference_count=len(rows),
        distinct_retained_tensor_wrappers=len(groups),all_reference_reserve_bytes=reference_bytes,
        declared_expression_workspace=projection_expression_memory(expression),
        missing_owned_roots=sorted(missing),missing_destinations=[],
        unrepresented_cached_names=sorted(values),
        complete_five_destination_cache=False,five_destination_contract_applicable=False,
        complete_projection_ownership_census=not missing and not values,
        saved_generation=None if pending is None else pending.generation,
        physical_alias_credit_bytes=0,physical_allocation_NOT_proven_by_census=True,
        metadata_only_no_tensor_reads_or_allocations=True,actual_allocator_peak='UNKNOWN')


def chain_projection_destination_census(chains):
    """All constructed physical buckets; distinct layers keep distinct roots."""
    buckets = {}
    for sequence, chain in chains.items():
        layers = []
        for index, block in enumerate(chain.layers):
            rows = {role: projection_destination_census(owner)
                for role, owner in block.projections.items()}
            layers.append(dict(layer=index, projections=rows,
                complete_five_destination_caches=bool(rows) and all(
                    row['complete_five_destination_cache'] for row in rows.values()),
                complete_projection_ownership_censuses=bool(rows)and all(row.get(
                    'complete_projection_ownership_census',row['complete_five_destination_cache'])for row in rows.values())))
        buckets[sequence] = layers
    return dict(contract=CONTRACT, constructed_buckets=buckets,
        complete_five_destination_caches=bool(buckets) and all(
            layers and all(layer['complete_five_destination_caches'] for layer in layers)
            for layers in buckets.values()),
        complete_projection_ownership_censuses=bool(buckets)and all(layers and all(
            layer['complete_projection_ownership_censuses']for layer in layers)for layers in buckets.values()),
        metadata_only_no_tensor_reads_or_allocations=True, actual_physical_peak='UNKNOWN')
