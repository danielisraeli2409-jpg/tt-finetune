"""Observe the original mixed functional/lifted dropout affine composition."""

import torch
from peft.tuners.lora.layer import Linear

from .dense_attention_semantics import observe_original_torch_functions
from .dense_block_observation import observe_dense_block_contract
from .dense_compiled_dropout_selection import promoted_functional_ordinal_topology
from .dense_external_mask import observe_dense_external_masks
from .dense_input_edges import observe_dense_input_edges
from .dense_mlp_activation_observation import observe_dense_mlp_activation
from .dense_ordinal_affine_engine import PromotedOrdinalLayerBinding, verify_promoted_ordinal_geometry
from .dense_ordinal_mha_memory import ordinal_mha_memory_estimate
from .dense_ordinal_mqa_attention import COMPACT
from .dense_output_dropout import observe_dense_output_dropout
from .dense_phased_dropout import PromotedProbabilityDropoutPlan, SeedPhase
from .dense_promoted_observation import observe_ordinal_dropout_sites, observe_promoted_plain_output
from .dense_promoted_profile import OrdinalAffineStochasticProfile, verify_promoted_input_tree
from .dense_two_axis_phased_attention import PhasedTwoAxisPlan
from .execution_planner import HardwareCapabilities
from .physical_memory_policy import estimated_memory_rejected, planning_capacity_bytes, PARALLEL_AFFINE_STORAGE
from .public_training_memory_policy import choose_ordinal_training_storage, ordinal_storage_geometry


CONTRACT = 'original_ordinal_affine_grouped_functional_two_axis_v1'


def _block_bindings(model, canonical):
    blocks = []
    for mapping, layer in zip(canonical.mapping.layers, canonical.layers, strict=True):
        # Exact original mixed Linear computation is a narrower contract than
        # the canonical geometry of an arbitrary fused or PEFT projection.
        for projection in layer.projections:
            owner = model.get_submodule(projection.path)
            if (type(owner) is not Linear or type(owner.get_base_layer()) is not torch.nn.Linear
                    or getattr(owner.forward,'__func__',None) is not Linear.forward
                    or getattr(owner.get_base_layer().forward,'__func__',None) is not torch.nn.Linear.forward
                    or projection.source_storage_layout != 'out_in'
                    or projection.dora_magnitude is not None or projection.lora_dropout_source_module is not None
                    or projection.trainable_source_module is not None):
                raise ValueError('promoted affine needs its actual plain mixed Linear and LoRA callers')
        norm_modules = tuple(model.get_submodule(norm.path) for norm in (layer.input_norm, layer.post_norm))
        if any(type(module) is not torch.nn.LayerNorm
               or getattr(module.forward,'__func__',None) is not torch.nn.LayerNorm.forward
               or module.weight is None or module.weight.requires_grad
               or module.bias is None or module.bias.requires_grad for module in norm_modules):
            raise ValueError('promoted affine needs the actual frozen high-level LayerNorm callers')
        namespace = f'decoder.layer.{mapping.index}.block'
        block = observe_dense_block_contract(model,mapping,hidden_features=canonical.architecture.hidden_size,
            dropout_namespace=namespace)
        attention_residual = ('add',('attention',),('input',))
        if (block.dropout_sites or block.attention_norm != 'input' or block.mlp_norm != 'post'
                or block.mlp_source_tree != attention_residual
                or block.output_tree != ('add',attention_residual,('mlp',))):
            raise ValueError('promoted affine residual or dropout operand order differs')
        activation = observe_dense_mlp_activation(model,mapping)
        activation.direct_gelu_kind()
        blocks.append((block,activation,norm_modules))
    return tuple(blocks)


@observe_original_torch_functions()
def observe_promoted_functional_ordinal_profile(model, canonical, *, sequence_buckets,
                                                budget_bytes=None, batch_size=1):
    from native_engine.source_rng import clock_contracts
    from .dense_qkv_observation import observe_fused_qkv_layout

    d = canonical.architecture
    buckets = tuple(sorted(set(sequence_buckets)))
    if (not promoted_functional_ordinal_topology(d,batch_size) or canonical.global_projections
            or canonical.final_norm is None or canonical.lm_head_bias is not None
            or not buckets or any(type(s) is not int or s <= 0 or s % 32 for s in buckets)):
        raise ValueError('functional ordinal affine needs its actual tiled sequential geometry')
    final = model.get_submodule(canonical.final_norm.path)
    if (type(final) is not torch.nn.LayerNorm or final.weight is None or final.bias is None
            or final.weight.requires_grad or final.bias.requires_grad):
        raise ValueError('functional ordinal affine needs its frozen final LayerNorm')
    budget_bytes = (planning_capacity_bytes(HardwareCapabilities().dram_bytes,planning_domain=PARALLEL_AFFINE_STORAGE)
                    if budget_bytes is None else budget_bytes)
    output = dict(observe_promoted_plain_output(model,canonical),
                  actual_final_norm_epsilon=canonical.final_norm.epsilon)
    blocks = _block_bindings(model,canonical)
    plans, rosters, probability, bindings = {}, {}, {}, {}
    root = clock_contracts()['single_phase']['schedule']['root_seed']
    for sequence in buckets:
        # Prove the existing compact key-validity format on unequal valid
        # spans. Real frames are independently bound by the public data path.
        valid = torch.ones((batch_size,sequence),dtype=torch.bool)
        valid[0,-1] = False
        valid[-1,-2:] = False
        observed = observe_dense_external_masks(model,canonical,tokens=sequence,
            batch_size=batch_size,key_validity=valid,discover_promoted=True)
        sites = {index: execution.probability_dropout for index,(execution,_) in observed.items()}
        roster = observe_ordinal_dropout_sites(model,canonical,tokens=sequence,batch_size=batch_size,
                                               functional_sites=sites)
        input_plan = observe_dense_input_edges(model,canonical,sequence_length=sequence,
            batch_size=batch_size,dropout_namespace='promoted.input')
        verify_promoted_input_tree(input_plan)
        by_role = {(row['layer'],row['role']): row['probability'] for row in roster}
        if by_role[None,'input'] != input_plan.dropout_sites[0].probability:
            raise ValueError('functional ordinal embedding mask differs from its observed ordinal consumer')
        layer_bindings = []
        for index, (block,activation,norms) in enumerate(blocks):
            actual, mask = observed[index]
            mapping = canonical.mapping.layers[index]
            attention = model.get_submodule(mapping.attention_path)
            projection = mapping.projection('qkv').path.removeprefix(mapping.attention_path+'.')
            for output_role, roles, path, roster_role in (
                    ('o',('qkv','o'),mapping.attention_path,'attention_output'),
                    ('mlp_down',('mlp_up','mlp_down'),mapping.mlp_path,'mlp_output')):
                projections = tuple(mapping.projection(role) for role in roles)
                output_mask = observe_dense_output_dropout(model.get_submodule(path),
                    projection_attributes={p.role:p.path.removeprefix(path+'.') for p in projections},
                    projection_widths={p.role:p.output_features for p in projections},
                    output_role=output_role,hidden_features=d.hidden_size,namespace=f'layer{index}.{output_role}',
                    batch_size=batch_size,projection_dtype=torch.float32,
                    probability_site=sites[index] if output_role=='o' else None)
                if len(output_mask.sites)!=1 or output_mask.sites[0].probability!=by_role[index,roster_role]:
                    raise ValueError('functional ordinal block masks differ from their observed ordinal consumers')
            fused = observe_fused_qkv_layout(attention,projection_attribute=projection,
                query_heads=d.attention_heads,kv_heads=d.kv_heads,head_dimension=d.head_dimension,
                hidden_dimension=d.hidden_size,batch_size=batch_size)
            if fused.layout is None or fused.layout.ordering != 'concat_qkv':
                raise ValueError(f'functional ordinal fused projection is not represented: {fused.reason}')
            layer_bindings.append(PromotedOrdinalLayerBinding(
                PhasedTwoAxisPlan(d.attention_heads,sequence,d.head_dimension,torch.float32,sites[index],
                    batch_size=batch_size,execution=actual,mask=mask,kv_heads=d.kv_heads),
                fused.layout,activation,*norms))
        plans[sequence], rosters[sequence], bindings[sequence] = input_plan, roster, tuple(layer_bindings)
        # The freshly clipped one-microbatch loop has three original graph
        # marks: batch preparation, post-backward sync, and optimizer step.
        # One whole-forward graph reserves all of its functional sites.
        probability[sequence] = PromotedProbabilityDropoutPlan(root,3,(SeedPhase('forward',1),),
            tuple(sites[index] for index in range(len(blocks))))
    attention_plans={sequence:tuple(row.attention for row in bindings[sequence]) for sequence in buckets}
    memory=choose_ordinal_training_storage(owner_contract=CONTRACT,
        geometry=ordinal_storage_geometry(canonical,buckets,batch_size),budget_bytes=budget_bytes,
        evaluate=lambda: ordinal_mha_memory_estimate(canonical,buckets,batch_size=batch_size,
            promoted_attention=attention_plans))
    if estimated_memory_rejected(memory['estimated_device_bytes'],budget_bytes):
        raise ValueError('promoted functional ordinal estimate exceeds development budget')
    observations = tuple(dict(layer=index,attention=layer.attention.execution.provenance(),
        mask=layer.attention.mask.provenance(),residual_tree=blocks[index][0].output_tree)
        for index,layer in enumerate(bindings[buckets[0]]))
    profile = OrdinalAffineStochasticProfile(canonical,plans,rosters,observations,output,memory,budget_bytes,
        attention_memory_policy=COMPACT,batch_size=batch_size,promoted_probability_plans=probability,
        promoted_layer_bindings=bindings)
    for sequence in buckets:
        verify_promoted_ordinal_geometry(profile,canonical,batch_size,sequence)
    return profile
