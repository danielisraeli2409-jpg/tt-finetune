"""Observed partial-QKV FP32 stochastic contract, never model-name admission.

The actual tagged consumer, PEFT callers, backward arrivals, residuals, unary
activation and input/output lineages must all be represented. Capacity is an
explicit estimate, not a measured exclusion or numerical qualification.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import math

import torch

from .dense_input_edges import observe_dense_input_edges
from .dense_promoted_activation_expression import observe_promoted_activation_expression
from .dense_promoted_observation import observe_ordinal_dropout_sites, observe_promoted_plain_output
from .dense_promoted_profile import PromotedStochasticProfile, promoted_memory_estimate

CONTRACT = 'original_tt_fp32_lifted_stochastic_partial_affine_v1'
ARRIVALS = (('kv', 'adapter'), ('kv', 'base'), ('q', 'adapter'), ('q', 'base'))


def promoted_partial_stochastic_topology(d):
    """Check the topology shared by declaration and loaded profile selection."""
    return (d.norm_kind == 'layer_norm' and d.block_norm_placement == 'sequential_pre_norm'
        and d.mlp_kind == 'ordinary' and not d.rope.uses_rope and d.attention_qk_norm is None
        and not d.local_attention_layers and d.attention_window is None and d.moe is None
        and d.head_dimension % 32 == 0)


def is_promoted_partial_stochastic_candidate(model, canonical):
    d = canonical.architecture
    return (promoted_partial_stochastic_topology(d) and d.kv_heads == 1
        and not canonical.global_projections and canonical.final_norm is not None
        and canonical.lm_head_bias is None and bool(canonical.layers)
        and all({p.role for p in layer.projections} == {'q', 'kv', 'o', 'mlp_up', 'mlp_down'}
            and all(p.source_storage_layout == 'in_out' for p in layer.projections)
            for layer in canonical.layers)
        and any(type(module) is torch.nn.Dropout and module.p > 0 for module in model.modules()))


def observe_promoted_partial_attention(model, canonical, *, layer, partial_observation):
    from .dense_attention_semantics import observe_attention_execution_contract
    from .dense_eager_mask import _MaskLineage, _table_contract
    mapping = canonical.mapping.layers[layer]
    descriptor = canonical.architecture.for_layer(layer)
    attributes = {role: mapping.projection(role).path.removeprefix(mapping.attention_path + '.') for role in ('q', 'kv')}
    lineage = _MaskLineage()
    with lineage:
        contract = observe_attention_execution_contract(model.get_submodule(mapping.attention_path),
            projection_attributes=attributes, query_heads=descriptor.attention_heads,
            kv_heads=descriptor.kv_heads, head_dimension=descriptor.head_dimension,
            hidden_dimension=descriptor.hidden_size, dropout_namespace=f'decoder.layer.{layer}.promoted_attention',
            _partial_projection_observation=partial_observation, _promoted_fp32=True)
    contract.requires_promoted_fp32_eager(descriptor.head_dimension)
    if len(lineage.conditions) != 1 or lineage.conditions[0] is None:
        raise ValueError('promoted partial attention needs one actual complete causal Boolean table')
    mask = _table_contract(*lineage.conditions[0])
    if mask.window is not None or mask.mask_fill != torch.finfo(torch.float32).min:
        raise ValueError('promoted partial attention needs actual full causal FP32 where fill')
    return contract, mask


@dataclass(frozen=True)
class PromotedPartialStochasticProfile(PromotedStochasticProfile):
    activation_plans: tuple
    attention_memory_policy: str = 'legacy_full_matrix'
    batch_size: int = 1

    def provenance(self):
        value = super().provenance()
        value.update(contract=CONTRACT, attention_geometry='actual_flattened_3D_MQA',
            attention_backward_owner='owned_fp32_partial_flattened_mqa',
            input_adjoint_arrivals=ARRIVALS, actual_unary_activations=[p.provenance() for p in self.activation_plans])
        if self.attention_memory_policy != 'legacy_full_matrix':
            value.update(selected_attention_memory_policy=self.attention_memory_policy,
                attention_backward_owner='owned_fp32_partial_flattened_mqa_two_axis_ordinal')
        if self.batch_size != 1:
            value.update(batch_size=self.batch_size, projection_rows='B*S',
                KV_reduction='one_head_major_H*S_reduction_per_example', optimizer_parameter_authorities=1)
        from .promoted_activation_storage import activation_storage_provenance
        storage=[activation_storage_provenance(plan) for plan in self.activation_plans]
        if any(item is not None for item in storage):
            value['activation_checkpoint_storage']=storage
        return value


def observe_promoted_partial_stochastic_profile(model, canonical, *, sequence_buckets, budget_bytes=None,
        attention_memory_policy=None, batch_size=1):
    from peft.tuners.lora.layer import Linear
    from transformers.pytorch_utils import Conv1D
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    from .dense_ordinary_layer import DenseOrdinaryLayer
    from .dense_dropout import DenseDropoutController
    from .dense_mlp_activation_observation import observe_dense_mlp_activation
    from .execution_planner import HardwareCapabilities
    if not is_promoted_partial_stochastic_candidate(model, canonical):
        raise ValueError('actual state does not represent the distinct promoted partial stochastic profile')
    from .dense_promoted_norm_roster import promoted_norm_source_profile,add_source_norm_resource_reserve
    model,source_norm_roster=promoted_norm_source_profile(model,canonical)
    buckets = tuple(sorted(set(sequence_buckets)))
    if (not buckets or any(type(s) is not int or s <= 0 or s % 32 for s in buckets)
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('promoted partial profile needs actual tiled physical buckets')
    budget_bytes = HardwareCapabilities().dram_bytes if budget_bytes is None else budget_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError('promoted partial profile needs an explicit positive memory budget')
    from .dense_ordinal_mqa_attention import selected_policy, COMPACT, LEGACY
    policy = selected_policy() if attention_memory_policy is None else attention_memory_policy
    if policy not in (COMPACT, LEGACY):
        raise ValueError('unknown ordinal partial attention memory policy')
    from .ordinal_checkpoint_storage import selected_ordinal_checkpoint_storage,FORWARD_INPUTS
    if selected_ordinal_checkpoint_storage()==FORWARD_INPUTS and policy!=COMPACT:
        raise ValueError('ordinal input checkpoint storage requires its actual bounded attention profile')
    from .promoted_activation_storage import selected_source_replay
    if selected_source_replay() and policy!=COMPACT:
        raise ValueError('source-only activation storage requires the actual bounded profile memory ledger')
    if batch_size != 1 and policy != COMPACT:
        raise ValueError('actual-B partial MQA requires its bounded ordinal attention owner')
    batch_kwargs = dict(batch_size=batch_size) if batch_size != 1 else {}
    memory = None
    if policy == LEGACY:
        memory = promoted_memory_estimate(canonical, buckets)
    if memory is not None and estimated_memory_rejected(memory['estimated_device_bytes'],budget_bytes):
        raise ValueError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: promoted partial owner estimate exceeds device budget; '
            'planner evidence only, not a measured hardware failure')
    for p in canonical.projections:
        module = model.get_submodule(p.path)
        if (type(module) is not Linear or type(module.get_base_layer()) is not Conv1D
                or getattr(module.forward, '__func__', None) is not Linear.forward
                or getattr(module.get_base_layer().forward, '__func__', None) is not Conv1D.forward
                or not module.fan_in_fan_out or p.bias is None):
            raise ValueError('promoted partial projection requires its actual PEFT Conv1D/addmm caller')
    layers, activations = [], []
    for index, layer in enumerate(canonical.layers):
        if layer.input_norm.epsilon != layer.post_norm.epsilon:
            raise ValueError('promoted partial block has unrepresented unequal norm epsilon semantics')
        owner = DenseOrdinaryLayer.from_model(model, canonical, layer=index, tokens=32, device='cpu',
            cosine=None, sine=None, dropout_controller=DenseDropoutController(seed=0))
        partial, backward = owner.partial_qkv_observation, owner.partial_backward_observation
        if (partial is None or partial.layout is None or partial.layout.ordering != 'concat_kv'
                or partial.layout.projection_order != ('q', 'kv') or partial.layout.kv_heads != 1
                or partial.consumer_kind != 'eager' or partial.score_geometry != 'flattened_mqa'
                or backward is None or backward.arrivals != ARRIVALS):
            raise ValueError('promoted partial block needs actual flat-MQA q/KV transport and represented branch arrivals')
        if batch_size != 1:
            from .dense_partial_qkv_observation import observe_partial_qkv_layout
            mapping = canonical.mapping.layers[index]
            descriptor = canonical.architecture.for_layer(index)
            actual = observe_partial_qkv_layout(model.get_submodule(mapping.attention_path),
                projection_attributes={role: mapping.projection(role).path.removeprefix(mapping.attention_path+'.')
                    for role in ('q', 'kv')}, query_heads=descriptor.attention_heads, kv_heads=descriptor.kv_heads,
                head_dimension=descriptor.head_dimension, hidden_dimension=descriptor.hidden_size,
                batch_size=batch_size)
            if (actual.layout != partial.layout or actual.consumer_kind != partial.consumer_kind
                    or actual.score_geometry != partial.score_geometry):
                raise ValueError('actual batch partial-QKV consumer differs from its observed transport: '+actual.reason)
        residual = ('add', ('attention',), ('input',))
        if (owner.contract.parallel or owner.contract.attention_norm != 'input' or owner.contract.mlp_norm != 'post'
                or owner.contract.mlp_source_tree != residual or owner.contract.output_tree != ('add', residual, ('mlp',))
                or owner.contract.dropout_sites):
            raise ValueError('promoted partial block residual/norm semantics need a different owner')
        outputs = {c.output_role: c.sites for c in owner.output_dropout_contracts}
        if set(outputs) != {'o', 'mlp_down'} or any(len(sites) != 1 for sites in outputs.values()):
            raise ValueError('promoted partial profile needs actual direct projection-output dropout consumers')
        activation = observe_dense_mlp_activation(model, canonical.mapping.layers[index])
        plan = observe_promoted_activation_expression(model.get_submodule(activation.activation_path))
        attention, mask = observe_promoted_partial_attention(model, canonical, layer=index, partial_observation=partial)
        for sequence in buckets:
            mask.require_geometry(tokens=sequence, expected_window=None)
        activations.append(plan)
        layers.append(dict(layer=index, residual_tree=owner.contract.output_tree,
            layout=vars(partial.layout), score_geometry=partial.score_geometry,
            input_backward_observation=backward.provenance(), activation_path=activation.activation_path,
            activation_plan=plan.provenance(), attention=attention.provenance(), mask=mask.provenance(),
            norm_epsilon=dict(input=layer.input_norm.epsilon, post=layer.post_norm.epsilon),
            output_probabilities={role: sites[0].probability for role, sites in outputs.items()}))
    if policy == COMPACT:
        # Observe the tiny actual activation DAG before accounting its saved
        # values. Admission still precedes physical bucket/input construction;
        # no device work or model-name assumption replaces this discovery.
        from .dense_ordinal_mqa_memory import ordinal_mqa_memory_estimate
        from .promoted_activation_storage import bind_selected_activation_storage, activation_storage_provenance
        from .public_training_memory_policy import choose_ordinal_training_storage, ordinal_storage_geometry
        def stored_plans():
            return [plan if activation_storage_provenance(plan) is not None
                else bind_selected_activation_storage(plan) for plan in activations]
        def estimate():
            return ordinal_mqa_memory_estimate(canonical, buckets, activation_plans=stored_plans(), **batch_kwargs)
        memory = choose_ordinal_training_storage(owner_contract=CONTRACT,
            geometry=ordinal_storage_geometry(canonical,buckets,batch_size),
            budget_bytes=budget_bytes,evaluate=estimate,allow_source_replay=True)
        activations = stored_plans()
        for record, plan in zip(layers,activations,strict=True):
            record['activation_plan'] = plan.provenance()
        if estimated_memory_rejected(memory['estimated_device_bytes'],budget_bytes):
            raise ValueError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: promoted partial owner estimate exceeds device budget; '
                'planner evidence only, not a measured hardware failure')
    plans, sites = {}, {}
    for sequence in buckets:
        plans[sequence] = observe_dense_input_edges(model, canonical, sequence_length=sequence,
            dropout_namespace='promoted.input', **batch_kwargs)
        plan = plans[sequence]
        if plan.norms or len(plan.dropout_sites) != 1 or plan.tree[:2] != ('dropout', 0):
            raise ValueError('promoted partial profile needs its actual outer input coefficient consumer')
        def input_tree(node):
            if node[0] == 'lookup': return
            if node[0] == 'reshape': return input_tree(node[1])
            if node[0] == 'add':
                input_tree(node[1]); input_tree(node[2]); return
            raise ValueError('unrepresented promoted partial frozen input arithmetic')
        input_tree(plan.tree[2])
        sites[sequence] = observe_ordinal_dropout_sites(model, canonical, tokens=sequence, **batch_kwargs)
        for row in sites[sequence]:
            if row['role'] == 'input':
                expected = plan.dropout_sites[0].probability
            elif row['role'] == 'probability':
                expected = layers[row['layer']]['attention']['probability_dropout']['probability']
            else:
                role = 'o' if row['role'] == 'attention_output' else 'mlp_down'
                expected = layers[row['layer']]['output_probabilities'][role]
            if row['probability'] != expected:
                raise ValueError('actual ordinal partial consumer differs from its typed structural observation')
    memory=add_source_norm_resource_reserve(memory,source_norm_roster,buckets,batch_size=batch_size)
    if estimated_memory_rejected(memory['estimated_device_bytes'],budget_bytes):
        raise ValueError('DEVELOPMENT_MEMORY_EXCLUSION: actual Source trainable norm workspace exceeds development budget; NOT measured OOM')
    output = dict(observe_promoted_plain_output(model, canonical), actual_final_norm_epsilon=canonical.final_norm.epsilon)
    return PromotedPartialStochasticProfile(canonical, plans, sites, tuple(layers), output,
        memory, budget_bytes, tuple(activations), policy, batch_size)
