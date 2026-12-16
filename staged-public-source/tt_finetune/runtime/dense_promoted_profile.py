"""Observed FP32 lifted-stochastic affine execution profile, not model support.

Selection is based on actual primitives, callers, residual/attention expressions
and physical geometry. No checkpoint/model labels or historical support list.
Numerical and public lifecycle acceptance remain separate emitted-evidence gates.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass,field
import math

import torch

from .dense_input_edges import observe_dense_input_edges
from .dense_promoted_observation import (
    observe_ordinal_dropout_sites, observe_promoted_eager_attention,
    require_promoted_gelu_new, observe_promoted_plain_output)


CONTRACT = 'original_tt_fp32_lifted_stochastic_affine_v1'


def is_promoted_stochastic_candidate(model, canonical):
    d = canonical.architecture
    return (d.norm_kind == 'layer_norm' and d.block_norm_placement == 'sequential_pre_norm'
        and d.mlp_kind == 'ordinary' and not d.rope.uses_rope and d.attention_qk_norm is None
        and not d.local_attention_layers and d.attention_window is None and d.moe is None
        and d.attention_heads == d.kv_heads and d.head_dimension % 32 == 0
        and not canonical.global_projections and canonical.final_norm is not None
        and canonical.lm_head_bias is None and bool(canonical.layers)
        and all({p.role for p in layer.projections} == {'qkv', 'o', 'mlp_up', 'mlp_down'}
            and all(p.source_storage_layout == 'in_out' for p in layer.projections)
            for layer in canonical.layers)
        and any(type(module) is torch.nn.Dropout and module.p > 0 for module in model.modules()))


def promoted_memory_estimate(canonical, sequences, *, batch_size=1):
    """Conservative explicit-owner estimate, NOT measured capacity evidence."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('promoted memory requires the actual positive batch size')
    frozen, seen = 0, set()
    values = [canonical.embedding_weight, canonical.lm_head_weight]
    for layer in canonical.layers:
        for p in layer.projections:
            values.extend((p.weight_out_in, p.bias))
        for norm in (layer.input_norm, layer.post_norm):
            values.extend((norm.weight, norm.bias))
    values.extend((canonical.final_norm.weight, canonical.final_norm.bias))
    for value in values:
        if value is None:
            continue
        identity = (value.untyped_storage().data_ptr(), value.storage_offset(), value.numel(), value.dtype)
        if identity not in seen:
            frozen += value.numel() * value.element_size()
            seen.add(identity)
    physical_parameters = sum((((p.logical_rank or 0) + 31) // 32 * 32) *
        (p.weight_out_in.shape[0] + p.weight_out_in.shape[1]) for p in canonical.projections)
    optimizer = physical_parameters * 2 * 8  # p/m/v, ping-pong, raw/clip and owner working arena
    buckets = {}
    for tokens in sequences:
        retained, private, peak = 0, 0, 0
        rows = batch_size * tokens
        for index, layer in enumerate(canonical.layers):
            d = canonical.architecture.for_layer(index)
            h, groups = d.hidden_size, batch_size * d.attention_heads
            intermediate = layer.projection('mlp_up').weight_out_in.shape[0]
            ranks = sum(((p.logical_rank or 0) + 31) // 32 * 32 for p in layer.projections)
            retained += 4 * (5*rows*h + 2*rows + 2*groups*tokens*tokens + 2*rows*intermediate)
            retained += 2 * rows * (3*h + intermediate + ranks)
            retained += 4 * (groups*tokens*tokens + 2*rows*h)  # actual FP32 mask inputs
            private += 4 * (groups*tokens*tokens + 5*rows*h) + 2*rows*ranks
            largest_weight = max(p.weight_out_in.numel() for p in layer.projections)
            peak = max(peak, 4 * (2*largest_weight + 8*groups*tokens*tokens + 8*rows*intermediate))
        peak += 4 * rows * canonical.lm_head_weight.shape[0] * 5
        buckets[tokens] = dict(retained_bytes=retained, private_destination_bytes=private, peak_workspace_bytes=peak)
    total = frozen + optimizer + sum(v['private_destination_bytes'] for v in buckets.values())
    total += max(v['retained_bytes'] + v['peak_workspace_bytes'] for v in buckets.values())
    return dict(frozen_bytes=frozen, optimizer_and_gradient_bytes=optimizer, per_bucket=buckets,
        estimated_device_bytes=math.ceil(total * 1.25), safety_factor=1.25,
        capacity_proven_by_estimate=False, includes_quadratic_FP32_attention=True)


@dataclass(frozen=True)
class PromotedStochasticProfile:
    canonical: object
    input_plans: dict
    sites_by_sequence: dict
    layer_observations: tuple
    output_observation: dict
    memory: dict
    budget_bytes: int
    joint_projection_callers: dict | None = field(default=None,kw_only=True)
    promoted_probability_plans: dict | None = field(default=None,kw_only=True)
    promoted_layer_bindings: dict | None = field(default=None,kw_only=True)

    def provenance(self):
        value=dict(contract=CONTRACT, physical_sequence_buckets=sorted(self.input_plans),
            semantic_fingerprint=self.canonical.architecture.semantic_fingerprint,
            projection='FP32_frozen_Conv1D_base_and_dX_BF16_adapter_branch',
            hidden_dtype='torch.float32', parameter_and_moment_dtype='torch.bfloat16',
            actual_stochastic_consumers=self.sites_by_sequence, layers=self.layer_observations,
            actual_output=self.output_observation, memory=self.memory, budget_bytes=self.budget_bytes,
            capacity_estimate_NOT_hardware_proof=True,
            selection_NOT_model_numerical_acceptance=True, numerical_accepted=False, lifecycle_accepted=False)
        if self.joint_projection_callers is not None:
            value.update(contract='original_tt_joint_ordinal_typed_projection_candidate_v1',
                projection='actual_source_typed_LoRA_input_dropout_replay',
                parameter_and_moment_dtype=(str(next(iter(self.canonical.logical_state().values())).dtype)
                    if len({value.dtype for value in self.canonical.logical_state().values()})==1 else
                    tuple(sorted({str(value.dtype)for value in self.canonical.logical_state().values()}))),
                joint_projection_callers=self.joint_projection_callers,
                joint_original_module_ordinal_roster=True)
            complete={p.path:p.source_module_parameter_names for p in self.canonical.projections
                if p.trainable_source_module is not None}
            if complete:
                value.update(projection='actual_complete_source_module_input_output_and_parameter_ports',
                    complete_source_parameter_rosters=complete,
                    original_module_VJP_construction_during_preparation=True,
                    source_module_selection_NOT_complete_Native_or_physical_acceptance=True)
        return value


@dataclass(frozen=True)
class OrdinalAffineStochasticProfile(PromotedStochasticProfile):
    attention_memory_policy: str = 'two_axis_ordinal_candidate'
    batch_size: int = 1

    def provenance(self):
        value=super().provenance()
        value.update(selected_attention_memory_policy=self.attention_memory_policy,
            attention_geometry='independent_example_head_MHA',
            attention_backward_owner='owned_fp32_affine_MHA_two_axis_ordinal',
            batch_size=self.batch_size,projection_rows='B*S',
            KV_reduction='one_S_reduction_per_example_per_head',optimizer_parameter_authorities=1)
        if self.promoted_probability_plans is not None:
            value.update(contract='original_ordinal_affine_grouped_functional_two_axis_v1',
                projection='actual_FP32_frozen_Linear_with_BF16_LoRA_and_VJP',
                attention_geometry='independent_BHSD_query_heads_and_compact_KV',
                attention_backward_owner='owned_fp32_fused_affine_two_axis_phased',
                KV_reduction='per_example_per_query_head_S_reduction_then_FP32_group_sum')
        return value


def verify_promoted_input_tree(plan):
    if plan.norms or len(plan.dropout_sites)!=1 or plan.tree[:2]!=('dropout',0):
        raise ValueError('promoted profile needs its actual outer input coefficient consumer')

    def visit(node):
        if node[0]=='lookup':return
        if node[0]=='reshape':return visit(node[1])
        if node[0]=='add':
            visit(node[1]); visit(node[2]); return
        raise ValueError('unrepresented promoted frozen input arithmetic')

    visit(plan.tree[2])


def observe_promoted_stochastic_profile(model, canonical, *, sequence_buckets, budget_bytes=None,
        attention_memory_policy=None, batch_size=1):
    from peft.tuners.lora.layer import Linear
    from transformers.pytorch_utils import Conv1D
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    from .dense_ordinary_layer import DenseOrdinaryLayer
    from .dense_dropout import DenseDropoutController
    from .dense_mlp_activation_observation import observe_dense_mlp_activation
    from .execution_planner import HardwareCapabilities
    if not is_promoted_stochastic_candidate(model, canonical):
        raise ValueError('actual state does not represent the promoted stochastic affine profile')
    from .dense_promoted_norm_roster import promoted_norm_source_profile,add_source_norm_resource_reserve
    source_model=model
    model,source_norm_roster=promoted_norm_source_profile(model,canonical)
    buckets = tuple(sorted(set(sequence_buckets)))
    if (not buckets or any(type(s) is not int or s <= 0 or s % 32 for s in buckets)
            or type(batch_size) is not int or batch_size<=0):
        raise ValueError('promoted profile needs actual tiled physical buckets')
    budget_bytes = HardwareCapabilities().dram_bytes if budget_bytes is None else budget_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError('promoted profile needs an explicit positive memory budget')
    from .dense_ordinal_mqa_attention import selected_policy,COMPACT,LEGACY
    policy=selected_policy() if attention_memory_policy is None else attention_memory_policy
    joint=any(p.lora_dropout_source_module is not None or p.trainable_source_module is not None
        for p in canonical.projections)
    if joint and policy!=COMPACT:
        raise NotImplementedError('Joint source inputs require the existing bounded two-axis ordinal attention policy')
    if policy not in (COMPACT,LEGACY):
        raise ValueError('unknown ordinal affine attention memory policy')
    from .ordinal_checkpoint_storage import selected_ordinal_checkpoint_storage,FORWARD_INPUTS
    if selected_ordinal_checkpoint_storage()==FORWARD_INPUTS and policy!=COMPACT:
        raise ValueError('ordinal input checkpoint storage requires its actual bounded attention profile')
    if batch_size!=1 and policy!=COMPACT:
        raise ValueError('actual-B fused MHA requires its bounded ordinal attention owner')
    if policy==COMPACT:
        from .dense_ordinal_mha_memory import ordinal_mha_memory_estimate
        from .public_training_memory_policy import choose_ordinal_training_storage, ordinal_storage_geometry
        memory=choose_ordinal_training_storage(owner_contract=CONTRACT,
            geometry=ordinal_storage_geometry(canonical,buckets,batch_size),budget_bytes=budget_bytes,
            evaluate=lambda: ordinal_mha_memory_estimate(canonical,buckets,batch_size=batch_size))
    else:
        memory = promoted_memory_estimate(canonical, buckets)
    if estimated_memory_rejected(memory['estimated_device_bytes'],budget_bytes):
        raise ValueError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: promoted owner estimate exceeds device budget; '
            'planner evidence only, not a measured hardware failure')
    for p in canonical.projections:
        module = model.get_submodule(p.path)
        if p.trainable_source_module is not None and type(module)is Conv1D:
            source=p.trainable_source_module
            from .dense_promoted_norm_roster import _metadata
            actual=(source if source_model is getattr(canonical,'geometry_discovery_model',None)
                    else source_model.get_submodule(p.path))
            if (source is not actual or type(source)is not Conv1D or p.source_storage_layout!='in_out'
                    or p.bias is None or getattr(source.forward,'__func__',None)is not Conv1D.forward
                    or getattr(module.forward,'__func__',None)is not Conv1D.forward
                    or any(_metadata(getattr(source,name))!=_metadata(getattr(module,name))
                           for name in('weight','bias'))):
                raise ValueError('Complete frozen projection requires its actual Conv1D source callable')
            continue
        if (type(module) is not Linear or type(module.get_base_layer()) is not Conv1D
                or getattr(module.forward, '__func__', None) is not Linear.forward
                or getattr(module.get_base_layer().forward, '__func__', None) is not Conv1D.forward
                or not module.fan_in_fan_out or p.bias is None):
            raise ValueError('promoted projection requires its actual PEFT Conv1D/addmm caller')
    layers = []
    for index, layer in enumerate(canonical.layers):
        d = canonical.architecture.for_layer(index)
        if layer.input_norm.epsilon != layer.post_norm.epsilon:
            raise ValueError('promoted block has unrepresented unequal norm epsilon semantics')
        if source_norm_roster or any(p.trainable_source_module is not None for p in layer.projections):
            from .dense_promoted_layer_metadata import observe_promoted_layer_metadata
            owner=observe_promoted_layer_metadata(model,canonical,index)
        else:
            owner = DenseOrdinaryLayer.from_model(model, canonical, layer=index, tokens=32, device='cpu',
                cosine=None, sine=None, dropout_controller=DenseDropoutController(seed=0))
        residual = ('add', ('attention',), ('input',))
        if (owner.contract.parallel or owner.contract.attention_norm != 'input' or owner.contract.mlp_norm != 'post'
                or owner.contract.mlp_source_tree != residual
                or owner.contract.output_tree != ('add', residual, ('mlp',)) or owner.contract.dropout_sites
                or owner.layout is None or owner.layout.ordering != 'concat_qkv'):
            raise ValueError('actual block residual/norm/fused-channel semantics need a different owner')
        outputs = {contract.output_role: contract.sites for contract in owner.output_dropout_contracts}
        if set(outputs) != {'o', 'mlp_down'} or any(len(sites) != 1 for sites in outputs.values()):
            raise ValueError('promoted profile needs its actual direct projection-output consumers')
        activation = observe_dense_mlp_activation(model, canonical.mapping.layers[index])
        activation_sha = require_promoted_gelu_new(model.get_submodule(activation.activation_path))
        attention, mask = observe_promoted_eager_attention(model, canonical, layer=index)
        for sequence in buckets:
            mask.require_geometry(tokens=sequence, expected_window=None)
        layers.append(dict(layer=index, residual_tree=owner.contract.output_tree,
            layout=vars(owner.layout), activation_path=activation.activation_path,
            activation_caller_sha256=activation_sha, attention=attention.provenance(), mask=mask.provenance(),
            norm_epsilon=dict(input=layer.input_norm.epsilon,post=layer.post_norm.epsilon),
            output_probabilities={role:sites[0].probability for role,sites in outputs.items()}))
    plans, sites, joint_callers = {}, {}, {}
    batch_kwargs=dict(batch_size=batch_size) if batch_size!=1 else {}
    for sequence in buckets:
        plans[sequence] = observe_dense_input_edges(model, canonical, sequence_length=sequence,
            dropout_namespace='promoted.input',**batch_kwargs)
        plan = plans[sequence]
        verify_promoted_input_tree(plan)
        if joint:
            from .dense_joint_stochastic import observe_joint_source_inputs
            observation=observe_joint_source_inputs(model,canonical,tokens=sequence,**batch_kwargs)
            sites[sequence]=observation.sites;joint_callers[sequence]=observation.projection_callers
        else:sites[sequence] = observe_ordinal_dropout_sites(model, canonical, tokens=sequence,**batch_kwargs)
        for row in sites[sequence]:
            if row['role'] == 'input':
                expected = plan.dropout_sites[0].probability
            elif row['role']=='projection_input':
                expected=model.get_submodule(row['path']).p
            elif row['role'] == 'probability':
                expected = layers[row['layer']]['attention']['probability_dropout']['probability']
            else:
                role = 'o' if row['role'] == 'attention_output' else 'mlp_down'
                expected = layers[row['layer']]['output_probabilities'][role]
            if row['probability'] != expected:
                raise ValueError('actual ordinal consumer differs from its typed structural observation')
    if joint:
        from .dense_joint_stochastic import joint_projection_workspace
        from .ordinal_checkpoint_storage import selected_ordinal_checkpoint_storage,EXPANDED
        if selected_ordinal_checkpoint_storage()!=EXPANDED:
            from .dense_ordinal_projection_lease import planned_typed_projection_lease
            for projection in canonical.projections:
                if projection.lora_dropout_source_module is not None or projection.trainable_source_module is not None:
                    planned_typed_projection_lease(projection)
        extra=joint_projection_workspace(canonical,joint_callers)
        memory=dict(memory,joint_source_projection_workspace=extra,
            estimated_device_bytes=memory['estimated_device_bytes']+extra['additional_conservative_reserve_bytes'])
        if estimated_memory_rejected(memory['estimated_device_bytes'],budget_bytes):
            raise ValueError('DEVELOPMENT_MEMORY_EXCLUSION: actual joint typed projection roots exceed development budget; NOT measured OOM')
    memory=add_source_norm_resource_reserve(memory,source_norm_roster,buckets,batch_size=batch_size)
    if estimated_memory_rejected(memory['estimated_device_bytes'],budget_bytes):
        raise ValueError('DEVELOPMENT_MEMORY_EXCLUSION: actual Source trainable norm workspace exceeds development budget; NOT measured OOM')
    output = dict(observe_promoted_plain_output(model, canonical),
        actual_final_norm_epsilon=canonical.final_norm.epsilon)
    if policy==COMPACT:
        return OrdinalAffineStochasticProfile(canonical,plans,sites,tuple(layers),output,
            memory,budget_bytes,**(dict(joint_projection_callers=joint_callers)if joint else{}),
            attention_memory_policy=policy,batch_size=batch_size)
    return PromotedStochasticProfile(canonical, plans, sites, tuple(layers), output, memory, budget_bytes,
        **(dict(joint_projection_callers=joint_callers)if joint else{}))
