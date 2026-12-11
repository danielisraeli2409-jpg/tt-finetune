"""Complete compact frozen engine reservation before device construction.

Attention ownership alone omits packed updates, all-layer projection/checkpoint
state and public loss. Frozen weights and optimizer authority are shared across
buckets; destination/constant caches persist per bucket. Private phases and
active checkpoints are MAX, not SUM. No numerical owner or lifetime is changed.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .causal_lm import CausalLMHostEdges
from .dense_frozen_score_memory import CONTRACT as ATTENTION_CONTRACT,tiled_interleaved_dram_bytes
from .packed_update_memory import dense_packed_update_workspace
from .public_logits_loss_memory import PublicLogitsLossWorkspace

CONTRACT='public_two_axis_frozen_complete_packed_layer_loss_lifetimes_v1'

def _bytes(shape,dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)

def observe_frozen_training_expressions(model,canonical):
    """Same tiny actual-consumer discovery/selection as the existing layer."""
    from .dense_mlp_activation_observation import observe_dense_mlp_activation
    from .dense_compiled_activation_expression import select_compiled_activation_expression
    return tuple(select_compiled_activation_expression(
        observe_dense_mlp_activation(model,mapping).expression,
        requested_family='original_tt',device='xla') for mapping in canonical.mapping.layers)

def _activation_storage(expression,rows,width):
    from .dense_activation_expression import DenseActivationExpression,_references
    from .dense_compiled_activation_expression import DenseCompiledActivationExpression
    if not isinstance(expression,DenseActivationExpression):
        raise ValueError('frozen engine memory needs its actual observed activation expression')
    types={0:torch.bfloat16,1:torch.bfloat16}
    for node in (*expression.forward_nodes,*expression.backward_nodes):types[node.index]=node.dtype
    saved=_bytes((rows,width))+sum(_bytes((rows,width),types[i]) for i in expression.saved_indices if i!=0)
    # Literal compiled replay has no native per-node widening destinations.
    # Default word owners retain those destinations across calls, so reserve
    # every possible tensor operand/output rather than borrowing literal math.
    persistent=0
    if not isinstance(expression,DenseCompiledActivationExpression):
        for node in (*expression.forward_nodes,*expression.backward_nodes):
            if node.dtype==torch.bfloat16 and node.operator not in (
                    'aten.detach.default','aten.clone.default','aten._to_copy.default'):
                persistent+=_bytes((rows,width))*2
                persistent+=sum(_bytes((rows,width),torch.float32) for _ in _references(node))
    private=max(sum(_bytes((rows,width),node.dtype) for node in nodes)
        for nodes in (expression.forward_nodes,(*expression.forward_nodes,*expression.backward_nodes)))
    return saved,persistent,private,expression.provenance()

def admit_frozen_training_memory(canonical,*,packed,plan,attention_memory,host_edges,
        activation_expressions,budget_bytes=None):
    from .dense_compiled_frozen_profile import compiled_frozen_semantics_match
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    batch,initial=packed.shape.batch_size,packed.shape.sequence_length
    sequence_geometry=plan.sequence_geometry
    buckets=tuple(attention_memory.get('physical_sequence_buckets',()))
    if (type(budget_bytes) is not int or budget_bytes<=0 or packed.canonical is not canonical
            or type(batch) is not int or batch<=0 or plan.batch_size!=batch or sequence_geometry.physical_sequence_length!=initial
            or plan.architecture.semantic_fingerprint!=canonical.architecture.semantic_fingerprint
            or plan.architecture.dtype!='bfloat16' or not compiled_frozen_semantics_match(canonical)
            or attention_memory.get('selected_attention_memory_contract')!=ATTENTION_CONTRACT
            or attention_memory.get('physical_batch_size')!=batch or not buckets or initial not in buckets
            or tuple(sorted(set(buckets)))!=buckets or any(type(s) is not int or s<=0 or s%32 for s in buckets)
            or type(activation_expressions) is not tuple or len(activation_expressions)!=len(canonical.layers)):
        raise ValueError('complete frozen engine memory requires matching actual packed/plan/owner geometry')
    logical=sum(value.numel() for value in canonical.logical_state().values())
    if logical!=plan.lora_parameter_count:
        raise ValueError('complete frozen memory cannot replace an unidentified adapter baseline')
    logical_credit, hidden_credit = 12 * logical, plan.hidden_checkpoint_baseline_bytes
    frozen=plan.estimated_device_bytes-logical_credit-hidden_credit
    if frozen!=2*plan.estimated_base_parameter_count or frozen<=0:
        raise ValueError('complete frozen memory cannot replace an unidentified baseline memory term')
    output=getattr(host_edges,'output_edges',host_edges)
    if (type(output) is not CausalLMHostEdges or output.final_norm_kind!='layer_norm'
            or output.final_norm_bias is None
            or tuple(output.lm_head_weight.shape)!=(canonical.architecture.vocabulary_size,canonical.architecture.hidden_size)
            or output.lm_head_weight.dtype!=torch.bfloat16
            or tuple(output.lm_head_weight_t.shape)!=tuple(reversed(output.lm_head_weight.shape))
            or output.lm_head_weight_t.dtype!=torch.bfloat16):
        raise ValueError('complete frozen memory needs its actual shared BF16 causal head ownership')
    # CausalLMHostEdges.to also uploads this explicit transposed tensor. No
    # alias credit from CPU tying, equal words, or a currently unused consumer.
    transposed_head=_bytes(output.lm_head_weight_t.shape)
    update=dense_packed_update_workspace(packed).provenance()
    refreshed=sum(_bytes(region.physical_shape) for region in packed.regions)
    all_destinations=loss_constants=0;bucket_ledgers={};active_phases={}
    d=canonical.architecture
    for sequence in buckets:
        rows=batch*sequence;retained=saved=0;projection_private=norm_private=activation_private=0
        layer_ledgers=[];workspaces=attention_memory['attention_workspaces'][sequence]
        if len(workspaces)!=len(canonical.layers):
            raise ValueError('complete frozen memory needs every actual bucket/layer attention workspace')
        for index,(layer,workspace,expression) in enumerate(zip(canonical.layers,workspaces,activation_expressions,strict=True)):
            actual=d.for_layer(index)
            if (workspace['batch_size'],workspace['physical_sequence'],workspace['heads'],workspace['logical_head_dimension'])!=(
                    batch,sequence,actual.attention_heads,actual.head_dimension):
                raise ValueError('complete frozen memory cannot borrow a different physical attention geometry')
            cache=checkpoint=0
            for projection in layer.projections:
                out,inp=projection.weight_out_in.shape;rank=(projection.logical_rank+31)//32*32
                cache+=sum(_bytes(shape) for shape in ((rows,out),(rows,rank),(rows,inp),
                    projection.lora_a.shape,projection.lora_b.shape))
                checkpoint+=_bytes((rows,rank))+_bytes((rows,inp))
                projection_private=max(projection_private,
                    _bytes((rows,6*inp+6*out+3*rank))+_bytes(projection.lora_a.shape)+_bytes(projection.lora_b.shape))
            h=_bytes((rows,actual.hidden_size));h32=_bytes((rows,actual.hidden_size),torch.float32)
            stats=_bytes((rows,1),torch.float32)
            norm_cache=4*h32;norm_saved=2*(h32+stats);residual_cache=5*h
            activation_saved,activation_cache,private,activation= _activation_storage(expression,rows,actual.intermediate_size)
            activation_private=max(activation_private,private)
            attention_cache=sum(_bytes(value['shape'],{'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32}[value['dtype']])
                for value in workspace['destinations'].values())+_bytes(workspace['packed_bias_shape'],torch.float32)
            # Q/K are the only extra compact checkpoints; V stays in its
            # actual caller/pad destination and max/inverse already own DPS.
            attention_saved=workspace['active_bucket_extra_QK_checkpoint_bytes']
            norm_private=max(norm_private,16*h32+8*stats)
            retained+=cache+norm_cache+residual_cache+activation_cache+attention_cache
            saved+=checkpoint+norm_saved+activation_saved+attention_saved
            layer_ledgers.append(dict(layer=index,projection_destination_bytes=cache,projection_checkpoint_bytes=checkpoint,
                norm_destination_bytes=norm_cache,norm_checkpoint_bytes=norm_saved,residual_destination_bytes=residual_cache,
                activation_checkpoint_bytes=activation_saved,activation_destination_bytes=activation_cache,
                actual_activation_expression=activation,attention_destination_and_packed_bias_bytes=attention_cache,
                attention_extra_QK_checkpoint_bytes=attention_saved,attention_tile=[32,32]))
        # Input/final affine norms and the unrounded head caller are linear
        # global owners, private to the actual bucket, not additional models.
        h=_bytes((rows,d.hidden_size));h32=_bytes((rows,d.hidden_size),torch.float32);stats=_bytes((rows,1),torch.float32)
        edge_cache=4*h32+2*h;edge_saved=2*(h32+stats)+h32
        loss=PublicLogitsLossWorkspace(batch,sequence,d.vocabulary_size)
        # Reuse the existing BF16 public loss/TTNN mapping contract unchanged.
        loss_private=loss.provenance()['private_loss_plane_reserve_bytes']+16*rows*d.hidden_size+16*rows
        saved+=edge_saved;retained+=edge_cache
        serial=max(projection_private,norm_private,activation_private,
            max(w['linear_conversion_reserve_bytes'] for w in workspaces))
        phases=dict(forward=saved+serial,causal_loss=saved+loss_private,
            backward=saved+serial+update['raw_gradient_bytes'],
            packed_update=update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes'])
        all_destinations+=retained;loss_constants+=loss.persistent_bytes
        bucket_ledgers[sequence]=dict(physical_batch_size=batch,physical_sequence=sequence,
            layer_workspaces=layer_ledgers,persistent_destinations_bytes=retained,
            active_checkpoint_bytes=saved,global_affine_destination_bytes=edge_cache,
            global_affine_checkpoint_bytes=edge_saved,public_loss_workspace=loss.provenance(),
            serial_projection_private_bytes=projection_private,serial_norm_private_bytes=norm_private,
            serial_activation_private_bytes=activation_private,public_loss_private_bytes=loss_private,
            phase_bytes=phases,serial_active_phase_MAX_not_SUM_bytes=max(phases.values()))
        active_phases[sequence]=max(phases.values())
    common=(frozen+transposed_head+update['persistent_buffer_reserve_bytes']+refreshed+all_destinations+loss_constants+
        attention_memory['unique_frozen_product_cache_bytes'])
    total=common+max(active_phases.values())
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: complete frozen physical owner estimate exceeds budget; NOT measured hardware capacity')
    result=dict(attention_memory,engine_memory_contract=CONTRACT,complete_public_engine_reservation=True,
        attention_only_estimated_device_bytes=attention_memory['estimated_device_bytes'],
        estimated_device_bytes=total,budget_bytes=budget_bytes,unchanged_frozen_baseline_bytes=frozen,
        logical_adapter_baseline_replaced_bytes=logical_credit,six_hidden_baseline_replaced_bytes=hidden_credit,
        explicit_transposed_head_reserve_bytes=transposed_head,transposed_head_alias_credit_bytes=0,
        packed_update_workspace=update,refreshed_adapter_matrix_reserve_bytes=refreshed,
        persistent_all_bucket_destinations_bytes=all_destinations,persistent_all_bucket_loss_constants_bytes=loss_constants,
        physical_bucket_engine_ledgers=bucket_ledgers,common_persistent_bytes=common,
        active_bucket_phase_MAX_not_SUM_bytes=max(active_phases.values()),
        legacy_affine_allowance_NOT_added_again=True,device_budget_unchanged=True,
        conservative_base_and_linear_conversion_and_affine_reserves_unchanged=False,
        numerical_programs_and_lifetimes_UNCHANGED=True,estimate_NOT_measured_capacity=True,
        independent_full_engine_physical_peak='UNKNOWN',numerical_or_lifecycle_accepted=False)
    if sequence_geometry.padding:
        result['logical_physical_sequence']=sequence_geometry.to_dict()
    return result
