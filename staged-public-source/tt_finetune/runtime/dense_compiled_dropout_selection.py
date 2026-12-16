"""Explicit, fail-closed stochastic replay admission from actual semantics.

This is an opt-in numerical contract, not default dropout replacement or a
checkpoint allowlist. The environment selects an explicit qualified marker
schedule; architecture/consumer probes still determine whether it is owned.
"""
import json
import os

from .dense_compiled_dropout import (
    CompiledTTDropoutController, CompiledTTDropoutSchedule, POSTNORM_NUMERICAL_PROFILE)
from .dense_attention_semantics import observe_original_torch_functions
from .dense_dropout import DenseDropoutController

ENVIRONMENT = 'TT_FINETUNE_DENSE_COMPILED_DROPOUT_SCHEDULE'


def requested_compiled_dropout_schedule():
    raw = os.environ.get(ENVIRONMENT)
    if raw is None:
        from native_engine.source_rng import requested_schedule
        selected = requested_schedule('single_phase')
        if selected is None:
            return None
        raw = json.dumps(selected)
    if os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY', 'auto') != 'original_tt':
        raise ValueError('compiled dropout replay requires the explicit original_tt numerical family')
    try:
        values = json.loads(raw)
    except (ValueError, TypeError) as error:
        raise ValueError('compiled dropout schedule must be an explicit JSON object') from error
    if (not isinstance(values, dict)
            or set(values) != {'root_seed','markers_before_forward','markers_per_microstep'}):
        raise ValueError('compiled dropout schedule must name exactly its root and marker geometry')
    return CompiledTTDropoutSchedule(**values)


def observe_compiled_dropout_controller(model, canonical, *, seed, schedule, sequence_buckets,
        batch_size, input_sites=(), observed_true_batch=False):
    from tt_finetune.kernels.tt_lang_threefry_uniform import validate_uniform_geometry
    from .dense_ordinary_layer import DenseOrdinaryLayer
    from .dense_post_norm_observation import DensePostNormBlockContract
    buckets = tuple(sequence_buckets)
    if (not isinstance(schedule, CompiledTTDropoutSchedule)
            or any(type(s) is not int for s in buckets)
            or type(batch_size) is not int or batch_size <= 0 or input_sites
            or not canonical.layers or not canonical.projections
            or any(type(p.logical_rank) is not int or p.logical_rank <= 0
                or p.lora_scale != 1.0 for p in canonical.projections)
            or len({p.logical_rank for p in canonical.projections}) != 1):
        raise ValueError('compiled dropout replay requires represented B1/uniform R1..128/unit-scale/S128 consumer geometry')
    if batch_size != 1:
        from .dense_batch_geometry import compiled_stochastic_prenorm_batch_candidate
        if (observed_true_batch is not True or len(buckets) != 1 or buckets[0] <= 0 or buckets[0] % 32
                or not compiled_stochastic_prenorm_batch_candidate(canonical, batch_size)):
            raise ValueError('compiled dropout true batch needs one observed tiled prenorm bucket')
    elif buckets != (128,):
        raise ValueError('compiled dropout replay requires represented B1/uniform R1..128/unit-scale/S128 consumer geometry')
    if canonical.architecture.block_norm_placement == 'sequential_pre_norm':
        from .dense_compiled_prenorm_profile import observe_compiled_prenorm_controller
        return observe_compiled_prenorm_controller(model, canonical, seed=seed, schedule=schedule,
                                                   batch_size=batch_size, sequence_length=buckets[0])
    sites,linear_bases = [],[]
    # Tiny real-consumer probes only. Drop each CPU owner before the next;
    # never retain a second host model, full reference or layer checkpoint set.
    probe_controller = DenseDropoutController(seed=seed)
    for index in range(len(canonical.layers)):
        descriptor = canonical.architecture.for_layer(index)
        if (descriptor.norm_kind != 'layer_norm' or descriptor.block_norm_placement != 'post_norm'
                or descriptor.attention_qk_norm is not None or descriptor.rope.uses_rope
                or descriptor.attention_heads != descriptor.kv_heads
                or descriptor.head_dimension % 32
                or descriptor.mlp_kind != 'ordinary' or descriptor.mlp_activation != 'relu'):
            raise ValueError('compiled dropout replay requires actual post-norm/affine/MHA/rectifier semantics')
        validate_uniform_geometry(rows=128,columns=descriptor.hidden_size,
            logical_shape=(1,128,descriptor.hidden_size))
        owner = DenseOrdinaryLayer.from_model(model,canonical,layer=index,tokens=32,device='cpu',
            cosine=None,sine=None,dropout_controller=probe_controller)
        if (not isinstance(owner.contract,DensePostNormBlockContract)
                or len(owner.contract.dropout_sites) != 2
                or owner.attention_execution_contract.algorithm != 'sdpa'
                or owner.attention_execution_contract.probability_dropout is not None
                or any(contract.sites for contract in owner.output_dropout_contracts)):
            raise ValueError('compiled dropout replay requires exactly the two observed residual consumers per layer')
        sites.extend(owner.contract.dropout_sites)
        from .dense_compiled_linear_base import observe_postnorm_linear_bases
        linear_bases.extend(observe_postnorm_linear_bases(model,canonical,layer=index,tokens=128))
        del owner
    return CompiledTTDropoutController(seed=seed,schedule=schedule,sites=tuple(sites),
        numerical_profile=POSTNORM_NUMERICAL_PROFILE,linear_bases=tuple(linear_bases))


def functional_forward_topology(d, batch_size):
    return (batch_size>1 and d.block_norm_placement=='sequential_pre_norm'
            and d.norm_kind=='layer_norm' and d.mlp_kind=='ordinary'
            and d.qkv_projection_layout=='separate' and d.attention_qk_norm is None
            and not d.layer_geometries
            and d.rope.uses_rope and d.rope.rotary_dimension==d.head_dimension
            and d.attention_heads>d.kv_heads>0 and d.attention_heads%d.kv_heads==0)


def functional_forward_geometry(canonical, batch_size):
    return (functional_forward_topology(canonical.architecture,batch_size)
            and not canonical.global_projections and canonical.final_norm is not None
            and all({p.role for p in layer.projections}=={'q','k','v','o','mlp_up','mlp_down'}
                    for layer in canonical.layers))


def promoted_functional_ordinal_topology(d, batch_size):
    return (batch_size > 1 and d.norm_kind == 'layer_norm'
            and d.block_norm_placement == 'sequential_pre_norm' and d.mlp_kind == 'ordinary'
            and d.qkv_projection_layout == 'fused_linear' and not d.rope.uses_rope
            and d.attention_heads >= d.kv_heads > 0 and d.attention_heads % d.kv_heads == 0
            and d.head_dimension % 32 == 0 and d.hidden_size == d.attention_heads*d.head_dimension
            and d.attention_qk_norm is None and not d.layer_geometries and d.moe is None
            and not d.local_attention_layers and d.attention_window is None
            and d.causal and d.decoder_only)


def functional_forward_schedule(args):
    return (type(args.gradient_accumulation_steps) is int and args.gradient_accumulation_steps > 0
            and args.max_grad_norm is not None
            and args.max_grad_norm>0 and args.save_strategy=='none' and not args.gradient_checkpointing)


def verify_functional_forward_geometry(controller, canonical, batch_size, sequence_length):
    from .dense_phased_dropout import FunctionalForwardDropoutPlan, PhasedDropoutController

    if controller is None:
        return False
    if type(controller) is not PhasedDropoutController:
        raise ValueError('functional forward needs its verified original clock')
    plan=controller.frame().plan
    if (type(plan) is not FunctionalForwardDropoutPlan or not functional_forward_geometry(canonical,batch_size)
            or plan.sites[0].shape!=(batch_size,sequence_length,canonical.architecture.hidden_size)
            or len(plan.sites)!=1+3*len(canonical.layers)):
        raise ValueError('functional forward clock differs from the loaded dense geometry')
    return True


@observe_original_torch_functions()
def observe_functional_forward_dropout_controller(model,canonical,*,seed,root_seed,batch_size,sequence_length):
    """Bind the existing frozen-input, probability and projection-output observers."""
    import torch
    from .dense_external_mask import observe_dense_external_masks
    from .dense_input_edges import observe_dense_input_edges
    from .dense_output_dropout import observe_dense_output_dropout
    from .dense_phased_dropout import (
        FunctionalForwardDropoutPlan,PhasedDropoutController,PhasedDropoutSite,SeedPhase,
    )

    if (type(batch_size) is not int or batch_size<=1 or type(sequence_length) is not int
            or sequence_length<=0 or sequence_length%32):
        raise ValueError('functional forward observation needs one actual tiled true-batch geometry')
    masks=observe_dense_external_masks(model,canonical,tokens=sequence_length,
        batch_size=batch_size,split_functional=True)
    input_plan=observe_dense_input_edges(model,canonical,sequence_length=sequence_length,
        dropout_namespace='decoder.input',batch_size=batch_size)
    if len(input_plan.dropout_sites)!=1:
        raise ValueError('functional forward needs the single observed embedding site')
    sites=[]

    def add(site,shape):
        if site is None or site.dtype!=torch.bfloat16:
            raise ValueError('functional forward has an unowned stochastic precision or boundary')
        sites.append(PhasedDropoutSite(site.identity,'forward',len(sites),site.probability,shape,
            'bf16','functional_dropout'))

    def observe_output(mapping,module_path,output_role,projections,descriptor,namespace,**options):
        if not module_path or not projections or any(not p.path.startswith(module_path+'.') for p in projections):
            raise ValueError('functional forward dropout needs its actual distinct nested module')
        observed=observe_dense_output_dropout(model.get_submodule(module_path),
            projection_attributes={p.role:p.path.removeprefix(module_path+'.') for p in projections},
            projection_widths={p.role:p.output_features for p in projections},
            output_role=output_role,hidden_features=descriptor.hidden_size,
            namespace=f'decoder.layer.{mapping.index}.{namespace}',batch_size=batch_size,**options)
        if len(observed.sites)!=1:
            raise ValueError('functional forward needs one observed dropout per projection output')
        return observed.sites[0]

    residual=(batch_size,sequence_length,canonical.architecture.hidden_size)
    add(input_plan.dropout_sites[0],residual)
    attention_roles={'q','k','v','o'}
    for mapping in canonical.mapping.layers:
        descriptor=canonical.architecture.for_layer(mapping.index)
        execution,_mask=masks[mapping.index]
        probability=execution.probability_dropout
        add(probability,(batch_size,descriptor.attention_heads,sequence_length,sequence_length))
        attention=tuple(p for p in mapping.projections if p.role in attention_roles)
        mlp=tuple(p for p in mapping.projections if p.role not in attention_roles)
        add(observe_output(mapping,mapping.attention_path,'o',attention,descriptor,'attention',
            rotary_dimension=descriptor.rope.rotary_dimension,probability_site=probability),residual)
        add(observe_output(mapping,mapping.mlp_path,'mlp_down',mlp,descriptor,'mlp'),residual)
    plan=FunctionalForwardDropoutPlan(root_seed,3,(SeedPhase('forward',1),),tuple(sites))
    return PhasedDropoutController(plan,model_seed=seed),masks


def apply_owned_dropout(owner, value, frame, *, backward=False):
    from .dense_compiled_dropout import CompiledTTDropoutOwner
    if isinstance(owner,CompiledTTDropoutOwner):
        method = owner.apply_backward if backward else owner.apply
        return method(value,frame,logical_shape=owner.logical_shape or (1,*tuple(value.shape)))
    from .dense_phased_dropout import PhasedDropoutOwner
    if backward and isinstance(owner,PhasedDropoutOwner) and owner.flattened:
        return owner.replay_functional_adjoint(value,saved_frame=frame)
    # Historical SplitMix/BF16-mask-div math and call order are unchanged.
    return owner.apply(value,frame)
