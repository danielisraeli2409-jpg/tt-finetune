"""Typed IA3 resource metadata for the existing RAW/unscaled Dense ledger.

No rank invention, CPU model computation, BF16 clone reuse, or alias credit.
Compiler-functional optimizer scratch stays explicitly unknown until observed.
"""
import torch


def _size(shape,dtype):
    from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
    shape=(1,)*max(0,2-len(shape))+tuple(shape)
    return tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)


def typed_ia3_baseline(canonical,packed,plan):
    if getattr(plan,'adapter_kind','lora')!='ia3':return None
    from .dense_state import bind_dense_trainable_plan
    bind_dense_trainable_plan(canonical,plan)
    if (plan.rank is not None or plan.physical_rank is not None or plan.lora_parameter_count!=0
            or canonical.architecture.semantic_fingerprint!=plan.architecture.semantic_fingerprint):
        raise ValueError('RAW typed IA3 baseline cannot invent LoRA rank/count or a different architecture')
    values=canonical.logical_state()
    actual={r.parameter_name:getattr(r,'parameter_shape',r.logical_shape)
            for r in packed.regions if r.parameter_name is not None}
    if (tuple(values)!=tuple(canonical.parameter_order)or set(actual)!=set(values)
            or len(actual)!=sum(r.parameter_name is not None for r in packed.regions)
            or tuple(packed.norm_parameter_order)!=tuple(canonical.parameter_order)
            or any(tuple(actual[name])!=tuple(value.shape) or packed.trainable_pages.dtype!=value.dtype
                   for name,value in values.items())):
        raise ValueError('RAW typed IA3 packing lost actual source names/shapes/precision/order')
    amount=sum(item.parameter_count*item.itemsize*4 for item in plan.typed_trainables)
    if amount!=sum(value.numel()*value.element_size()*4 for value in values.values()):
        raise ValueError('RAW typed IA3 logical four-plane baseline differs from actual source roots')
    return dict(contract='ACTUAL_SOURCE_TYPED_IA3_FOUR_PLANE_BASELINE_V1',
        replaced_logical_bytes=amount,actual_source_parameter_order=list(values),
        actual_source_parameters=[dict(name=name,shape=list(value.shape),dtype=str(value.dtype))for name,value in values.items()],
        logical_LoRA_rank=None,logical_LoRA_parameter_count=0,
        original_typed_source_plan_and_actual_packing_verified=True,
        no_BF16_or_LoRA_byte_formula_substitution=True)


def typed_projection_workspace(projection,*,batch,sequence):
    """Observe the SAME actual source callable used by DenseSinglePathProjection."""
    from .dense_projection_expression import (observe_ia3_projection,observe_frozen_projection,
        projection_expression_memory)
    p=projection;out,inp=p.weight_out_in.shape
    if (p.logical_rank is not None or p.lora_a is not None or p.lora_b is not None
            or p.trainable_source_module is not None or p.dora_magnitude is not None
            or p.lora_dropout_source_module is not None):
        raise ValueError('RAW typed projection account requires actual IA3/frozen single-path owner, not a fabricated LoRA/module substitute')
    shape=(batch,sequence,inp)
    if p.ia3_scale is not None:
        if p.ia3_source_module is None or p.ia3_parameter_name is None:
            raise ValueError('RAW typed IA3 workspace lost actual source scale/module identity')
        expression=observe_ia3_projection(p.ia3_source_module,input_shape=shape)
    elif p.frozen_source_module is not None:
        expression=observe_frozen_projection(p.frozen_source_module,input_shape=shape,
            input_dtype=p.weight_out_in.dtype)
    else:raise ValueError('RAW typed projection workspace has no original selected source callable')
    memory=projection_expression_memory(expression)
    specs={index:(tuple(shape),dtype)for index,(shape,dtype)in enumerate(zip(expression.root_shapes,expression.root_dtypes,strict=True))}
    specs.update({node.index:(tuple(node.shape),node.dtype)for node in(*expression.forward_nodes,*expression.backward_nodes)})
    saved=sum(_size(*specs[index])for index in expression.saved_indices)
    gradient=dict(expression.gradient_indices)
    named=sum(_size(*specs[index])for name,index in gradient.items()if name!='input')
    output=_size(*specs[expression.output_index]);input_gradient=_size(*specs[gradient['input']])
    return dict(contract='ACTUAL_TYPED_SINGLE_PATH_PROJECTION_RESOURCE_V1',path=p.path,role=p.role,
        caller_shape=list(shape),expression_sha256=expression.sha256,
        retained_checkpoint_bytes=saved,named_gradient_bytes=named,
        returned_output_and_adjoint_upper_bound_bytes=output+input_gradient+named,
        serial_private_upper_bound_bytes=memory['serial_private_upper_bound_bytes'],
        source_expression_memory=memory,logical_rank=None,
        all_saved_roots_and_nodes_counted_without_alias_credit=True,
        actual_source_precision_preserved=True,estimate_NOT_measured_peak=True)


def known_typed_update_phase(update):
    if update.get('contract')not in('source_typed_fp32_update_known_roots_v1',
            'source_typed_bf16_module_update_known_roots_v1','source_typed_plural_update_known_roots_v1'):
        return None
    total=update['known_owner_reserve_bytes'];persistent=update['persistent_buffer_reserve_bytes']
    if type(total)is not int or type(persistent)is not int or not total>=persistent>0:
        raise ValueError('RAW typed optimizer known-root reserve is inconsistent')
    return dict(contract='ACTUAL_SOURCE_TYPED_UPDATE_NECESSARY_ROOT_RESERVE_V1',
        additional_known_phase_bytes=total-persistent,known_owner_reserve_bytes=total,
        functional_optimizer_compiler_private_bytes='UNKNOWN_NOT_ZERO',
        separate_captured_compiler_lifetime_and_actual_allocator_qualification_required=True,
        BF16_descriptor_private_clone_counts_NOT_reused=True)
