"""Explicit storage policy for descriptor-only AdamW workspace templates.

The three full compiler-private buffers and immutable state destinations stay
unchanged. Tiny external seeds carry dtype/layout metadata, not optimizer data.
This policy is captured at construction; actual metadata binding must precede
materialization. It grants neither numerical nor whole-model capacity proof.
"""
import os

from .public_training_memory_policy import selected_training_storage

ENV = 'TT_FINETUNE_ADAMW_TEMPLATE_STORAGE'
COMPACT = 'compact_metadata_v2'


def selected_compact_adamw_templates():
    value = selected_training_storage(ENV, '').strip()
    from .adamw_range_storage import bounded_private_budget
    if bounded_private_budget(value) is not None:
        return True
    if value in ('', 'legacy'):
        return False
    if value != COMPACT:
        raise ValueError('unknown AdamW template storage policy: ' + value)
    return True


def bind_compact_adamw_templates(owner):
    """Validate real owner/tensor metadata, with no reads or device calls."""
    import torch
    operation = owner.adamw_owner
    rows = owner.packed.trainable_pages.shape[0]
    chunk = getattr(operation,'adamw_range_rows',None)
    if chunk is not None:
        from ..kernels.tt_lang_adamw_range_descriptor_owner import AdamWRangePlan
        from .adamw_range_storage import private_specs
        from .native_execution_policy import AdamWPageGroupPlan
        plan = getattr(operation,'plan',None)
        grouped=type(plan)is AdamWPageGroupPlan
        if (type(plan)not in(AdamWRangePlan,AdamWPageGroupPlan) or plan.full_rows!=rows
                or (plan.private_rows if grouped else plan.chunk_rows)!=chunk
                or (chunk>rows if grouped else chunk>=rows) or operation.physical_programs!=4*len(plan.ranges)
                or operation.compact_private_specs!=private_specs(plan.private_rows)
                or operation.compiler_private_specs!=private_specs(plan.private_rows)
                or not getattr(operation,'range_descriptor_hashes',None)
                or not getattr(operation,'range_owned_source_sha256',None)):
            raise ValueError('compact AdamW bounded range owner differs from actual private geometry')
    if (not getattr(owner, 'compact_adamw_templates', False)
            or getattr(operation, 'compact_template_seeds', False) is not True
            or operation.rows != rows or operation.compiler_owned_internal_tensors != 3
            or (chunk is None and operation.physical_programs != 4)):
        raise ValueError('compact AdamW storage requires its actual descriptor owner')
    if owner._debug_split_adamw or owner._debug_zero_adamw:
        raise ValueError('compact AdamW storage does not reserve diagnostic extra buffers')
    expected = [
        {'source_operand': 5, 'memory': 'clone', 'shape': [4*rows,32], 'data_format': 'BFloat16', 'layout': 'tile'},
        {'source_operand': 6, 'memory': 'clone', 'shape': [rows,32], 'data_format': 'Float32', 'layout': 'tile'},
        {'source_operand': 6, 'memory': 'clone', 'shape': [rows,32], 'data_format': 'Float32', 'layout': 'tile'},
    ]
    if chunk is not None:
        expected = private_specs(plan.private_rows)
    if operation.compact_private_specs != expected:
        raise ValueError('compact AdamW private workspace geometry differs from descriptor rows')
    for name, dtype in (('moments_template', torch.bfloat16), ('denominator_template', torch.float32)):
        value = getattr(owner, name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != (32,32) or value.dtype != dtype:
            raise ValueError('compact AdamW metadata seed differs: ' + name)
    outputs = owner._optimizer_outputs
    if len(outputs) != 2 or outputs[0] is outputs[1]:
        raise ValueError('compact AdamW must preserve two distinct immutable state destinations')
    for value in (owner.optimizer_state, *outputs):
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != (3*rows,32)
                or value.dtype != torch.bfloat16):
            raise ValueError('compact AdamW must preserve entire physical parameter/moment state')
    report = dict(policy=COMPACT,env=ENV,physical_parameter_rows=rows,
        external_metadata_seed_shapes=[[32,32],[32,32]],
        actual_full_compiler_private_specs=expected,actual_descriptor_hashes=dict(operation.descriptor_hashes),
        full_private_workspaces_and_two_immutable_outputs_preserved=True,
        actual_owner_and_seed_metadata_verified_before_materialization=True,
        no_tensor_reads_or_device_calls=True,numerical_or_model_capacity_accepted=False)
    if chunk is not None:
        from .adamw_range_storage import BOUNDED
        report.update(policy=BOUNDED,physical_range_rows=chunk,physical_range_count=len(plan.ranges),
            physical_programs=operation.physical_programs,actual_bounded_compiler_private_specs=expected,
            actual_range_descriptor_hashes=operation.range_descriptor_hashes,
            actual_range_owned_source_sha256=operation.range_owned_source_sha256,
            full_private_workspaces_and_two_immutable_outputs_preserved=False,
            full_immutable_state_and_two_outputs_preserved=True,
            actual_full_compiler_private_specs=None,integer_NoC_address_changes_only=True,
            existing_four_phase_compute_CB_and_scalar_schedule_preserved=True)
    if chunk is not None and grouped:
        report.update(policy='public_optimizer_page_groups_v1',actual_page_groups=plan.page_groups,
            requested_optimizer_policy=operation.public_optimizer_execution_policy)
    return report
