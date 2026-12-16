"""Distinct observed FP32 numerical admission; no automatic acceptance claim."""
from dataclasses import replace

from tt_finetune.runtime.dense_promoted_profile import observe_promoted_stochastic_profile, CONTRACT
from tt_finetune.runtime.execution_planner import PrimitiveSelection
from tt_finetune.runtime.execution_runtime import public_resident_admission, PublicResidentAdmission
from .architecture_runtime import ArchitectureInstallReport


def plan_promoted_public_candidate(model, config, canonical, plan, selected, *,
        profile_factory=None, observed_profile=None, contract=CONTRACT,
        attention_implementation='dense_fp32_stochastic_eager_native_experimental',
        attention_reason='actual FP32 score/divisor/probability/mask consumers; native manual backward, public qualification pending'):
    # This tiny gate observes actual semantics. The executor must separately
    # observe ADMITTED tokenized physical buckets, never allocate at this probe
    # geometry or treat a configured context ceiling as actual training S.
    factory = observe_promoted_stochastic_profile if profile_factory is None else profile_factory
    from tt_finetune.runtime.public_training_memory_policy import public_training_memory_semantic_probe
    if observed_profile is None:
        with public_training_memory_semantic_probe():
            profile = factory(model, canonical, sequence_buckets=(32,),
                **(dict(batch_size=plan.batch_size) if plan.batch_size != 1 else {}))
    else:
        from tt_finetune.runtime.dense_ordinal_affine_engine import verify_promoted_ordinal_geometry

        profile = observed_profile
        verify_promoted_ordinal_geometry(profile,canonical,plan.batch_size,32)
    stack = PrimitiveSelection('transformer_stack', 'dense_streamed_native_experimental',
        'public_qualification_pending', None, 'distinct observed FP32 lifted-stochastic native profile: '+contract)
    attention = PrimitiveSelection('attention', attention_implementation,
        'component_qualified_public_pending', None,
        attention_reason)
    plan = replace(plan, selected_stack_backend='resident_exact', safe_fallback=False,
        selections=tuple(stack if item.primitive == 'transformer_stack' else
            attention if item.primitive == 'attention' else item for item in plan.selections),
        admission_reason=stack.reason)
    # Module admission is derived from actual source owners and complete
    # canonical parameter coverage, never from modules_to_save configuration.
    module_admission = None
    from tt_finetune.runtime.dense_trainable_bridge import DenseModuleCanonicalState
    if isinstance(canonical,DenseModuleCanonicalState):
        from tt_finetune.runtime.dense_module_admission import observe_module_public_admission
        module_admission=observe_module_public_admission(model,canonical,sequence=32,
            batch_size=plan.batch_size,source_dropout_sites=tuple(row for row in profile.sites_by_sequence[32]if row['role']=='input'))
    admitted = public_resident_admission(config, plan,
        observed_module_trainables=module_admission is not None,
        observed_frozen_storage=getattr(canonical,'frozen_storage_policy',None),
        observed_lora_input_dropout=any(p.lora_dropout_source_module is not None for p in canonical.projections))
    if not admitted.admitted:
        raise ValueError('promoted public admission rejected: '+admitted.reason)
    if any(p.lora_dropout_source_module is not None for p in canonical.projections):
        model._tt_native_lora_input_dropout_candidate=True
    if module_admission is not None:
        model._tt_dense_module_trainables_owned=True
        model._tt_dense_module_public_admission=module_admission
    model._tt_dense_native_dropout_owned = True
    model._tt_dense_promoted_stochastic_owned = True
    report = ArchitectureInstallReport(canonical.architecture, canonical.mapping, plan, selected,
        (), None, None, 'resident_exact', None)
    return report, PublicResidentAdmission(True, 'resident_exact', stack.reason)
