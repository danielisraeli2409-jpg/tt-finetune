"""Explicit resource budgets for the promoted native profile factory.

The existing default and conservative estimators are unchanged. A trusted
controller may declare a different budget after checking its device/runtime;
this module does NOT measure capacity, open a device or read qualification
artifacts. A declaration is never numerical acceptance or hardware-fit proof.
Other native factories do not consume this opt-in promoted-profile policy.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import json
import os


ENVIRONMENT = 'TT_FINETUNE_DENSE_PROMOTED_RESOURCE_BUDGET'


@dataclass(frozen=True)
class DenseResourceBudget:
    budget_bytes: int
    allocator_capacity_bytes: int

    def __post_init__(self):
        if (any(type(n) is not int or not 0 < n < 2**63
                for n in (self.budget_bytes,self.allocator_capacity_bytes))
                or (not allocator_driven_public_training() and self.budget_bytes >= self.allocator_capacity_bytes)):
            raise ValueError('dense resource budget requires positive int64 bytes and reserved allocator headroom')

    def provenance(self):
        return dict(budget_bytes=self.budget_bytes,allocator_capacity_bytes=self.allocator_capacity_bytes,
            reserved_outside_budget_bytes=max(0,self.allocator_capacity_bytes-self.budget_bytes),
            declared_target_exceeds_capacity=self.budget_bytes>self.allocator_capacity_bytes,
            capacity_source='explicit_controller_declaration_NOT_live_query',
            capacity_proven=False,model_accuracy_accepted=False,
            conservative_estimator_unchanged=True)


def _unique_fields(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError('dense resource budget has duplicate fields')
        result[key] = value
    return result


def requested_dense_resource_budget():
    raw = os.environ.get(ENVIRONMENT)
    if raw is None:
        return None
    try:
        value = json.loads(raw,object_pairs_hook=_unique_fields)
    except (ValueError,TypeError) as exc:
        raise ValueError('dense resource budget must be an explicit valid JSON declaration') from exc
    if type(value) is not dict or set(value) != {'budget_bytes','allocator_capacity_bytes'}:
        raise ValueError('dense resource budget requires exactly budget_bytes and allocator_capacity_bytes')
    return DenseResourceBudget(**value)


def observe_resource_budgeted_profile(factory,model,canonical,*,sequence_buckets,batch_size=1):
    """Preserve the default call exactly; never retry a rejected owner/budget."""
    budget = requested_dense_resource_budget()
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('dense resource observation requires the actual positive batch size')
    kwargs=dict(batch_size=batch_size) if batch_size!=1 else {}
    if budget is None:
        return factory(model,canonical,sequence_buckets=sequence_buckets,**kwargs)
    profile = factory(model,canonical,sequence_buckets=sequence_buckets,budget_bytes=budget.budget_bytes,**kwargs)
    memory = getattr(profile,'memory',None)
    if not isinstance(memory,dict):
        raise ValueError('dense resource budget requires emitted profile memory accounting')
    reported = memory.get('budget_bytes',getattr(profile,'budget_bytes',None))
    estimated = memory.get('estimated_device_bytes')
    if (type(reported) is not int or reported != budget.budget_bytes
            or type(estimated) is not int or not memory_contract_valid(estimated,budget.budget_bytes)):
        raise ValueError('dense resource budget must retain the actual conservative estimate and selected budget')
    memory['resource_budget_declaration'] = budget.provenance()
    return profile
