"""Observe frozen input plans from their actual engine owners."""
from __future__ import annotations


def observed_input_plans(executor):
    host=getattr(executor.edges,'host',None)
    profile=getattr(executor.engine,'profile',None)
    modules=(dict(enumerate(executor.edges.source_input_plans))
             if getattr(executor.edges,'requires_native_module_input',False)else{})
    sources=(modules,getattr(host,'plans',{}),getattr(profile,'input_plans',{}))
    plans={}
    for source in sources:
        for plan in source.values():
            geometry=(getattr(plan,'batch_size',None),plan.sequence_length)
            if any(type(value)is not int or value<1 for value in geometry):
                raise ValueError('Frozen input plan lacks its actual physical geometry')
            previous=plans.setdefault(geometry,plan)
            if previous is not plan:
                raise ValueError('Two distinct owners declare the same frozen input geometry')
    return tuple(plans[key]for key in sorted(plans))


def fixed_lookup_record(plan,index):
    """Only frozen table indexing, never decoder activations or random masks."""
    import hashlib,torch
    name,table,indices=plan.lookups[index]
    if indices is None or index in dict(getattr(plan,'position_lookups',())):
        raise ValueError('Fixed input lookup requires its actual constant observed indices')
    if (table.requires_grad or table.device.type!='cpu'or table.dtype!=torch.bfloat16
            or indices.device.type!='cpu'or indices.dtype!=torch.int64):
        raise ValueError('Fixed source input lookup must be frozen typed HOST state')
    value=torch.nn.functional.embedding(indices,table).contiguous()
    raw=value.view(torch.uint8).numpy().tobytes()
    return dict(source_kind='OBSERVED_FROZEN_TABLE_FIXED_INDICES_V1',source_table=name,
        sequence_length=plan.sequence_length,shape=list(value.shape),data_type_enum=2,itemsize=2,
        bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),frozen_table=True,
        token_value_independent_indices=True,source_edge_plan_reused=True)
