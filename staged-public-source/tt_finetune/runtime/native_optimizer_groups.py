"""Requested bounded groups around the existing source-typed AdamW formula."""
import math


def scheduled_group_update(owner,logical,gradients,step,learning_rate):
    import torch
    from .scheduled_adamw_math import scheduled_adamw_parameter_step
    owner.actual_optimizer_pack_granularity=owner.execution_policy.pack_granularity(
        owner.packed.trainable_pages.element_size())
    requested=owner.execution_policy.groups(owner.packed.regions,
        itemsize=owner.packed.trainable_pages.element_size(),physical=False)
    # A real LR group is a numerical boundary. Never combine differing LoRA+
    # multipliers into one scalar field just to fill an optimizer buffer.
    groups=[]
    for group in requested:
        pending=[];multiplier=None
        for segment in group:
            current=owner.multipliers[segment[0]]
            if pending and current!=multiplier:groups.append(tuple(pending));pending=[]
            multiplier=current;pending.append(segment)
        if pending:groups.append(tuple(pending))
    result=[{name:value.clone()for name,value in plane.items()}for plane in logical]
    next_step=None
    for group in groups:
        count=sum(size for _,_,size in group);extent=(count+1023)//1024*1024
        def pack(values):
            pieces=[values[name].reshape(-1)[begin:begin+size]for name,begin,size in group]
            if all(piece.numel()%32==0 for piece in pieces):
                value=torch.cat([piece.reshape(-1,32)for piece in pieces]).reshape(-1)
            else:value=torch.cat(pieces)
            from .source_optimizer_padding import pack_source_optimizer_parameter
            return pack_source_optimizer_parameter(value,extent).clone()
        values=[pack(plane)for plane in logical]
        local_step=step.clone()
        group_lr=learning_rate*owner.multipliers[group[0][0]]
        from .native_frontend_fx import source_step
        values,local_step=source_step(owner,values,pack(gradients),local_step,group_lr[:1,:1])
        if next_step is None:next_step=local_step
        cursor=0
        for name,begin,size in group:
            for plane,value in zip(result,values,strict=True):
                flat=plane[name].reshape(-1).clone()
                flat[begin:begin+size]=value.reshape(-1)[cursor:cursor+size]
                plane[name]=flat.reshape(plane[name].shape)
            cursor+=size
    return result,next_step,tuple(groups)
