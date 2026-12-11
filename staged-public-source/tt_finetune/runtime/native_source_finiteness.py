"""Reject nonfinite completed Source state before preparing a Native binding.

Read the existing owned checkpoint through mmap and bounded CPU inspections.
This is a cold preparation gate, never a second model or a training fallback.
"""
from pathlib import Path


def validate_saved_source_finiteness(path, *, maximum_chunk_bytes=8*1024*1024):
    import torch
    if type(maximum_chunk_bytes)is not int or maximum_chunk_bytes<4:
        raise ValueError('Source state inspection requires a positive bounded word chunk')
    path=Path(path)
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if not isinstance(saved,dict)or not all(isinstance(saved.get(k),dict)
            for k in('model_state_dict','optimizer_state_dict')):
        raise ValueError('Source completion requires its actual model and optimizer checkpoint')
    tensors=bytes_seen=0

    def chunks(value):
        bound=max(1,maximum_chunk_bytes//value.element_size())
        def visit(part):
            if part.numel()<=bound:
                yield part
                return
            axis=next(index for index,extent in enumerate(part.shape)if extent>1)
            other=part.numel()//part.shape[axis]
            extent=max(1,bound//other)
            # Slices remain views, including noncontiguous saved parameters.
            for begin in range(0,part.shape[axis],extent):
                yield from visit(part.narrow(axis,begin,min(extent,part.shape[axis]-begin)))
        yield from visit(value)

    def inspect(value,name):
        nonlocal tensors,bytes_seen
        if isinstance(value,torch.Tensor):
            if value.device.type!='cpu':
                raise ValueError('Source checkpoint inspection must not download live device tensors')
            if value.is_floating_point()or value.is_complex():
                for part in chunks(value):
                    if not bool(torch.isfinite(part).all()):
                        raise ValueError('Cold Native Source produced nonfinite saved state: '+name)
                tensors+=1;bytes_seen+=value.numel()*value.element_size()
        elif isinstance(value,dict):
            for key,item in value.items():inspect(item,name+'.'+str(key))
        elif isinstance(value,(list,tuple)):
            for index,item in enumerate(value):inspect(item,name+'.'+str(index))
    for key in('model_state_dict','optimizer_state_dict'):inspect(saved[key],key)
    if not tensors:
        raise ValueError('Source completion has no actual floating training state')
    return dict(status='ALL_SAVED_SOURCE_TRAINING_WORDS_FINITE',floating_tensors=tensors,
                inspected_logical_and_physical_bytes=bytes_seen,
                maximum_chunk_bytes=maximum_chunk_bytes,memory_mapped=True,
                independent_numerical_acceptance=False)
