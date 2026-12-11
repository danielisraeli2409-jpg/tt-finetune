"""Reclaimable storage for immutable CPU base parameters, before discovery.

This is storage placement, not offload arithmetic or native admission. Preserve
Parameter identity and complete shared storages (including offsets/strides).
No constructor, buffer, adapter, gradient, moment or device code is changed.
Unique private files are retained; system swap and libraries are untouched.
"""
import os
from pathlib import Path
import tempfile

import torch

from tt_finetune.runtime.host_frozen_storage import available_host_bytes, _filesystem_type


def _storage_key(tensor):
    if tensor.device.type == 'cpu' and tensor.layout == torch.strided:
        return tensor.untyped_storage()._cdata
    return None


def place_frozen_cpu_base(model, directory, *, reserve_bytes=4*1024**3):
    """Select from actual unique frozen bytes versus observed MemAvailable.

Call after PEFT/final dtype, BEFORE any canonical detached views are captured.
Existing external detached views are not discoverable: late calls are unsafe.
For fitting models preserve the exact original storage and create no files.
For the file tier preserve whole CPU BF16/FP32 storage groups, even when
distinct frozen Parameters are overlapping/strided views of the same storage.
Any evolving/buffer/ordinary tensor attribute sharing that storage fails closed
before mutation. Raw uint8 copies preserve all literal bits without arithmetic.
"""
    if type(reserve_bytes) is not int or reserve_bytes < 4*1024**3:
        raise ValueError('frozen base storage must retain at least the 4GiB host safety reserve')
    previous = getattr(model, '_tt_host_frozen_base_storage', None)
    if previous is not None:
        raise ValueError('frozen base storage placement must happen exactly once before discovery')
    groups = {}
    protected = set()
    unknown = []
    for name, parameter in model.named_parameters():
        key = _storage_key(parameter)
        if parameter.requires_grad:
            if key is not None:
                protected.add(key)
            continue
        if key is None:
            unknown.append(name)
            continue
        group = groups.setdefault(key, dict(parameters=[], nbytes=parameter.untyped_storage().nbytes(),
            dtype=parameter.dtype))
        group['parameters'].append((name, parameter))
    # Registered buffers and unsaved constructor tensor attributes are NEVER
    # rebound. Reject shared ownership rather than silently breaking aliases.
    protected_tensors = list(model.buffers())
    protected_tensors.extend(value for module in model.modules()
        for value in vars(module).values()
        if isinstance(value, torch.Tensor) and not isinstance(value, torch.nn.Parameter))
    for value in protected_tensors:
        key = _storage_key(value)
        if key is not None:
            protected.add(key)
    requested = sum(group['nbytes'] for group in groups.values())
    available = available_host_bytes()
    report = dict(contract='frozen_cpu_base_storage_v1',
        selection='actual_unique_frozen_storage_bytes_plus_host_reserve_vs_observed_MemAvailable',
        requested_bytes=requested, available_host_bytes_at_selection=available,
        reserve_bytes=reserve_bytes, unique_storage_count=len(groups),
        frozen_parameter_count=sum(len(group['parameters']) for group in groups.values()),
        arithmetic_changed=False, evolving_state_spilled=False,
        buffers_and_constructor_attributes_unchanged=True,
        parameter_identity_and_storage_aliases_preserved=True,
        native_numerical_acceptance=False, files=[])
    if requested + reserve_bytes <= available and not unknown:
        report.update(storage='anonymous_unchanged', anonymous_bytes_avoided=0)
        model._tt_host_frozen_base_storage = report
        return report
    if unknown:
        raise ValueError('frozen base file storage requires known CPU strided parameters: '+', '.join(unknown))
    # Validate EVERY ownership group before creating files or rebinding ANY
    # parameter. Arbitrary strides/offsets are preserved by whole-storage copy.
    for key, group in groups.items():
        if key in protected:
            raise ValueError('frozen base storage shares ownership with evolving/buffer/constructor tensor')
        dtype = group['dtype']
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError('frozen base file storage requires CPU BF16/FP32 parameters')
        for name, parameter in group['parameters']:
            if (type(parameter) is not torch.nn.Parameter or parameter.dtype != dtype
                    or parameter.grad is not None or parameter.is_conj() or parameter.is_neg()
                    or any(stride < 0 for stride in parameter.stride())
                    or group['nbytes'] % parameter.element_size()):
                raise ValueError('unknown frozen parameter storage/view contract: '+name)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    filesystem = _filesystem_type(directory)
    if filesystem in ('tmpfs', 'ramfs', 'hugetlbfs', 'UNKNOWN'):
        raise RuntimeError('HOST RESOURCE LIMIT: frozen base requires known non-RAM filesystem storage')
    space = os.statvfs(directory)
    if space.f_bavail * space.f_frsize < requested:
        raise RuntimeError('HOST RESOURCE LIMIT: insufficient disk space for frozen CPU base')
    report.update(storage='file_backed_shared', filesystem=filesystem,
        file_retained=True, anonymous_bytes_avoided=0, completed=False)
    # Keep an incremental report if an I/O error interrupts placement. Original
    # bytes are never discarded before the corresponding copy completes.
    model._tt_host_frozen_base_storage = report
    with torch.no_grad():
        for group in groups.values():
            descriptor, path = tempfile.mkstemp(prefix='frozen-base.', suffix='.bin', dir=directory)
            os.close(descriptor)
            mapped = torch.from_file(path, shared=True, size=group['nbytes'], dtype=torch.uint8)
            first = group['parameters'][0][1]
            source = torch.empty(0, dtype=torch.uint8).set_(first.untyped_storage(),
                0, (group['nbytes'],), (1,))
            # No full-model temporary; each original storage is released after
            # its exact byte handoff. Copies do not touch the floating-point ALU.
            mapped.copy_(source)
            typed = mapped.view(group['dtype'])
            for _, parameter in group['parameters']:
                parameter.data = typed.as_strided(parameter.shape, parameter.stride(),
                    parameter.storage_offset())
            report['files'].append(dict(path=str(Path(path).resolve()), bytes=group['nbytes'],
                dtype=str(group['dtype']), parameters=[name for name, _ in group['parameters']]))
            report['anonymous_bytes_avoided'] += group['nbytes']
            del source, typed, mapped
    report['completed'] = True
    return report
