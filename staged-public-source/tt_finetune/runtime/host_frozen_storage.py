"""Resource-selected CPU storage for immutable packed frozen weights.

The anonymous arena remains the default when it fits the observed host budget.
A private disk-backed Torch tensor permits reclaimable host pages otherwise.
This changes storage only: dtype, tile order, values, device upload, and every
native numerical owner remain unchanged. No evolving tensor/reference spill.
Files are unique and retained in the caller's evidence/cache directory, never
system swap or a replacement for system libraries. No cleanup is performed.
"""
import os
from pathlib import Path
import tempfile

import torch


def available_host_bytes():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('HOST RESOURCE LIMIT: available host memory is UNKNOWN')


def _filesystem_type(directory):
    # Multiple mounts may occupy the same path. A longest-prefix/lexicographic
    # choice can select a hidden tmpfs below an actual disk-backed bind mount.
    # Ask the opened directory's kernel descriptor for the visible mount ID.
    try:
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        return 'UNKNOWN'
    try:
        info = Path(f'/proc/self/fdinfo/{descriptor}').read_text().splitlines()
        mount_id = next((line.split()[1] for line in info if line.startswith('mnt_id:')), None)
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            before, separator, after = line.partition(' - ')
            if separator and before.split()[0] == mount_id:
                return after.split()[0]
        return 'UNKNOWN'
    except (OSError, IndexError):
        return 'UNKNOWN'
    finally:
        os.close(descriptor)


class FrozenHostStorage:
    """One host-resource decision per actual complete frozen allocation."""
    def __init__(self, directory, *, reserve_bytes=4*1024**3, available_bytes=None):
        if type(reserve_bytes) is not int or reserve_bytes < 4*1024**3:
            raise ValueError('frozen host storage must retain at least the 4GiB host safety reserve')
        if available_bytes is not None and (type(available_bytes) is not int or available_bytes < 0):
            raise ValueError('available host memory must be an observed nonnegative byte count')
        self.directory=Path(directory)
        self.reserve_bytes,self.available_bytes=reserve_bytes,available_bytes
        self.decisions=[]

    def allocate(self, shape, *, dtype, device):
        if (not isinstance(shape,tuple) or len(shape)!=2 or any(type(n) is not int or n<=0 for n in shape)
                or shape[1]!=32 or shape[0]%32 or torch.device(device).type!='cpu'
                or dtype not in (torch.bfloat16,torch.float32)):
            raise ValueError('frozen host storage requires complete tiled CPU BF16/FP32 pages')
        requested=shape[0]*shape[1]*torch.empty((),dtype=dtype).element_size()
        available=available_host_bytes() if self.available_bytes is None else self.available_bytes
        decision=dict(shape=shape,dtype=str(dtype),requested_bytes=requested,
            available_host_bytes_at_selection=available,reserve_bytes=self.reserve_bytes,
            arithmetic_changed=False,device_upload_changed=False)
        if requested+self.reserve_bytes<=available:
            output=torch.empty(shape,dtype=dtype,device=device)
            decision.update(storage='anonymous',path=None)
        else:
            self.directory.mkdir(parents=True,exist_ok=True)
            filesystem=_filesystem_type(self.directory)
            if filesystem in ('tmpfs','ramfs','hugetlbfs','UNKNOWN'):
                raise RuntimeError('HOST RESOURCE LIMIT: frozen spill requires known non-RAM filesystem storage')
            space=os.statvfs(self.directory)
            if space.f_bavail*space.f_frsize < requested:
                raise RuntimeError('HOST RESOURCE LIMIT: insufficient disk space for frozen host pages')
            descriptor,path=tempfile.mkstemp(prefix='frozen-pages.',suffix='.bin',dir=self.directory)
            os.close(descriptor)
            output=torch.from_file(path,shared=True,size=shape[0]*shape[1],dtype=dtype).reshape(shape)
            decision.update(storage='file_backed_shared',path=str(Path(path).resolve()),filesystem=filesystem,
                file_retained=True,anonymous_bytes_avoided=requested)
        self.decisions.append(decision)
        return output

    def provenance(self):
        return dict(contract='frozen_host_pages_storage_v1',decisions=list(self.decisions),
            selection='actual_frozen_bytes_plus_host_reserve_vs_observed_MemAvailable',
            evolving_state_spilled=False,native_numerical_acceptance=False)
