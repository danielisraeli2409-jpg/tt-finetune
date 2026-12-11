"""Resolve original stable card identities after PCI/device-node relocation."""
from copy import deepcopy
from pathlib import Path


def bind_current_devices(topology):
    if getattr(topology.lane, '_canonical_live_binding', False):
        return
    original_lane = topology.lane

    def lane(index=None):
        value = deepcopy(original_lane(index))
        stable = value['card'][2]
        device = (Path('/dev/tenstorrent/by-id')/stable).resolve(strict=True)
        if device.parent != Path('/dev/tenstorrent') or not device.is_char_device():
            raise RuntimeError('Original physical card has no live character endpoint: '+stable)
        pci = (Path('/sys/class/tenstorrent')/('tenstorrent!'+device.name)).resolve(strict=True).parent.parent
        if not (Path('/sys/bus/pci/devices')/pci.name).is_dir():
            raise RuntimeError('Original physical card has no live PCI identity: '+stable)
        # Keep its stable lane/lock index, Metal root and all vendor identities.
        # Only OS-assigned endpoint/BDF metadata is rebound. Original health
        # checks still verify link width/speed, temperature and exact identity.
        value['card'] = [pci.name, device.name, stable]
        return value

    lane._canonical_live_binding = True
    topology.lane = lane
