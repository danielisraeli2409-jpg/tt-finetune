"""Resolve the one BDF-filtered logical chip; prove its actual Linux device FD.

GetPCIeDeviceID reports a filtered CLUSTER chip id, not a /dev minor. Those
namespaces must never be equated on the second physical board.
"""
import os
from pathlib import Path


def open_selected_device(ttnn,physical_index,*,close_device=None):
 if type(physical_index) is not int or physical_index<0:raise ValueError('physical card index must be explicit')
 actual=Path('/sys/class/tenstorrent')/('tenstorrent!'+str(physical_index))
 bdf=actual.resolve(strict=True).parent.parent.name
 if os.environ.get('TT_VISIBLE_DEVICES')!=bdf:raise RuntimeError('visibility must select the leased physical PCI BDF')
 count=int(ttnn.GetNumAvailableDevices())
 if count!=1:raise RuntimeError('qualified BDF visibility must expose exactly one logical TTNN chip')
 logical,=range(count)
 api_mapping={logical:int(ttnn.GetPCIeDeviceID(logical))}
 device=ttnn.open_device(device_id=logical)
 try:
  fds=[]
  for path in Path('/proc/self/fd').iterdir():
   try:target=os.readlink(path)
   except FileNotFoundError:continue
   if target.startswith('/dev/tenstorrent/'):fds.append(target)
  if not fds or set(fds)!={'/dev/tenstorrent/'+str(physical_index)}:
   raise RuntimeError('actual device FDs do not match the leased physical card: '+str(fds))
 except BaseException:
  (close_device or ttnn.close_device)(device);raise
 return device,dict(selected_logical_id=logical,selected_physical_index=physical_index,
  requested_PCI_BDF=bdf,visible_cluster_PCIe_chip_mapping=api_mapping,
  cluster_chip_ids_are_NOT_Linux_device_minors=True,actual_device_fds=fds)
