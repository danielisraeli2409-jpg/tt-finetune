"""Original HOST-only preparation guard; no hardware mutation."""
from pathlib import Path
import sys


def guard():
    modules=[n for n in sys.modules if n.startswith(('torch_xla','pjrt_plugin_tt','ttnn','tt_torch'))]
    fds=[]
    for p in Path('/proc/self/fd').iterdir():
        try:target=str(p.resolve(strict=True))
        except FileNotFoundError:continue
        if target.startswith('/dev/tenstorrent/'):fds.append(target)
    maps=[s for s in Path('/proc/self/maps').read_text().splitlines()
        if any(n in s for n in ('libtt_metal.so','libTTMLIRRuntime.so','pjrt_plugin_tt.so'))]
    assert not modules and not fds and not maps
    return dict(TT_modules=modules,device_fds=fds,TT_maps=maps)
