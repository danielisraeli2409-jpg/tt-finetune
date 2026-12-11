"""Canonical exact SDK Python dependencies actually used by Source owners.

The TTL operation decorator is a real implementation closure, even when its
wrapped function retains the caller's module name. Its source lives inside
the development vendored tree and outside the split-wheel package. Keep that
same dependency under one namespace and bind its bytes in Source identity.
"""
from pathlib import Path

PREFIX='@qualified_sdk/'
REVIEWED_PYTHON_PATHS=('ttl/ttl_api.py',)


def source_dependency_path(key):
    """Resolve only an exact reviewed SDK identity, without TT imports."""
    if key not in{PREFIX+name for name in REVIEWED_PYTHON_PATHS}:
        raise ValueError('Unreviewed SDK Python source identity')
    from .._runtime_bootstrap import bundled_site_packages
    root=Path(bundled_site_packages()).resolve(strict=True)
    path=(root/key.removeprefix(PREFIX)).resolve(strict=True)
    if not path.is_relative_to(root)or not path.is_file():
        raise ValueError('Qualified SDK owner Python source escaped its actual bundle')
    return path


def sdk_python_dependency_seals():
    from .._runtime_bootstrap import bundled_site_packages
    from .native_owner_families import sha
    root=Path(bundled_site_packages()).resolve(strict=True)
    result={}
    for relative in REVIEWED_PYTHON_PATHS:
        path=(root/relative).resolve(strict=True)
        if not path.is_relative_to(root)or not path.is_file():
            raise ValueError('Qualified SDK owner Python source escaped its actual bundle')
        result[PREFIX+relative]=sha(path)
    return result


def source_dependency_name(path,package_root):
    """No SDK import/client; identify the one real imported wrapper source."""
    import sys
    actual=Path(path).resolve(strict=True);package=Path(package_root).resolve(strict=True)
    ttl=sys.modules.get('ttl')
    origin=getattr(ttl,'__file__',None)
    if origin is not None:
        root=Path(origin).resolve(strict=True).parent
        if actual.is_relative_to(root):
            relative='ttl/'+actual.relative_to(root).as_posix()
            if relative not in REVIEWED_PYTHON_PATHS:
                raise ValueError('An additional SDK owner helper requires its exact source dependency')
            return PREFIX+relative
    if actual.is_relative_to(package):
        relative=actual.relative_to(package).as_posix()
        if relative.startswith('_runtime/'):
            raise ValueError('Unrepresented vendored SDK numerical helper')
        return relative
    return None
