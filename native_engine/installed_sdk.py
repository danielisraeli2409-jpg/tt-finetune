"""Resolve sealed relative controller receipts against the installed SDK only.

Build inputs are verified when sealing. At runtime no object files, host
headers, working directories or historical compiler receipts are needed.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

from tt_finetune.runtime.native_input_tape import digest

IDENTITY = Path(__file__).with_name("_deferred_identity.json")
MANIFEST = Path(__file__).with_name("_deferred_manifest.json")
SCHEMA = "TT_INSTALLED_ROLE_V1"


def contract():
    if not IDENTITY.exists():
        if MANIFEST.exists():
            raise ValueError("Missing installed deferred SDK identity")
        return None
    if IDENTITY.is_symlink() or MANIFEST.is_symlink():
        raise ValueError("Invalid deferred SDK authority")
    return json.loads(IDENTITY.read_bytes())


def cache_libraries():
    info = contract()
    if info is None:
        return ()
    return (info["cache_libraries"],)


@lru_cache(maxsize=4)
def _resolve(base, identity, upstream):
    from tt_finetune_runtime.resolver import ensure_bundle
    data = json.loads(MANIFEST.read_bytes())
    pins = data["provenance"]
    if pins["upstream"] != upstream:
        raise ValueError("Different primary and deferred SDK revisions")
    root = ensure_bundle(data, identity, cache_base=base)
    if pins != json.loads((root/"provenance.json").read_bytes()):
        raise ValueError("Installed SDK build provenance changed")
    return root, pins


def profile_fields(runtime):
    """No device access. Preserve the base launcher's installed namespace."""
    info = contract()
    if info is None:
        return None
    base = Path(runtime["bundle_root"]).resolve(strict=True)
    if base.name != runtime["bundle_id"] or info["primary"] != runtime["bundle_id"]:
        raise ValueError("Deferred SDK requires its matched primary runtime")
    root, pins = _resolve(base.parent, info["deferred"], base.name)

    def role(name):
        seal = pins["roles"][name]
        return dict(path=str(root/name/"VERIFIED_BUILD.json"), sha256=seal["receipt"])

    recording = {k:dict(role(k), controller_sha256=pins["roles"][k]["binary"])
                 for k in ("physical", "mock", "demand")}
    workers = {k:role("pjrt-"+k) for k in ("mock", "component", "training")}
    return dict(deferred_recording_builds=recording, deferred_layerwise_resources=dict(
        workers=workers, packer=dict(path=str(root/"pack-intervals"),sha256=pins["packer"])))


def load_role(path):
    """Resolve a relocatable proof or preserve the explicit development receipt."""
    path = Path(path)
    raw = path.read_bytes()
    record = json.loads(raw)
    info = contract()
    if record.get("schema") != SCHEMA:
        if info is not None:
            raise ValueError("Installed SDK requires sealed worker roles")
        return record
    if info is None or path.is_symlink() or not path.is_absolute():
        raise ValueError("Unbound SDK worker")
    from tt_finetune_runtime import qualified_runtime
    runtime = qualified_runtime()
    primary = Path(runtime["bundle_root"]).resolve(strict=True)
    if primary.name != info["primary"] or primary.name != runtime["bundle_id"]:
        raise ValueError("Incompatible primary SDK")
    root, pins = _resolve(primary.parent, info["deferred"], primary.name)
    owner = record["owner"]
    seal = pins["roles"][owner]
    if (path != root/owner/"VERIFIED_BUILD.json" or path.resolve(strict=True) != path
            or hashlib.sha256(raw).hexdigest() != seal["receipt"]
            or record["bindings"] != pins["bindings"] or record["sha256"] != seal["binary"]):
        raise ValueError("Deferred SDK role is not sealed by the active installation")
    binary = path.parent/record["binary"]
    if binary.resolve(strict=True) != binary or digest(binary) != seal["binary"]:
        raise ValueError("Deferred worker executable changed")
    vendor = Path(runtime["sdk_root"])
    shared = {str(root/"lib64"/name):value for name,value in pins["libraries"].items()}
    shared[str(vendor/"lib64/libTTMLIRRuntime.so")] = pins["runtime_sha256"]
    libraries = [root/"lib64", vendor/"lib64", *runtime["compat_library_directories"],
                 vendor.parent/"pjrt_plugin_tt.libs", Path(sys.base_prefix)/"lib"]
    result = dict(record, libraries=list(map(str,libraries)), dependencies=shared)
    if record["binary"] == "controller.so":
        result["controller_files"] = {str(binary):seal["binary"]}
    elif record["binary"] == "worker.so":
        result["worker"] = str(binary)
        result["dependencies"][str(binary)] = seal["binary"]
    else:
        raise ValueError("Invalid installed worker type")
    return result


def role_cache(build, lane_root):
    """Keep generated files outside both verified SDK trees, separated per physical device."""
    if build["proof"].get("schema") != SCHEMA:
        return build["folder"]
    from tt_finetune.runtime.native_runtime_install import _private_directory
    lane = Path(lane_root).resolve(strict=True)
    cache = _private_directory(lane.parent / ("deferred-" + lane.name))
    return _private_directory(cache / build["folder"].parent.name)
