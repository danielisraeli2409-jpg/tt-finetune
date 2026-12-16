"""Exact package-relative pins for a relocated SDK, independent of training proofs."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

# The packaging step sets this once, after checking both the original and the
# relocated bundle. Absence is valid only in a source / unrelocated build.
RELOCATION_SHA256 = None
RESOURCE = "_resources/elf-bindings.json"


@lru_cache(maxsize=1)
def bindings():
    if RELOCATION_SHA256 is None:
        return None
    path = Path(__file__).resolve().parents[1] / RESOURCE
    data = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(data).hexdigest() != RELOCATION_SHA256:
        raise ValueError("Relocated runtime identity changed")
    record = json.loads(data)
    if record["schema"] != "TTF_ELF_BINDING_V1":
        raise ValueError("Unknown ELF relocation contract")
    return record


def verify_runtime(root, manifest_hash):
    doc = bindings()
    if doc is None:
        return
    from tt_finetune_runtime import qualified_runtime
    sdk = qualified_runtime()
    if (sdk["bundle_id"] != doc["bundle_id"] or manifest_hash != doc["runtime_manifest"]
            or Path(sdk["sdk_root"]).resolve(strict=True) != Path(root).resolve(strict=True)):
        raise ValueError("Relocated library, runtime manifest or SDK root differs")


def live(owner, relative, expected, size=None):
    doc = bindings()
    if doc is None:
        return expected, size
    key = str(relative)
    if owner not in ("sdk", "engine") or Path(key).is_absolute() or ".." in Path(key).parts:
        raise ValueError("Invalid ELF owner or relative path")
    row = doc[owner].get(key)
    if row is None:
        return expected, size
    if row["before"] != expected:
        raise ValueError("Wrong predecessor for portable runtime dependency " + key)
    return row["after"], row["bytes"]


def sdk_pin(relative, expected):
    return live("sdk", relative, expected)[0]


def engine_pin(relative, expected):
    return live("engine", relative, expected)[0]


def pjrt_pin(source):
    return sdk_pin("pjrt_plugin_tt.so", source.manifest()["qualified_pjrt_sha256"])
