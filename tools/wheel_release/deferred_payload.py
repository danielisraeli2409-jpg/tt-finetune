"""Coordinated supplemental runtime payloads. No build environment in the installed graph."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from build_local_wheels import PAYLOAD_BYTES, atomic_bytes, wheel
from runtime_resolver import canonical, ensure_bundle, sha256


def package(directory, source, work, wheels, version, primary, names, *, portable=False):
    receipt = json.loads((directory/"archive.json").read_bytes())
    meta = directory/"manifest.json"
    archive = directory/"deferred.tar.gz"
    if sha256(meta) != receipt["manifest"] or sha256(archive) != receipt["sha256"]:
        raise ValueError("Sealed deferred archive changed")
    manifest = json.loads(meta.read_bytes())
    pins = manifest["provenance"]
    if (pins["allocator"]["patch"] != sha256(source.parent/"tools/release_sdk/physical-bank-extent.patch")
            or pins["allocator"]["worker_domain"] != sha256(source.parent/"tools/release_sdk/worker-l1-domain.patch")
            or pins["allocator"]["exact_placement"] != sha256(source.parent/"tools/release_sdk/exact-placement.patch")):
        raise ValueError("Different allocator build")
    if (pins["upstream"] != primary or archive.stat().st_size != manifest["compressed_bytes"]
            or pins["input_lock"] != sha256(source.parent/"tools/release_sdk/inputs.json")):
        raise ValueError("Different SDK or build lock")
    for key, digest in pins["sources"].items():
        path = Path(key)
        if path.is_absolute() or ".." in path.parts or sha256(source.parent/path)!=digest:
            raise ValueError(f"Native source changed since SDK build: {key}")
    index = max(int(name.rsplit("-",1)[1]) for name in names if "-payload-" in name)
    parts = []
    result = {}
    with archive.open("rb") as stream:
        while data := stream.read(PAYLOAD_BYTES):
            index += 1
            dist = f"tt-finetune-runtime-payload-{index:03}"
            package_name = dist.replace("-","_")
            item = wheel(dist,version,[(package_name+"/__init__.py",b"",0o644),
                                       (package_name+"/payload.bin",data,0o644)],wheels,platform=True,portable=portable)
            result[dist]=Path(item["path"])
            parts.append(dict(index=len(parts)+1,package=package_name,resource="payload.bin",
                              bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    manifest["parts"] = parts
    identity = hashlib.sha256(canonical(manifest)).hexdigest()
    with ExitStack() as stack:
        def opener(part):
            z=stack.enter_context(ZipFile(result[part["package"].replace("_","-")]))
            return z.open(part["package"]+"/"+part["resource"])
        root = ensure_bundle(manifest,identity,cache_base=work/"seal-verification",opener=opener)
        if json.loads((root/"provenance.json").read_bytes()) != pins:
            raise ValueError("Runtime source receipt differs after packaging")
    cache = {"lib64/"+k:pins["libraries"][k] for k in ("libtt_metal.so","_ttnncpp.so")}
    cache["lib64/libTTMLIRRuntime.so"]=pins["runtime_sha256"]
    release = dict(primary=primary,deferred=identity,cache_libraries=cache,requires=sorted(result))
    atomic_bytes(source/"native_engine/_deferred_identity.json",canonical(release)+b"\n")
    atomic_bytes(source/"native_engine/_deferred_manifest.json",canonical(manifest)+b"\n")
    return release
