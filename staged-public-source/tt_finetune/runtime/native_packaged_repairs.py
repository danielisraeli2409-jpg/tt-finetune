"""Relocate optional SDK repairs without changing their original authorities.

Original build/loader proofs are opaque immutable evidence. Only separately
declared runtime dependencies are resolved relative to the installed package
and exact SDK bundle. Build tools, source headers and historical paths are
never required at runtime. Installation does not qualify or enable a repair.
No DSO, compiler, device, source numerical graph or model is loaded here.
"""
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import stat
import tempfile

SCHEMA="TT_FINETUNE_PACKAGED_SDK_REPAIR_REGISTRY_V1"
RELOCATION="TT_FINETUNE_PACKAGED_SDK_REPAIR_RELOCATION_V1"
REGISTRY="_resources/sdk_repairs/REGISTRY.json"


def _sha(path):
    with Path(path).open("rb")as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def _json(value):
    return json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()+b"\n"


def _pin(item):
    path=Path(item["path"])
    if not path.is_file()or path.is_symlink()or _sha(path)!=item["sha256"]:
        raise ValueError("Packaged repair artifact identity changed")
    return path.resolve(strict=True)


def _reference(item,*,package,sdk):
    name=item.get("path");root=item.get("root")
    if (not isinstance(name,str)or not name or PurePosixPath(name).is_absolute()
            or any(part in(".","..")for part in PurePosixPath(name).parts)
            or "\\"in name or root not in("package","sdk")):
        raise ValueError("Repair resource must use an owned relative package/SDK reference")
    base=package if root=="package"else sdk
    path=base.joinpath(*PurePosixPath(name).parts)
    actual=path.resolve(strict=True)
    if not actual.is_relative_to(base)or _sha(actual)!=item["sha256"]:
        raise ValueError("Repair relative resource escaped or changed")
    return dict(path=str(actual),sha256=item["sha256"])


def _registry(package,expected=None):
    path=package/REGISTRY
    if path.is_symlink()or not path.is_file()or path.stat().st_size>1024*1024:
        raise ValueError("Installed SDK repair registry is absent or unsafe")
    if expected is not None and _sha(path)!=expected:
        raise ValueError("Installed repair registry differs from relocation receipt")
    value=json.loads(path.read_text())
    if value.get("schema")!=SCHEMA or not isinstance(value.get("repairs"),dict):
        raise ValueError("Installed SDK repair registry schema differs")
    return value,dict(path=str(path),sha256=_sha(path))


def _resolved(name,*,package,sdk,expected_registry=None):
    registry,registry_identity=_registry(package,expected_registry)
    row=registry["repairs"][name]
    if row.get("default_enabled")is not False or row.get("acceptance")!="EXPERIMENTAL_NOT_ACCEPTED":
        raise ValueError("Packaged repair cannot silently acquire numerical/physical/default acceptance")
    original=_reference(row["original_manifest"],package=package,sdk=sdk)
    raw=json.loads(_pin(original).read_text())
    from .native_portable_elf_derivation import sdk_pin, engine_pin, identity
    derivation = identity(package)
    if row["kind"] == "compiler_statistics_local" and os.environ.get("TT_FINETUNE_PORTABLE_COMPILER_PROBE") != "1":
        from .native_portable_release_policy import compiler_admitted
        compiler_admitted(package)
    def live(item):
        if item["root"] == "sdk":
            return sdk_pin(sdk, item["path"], item["sha256"], package=package)
        if item["root"] == "package":
            return engine_pin(package, "tt_finetune/" + item["path"], item["sha256"])
        raise ValueError("Unknown portable repair reference root")
    runtime={key:live(item)for key,item in row["runtime"].items()}
    if not runtime or row.get("kind")not in("embedding_backward_descriptor","compiler_statistics_local"):
        raise ValueError("Packaged repair runtime kind/closure is incomplete")
    result=deepcopy(raw)
    if row["kind"]=="embedding_backward_descriptor":
        if row["runtime"]["dso"]["sha256"]!=raw["dso"]["sha256"]:
            raise ValueError("Relocation changed original descriptor repair bytes")
        # A runtime manifest must not present historical compiler/header/source
        # paths as live dependencies. Preserve their ORIGINAL bytes separately.
        fields=("contract","scope","exported_symbol","default_enabled","numerical_acceptance","physical_acceptance",
            "original_reader_compute_kernels_unchanged","logical_parameter_and_gradient_shapes_unchanged",
            "fresh_process_and_disclosed_independent_Source_required","descriptor_recipe",
            "preparation_only_counter_and_explicit_component_capture")
        result={key:raw[key]for key in fields if key in raw}
        result["original_build_provenance"]=original
        result["dso"]=runtime["dso"]
        result["sdk_files"]={key:live(item)for key,item in row["sdk_files"].items()}
        if set(result["sdk_files"])!=set(raw["sdk_files"])or any(row["sdk_files"][key]["sha256"]!=item["sha256"]for key,item in raw["sdk_files"].items()):
            raise ValueError("Relocation changed descriptor SDK ABI authorities")
    else:
        for key in("compiler","pass","host_proof","loader_proof"):
            if row["runtime"][key]["sha256"]!=raw[key]["sha256"]:
                raise ValueError("Relocation changed original compiler/proof bytes")
            result[key]=runtime[key]
    closure={registry_identity["path"]:registry_identity["sha256"],original["path"]:original["sha256"]}
    for item in(*runtime.values(),*result.get("sdk_files",{}).values()):
        closure[item["path"]]=item["sha256"]
    result["_packaged_relocation"]=dict(schema=RELOCATION,repair=name,kind=row["kind"],
        package_root=str(package),sdk_root=str(sdk),registry=registry_identity,
        original_manifest=original,runtime_closure=closure,
        build_inputs_are_provenance_only=True,original_manifest_bytes_unchanged=True,
        numerical_or_physical_acceptance=False,default_enabled=False,
        stale_ELF_runpath_NOT_rewritten=False,cold_relocated_ELF_loading_qualification_required=True,
        portable_derivation=derivation)
    from .native_portable_elf_derivation import DERIVATION, DERIVATION_SHA256
    closure[str(package/DERIVATION)] = DERIVATION_SHA256
    return result


def read_relocated_document(document):
    """Reconstruct from immutable relative references; reject edited receipts."""
    receipt=document.get("_packaged_relocation",{})
    if receipt.get("schema")!=RELOCATION:
        raise ValueError("SDK repair has no exact packaged relocation receipt")
    package=Path(receipt["package_root"]).resolve(strict=True)
    sdk=Path(receipt["sdk_root"]).resolve(strict=True)
    expected=_resolved(receipt["repair"],package=package,sdk=sdk,
        expected_registry=receipt["registry"]["sha256"])
    if document!=expected:
        raise ValueError("Packaged SDK repair receipt changed its runtime/build authority separation")
    return expected


def relocated_loader_identity(document,loader):
    """Raw proof names original path; identical relocated DSO retains authority."""
    document=read_relocated_document(document)
    receipt=document["_packaged_relocation"]
    original=json.loads(_pin(receipt["original_manifest"]).read_text())
    from .native_portable_release_policy import compiler_admitted
    return (loader.get("candidate")==original["pass"]["path"]
        and loader.get("candidate_sha256")==original["pass"]["sha256"]
        and (document["pass"]["sha256"]==original["pass"]["sha256"]
             or (receipt.get("portable_derivation") is not None
                 and (os.environ.get("TT_FINETUNE_PORTABLE_COMPILER_PROBE")=="1"
                      or compiler_admitted(receipt["package_root"])))))


def relocation_closure(document):
    return dict(read_relocated_document(document)["_packaged_relocation"]["runtime_closure"])


def original_build_provenance(document):
    document=read_relocated_document(document)
    return json.loads(_pin(document['_packaged_relocation']['original_manifest']).read_text())


def materialize_packaged_repair(name,*,allow_candidate=False,package_root=None,sdk_root=None,cache_root=None):
    if (allow_candidate is not True or os.environ.get("TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE")!="1"):
        raise ValueError("Packaged repair remains an explicit unqualified integration candidate")
    package=Path(package_root or Path(__file__).resolve().parents[1]).resolve(strict=True)
    if sdk_root is None:
        from .._runtime_bootstrap import bundled_site_packages
        sdk_root=bundled_site_packages()/"pjrt_plugin_tt"
    sdk=Path(sdk_root).resolve(strict=True)
    document=_resolved(name,package=package,sdk=sdk)
    return _publish_relocation(document,cache_root=cache_root)


def _publish_relocation(document,*,cache_root=None):
    """Owned atomic publication; callers must validate candidate/qualified authority."""
    raw=_json(document);key=hashlib.sha256(raw).hexdigest()
    cache=Path(cache_root or Path(os.environ.get("XDG_CACHE_HOME",Path.home()/".cache"))/"tt-finetune/sdk-repairs").expanduser().absolute()
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    info=cache.lstat()
    if not stat.S_ISDIR(info.st_mode)or info.st_uid!=os.getuid()or info.st_mode&0o022:
        raise ValueError("Repair relocation cache must be private owned directory")
    cache=cache.resolve(strict=True)
    fd=os.open(cache/(key+".lock"),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"a+b")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        final=cache/(key+".json")
        if final.exists()or final.is_symlink():
            if final.is_symlink()or final.read_bytes()!=raw:
                raise ValueError("Immutable packaged repair relocation changed")
        else:
            descriptor,pending=tempfile.mkstemp(prefix=".repair-",dir=cache)
            try:
                with os.fdopen(descriptor,"wb")as stream:
                    stream.write(raw);stream.flush();os.fsync(stream.fileno())
                os.replace(pending,final)
                descriptor=os.open(cache,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(descriptor)
                finally:os.close(descriptor)
            finally:
                if os.path.exists(pending):os.unlink(pending)
    return dict(path=str(final),sha256=key)
