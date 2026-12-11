"""Explicit cold-Source compiler ownership candidate; never a Native backend.

Default calls read no artifacts or runtime. The parent pins the exact LOCAL
loader proof; the child preserves capture preloads and original numerical gates.
"""
from dataclasses import dataclass
from pathlib import Path
import ctypes
import importlib
import json
import os

_MODE = "TORCH_XLA_THEN_LOCAL_COMPILER_GROUP_THEN_TTL_THEN_PJRT_V1"
_REQUEST = "EXPLICIT_LOCAL_SOURCE_COMPILER_STATISTICS_REQUEST_V1"
_MANIFEST = "TT_FINETUNE_COMPILER_STATISTICS_MANIFEST"
_MANIFEST_SHA = "TT_FINETUNE_COMPILER_STATISTICS_MANIFEST_SHA256"
_CACHE = {}
_SOURCE_IMPORTS = (
    "ttl", "ttl.ir", "ttl.passmanager", "ttl.passes", "tt_torch.tt_lang",
    "tt_finetune.runtime.dense_typed_state",
    "tt_finetune.runtime.source_typed_gradient_clip",
    "tt_finetune.runtime.scheduled_packed_adamw",
    "tt_finetune.runtime.segmented_resident_engine",
    "tt_finetune.runtime.dense_projection",
    "tt_finetune.kernels.tt_lang_adamw",
    "tt_finetune.kernels.tt_lang_owner_aligned_copy",
    "tt_finetune.kernels.tt_lang_program_composition",
    "tt_finetune.kernels.tt_lang_physical_state_merge",
    "tt_finetune.kernels.tt_lang_fp32_physical_state_merge",
)


def _file_identity(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _document(path, sha256):
    # Cache only cold metadata validation, never tensors/outputs/compilation.
    # A changed manifest or any artifact stat forces complete SHA validation.
    from .dense_compiler_statistics_ownership import read_compiler_statistics_ownership_manifest
    key = str(Path(path).resolve()), sha256
    previous = _CACHE.get(key)
    if previous is not None:
        encoded, identities = previous
        if all(_file_identity(p) == identity for p, identity in identities):
            return json.loads(encoded)
    document = read_compiler_statistics_ownership_manifest(path, expected_sha256=sha256)
    paths = [Path(path), *(Path(document[name]["path"]) for name in
                          ("compiler", "pass", "host_proof", "loader_proof"))]
    if '_packaged_relocation'in document:
        from .native_packaged_repairs import relocation_closure
        paths.extend(Path(p)for p in relocation_closure(document))
    _CACHE[key] = (json.dumps(document, sort_keys=True),
                   tuple((str(p), _file_identity(p)) for p in paths))
    return document


def _request(path, sha256):
    document = _document(path, sha256)
    return dict(schema=_REQUEST, loader_mode=_MODE,
        manifest=dict(path=str(Path(path).resolve()), sha256=sha256),
        compiler=document["compiler"], repair=document["pass"],
        host_proof=document["host_proof"], loader_proof=document["loader_proof"],
        numerical_accepted=False, physical_accepted=False,
        source_numerical_callable_unchanged=True)


def source_compiler_statistics_request_from_environment(environment=None):
    environment = os.environ if environment is None else environment
    enabled = environment.get("TT_FINETUNE_EXPERIMENTAL_BN_STATISTICS_COW") == "1"
    path, sha = environment.get(_MANIFEST), environment.get(_MANIFEST_SHA)
    if not enabled and path is None and sha is None:
        return None  # Preserve the exact ordinary request/cache contract.
    if not enabled or not path or not sha:
        raise ValueError("Experimental Source statistics require explicit flag, manifest and SHA256")
    return _request(path, sha)


def validate_source_compiler_statistics_request(request, *, runtime_libraries=None):
    if not isinstance(request, dict) or request.get("schema") != _REQUEST:
        raise ValueError("Source compiler statistics request has the wrong schema")
    expected = _request(request["manifest"]["path"], request["manifest"]["sha256"])
    if request != expected:
        raise ValueError("Source compiler statistics request differs from its pinned manifest")
    if runtime_libraries is not None:
        actual = runtime_libraries["libTTMLIRCompiler.so"]
        wanted = request["compiler"]
        if (Path(actual["path"]).resolve() != Path(wanted["path"]).resolve()
                or actual["sha256"] != wanted["sha256"]):
            raise ValueError("Source compiler statistics candidate requires its exact original Compiler")
    return request


def source_compiler_statistics_cache_identity(request):
    if request is None:
        return None
    validate_source_compiler_statistics_request(request)
    return dict(schema=_REQUEST, loader_mode=_MODE,
        **{name + "_sha256": request[name]["sha256"] for name in
           ("manifest", "compiler", "repair", "host_proof", "loader_proof")})


def source_compiler_statistics_files(request):
    validate_source_compiler_statistics_request(request)
    result={request[name]["path"]: request[name]["sha256"] for name in
            ("manifest", "compiler", "repair", "host_proof", "loader_proof")}
    document=_document(request['manifest']['path'],request['manifest']['sha256'])
    if '_packaged_relocation'in document:
        from .native_packaged_repairs import relocation_closure
        result.update(relocation_closure(document))
    return result


def configure_source_compiler_statistics_environment(environment, request):
    validate_source_compiler_statistics_request(request)
    before = environment.get("LD_PRELOAD")
    repair = Path(request["repair"]["path"]).resolve()
    tokens = before.replace(":", " ").split() if before else ()
    if any(Path(p).resolve() == repair for p in tokens):
        raise ValueError("Source compiler ownership repair must not be startup-preloaded")
    environment["XLA_REGISTER_INSTALLED_PLUGINS"] = "0"
    environment["TT_FINETUNE_EXPERIMENTAL_BN_STATISTICS_COW"] = "1"
    environment.pop("TT_FINETUNE_COMPILER_STATISTICS_LOADER", None)
    assert environment.get("LD_PRELOAD") == before


@dataclass
class SourceCompilerStatisticsActivation:
    capability: object
    library: object  # Keep the ordinary dlopen handle alive through preparation.
    request: dict
    initial_queries: int

    def completed(self):
        self.capability.require_loaded()
        counter = self.library.tt_finetune_bn_statistics_cow_private_effect_queries
        counter.argtypes, counter.restype = [], ctypes.c_ulong
        final = counter()
        if final < self.initial_queries:
            raise ValueError("Source compiler ownership effect counter went backwards")
        return dict(schema="SOURCE_LOCAL_COMPILER_STATISTICS_PREPARATION_V1",
            request=self.request, capability=self.capability.provenance(),
            private_effect_queries_before=self.initial_queries,
            private_effect_queries_after=final,
            affected_statistics_observed=final > self.initial_queries,
            source_callable_or_precision_changed=False,
            Native_or_independent_numerical_or_physical_acceptance=False)


def activate_source_compiler_statistics(request, *, runtime_libraries):
    """Cold source worker only; does not allocate tensors or open a device."""
    validate_source_compiler_statistics_request(request, runtime_libraries=runtime_libraries)
    if os.environ.get("XLA_REGISTER_INSTALLED_PLUGINS") != "0":
        raise ValueError("Source compiler repair must precede automatic PJRT discovery")
    from .._runtime_bootstrap import activate_bundled_runtime
    activate_bundled_runtime()
    import torch  # Original SDK dependency order, not numerical work.
    import torch_xla
    if torch_xla._XLAC._xla_runtime_is_initialized():
        raise ValueError("Source compiler repair was requested after XLA initialization")
    maps = Path("/proc/self/maps").read_text()
    # Include namespaced SONAMEs: the original spelling alone is no longer
    # sufficient to detect a compiler group already loaded globally.
    mapped = [Path(line.split(None, 5)[5].removesuffix(' (deleted)')).resolve()
              for line in maps.splitlines()
              if len(line.split(None, 5)) == 6 and line.split(None, 5)[5].startswith('/')]
    if (Path(request['compiler']['path']).resolve() in mapped
            or any(p.name.startswith(('libTTMLIRCompiler', 'libTTLangPythonCAPI')) for p in mapped)):
        raise ValueError("Source compiler LOCAL repair missed its verified loader boundary")
    library = ctypes.CDLL(request["repair"]["path"], mode=os.RTLD_NOW | os.RTLD_LOCAL)
    version = library.tt_finetune_bn_statistics_cow_capability_version
    version.argtypes, version.restype = [], ctypes.c_int
    if version() != 2:
        raise ValueError("Source compiler repair lacks the qualified effect capability")
    counter = library.tt_finetune_bn_statistics_cow_private_effect_queries
    counter.argtypes, counter.restype = [], ctypes.c_ulong
    initial_queries = counter()
    for name in _SOURCE_IMPORTS:
        importlib.import_module(name)
    from ttl import ir
    with ir.Context():
        if not ir.Module.parse("module {}").operation.verify():
            raise ValueError("TTL-owned context failed after LOCAL compiler loading")
    os.environ["TT_FINETUNE_COMPILER_STATISTICS_LOADER"] = _MODE
    from torch_xla.experimental import plugins
    plugins.use_dynamic_plugins()
    plugins.register_installed_plugins()
    from .dense_compiler_statistics_ownership import ExperimentalCompilerStatisticsOwnership
    capability = ExperimentalCompilerStatisticsOwnership.from_manifest(
        request["manifest"]["path"], expected_sha256=request["manifest"]["sha256"])
    return SourceCompilerStatisticsActivation(capability, library, request, initial_queries)
