"""Explicit experimental source-compiler ownership authority.

Preparation only. This capability never constitutes numerical/physical/public
acceptance, and no default source binding discovers or enables it implicitly.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
import ctypes
import hashlib
import json
import os
import re

_SCHEMA = "EXPERIMENTAL_SOURCE_COMPILER_PRIVATE_STATISTICS_V4"
_REQUIRED_SOURCE_IMPORTS = frozenset((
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
))
_SEAL = object()
_SELECTION = ContextVar("source_preparation_compiler_statistics_ownership", default=None)
_PRESERVE_OWNED_BF16 = ContextVar("source_compiler_preserve_owned_bf16",default=False)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _loaded(path):
    wanted = Path(path).resolve()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and parts[5].startswith("/"):
            if Path(parts[5].removesuffix(" (deleted)")).resolve() == wanted:
                return True
    return False


def _global_exported(symbol):
    # Ordinary process-global symbol lookup only; no symbol/relocation editing.
    try:
        getattr(ctypes.CDLL(None), symbol)
    except AttributeError:
        return False
    return True


def _capability_version(path):
    # Scalar C ABI only; never pass an MLIR context/object across libraries.
    library = ctypes.CDLL(str(path), mode=os.RTLD_NOW | os.RTLD_NOLOAD | os.RTLD_LOCAL)
    function = library.tt_finetune_bn_statistics_cow_capability_version
    function.argtypes, function.restype = [], ctypes.c_int
    return function()


def read_compiler_statistics_ownership_manifest(path, *, expected_sha256):
    path = Path(path).resolve()
    if not isinstance(expected_sha256, str) or not re.fullmatch("[0-9a-f]{64}", expected_sha256):
        raise ValueError("Compiler ownership manifest requires its exact expected SHA256")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Compiler ownership manifest SHA256 differs")
    document = json.loads(raw)
    packaged='_packaged_relocation'in document
    if packaged:
        from .native_packaged_repairs import read_relocated_document
        document=read_relocated_document(document)
        if document['_packaged_relocation']['kind']!='compiler_statistics_local':
            raise ValueError('Packaged compiler ownership has the wrong artifact kind')
    if (document.get("schema") != _SCHEMA or
            document.get("scope") != "HOST_CONVERSION_AND_CSE_ONLY" or
            document.get("source_frontend") != "raw_torch_xla_highlevel" or
            document.get("numerical_accepted") is not False or
            document.get("physical_accepted") is not False or
            document.get("loader_mode") != "TORCH_XLA_THEN_LOCAL_COMPILER_GROUP_THEN_TTL_THEN_PJRT_V1"):
        raise ValueError("Compiler ownership document is not the explicit experimental source scope")
    originals = (document["compiler"], document["pass"],
                 document["host_proof"], document["loader_proof"])
    for item in originals:
        artifact = Path(item["path"])
        if not artifact.is_absolute() or _digest(artifact) != item["sha256"]:
            raise ValueError("Compiler ownership artifact identity differs")
    # Live compiler and repair bytes were verified above, and portable
    # relocation was reconstructed from the pinned predecessor registry and
    # explicit path-bound derivation. Old proof hashes describe only the old
    # compiler/pass. They are not new numerical or physical acceptance.
    proof_identity = document
    if packaged and document['_packaged_relocation'].get('portable_derivation') is not None:
        if os.environ.get('TT_FINETUNE_PORTABLE_COMPILER_PROBE') != '1':
            from .native_portable_release_policy import compiler_admitted
            compiler_admitted(document['_packaged_relocation']['package_root'])
        from .native_packaged_repairs import original_build_provenance
        proof_identity = original_build_provenance(document)
        for key in ('host_proof','loader_proof'):
            if proof_identity[key]['sha256'] != document[key]['sha256']:
                raise ValueError('Historical compiler proof bytes changed')
    proof = json.loads(Path(document["host_proof"]["path"]).read_text())
    if (proof.get("schema") != "ACTUAL_SOURCE_COMPILER_STATISTICS_COW_HOST_V2" or
            proof.get("actual_converter") is not True or
            proof.get("actual_effect_interface") is not True or
            proof.get("unmarked_original_effects_preserved") is not True or
            proof.get("post_CSE_private_statistics_preserved") is not True or
            proof.get("normal_verifiers_enabled") is not True or
            proof.get("pass_sha256") != proof_identity["pass"]["sha256"] or
            proof.get("compiler_sha256") != proof_identity["compiler"]["sha256"]):
        raise ValueError("Compiler ownership HOST proof does not bind the actual candidate")
    loader = json.loads(Path(document["loader_proof"]["path"]).read_text())
    if packaged:
        from .native_packaged_repairs import relocated_loader_identity
        loader_identity=relocated_loader_identity(document,loader)
    else:loader_identity=Path(loader["candidate"]).resolve()==Path(document["pass"]["path"]).resolve()
    if (loader.get("status") != "HOST_LOCAL_COMPILER_GROUP_SOURCE_IMPORTS_AND_REAL_CSE_PASS" or
            loader.get("ttl_context_verified_after_local_compiler") is not True or
            loader.get("candidate_and_compiler_NOT_globally_visible") is not True or
            not (type(loader.get("effect_queries_before")) is int and
                 type(loader.get("effect_queries_first_actual_CSE")) is int and
                 type(loader.get("effect_queries_second_actual_CSE")) is int and
                 0 <= loader["effect_queries_before"] < loader["effect_queries_first_actual_CSE"] <
                 loader["effect_queries_second_actual_CSE"]) or
            loader.get("no_MLIR_context_or_pointer_crossing") is not True or
            not _REQUIRED_SOURCE_IMPORTS.issubset(set(loader.get("source_imports", ()))) or
            loader.get("candidate_sha256") != proof_identity["pass"]["sha256"] or
            not loader_identity or
            loader.get("XLA_runtime_initialized") is not False or
            loader.get("device_opened") is not False or
            loader.get("numerical_or_physical_acceptance") is not False):
        raise ValueError("Compiler ownership late-loader proof does not bind the candidate")
    return document


@dataclass(frozen=True, init=False)
class ExperimentalCompilerStatisticsOwnership:
    """Hash-bound COW compiler candidate, explicitly selected during preparation."""
    document_sha256: str
    pass_path: Path
    pass_sha256: str
    compiler_path: Path
    compiler_sha256: str
    host_proof_sha256: str
    loader_proof_sha256: str
    loader_mode: str
    _identities: tuple
    _seal: object

    @classmethod
    def from_manifest(cls, path, *, expected_sha256):
        document = read_compiler_statistics_ownership_manifest(path, expected_sha256=expected_sha256)
        value = object.__new__(cls)
        fields = dict(document_sha256=expected_sha256,
            pass_path=Path(document["pass"]["path"]).resolve(),
            pass_sha256=document["pass"]["sha256"],
            compiler_path=Path(document["compiler"]["path"]).resolve(),
            compiler_sha256=document["compiler"]["sha256"],
            host_proof_sha256=document["host_proof"]["sha256"],
            loader_proof_sha256=document["loader_proof"]["sha256"],
            loader_mode=document["loader_mode"],
            _identities=tuple(_identity(item["path"]) for item in (document["pass"], document["compiler"])), _seal=_SEAL)
        for key, item in fields.items():
            object.__setattr__(value, key, item)
        value.require_loaded()
        return value

    def require_loaded(self):
        if self._seal is not _SEAL:
            raise ValueError("Compiler ownership capability was not validated")
        if os.environ.get("TT_FINETUNE_EXPERIMENTAL_BN_STATISTICS_COW") != "1":
            raise ValueError("Compiler private-statistics candidate was not explicitly enabled")
        preloads = {Path(item).resolve() for item in
                    re.split(r"[:\s]+", os.environ.get("LD_PRELOAD", "")) if item}
        if self.pass_path in preloads:
            raise ValueError("Compiler private-statistics candidate must use its verified late loader")
        if os.environ.get("TT_FINETUNE_COMPILER_STATISTICS_LOADER") != self.loader_mode:
            raise ValueError("Compiler private-statistics late-loader contract was not selected")
        for path, identity in zip((self.pass_path, self.compiler_path), self._identities, strict=True):
            if _identity(path) != identity or not _loaded(path):
                raise ValueError("Compiler ownership artifact changed or is not loaded")
        if any(_global_exported(symbol) for symbol in (
                "tt_finetune_bn_statistics_cow_capability_version",
                "_ZN4mlir2tt27createConvertTTIRToTTNNPassEv")):
            raise ValueError("Compiler ownership local dependency group was promoted globally")
        if _capability_version(self.pass_path) != 2:
            raise ValueError("Compiler ownership artifact lacks the required typed capability")
        return self

    def provenance(self):
        return dict(schema=_SCHEMA, document_sha256=self.document_sha256,
            pass_sha256=self.pass_sha256, compiler_sha256=self.compiler_sha256,
            host_proof_sha256=self.host_proof_sha256,
            loader_proof_sha256=self.loader_proof_sha256, loader_mode=self.loader_mode,
            source_callable_unchanged=True,
            source_dtype_or_arithmetic_changed=False, scope="HOST_CONVERSION_AND_CSE_ONLY",
            numerical_accepted=False, physical_accepted=False,
            public_or_lifecycle_accepted=False)



def selected_source_compiler_statistics_ownership():
    """Explicit preparation scope only; no default discovery or backend switch."""
    return _SELECTION.get()


def source_scope_preserves_owned_bf16():
    return _PRESERVE_OWNED_BF16.get()


@contextmanager
def source_compiler_statistics_scope(capability,*,preserve_owned_bf16=False):
    if type(capability) is not ExperimentalCompilerStatisticsOwnership:
        raise ValueError("Source compiler scope requires its validated typed capability")
    capability.require_loaded()
    token = _SELECTION.set(capability)
    ownership_token = _PRESERVE_OWNED_BF16.set(preserve_owned_bf16)
    try:
        yield capability
    finally:
        _PRESERVE_OWNED_BF16.reset(ownership_token)
        _SELECTION.reset(token)
