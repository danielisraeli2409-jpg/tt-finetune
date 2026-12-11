"""Explicit, path-bound ELF derivation for private portable qualification.

Historical receipts remain historical. Only a reviewed live path and exact
before/after identity may be used. This does not confer public acceptance.
"""
import hashlib
import json
import os
from pathlib import Path

DERIVATION = "_resources/portable-elf-derivation.json"
DERIVATION_SHA256 = "dfe4b71d12b4b7e44f2792a83e9e87fead6ab7eaa8896eaac2a9f36078183a89"
FLAG = "TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE"

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def package_root():
    return Path(__file__).resolve().parents[1]

def document(package=None):
    root = Path(package or package_root()).resolve(strict=True)
    path = root / DERIVATION
    if path.is_symlink() or sha(path) != DERIVATION_SHA256:
        raise ValueError("Portable ELF derivation differs from its source pin")
    result = json.loads(path.read_bytes())
    if (result["schema"] != "TTF_EXPLICIT_PORTABLE_ELF_DERIVATION_V1"
            or result["automatic_activation"] is not False
            or result["numerical_or_physical_acceptance"] is not False):
        raise ValueError("Portable ELF derivation is not an explicit candidate")
    transition = result["sfpi_substitution"]
    prior = root / "_resources/portable-elf-derivation-predecessor.json"
    receipt = root / transition["receipt_path"]
    if (sha(prior) != transition["predecessor_derivation_sha256"]
            or json.loads(prior.read_bytes())["derived_bundle_id"] != transition["predecessor_bundle_id"]
            or sha(receipt) != transition["receipt_sha256"]
            or json.loads(receipt.read_bytes())["target_text_exact_for_two_probes"] is not True):
        raise ValueError("SFPI substitution evidence changed")
    if os.environ.get(FLAG) != "1":
        from .native_portable_release_policy import release_admitted
        release_admitted(root)
    return result

def identity(package=None):
    d = document(package)
    return {"sha256": DERIVATION_SHA256,
            "original_bundle_id": d["original_bundle_id"],
            "derived_bundle_id": d["derived_bundle_id"],
            "numerical_or_physical_acceptance": False}

def verify_sdk_root(sdk_root, package=None):
    from tt_finetune_runtime import qualified_runtime
    d = document(package)
    sdk = qualified_runtime()
    if (sdk["bundle_id"] != d["derived_bundle_id"]
            or Path(sdk_root).resolve(strict=True) != Path(sdk["sdk_root"]).resolve(strict=True)):
        raise ValueError("Portable ELF derivation is bound to a different SDK bundle")
    return Path(sdk["sdk_root"]).resolve(strict=True)

def _live(base, relative, key, before, *, package=None, original_bytes=None):
    base = Path(base).resolve(strict=True)
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Portable ELF reference escapes its root")
    path = (base / relative).resolve(strict=True)
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("Portable ELF reference escapes or is missing")
    row = document(package)["rows"].get(key)
    if row is not None and row["before"] != before:
        raise ValueError("Portable ELF predecessor identity differs: " + key)
    after = before if row is None else row["after"]
    size = original_bytes if row is None else row.get("bytes")
    if sha(path) != after or (size is not None and path.stat().st_size != size):
        raise ValueError("Portable live ELF/source identity differs: " + key)
    return {"path": str(path), "sha256": after}

def sdk_pin(sdk_root, relative, before, *, package=None, original_bytes=None, checked_root=False):
    sdk = Path(sdk_root).resolve(strict=True) if checked_root else verify_sdk_root(sdk_root, package)
    return _live(sdk, relative, "sdk/site-packages/pjrt_plugin_tt/" + str(relative),
                 before, package=package, original_bytes=original_bytes)

def engine_pin(package, relative, before):
    package = Path(package).resolve(strict=True)
    return _live(package.parent, relative, "engine/" + str(relative), before, package=package)

def derived_hash(package, path, before):
    """Metadata expectation only; actual live path is checked by the consumers."""
    row = document(package)["rows"].get(path)
    if row is None:
        return before
    if row["before"] != before:
        raise ValueError("Wrong historical ELF identity: " + path)
    return row["after"]
