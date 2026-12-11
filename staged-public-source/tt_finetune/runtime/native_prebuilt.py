"""Verify wheel-built HOST tools before passing them to existing Native workers."""

import json
import os
import platform
from pathlib import Path

from .native_input_tape import digest
from .native_runtime_build_recipe import verify_build_recipe

SCHEMA = "tt-finetune-native-prebuilt-host-v1"
FILES = (
    "unified_native.so",
    "metadata.so",
    "source-creator-ports",
    "decoder_retained_ports",
    "literal_numeric_attributes",
)


def asset_directory():
    return Path(__file__).resolve().parents[1] / "_resources/native_prebuilt"


def package_manifest(source, proof, *, directory=None):
    root = asset_directory() if directory is None else directory
    receipt = root / "manifest.json"
    if not root.exists():
        return None
    if root.is_symlink() or receipt.is_symlink():
        raise ValueError("Packaged Native HOST assets cannot redirect their authority")
    document = json.loads(receipt.read_text())
    from tt_finetune_runtime import qualified_runtime

    sdk = qualified_runtime()
    libc = os.confstr("CS_GNU_LIBC_VERSION")
    required = document["minimum_glibc"]
    if (document["schema"] != SCHEMA or document["architecture"] != platform.machine()
            or platform.system() != "Linux" or not libc or not libc.startswith("glibc ")
            or tuple(map(int, libc.split()[1].split("."))) < tuple(map(int, required.split(".")))
            or document["source"] != proof or document["sdk_bundle_id"] != sdk["bundle_id"]
            or source.runtime_root.resolve() != Path(sdk["sdk_root"]).resolve()
            or set(document["files"]) != set(FILES)):
        raise ValueError("Packaged Native HOST assets do not match this source, SDK or host ABI")
    from .native_portable_elf_derivation import identity, sha
    derivation = identity()
    original = root / "manifest.before-portable.json"
    if (document.get("portable_derivation") != derivation
            or proof.get("portable_derivation") != derivation
            or original.is_symlink() or sha(original) != document["historical_prebuilt_manifest_sha256"]):
        raise ValueError("Portable prebuilt receipt lost its historical construction provenance")
    historical = json.loads(original.read_text())
    if (historical["runtime_recipe"] != document["runtime_recipe"]
            or historical["runtime_build"] != {k:v for k,v in document["runtime_build"].items() if k != "portable_derivation"}
            or historical["source"]["manifest_sha256"] != proof["manifest_sha256"]):
        raise ValueError("Portable prebuilt ELF is not a new compilation receipt")
    from .native_portable_elf_derivation import engine_pin
    package = root.parents[1]
    for name in FILES:
        live = engine_pin(package, "tt_finetune/_resources/native_prebuilt/" + name,
                          historical["files"][name]["sha256"])
        if (document["files"][name]["sha256"] != live["sha256"]
                or document["files"][name]["bytes"] != Path(live["path"]).stat().st_size):
            raise ValueError("Portable prebuilt asset differs from the sealed derivation: " + name)
    spec = document["runtime_build"]
    if (spec["source_manifest_sha256"] != proof["manifest_sha256"]
            or spec.get("packaged_host_build") is not True):
        raise ValueError("Packaged Native HOST runtime source contract differs")
    verify_build_recipe(document["runtime_recipe"], source=source, compiler=spec["compiler"],
        source_manifest=proof["manifest_sha256"], expected_sha256=spec["reviewed_build_recipe_sha256"],
        portable=True)
    return document, {"path": str(receipt), "sha256": digest(receipt)}


def pinned_asset(document, name, *, directory=None):
    root = asset_directory() if directory is None else directory
    path = root / name
    identity = document["files"][name]
    if (path.is_symlink() or path.stat().st_size != identity["bytes"]
            or digest(path) != identity["sha256"]
            or (not path.suffix and not os.access(path, os.X_OK))):
        raise ValueError(f"Packaged Native HOST artifact differs: {name}")
    return dict(identity, path=str(path))


def load_packaged_components(source, proof):
    package = package_manifest(source, proof)
    if package is None:
        return None
    document, receipt = package
    from .native_compiler_tools import compiler_resources
    from .native_creator_tools import creator_source_inputs, _retention_source_inputs

    metadata = compiler_resources()
    provenance = metadata / "PROVENANCE.json"
    compiler_identity = document["metadata_sources"]
    if (compiler_identity["provenance_sha256"] != digest(provenance)
            or compiler_identity["source_sha256"] != digest(metadata / "program_metadata.cpp")):
        raise ValueError("Packaged Native metadata helper source differs")
    creators = {
        "source-creator-ports": creator_source_inputs(runtime_source=source),
        **{name: _retention_source_inputs(name)
           for name in ("decoder_retained_ports", "literal_numeric_attributes")},
    }
    if document["creator_sources"] != {name: contract for name, (contract, _, _) in creators.items()}:
        raise ValueError("Packaged Native creator/linker sources differ")
    runtime = pinned_asset(document, "unified_native.so")
    helpers = {}
    for name in ("metadata.so", *creators):
        asset = pinned_asset(document, name)
        # Compiler and linker receipts use the same reference as a local build.
        # pinned_asset has already checked the wheel manifest's byte length.
        helpers[name] = {"path": asset["path"], "sha256": asset["sha256"]}
    tools = dict(helpers=dict(metadata=helpers["metadata.so"],
                              source_creators=helpers["source-creator-ports"]),
                 source_creators_build_receipt=receipt,
                 retention_tools={name: (helpers[name], receipt)
                                  for name in creators if name != "source-creator-ports"})
    return tools, document["runtime_build"], runtime, receipt
