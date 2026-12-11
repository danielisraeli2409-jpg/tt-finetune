"""Bind the unchanged original optimizer resources to a qualified installation."""

from hashlib import file_digest
from hashlib import sha256
import fcntl
from pathlib import Path
import json
import shutil
from tempfile import mkdtemp


SCHEMA = "EXACT_ORIGINAL_OPTIMIZER_PACKAGE_RESOURCES_V1"
BUNDLE = Path(__file__).resolve().parent / "resources" / "original-optimization"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _owned(root, relative):
    path = root / relative
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("Original optimizer resource escaped its authority")
    return path


def _verify(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"Original optimizer artifact changed: {path.name}")


def _write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")


def materialize(bundle, directory, *, sdk_runtime):
    """Preserve original program bytes and resolve only proved artifact paths."""
    bundle = Path(bundle).resolve(strict=True)
    target = Path(directory).absolute()
    if target.resolve() != target or target.is_relative_to(bundle):
        raise ValueError("Original optimizer resource binding needs a private preparation root")
    manifest_path = bundle / "ARTIFACTS.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unrecognized original optimizer resource manifest")
    original_library = Path(sdk_runtime).resolve(strict=True)
    from tt_finetune.runtime.native_portable_elf_derivation import sdk_pin, engine_pin, identity
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    package = Path(__file__).resolve().parents[1] / "tt_finetune"
    sdk = NativeRuntimeSource.packaged().runtime_root
    live_sdk = sdk_pin(sdk, "lib64/libTTMLIRRuntime.so", manifest["sdk_runtime_sha256"])
    if original_library != Path(live_sdk["path"]):
        raise ValueError("Portable optimizer SDK differs from sealed bundle")
    derivation = identity(package)
    live_assets = {}
    target.mkdir()
    for name, expected in manifest["assets"].items():
        source = _owned(bundle / "originals", name)
        destination = _owned(target, name)
        if name.endswith("/public_program_metadata_001.so"):
            rel = str(source.relative_to(package.parent))
            actual = engine_pin(package, rel, expected)["sha256"]
        else:
            _verify(source, expected)
            actual = expected
        live_assets[name] = actual
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        destination.chmod(source.stat().st_mode & 0o755)
        _verify(destination, actual)
    for relative, receipt in manifest["receipts"].items():
        original = _owned(bundle / "receipts", relative)
        _verify(original, receipt["sha256"])
        document = json.loads(original.read_bytes())
        for rule in receipt["relocations"]:
            value = document
            for key in rule["keys"]:
                value = value[key]
            if value["sha256"] != rule["sha256"] or value["path"] != rule["original_path"]:
                raise ValueError(f"Original optimizer receipt interface changed: {relative}")
            if rule.get("installed_sdk_runtime") is True:
                reference = original_library
                expected = manifest["sdk_runtime_sha256"]
            else:
                artifact = rule["asset"]
                reference = _owned(target, artifact)
                expected = manifest["assets"][artifact]
            if value["sha256"] != expected:
                raise ValueError(f"Original optimizer artifact has another byte identity: {relative}")
            value["path"] = str(reference)
            value["sha256"] = live_sdk["sha256"] if rule.get("installed_sdk_runtime") is True else live_assets[artifact]
        _write(_owned(target, relative), document)
    _write(target / "PACKAGE_BINDING.json", {
        "schema": manifest["schema"], "artifact_authority": str(manifest_path),
        "artifact_authority_sha256": digest(manifest_path),
        "qualified_sdk_path": str(original_library), "qualified_sdk_sha256": live_sdk["sha256"],
        "portable_derivation": derivation, "live_assets": live_assets,
        "assets": len(manifest["assets"]), "receipts": len(manifest["receipts"]),
    })
    return target


def bind_for_fit(cache, *, sdk_runtime):
    """Bind a wheel's verified assets once for a compatible cache and SDK path."""
    if not (BUNDLE / "ARTIFACTS.json").is_file():
        return None
    authority = digest(BUNDLE / "ARTIFACTS.json")
    sdk = Path(sdk_runtime).resolve(strict=True)
    key = sha256((authority + "\n" + str(sdk)).encode()).hexdigest()
    directory = Path(cache).resolve() / "original-optimizer" / key
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "LOCK").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        selection = directory / "SELECTION.json"
        if selection.is_file():
            reference = json.loads(selection.read_bytes())
            root, binding = checked_binding(reference)
            if not root.is_relative_to(directory) or binding["qualified_sdk_path"] != str(sdk):
                raise ValueError("Original optimizer cache selection crossed its SDK or cache scope")
            _verify(sdk, binding["qualified_sdk_sha256"])
            return reference
        workspace = Path(mkdtemp(prefix="assets-", dir=directory))
        root = materialize(BUNDLE, workspace / "originals", sdk_runtime=sdk)
        path = root / "PACKAGE_BINDING.json"
        reference = {"path": str(path), "sha256": digest(path)}
        _write(workspace / "SELECTION.json", reference)
        (workspace / "SELECTION.json").replace(selection)
        return reference


def checked_binding(reference):
    path = Path(reference["path"]).resolve(strict=True)
    if path.name != "PACKAGE_BINDING.json":
        raise ValueError("Invalid original optimizer package binding path")
    _verify(path, reference["sha256"])
    binding = json.loads(path.read_bytes())
    authority = (BUNDLE / "ARTIFACTS.json").resolve(strict=True)
    if binding["artifact_authority"] != str(authority):
        raise ValueError("Original optimizer binding belongs to another installed artifact authority")
    _verify(authority, binding["artifact_authority_sha256"])
    manifest = json.loads(authority.read_bytes())
    from tt_finetune.runtime.native_portable_elf_derivation import sdk_pin, derived_hash, identity
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    package = Path(__file__).resolve().parents[1] / "tt_finetune"
    sdk = NativeRuntimeSource.packaged().runtime_root
    actual = sdk_pin(sdk, "lib64/libTTMLIRRuntime.so", manifest["sdk_runtime_sha256"])
    assets = {name: derived_hash(package, "engine/" + str((BUNDLE/"originals"/name).relative_to(package.parent)), h)
              for name,h in manifest["assets"].items()}
    if (binding["schema"] != SCHEMA or manifest["schema"] != SCHEMA
            or binding["qualified_sdk_sha256"] != actual["sha256"]
            or binding["qualified_sdk_path"] != actual["path"]
            or binding.get("portable_derivation") != identity(package)
            or binding.get("live_assets") != assets):
        raise ValueError("Invalid portable optimizer package binding contract")
    _verify(path.parent / "MODULES.json", assets["MODULES.json"])
    return path.parent, binding
