"""Relocate the archived, signed-word-qualified AdamW counter component.

Relocation changes paths only. The original receipts remain byte-for-byte in
the package, and the compiler must still match the actual captured program.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from .native_compiler_tools import compiler_resources
from .native_input_tape import digest


_SCHEMA = "tt-native-qualified-counter-component-resource-v1"
_COMPLETION_ANCHOR_MANIFEST_SHA256 = "5d8251598b9ebb507485f4dff1b35bf27925fa4a01c1e4768db8f74c6bee9adf"


class MissingQualifiedCounter(ValueError):
    def __init__(self, count):
        super().__init__('Captured scalar module needs its own qualified counter component')
        self.matches=count


def _verified_resources(root, *, manifest_sha256=None):
    manifest_path = root / "manifest.json"
    if manifest_sha256 is not None and digest(manifest_path) != manifest_sha256:
        raise ValueError("Native completion anchor manifest changed")
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] != _SCHEMA:
        raise ValueError("Native counter resource schema changed")
    for name, item in manifest["files"].items():
        path = root / name
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError("Native counter resource changed: " + name)
    return manifest["files"]


def prepare_completion_anchor(directory):
    """Bind only the packaged counter layout used by an in-body optimizer."""
    root = compiler_resources() / "counter"
    files = _verified_resources(root, manifest_sha256=_COMPLETION_ANCHOR_MANIFEST_SHA256)
    original = json.loads((root / "definition.json").read_text())
    reusable = original["reusable_variant"]
    artifacts = {name: dict(path=str(root / name), sha256=item["sha256"])
                 for name, item in files.items()}
    variant = {"program": reusable["program"]}
    for field, resource in (("binary", "module.ttnn"), ("metadata", "metadata.json")):
        item = reusable[field]
        expected = files[resource]
        if item["path"] != expected["original_path"] or item["sha256"] != expected["sha256"]:
            raise ValueError("Native completion anchor differs from its archived layout")
        variant[field] = dict(item, **artifacts[resource])
    definition = {key: original[key] for key in (
        "HOST_counter_vector", "reusable_counter_slot", "original_toLayout_retain_option")}
    definition["reusable_variant"] = variant

    directory = Path(directory)
    directory.mkdir(exist_ok=False, parents=True)
    rebound = directory / "definition.json"
    rebound.write_text(json.dumps(definition, indent=2) + "\n")
    component = dict(
        schema="tt-native-private-completion-anchor-layout-v1",
        module=dict(path=str(rebound), sha256=digest(rebound)),
        archived_manifest=dict(path=str(root / "manifest.json"), sha256=_COMPLETION_ANCHOR_MANIFEST_SHA256),
        archived_artifacts=artifacts,
    )
    path = directory / "component.json"
    path.write_text(json.dumps(component, indent=2) + "\n")
    return path


def prepare_counter(directory, *, captured_images=None, captured_metadata=None, qualified_resource=None):
    root = compiler_resources() / "counter"
    if captured_images is not None:
        candidates = []
        for candidate in (root, *sorted(root.iterdir())):
            if not (candidate / "manifest.json").is_file():
                continue
            description = json.loads((candidate / "manifest.json").read_text())
            if description["files"]["module.ttnn"]["sha256"] in captured_images:
                candidates.append(candidate)
        if len(candidates) == 1:
            root = candidates[0]
        elif len(candidates) == 0 and qualified_resource is not None:
            from .native_counter_qualification import validate_resource
            identity,key=qualified_resource
            validate_resource(identity,expected_key=key,captured_images=captured_images)
            root=Path(identity['path']).parent
        else:
            raise MissingQualifiedCounter(len(candidates))
    files = _verified_resources(root)
    relocations = {item["original_path"]: str(root / name) for name, item in files.items()}
    definition = json.loads((root / "definition.json").read_text())
    if captured_metadata is not None:
        image = files["module.ttnn"]["sha256"]
        current = captured_metadata[image]
        if digest(current["path"]) != current["sha256"]:
            raise ValueError("Current counter metadata changed")
        # The numerical Binary is already required to be byte-identical to
        # the archived executed component. Re-extracting its metadata avoids
        # treating historical report annotations as numerical operations.
        definition["archived_metadata_report"] = definition["reusable_variant"]["metadata"]
        definition["reusable_variant"]["metadata"] = current

    def relocate(value):
        if isinstance(value, list):
            return [relocate(x) for x in value]
        if isinstance(value, dict):
            return {k: relocate(v) for k, v in value.items()}
        return relocations.get(value, value) if isinstance(value, str) else value

    directory = Path(directory)
    directory.mkdir(exist_ok=False, parents=True)
    rebound = directory / "definition.json"
    rebound.write_text(json.dumps(relocate(definition), indent=2) + "\n")
    component = deepcopy(json.loads((root / "component.json").read_text()))
    component = relocate(component)
    component["module"] = dict(path=str(rebound), sha256=digest(rebound))
    component["resource_relocation"] = dict(
        manifest=dict(path=str(root / "manifest.json"), sha256=digest(root / "manifest.json")),
        paths_only=True, new_model_numerical_qualification=False)
    path = directory / "component.json"
    path.write_text(json.dumps(component, indent=2) + "\n")
    return path
