"""Assemble and validate the documentation delivered beside the wheels."""

import json
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit

from runtime_resolver import sha256


BUNDLE_FILES = ("README.md", "BUILD.md", "CHANGELOG.md", "LIMITATIONS.md", "examples/train.py")
ASSEMBLY_PATHS = {
    "wheelhouse", "dependencies", "WHEEL_BUILD.json", "WHEEL_SHA256SUMS",
    "DEPENDENCY_WHEELS.json", "dependencies.lock", "SDK_DEPENDENCIES.json",
    "ACCEPTANCE.md", "RELEASE.json", "isolation/install_release.py",
    "build-inputs/source.bundle", "build-inputs/sdk-wheels", "build-inputs/native-host-prebuilt",
}
LINK = re.compile(r"\[[^\]\n]+\]\(([^\s)]+)\)")
EXAMPLE = re.compile(r"\bexamples/[-\w./]+\.(?:py|ya?ml|jsonl?)\b")
INSTALL_VERSION = re.compile(r"\btt-finetune(?:\[[^\]\n]*\])?==([\w.+!-]+)")
RELEASE_PATH = re.compile(r"""\bTT_FINETUNE_RELEASE_DIR=['"]?/path/to/([^/"'\s]+)""")


def release_directory(version):
    beta = re.fullmatch(r"(\d+(?:\.\d+)+)b(\d+)", version)
    return f"{beta[1]}-beta.{beta[2]}" if beta else version


def validate_documentation(bundle, installation, version, *, pending=()):
    root = bundle.resolve()
    pending_targets = {root / item for item in pending}
    for relative in (*BUNDLE_FILES, "HOST_ABI.json"):
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Release bundle lacks {relative}")
    for path in sorted(root.glob("*.md")):
        for reference in LINK.findall(path.read_text()):
            link = urlsplit(reference)
            if link.scheme or not link.path:
                continue
            target = (path.parent / unquote(link.path)).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"{path.name} links outside the release bundle: {reference}")
            if not target.exists() and target not in pending_targets:
                raise ValueError(f"{path.name} links to missing release path: {reference}")
    for origin, guide in (("README.md", (root / "README.md").read_text()), ("installed INSTALL.md", installation)):
        for documented in RELEASE_PATH.findall(guide):
            if documented != release_directory(version):
                raise ValueError(f"{origin} names stale release directory: {documented}")
        for documented in INSTALL_VERSION.findall(guide):
            if documented != version:
                raise ValueError(f"{origin} installs stale distribution version: {documented}")
        for relative in EXAMPLE.findall(guide):
            target = (root / relative).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"{origin} names missing example: {relative}")


def stage_documentation(source, templates, abi, bundle, version, sdk_bundle_id):
    host_abi = json.loads(abi.read_bytes())
    if (
        host_abi.get("schema") != "tt-finetune-host-elf-symbol-floors-v1"
        or host_abi.get("sdk_bundle_id") != sdk_bundle_id
        or host_abi.get("python_abi") != "cp312"
        or not {"GLIBC", "GLIBCXX", "CXXABI"}.issubset(host_abi.get("version_needs", {}))
    ):
        raise ValueError("The supplied HOST ABI audit does not match the release")
    bundle.mkdir()
    for relative in BUNDLE_FILES:
        template = templates / relative
        target = bundle / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if template.suffix == ".md":
            text = template.read_text()
            text = text.replace("@DISTRIBUTION_VERSION@", version)
            text = text.replace("@RELEASE_DIRECTORY@", release_directory(version))
            target.write_text(text)
        else:
            shutil.copyfile(template, target)
    shutil.copyfile(abi, bundle / "HOST_ABI.json")
    installation = source / "tt_finetune/docs/INSTALL.md"
    validate_documentation(bundle, installation.read_text(), version, pending=ASSEMBLY_PATHS)
    return {
        "release_directory": release_directory(version),
        "packaged_installation_guide_sha256": sha256(installation),
        "files": {
            path.relative_to(bundle).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in sorted(bundle.rglob("*")) if path.is_file()
        },
    }
