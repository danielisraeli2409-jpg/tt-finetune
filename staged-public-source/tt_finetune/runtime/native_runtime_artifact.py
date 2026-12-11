"""Source identity and relocatable build inputs for the existing Native runtime.

This packages the experimental runtime; it does not select it for training or
confer hardware qualification on a rebuilt library. Rendering a build command
does not import a TT client, compile a device program, or open a device.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_inherited_native_lease(descriptors, paths) -> list[dict]:
    """Verify the launching controller's existing reset/card locks in Linux.

    These are inherited open-file descriptions, not newly acquired locks or a
    replacement ownership protocol. Never close, unlock, or upgrade them here.
    """
    if (len(descriptors) != 2 or len(paths) != 2
            or len(set(descriptors)) != 2
            or any(type(fd) is not int or fd < 0 for fd in descriptors)):
        raise ValueError("Native worker requires its two inherited lease descriptors")
    observations = []
    for fd, path, mode in zip(descriptors, paths, ("READ", "WRITE"), strict=True):
        actual = os.fstat(fd)
        expected = Path(path).stat()
        info = Path(f"/proc/self/fdinfo/{fd}").read_text()
        if ((actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino)
                or not any(line.split()[2:5] == ["FLOCK", "ADVISORY", mode]
                           for line in info.splitlines() if line.startswith("lock:"))):
            raise ValueError("Native worker lost its inherited reset/card lease")
        observations.append({"path": str(Path(path)), "mode": mode, "inherited_fd": fd})
    return observations


@dataclass(frozen=True)
class NativeRuntimeSource:
    """The unchanged runtime sources and their exact linked SDK dependencies."""

    bundle: Path
    runtime_root: Path

    @classmethod
    def packaged(cls) -> NativeRuntimeSource:
        package = Path(__file__).resolve().parents[1]
        from .._runtime_bootstrap import bundled_site_packages
        return cls(
            package / "_resources" / "native_runtime",
            bundled_site_packages() / "pjrt_plugin_tt",
        )

    def manifest(self) -> dict:
        value = json.loads((self.bundle / "manifest.json").read_text())
        if value.get("schema") != "tt-finetune-native-runtime-source-v1":
            raise ValueError("unknown Native runtime source contract")
        if (value.get("default_selected") is not False
                or value.get("trace_replay_allowed") is not False):
            raise ValueError("unqualified Native runtime selection or Trace Replay")
        return value

    def _file(self, row: dict) -> Path:
        roots = {
            "native_source": self.bundle / "source",
            "runtime_root": self.runtime_root,
        }
        relative = Path(row["path"])
        if (row["root"] not in roots or relative.is_absolute()
                or ".." in relative.parts or not relative.parts):
            raise ValueError("Native runtime dependency escapes its package root")
        root = roots[row["root"]].resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Native runtime dependency escapes through a symlink")
        return path

    def verify(self) -> dict:
        from .native_portable_elf_derivation import identity, verify_sdk_root, sdk_pin, document
        portable = identity()
        verify_sdk_root(self.runtime_root)
        if _sha256(self.bundle / "manifest.json") != document()["original_runtime_manifest_sha256"]:
            raise ValueError("Historical Native runtime manifest changed")
        manifest = self.manifest()
        seen = set()
        for row in manifest["files"]:
            key = (row["root"], row["path"])
            if key in seen:
                raise ValueError("duplicate Native runtime dependency")
            seen.add(key)
            path = self._file(row)
            if row["root"] == "runtime_root":
                sdk_pin(self.runtime_root, row["path"], row["sha256"],
                        original_bytes=row["bytes"], checked_root=True)
                continue
            if (not path.is_file() or path.stat().st_size != row["bytes"]
                    or _sha256(path) != row["sha256"]):
                raise ValueError(f"Native runtime dependency identity mismatch: {path}")
        return {
            "manifest_sha256": _sha256(self.bundle / "manifest.json"),
            "dependencies": len(seen),
            "origin_helper_sha256": manifest["origin_helper"]["sha256"],
            "current_package_hardware_acceptance": False,
            "portable_derivation": portable,
        }

    def live_pjrt_sha256(self):
        from .native_portable_elf_derivation import sdk_pin
        return sdk_pin(self.runtime_root, "pjrt_plugin_tt.so",
                       self.manifest()["qualified_pjrt_sha256"])["sha256"]

    def build_command(self, output: str | Path, *, portable=False) -> tuple[str, ...]:
        """Render the original HOST build with only package paths relocated.

        The caller retains responsibility for compiler process supervision and
        HOST admission. No build, download, runtime load, or device launch occurs
        here. Existing output files are never overwritten.
        """
        self.verify()
        output = Path(output).absolute()
        if output.exists():
            raise FileExistsError(output)
        rpath = "$ORIGIN" if portable else "$ORIGIN/" + os.path.relpath(
            self.runtime_root.resolve() / "lib64", output.parent.resolve()
        )
        substitutions = {
            "native_source": str((self.bundle / "source").resolve()),
            "runtime_root": str(self.runtime_root.resolve()),
            "runtime_library_rpath": rpath,
            "output": str(output),
        }
        return tuple(arg.format_map(substitutions) for arg in self.manifest()["command"])
