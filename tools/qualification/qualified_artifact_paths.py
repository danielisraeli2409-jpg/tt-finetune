"""Resolve historical qualification paths without changing their original byte pins."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _check(path, pin):
    if ("bytes" in pin and path.stat().st_size != pin["bytes"]) or _sha(path) != pin["sha256"]:
        raise ValueError(f"Qualification artifact changed: {path}")
    return path


def _relative(path, root):
    if root is None or not path.is_relative_to(root):
        return None
    relative = path.relative_to(root)
    if ".." in relative.parts:
        raise ValueError(f"Qualification path leaves its assigned root: {path}")
    return relative


@dataclass(frozen=True)
class ArtifactPaths:
    original: Path | None = None
    archive: Path | None = None
    file_sha256: dict | None = None
    authority: dict | None = None

    @classmethod
    def from_row(cls, row):
        authority = row.get("relocated_byte_exact_closed_artifacts") or row.get("archive_manifest")
        if not authority:
            return cls()
        manifest = _check(Path(authority["path"]), authority).resolve(strict=True)
        record = json.loads(manifest.read_bytes())
        original = Path(record["original"])
        archive = Path(record["archive"])
        if not original.is_absolute() or original.name != row["case"] or ".." in original.parts:
            raise ValueError(f"Invalid original qualification directory for {row['case']}")
        if not archive.is_absolute() or archive.resolve(strict=True) != manifest.parent:
            raise ValueError(f"Qualification archive differs from its manifest: {archive}")
        files = record.get("file_sha256")
        if files is not None and not isinstance(files, dict):
            raise ValueError(f"Qualification archive has an invalid artifact inventory: {manifest}")
        if files is None and not (
            type(record.get("verified_files_and_links")) is int and record["verified_files_and_links"] > 0
        ):
            raise ValueError(f"Qualification archive has no verified inventory: {manifest}")
        return cls(original, manifest.parent, files, authority)

    def logical(self, path):
        """Return the original path used by the immutable receipts."""
        path = Path(path)
        relative = _relative(path, self.archive)
        return self.original / relative if relative is not None else path

    def physical(self, path):
        """Return the location to inspect. Check the hash before consuming bytes."""
        path = Path(path)
        relative = _relative(self.logical(path), self.original)
        if relative is None:
            return path
        local = self.archive / relative
        if not local.resolve().is_relative_to(self.archive):
            raise ValueError(f"Qualification artifact leaves its sealed archive: {local}")
        return local

    def inventory_pin(self, path):
        if self.file_sha256 is None:
            return None
        relative = _relative(self.logical(path), self.original)
        if relative is None:
            return None
        expected = self.file_sha256.get(relative.as_posix())
        return {"path": str(self.logical(path)), "sha256": expected} if expected is not None else None

    def verified(self, pin):
        local = self.physical(pin["path"])
        inventory = self.inventory_pin(pin["path"])
        if inventory is not None and inventory["sha256"] != pin["sha256"]:
            raise ValueError(f"Qualification receipts disagree about {pin['path']}")
        return _check(local, pin)

    def job_request(self, path):
        """Use an archive's independent per-file digest when discovering a job."""
        pin = self.inventory_pin(path)
        if pin is not None:
            return json.loads(self.verified(pin).read_bytes())
        if _relative(self.logical(path), self.original) is not None:
            return None
        return json.loads(Path(path).read_bytes())
