"""Exact-byte local SDK assembly. Pure stdlib; never imports a device client.

Installed as tt_finetune_runtime/resolver.py by build_local_wheels.py. Payload
wheels own independent namespaces. Only a private, content-addressed cache is
written; source/site-packages and system libraries are never modified.
"""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import importlib.resources
import io
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import stat
import tarfile
import tempfile

SCHEMA = "tt-finetune-coordinated-runtime-v1"
BLOCK = 1024 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_name(value):
    if (not isinstance(value, str) or not value or "\\" in value or "\x00" in value
            or PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts
            or PurePosixPath(value).as_posix() != value or value == "."):
        raise ValueError("Unsafe runtime member path")
    return value


def safe_link(name, target):
    if (not isinstance(target, str) or not target or "\\" in target or "\x00" in target
            or PurePosixPath(target).is_absolute()):
        raise ValueError("Unsafe runtime link")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
    if resolved in (".", "..") or resolved.startswith("../"):
        raise ValueError("Runtime link escapes its bundle")
    return safe_name(resolved)


def validate_manifest(value, expected_id):
    if value.get("schema") != SCHEMA or hashlib.sha256(canonical(value)).hexdigest() != expected_id:
        raise ValueError("Runtime manifest identity mismatch")
    entries = {}
    total = 0
    for row in value["entries"]:
        name = safe_name(row["path"])
        if name in entries or row["kind"] not in ("file", "directory", "symlink"):
            raise ValueError("Duplicate or unsupported runtime member")
        if type(row["mode"]) is not int or row["mode"] < 0 or row["mode"] & ~0o777:
            raise ValueError("Unsafe runtime permissions")
        if row["kind"] == "file":
            if type(row["bytes"]) is not int or row["bytes"] < 0:
                raise ValueError("Invalid runtime file length")
            if len(row["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["sha256"]):
                raise ValueError("Invalid runtime digest")
            total += row["bytes"]
        elif row["kind"] == "symlink":
            safe_link(name, row["target"])
        entries[name] = row
    if total != value["unpacked_file_bytes"] or not entries:
        raise ValueError("Runtime file extent mismatch")
    for name, row in entries.items():
        for parent in PurePosixPath(name).parents:
            if str(parent) == ".":
                break
            if str(parent) not in entries or entries[str(parent)]["kind"] != "directory":
                raise ValueError("Runtime member has an unowned or non-directory parent")
        if row["kind"] == "symlink" and safe_link(name, row["target"]) not in entries:
            raise ValueError("Runtime link target is not owned")
    if type(value["archive_bytes"]) is not int or value["archive_bytes"] <= total:
        raise ValueError("Invalid archive extent")
    packages = set()
    for i, part in enumerate(value["parts"], 1):
        if (part["index"] != i or part["package"] in packages or not part["package"].isidentifier()
                or type(part["bytes"]) is not int or part["bytes"] <= 0):
            raise ValueError("Invalid coordinated payload roster")
        packages.add(part["package"])
        safe_name(part["resource"])
    if not packages:
        raise ValueError("Runtime payload roster is empty")
    return entries


class JoinedPayload(io.RawIOBase):
    """Sequential bounded reader; re-hashes every compressed byte while used."""
    def __init__(self, parts, opener):
        super().__init__()
        self.parts, self.opener = parts, opener
        self.index, self.stream, self.count, self.hasher = 0, None, 0, None

    def readable(self):
        return True

    def readinto(self, destination):
        while self.index < len(self.parts):
            part = self.parts[self.index]
            if self.stream is None:
                self.stream = self.opener(part)
                self.count, self.hasher = 0, hashlib.sha256()
            data = self.stream.read(min(len(destination), BLOCK))
            if data:
                self.count += len(data)
                if self.count > part["bytes"]:
                    raise ValueError("Runtime payload length exceeded")
                self.hasher.update(data)
                destination[:len(data)] = data
                return len(data)
            self.stream.close()
            self.stream = None
            if self.count != part["bytes"] or self.hasher.hexdigest() != part["sha256"]:
                raise ValueError("Runtime payload identity mismatch")
            self.index += 1
        return 0

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        super().close()


class BoundedArchive:
    def __init__(self, stream, limit):
        self.stream, self.limit, self.count = stream, limit, 0

    def read(self, count=-1):
        data = self.stream.read(min(count, BLOCK) if count >= 0 else BLOCK)
        self.count += len(data)
        if self.count > self.limit:
            raise ValueError("Runtime archive expanded beyond its sealed extent")
        return data


def package_opener(part):
    return importlib.resources.files(part["package"]).joinpath(part["resource"]).open("rb")


def verify_tree(root, manifest, *, receipt=True):
    root = Path(root)
    entries = {row["path"]: row for row in manifest["entries"]}
    actual = set()
    for parent, directories, files in os.walk(root, followlinks=False):
        if '__pycache__' in directories:
            cache=Path(parent)/'__pycache__'
            if cache.is_symlink()or any(not p.is_file()or p.is_symlink()or
                    re.fullmatch(r'.+\.pyc(?:\.\d+)?',p.name)is None for p in cache.iterdir()):
                raise ValueError('Unexpected mutable runtime Python cache member')
            directories.remove('__pycache__')
        for name in (*directories, *files):
            path = Path(parent) / name
            relative = path.relative_to(root).as_posix()
            if receipt and relative == ".tt-runtime-receipt.json":
                continue
            actual.add(relative)
    if actual != set(entries):
        raise ValueError("Runtime cache member roster changed")
    for name, row in entries.items():
        path = root / name
        info = path.lstat()
        if stat.S_IMODE(info.st_mode) != row["mode"]:
            raise ValueError("Runtime cache permissions changed: " + name)
        if row["kind"] == "file":
            if not stat.S_ISREG(info.st_mode) or info.st_size != row["bytes"] or sha256(path) != row["sha256"]:
                raise ValueError("Runtime cache file identity mismatch: " + name)
        elif row["kind"] == "directory":
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError("Runtime cache directory changed: " + name)
        elif not stat.S_ISLNK(info.st_mode) or os.readlink(path) != row["target"]:
            raise ValueError("Runtime cache symlink changed: " + name)
    return root


def _extract(root, manifest, entries, opener):
    seen, links = set(), []
    with JoinedPayload(manifest["parts"], opener) as payload:
        with io.BufferedReader(payload, BLOCK) as buffered:
            with gzip.GzipFile(fileobj=buffered, mode="rb") as compressed:
                archive = BoundedArchive(compressed, manifest["archive_bytes"])
                with tarfile.open(fileobj=archive, mode="r|") as source:
                    for member in source:
                        name = safe_name(member.name)
                        if name in seen or name not in entries:
                            raise ValueError("Unsealed or duplicate runtime archive member")
                        row = entries[name]
                        if member.mode != row["mode"]:
                            raise ValueError("Runtime archive permissions differ")
                        path = root / name
                        for parent in path.relative_to(root).parents:
                            if str(parent) == ".":
                                break
                            if (root / parent).is_symlink():
                                raise ValueError("Runtime archive traverses a symlink")
                        if row["kind"] == "directory" and member.isdir():
                            path.mkdir(mode=0o700)
                        elif row["kind"] == "file" and member.isfile():
                            if member.size != row["bytes"]:
                                raise ValueError("Runtime archive file extent differs")
                            digest, count = hashlib.sha256(), 0
                            with source.extractfile(member) as incoming, path.open("xb") as outgoing:
                                while data := incoming.read(BLOCK):
                                    count += len(data)
                                    if count > row["bytes"]:
                                        raise ValueError("Runtime file exceeded its declared extent")
                                    outgoing.write(data)
                                    digest.update(data)
                                outgoing.flush()
                                os.fsync(outgoing.fileno())
                            if count != row["bytes"] or digest.hexdigest() != row["sha256"]:
                                raise ValueError("Runtime extracted file identity mismatch")
                            path.chmod(row["mode"])
                            if 'mtime_ns'in row:os.utime(path,ns=(row['mtime_ns'],row['mtime_ns']))
                        elif row["kind"] == "symlink" and member.issym():
                            if member.linkname != row["target"] or member.size:
                                raise ValueError("Runtime archive link differs")
                            safe_link(name, member.linkname)
                            links.append((path, member.linkname))
                        else:
                            raise ValueError("Runtime archive member type differs")
                        seen.add(name)
                # Validate gzip CRC/trailer, all remaining parts and total extent.
                while archive.read(BLOCK):
                    pass
                if archive.count != manifest["archive_bytes"]:
                    raise ValueError("Runtime archive extent differs")
                if buffered.read(1):
                    raise ValueError("Trailing runtime payload bytes")
        if payload.index != len(manifest["parts"]):
            raise ValueError("Runtime payload roster was not fully consumed")
    if seen != set(entries):
        raise ValueError("Runtime archive omitted a sealed member")
    for path, target in links:
        path.symlink_to(target)
    for row in reversed(manifest["entries"]):
        if row["kind"] == "directory":
            (root / row["path"]).chmod(row["mode"])
            if 'mtime_ns'in row:os.utime(root/row['path'],ns=(row['mtime_ns'],row['mtime_ns']))
    verify_tree(root, manifest, receipt=False)
    # Complete every child before the completion receipt and parent rename.
    for row in reversed(manifest["entries"]):
        if row["kind"] == "directory":
            descriptor=os.open(root/row["path"],os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)


def ensure_bundle(manifest, expected_id, *, cache_base=None, opener=package_opener):
    """Assemble once under a process lock, verify existing caches fail-closed."""
    entries = validate_manifest(manifest, expected_id)
    base = Path(cache_base or os.environ.get("TT_FINETUNE_RUNTIME_CACHE") or
                (Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) /
                 "tt-finetune" / "runtime-bundles")).expanduser().absolute()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    base = base.resolve(strict=True)
    if base.stat().st_uid != os.getuid() or stat.S_IMODE(base.stat().st_mode)&0o022:
        raise ValueError("Runtime cache must be owned by this user and not writable by other users")
    final = base / expected_id
    descriptor = os.open(base / (expected_id + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if final.exists() or final.is_symlink():
                if final.is_symlink() or not final.is_dir():
                    raise ValueError("Runtime cache root is not an owned directory")
                receipt = final / ".tt-runtime-receipt.json"
                if receipt.is_symlink() or not receipt.is_file() or json.loads(receipt.read_text()) != {
                        "schema": SCHEMA, "bundle_id": expected_id}:
                    raise ValueError("Runtime cache completion authority is absent")
                return verify_tree(final, manifest)
            # Keep original files, temporary extraction and one allocator reserve.
            required = manifest["unpacked_file_bytes"] + 64 * 1024 * 1024
            if shutil.disk_usage(base).free < required:
                raise OSError("Insufficient disk for sealed runtime assembly")
            temporary = Path(tempfile.mkdtemp(prefix="." + expected_id + ".partial-", dir=base))
            try:
                _extract(temporary, manifest, entries, opener)
                receipt = temporary / ".tt-runtime-receipt.json"
                receipt.write_bytes(canonical({"schema": SCHEMA, "bundle_id": expected_id}))
                receipt.chmod(0o600)
                with receipt.open('rb')as stream:os.fsync(stream.fileno())
                # All readers take the same lock. No partial tree is published.
                os.rename(temporary, final)
                directory=os.open(base,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(directory)
                finally:os.close(directory)
                return final
            except BaseException:
                shutil.rmtree(temporary)
                raise
    except BaseException:
        # fdopen owns the descriptor after it succeeds.
        raise


def bundle_root():
    """Return one verified immutable SDK/toolchain bundle for this process."""
    from functools import lru_cache
    global _default_bundle
    if '_default_bundle'not in globals():
        @lru_cache(maxsize=4)
        def _default_bundle(cache_base):
            resources=importlib.resources.files('tt_finetune_runtime')
            manifest=json.loads(resources.joinpath('_manifest.json').read_text())
            identity=json.loads(resources.joinpath('_identity.json').read_text())
            return ensure_bundle(manifest,identity['bundle_id'],cache_base=cache_base)
    return _default_bundle(os.environ.get('TT_FINETUNE_RUNTIME_CACHE'))


def default_site_packages():
    """Resolve installed payloads lazily; no device or shared-library load."""
    return bundle_root()/'site-packages'


def qualified_runtime():
    """Relocatable installation inputs for the library's guarded lane owner.

    Per-card writable generated directories are made by that owner, not inside
    the immutable bundle. This API neither opens devices nor grants admission.
    """
    root=bundle_root()
    resources=importlib.resources.files('tt_finetune_runtime')
    manifest=json.loads(resources.joinpath('_manifest.json').read_text())
    fields=manifest['qualified_runtime']
    result={name:root/safe_name(fields[name])for name in (
        'sdk_root','sdk_metal_root','sfpi_root','sfpi_compiler','immutable_metal_runtime')}
    result['compat_library_directories']=[root/safe_name(name)for name in fields['compat_library_directories']]
    result.update(sfpi_compiler_sha256=fields['sfpi_compiler_sha256'],
                  PJRT_sha256=fields['PJRT_sha256'],sfpi_version=fields['sfpi_version'],
                  bundle_root=root,bundle_id=hashlib.sha256(canonical(manifest)).hexdigest(),
                  manifest_sha256=hashlib.sha256(canonical(manifest)).hexdigest(),
                  selected_ELF_dependency_evidence=fields['selected_ELF_dependency_evidence'],
                  execution_or_numerical_admission=False)
    return result
