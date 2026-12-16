"""Apply the reviewed SDK patch to a separate copy of the pinned source tree."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import stat


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component", choices=("sdk", "ttmlir"), default="sdk")
    args = parser.parse_args()
    source = args.sdk_source.resolve(strict=True)
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("SDK development copy must be a new directory outside the original source")
    package = Path(__file__).parent
    if args.component == "sdk":
        contract = json.loads((package / "sdk-source-contract.json").read_text())
        patch = package / "deferred-buffer.patch"
    else:
        original_contract = json.loads((package / "ttmlir-source-contract.json").read_text())
        contract = {"changes": [{key: original_contract[key] for key in
                                 ("path", "original_sha256", "patched_sha256")}]}
        patch = package / "ttmlir-generic-bindings.patch"
    for row in contract.get("source_modes", []):
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("SDK source-mode path escapes the tree")
        if (digest(source / relative) != row["sha256"]
                or stat.S_IMODE((source / relative).stat().st_mode) != row["original_mode"]
                or row["patched_mode"] != 0o755):
            raise ValueError("Unverified upstream source executable mode")
    for row in contract["changes"]:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("SDK patch path escapes the source tree")
        if digest(source / relative) != row["original_sha256"]:
            raise ValueError(f"Pinned SDK source differs: {relative}")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", "--reflink=auto", str(source), str(output)], check=True)
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch.resolve())],
                   cwd=output, check=True)
    for row in contract.get("source_modes", []):
        target = output / row["path"]
        if digest(target) != row["sha256"]:
            raise ValueError("Source-mode correction would apply to changed bytes")
        target.chmod(row["patched_mode"])
        if (stat.S_IMODE(target.stat().st_mode) != row["patched_mode"]
                or stat.S_IMODE((source / row["path"]).stat().st_mode) != row["original_mode"]):
            raise ValueError("SDK source executable-mode restoration failed")
    for row in contract["changes"]:
        if digest(output / row["path"]) != row["patched_sha256"]:
            raise ValueError("Patched source differs from its reviewed identity")
        if digest(source / row["path"]) != row["original_sha256"]:
            raise ValueError("Original SDK source changed during preparation")
    print(json.dumps(dict(source=str(source), output=str(output), upstream_unchanged=True)))


if __name__ == "__main__":
    main()
