"""Check the SDK reconstruction against the declared source and rebuild receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "bundle", "replay"):
        parser.add_argument("--" + flag, type=lambda x: Path(x).resolve(strict=True), required=True)
    args = parser.parse_args()
    here = Path(__file__).parent
    contract = json.loads((here / "sdk-source-contract.json").read_text())
    source = args.bundle / "site-packages/pjrt_plugin_tt/tt-metal"
    root = args.manifest.parent.parent
    rebuilt = root / "candidate-runtime"
    libs = rebuilt / "lib64"
    if args.bundle.name != contract["sdk_bundle"]:
        raise ValueError("Unexpected SDK bundle")
    manifest = json.loads(args.manifest.read_text())
    for name, row in manifest.items():
        if (not (libs / name).samefile(row["candidate"])
                or digest(libs / name) != row["candidate_sha256"]
                or row["source_sha256"] != row["candidate_sha256"]):
            raise ValueError(f"Library manifest mismatch for {name}")
    entries = []
    for row in contract["changes"]:
        name = row["path"]
        native = rebuilt / "tt-metal" / name
        replay = args.replay / name
        if digest(source / name) != row["original_sha256"] or digest(replay) != row["patched_sha256"]:
            raise ValueError(f"Patch reproduction differs for {name}")
        result = dict(row, build_sha256=digest(native))
        if result["build_sha256"] != row["patched_sha256"]:
            # The pinned generator iterates a Python set for its include directives.
            # Record the delta for further native testing. Do not rewrite the build.
            a, b = (p.read_bytes().splitlines(keepends=True) for p in (replay, native))
            def body(lines):
                return [line for line in lines if not line.startswith(b"#include ")]
            if (name not in contract["generated_source_closure"]["files"]
                    or body(a) != body(b) or sorted(a) != sorted(b)):
                raise ValueError(f"Non-reproducible SDK source change in {name}")
            result.update(difference="generated include order", includes=[
                line.decode().strip() for line in b if line.startswith(b"#include ")])
        entries.append(result)
    # The original wheel uses a libhwloc.so.15 compatibility symlink. A copied
    # library alone is insufficient because the native UMD uses the plain SONAME.
    compat = args.bundle / "compat/libhwloc.so.15"
    target = compat.resolve(strict=True).name
    if (manifest[target]["kind"] != "unchanged_declared_donor"
            or digest(compat) != digest(libs / target)):
        raise ValueError("Pinned hwloc compatibility target differs")
    alias = libs / compat.name
    if not alias.is_symlink():
        alias.symlink_to(target)
    if alias.resolve(strict=True) != libs / target:
        raise ValueError("hwloc escaped the candidate")
    dest = root / "matmul-provenance"
    dest.mkdir()
    for name in ("sdk-source-contract.json", "deferred-buffer.patch", "check_matmul_schedule.py",
                 "matmul_schedule_control.cpp", "sdk_build_identity.hpp", Path(__file__).name):
        shutil.copyfile(here / name, dest / name)
    report = dict(sources=entries, provider_alias={alias.name:target}, manifest_sha256=digest(args.manifest))
    (dest / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(entries), "patched files verified", [e["path"] for e in entries if "difference" in e])


if __name__ == "__main__":
    main()
