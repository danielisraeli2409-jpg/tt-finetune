#!/usr/bin/env python3
"""Reassemble all 12 frozen v0.3 wheels from Git and verified local inputs.

The original wheels supply the frozen ZIP layout, dist-info/NOTICE metadata,
three missing historical provenance JSON files, and expected member identities.
No code, SDK payload, or ELF is taken from the reference wheel bodies.
Seven engine ELFs are reused from the verified source-build outputs; the
eighth is explicitly a relocated, hash-pinned historical Git binary.
This is local release reproduction, not a new qualification or publication.
"""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

from build_local_wheels import make_sdk_stream
from replay_aux_relocation import run_replay
from runtime_resolver import canonical, safe_name, sha256
from source_build import ROOT, GIB, checked_file, read_json, require, sdk_contract, source_contract

FROZEN_SOURCE = "d3d3cdc8298b14d0d3e9245ac9df63f16f2b8581"
METADATA_ELF = ("native_engine/resources/original-optimization/originals/"
                "modular-compiled-training-20261028-001/public-program-metadata-001/"
                "public_program_metadata_001.so")
PROVENANCE_ONLY = {
    "tt_finetune/_resources/native_prebuilt/manifest.before-portable.json",
    "tt_finetune/_resources/sdk_repairs/qualifications/portable-embedding_backward_descriptor.json",
    "tt_finetune/_resources/sdk_repairs/qualifications/portable-compiler_statistics_local.json",
}
BLOCK = 1024 * 1024


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return canonical(value) + b"\n"


def payload_name(name):
    return re.sub(r"^[^/]+\.data/(?:purelib|platlib)/", "", name, count=1)


def record_rows(archive):
    names = archive.namelist()
    require(len(names) == len(set(names)), "Duplicate reference ZIP member")
    for name in names:
        safe_name(name)
        require(not archive.getinfo(name).is_dir(), "Unexpected directory ZIP member")
    record, = [name for name in names
               if name.count("/") == 1 and name.endswith(".dist-info/RECORD")]
    rows = {}
    for name, digest, size in csv.reader(io.StringIO(archive.read(record).decode("utf-8"))):
        require(name in names and name not in rows, "Invalid reference RECORD member")
        if name == record:
            require(not digest and not size, "Invalid RECORD self entry")
            rows[name] = None
        else:
            require(digest.startswith("sha256=") and size.isdigit(),
                    "Expected SHA256 and size in reference RECORD")
            raw = base64.urlsafe_b64decode(digest[7:] + "=" * ((-len(digest[7:])) % 4))
            require(len(raw) == 32 and archive.getinfo(name).file_size == int(size),
                    "Reference RECORD extent or digest differs")
            rows[name] = (raw.hex(), int(size))
    require(set(rows) == set(names), "Reference RECORD roster differs")
    return record, rows


def identity(value):
    if isinstance(value, bytes):
        return digest_bytes(value), len(value)
    return sha256(value), value.stat().st_size


def verify_reference(directory, manifest):
    result = {}
    require(manifest["version"] == "0.3" and len(manifest["wheels"]) == 12,
            "Expected frozen 12-wheel release")
    for row in manifest["wheels"]:
        path = checked_file(directory, row["name"], row["sha256"], row["bytes"])
        require(not path.is_symlink(), "Reference wheel may not be a symlink")
        result[row["name"]] = path
    require(len(result) == 12, "Duplicate release wheel identity")
    print("PASS: all 12 original reference wheel hashes", flush=True)
    return result


class GitInputs:
    def __init__(self, output, *, resume=False):
        self.output = output
        self.output.mkdir(exist_ok=resume)
        require(not self.output.is_symlink(), "Git input directory must not be a symlink")
        self.tracked = set(self.git("ls-files", "-z").decode().split("\0"))
        self.frozen = set(self.git("ls-tree", "-r", "--name-only", "-z",
                                   FROZEN_SOURCE).decode().split("\0"))
        self.used = {}

    @staticmethod
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    def candidates(self, name):
        if name.startswith(("tt_finetune/", "blackhole_training/", "blacksmith/")):
            return ("release_support/source-patch/" + name, "staged-public-source/" + name)
        if name.startswith("native_engine/"):
            return (name, "staged-public-source/" + name)
        if name.startswith("tt_finetune_runtime"):
            return ("release_support/generated_packages/" + name,)
        return ("staged-public-source/" + name, name)

    def find(self, name, expected):
        paths = self.candidates(name)
        for relative in paths:
            path = ROOT / relative
            if (relative in self.tracked and path.is_file() and not path.is_symlink()
                    and path.resolve().is_relative_to(ROOT.resolve())
                    and identity(path) == expected):
                self.used[name] = "checkout:" + relative
                return path
        for relative in paths:
            if relative not in self.frozen:
                continue
            path = self.output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("xb") as stream:
                    subprocess.run(["git", "-C", str(ROOT), "show",
                                    FROZEN_SOURCE + ":" + relative],
                                   stdout=stream, check=True)
            if identity(path) == expected:
                self.used[name] = FROZEN_SOURCE + ":" + relative
                return path
        return None


def prepare_sdk_parts(args, sdk, manifest, output):
    parts = {}
    for row in manifest["parts"]:
        p = args.sdk_parts / ("part-%03d.bin" % row["index"])
        if p.is_file() and not p.is_symlink() and identity(p) == (row["sha256"], row["bytes"]):
            parts[row["package"] + "/" + row["resource"]] = p
    if len(parts) != len(manifest["parts"]):
        print("Sealed SDK part files unavailable; regenerating compressed SDK stream", flush=True)
        stream, receipt = make_sdk_stream(sdk, manifest["entries"], output / "sdk-stream")
        require(receipt["archive_bytes"] == manifest["archive_bytes"]
                and receipt["bytes"] == manifest["compressed_bytes"],
                "Regenerated SDK stream size differs from frozen release")
        directory = output / "sdk-parts"
        directory.mkdir()
        parts = {}
        with stream.open("rb") as incoming:
            for row in manifest["parts"]:
                p = directory / ("part-%03d.bin" % row["index"])
                remaining = row["bytes"]
                with p.open("xb") as dest:
                    while remaining:
                        data = incoming.read(min(remaining, BLOCK))
                        require(data, "Truncated regenerated SDK stream")
                        dest.write(data)
                        remaining -= len(data)
                require(identity(p) == (row["sha256"], row["bytes"]),
                        "Regenerated compressed SDK part differs")
                parts[row["package"] + "/" + row["resource"]] = p
            require(not incoming.read(1), "Trailing regenerated SDK payload")
    print(f"PASS: {len(parts)} sealed SDK payload parts", flush=True)
    return parts


def prepare_engine(args, derivation, references, output):
    engine_ref, = [p for n, p in references.items() if n.startswith("tt_finetune_engine-")]
    final_manifest = read_json(ROOT / "release_support/source-patch/tt_finetune/"
                              "_resources/native_prebuilt/manifest.json")
    files = {}
    for name, row in final_manifest["files"].items():
        p = checked_file(args.host_dir, name, row["sha256"], row["bytes"])
        files["tt_finetune/_resources/native_prebuilt/" + name] = p
    require(len(files) == 5, "Unexpected HOST roster")
    auxiliaries = {"embedding_bw_repair.so": args.embedding,
                   "libbn_statistics_cow_effects.so": args.statistics}
    for key, row in derivation["rows"].items():
        if not key.startswith("engine/"):
            continue
        member = key.removeprefix("engine/")
        name = Path(member).name
        if member in files:
            require(sha256(files[member]) == row["after"], "HOST derivation mismatch")
        elif name in auxiliaries:
            path = auxiliaries[name]
            require(path.is_file() and not path.is_symlink() and sha256(path) == row["after"],
                    "Rebuilt auxiliary ELF differs: " + name)
            files[member] = path
    require(len(files) == 7, "Expected seven exact source-rebuilt ELF inputs")
    # For the frozen release only, reuse the exact pre-relocation binary
    # already in Git. Do not substitute the new GCC candidate or its digest.
    historical = checked_file(ROOT, METADATA_ELF,
                              derivation["rows"]["engine/" + METADATA_ELF]["before"])
    relocated = output / "historical-metadata" / historical.name
    if getattr(args, "resume", False) and relocated.is_file():
        require(not relocated.is_symlink() and not relocated.parent.is_symlink()
                and sha256(relocated) == derivation["rows"]["engine/" + METADATA_ELF]["after"],
                "Previously relocated historical metadata differs")
    else:
        require(run_replay(argparse.Namespace(candidate=historical, release_wheel=engine_ref,
                                             patchelf=args.patchelf,
                                             output=output / "historical-metadata")) == 0,
                "Historical Git metadata ELF relocation differs")
    files[METADATA_ELF] = relocated
    print("PASS: seven exact source-built ELFs plus one exact relocated Git prebuilt", flush=True)
    return files


def assemble_wheel(reference, expected, directory, git, inputs):
    """Write a new ZIP from resolved inputs. Never copy a whole reference wheel."""
    with ZipFile(reference) as old:
        record, rows = record_rows(old)
        chosen, missing, kinds = {}, [], {}
        for info in old.infolist():
            name = info.filename
            normalized = payload_name(name)
            if name.split("/", 1)[0].endswith(".dist-info"):
                value = old.read(name)
                origin = "frozen-package-metadata"
            elif normalized in inputs:
                value = inputs[normalized]
                origin = "verified-external-or-rebuilt-input"
            else:
                value = git.find(normalized, rows[name])
                origin = "git-source"
                if value is None and normalized in PROVENANCE_ONLY:
                    value = old.read(name)
                    origin = "frozen-provenance-json"
                if value is None:
                    missing.append({"member": name, "expected_sha256": rows[name][0],
                                    "expected_bytes": rows[name][1],
                                    "git_candidates": list(git.candidates(normalized))})
                    continue
            if name != record and identity(value) != rows[name]:
                missing.append({"member": name, "reason": "resolved input identity differs",
                                "expected_sha256": rows[name][0],
                                "expected_bytes": rows[name][1], "origin": origin})
                continue
            chosen[name] = value
            kinds[origin] = kinds.get(origin, 0) + 1
        if missing:
            print(f"BLOCKED: {reference.name}: {len(missing)} missing/different members", flush=True)
            for row in missing[:20]:
                print(" ", row["member"], flush=True)
            return {"status": "MISSING_INPUTS", "missing": missing, "member_origins": kinds}
        output = directory / reference.name
        try:
            with ZipFile(output, "x", allowZip64=True, compresslevel=6) as new:
                new.comment = old.comment
                for info in old.infolist():
                    value = chosen[info.filename]
                    # Preserve the release recipe (order, timestamp, compression
                    # method, mode, ZIP extra fields) while regenerating contents.
                    source = io.BytesIO(value) if isinstance(value, bytes) else value.open("rb")
                    with source, new.open(copy.copy(info), "w", force_zip64=False) as writer:
                        shutil.copyfileobj(source, writer, BLOCK)
            require(output.stat().st_size < 100_000_000, "Wheel exceeds 100 MB")
            with ZipFile(output) as new:
                new_record, new_rows = record_rows(new)
                require(new_record == record and new_rows == rows, "Rebuilt wheel RECORD differs")
                require(new.namelist() == old.namelist(), "Rebuilt wheel order differs")
                for info in new.infolist():
                    require(info.external_attr == old.getinfo(info.filename).external_attr,
                            "Rebuilt wheel member permissions differ")
                    with new.open(info) as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    if info.filename == record:
                        require(actual == digest_bytes(old.read(record)), "RECORD bytes differ")
                    else:
                        require((actual, info.file_size) == rows[info.filename],
                                "Rebuilt wheel member differs: " + info.filename)
            actual = sha256(output)
            exact = actual == expected["sha256"] and output.stat().st_size == expected["bytes"]
            print(f"{'EXACT' if exact else 'PAYLOAD EXACT / ZIP DIFFERS'}: {output.name}", flush=True)
            return {"status": "EXACT" if exact else "PAYLOAD_EXACT_ZIP_DIFFERS",
                    "sha256": actual, "expected_sha256": expected["sha256"],
                    "bytes": output.stat().st_size, "members": len(rows),
                    "member_origins": kinds}
        except BaseException:
            if output.exists():
                output.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference-wheelhouse", "sdk-root", "sdk-manifest", "sdk-parts",
                   "host-dir", "embedding", "statistics", "patchelf", "output"):
        parser.add_argument("--" + option, type=lambda s: Path(s).expanduser().resolve(), required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Keep and reverify exact wheels already in an earlier replay directory")
    args = parser.parse_args()
    args.sdk_profile = "final"
    args.sdk_runtime_wheel = None
    try:
        require(sys.platform == "linux" and os.uname().machine == "x86_64"
                and sys.version_info[:2] == (3, 12), "Linux x86-64 and CPython 3.12 required")
        output = args.output
        input_roots = (ROOT, args.reference_wheelhouse, args.sdk_root, args.sdk_parts,
                       args.host_dir, args.embedding.parent, args.statistics.parent)
        require(all(not output.is_relative_to(p) for p in input_roots),
                "Use an output directory outside all input trees")
        require(output.is_dir() if args.resume else not output.exists(),
                "Resume requires an existing replay directory; otherwise use a fresh path")
        require(shutil.disk_usage(output.parent).free >= (GIB if args.resume else 3 * GIB),
                "Insufficient free disk for local packaging")
        pins, native, derivation, *_ = source_contract()
        frozen = read_json(ROOT / "release_support/release-0.3-manifest.json")
        references = verify_reference(args.reference_wheelhouse, frozen)
        sdk, _ = sdk_contract(args, pins, native, derivation)
        manifest = read_json(args.sdk_manifest)
        require(len(manifest["parts"]) == 6, "Unexpected SDK payload roster")
        previous = None
        if args.resume:
            previous = read_json(output / "REBUILD_REPORT.json")
            require(previous["status"] == "FROZEN_RELEASE_REPLAY"
                    and previous["frozen_git_source"] == FROZEN_SOURCE
                    and previous["sdk_bundle_id"] == pins["final_sdk_bundle_id"]
                    and previous["expected_count"] == 12
                    and not previous["published"], "Invalid prior replay report")
        else:
            output.mkdir(parents=True, exist_ok=False)
        directory = output / "wheels"
        directory.mkdir(exist_ok=args.resume)
        require(not directory.is_symlink(), "Wheel output directory must not be a symlink")
        git = GitInputs(output / "frozen-git-inputs", resume=args.resume)
        inputs = prepare_engine(args, derivation, references, output)
        inputs.update(prepare_sdk_parts(args, sdk, manifest, output))
        inputs["tt_finetune_runtime/_manifest.json"] = json_bytes(manifest)
        inputs["tt_finetune_runtime/_identity.json"] = json_bytes(
            {"bundle_id": pins["final_sdk_bundle_id"]})
        results = {}
        installed = {}
        for row in frozen["wheels"]:
            name = row["name"]
            try:
                with ZipFile(references[name]) as archive:
                    for member in archive.namelist():
                        if member.split("/", 1)[0].endswith(".dist-info"):
                            continue
                        key = payload_name(member)
                        require(key not in installed, "Conflicting installed file owner: " + key)
                        installed[key] = name
                existing = directory / name
                if args.resume and existing.exists():
                    require(not existing.is_symlink()
                            and identity(existing) == (row["sha256"], row["bytes"]),
                            "Existing output differs; use a fresh replay directory")
                    old_result = previous["wheels"].get(name, {})
                    results[name] = dict(old_result, status="EXACT",
                                         sha256=row["sha256"], expected_sha256=row["sha256"],
                                         bytes=row["bytes"], reverified_on_resume=True)
                    print(f"REUSED VERIFIED EXACT: {name}", flush=True)
                else:
                    results[name] = assemble_wheel(references[name], row, directory, git, inputs)
            except (ValueError, KeyError, OSError, BadZipFile, subprocess.SubprocessError) as error:
                results[name] = {"status": "ERROR", "error": str(error)}
                print(f"ERROR: {name}: {error}", flush=True)
        exact = sum(r["status"] == "EXACT" for r in results.values())
        payload_exact = sum(r["status"] in ("EXACT", "PAYLOAD_EXACT_ZIP_DIFFERS")
                            for r in results.values())
        source_contract()
        sdk_contract(args, pins, native, derivation)
        verify_reference(args.reference_wheelhouse, frozen)
        report = {"status": "FROZEN_RELEASE_REPLAY", "archive_exact": exact,
                  "payload_exact": payload_exact, "expected_count": 12,
                  "frozen_git_source": FROZEN_SOURCE,
                  "builder_commit": GitInputs.git("rev-parse", "HEAD").decode().strip(),
                  "sdk_bundle_id": pins["final_sdk_bundle_id"],
                  "reused_source_built_elf_count": 7,
                  "historical_git_prebuilt_elf": METADATA_ELF,
                  "reference_metadata_and_provenance_used": True,
                  "wheels": results, "git_member_origins": {
                      **(previous.get("git_member_origins", {}) if previous else {}), **git.used},
                  "resumed": args.resume,
                  "redistribution_clearance": False, "published": False,
                  "new_device_qualification": False}
        if previous is not None:
            prior_path = output / "REBUILD_REPORT.before-resume.json"
            if not prior_path.exists():
                with prior_path.open("x") as stream:
                    json.dump(previous, stream, indent=2)
                    stream.write("\n")
        report_path = output / "REBUILD_REPORT.json"
        pending = output / "REBUILD_REPORT.pending.json"
        with pending.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        os.replace(pending, report_path)
        print(f"RESULT: {exact}/12 byte-identical wheels; {payload_exact}/12 identical member payloads",
              flush=True)
        print("OUTPUT:", output, flush=True)
        return 0 if exact == 12 else 1
    except (ValueError, KeyError, OSError, BadZipFile, subprocess.SubprocessError) as error:
        parser.exit(1, f"Frozen release reproduction stopped: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
