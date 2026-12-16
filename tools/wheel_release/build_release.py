"""Assemble the coordinated Blackhole wheels and capture their release provenance."""

import argparse
from contextlib import ExitStack
import csv
from email.parser import BytesParser
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import tomllib
from zipfile import ZipFile

from build_local_wheels import (
    MAX_WHEEL_BYTES, atomic_bytes, build_component, host_admission,
    patched_source, wheel,
)
from bundle_docs import stage_documentation
from runtime_resolver import sha256, validate_manifest


TOOLS = Path(__file__).resolve().parent
REPOSITORY = TOOLS.parents[1]
COMPONENTS = ("tt-finetune-core", "tt-finetune-data", "tt-finetune-engine",
              "tt-finetune-kernels")


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def wheel_record(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        metadata, = [name for name in names
                     if name.count("/") == 1 and name.endswith(".dist-info/METADATA")]
        info = BytesParser().parsebytes(archive.read(metadata))
        tags = BytesParser().parsebytes(archive.read(metadata.removesuffix("METADATA") + "WHEEL"))
        members = [name for name in names if not name.startswith(metadata.split("/")[0] + "/")]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate ZIP member in {path.name}")
        if any(PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
               for name in names):
            raise ValueError(f"Unsafe installed path in {path.name}")
    return {
        "name": info["Name"], "version": info["Version"], "filename": path.name,
        "bytes": path.stat().st_size, "sha256": sha256(path),
        "requires_dist": info.get_all("Requires-Dist", []),
        "requires_python": info.get("Requires-Python"), "tag": tags.get_all("Tag", []),
    }, members


def dependency_manifest(dependencies, directory):
    baseline = json.loads((TOOLS / "dependency-baseline.json").read_text())
    expected = baseline["constraints"]
    wheels = {}
    for path in sorted(dependencies.glob("*.whl")):
        record, _ = wheel_record(path)
        name = record["name"].lower().replace("_", "-")
        if expected.get(name) != record["version"] or name in wheels:
            raise ValueError(f"Unexpected dependency version or duplicate {path.name}")
        wheels[name] = record
    if wheels.keys() != expected.keys():
        raise ValueError(f"Missing pinned dependencies: {sorted(expected.keys() - wheels.keys())}")
    write_json(directory / "DEPENDENCY_WHEELS.json", {
        "schema": baseline["schema"], "torch_cpu_url": baseline["torch_cpu_url"],
        "wheels": wheels,
    })
    expanded = [f"{name}=={record['version']} --hash=sha256:{record['sha256']}"
                for name, record in sorted(wheels.items())]
    atomic_bytes(directory / "dependencies.lock", ("\n".join(expanded) + "\n").encode())
    return wheels


def fetch_dependencies(destination):
    baseline = json.loads((TOOLS / "dependency-baseline.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    requirements = [baseline["torch_cpu_url"]]
    requirements.extend(f"{name}=={version}" for name, version
                        in sorted(baseline["constraints"].items()) if name != "torch")
    subprocess.run([sys.executable, "-m", "pip", "download", "--only-binary=:all:",
                    "--no-deps", "--index-url", "https://pypi.org/simple",
                    "--dest", str(destination), *requirements], check=True)
    dependency_manifest(destination, destination.parent)


def sdk_wheels(tool_directory, wheelhouse, *, lock="sdk-wheels.json"):
    authority = json.loads((tool_directory / lock).read_text())
    wheels = []
    for expected in authority["packages"].values():
        path = wheelhouse / expected["filename"]
        if path.is_symlink() or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"SDK wheel is missing or has a different extent: {path}")
        if sha256(path) != expected["sha256"]:
            raise ValueError(f"SDK wheel differs from the qualified build: {path}")
        wheels.append(path)
        if path.name.startswith("tt_finetune_runtime-"):
            with ZipFile(path) as archive:
                manifest = json.loads(archive.read("tt_finetune_runtime/_manifest.json"))
                identity = json.loads(archive.read("tt_finetune_runtime/_identity.json"))
                if identity.get("bundle_id") != authority["bundle_id"]:
                    raise ValueError("SDK runtime identity differs from the qualified build")
                validate_manifest(manifest, authority["bundle_id"])
    return authority["bundle_id"], wheels


def sdk_content_record(archive, members):
    record, = [name for name in archive.namelist()
               if name.count("/") == 1 and name.endswith(".dist-info/RECORD")]
    expected = set(members)
    contents = {path: (digest, size, stat.S_IMODE(archive.getinfo(path).external_attr >> 16))
                for path, digest, size in csv.reader(archive.read(record).decode().splitlines())
                if path in expected}
    if contents.keys() != expected:
        raise ValueError("SDK wheel RECORD omits a payload member")
    return contents


def version_sdk_wheel(source, version, destination, *, coordinated_names, portable=False):
    record, members = wheel_record(source)
    name = record["name"]
    if name not in coordinated_names or record["tag"] not in (
            ["cp312-cp312-linux_x86_64"], ["cp312-cp312-manylinux_2_39_x86_64"]):
        raise ValueError(f"Unexpected SDK distribution: {name}")
    requires = []
    for dependency in record["requires_dist"]:
        dep_name, _, pin = dependency.partition("==")
        if dep_name not in coordinated_names or pin != record["version"]:
            raise ValueError(f"Unexpected coordinated SDK dependency: {dependency}")
        requires.append(f"{dep_name}=={version}")
    if portable and record["tag"] != ["cp312-cp312-manylinux_2_39_x86_64"]:
        raise ValueError(f"Portable runtime requires a verified portable SDK input: {source}")

    with ZipFile(source) as archive, ExitStack() as streams:
        original = sdk_content_record(archive, members)
        files = [(member, streams.enter_context(archive.open(member)), original[member][2])
                 for member in members]
        result = wheel(name, version, files, destination, requires=requires, platform=True, portable=portable)
    output = Path(result["path"])
    with ZipFile(output) as archive:
        if sdk_content_record(archive, members) != original:
            raise ValueError(f"SDK payload bytes or permissions changed in {output.name}")
    return output


def stage_revision(revision, work):
    commit = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "--verify", f"{revision}^{{commit}}"],
        text=True).strip()
    exported = work / "git-source"
    exported.mkdir()
    with subprocess.Popen(["git", "-C", str(REPOSITORY), "archive", commit,
                           "native_engine", "staged-public-source", "tools"],
                          stdout=subprocess.PIPE) as command:
        with tarfile.open(fileobj=command.stdout, mode="r|") as archive:
            archive.extractall(exported, filter="data")
        if command.wait():
            raise RuntimeError(f"Git archive failed for {commit}")
    source = exported / "staged-public-source"
    (exported / "native_engine").rename(source / "native_engine")
    tools = exported / "tools"
    shutil.copyfile(tools / "wheel_release/pyproject.toml", source / "pyproject.toml")
    overrides, _ = patched_source(source)
    if overrides:
        raise ValueError(f"Packaged source still needs uncommitted relocations: {sorted(overrides)}")
    return commit, source, tools


def prepare_host_artifacts(source, tools, sdk, dependencies, work, prebuilt, sdk_cache):
    environment = work / "build-venv"
    subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
    python = environment / "bin/python"
    subprocess.run([str(python), "-m", "pip", "--isolated", "install", "--no-index",
                    "--only-binary=:all:", "--find-links", str(dependencies),
                    "-r", str(work / "dependencies.lock")], check=True)
    subprocess.run([str(python), "-m", "pip", "--isolated", "install", "--no-index",
                    *map(str, sdk)], check=True)
    target = source / "tt_finetune/_resources/native_prebuilt"
    if target.exists() or target.is_symlink():
        raise ValueError(f"Source already supplies unverified native binaries: {target}")
    active = {key: value for key, value in os.environ.items()
              if not key.startswith(("TT_", "PJRT_", "PYTHON"))}
    active.update(PYTHONPATH=str(source), PYTHONNOUSERSITE="1")
    active["TT_FINETUNE_RUNTIME_CACHE"] = str(sdk_cache or work / "runtime-cache")
    if prebuilt is None:
        subprocess.run([str(python), str(tools / "build_native_host_artifacts.py"),
                        str(target), "--cache", str(work / "native-build-cache")],
                       cwd=work, env=active, check=True)
    else:
        shutil.copytree(prebuilt, target)
        check = ("from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource; "
                 "from tt_finetune.runtime.native_prebuilt import load_packaged_components; "
                 "source = NativeRuntimeSource.packaged(); "
                 "assert load_packaged_components(source, source.verify()) is not None")
        subprocess.run([str(python), "-c", check], cwd=work, env=active, check=True)
    return json.loads((target / "manifest.json").read_text()), python, active


def verify_sdk_dependencies(python, environment, tools, wheelhouse, dependencies, version, records, work):
    resolution = work / "BASE_INSTALL_RESOLUTION.json"
    subprocess.run([str(python), "-m", "pip", "--isolated", "install", "--dry-run",
                    "--ignore-installed", "--no-index", "--only-binary=:all:",
                    "--find-links", str(wheelhouse), "--find-links", str(dependencies),
                    "--report", str(resolution), f"tt-finetune=={version}"],
                   cwd=work, env=environment, check=True)
    installs = json.loads(resolution.read_text())["install"]
    resolved = {row["metadata"]["name"]: row["metadata"]["version"] for row in installs}
    if any(resolved.get(name) != version for name in records):
        raise ValueError("Offline base install did not select all coordinated release wheels")
    receipt = work / "SDK_DEPENDENCIES.json"
    subprocess.run([str(python), "-B", str(tools / "check_sdk_dependencies.py"),
                    str(resolution), str(receipt)], cwd=work, env=environment, check=True)
    return receipt


def preserve_build_inputs(commit, sdk_inputs, native_root, work, destination):
    source_bundle = work / "source.bundle"
    head = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "--verify", "HEAD"], text=True
    ).strip()
    if head != commit:
        raise ValueError("Build from a checkout at the approved revision to create its standalone source bundle")
    subprocess.run(
        ["git", "-C", str(REPOSITORY), "bundle", "create", str(source_bundle), "HEAD"], check=True
    )
    advertised = subprocess.check_output(
        ["git", "bundle", "list-heads", str(source_bundle)], text=True
    ).split()
    if advertised != [commit, "HEAD"]:
        raise ValueError("The offline source bundle advertises a different revision")
    sdk_root = destination / "sdk-wheels"
    sdk_root.mkdir(parents=True)
    for path in sdk_inputs:
        subprocess.run(["cp", "-a", "--reflink=auto", str(path), str(sdk_root)], check=True)
    shutil.copytree(native_root, destination / "native-host-prebuilt")
    shutil.move(source_bundle, destination / source_bundle.name)
    return {
        path.relative_to(destination.parent).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(destination.rglob("*")) if path.is_file()
    }


def assemble(args):
    output = args.output
    if output.exists():
        raise ValueError(f"Release wheelhouse already exists: {output}")
    work = args.work
    work.mkdir(parents=True, exist_ok=False)
    host_admission(5 * 1024 ** 3, work)
    commit, source, tools = stage_revision(args.revision, work)
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    version = project["version"]
    bundle_id, sdk_inputs = sdk_wheels(tools / "wheel_release", args.sdk_wheelhouse)
    documentation_root = work / "bundle-documentation"
    portable = json.loads((args.deferred_sdk/"manifest.json").read_bytes())["provenance"]["upstream"] != bundle_id
    delivered_dependencies = output.parent / "dependencies"
    if delivered_dependencies.exists() and not delivered_dependencies.samefile(args.dependencies):
        raise ValueError(f"Dependency destination already exists: {delivered_dependencies}")
    build_inputs_root = output.parent / "build-inputs"
    if build_inputs_root.exists():
        raise ValueError(f"Build inputs destination already exists: {build_inputs_root}")
    sdk_authority = json.loads((tools / "wheel_release/sdk-wheels.json").read_text())["packages"]
    wheelhouse = work / "wheelhouse"
    wheelhouse.mkdir()
    build_sdk = work/"original-wheels" if portable else wheelhouse
    if portable:
        build_sdk.mkdir()
    sdk = [version_sdk_wheel(path, version, build_sdk, coordinated_names=sdk_authority)
           for path in sdk_inputs]
    dependency_manifest(args.dependencies, work)
    native, python, environment = prepare_host_artifacts(
        source, tools, sdk, args.dependencies, work, args.prebuilt, args.sdk_cache)
    if native["sdk_bundle_id"] != bundle_id:
        raise ValueError("Native toolchain does not match the SDK wheel payload")

    native_root = source/"tt_finetune/_resources/native_prebuilt"
    build_native = native_root
    deploy_inputs = []
    abi_receipt = args.host_abi
    if portable:
        # Keep build inputs distinct from installed bytes. Host construction and
        # the original build recipe both require the unmodified compiler bundle.
        sys.path.insert(0, str(tools / "release_sdk"))
        import host_elf
        portable_lock = json.loads(host_elf.LOCK.read_text())
        inputs = args.sdk_wheelhouse.parent
        cache = Path(environment["TT_FINETUNE_RUNTIME_CACHE"])
        bundle_id, deploy_inputs = sdk_wheels(host_elf.HERE, inputs/"portable-primary",
                                              lock=host_elf.LOCK.name)
        if sdk_authority.keys() != portable_lock["packages"].keys():
            raise ValueError("Portable SDK changed the runtime component inventory")
        sdk_authority = portable_lock["packages"]
        for path in deploy_inputs:
            version_sdk_wheel(path, version, wheelhouse, coordinated_names=sdk_authority, portable=True)
        build_native = work/"original-host"
        shutil.copytree(native_root, build_native)
        native = host_elf.deploy(source, inputs, cache, work, native)
        subprocess.run([str(python), "-B", "-m", "pip", "--isolated", "install", "--no-index",
                        "--force-reinstall", *map(str, sorted(wheelhouse.glob("*.whl")))],
                       env=environment, cwd=work, check=True)
        # Check the actual delivered runtime against its packaged assets.
        subprocess.run([str(python), "-B", "-c",
                        "from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource; "
                        "from tt_finetune.runtime.native_prebuilt import load_packaged_components; "
                        "src=NativeRuntimeSource.packaged(); "
                        "assert load_packaged_components(src, src.verify()) is not None"],
                       env=environment,cwd=work,check=True)
    from deferred_payload import package
    deferred = package(args.deferred_sdk, source, work, wheelhouse, version, bundle_id, sdk_authority, portable=portable)
    if portable:
        abi_receipt = host_elf.abi(work, source, cache/bundle_id, bundle_id, deferred["deferred"])
    documentation = stage_documentation(
        source, tools / "wheel_release/release_bundle", abi_receipt,
        documentation_root, version, bundle_id,
    )
    for relative in documentation["files"]:
        if (output.parent / relative).exists():
            raise ValueError(f"Release documentation destination already exists: {relative}")
    sources, records, installed = [], {}, {}
    for name in COMPONENTS:
        component = work / name
        result = build_component(source, component, name, portable=portable)
        receipt = json.loads((component / "COMPONENT_BUILD_RESULT.json").read_text())
        sources.extend(dict(row, component=name) for row in receipt["source_files"])
        shutil.move(result["path"], wheelhouse)
    if any(row["source_sha256"] != row["installed_sha256"] for row in sources):
        raise ValueError("Release assembly modified a source file")
    wheel("tt-finetune", version, [], wheelhouse,
          requires=[f"tt-finetune-core=={version}"],
          extras=project["optional-dependencies"].items(), entrypoints=project["scripts"])

    for path in sorted(wheelhouse.glob("*.whl")):
        record, members = wheel_record(path)
        name = record["name"]
        if name in records or record["version"] != version or record["bytes"] >= MAX_WHEEL_BYTES:
            raise ValueError(f"Duplicate, mismatched or oversized release wheel: {path.name}")
        records[name] = record
        for member in members:
            if member in installed:
                raise ValueError(f"Conflicting installed file owners: {member}")
            installed[member] = name
    if records.keys() != {*COMPONENTS, *sdk_authority, *deferred["requires"], "tt-finetune"}:
        raise ValueError("Release requires the complete coordinated distribution roster")
    sdk_dependencies = verify_sdk_dependencies(python, environment, tools / "wheel_release",
                                               wheelhouse, args.dependencies, version, records, work)
    build_inputs = preserve_build_inputs(
        commit, sdk_inputs, build_native, work, build_inputs_root
    )
    if portable:
        for item in [*deploy_inputs, inputs/portable_lock["patchelf"]["filename"]]:
            file = build_inputs_root / item.relative_to(inputs)
            file.parent.mkdir(exist_ok=True)
            subprocess.run(["cp", "-a", "--reflink=auto", item, file], check=True)
            build_inputs[file.relative_to(output.parent).as_posix()] = dict(bytes=file.stat().st_size,sha256=sha256(file))
    deferred_copy = build_inputs_root / "deferred"
    deferred_copy.mkdir()
    for name in ("manifest.json","archive.json","deferred.tar.gz"):
        file = deferred_copy / name
        shutil.copy2(args.deferred_sdk/name,file)
        build_inputs[file.relative_to(output.parent).as_posix()] = {"bytes":file.stat().st_size,"sha256":sha256(file)}
    write_json(work / "WHEEL_BUILD.json", {
        "deferred_runtime": deferred,
        "status": "LOCAL_ASSEMBLY_COMPLETE", "version": version, "canonical_commit": commit,
        "sdk_bundle_id": bundle_id, "native_host_artifacts": native,
        "sdk_wheel_inputs": sdk_authority,
        "sdk_dependency_audit": dict(filename=sdk_dependencies.name, sha256=sha256(sdk_dependencies)),
        "bundle_documentation": documentation,
        "bundle_build_inputs": build_inputs,
        "prebuilt_host_reused": args.prebuilt is not None, "wheel_count": len(records),
        "wheels": records, "source_files": sorted(sources, key=lambda row: row["path"]),
        "build_tools": {path.relative_to(tools).as_posix(): sha256(path)
                        for path in sorted(tools.rglob("*")) if path.is_file()},
        "published": False,
    })
    atomic_bytes(work / "WHEEL_SHA256SUMS", ("\n".join(
        f"{record['sha256']}  {record['filename']}" for record in records.values()) + "\n").encode())
    shutil.move(wheelhouse, output)
    if not delivered_dependencies.exists():
        subprocess.run(
            ["cp", "-a", "--reflink=auto", str(args.dependencies), str(delivered_dependencies)], check=True
        )
    for name in ("WHEEL_BUILD.json", "WHEEL_SHA256SUMS", "DEPENDENCY_WHEELS.json", "dependencies.lock",
                 sdk_dependencies.name):
        shutil.copyfile(work / name, output.parent / name)
    shutil.copytree(documentation_root, output.parent, dirs_exist_ok=True)
    print(f"Built {len(records)} project wheels from {commit} in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-dependencies")
    fetch.add_argument("directory", type=lambda value: Path(value).resolve())
    verify = commands.add_parser("verify-dependencies")
    verify.add_argument("directory", type=lambda value: Path(value).resolve())
    build = commands.add_parser("assemble")
    build.add_argument("--revision", required=True)
    for option in ("sdk-wheelhouse", "deferred-sdk", "dependencies", "host-abi", "work", "output"):
        build.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    build.add_argument("--prebuilt", type=lambda value: Path(value).resolve(),
                       help="Reuse native tools only when their source and SDK manifest validates")
    build.add_argument("--sdk-cache", type=lambda value: Path(value).resolve(),
                       help="Reuse a runtime bundle extraction after full manifest verification")
    args = parser.parse_args()
    if args.command == "fetch-dependencies":
        fetch_dependencies(args.directory)
    elif args.command == "verify-dependencies":
        dependency_manifest(args.directory, args.directory.parent)
    else:
        assemble(args)


if __name__ == "__main__":
    main()
