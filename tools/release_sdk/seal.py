"""Verify build-only dependencies in the builder. Seal relative runtime identities separately."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from build import HERE, check, sha, run
from runtime import read, write, ROOT, TOOLS
from build_local_wheels import sdk_inventory, make_sdk_stream, host_admission
from runtime_resolver import SCHEMA, canonical

CONTROLLERS = {"physical": (False,False), "mock": (True,False), "demand": (True,True)}
WORKERS = {"pjrt-mock": "isolated_assembly", "pjrt-component": "physical_component",
           "pjrt-training": "planned_execution"}
ENTRY = "native_paged_commands_entry13407.o"
WORKSPACE = "closed_state_workspace_placement12261.o"


def linked_objects(table):
    items = [(Path(name).name, digest) for name, digest in table.items() if name.endswith(".o")]
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate build object")
    return dict(items)


def relocate(tool, source, target, runpath):
    """Modify only library search. Reject changes in actual executable code or bindings."""
    def sections(path):
        header = subprocess.check_output(["readelf", "-WS", path], text=True)
        result = {}
        with path.open("rb") as stream:
            for line in header.splitlines():
                row = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+PROGBITS\s+\S+\s+(\S+)\s+(\S+)\s+\S+\s+(\S+)", line)
                if row and "X" in row[4]:
                    stream.seek(int(row[2], 16))
                    result[row[1]] = hashlib.sha256(stream.read(int(row[3],16))).hexdigest()
        if ".text" not in result:
            raise ValueError(f"No executable section for {path}")
        dynamic = subprocess.check_output(["readelf", "-d", path], text=True)
        return result, re.findall(r"\((?:NEEDED|SONAME)\).*\[(.*?)\]",dynamic)
    shutil.copyfile(source, target)
    run(tool,"--set-rpath",runpath,target)
    actual = subprocess.check_output([tool,"--print-rpath",target],text=True).strip()
    if actual != runpath or sections(source) != sections(target):
        raise ValueError(f"Unverified ELF relocation for {source}")
    return sha(target)


def stage(work, roles, dest, portable=None):
    pins = read(HERE/"inputs.json")
    source_build = read(work/"native-build.json")
    check(HERE/"inputs.json",source_build["inputs"])
    from build import allocator_inputs
    if allocator_inputs(work/"tt-metal") != source_build["allocator"]:
        raise ValueError("Allocator build inputs changed")
    if source_build["sdk"] != pins["metal"]:
        raise ValueError("Native SDK revision changed")
    for p, h in source_build["outputs"].items():
        check(work/"build"/p, h)
    base = read(HERE.parent/"wheel_release/sdk-wheels.json")
    provider = work/"upstream"/base["bundle_id"]/"site-packages"/"pjrt_plugin_tt"
    baseline = provider/"lib64/libTTMLIRRuntime.so"
    differential = read(roles/"RESULT.json")
    if (differential["status"] != "PASS" or differential["result"]["cases"] != 32 or
            not differential["sdk_origins_verified"] or not differential["native_mode"]):
        raise ValueError("Missing TTMLIR component evidence")
    check(baseline, differential["original_runtime"]["sha256"])
    if portable:
        from portable import LOCK, elf
        base = read(LOCK)
        if base["derivation"]["original_bundle_id"] != provider.parents[1].name:
            raise ValueError("Different upstream compiler revision")
        active = portable.vendor / "lib64/libTTMLIRRuntime.so"
        current, original = elf(active), elf(baseline)
        if any(current[k] != original[k] for k in ("code","init")):
            raise ValueError("Portable TTMLIR contract differs from the tested original")
        baseline = active
    source = work/"tt-metal"
    # Kernel sources and the original on-device metadata only. The working
    # CRT and SFPI already belong to the primary sealed SDK package.
    for group in ("tt_metal", "ttnn", "tools"):
        shutil.copytree(source/group, dest/"tt-metal"/group,
            ignore=shutil.ignore_patterns(".git","compile_commands.json","__pycache__",".build",
                "tests","test","*.ipynb","*.pdf","*.png","*.ttf","*.svg","*.pyc","*.patch",
                "dependencies","*.orig","*.rej",".github","*.csv","*.log","*.zip","*.gz"))
    # mock_device_util.cpp reads these at runtime, even for normal physical
    # training. They live below UMD's excluded tests tree in this SDK.
    import re
    descriptors = Path("tt_metal/third_party/umd/tests/cluster_descriptor_examples")
    selections = (source/"tt_metal/impl/device/mock_device_util.cpp").read_text()
    names = set(re.findall(r'return\s+"([^"/]+\.yaml)"', selections))
    if not names or "blackhole_P150.yaml" not in names:
        raise ValueError("Incompatible recording descriptor inventory")
    target = dest/"tt-metal"/descriptors
    target.mkdir(parents=True)
    for name in sorted(names):
        path = source/descriptors/name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing UMD recording descriptor "+name)
        shutil.copy2(path,target/name)
        check(target/name,sha(path))
    for upstream in ("NOTICE","LICENSE","LICENSE_understanding.txt"):
        shutil.copy2(source/upstream,dest/upstream)
    lib = dest/"lib64"
    lib.mkdir()
    tool = roles/"patchelf"
    sdk = read(roles/"libraries.json")
    for name, row in sdk.items():
        check(work/"build"/row["built"],row["original_sha256"])
        check(row["candidate"],row["candidate_sha256"])
        if portable:
            portable.bind(Path(row["candidate"]),lib/name,"$ORIGIN",provider=True)
        else:
            relocate(tool,Path(row["candidate"]),lib/name,"$ORIGIN")
    for name, alias in (("libtt-umd.so.0","libtt-umd.so"),("libtt-umd.so.0","libtt-umd.so.0.0"),
                        ("libtracy.so","libtracy.so.0.13.3")):
        (lib/alias).symlink_to(name)
    deps = {p.name:sha(p) for p in lib.iterdir() if not p.is_symlink()}
    common = read(roles/"physical/VERIFIED_BUILD.json")
    shared = common["dependencies"]
    bindings = linked_objects(shared)
    if set(bindings) != {"generic.o","matmul.o"}:
        raise ValueError("Missing typed operation bindings")
    common_objects = linked_objects(common["controller_files"])
    seals = {}
    checked = {}
    for role in (*CONTROLLERS, *WORKERS):
        record = read(roles/role/"VERIFIED_BUILD.json")
        if record["libraries"] != common["libraries"] or not shared.items() <= record["dependencies"].items():
            raise ValueError(f"Mixed SDK provenance at {role}")
        for k in ("dependencies","controller_files"):
            for path, h in record.get(k,{}).items():
                if path not in checked:
                    checked[path] = sha(path)
                if checked[path] != h:
                    raise ValueError(f"Stale build input {path}")
        if role in CONTROLLERS:
            name = "controller.so"
            collect, demand = CONTROLLERS[role]
            if record["collect_only"] is not collect or record["demand_only"] is not demand:
                raise ValueError("Controller role was changed")
            objects = linked_objects(record["controller_files"])
            differing = {k for k in common_objects if objects.get(k) != common_objects[k]}
            expected = ({ENTRY} if collect else set()) | ({WORKSPACE} if demand else set())
            if differing != expected or objects.keys() != common_objects.keys():
                raise ValueError("Unexpected controller specialization")
            spec = dict(collect_only=collect,demand_only=demand,linked=objects)
            origin = record["controller_files"]
        else:
            name = "worker.so"
            if (record["role"] != WORKERS[role] or record["authorization_to_train"] is not False
                    or linked_objects(record["bindings"]) != bindings):
                raise ValueError(f"PJRT worker identity differs at {role}")
            spec = dict(role=WORKERS[role],authorization_to_train=False)
            origin = record["dependencies"]
        src = roles/role/name
        check(src, origin[str(src)])
        directory = dest/role
        directory.mkdir()
        binary = (portable.bind(src,directory/name,"$ORIGIN/../lib64") if portable else
                  relocate(tool,src,directory/name,"$ORIGIN/../lib64"))
        receipt = directory/"VERIFIED_BUILD.json"
        write(receipt, dict(schema="TT_INSTALLED_ROLE_V1", binary=name, sha256=binary, owner=role,
                            bindings=bindings, **spec))
        seals[role] = dict(receipt=sha(receipt), binary=binary)
    if len({r["binary"] for r in seals.values()}) != 6:
        raise ValueError("Worker roles must have distinct binaries")
    shutil.copy2(roles/"pack-intervals",dest/"pack-intervals")
    check(dest/"pack-intervals","5445e38992f9ca5ce1234c2a0d61ab58df03e7a02fbc4726b66ff0419a27cc8e")
    provenance = dict(schema="TT_DEFERRED_BUILD_V1", metal=pins["metal"], ttmlir=pins["ttmlir"]["revision"],
            allocator=source_build["allocator"], input_lock=source_build["inputs"], upstream=base["bundle_id"], runtime_sha256=sha(baseline),
            libraries=deps, bindings=bindings, roles=seals, packer=sha(dest/"pack-intervals"),
            build_input_count=len(checked), sources={str(Path(k).resolve(strict=True).relative_to(ROOT)):v for k,v in checked.items()
                                                    if Path(k).is_relative_to(ROOT)})
    write(dest/"provenance.json",provenance)
    return provenance


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("work","roles","output"):
        ap.add_argument(name,type=lambda p:Path(p).resolve())
    ap.add_argument("--portable-inputs", type=Path)
    args=ap.parse_args()
    host_admission(12*1024**3,args.output.parent)
    out=args.output
    out.mkdir()
    bundle=out/"bundle"
    portable = None
    if args.portable_inputs:
        from portable import unpack
        portable = unpack(args.portable_inputs, args.work/"upstream")
    pins=stage(args.work,args.roles,bundle,portable)
    # Normalize SDK payload timestamps independently of the builder's clock.
    entries=sdk_inventory(bundle)
    for row in entries:
        if "mtime_ns" in row:
            row["mtime_ns"]=int(os.environ.get("SOURCE_DATE_EPOCH","0"))*10**9
    archive,seal=make_sdk_stream(bundle,entries,out/"stream")
    manifest=dict(schema=SCHEMA,entries=entries,unpacked_file_bytes=sum(r['bytes'] for r in entries if r['kind']=='file'),
                  archive_bytes=seal['archive_bytes'],compressed_bytes=seal['bytes'],
                  source_sdk_inventory_sha256=seal['inventory_sha256'],provenance=pins)
    write(out/"manifest.json",manifest)
    shutil.copyfile(archive,out/"deferred.tar.gz")
    write(out/"archive.json",dict(sha256=sha(archive),manifest=sha(out/"manifest.json")))
    print("Built",archive.stat().st_size,"compressed bytes. No numerical or device acceptance.")


if __name__=="__main__":
    main()
