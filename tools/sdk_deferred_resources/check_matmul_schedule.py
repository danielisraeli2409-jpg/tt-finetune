"""Compare the original and rebuilt SDKs in isolated processes, with real Native leases on hardware."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import statistics
import subprocess
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
CONTROL = HERE / "matmul_schedule_control.cpp"
ORIGINAL = "08701b910ef63e9e125fad4aef1b643a80a8e4d67971a360996c9b48c6bc65c6"
from native_engine.deferred_sdk import BLACKHOLE_JIT, pinned_kernel_root


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def control_profile():
    """Constrain only the eligible lane, keeping the installed locks and HOST claims."""
    from native_engine import launch
    from tt_finetune.runtime.native_lease_namespace import validate_installed_profile_namespace
    profile = launch.launch_profile(SimpleNamespace(compile_cache_dir=None))
    validate_installed_profile_namespace(profile)
    index = os.environ.get("TT_FINETUNE_PHYSICAL_CARD_INDEX")
    if index is not None:
        lane, = (v for v in profile["devices"] if str(v["index"]) == index)
        profile = {**profile, "devices": [lane]}
        validate_installed_profile_namespace(profile)
    return profile


def flags(build):
    # Same test translation unit and toolchain for both SDKs. Only public SDK calls
    # are used. The two dynamic loaders must resolve entirely different libraries.
    entry = next(e for e in json.loads((build / "compile_commands.json").read_text())
                 if e["file"].endswith("/ttnn/core/tensor/tensor.cpp"))
    args = shlex.split(entry["command"])
    source = Path(entry["file"]).parents[3]
    result = [args[0], "-std=c++20", "-O1", "-DNDEBUG", "-pthread"]
    for i, arg in enumerate(args):
        if arg in ("-I", "-isystem"):
            result += [arg, args[i + 1]]
        elif arg.startswith(("-I", "-D", "--gcc-install-dir=")):
            result.append(arg)
    for directory in ("tt_metal", "tt_metal/api/tt-metalium", "tt_metal/impl", "ttnn/cpp/ttnn"):
        result += ["-I", str(source / directory)]
    return result


def prepare(opts, name, *, source=CONTROL, defines=()):
    original = name == "original"
    root = opts.bundle / "site-packages"
    libs = root / "pjrt_plugin_tt/lib64" if original else opts.manifest.parent.parent / "candidate-runtime/lib64"
    dependencies = [libs]
    if original:
        dependencies += [opts.bundle / "compat", root / "pjrt_plugin_tt.libs"]
    identities = {x: digest(libs / x) for x in ("_ttnncpp.so", "libtt_metal.so", "libtt_stl.so", "libtt-umd.so.0")}
    if original:
        if identities["_ttnncpp.so"] != ORIGINAL:
            raise ValueError("Unexpected original selector")
    else:
        manifest = json.loads(opts.manifest.read_text())
        for key, sha in identities.items():
            if manifest[key]["kind"] != "rebuilt_native" or manifest[key]["candidate_sha256"] != sha:
                raise ValueError("Candidate manifest mismatch " + key)
    folder = opts.output / name
    folder.mkdir()
    exe = folder / "control"
    args = [*flags(opts.build), *defines, str(source)]
    for lib in dependencies:
        args.extend(["-L" + str(lib), "-Wl,-rpath," + str(lib), "-Wl,-rpath-link," + str(lib)])
    args += ["-l:_ttnncpp.so", "-ltt_metal", "-ltt_stl", "-ltracy", "-l:libtt-umd.so.0", "-l:libnuma.so.1"]
    if original:
        args += ["-l:libmpi.so.40"]
    args += ["-o", str(exe)]
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "LD_AUDIT", "CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "LIBRARY_PATH"):
        env.pop(key, None)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, dependencies))
    receipt = dict(libraries=identities, compiler_command=args, control_sha256=digest(source))
    (folder / "build.json").write_text(json.dumps(receipt, indent=2))
    with (folder / "build.log").open("w") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
    loaded = subprocess.check_output(["ldd", str(exe)], text=True, env=env)
    (folder / "ldd.txt").write_text(loaded)
    if "not found" in loaded or any(str(libs / k) not in loaded for k in identities):
        raise ValueError("SDK resolution failed")
    return exe, env["LD_LIBRARY_PATH"], libs.parent / "tt-metal"


def run(opts, binary, name, physical=None, *, closed="MATMUL_CONTROL_CLOSED"):
    exe, library_path, sdk = binary
    folder = opts.output / name
    folder.mkdir()
    if physical is None:
        env = os.environ.copy()
        if name.startswith("original"):
            sdk = opts.bundle / "site-packages/pjrt_plugin_tt/tt-metal"
        sdk = pinned_kernel_root(folder, sdk, opts.bundle / "metal-overlay/runtime")
    else:
        from native_engine import launch
        profile, lane, fds = physical
        env = launch.guarded_worker_environment(lane, profile, job=folder)
        if name.startswith("original"):
            sdk = Path(lane["metal_root"])
        else:
            # The installed public launcher resolves a private SFPI toolchain.
            # Retain the candidate's sources, including the actual kernel tree.
            # A system-SFPI control is a different workload.
            sdk = pinned_kernel_root(folder, sdk, Path(lane["metal_root"]) / "runtime")
        jit = {path:digest(sdk / "runtime" / path) for path in BLACKHOLE_JIT}
        if jit != BLACKHOLE_JIT:
            raise ValueError("Hardware SFPI/Blackhole object tuple is incompatible")
        (folder / "jit.json").write_text(json.dumps(jit, indent=2))
    for key in ("LD_PRELOAD", "LD_AUDIT", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH"):
        env.pop(key, None)
    env.update(LD_LIBRARY_PATH=library_path, TT_METAL_RUNTIME_ROOT=str(sdk), TT_METAL_HOME=str(sdk),
               TT_METAL_KERNEL_PATH=str(sdk), TT_METAL_CACHE=str(folder / "cache"),
               XDG_CACHE_HOME=str(folder / "xdg"))
    (folder / "environment.json").write_text(json.dumps({k: v for k, v in env.items() if k in {
        "LD_LIBRARY_PATH","TT_METAL_RUNTIME_ROOT","TT_METAL_KERNEL_PATH","TT_METAL_CACHE",
        "TT_VISIBLE_DEVICES","TT_FINETUNE_PHYSICAL_CARD_INDEX"}}, indent=2))
    if physical is None:
        with (folder / "runtime.log").open("w") as log:
            code = subprocess.run([exe, "--selectors"], cwd=folder, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=180).returncode
    else:
        old = Path.cwd()
        try:
            os.chdir(folder)
            code = launch.supervise([str(exe), "--physical"], environment=env, descriptors=fds, job=folder,
                                    lane=lane, profile=profile)
        finally:
            os.chdir(old)
    if code or closed not in (folder / "runtime.log").read_text(errors="replace"):
        raise RuntimeError(f"Control did not complete cleanly, see {folder}/runtime.log")
    if physical:
        identity = json.loads((folder / "SDK_BUILD_IDENTITY.json").read_text())
        observed = Path(identity["compiler_command"].strip()).resolve(strict=True)
        expected = (Path(lane["metal_root"]) / "runtime/sfpi/compiler/bin/riscv-tt-elf-g++").resolve(strict=True)
        if observed != expected or lane["files"].get(str(observed)) != digest(observed):
            raise ValueError("Actual hardware toolchain differs from the pinned runtime")
    rows = [json.loads(line) for line in (folder / "cases.jsonl").read_text().splitlines()]
    print(name, len(rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("build", "bundle", "manifest", "output"):
        parser.add_argument("--" + flag, type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--original-only", action="store_true")
    opts = parser.parse_args()
    if opts.original_only and opts.physical:
        parser.error("Physical comparison requires both SDKs")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if shutil.disk_usage(opts.output.parent).free < 12 * 1024**3:
        raise RuntimeError("Disk reserve")
    opts.output.mkdir()
    ref = prepare(opts, "original")
    cases = run(opts, ref, "original-selector")
    positives = [r for r in cases if "reference" in r]
    summary = dict(positive=len(positives), sharded_negatives=len(cases)-len(positives),
                   changed_by_reference=sum(x["ordinary"] != x["reference"] for x in positives),
                   capacities=len({x["available_l1"] for x in positives}),
                   variants=sorted({x[k]["variant"] for x in positives for k in ("reference","ordinary")}))
    print(summary, flush=True)
    if summary["capacities"] < 3 or not summary["changed_by_reference"] or summary["sharded_negatives"] != 3:
        raise RuntimeError("Insufficient coverage")
    if opts.original_only:
        return
    candidate = prepare(opts, "rebuilt")
    other = run(opts, candidate, "rebuilt-selector")
    if cases != other:
        raise ValueError("Selector mismatch, see per-request reports")
    summary.update(selectors_equal=True, hardware=[])
    if opts.physical:
        from native_engine import launch
        profile = control_profile()
        with launch.card_lease(profile, retire_persistent=False) as (lane, fds, paths):
            lease = (profile, lane, fds)
            summary.update(device=lane["stable_id"], bdf=lane["bdf"], lease_paths=paths)
            for name, binary in (("original-hardware",ref),("rebuilt-hardware",candidate)):
                rows = run(opts,binary,name,lease)
                if len(rows) != 6:
                    raise RuntimeError("Incomplete device comparison")
                if name == "original-hardware":
                    expected = rows
                    continue
                for r, c in zip(expected,rows,strict=True):
                    a = r.pop("us_per_call")
                    b = c.pop("us_per_call")
                    if r != c:
                        raise RuntimeError("Physical, selector or execution contract mismatch")
                    filename = r["file"]
                    raw = (opts.output/"original-hardware"/filename).read_bytes()
                    if len(raw)!=512*1024*2 or raw != (opts.output/name/filename).read_bytes():
                        raise RuntimeError("Bitwise mismatch " + filename)
                    if r["reference"] and raw != (opts.output/name/"0-reference.bf16").read_bytes():
                        raise RuntimeError("Reference schedule changed the DRAM result on L1")
                    summary["hardware"].append(dict(file=filename,bytes=len(raw),exact=True,
                        original_median_us=statistics.median(a),rebuilt_median_us=statistics.median(b),
                        ratio=statistics.median(b)/statistics.median(a)))
    (opts.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
