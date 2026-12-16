"""Build the two TTMLIR operation bindings and the six mutually exclusive worker roles.

Only the input lock, upstream wheel closure, local sources and a completed
clean SDK build participate. A release receipt is a separate sealing step.
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from build import HERE, check, run, sha

ROOT = HERE.parents[1]
TOOLS = ROOT / "tools/sdk_deferred_resources"
RESOURCES = ROOT / "staged-public-source/tt_finetune/_resources"
sys.path.insert(0, str(TOOLS))
from build_ttmlir_matmul_check import table_block, pin, run_differential
from check_ttmlir_submission import build as compile_bindings


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")


def schema(inputs, folder, pins):
    src = folder / "ttmlir"
    tools = folder / "flatc"
    for path in (src, tools):
        path.mkdir()
        run("tar", "--no-same-owner", "-xf", inputs / (path.name + ".tar.zst"), "-C", path)
    generic = read(TOOLS / "ttmlir-source-contract.json")
    matmul = read(TOOLS / "ttmlir-matmul-source-contract.json")
    if not pins["revision"] == generic["commit"] == matmul["upstream_commit"]:
        raise ValueError("Different TTMLIR source contracts")
    for entries, patch in [([generic], "ttmlir-generic-bindings"), (matmul["changes"], "ttmlir-matmul")]:
        for row in entries:
            check(src / row["path"], row["original_sha256"])
        patch_command = ["git", "apply", str(TOOLS / (patch + ".patch"))]
        run(*patch_command, cwd=src)
        for row in entries:
            check(src / row["path"], row["patched_sha256"])
    flatc = tools / "bin/flatc"
    check(flatc, pins["flatc_sha256"])
    generated = folder / "generated/include"
    output = generated / "ttmlir/Target"
    base = src / "include/ttmlir/Target"
    for kind, files in (("TTMetal", ["types", "command", "program", "binary"]),
                        ("TTNN/operations", ["matmul"])):
        dest = output / kind
        dest.mkdir(parents=True)
        for stem in files:
            schema_command = [str(flatc), "-I", str(src / "include"), "--bfbs-gen-embed", "--cpp", "--cpp-std",
                "c++17", "--scoped-enums", "--warnings-as-errors", "--keep-prefix",
                "--gen-name-strings", "--gen-object-api", "-o", str(dest), str(base / kind / (stem + ".fbs"))]
            run(*schema_command, cwd=base / kind)
            if kind == "TTMetal":
                run(sys.executable, src / "tools/scripts/sha256-include-gen.py", "tt::target::ttmetal",
                    stem + "_bfbs_schema_hash", dest / (stem + "_bfbs_generated.h"),
                    dest / (stem + "_bfbs_hash_generated.h"))
    header = output / "TTNN/operations/matmul_generated.h"
    check(header, pins["generated_header_sha256"])
    baseline = ROOT / matmul["qualified_schema"]["relative_to_engine"]
    check(baseline, matmul["qualified_schema"]["sha256"])
    proofs = []
    for op in ("MatmulOp", "LinearOp"):
        if table_block(header.read_text(), op) != table_block(baseline.read_text(), op):
            raise ValueError("TTMLIR schema mismatch for " + op)
        value = table_block(header.read_text(), op).encode()
        proofs.append(dict(table=op, class_and_builders_byte_identical=True, sha256=hashlib.sha256(value).hexdigest()))
    return (generated, src / generic["path"], baseline, header, patch_command, schema_command, proofs)


def libraries(inputs, work, folder, donor):
    lib = folder / "runtime/lib64"
    lib.mkdir(parents=True)
    patch = folder / "patchelf"
    wheel, = inputs.glob("patchelf-*.whl")
    with zipfile.ZipFile(wheel) as z:
        exe, = (s for s in z.namelist() if s.endswith("/patchelf"))
        patch.write_bytes(z.read(exe))
        patch.chmod(0o755)
    sdk = work / "build"
    source = {"libtt_metal.so": "tt_metal/libtt_metal.so", "libtt_stl.so": "tt_stl/libtt_stl.so",
              "_ttnncpp.so": "ttnn/_ttnncpp.so", "_ttnn.so": "ttnn/_ttnn.so",
              "libtt-umd.so.0": "tt_metal/third_party/umd/lib/libtt-umd.so.0.0",
              "libtracy.so": "lib/libtracy.so.0.13.3"}
    manifest = {}
    for name, path in source.items():
        original = sdk / path
        target = lib / name
        shutil.copyfile(original, target)
        run(patch, "--set-rpath", "$ORIGIN:$ORIGIN/../../../compat:$ORIGIN/../../../site-packages/pjrt_plugin_tt.libs", target)
        manifest[name] = dict(candidate=str(target), candidate_sha256=sha(target),
                              built=path, original_sha256=sha(original))
    # Preserve the exact loader filenames. The worker checks the realpath
    # of the UMD SONAME, including its final .0, on entry.
    for alias, name in (("libtt-umd.so", "libtt-umd.so.0"), ("libtt-umd.so.0.0", "libtt-umd.so.0"),
                        ("libtracy.so.0.13.3", "libtracy.so")):
        (lib / alias).hardlink_to(lib / name)
    vendor = donor / "site-packages/pjrt_plugin_tt"
    for target, original in (("libfmt.so.11","libfmt.so.11"), ("libatomic.so.1","libatomic.so.1"),
                             ("libprotobuf.so.32","libprotobuf.so.32.0.12")):
        shutil.copyfile(vendor / "lib64" / original, lib / target)
    write(folder / "libraries.json", manifest)
    return lib, vendor


def bind(work, folder, vendor, lib, generated, generic, baseline_schema, header, patch_command, schema_command, proofs):
    roots = dict(common=RESOURCES / "native_runtime/source/dense-performance-campaign-20261027-001/runtime-workspace-repair-source-001",
                 tools=TOOLS, metal=work / "tt-metal", toolchain=folder / "flatc",
                 ttmlir=folder / "ttmlir", schema=generated, schema_metal=generated)
    argv = [shutil.which("g++"), "-mtls-dialect=gnu"]
    for arg in read(HERE / "bindings.json"):
        if arg.startswith("-"):
            argv.append(arg)
        else:
            name, rel = arg.split("/", 1)
            argv.append(str(roots[name] / rel))
    donor = vendor.parents[1]
    baseline = vendor / "lib64/libTTMLIRRuntime.so"
    check(baseline, read(TOOLS / "ttmlir-source-contract.json")["baseline_runtime_sha256"])
    module = folder / "module"
    flags = argv
    argv = []
    for path in (lib, vendor / "lib64", donor / "compat", vendor.parent / "pjrt_plugin_tt.libs"):
        argv.extend(["-L" + str(path), "-Wl,-rpath," + str(path), "-Wl,-rpath-link," + str(path)])
    argv.extend(["-l:_ttnncpp.so", "-ltt_metal", "-ltt_stl", "-l:libtt-umd.so.0",
                 "-l:libfmt.so.11", "-l:libmpi.so.40", "-l:libnuma.so.1", "-l:libTTMLIRRuntime.so",
                 str(Path(sys.base_prefix) / "lib/libpython3.12.so.1.0"),
                 "-Wl,-rpath," + str(Path(sys.base_prefix) / "lib"), "-ltracy"])
    inputs = folder / "inputs"
    inputs.mkdir()
    (inputs / "source").symlink_to(folder / "ttmlir")
    for name in ("ttmlir-matmul-source-contract.json", "ttmlir_matmul_bindings.cpp"):
        shutil.copyfile(TOOLS / name, inputs / name)
    comparison = inputs / "restored_matmul.cpp"
    code = (folder / "ttmlir/runtime/lib/ttnn/operations/matmul/matmul.cpp").read_text()
    namespace = "namespace tt::runtime::ttnn::operations::matmul {"
    if code.count(namespace) != 1:
        raise ValueError("Unexpected TTMLIR matmul namespace")
    comparison.write_text(code.replace(namespace, namespace.replace("matmul", "matmul_restored")))
    args = argparse.Namespace(recipe=HERE / "bindings.json", flatc=folder / "flatc/bin/flatc",
                              qualified_schema=baseline_schema)
    private = roots["common"] / "device-headers-002/include/ttmlir/Target/TTNN/types_generated.h"
    recipe = dict(headers=[pin(private)])
    run_differential(args, recipe, folder, inputs, roots["metal"], lib / "_ttnncpp.so",
                     vendor / "lib64", read(folder / "libraries.json"), flags, argv,
                     comparison, generated, header, patch_command, schema_command, proofs)
    compile_bindings(folder / "RESULT.json", generic, module)
    return module


def controllers(folder, module):
    call = (sys.executable, "-B")
    resident = (*call, TOOLS / "build_pending_controller.py", module)
    pjrt = (*call, TOOLS / "build_pjrt_control.py", module, folder / "libraries.json")
    run(*resident, folder / "physical")
    reuse = ("--collect", "--reuse", folder / "physical")
    jobs = [(*resident, folder / "mock", *reuse), (*resident, folder / "demand", *reuse, "--demand"),
            (*pjrt, folder / "pjrt-mock"), (*pjrt, folder / "pjrt-training", "--planned"),
            (*pjrt, folder / "pjrt-component", "--physical"),
            (*call, TOOLS / "build_indexed_packer.py", ROOT, folder / "pack-intervals")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for f in [pool.submit(run, *cmd) for cmd in jobs]:
            f.result()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    work = args.work.resolve(strict=True)
    inputs = args.inputs.resolve(strict=True)
    lock = read(HERE / "inputs.json")
    for name, expected in lock["files"].items():
        check(inputs / name, expected)
    for name, expected in lock["tools"].items():
        check(shutil.which(name) or name, expected)
    result = read(work / "native-build.json")
    check(HERE / "inputs.json", result["inputs"])
    for key, expected in result["outputs"].items():
        check(work / "build" / key, expected)
    donor = work / "upstream" / read(TOOLS / "ttmlir-source-contract.json")["sdk_bundle"]
    folder = args.output.resolve()
    folder.mkdir()
    spec = schema(inputs, folder, lock["ttmlir"])
    lib, vendor = libraries(inputs, work, folder, donor)
    module = bind(work, folder, vendor, lib, *spec)
    controllers(folder, module)


if __name__ == "__main__":
    main()
