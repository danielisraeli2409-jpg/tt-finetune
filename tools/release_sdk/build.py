"""Build the modified Metal and TTNN from source in an empty offline build root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wheel_release"))
import runtime_resolver


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Build identity mismatch for {path}")


def run(*args, cwd=None):
    print("+", *args, flush=True)
    subprocess.run(args, check=True, cwd=cwd)


def guard(work, phase, *args):
    run(sys.executable, "-B", HERE / "guard.py", phase, "--", *args, cwd=work)


def allocator_inputs(source, *, apply=False):
    relative = "tt_metal/impl/allocator/allocator.cpp"
    cpp = source/relative
    delta = HERE/"physical-bank-extent.patch"
    if apply:
        check(cpp, "6f4e732d4f222a0ce91b7844ffa61fe3a5f2350914b6d6149b8253d99cd755d2")
        run("git", "apply", "--check", delta, cwd=source)
        run("git", "apply", delta, cwd=source)
    check(cpp, "27d6f1561b84f4463ec49cfe7a276ccbcea8b41e4988abc99d4df7219c6474c1")
    storage = HERE / "worker-l1-domain.patch"
    touched = {
        "tt_metal/impl/graph/worker_resource_scope.hpp": (
            "2488257b200bc6adfc23e97ed229493e953d91482e041c27ab3f930db2d83ec6",
            "69430bd671ac0172bd33797c7f3b04576454c11be3db82c30faf5056114b3521"),
        "tt_metal/impl/graph/graph_tracking.cpp": (
            "19483d462929e37a91f2d841f0e3c217096bea6861e293f73ac92ba9e60d4c65",
            "2a8f5b3e4af0607c410a1a699453c78a5081080fe4ed949b638c4f45ce98f6d2"),
        "tt_metal/distributed/mesh_device.cpp": (
            "1b2e0cdaef965ba2bcf52135d0e5d4b75c94bcbac27bfbb3963f6c047dceda05",
            "db2675f73032b1685c5904efa33c4e5bdda1f761d0e7d64ec089e636cb393d95"),
    }
    placement = HERE / "exact-placement.patch"
    touched.update({
        "tt_metal/impl/allocator/algorithms/free_list_opt.cpp": (
            "d7a73f936f4533f315bf40fecbb7f886e22d60eac59751fe09837f02c3c65b72",
            "fa8f856d39c03e4059e7fc7d2488affec3dd620e0f1f81ac9268295d72a2d45f"),
        "tt_metal/impl/allocator/bank_manager.cpp": (
            "e467f45ad56cc42a88a4277c24183612fec7d23687ef7d10cc6ea81aed217799",
            "5c1438fa6bf47a636c1437111acc47ca519dbd2cf5d0905520dc64dc7585d621"),
    })
    if apply:
        for name, (before, _) in touched.items():
            check(source/name, before)
        for patch in (storage, placement):
            run("git", "apply", "--check", patch, cwd=source)
            run("git", "apply", patch, cwd=source)
    for name, (_, after) in touched.items():
        check(source/name, after)
    return {"patch":sha(delta),relative:sha(cpp),"worker_domain":sha(storage),"exact_placement":sha(placement),
            **{name:sha(source/name) for name in touched}}


def donor(inputs, work):
    """Only the pinned, unmodified vendor archives can supply the plugin and compiler."""
    lock = json.loads((HERE.parent / "wheel_release/sdk-wheels.json").read_text())
    files = {}
    for name, row in lock["packages"].items():
        wheel = inputs / "sdk-wheels" / row["filename"]
        check(wheel, row["sha256"])
        files[name.replace("-", "_")] = wheel
    with zipfile.ZipFile(files["tt_finetune_runtime"]) as z:
        manifest = json.loads(z.read("tt_finetune_runtime/_manifest.json"))

    def opener(part):
        with zipfile.ZipFile(files[part["package"]]) as archive:
            return archive.open(f"{part['package']}/{part['resource']}")
    return runtime_resolver.ensure_bundle(manifest, lock["bundle_id"],
                                          cache_base=work / "upstream", opener=opener)


def prepare(inputs, work, pins):
    # Sources and all archives are verified before invoking build tools.
    for name in ("tt-metal", "cpm", "tracy", "tt-cluster-descriptors", "umd"):
        parent = work
        if name == "cpm":
            parent = work / "cpm"
            parent.mkdir()
        elif name != "tt-metal":
            parent = work / "tt-metal/tt_metal/third_party"
        run("tar", "--no-same-owner", "-xf", inputs / f"{name}.tar.zst", "-C", parent)
    run("tar", "--no-same-owner", "-xf", inputs / "elf-deps.tar.zst", "-C", work / "cpm")
    run("git", "apply", inputs / "UMD-MODES43.patch",
        cwd=work / "tt-metal/tt_metal/third_party/umd")
    gcc = work / "gcc14"
    gcc.mkdir()
    for name in sorted(pins["files"]):
        if name.endswith(".deb"):
            content = subprocess.check_output(["ar", "p", inputs / name, "data.tar.xz"])
            subprocess.run(["tar", "-xJf", "-"], input=content, cwd=gcc, check=True)
    mpi = work / "mpi"
    (mpi / "downloads").mkdir(parents=True)
    run("tar", "--no-same-owner", "-xf", inputs / "openmpi-5.0.7.tar.bz2", "-C", mpi / "downloads")
    guard(mpi, "configure", "downloads/openmpi-5.0.7/configure",
          f"--prefix={mpi}/prefix", *pins["mpi_configure"])
    guard(mpi, "headers", "make", "-C", "ompi/include", "mpi_portable_platform.h", "mpi-ext.h")
    for name, item in pins["mpi"].items():
        src = mpi / item["source"]
        check(src, item["sha256"])
        out = mpi / "prefix/include" / name
        out.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, out)


def configure(work, upstream, pins, inputs):
    source = work / "tt-metal"
    cache = work / "cpm"
    # git archive exports an empty describe string for the untagged SDK.
    version = source / "cmake/version.cmake"
    lines = version.read_text()
    if 'set(fallbackVersion "")' in lines:
        version.write_text(lines.replace('set(fallbackVersion "")',
            'set(fallbackVersion "0.0-alpha0-1-g' + pins["metal"][:8] + '")'))
    for patch in ("blake3_install_dir", "protobuf_noreturn", "range-v3", "xtl", "xtensor",
                  "xtensor-blas", "cadical_vivify_include_tuple", "capnproto_capture_this",
                  "capnproto_pthread"):
        run("git", "apply", "--reverse", "--check", source / "third_party" / (patch + ".patch"),
            cwd=cache / pins["cpm"][patch.split("_")[0]]["path"])
    gcc = work / "gcc14/usr/lib/gcc/x86_64-linux-gnu/14"
    if not (gcc / "crtbegin.o").is_file():
        raise ValueError("Missing GCC development inputs")
    # The host libm may default to sqrtf@GLIBC_2.43. Resolve the existing
    # numerical objects against the target ABI at link time, never by editing
    # version tags or packaging glibc. Only the resulting NEEDED name travels.
    libm = inputs / "glibc-2.39/libm.so"
    link = f"-L{libm.parent} -Wl,-rpath-link,{upstream}/site-packages/pjrt_plugin_tt.libs"
    # CPM hashes some absolute patch paths. Reuse already patched, locked sources by name.
    local = [f"-DCPM_{key}_SOURCE={cache / value['path']}" for key, value in pins["cpm"].items()
             if key in {"blake3", "protobuf", "capnproto"}]
    # CaDiCaL is DOWNLOAD_ONLY. Its source is prepatched like the other packages.
    local.append(f"-Dcadical_SOURCE_DIR={cache / pins['cpm']['cadical']['path']}")
    opts = [
        f"-DCMAKE_TOOLCHAIN_FILE={source}/cmake/x86_64-linux-clang-20-libstdcpp-toolchain.cmake",
        "-DCMAKE_BUILD_TYPE=Release", f"-DPython_EXECUTABLE={sys.executable}",
        f"-DPython3_EXECUTABLE={sys.executable}", "-DTT_METAL_BUILD_TESTS=OFF",
        "-DTTNN_BUILD_TESTS=OFF", "-DBUILD_PROGRAMMING_EXAMPLES=OFF", "-DBUILD_TT_TRAIN=OFF",
        "-DTT_UNITY_BUILDS=OFF", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DENABLE_CCACHE=OFF",
        f"-DCPM_SOURCE_CACHE={cache}", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        f"-DCMAKE_INSTALL_PREFIX={work}/install", f"-DMPI_C_HEADER_DIR={work}/mpi/prefix/include",
        "-DMPI_C_LIB_NAMES=tt_pinned_mpi", f"-DMPI_tt_pinned_mpi_LIBRARY={upstream}/compat/libmpi.so.40",
        f"-DCMAKE_EXE_LINKER_FLAGS={link}", f"-DCMAKE_SHARED_LINKER_FLAGS={link}",
        f"-DCMAKE_CXX_COMPILER_ARG1=--gcc-install-dir={gcc}",
        f"-DCMAKE_C_COMPILER_ARG1=--gcc-install-dir={gcc}", "-DTT_USE_SYSTEM_SFPI=ON",
        "-DENABLE_TRACY=OFF", "-DTT_ENABLE_LIGHT_METAL_TRACE=ON", "-DENABLE_DISTRIBUTED=ON",
        "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON",
    ]
    guard(work, "configure", "cmake", "-S", source, "-B", work / "build", "-G", "Ninja", *opts, *local)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if sys.version_info[:2] != (3, 12) or not 1 <= args.jobs <= 14:
        ap.error("use CPython 3.12 and 1 to 14 jobs")
    inputs, work = args.inputs.resolve(strict=True), args.work.resolve()
    pins = json.loads((HERE / "inputs.json").read_text())
    for key, expected in pins["files"].items():
        check(inputs / key, expected)
    for key, expected in pins["tools"].items():
        check(shutil.which(key) or key, expected)
    work.mkdir()
    upstream = donor(inputs, work)
    prepare(inputs, work, pins)
    allocator = allocator_inputs(work/"tt-metal", apply=True)
    configure(work, upstream, pins, inputs)
    guard(work, "build", "cmake", "--build", work / "build", "--target",
          "tt_metal", "ttnncpp", "ttnn", "--parallel", str(args.jobs))
    libs = ("tt_metal/libtt_metal.so", "ttnn/_ttnncpp.so", "ttnn/_ttnn.so")
    versions = subprocess.check_output(["readelf","--dyn-syms","--wide",work/"build"/libs[1]],text=True)
    for name in ("sqrtf", "tgammaf"):
        imports = [line for line in versions.splitlines() if " UND " in line and f" {name}@" in line]
        if not imports or not all(f" {name}@GLIBC_2.2.5 " in line for line in imports):
            raise ValueError("Unverified target libm ABI " + name)
    result = dict(inputs=sha(HERE / "inputs.json"), sdk=pins["metal"], allocator=allocator,
                  outputs={lib:sha(work / "build" / lib) for lib in libs})
    (work / "native-build.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
