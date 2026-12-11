"""Incrementally build an isolated PJRT candidate; never replace shipped files.

Run inside the existing compatible TT-MLIR build image with the original build
tree read-only and an empty output directory writable. Only one translation
unit and a copy of its archive are rebuilt. No CMake regeneration is needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--libraries", type=Path, required=True)
    parser.add_argument("--extra-include", type=Path, action="append", default=[])
    args = parser.parse_args()
    build, out, libs = (p.resolve() for p in (args.build, args.output, args.libraries))
    if any(out.iterdir()):
        parser.error("candidate output directory must be empty")
    entries = json.loads((build/"compile_commands.json").read_text())
    entry = next(e for e in entries if e["file"].endswith("/module_builder/module_builder.cc"))
    command = shlex.split(entry["command"])
    command.extend("-I"+str(path.resolve()) for path in args.extra_include)
    obj = out/"module_builder.cc.o"
    command[command.index("-o")+1] = str(obj)
    subprocess.run(command, cwd=build, check=True)
    api = out/"libTTPJRTApi.a"
    shutil.copy2(build/"pjrt_implementation/src/api/libTTPJRTApi.a", api)
    subprocess.run(["ar", "r", str(api), str(obj)], check=True)
    source = Path(entry["file"])
    root = source.parents[4]
    plugin = out/"pjrt_plugin_tt.so"
    link = ["clang++", "-shared", "-Wl,--no-undefined", "-Wl,-rpath,$ORIGIN/lib64",
            "-o", str(plugin),
            str(build/"pjrt_implementation/src/CMakeFiles/TTPJRTTTDylib.dir/dylib_entry_point.cc.o"),
            str(build/"pjrt_implementation/src/libTTPJRTBindings.a"), str(api), "-ldl",
            str(libs/"libprotobuf.so.32"), str(libs/"libTTMLIRCompiler.so"),
            str(libs/"libTTMLIRRuntime.so"),
            str(build/"pjrt_implementation/src/utils/libTTPJRTUtils.a"),
            str(root/"third_party/loguru/src/loguru-install/lib/libloguru.a")]
    subprocess.run(link, check=True)
    (out/"build_evidence.json").write_text(json.dumps(dict(
        source=str(source), source_sha256=sha(source), plugin_sha256=sha(plugin),
        compiler_sha256=sha(libs/"libTTMLIRCompiler.so"),
        compile_command=command, link_command=link,
        scope="isolated_candidate_not_installed"), indent=2)+"\n")


if __name__ == "__main__":
    main()
