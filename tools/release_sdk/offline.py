"""Rebuild the SDK and coordinated wheelhouse from a fresh checkout without a device."""
import argparse
from hashlib import file_digest
import json
import os
import fcntl
import errno
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PYTHON = "/python/bin/python3.12"


def pin(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def verify_directory(root, expected):
    """Bind exactly the inputs available to the isolated build, including package metadata."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected a real archive directory: {root}")
    actual = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"External or nonregular input: {path}")
        if path.is_file():
            actual[path.relative_to(root).as_posix()] = pin(path)
    if actual != expected:
        changed = sorted(name for name in set(expected) | set(actual)
                         if actual.get(name) != expected.get(name))
        raise ValueError(f"Unverified source or wheel inputs in {root}: {changed}")


def copy_input(source, target):
    # The release must retain usable inputs after all development files disappear.
    with open(source, "rb") as src, open(target, "xb") as dst:
        try:
            fcntl.ioctl(dst, 0x40049409, src.fileno())  # FICLONE
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.ENOTTY, errno.EOPNOTSUPP, errno.EINVAL):
                raise
            shutil.copyfileobj(src, dst)
    shutil.copymode(source, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "dependencies", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--jobs", type=int, default=4, choices=range(1,15))
    args = parser.parse_args()
    out = args.output
    if sys.version_info[:2] != (3,12):
        parser.error("CPython 3.12 is required")
    if out.exists() or any(out.is_relative_to(p) for p in (ROOT, args.inputs, args.dependencies)):
        parser.error("Choose a fresh build directory outside the source and input trees")
    if shutil.disk_usage(out.parent).free < 32 * 1024**3:
        parser.error("32 GiB free required for isolated compilation and packaging")
    lock = ROOT / "tools/release_sdk/distribution-inputs.json"
    inputs = json.loads(lock.read_bytes())
    verify_directory(args.inputs, inputs["inputs"])
    verify_directory(args.dependencies, inputs["dependencies"])
    git = ["git", "-C", ROOT]
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--"],check=True)
    commit = subprocess.check_output([*git,"rev-parse","HEAD"],text=True).strip()
    out.mkdir(mode=0o700)
    for name in ("logs","home"):
        (out/name).mkdir(mode=0o700)
    subprocess.run([*git, "bundle", "create", out/"engine.bundle", "HEAD"],check=True)
    sfpi = "/opt/tenstorrent/sfpi"
    prefix = Path(sys.base_prefix).resolve()
    env = {"PATH":"/python/bin:/usr/bin:/bin","HOME":"/work/home","USER":"builder",
           "LANG":"C.UTF-8","PYTHONDONTWRITEBYTECODE":"1","SOURCE_DATE_EPOCH":"1797116400"}
    command = ["bwrap","--die-with-parent","--unshare-net","--unshare-pid","--unshare-ipc",
               "--proc","/proc","--dev","/dev","--tmpfs","/tmp","--dir","/var",
               "--symlink","/tmp","/var/tmp","--bind",out,"/work","--chdir","/work","--clearenv"]
    for path in ("/usr","/sys","/etc",sfpi):
        command.extend(["--ro-bind",path,path])
    for link in ("bin","sbin","lib","lib64"):
        command.extend(["--symlink","usr/"+link,"/"+link])
    for path, mount in ((prefix,"/python"), (args.inputs,"/inputs"), (args.dependencies,"/deps")):
        command.extend(["--ro-bind",path,mount])
    for name,value in env.items():
        command.extend(["--setenv",name,value])

    def run(stage,*argv):
        print(stage,flush=True)
        with (out/"logs"/(stage+".stdout")).open("xb") as log:
            subprocess.run([*command,"--",*argv],check=True,stdout=log,stderr=subprocess.STDOUT)

    run("clone","git","clone","--no-checkout","/work/engine.bundle","/work/tree")
    run("checkout","git","-C","/work/tree","checkout","--detach",commit)
    command += ["--ro-bind",out/"tree","/src"]
    sdk = "/src/tools/release_sdk/"
    def build(name,script,*argv):
        run(name,PYTHON,"-B",sdk+"guard.py",name,"--",PYTHON,"-B",script,*argv)
    build("sdk",sdk+"build.py","/inputs","/work/source","--jobs",str(args.jobs))
    build("roles",sdk+"runtime.py","/inputs","/work/source","/work/roles")
    build("seal",sdk+"seal.py","/work/source","/work/roles","/work/sealed","--portable-inputs","/inputs")
    build("wheels","/src/tools/wheel_release/build_release.py","assemble","--revision","HEAD",
          "--sdk-wheelhouse","/inputs/sdk-wheels","--deferred-sdk","/work/sealed",
          "--host-abi","/inputs/base-host-abi.json","--dependencies","/deps",
          "--work","/work/wheel-build","--output","/work/product/wheelhouse")
    product = out/"product"
    manifest = json.loads((product/"WHEEL_BUILD.json").read_bytes())
    if manifest["canonical_commit"] != commit or manifest["prebuilt_host_reused"]:
        raise RuntimeError("Build provenance changed")
    for wheel in manifest["wheels"].values():
        if pin(product/"wheelhouse"/wheel["filename"]) != wheel["sha256"]:
            raise RuntimeError("Product hash changed")
    archive = product / "build-inputs" / "source-kit"
    shutil.copytree(args.inputs, archive, copy_function=copy_input, symlinks=True)
    verify_directory(archive, inputs["inputs"])
    verify_directory(product/"dependencies", inputs["dependencies"])
    if pin(out/"tree/tools/release_sdk/distribution-inputs.json") != pin(lock):
        raise RuntimeError("Source kit lock changed during build")
    record = dict(commit=commit,source_bundle=pin(out/"engine.bundle"),
                  distribution_inputs=pin(lock),
                  manifest=pin(product/"WHEEL_BUILD.json"),native_build=pin(out/"source/native-build.json"),
                  toolchain_lock=pin(out/"tree/tools/release_sdk/inputs.json"),
                  phases={name:json.loads((out/"logs"/(name+".json")).read_bytes())
                          for name in ("sdk","roles","seal","wheels")})
    (product/"OFFLINE_BUILD.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    os.umask(0o022)
    main()
