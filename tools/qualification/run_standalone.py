#!/usr/bin/env python3
"""Run installed TT-Finetune in a separate filesystem and cache namespace."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys


LEASE_SCHEMA = "tt-finetune-registered-lease-namespace-v1"
PROFILE_SCHEMA = "tt-finetune-native-launch-profile-v1"
MASKED_LEGACY_ITEMS = ("card-0", "card-1", "PARALLEL_OWNERSHIP_001.json",
                       "INPUT_EQUIVALENCE_HOST_001.json")


def guarded_path(record, *, directory=False):
    path = Path(record["path"])
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if (not path.is_absolute() or path.resolve(strict=True) != path
            or not expected(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o022
            or info.st_ino != record["identity"]["inode"]
            or os.statvfs(path).f_fsid != record["identity"]["filesystem_id"]):
        raise ValueError(f"Original guard identity differs: {path}")
    return path


def legacy_lease_mounts(receipt_path, state, *, register):
    receipt = json.loads(receipt_path.read_bytes())
    machine_id = Path("/etc/machine-id").read_text().strip().lower()
    expected_host = dict(machine_id_sha256=hashlib.sha256(machine_id.encode()).hexdigest(),
                         uid=os.getuid())
    if receipt["schema"] != LEASE_SCHEMA or receipt["host"] != expected_host:
        raise ValueError("Guard receipt is not registered to this workstation and user")
    source_reset = guarded_path(receipt["namespace"]["global_lock"])
    source_state = guarded_path(receipt["namespace"]["lock_state"], directory=True)
    if not receipt["devices"]:
        raise ValueError("Legacy guard receipt has no physical-card mappings")
    reset_alias = Path("/release-guards/shared-reset.lock")
    state_alias = Path("/release-guards/shared")
    mounts = ["--dir", "/release-guards",
              "--bind", str(source_reset), str(reset_alias),
              "--bind", str(source_state), str(state_alias)]
    devices = []
    for lane in receipt["devices"].values():
        index = lane["index"]
        card = guarded_path(lane["card_lock"])
        if card != source_state / f"card-{index}.lock":
            raise ValueError("Legacy card guard does not belong to its lock directory")
        stable_id = lane["stable_id"]
        device = (Path("/dev/tenstorrent/by-id") / stable_id).resolve(strict=True)
        devices.append(dict(index=index, bdf=lane["bdf"], device=str(device),
                            stable_id=stable_id, minimum_link_width=lane["minimum_link_width"]))
    for name in MASKED_LEGACY_ITEMS:
        source = source_state / name
        target = str(state_alias / name)
        if source.is_dir():
            mounts.extend(["--tmpfs", target])
        elif source.is_file():
            mounts.extend(["--ro-bind", "/dev/null", target])

    # Keep active-service markers and submit locks visible to the guard, and
    # hide old per-session assets. Idle registration must already have succeeded
    # for an acceptance invocation to use these guards.
    service_root = source_state / "native-services"
    for lane in devices:
        sessions = service_root / f"card-{lane['index']}" / "sessions"
        if sessions.is_dir():
            for previous in sorted(sessions.iterdir()):
                if not previous.is_dir():
                    raise ValueError(f"Unexpected legacy session entry: {previous}")
                alias = state_alias / previous.relative_to(source_state)
                mounts.extend(["--tmpfs", str(alias)])
    profile = state / "guard-bridge-profile.json"
    registered = state / "tt-finetune/native/lease-namespaces" / (
        expected_host["machine_id_sha256"] + ".json")
    if register:
        document = dict(schema=PROFILE_SCHEMA, global_lock=str(reset_alias),
                        lock_state=str(state_alias), minimum_host_headroom_gib=10,
                        devices=sorted(devices, key=lambda lane: lane["index"]))
        with profile.open("w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2)
            stream.write("\n")
    elif not registered.is_file():
        raise ValueError("Register the existing hardware guards at an idle boundary first")
    return mounts, profile


def disjoint_directories(paths):
    for position, path in enumerate(paths):
        if not path.is_dir():
            raise ValueError(f"Standalone mount is not a directory: {path}")
        for other in paths[position + 1:]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                raise ValueError(f"Standalone mounts must be disjoint: {path}, {other}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True,
                        help="Dedicated writable directory for one acceptance invocation")
    parser.add_argument("--inputs", type=Path,
                        help="Dedicated read-only tree containing only explicitly staged model/data inputs")
    parser.add_argument("--hf-input-cache", type=Path,
                        help="Explicit offline Hugging Face hub cache underneath --inputs")
    parser.add_argument("--state", type=Path,
                        help="Shared acceptance XDG state directory for workstation leases")
    parser.add_argument("--legacy-receipt", type=Path,
                        help="Verified local legacy hardware lease registration")
    parser.add_argument("--register-guards", action="store_true",
                        help="Register existing guards with the installed library while both cards are idle")
    parser.add_argument("--physical-card", help="Expose only this registered Blackhole stable ID")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if bool(args.state) != bool(args.legacy_receipt):
        parser.error("--state and --legacy-receipt must be provided together")
    if args.register_guards and (not args.legacy_receipt or args.command):
        parser.error("--register-guards requires --legacy-receipt and takes no command")
    if args.physical_card and (not args.legacy_receipt or args.register_guards):
        parser.error("--physical-card requires an ordinary registered hardware invocation")
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not args.register_guards and not command:
        parser.error("provide the installed command after --")

    os.umask(0o077)
    venv = args.venv.resolve(strict=True)
    python = venv / "bin/python"
    configuration = venv / "pyvenv.cfg"
    if not configuration.is_file():
        parser.error("--venv must point to the pip-installed environment")
    settings = dict(line.split(" = ", 1) for line in configuration.read_text().splitlines()
                    if " = " in line)
    if settings.get("include-system-site-packages", "").lower() != "false":
        parser.error("the acceptance venv must exclude system site-packages")
    interpreter_bin = Path(settings["home"])
    if interpreter_bin.resolve(strict=True) != interpreter_bin:
        parser.error("create the acceptance venv with the resolved absolute Python executable")
    interpreter = interpreter_bin.parent
    for binary in ("python", "python3", f"python{settings['version'].rsplit('.', 1)[0]}"):
        target = (venv / "bin" / binary).resolve(strict=True)
        if not (target.is_relative_to(venv) or target.is_relative_to(interpreter)):
            parser.error("create the acceptance venv with the resolved absolute Python executable")
    case = args.case.resolve()
    case.mkdir(parents=True, exist_ok=True)
    inputs = args.inputs.resolve(strict=True) if args.inputs else None
    hf_cache = args.hf_input_cache.resolve(strict=True) if args.hf_input_cache else None
    if hf_cache is not None and (inputs is None or not hf_cache.is_relative_to(inputs)
                                 or not hf_cache.is_dir()):
        parser.error("--hf-input-cache must be a directory inside the read-only --inputs mount")
    state = args.state.resolve() if args.state else case / "state"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    disjoint_directories([path for path in
                          (venv, case, inputs, args.state and state, interpreter)
                          if path is not None])

    scratch = {name: case / name for name in ("home", "cache", "config", "tmp", "work")}
    for path in scratch.values():
        path.mkdir(mode=0o700, exist_ok=True)
    bwrap = shutil.which("bwrap", path="/usr/bin:/bin")
    if bwrap is None:
        raise RuntimeError("Standalone validation requires system bubblewrap")
    options = [bwrap, "--unshare-user", "--unshare-net", "--new-session", "--die-with-parent",
               "--tmpfs", "/", "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
               "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--dev", "/dev", "--tmpfs", "/dev/shm", "--proc", "/proc",
               "--ro-bind", "/sys", "/sys", "--tmpfs", "/run", "--dir", "/var",
               "--symlink", "../run/lock", "/var/lock", "--dir", "/run/lock",
               "--symlink", str(scratch["tmp"]), "/tmp",
               "--symlink", str(scratch["tmp"]), "/var/tmp",
               "--ro-bind", str(venv), str(venv), "--bind", str(case), str(case)]
    if not interpreter.is_relative_to("/usr"):
        options.extend(["--ro-bind", str(interpreter), str(interpreter)])
    if inputs:
        options.extend(["--ro-bind", str(inputs), str(inputs)])
    if args.state:
        options.extend(["--bind", str(state), str(state)])
    if args.legacy_receipt:
        guard_options, bridge = legacy_lease_mounts(args.legacy_receipt.resolve(strict=True),
                                                   state, register=args.register_guards)
        options.extend(guard_options)
        if args.physical_card:
            receipt = json.loads(args.legacy_receipt.read_bytes())
            ids = {lane["stable_id"] for lane in receipt["devices"].values()}
            if args.physical_card not in ids:
                parser.error("--physical-card is not in the verified lease namespace")
            physical = (Path("/dev/tenstorrent/by-id") / args.physical_card).resolve(strict=True)
            if physical.parent != Path("/dev/tenstorrent") or not physical.name.isdecimal():
                raise ValueError("Registered physical card has an unexpected device node")
            options.extend(["--dir", "/dev/tenstorrent", "--dir", "/dev/tenstorrent/by-id",
                            "--dev-bind", str(physical), str(physical), "--symlink", "../" + physical.name,
                            "/dev/tenstorrent/by-id/" + args.physical_card])
        else:
            options.extend(["--dev-bind", "/dev/tenstorrent", "/dev/tenstorrent"])
        options.extend(["--dev-bind", "/dev/hugepages", "/dev/hugepages",
                        "--dev-bind", "/dev/hugepages-1G", "/dev/hugepages-1G"])
        if args.register_guards:
            code = ("import json, sys; from tt_finetune.runtime.native_lease_namespace "
                    "import register_legacy_lease_namespace; "
                    "print(json.dumps(register_legacy_lease_namespace(sys.argv[1]), indent=2))")
            command = [str(python), "-c", code, str(bridge)]

    env = {
        "HOME": scratch["home"], "PATH": f"{venv}/bin:/usr/bin:/bin",
        "XDG_CACHE_HOME": scratch["cache"], "XDG_CONFIG_HOME": scratch["config"],
        "XDG_STATE_HOME": state, "TMPDIR": scratch["tmp"], "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if hf_cache is not None:
        env["HF_HUB_CACHE"] = hf_cache
    if args.state:
        # The SDK is immutable and bundle-hashed. All private per-card overlays
        # under this state must point at the same newly materialized SDK.
        cache = state / "xdg-cache"
        cache.mkdir(mode=0o700,exist_ok=True)
        env["XDG_CACHE_HOME"] = cache
    options.append("--clearenv")
    for key, value in env.items():
        options.extend(["--setenv", key, str(value)])
    options.extend(["--chdir", str(scratch["work"]), "--", *command])
    os.execv(bwrap, options)


if __name__ == "__main__":
    main()
