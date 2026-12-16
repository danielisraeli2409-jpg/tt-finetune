"""Run a sealed advanced adapter control from the installed wheel namespace."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from compare_control import compare, lane_idle, read, pin
from run_public_case import write


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "state", "bridge", "inputs", "control", "admission"):
        ap.add_argument(key,type=lambda x: Path(x).resolve(strict=True))
    ap.add_argument("card")
    ap.add_argument("--peer-protocol", type=Path)
    args = ap.parse_args()
    root, staging = args.root, args.inputs
    proof, disk = read(args.control), read(args.admission)
    case = proof["case"]
    if case not in ("ia3-filter","loraplus-g2") or staging != root/"inputs"/case:
        raise RuntimeError("Not a staged advanced control")
    if set(proof["files"]) != {p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()}:
        raise ValueError("Input set changed")
    for name, item in proof["files"].items():
        p = staging / name
        if (p.resolve(strict=True)!=p or not p.is_relative_to(staging)
                or pin(p)["sha256"]!=item["sha256"]):
            raise ValueError(f"Input changed {name}")
    manifest = read(args.manifest)
    installation = root/"install"/"pip-provenance.json"
    origin = read(installation)
    if (origin["status"]!="CLEAN_OFFLINE_PIP_PROVENANCE_PASS"
            or origin["canonical_commit"]!=manifest["canonical_commit"]
            or Path(origin["venv"])!=root/"venv" or Path(sys.prefix).resolve()!=root/"venv"
            or not disk["retains_dynamic_guards"]):
        raise ValueError("Wrong installed package or admission proof")
    registration = read(args.bridge)
    info = registration["devices"][args.card]
    devices = Path("/dev/tenstorrent/by-id")
    device = (devices / args.card).resolve(strict=True)
    if not lane_idle(registration,info,device):
        raise RuntimeError("Card busy or quarantined")
    minimum = disk["external_preflight_minimum_free_bytes"]
    peer = None
    for card,other in registration["devices"].items():
        if card!=args.card and not lane_idle(registration,other,(devices/card).resolve(strict=True)):
            if not args.peer_protocol:
                raise RuntimeError("Missing concurrent job disk receipt")
            report=read(args.peer_protocol)
            if report["stable_card"]!=card or (args.peer_protocol.parent/"TERMINAL.json").exists():
                raise ValueError("Invalid concurrent lane")
            roster=read(args.peer_protocol.parent.parent/"ROSTER.json")
            rec,=[r for r in roster["rows"] if r["case"]==report["case"]]
            minimum=max(minimum,rec["historical_cold_disk_floor_bytes"])
            peer=pin(args.peer_protocol)
    free=shutil.disk_usage(root).free
    available=int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines()
                       if x.startswith("MemAvailable:")))*1024
    if free<minimum or available<26*1024**3:
        raise RuntimeError("Insufficient disk or HOST headroom")
    trial = root/("api-"+case)
    trial.mkdir(mode=0o700)
    dest = trial/"run"
    command=[sys.executable,"-I","-B",str(Path(__file__).with_name("run_standalone.py")),
             "--venv",str(root/"venv"),"--case",str(trial),"--inputs",str(staging),
             "--state",str(args.state),"--legacy-receipt",str(args.bridge),"--physical-card",args.card,
             "--",str(root/"venv/bin/python"),"-I","-B",str(staging/"run_public_control.py"),str(staging),str(dest)]
    write(trial/"RUN_PROTOCOL.json",dict(case=case,control=pin(args.control),stable_card=args.card,command=command,
          pins=pin(installation),manifest=pin(args.manifest),peer=peer,minimum_disk_bytes=minimum,
          available_disk_bytes=free,available_host_bytes=available,started_ns=time.time_ns()))
    with (trial/"log").open("xb") as log:
        status=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
    terminal = trial/"TERMINAL.json"
    result = dest/"PUBLIC_FIT_RESULT.json"
    write(terminal,dict(returncode=status,ended_ns=time.time_ns(),clean_card_idle=lane_idle(registration,info,device),
        stable_id=args.card, stdout_stderr=pin(trial/"log"),
        attempted_public_start=(dest/"FIRST_ATTEMPT_STARTED.json").exists(),
        public_result=pin(result) if result.is_file() else None))
    report=compare(case,dest,terminal,args.control)
    write(trial/"exact.json",report)
    print(report["status"],flush=True)
    return status or int(report["status"]!="EXACT_INSTALLED_COMPONENT_COMPARISON")


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
