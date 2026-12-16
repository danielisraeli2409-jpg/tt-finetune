"""Launch one intact public request with recorded provenance in an isolated mount namespace."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import time_ns
from run_public_case import digest, write


def pin(path):
    if path.is_symlink():
        raise ValueError(f"Symlink in provenance {path}")
    return dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("root","manifest","state","bridge"):
        ap.add_argument(key,type=lambda x:Path(x).resolve(strict=True))
    ap.add_argument("case")
    ap.add_argument("card")
    ap.add_argument("trial",type=lambda x:Path(x).resolve())
    ap.add_argument("--reference-only", action="store_true", help="Separate Source observation. No release credit.")
    ap.add_argument("--inventory", type=lambda p: Path(p).resolve(strict=True))
    args=ap.parse_args()
    trial=args.trial
    root=args.root
    stage=root/"inputs"/args.case
    if stage.resolve(strict=True)!=stage or stage.parent!=root/"inputs":
        raise ValueError("Noncanonical stage")
    manifest=json.loads(args.manifest.read_bytes())
    inventory=args.inventory or root/"ROSTER.json"
    roster=json.loads(inventory.read_bytes())
    if args.inventory and roster.get("manifest_sha256") != digest(args.manifest):
        raise ValueError("Projected inventory refers to a different build")
    row,=[r for r in roster["rows"] if r["case"]==args.case]
    installed=root/"install"/"pip-provenance.json"
    provenance=json.loads(installed.read_bytes())
    inputs=stage/"INPUTS.json"
    pins=json.loads(inputs.read_bytes())
    config=json.loads((stage/"REQUEST.json").read_bytes())
    runner=stage/"run_public_case.py"
    python=root/"venv/bin/python"
    if (provenance["status"]!="CLEAN_OFFLINE_PIP_PROVENANCE_PASS"
            or Path(provenance["venv"])!=python.parents[1]
            or config["frozen_commit"] != manifest["canonical_commit"]
            or config["frozen_commit"] != provenance["canonical_commit"]
            or config["distribution_version"] != manifest["version"]
            or config["revision"] != row["revision"] or config["checkpoint"]!=row["checkpoint"]
            or config["args"]["max_steps"]!=row["expected_updates"]
            or pins["request_sha256"]!=digest(stage/"REQUEST.json")
            or pins["runner_sha256"]!=digest(runner)
            or row["request"]["sha256"]!=pins["baseline_request_sha256"]
            or row["dataset"]["sha256"]!=pins["dataset_sha256"]
            or digest(stage/config["dataset"])!=pins["dataset_sha256"]):
        raise ValueError("Installed release or input provenance differs")
    free=shutil.disk_usage(trial.parent).free
    available=int(next(x for x in Path("/proc/meminfo").read_text().splitlines()
                       if x.startswith("MemAvailable:")).split()[1])*1024
    if free < row["historical_cold_disk_floor_bytes"] or available < 26*1024**3:
        raise SystemExit("HOST resource guard declined before launch")
    trial.mkdir(mode=0o700)
    target=trial/"run"
    if args.reference_only:
        src=Path(__file__).with_name("reference_only.py")
        runner=trial/src.name
        shutil.copyfile(src,runner)
        if digest(runner)!=digest(src):
            raise ValueError("Reference collector differs")
    command=[sys.executable,"-I","-B",str(Path(__file__).with_name("run_standalone.py")),
          "--venv",str(python.parents[1]),"--state",str(args.state),"--legacy-receipt",str(args.bridge),
          "--case",str(trial),"--physical-card",args.card,"--inputs",str(stage),
          "--hf-input-cache",str(stage/"huggingface/hub"),"--",str(python),"-I","-B",str(runner),
          str(stage),str(target)]
    write(trial/"RUN_PROTOCOL.json",dict(case=args.case,run_directory=str(target),
          purpose="original_reference" if args.reference_only else "installed_public",
          inventory=pin(inventory),
          source_commit=config["frozen_commit"],installed_version=config["distribution_version"],
          fresh_compile_cache=not target.exists(),baseline_reference_visible_in_train=False,
          manifest_sha256=digest(args.manifest),pip_provenance=pin(installed),
          pip_report=pin(installed.with_name("pip-install-report.json")),input_pins=pin(inputs),
          stable_card=args.card,started_ns=time_ns(),command=command,runner=pin(runner),
          available_disk_bytes=free,available_host_bytes=available))
    from observe_bounded import observe_publication
    from closure_receipt import observe
    watch = (not args.reference_only and row["expected_updates"] == 24
             and "native_bounded_resident_regions" in row["expected_original_strategies"])
    monitor = observe_publication(watch, target/"training/NATIVE_PROGRESS.jsonl", trial)
    with (trial/"stdout.log").open("xb") as log, monitor:
        status=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
    write(trial/"TERMINAL.json",dict(returncode=status,ended_ns=time_ns()))
    observe(trial, args.bridge)
    return status


if __name__=="__main__":
    os.umask(0o077)
    raise SystemExit(main())
