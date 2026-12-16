#!/usr/bin/env python3
"""Install the sealed local release and dependencies into a new Python 3.12 venv."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
from time import monotonic
from urllib.parse import unquote, urlsplit


EXTRAS = "data,columnar,templates,documents,recipes,synthetic,polars,test"


def sealed_wheels(directory, records):
    expected = {item["filename"] for item in records.values()}
    if {path.name for path in directory.glob("*.whl")} != expected:
        raise ValueError(f"Wheel directory does not exactly match its manifest: {directory}")
    for package, item in records.items():
        wheel = directory / item["filename"]
        if wheel.is_symlink() or wheel.stat().st_size != item["bytes"]:
            raise ValueError(f"Wheel type or length differs: {package}")
        with wheel.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Wheel SHA-256 differs: {package}")


def verify_pip_report(path, product, dependencies, wheelhouse, dependency_dir):
    report = json.loads(path.read_bytes())
    observed = set()
    for item in report["install"]:
        name = item["metadata"]["name"].lower().replace("_", "-")
        records, directory = ((product, wheelhouse) if name in product
                              else (dependencies, dependency_dir))
        if name not in records or name in observed:
            raise ValueError(f"Unexpected or repeated pip resolution: {name}")
        expected = records[name]
        info = item["download_info"]
        url = urlsplit(info["url"])
        if (url.scheme != "file" or Path(unquote(url.path)) != directory / expected["filename"]
                or info["archive_info"]["hashes"]["sha256"] != expected["sha256"]
                or item["metadata"]["version"] != expected["version"]):
            raise ValueError(f"Installed wheel provenance differs: {name}")
        observed.add(name)
    if missing := set(product) - observed:
        raise ValueError(f"Pip did not install all project distributions: {sorted(missing)}")
    return sorted(observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--dependencies", type=Path,
                        help="Use a shared sealed dependency wheel directory")
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--extras", action="store_true", help="Install optional test/data extensions")
    args = parser.parse_args()
    release = args.release.resolve(strict=True)
    venv = args.venv.resolve()
    evidence = args.evidence.resolve()
    python = args.python.resolve(strict=True)
    started = monotonic()
    if venv.exists():
        parser.error("Provide a new venv path for the clean pip installation")
    wheelhouse = release / "wheelhouse"
    dependency_dir = (args.dependencies or release / "dependencies").resolve(strict=True)
    manifest = json.loads((release / "WHEEL_BUILD.json").read_bytes())
    product = manifest["wheels"]
    dependencies = json.loads((release / "DEPENDENCY_WHEELS.json").read_bytes())["wheels"]
    roster = {"tt-finetune", "tt-finetune-core", "tt-finetune-data", "tt-finetune-engine",
              "tt-finetune-kernels", *manifest["sdk_wheel_inputs"], *manifest["deferred_runtime"]["requires"]}
    if set(product) != roster or manifest["wheel_count"] != len(roster):
        raise ValueError(f"Coordinated package roster differs: {set(product) ^ roster}")
    if any(row["version"] != manifest["version"] for row in product.values()):
        raise ValueError("Mixed release versions")
    sealed_wheels(wheelhouse, product)
    sealed_wheels(dependency_dir, dependencies)
    evidence.mkdir(mode=0o700, parents=True, exist_ok=True)
    install_home = evidence / "install-home"
    install_home.mkdir(mode=0o700)
    python_env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(install_home),
                  "PYTHONNOUSERSITE": "1", "PIP_CONFIG_FILE": "/dev/null"}
    subprocess.run([python, "-I", "-c", "import sys; assert sys.version_info[:2] == (3, 12)"],
                   env=python_env, cwd=evidence, check=True)
    subprocess.run([python, "-I", "-m", "venv", str(venv)],
                   env=python_env, cwd=evidence, check=True)
    pip = [str(venv / "bin/python"), "-I", "-m", "pip", "--isolated",
           "--disable-pip-version-check", "--require-virtualenv"]
    extensions = f"[{EXTRAS}]" if args.extras else ""
    requirement = f"tt-finetune{extensions}=={manifest['version']}"
    report = evidence / "pip-install-report.json"
    with (evidence / "pip-install.log").open("x", encoding="utf-8") as log:
        subprocess.run([*pip, "install", "--no-index", "--no-cache-dir", "--only-binary=:all:", "--find-links",
                        str(wheelhouse), "--find-links", str(dependency_dir), "--report",
                        str(report), requirement], env=python_env, cwd=evidence, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([*pip, "check"], env=python_env, cwd=evidence, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    installed = verify_pip_report(report, product, dependencies, wheelhouse, dependency_dir)
    with (evidence / "pip-provenance.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(status="CLEAN_OFFLINE_PIP_PROVENANCE_PASS", canonical_commit=manifest["canonical_commit"],
                       venv=str(venv), requested=requirement, project_wheels=len(product),
                       third_party_wheels=len(installed)-len(product), distributions=installed,
                       elapsed_seconds=monotonic()-started),
                  stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    os.umask(0o077)
    main()
