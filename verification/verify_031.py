"""Check the public release record locally, with optional remote and source checks."""
import argparse
from collections import Counter
import csv
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "release_support"
REPO = "danielisraeli2409-jpg/tt-finetune"
TAG = "v0.3.1"
DOWNLOAD = f"https://github.com/{REPO}/releases/download/{TAG}/"

# These belong to GitHub maintenance and were outside the sealed engine source.
EXTRAS = {
    "tools/wheel_release/LICENSE-tt-finetune.txt",
    "tools/wheel_release/NOTICE-tt-finetune.txt",
    "verification/check_release_manifest.py",
    "verification/test_documented_example.py",
    "verification/verify_031.py",
}


def require(condition, label):
    if not condition:
        raise SystemExit(f"Release check failed for {label}")


def read_remote(url):
    request = Request(url, headers={"User-Agent": "tt-finetune-release-check/0.3.1"})
    with urlopen(request, timeout=45) as response:
        return json.load(response)


def source_check(record):
    # Hash actual file contents and modes. Never follow a tracked symlink.
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "native_engine", "staged-public-source", "tools", "verification"],
        cwd=ROOT,
    ).decode().split("\0")
    paths = sorted(set(tracked) - EXTRAS - {""})
    require(len(paths) == record["source_paths"], "source file count")
    tree = sha256()
    for name in paths:
        path = ROOT / name
        if path.is_symlink():
            mode = "120000"
            data = str(path.readlink()).encode()
        else:
            mode = "100755" if path.stat().st_mode & 0o111 else "100644"
            data = path.read_bytes()
        git_id = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
        tree.update(f"{mode} blob {git_id}\t{name}\n".encode())
    require(tree.hexdigest() == record["source_tree_sha256"], "build 56 source identity")
    print(f"Verified {len(paths)} source files against build 56")


def check_coverage():
    with (SUPPORT / "qualification-0.3.1.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(set(row["case"] for row in rows)) == len(rows) == 105, "unique request IDs")
    require(all(r["completed_updates"] == r["expected_updates"] for r in rows), "updates")
    require(Counter(r["expected_updates"] for r in rows) == {"24": 75, "5": 30}, "horizons")
    require(Counter(r["verdict"] for r in rows) == {"MATCHED": 104, "FUNCTIONAL_AND_NUMERICAL_ONLY": 1},
            "timing scope")
    with (SUPPORT / "generality-0.3.1.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(Counter((r["phase"], r["status"]) for r in rows) == {
        ("1", "FUNCTIONAL_PASS"): 10, ("2", "FUNCTIONAL_PASS"): 14, ("2", "FAILED"): 1,
    }, "first attempts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github", action="store_true", help="compare published release assets")
    parser.add_argument("--pypi", action="store_true", help="compare all PyPI wheel entries")
    parser.add_argument("--source", action="store_true", help="require the exact frozen engine tree")
    args = parser.parse_args()
    record = json.loads((SUPPORT / "release-0.3.1.json").read_bytes())
    wheels = record["wheels"]
    require(record["github_repo"] == REPO and record["github_tag"] == TAG, "GitHub project")
    require(record["version"] == "0.3.1" and len(wheels) == 13, "release version and size")
    order = record["dependency_first_order"]
    require(len(set(order)) == 13 and order[-1] == "tt-finetune", "package inventory")
    require([item["project"] for item in wheels] == order, "wheel order")
    torch = record["pytorch"]
    lines = ["--only-binary=:all:", f"torch @ {torch['url']}#sha256={torch['sha256']}"]
    for item in wheels:
        name = item["filename"]
        require(name.startswith(item["project"].replace("-", "_") + "-0.3.1-"), name)
        require(name.endswith(".whl") and len(bytes.fromhex(item["sha256"])) == 32, name)
        lines.append(f"{DOWNLOAD}{name}#sha256={item['sha256']}")
    requirements = (ROOT / "requirements-github-0.3.1.txt").read_text().splitlines()
    require([s for s in requirements if s and not s.startswith("#")] == lines, "install file")
    example = ROOT / "tools/wheel_release/release_bundle/examples/train.py"
    require(sha256(example.read_bytes()).hexdigest() == record["hardware"]["example_sha256"],
            "tested training example")
    lock = json.loads((ROOT / "tools/release_sdk/distribution-inputs.json").read_text())
    dependencies = (SUPPORT / "python-0.3.1.lock").read_text().splitlines()
    hashes = [line.split("--hash=sha256:")[-1] for line in dependencies]
    require(sorted(hashes) == sorted(lock["dependencies"].values()), "offline dependency lock")
    check_coverage()
    print("Verified the 13-wheel manifest, install instructions, example and coverage records")
    if args.source:
        source_check(record)
    if args.pypi:
        for item in wheels:
            files = read_remote(f"https://pypi.org/pypi/{item['project']}/0.3.1/json")["urls"]
            matches = [f for f in files if f["filename"] == item["filename"] and not f["yanked"]]
            require(len(matches) == 1 and matches[0]["digests"]["sha256"] == item["sha256"]
                    and matches[0]["size"] == item["size"], item["project"])
        print("Verified PyPI metadata for all 13 wheels")
    if args.github:
        release = read_remote(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}")
        require(not release["draft"] and not release["prerelease"], "publication state")
        assets = {item["name"]: item for item in release["assets"]}
        expected = {item["filename"]: (item["sha256"], item["size"])
                    for item in wheels + record["resources"]}
        for name, source in {
            "release-0.3.1.json": SUPPORT / "release-0.3.1.json",
            "requirements-github-0.3.1.txt": ROOT / "requirements-github-0.3.1.txt",
        }.items():
            data = source.read_bytes()
            expected[name] = sha256(data).hexdigest(), len(data)
        sums = "".join(f"{value[0]}  {name}\n" for name, value in sorted(expected.items())).encode()
        expected["SHA256SUMS"] = sha256(sums).hexdigest(), len(sums)
        require(assets.keys() == expected.keys(), "GitHub asset inventory")
        for name, (digest, size) in expected.items():
            match = assets[name]
            require(match["digest"] == f"sha256:{digest}" and match["size"] == size
                    and match["state"] == "uploaded", name)
        print(f"Verified all {len(assets)} GitHub assets")


if __name__ == "__main__":
    main()
