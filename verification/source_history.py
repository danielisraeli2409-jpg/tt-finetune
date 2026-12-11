"""Enumerate original runtime and compiler source variants by file content."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import os
import re


SNAPSHOT = re.compile(r"universal-native-entry(?:-\w+)*-\d+$")
PYTHON_PACKAGES = ("tt_finetune", "blacksmith", "blackhole_training")
SOURCE_EXTENSIONS = {
    ".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".inl", ".mlir", ".ttm", ".td", ".json",
}


def files(snapshot):
    components = [snapshot / "native_engine"]
    package = snapshot / "staged-public-source"
    for name in PYTHON_PACKAGES:
        components.append(package / name)
    for component in components:
        for parent, directories, names in os.walk(component):
            directories[:] = sorted(set(directories) - {
                "__pycache__", ".git", "docs", "generated", "public_authorities", "_runtime",
            })
            for name in sorted(names):
                path = Path(parent) / name
                if path.suffix in SOURCE_EXTENSIONS:
                    yield path


def main():
    parser = ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    canonical = args.canonical.resolve(strict=True)
    sources = [p for p in workspace.iterdir()
               if SNAPSHOT.fullmatch(p.name) and (p / "native_engine").is_dir()]
    sources.sort(key=lambda p: (int(p.name.rsplit("-", 1)[1]), p.name))
    source_paths = [*sources, canonical]
    current_id = len(sources)
    variants = defaultdict(lambda: defaultdict(list))
    inode_hashes = {}
    for index, snapshot in enumerate(source_paths):
        for path in files(snapshot):
            stat = path.stat()
            storage = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
            checksum = inode_hashes.get(storage)
            if checksum is None:
                with path.open("rb") as stream:
                    checksum = file_digest(stream, "sha256").hexdigest()
                inode_hashes[storage] = checksum
            variants[path.relative_to(snapshot).as_posix()][checksum].append(index)
        if (index + 1) % 50 == 0:
            print(f"Read {index + 1}/{len(source_paths)} source roots", flush=True)
    pending = {
        path: dict(canonical_hash=next((h for h, indices in keys.items() if current_id in indices), None),
                   sha256=dict(keys))
        for path, keys in sorted(variants.items())
        if len(keys) > 1 or all(current_id not in indices for indices in keys.values())
    }
    summary = dict(historical_roots=len(sources), distinct_paths=len(variants),
                   varying_or_absent_paths=len(pending),
                   historical_paths_absent_from_canonical=sum(v["canonical_hash"] is None for v in pending.values()),
                   numerical_or_physical_equivalence_verified=False)
    with args.output.open("x") as stream:
        json.dump(dict(summary=summary, roots=[str(p) for p in source_paths], review=pending), stream)
        stream.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
