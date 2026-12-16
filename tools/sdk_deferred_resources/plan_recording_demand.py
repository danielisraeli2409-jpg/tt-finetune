"""Size an unmaterialized recording. A proposal never grants permission to open a device."""
import argparse
import json
from pathlib import Path

from native_engine.recording_evidence import collect, digest, metadata_paths


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--save", type=Path, required=True)
    cli.add_argument("--compare", type=Path)
    cli.add_argument("--size-only", action="store_true")
    args = cli.parse_args()
    result = collect(args.directory, place=not args.size_only)
    if args.compare:
        from native_engine.deferred_resource_planning import compare_bound_demand
        result["comparison"] = compare_bound_demand(
            result, json.loads(args.compare.read_bytes()),
            (json.loads(path.read_bytes()) for path in metadata_paths(args.compare.parent, "*")))
        result["comparison"]["sha256"] = digest(args.compare)
    with args.save.open("x") as output:
        json.dump(result, output, separators=(",", ":"))
    print(result["decision"], result["command_bytes"], result["recording"]["peak_per_bank"],
          result.get("comparison"))


if __name__ == "__main__":
    main()
