"""Check embedded SDK requirements against an ordinary offline installation."""

import argparse
from importlib.metadata import distributions
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def audit(sdk_site, resolved):
    sdk = {canonicalize_name(dist.metadata["Name"]): dist
           for dist in distributions(path=[str(sdk_site)])}
    if not sdk:
        raise ValueError("No Python distributions found in the sealed SDK")
    available = {**resolved, **{name: dist.version for name, dist in sdk.items()}}
    requirements, problems = {}, []
    for name, dist in sorted(sdk.items()):
        checked = []
        for raw in dist.requires or ():
            requirement = Requirement(raw)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            dependency = canonicalize_name(requirement.name)
            version = available.get(dependency)
            valid = version is not None and version in requirement.specifier
            if requirement.url is not None:
                filename = Path(unquote(urlsplit(requirement.url).path)).name
                expected, pinned, _, _ = parse_wheel_filename(filename)
                valid = valid and dependency == expected and Version(version) == pinned
            checked.append(dict(requirement=raw, available_version=version,
                                owner="sdk" if dependency in sdk else "base_install",
                                satisfied=valid))
            if not valid:
                problems.append(f"{name} needs {raw}, found {version or 'no distribution'}")
        requirements[name] = dict(version=dist.version, requirements=checked)
    return dict(resolved_base_packages=resolved, sdk_requirements=requirements, problems=problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from tt_finetune_runtime import default_site_packages

    report = json.loads(args.resolution.read_text())
    resolved = {canonicalize_name(row["metadata"]["name"]): row["metadata"]["version"]
                for row in report["install"]}
    result = audit(default_site_packages(), resolved)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if result["problems"]:
        raise SystemExit("\n".join(result["problems"]))


if __name__ == "__main__":
    main()
