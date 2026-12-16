"""Join the original published inventory to one fresh offline install's API observations.

Behavior evidence is scoped to the exact asserted operations. A passing symbol
or field comparison alone cannot certify numerical or hardware functionality.
"""
import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
from xml.etree import ElementTree

from compare_control import pin, read
from compare_resident import verified
from run_public_case import write

COVERAGE = "93bcca421bf23c31e50fbdc3eff46bb045b8099012a8f1ddc4f9a3b89ca258e8"
ARGUMENTS = "61200ce843586f7522f252724abb76f643aeec522b64c54c165810d55b2e262c"
MATRIX = "87a7f19e8a550476b343cd332948e69859d1921118b1ca9b42cadd541e714d8a"


def argument_declaration(option, declaration):
    """The original declaration parser, including positional and keyword-only defaults."""
    if not declaration:
        return None
    signature = declaration.get("actual_signature")
    if signature:
        try:
            arguments = ast.parse("def checked" + signature.replace("<factory>", "DEFAULT_FACTORY")
                                  + ": pass").body[0].args
        except SyntaxError:
            return None
        positional = arguments.posonlyargs + arguments.args
        defaults = [None] * (len(positional) - len(arguments.defaults)) + arguments.defaults
        for kind, entries in (
            ("positional", zip(positional, defaults, strict=True)),
            ("keyword_only", zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)),
            ("variadic", ((value, None) for value in (arguments.vararg, arguments.kwarg) if value)),
        ):
            for field, value in entries:
                if field.arg == option:
                    return dict(kind=kind, annotation=ast.unparse(field.annotation) if field.annotation else None,
                                default=ast.unparse(value) if value else None)
    return declaration.get("model_options", {}).get(option)


def junit(reports):
    latest, history = {}, []
    for xml in reports:
        result = Counter()
        for item in ElementTree.parse(xml).iter("testcase"):
            name = item.attrib["name"]
            file = item.attrib["classname"].split(".")[-1]
            status = next((s for s in ("failure", "error", "skipped") if item.find(s) is not None), "passed")
            result[status] += 1
            latest[file, name] = status
        if not result:
            raise ValueError("Empty test report")
        history.append(dict(report=pin(xml), counts=dict(result)))
    outcomes = defaultdict(list)
    for (_, name), status in latest.items():
        outcomes[name.split("[")[0]].append(status)
    def matched(coverage):
        return [dict(test=c["test"], scope=c["scope"], passing_variants=len(outcomes[c["test"]]))
                for c in coverage if c["test"] in outcomes and set(outcomes[c["test"]]) == {"passed"}]
    return matched, dict(history=history, latest_by_test=dict(Counter(latest.values())))


def matrix(archive, release, root, symbols, fields, reports):
    published = archive / "API_COVERAGE_439_B7_WITH_ADVANCED_CONTROLS.json"
    options = archive / "API_ARGUMENTS_727_B7.json"
    rows = read(verified(dict(path=published, sha256=COVERAGE)))["rows"]
    arguments = read(verified(dict(path=options, sha256=ARGUMENTS)))["rows"]
    installed = read(root / "install/pip-provenance.json")
    manifest = read(release / "WHEEL_BUILD.json")
    wheel_pins = {k: v["sha256"] for k, v in manifest["wheels"].items()}
    pip = read(root / "install/pip-install-report.json")
    hashes = {w["metadata"]["name"].replace("_", "-").lower():
              w["download_info"]["archive_info"]["hashes"]["sha256"] for w in pip["install"]}
    probe = read(symbols)
    configs = read(fields)
    if (probe["wheel_version"] != manifest["version"] or probe["inventory_sha256"] != MATRIX
            or installed["canonical_commit"] != manifest["canonical_commit"]
            or installed["status"] != "CLEAN_OFFLINE_PIP_PROVENANCE_PASS"
            or installed["venv"] != probe["environment"]
            or not Path(configs["module"]).is_relative_to(probe["environment"])
            or not all(hashes.get(k) == v for k, v in wheel_pins.items())):
        raise ValueError("API results do not match the install")
    observed = {r["index"]: r for r in probe["rows"]}
    config = {f"{name}.{k}": v for name, c in configs["classes"].items() for k, v in c["fields"].items()}
    if (len(observed), len(config)) != (209, 153):
        raise ValueError("Unexpected declaration count")
    scoped, unit = junit(reports)
    review = []
    inventory = []
    for i, row in enumerate(rows):
        name = row["name"]
        if row["published_index"] != i:
            raise ValueError(f"Index discrepancy at {i}")
        declaration = None
        if row["scope"] == "symbol":
            declaration = observed[i]
            if (declaration["name"] != name or declaration["kind"] != row["kind"]
                    or not declaration["exists"] or declaration["signature_status"] not in (
                        "match", "exported", "descriptor", "available_options",
                        "compatible_additional_keyword_options", "annotations_only", "approved_ia3_auto_default")):
                review.append(dict(index=i, name=name, reason="symbol signature"))
        elif row["scope"] == "configuration":
            declaration = config[name]
            if declaration != row["b7_declaration"]:
                review.append(dict(index=i, name=name, reason="field declaration",
                                   prior=row["b7_declaration"], installed=declaration))
        tests = scoped(row.get("b7_focused_host_checks", []))
        status = ("documented_unsupported" if row["b7_status"] == "intentionally_unsupported"
                  else "scoped_host_checks" if tests else "declaration_only" if declaration
                  else "no_current_linked_test")
        inventory.append(dict(index=i, name=name, scope=row["scope"], kind=row["kind"],
                              published_url=row["published_url"], declaration=declaration,
                              current_status=status, scoped_tests=tests, historical_scope=row["b7_status"]))
    observed_args = []
    for item in arguments:
        name = item["name"]
        parent = item["b7_related_row"]
        current = (config[name] if name in config else
                   argument_declaration(name.rsplit(".", 1)[1], inventory[parent]["declaration"]))
        if not current or current != item["b7_declaration"]:
            review.append(dict(name=name, reason="argument declaration",
                               prior=item["b7_declaration"], installed=current))
        observed_args.append(dict(name=name, parent_index=parent, declaration=current,
                                  scoped_tests=scoped(item["b7_argument_specific_checks"])))
    return dict(version=manifest["version"], commit=manifest["canonical_commit"],
                manifest=pin(release / "WHEEL_BUILD.json"), project_wheels=wheel_pins,
                acceptance_scope="Declaration and scoped CPU evidence only. No hardware credit.",
                sources=[pin(p) for p in (published, options, symbols, fields, root / "install/pip-provenance.json",
                                          root / "install/pip-install-report.json")],
                tests=unit, pending_review=review, rows=inventory, arguments=observed_args,
                counts=dict(Counter(r["current_status"] for r in inventory)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "release", "root", "symbols", "fields", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = vars(parser.parse_args())
    out = args.pop("output")
    report = matrix(**args)
    write(out, report)
    print(report["counts"], report["tests"]["latest_by_test"], "changes", len(report["pending_review"]))
    raise SystemExit(int(bool(report["pending_review"]) or
                         set(report["tests"]["latest_by_test"]) != {"passed"}))
