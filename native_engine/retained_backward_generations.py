"""Bind the original idempotent backward proof to actual caller generations."""

from native_engine.original_optimizer_loader import original_globals, original_module

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from native_engine.optimization import checked_reference, pin, read, save


CENSUS = "inspect_native_repeated_math10913.py"
LINKER_SHA256 = "64ae5d6f7d8f8825fd130d571189da5bcce146dcd825f038967458a0fe95d4db"


def _signed_documents(program, source_root):
    from native_engine.structural import module_documents

    helper = read(source_root / "modular-compiled-training-20261028-001"
                  / "literal-numeric-attributes-reader-5961/BUILD.json")["helper"]
    executable = checked_reference(helper)["path"]
    docs = module_documents(program)
    scalar_tables = {}
    for module in program["modules"]:
        image = module["image"]
        document = docs[image["binary_id"]]
        if image["sha256"] not in scalar_tables:
            name = checked_reference(image)["path"]
            result = subprocess.check_output([executable, name], text=True, timeout=90)
            scalar_tables[image["sha256"]] = json.loads(result)["rows"]
        for row in scalar_tables[image["sha256"]]:
            operation = document["programs"][row["program"]]["operations"][row["operation"]]
            if operation["type_type"] != row["kind"]:
                raise ValueError("Original signed scalar table differs from module metadata")
            operation["type"]["_exact_scalar_bits"] = {k: v for k, v in row.items()
                if k not in ("program", "operation", "kind", "output")}
    return docs


def _candidate_pairs(program, pairs):
    groups = Counter((row["block"], row["consumer_event"]) for row in pairs)
    # One pair must account for the full ABI of every use of a modified
    # consumer. The existing multi-producer linker still handles other cases.
    calls = defaultdict(set)
    for name, events in program["blocks"].items():
        for index, event in enumerate(events):
            if event["kind"] == "submit":
                calls[event["binary_id"]].add((name, index))
    selected = defaultdict(list)
    for row in pairs:
        site = row["block"], row["consumer_event"]
        if groups[site] == 1:
            selected[row["consumer_binary"]].append(row)
    return [row for binary, rows in selected.items()
            if calls[binary] == {(r["block"], r["consumer_event"]) for r in rows}
            for row in rows]


def _disjoint_inputs(event, owner_tokens):
    inputs = {cell: owner_tokens[cell] for cell in event["inputs"]}
    return {cell for cell, tokens in inputs.items() if tokens and all(
        cell == other or tokens.isdisjoint(other_tokens) for other, other_tokens in inputs.items())}


def _local_destinations(local, event, owner_tokens, program):
    swiglu_contract = original_module('backward_shared_concat_4725').swiglu_contract

    disjoint = _disjoint_inputs(event, owner_tokens) if local.get("generic_ledger") else set()
    result = {}
    for entry in local.get("generic_ledger", {}).values():
        cell = entry["output_cell"]
        if cell in event["outputs"] or cell not in disjoint:
            continue
        index = entry["operation"]
        operation = program["operations"][index]
        contract = swiglu_contract(operation)
        if contract is None:
            continue
        gid = operation["type"]["io_tensors"][contract["writes"][0]]["global_id"]
        if (local["root_cells"].get(gid) == cell and local["definitions"].get(gid) == index
                and local["values"][gid] == entry["post_generation"]):
            result[cell] = gid
    return result


def _candidate(consumer, event, original, proposal, destinations, producer_graph):
    swiglu_contract = original_module('backward_shared_concat_4725').swiglu_contract
    source_roots = original_module('check_backward_concat_4726').source_roots

    prior = original["proposal"]
    new = proposal["elided_numeric_operations"]
    old = prior["elided_numeric_operations"]
    elided = proposal["repeated_Generic_ops"]
    if (new.get("MatmulOp", 0) <= old.get("MatmulOp", 0) or not elided
            or not set(prior["consumer_drop_ops"]) <= set(proposal["consumer_drop_ops"])):
        return None
    consumer_ports = {ref["global_id"]: cell for ref, cell in
                      zip(consumer["inputs"], event["inputs"], strict=True)}
    owners = set()
    for index, writer in elided.items():
        operation = consumer["operations"][int(index)]
        contract = swiglu_contract(operation)
        if contract is None or not contract["same_physical_destination_and_unchanged_generation_required"]:
            return None
        tensors = operation["type"]["io_tensors"]
        cell = consumer_ports[tensors[contract["writes"][0]]["global_id"]]
        if cell != writer["prior"]["output_cell"] or cell not in destinations:
            return None
        owners.add(destinations[cell])
    roots = source_roots(producer_graph, proposal["producer_exports"])
    return dict(proposal=proposal, protected_ids=sorted(owners | roots | set(proposal["producer_exports"])))


def _analyze(program, docs, pairs, census_source):
    plan_from_generations = original_module('caller_mutation_value_graph_5977').plan_from_generations
    values = original_module('caller_mutation_value_graph_5977')
    ExactCallerValues = original_module('exact_caller_values_5967').ExactCallerValues
    schedule = original_module('source_variant_schedule10911').schedule
    from native_engine.cached_destination_census import opaque_cached_destinations
    from native_engine.outer_layout_proof import indexed_caller

    starts = defaultdict(set)
    ends = {}
    for row in pairs:
        starts[row["block"]].add(row["producer_event"])
        ends[row["block"], row["consumer_event"]] = row
    drafts = defaultdict(list)
    with opaque_cached_destinations():
        state = indexed_caller(ExactCallerValues, census_source)(program, docs)
        for epoch, (block, bindings) in enumerate(schedule(program, 3)):
            state.bind(bindings, epoch)
            active = {}
            for index, event in enumerate(program["blocks"][block]):
                scope = epoch, block, index
                if row := ends.get((block, index)):
                    before, earlier, local, observed = active[row["producer_event"]]
                    generations = state.snapshot(event)
                    disjoint = _disjoint_inputs(event, state.origins) if observed else set()
                    retained = {}
                    for cell, (gid, after, origins) in observed.items():
                        if cell in disjoint and generations[cell] == after and state.origins[cell] == origins:
                            generations[cell] = local["values"][gid]
                            retained[cell] = gid
                    candidate = None
                    if retained:
                        producer = docs[before["binary_id"]]["programs"][before["program"]]
                        consumer = docs[event["binary_id"]]["programs"][event["program"]]
                        proposal = plan_from_generations(producer, consumer, before["inputs"],
                                                         event["inputs"], earlier, generations)
                        candidate = _candidate(consumer, event, row, proposal, retained, local)
                    drafts[block, index].append(candidate)
                if index in starts[block]:
                    root = docs[event["binary_id"]]["programs"][event["program"]]
                    earlier = state.snapshot(event)
                    local = values.graph(root, event["inputs"], scope, overrides=earlier)
                    destinations = _local_destinations(local, event, state.origins, root)
                    state.execute(event, scope)
                    observed = {cell: (gid, state.values[cell], frozenset(state.origins[cell]))
                                for cell, gid in destinations.items() if state.values[cell] != earlier[cell]}
                    active[index] = event, earlier, local, observed
                else:
                    state.execute(event, scope)
    return drafts


def _abi(spec):
    proposal = spec["proposal"]
    return (tuple(proposal["consumer_drop_ops"]), tuple(proposal["consumer_imports"]),
            tuple((row["consumer_value"], row["producer_value"]) for row in proposal["seams"]),
            tuple(spec["protected_ids"]))


def extend(census_path, output, source_root):
    """Extend the original proposal only if it holds on every scheduled visit."""
    activate = original_module('pure_tiled_writer_contract10630').activate

    base = read(census_path)
    binding = read(checked_reference(base["binding"])["path"])
    program = read(checked_reference(binding["program"])["path"])
    pairs = _candidate_pairs(program, base["pairs"])
    activate()
    drafts = _analyze(program, _signed_documents(program, source_root), pairs,
                      source_root / CENSUS) if pairs else {}
    compatible = defaultdict(list)
    for row in pairs:
        site = row["block"], row["consumer_event"]
        checks = drafts[site]
        if checks and all(check is not None for check in checks) and len({_abi(row) for row in checks}) == 1:
            compatible[row["consumer_binary"]].append((site, checks))
    changes = {}
    for binary, rows in compatible.items():
        if len(rows) != sum(row["consumer_binary"] == binary for row in pairs):
            continue
        if len({_abi(checks[0]) for _, checks in rows}) != 1:
            continue
        for site, checks in rows:
            changes[site] = dict(checks[0], epochs_checked=len(checks))
    result = dict(base, expanded_from=pin(census_path))
    result["pairs"] = []
    for row in base["pairs"]:
        draft = changes.get((row["block"], row["consumer_event"]))
        if draft:
            row = dict(row, proposal=draft["proposal"], retained_destination_proof={
                "protected_producer_ids": draft["protected_ids"], "epochs_checked": draft["epochs_checked"],
            })
        result["pairs"].append(row)
    save(output, result)
    print(f"Exact retained destinations expanded {len(changes)} backward pairs", flush=True)


def _protect_intervening_writes(census, pairs):
    protected = {(row["block"], row["producer_event"], row["consumer_event"]): row
                 for row in pairs}
    for row in census["pairs"]:
        proof = row.get("retained_destination_proof")
        if proof is None:
            continue
        key = row["block"], row["producer_event"], row["consumer_event"]
        pair = protected.setdefault(key, dict(
            block=key[0], producer_event=key[1], consumer_event=key[2],
            producer_binary=row["producer_binary"], exports=[]))
        pair["exports"] = sorted(set(pair["exports"]) | set(proof["protected_producer_ids"]))
    if any(row.get("retained_destination_proof") for row in census["pairs"]):
        base = read(checked_reference(census["expanded_from"])["path"])
        if base["binding"] != census["binding"]:
            raise ValueError("Retained destinations do not belong to the original compiler binding")
    return list(protected.values())


def _reused_writer(census, binary, operation_index, operation):
    """Use the original idempotent contract only at a witnessed destination."""
    swiglu_contract = original_module('backward_shared_concat_4725').swiglu_contract

    rows = [row for row in census["pairs"] if row["consumer_binary"] == binary]
    if not rows or not all(row.get("retained_destination_proof") and
            str(operation_index) in row["proposal"]["repeated_Generic_ops"] for row in rows):
        return None
    contract = swiglu_contract(operation)
    if contract is None or not contract["same_physical_destination_and_unchanged_generation_required"]:
        raise ValueError("Certified idempotent backward operation changed before linking")
    return dict(contract, output_port=contract["writes"][0])


def run_linker(path, argv):
    """Bind two exact proof hooks into the immutable original linker."""
    source = path.read_bytes()
    if sha256(source).hexdigest() != LINKER_SHA256:
        raise ValueError("Original shared backward linker source changed")
    text = source.decode()
    replacements = (
        ("    positive=guard(old,docs,pairs);negative=guard(old,docs,pairs,negative=True)",
         "    pairs=_protect_intervening_writes(census,pairs)\n"
         "    positive=guard(old,docs,pairs);negative=guard(old,docs,pairs,negative=True)"),
        ("            cert=complete_writer_contract(op);assert cert is not None\n"
         "            gid=op['type']['io_tensors'][cert['output_port']]['global_id']\n"
         "            assert gid not in public,'No new public-result alias is authorized by this extension'",
         "            existing=_reused_writer(census,bid,index,op)\n"
         "            cert=existing or complete_writer_contract(op);assert cert is not None\n"
         "            gid=op['type']['io_tensors'][cert['output_port']]['global_id']\n"
         "            assert gid not in public or existing is not None,"
         "'No new public-result alias is authorized by this extension'"),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError("Original shared backward proof hook changed")
        text = text.replace(old, new)
    sys.argv = [str(path), *argv]
    exec(compile(text, str(path), "exec"), dict(original_globals(path),
        __file__=str(path), __name__="__main__", _reused_writer=_reused_writer,
        _protect_intervening_writes=_protect_intervening_writes))


if __name__ == "__main__":
    if sys.argv[1] == "extend":
        _parser = argparse.ArgumentParser()
        _parser.add_argument("--census", required=True, type=Path)
        _parser.add_argument("--output", required=True, type=Path)
        _parser.add_argument("--source-root", required=True, type=Path)
        _args = _parser.parse_args(sys.argv[2:])
        extend(_args.census, _args.output, _args.source_root)
    else:
        run_linker(Path(sys.argv[1]).resolve(strict=True), sys.argv[2:])
