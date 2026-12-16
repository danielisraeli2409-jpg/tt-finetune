"""Exercise the real normalized parent and old port manifest before a device run."""
import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from native_engine import normalization as n
from native_engine.structural import pin


def measured_parent(current, matched):
    linked = n.read(current)
    scope = linked[n.POSTLINK_PRIVATE_PREFIX]
    assert pin(scope["program"]["path"]) == scope["program"]
    source = n.read(scope["program"]["path"])["original_program"]
    assert pin(source["path"]) == source
    before = n.read(source["path"])
    metal = scope["metal_root"]
    base = n._postlink_ports(before, metal)
    plan, selected = n._bind_packed_reader_snapshot_pool(before, metal, full_prefix=base)
    assert before == n.read(source["path"]) and selected and plan is not before
    roots = n.direct_packed_phi_snapshot_cells(before)
    assert roots == plan["experimental_owned_forward"][n.DIRECT_PHI_SNAPSHOT_CELLS]
    assert plan["experimental_owned_forward"]["preallocate_persistent_state_phi_snapshots"] is True
    reference = n.read(matched)[n.DIRECT_PRIVATE_PREFIX]
    assert pin(reference['path']) == reference
    assert n.read(reference['path'])['selected_ports_by_binary'] == {str(k): v for k, v in selected.items()}
    extra = [(bid, x) for bid, ports in selected.items() for x in ports if x not in base.get(bid, ())]
    assert extra and set(base) <= set(selected)
    assert all(set(ports) <= set(selected[k]) for k, ports in base.items())
    assert n._bind_packed_reader_snapshot_pool(before, metal, full_prefix=selected)[1] == {}
    init = before['direct_physical_boundaries']['initial_optimizer_cell']
    writer, = [op for op in before['blocks']['initialization'] if init in op['outputs']]
    def reject(candidate):
        after, chosen = n._bind_packed_reader_snapshot_pool(candidate, metal, full_prefix=base)
        assert after is candidate and not chosen
    reject(dict(before, initial_optimizer_step=1))
    reject(dict(before, geometry_variants=[{}]))
    reject(dict(before, original_finite_streamed_reset_horizon=False))
    reject(dict(before, experimental_owned_forward=dict(before['experimental_owned_forward'],
                                                        optimizer_state_cells=[init, roots[0]])))
    reject(dict(before, blocks=dict(before["blocks"],
                                     initialization=[*before["blocks"]["initialization"],writer])))
    with TemporaryDirectory() as temp:
        altered = copy.deepcopy(before)
        producer, = [row for row in altered["modules"] if row["image"]["binary_id"] == writer["binary_id"]]
        md = n.read(producer["metadata"]["path"])
        desc = md["programs"][writer["program"]]["outputs"][writer["outputs"].index(init)]["desc"]
        desc["shape"][0] += 32
        file = Path(temp) / "writer.json"
        file.write_text(json.dumps(md))
        producer["metadata"] = pin(file)
        reject(altered)
        file.write_text("{}")
        try:
            reject(altered)
        except ValueError as error:
            assert "changed" in str(error)
        else:
            raise AssertionError("Unverified writer metadata was accepted")
    return {"state_banks": roots, "current": pin(current), "parent": source, "original_ports":reference,
            "added": extra, "eligible_binaries": len(selected), "rejections":8}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("matched", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable comparison assertions")
    print(json.dumps(measured_parent(args.current, args.matched), indent=2))
