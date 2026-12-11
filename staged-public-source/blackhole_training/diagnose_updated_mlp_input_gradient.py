"""Compare the resident gate/up input derivative on captured evolving data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.diagnose_updated_projection import comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    args = parser.parse_args()
    saved = torch.load(args.capture, weights_only=False, map_location="cpu")
    if not all(v["local_reference_exact"] for v in saved["report"]["gradients"].values()):
        raise ValueError("local MLP operands lack exact evolving-reference gradient evidence")
    hosts = {**saved["inputs"], **saved["computed"]}
    rows, width = hosts["x"].shape
    intermediate, rank = hosts["gateB"].shape
    from tt_finetune.kernels.full_mlp_backward_planner import plan_full_mlp_backward
    from tt_finetune.kernels.tt_lang_grouped2_resident_backward import build_tt_lang_grouped2_resident_backward, resident_output_tile_shape
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    import torch_xla
    install_native_semantic_identity()
    device = torch_xla.device()
    keys = ("dgate", "gateW", "gateB", "gate_h", "gateA", "dup", "upW", "upB", "up_h", "upA", "x", "gate_dh", "up_dh")
    values = dict(zip(keys, torch_xla._XLAC._xla_tensors_from_aten([hosts[k] for k in keys], [str(device)] * len(keys))))
    up_lora = values["up_dh"] @ values["upA"]
    up_base = values["dup"] @ values["upW"]
    gate_lora = values["gate_dh"] @ values["gateA"]
    gate_base = values["dgate"] @ values["gateW"]
    # Preserve the uninstrumented reference's BF16 add boundaries/order.
    up_sum = up_lora + up_base
    middle = gate_lora + up_sum
    reference = gate_base + middle
    torch_xla.sync(wait=True)
    reference_host = reference.cpu()
    plan = plan_full_mlp_backward(tokens=rows, hidden_features=width, intermediate_features=intermediate,
                                 physical_rank=rank, stream_grouped_dh=True)
    owner = build_tt_lang_grouped2_resident_backward(scale=args.scale, tokens=rows,
        input_features=width, member_output_features=intermediate, physical_rank=rank,
        base_reduction_tiles_per_phase=plan.gate_up_base_dx_phase, matmul_island_50x2=True)
    tiles = resident_output_tile_shape(tokens=rows, input_features=width, member_output_features=intermediate)
    seed = torch.zeros(tuple(v * 32 for v in tiles), dtype=torch.bfloat16, device=device)
    result = owner(*(values[k] for k in keys[:11]), seed)
    torch_xla.sync(wait=True)
    actual = result.cpu()
    report = {"diagnostic_only": True, "layer": saved["report"]["layer"],
              "input_gradient": comparison(actual[:rows], reference_host)}
    cursor = rows
    for member in ("gate", "up"):
        report[member + "_a"] = comparison(actual[cursor:cursor+rank], hosts[member + "_a"])
        cursor += rank
    for member in ("gate", "up"):
        report[member + "_b"] = comparison(actual[cursor:cursor+intermediate, :rank], hosts[member + "_b"])
        cursor += intermediate
    torch.save({"report": report, "actual": actual[:rows], "reference": reference_host,
                "terms": {k:v.cpu() for k,v in (("gate_lora", gate_lora), ("gate_base", gate_base),
                                                 ("up_lora", up_lora), ("up_base", up_base))}}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
