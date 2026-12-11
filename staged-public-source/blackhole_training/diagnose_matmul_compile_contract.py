"""Replay a captured grouped rank matmul with explicit compiler precision."""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimization-level", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    captured = torch.load(args.capture, map_location="cpu", weights_only=False)
    rank = captured["shape"].logical_rank
    x = captured["expected"]["input_norm"]
    a = torch.cat([captured["trainables"][role+"_a"][:rank]
                   for role in ("q", "k", "v")])
    options = {"optimization_level": args.optimization_level,
               "math_fidelity": "hifi4", "fp32_dest_acc_en": True}
    torch_xla.set_custom_compile_options(options)
    device = torch_xla.device()
    result = torch.nn.functional.linear(x.to(device), a.to(device))
    torch_xla.sync(wait=True)
    result = result.cpu()
    expected = torch.cat([captured["expected"][role+"_h"]
                          for role in ("q", "k", "v")], dim=1)
    report = dict(compile_options=options, shape=list(result.shape),
                  finite=bool(result.isfinite().all()),
                  exact=torch.equal(result, expected),
                  mismatches=int((result != expected).sum()),
                  max_abs=float((result.float()-expected.float()).abs().max()))
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
