"""Compare activation schedules on one captured reference MLP boundary."""
import argparse
import json

import tt_finetune  # noqa: F401
import torch

from blackhole_training.diagnose_updated_projection import comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True)
    args = parser.parse_args()
    capture = torch.load(args.capture, map_location="cpu", weights_only=False)
    boundary = capture["boundaries"]
    import torch_xla
    device = torch_xla.device()
    gate, up = torch_xla._XLAC._xla_tensors_from_aten(
        [boundary["mlp_gate"], boundary["mlp_up"]], [str(device)] * 2)
    expected = boundary["mlp_down_input"]
    report = {"diagnostic_only": True, "variants": {}}
    for mode in ("decomposed_bf16", "single_silu", "decomposed_fp32"):
        value = gate.float() if mode == "decomposed_fp32" else gate
        if mode == "single_silu":
            activation = torch.nn.functional.silu(value)
        else:
            sigmoid = torch.sigmoid(value)
            torch_xla.sync(wait=True)
            activation = value * sigmoid
        torch_xla.sync(wait=True)
        activation = activation.to(gate.dtype)
        torch_xla.sync(wait=True)
        result = activation * up
        torch_xla.sync(wait=True)
        report["variants"][mode] = comparison(result.cpu(), expected)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
