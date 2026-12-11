"""Qualify native QK input-scaling against the explicit compiled contract."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from blackhole_training.compare_resident_forward_layers import tiled_pages
from blackhole_training.diagnose_attention_recomputation_scale import read_attention_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = torch.load(args.capture, weights_only=False, map_location="cpu")
    segment = capture["segments"][0]
    pages = tiled_pages(segment["arenas"][0])
    tokens = capture["checkpoint_hidden"].shape[-2]
    inputs = [read_attention_checkpoint(pages, segment["layout"]["attention"][name],
              tokens=tokens, heads=heads, head_dim=args.head_dim)
              for name, heads in (("query", args.heads), ("key", args.kv_heads))]
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_native_qk_prefix import build_tt_lang_native_qk_prefix

    install_native_semantic_identity()
    device = torch_xla.device()
    q, k = torch_xla._XLAC._xla_tensors_from_aten(inputs, [str(device)] * 2)
    scale = math.sqrt(args.head_dim ** -0.5)
    reference = (q.float() * scale) @ (
        k.repeat_interleave(args.heads // args.kv_heads, dim=1).float() * scale
    ).transpose(-1, -2)
    torch_xla.sync(wait=True)
    reference_host = reference.cpu()
    owner = build_tt_lang_native_qk_prefix(sequence_length=tokens, query_heads=args.heads,
            kv_heads=args.kv_heads, head_dim=args.head_dim, input_scale=scale)
    output = torch.zeros(owner.output_shape, dtype=torch.float32, device=device)
    comparisons = []
    for _ in range(3):
        result = owner(q, k, output)
        torch_xla.sync(wait=True)
        actual = result.cpu()
        comparisons.append({"exact": torch.equal(actual.view(torch.uint8), reference_host.view(torch.uint8)),
                            "different": int((actual != reference_host).sum()),
                            "max_difference": float((actual - reference_host).abs().max())})
    report = {"diagnostic_only": True, "repetitions": comparisons,
              "physical_programs": owner.physical_programs,
              "input_scale": scale, "shape": list(q.shape)}
    torch.save({"report": report, "actual": actual, "reference": reference_host}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if all(c["exact"] for c in comparisons) else 1


if __name__ == "__main__":
    raise SystemExit(main())
