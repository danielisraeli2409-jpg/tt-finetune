"""Compare forward/recomputed attention scaling on captured native operands."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.compare_resident_forward_layers import tiled_pages, decode_matrix


def read_attention_checkpoint(pages, region, *, tokens, heads, head_dim):
    """Decode the head-major attention ABI, not the token-major residual ABI."""
    matrix = decode_matrix(pages, offset=region["page_offset"],
                           rows=tokens * heads, columns=head_dim)
    return matrix.reshape(1, heads, tokens, head_dim).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--valid-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = torch.load(args.capture, weights_only=False, map_location="cpu")
    segment = capture["segments"][0]
    pages = tiled_pages(segment["arenas"][0])
    rows = capture["checkpoint_hidden"].shape[-2]
    layout = segment["layout"]["attention"]

    def read(name, heads):
        # Attention checkpoint pages are head-major, unlike layer residual
        # matrices. Q/K have already passed through the native RoPE owner.
        return read_attention_checkpoint(pages, layout[name], tokens=rows,
                                         heads=heads, head_dim=args.head_dim)

    q, k, v = read("query", args.heads), read("key", args.kv_heads), read("value", args.kv_heads)
    expected = read("head_output", args.heads)
    k = k.repeat_interleave(args.heads // args.kv_heads, dim=1)
    v = v.repeat_interleave(args.heads // args.kv_heads, dim=1)
    import torch_xla

    device = torch_xla.device()
    qd, kd, vd = torch_xla._XLAC._xla_tensors_from_aten(
        [q.float(), k.float(), v.float()], [str(device)] * 3)
    mask = torch.full((1, 1, rows, rows), float("-inf"), dtype=torch.float32)
    mask.masked_fill_(torch.ones(rows, rows, dtype=torch.bool).tril(), 0)
    mask[..., args.valid_tokens:] = float("-inf")
    md = mask.to(device)
    scale = args.head_dim ** -0.5
    results = {}
    for name in ("post", "pre"):
        if name == "post":
            score = (qd @ kd.transpose(-1, -2)) * scale
        else:
            score = (qd * math.sqrt(scale)) @ (kd * math.sqrt(scale)).transpose(-1, -2)
        probability = torch.softmax(score + md, dim=-1)
        output = (probability @ vd).to(torch.bfloat16)
        torch_xla.sync(wait=True)
        results[name] = {"score": score.cpu(), "head_output": output.cpu()}

    def compare(x, y):
        return {"exact": torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)),
                "different": int((x != y).sum()), "elements": x.numel(),
                "max_difference": float((x.float() - y.float()).abs().max())}

    useful = (..., slice(0, args.valid_tokens), slice(None))
    report = {"diagnostic_only": True, "shape": list(q.shape),
              "score_pre_vs_post": compare(results["pre"]["score"], results["post"]["score"]),
              "head_pre_vs_post": compare(results["pre"]["head_output"][useful], results["post"]["head_output"][useful]),
              "post_vs_native_checkpoint": compare(results["post"]["head_output"][useful], expected[useful]),
              "pre_vs_native_checkpoint": compare(results["pre"]["head_output"][useful], expected[useful])}
    torch.save({"report": report, "results": results, "native_head": expected}, args.output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
