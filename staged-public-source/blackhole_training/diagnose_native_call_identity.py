"""Check that equal-shape native calls with different semantics stay distinct."""
import json
import torch
import tt_finetune  # noqa: F401
import torch_xla
import torch_xla.core.xla_model as xm
from tt_finetune.kernels.tt_lang_arena_page_copy import build_tt_lang_arena_page_copy


def main():
    hashes = set()
    exact = True
    source = torch.arange(96 * 32).reshape(96, 32).to(torch.bfloat16).to(xm.xla_device())
    destination = torch.zeros((32, 32), dtype=torch.bfloat16).to(xm.xla_device())
    for offset in (0, 1, 2, 0, 1, 2):
        owner = build_tt_lang_arena_page_copy(rows=32, columns=32, source_page_offset=offset)
        owner.return_functional_outputs = True
        result = owner(source, destination)
        graph_hash = bytes(torch_xla._XLAC._get_graph_hash([result])).hex()
        hashes.add(graph_hash)
        print(json.dumps({"offset": offset, "hash": graph_hash}), flush=True)
        print(torch_xla._XLAC._get_xla_tensors_text([result]), flush=True)
        print(torch_xla._XLAC._get_xla_tensors_hlo([result]), flush=True)
        host = result.cpu()
        print(json.dumps({"offset": offset, "first": float(host[0, 0])}), flush=True)
        expected = torch.arange(offset * 1024, (offset + 1) * 1024).reshape(32, 32).to(torch.bfloat16)
        exact &= torch.equal(host, expected)
    return 0 if exact and len(hashes) == 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
