"""Check device-leaf and page-copy value preservation on synthetic tensors."""
import json
from types import SimpleNamespace

import torch
import tt_finetune  # noqa: F401
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.tt_lang_arena_page_copy import build_tt_lang_arena_page_copy
from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
from tt_finetune.runtime.execution_runtime import ResidentCausalLMExecutor


def main():
    failed = False
    device = xm.xla_device()
    executor = object.__new__(ResidentCausalLMExecutor)
    executor.engine = SimpleNamespace(canonicalize_device_tensors=lambda *ts: _device_data_leaves(ts))
    for dtype in (torch.bfloat16, torch.float32):
        for rows in (32, 3520, 7104, 270336):
            host = torch.arange(rows * 32).remainder(251).reshape(rows, 32).to(dtype)
            source = host.to(device)
            leaf = _device_data_leaves((source,))[0]
            print(json.dumps({"phase": "leaf", "dtype": str(dtype), "rows": rows,
                              "device": str(leaf.device), "exact": torch.equal(leaf.cpu(), host)}), flush=True)
            failed |= not torch.equal(leaf.cpu(), host)
            owner = build_tt_lang_arena_page_copy(rows=rows, columns=32, source_page_offset=0)
            result = owner(leaf, torch.zeros_like(host).to(device))
            output = _device_data_leaves((result,))[0]
            direct = output.cpu().clone()
            observed = executor.bounded_to_cpu(output)
            print(json.dumps({"phase": "copy", "dtype": str(dtype), "rows": rows,
                              "device": str(output.device), "exact": torch.equal(observed, host),
                              "direct_exact": torch.equal(direct, host),
                              "samples": [(r, float(observed[r, 0]), float(host[r, 0]))
                                          for r in range(0, rows, 65536)],
                              "mismatches": int((observed != host).sum())}), flush=True)
            failed |= not torch.equal(observed, host) or not torch.equal(direct, host)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
