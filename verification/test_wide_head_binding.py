"""Only the real elected FP32 affine caller may omit the BF16 transpose."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from native_engine.numerical_owners.frozen_saved_head_nll import _bind_wide_head
from tt_finetune.runtime.segmented_resident_engine import symbolic_streamed_boundaries

pytestmark = pytest.mark.skipif(Path("/dev/tenstorrent").exists(), reason="requires device-hidden HOST compiler scope")


def test_wide_bf16_preserves_original_transpose_and_ledger():
    words = torch.arange(128, dtype=torch.bfloat16).reshape(4, 32)
    original = {"estimated_device_bytes": 12345}
    shape = SimpleNamespace(device=torch.device("xla:0"))
    edges = SimpleNamespace(lm_head_weight=shape, lm_head_weight_t=None,
                            head_contracts={32: {"caller_dtype": "bf16"}})
    selection = dict(candidate=original, output=SimpleNamespace(lm_head_weight_t=words))
    calls = []

    def bind(role, tensor):
        calls.append(role)
        return tensor

    with symbolic_streamed_boundaries(None, bind):
        assert _bind_wide_head(selection, edges, None, [32]) is False
        assert selection["callers"] == ["bf16"]
        assert "memory" not in selection and original == {"estimated_device_bytes": 12345}
        assert edges.lm_head_weight_t is words and calls == ["causal.head_transposed"]
        with pytest.raises(ValueError, match="Unproven"):
            _bind_wide_head(selection, edges, None, [32])


@pytest.mark.parametrize("election", [{}, {32: {"caller_dtype": "unknown"}}])
def test_missing_head_precision_never_selects_saved_storage(election):
    edges = SimpleNamespace(lm_head_weight_t=None, head_contracts=election)
    with symbolic_streamed_boundaries(None, None), pytest.raises(ValueError, match="Unproven|Missing"):
        _bind_wide_head({"candidate": {}}, edges, None, [32])
