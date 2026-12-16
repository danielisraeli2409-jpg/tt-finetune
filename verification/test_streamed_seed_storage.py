"""Streamed Layerwise destinations retain the exact tagged upload contract."""
import gc

import pytest
import torch

from tt_finetune.runtime.streamed_state import upload_streamed_seed


@pytest.mark.parametrize("tail", [0, 2, 4096, 4098, 98302])
def test_host_page_edges_and_heap_fallback_retain_the_same_words(monkeypatch, tail):
    from tt_finetune.runtime import streamed_state

    size = 2 * 1024**2 + tail
    shape = (1, size // 2)
    tag = (0.25, -0.0, 1.0)
    active = upload_streamed_seed(torch.device("cpu"), shape, torch.bfloat16, tag)
    monkeypatch.setattr(streamed_state, "_host_hugepage_size", lambda: None)
    original = upload_streamed_seed(torch.device("cpu"), shape, torch.bfloat16, tag)
    assert active.untyped_storage().nbytes() == original.untyped_storage().nbytes() == size
    assert torch.equal(active.view(torch.uint8), original.view(torch.uint8))
    active[0, -1] = 1
    assert original[0, -1] == 0


@pytest.mark.parametrize("dtype,shape", [
    (torch.float32, (32, 32)), (torch.bfloat16, (128, 64)),
    (torch.bfloat16, (4096, 4096)), (torch.bfloat16, (8192, 2049)),
])
def test_distinct_zeroed_storage_and_exact_prefix(dtype, shape):
    tag = (-0.0, 1.00390625, -2.01171875, 17 / 128, 0.125, 255.0)
    a = upload_streamed_seed(torch.device("cpu"), shape, dtype, tag)
    b = upload_streamed_seed(torch.device("cpu"), shape, dtype, ())
    gc.collect()
    assert a.is_contiguous() and b.is_contiguous()
    assert a.dtype == b.dtype == dtype
    assert a.shape == b.shape == shape
    assert a.data_ptr() != b.data_ptr()
    original = torch.zeros(shape, dtype=dtype)
    original.reshape(-1)[:len(tag)] = torch.tensor(tag, dtype=dtype)
    assert torch.equal(a.view(torch.uint8), original.view(torch.uint8))
    a[-1, -1] = 55
    assert not torch.count_nonzero(b.view(torch.uint8))


@pytest.mark.parametrize("shape,dtype", [
    ((64, 32), torch.bfloat16), ((512, 1024), torch.bfloat16),
    ((2048, 8192), torch.bfloat16), ((1024, 1024), torch.float32),
])
def test_dense_projection_upload_preserves_serial_and_retired_tensor(shape, dtype):
    from tt_finetune.runtime.dense_projection import DenseDestinations

    namespace = 2**46 + 367
    cache = DenseDestinations(torch.device('cpu'), namespace=namespace)
    def expected(serial):
        value = torch.zeros(shape, dtype=dtype)
        marker = (namespace << 24) | serial
        digits = [((marker >> (7 * i)) & 127) / 128 for i in range(11)]
        value.view(-1)[:12].copy_(torch.tensor([*digits, 1.0], dtype=dtype))
        return value.view(torch.uint8)
    first = cache.buffer('lhs', shape, dtype)
    second = cache.buffer('rhs', shape, dtype)
    assert torch.equal(first.view(torch.uint8), expected(1))
    assert torch.equal(second.view(torch.uint8), expected(2))
    assert first is cache.buffer('lhs', shape, dtype)
    with pytest.raises(RuntimeError, match='completed enclosing tensor boundary'):
        cache.release_after_boundary(['lhs'], retired_tensors=[second])
    cache.release_after_boundary(['lhs'], retired_tensors=[first])
    first.fill_(17)
    again = cache.buffer('lhs', shape, dtype)
    gc.collect()
    assert len({first.data_ptr(), second.data_ptr(), again.data_ptr()}) == 3
    assert torch.equal(again.view(torch.uint8), expected(1))
    assert torch.equal(second.view(torch.uint8), expected(2))
    assert torch.all(first == 17)
    with pytest.raises(ValueError, match="geometry changed"):
        cache.buffer("lhs", (32, 32), dtype)
