"""Check operation arguments only. Numerical proof comes from installed training."""
from types import SimpleNamespace

import pytest
import torch

from tt_finetune.runtime.dense_ordinal_mha_attention import DenseOrdinalMHAAttention, OrdinalMHAPlan
from tt_finetune.runtime.dense_ordinal_mqa_attention import DenseOrdinalMQAAttention, OrdinalMQAPlan
from tt_finetune.runtime.dense_two_axis_phased_attention import DensePhasedTwoAxisAttention


def operands(*args):
    return args


operands._tt_lang_operation_entry = SimpleNamespace(operation_id="test")


@pytest.mark.parametrize("kind,plan", [(DenseOrdinalMHAAttention, OrdinalMHAPlan),
                                       (DenseOrdinalMQAAttention, OrdinalMQAPlan)])
@pytest.mark.parametrize("masked", [True, False])
def test_ordinal_operations_are_already_bound(kind, plan, masked):
    device = torch.device("xla:0")
    owner = kind(plan(4, 128, 64, 0.1, 8.0, "layer.attention", 1),
                 device=device, destinations=SimpleNamespace(device=device), boundary=tuple)
    masks = (object(),) if masked else ()
    owner.batch_attention_context = masks[0] if masked else None
    for outputs in (1, 2, 3):
        args = (object(), object(), *masks, *(object() for _ in range(outputs)))
        assert owner._call(operands, *args) == args
    assert owner.owner_ids == {"test"}


def test_phased_bindings_still_require_trailing_mask():
    owner = object.__new__(DensePhasedTwoAxisAttention)
    owner.owner_ids = set()
    owner.plan = SimpleNamespace(execution=object())
    owner.batch_attention_context = None
    with pytest.raises(RuntimeError, match="per-batch mask"):
        owner._call(operands, 1, 2)
    assert not owner.owner_ids
    owner.batch_attention_context = object()
    assert owner._call(operands, 1, 2) == (1, 2, owner.batch_attention_context)
    owner.plan.execution = None
    assert owner._call(operands, 1, 2) == (1, 2)
