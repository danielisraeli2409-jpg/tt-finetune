"""Physical lifetime checks independent of the compiler's cell names."""
import pytest

from native_engine.activation_lifetime_replay import KEY, _has_retirement_boundary, verify_lifetimes


def test_replay_only_after_enqueued_producer_can_retire():
    # A cut runs before its event, including when it is the first consumer.
    assert not _has_retirement_boundary([], 7, 31)
    assert not _has_retirement_boundary([2, 7, 32], 7, 31)
    assert _has_retirement_boundary([7, 8], 7, 31)
    assert _has_retirement_boundary([4, 31, 32], 7, 31)


def test_adjoint_replay_requires_fresh_storage_and_the_unmodified_saved_owner():
    program = {
        "cell_labels": [52, 61, 64, 91],
        KEY: {"blocks": {"first": [
            dict(producer=7, original=15, replay_before=31, source=52, outputs=[61, 64]),
        ]}},
    }
    # The receipt prefix is kind, block, step, event, binary, slot, physical generation.
    rows = [
        (2, 1, 1, 7, 15, 0, 101),
        (2, 1, 1, 7, 15, 1, 102),
        (2, 1, 1, 7, 15, 2, 103),
        (1, 1, 1, 9, 17, 0, 102),
        (1, 1, 1, 9, 17, 0, 103),
        (2, 1, 1, 31, 29, 0, 101),
        (2, 1, 1, 31, 29, 1, 204),
        (2, 1, 1, 31, 29, 2, 205),
    ]

    def check(receipts):
        verify_lifetimes(program, dict(allocation_receipt_blocks={"first": 1}, allocation_receipts=receipts))

    check(rows)
    for invalid in (
        rows[:3] + rows[4:],  # retained result
        rows[:3] + [(2, 1, 1, 8, 16, 3, 102)] + rows[3:],  # second consumer
        rows[:5] + [(2, 1, 1, 13, 18, 3, 101)] + rows[5:],  # saved operand mutated or used
        rows[:5] + [(2, 1, 1, 31, 29, 0, 199)] + rows[6:],  # recycled source address
        rows[:-1] + [(2, 1, 1, 31, 29, 2, 204)],  # overlapping replay
        rows[:-1] + [(2, 1, 1, 31, 14, 2, 205)],  # result from a different program
    ):
        with pytest.raises(ValueError):
            check(invalid)
