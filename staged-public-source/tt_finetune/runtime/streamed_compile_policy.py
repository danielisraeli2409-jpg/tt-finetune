"""Geometry-based constant placement for the streamed BF16 public loss graph."""

# CPU-hoisted constants use x86-64 PC-relative relocations. Reserve half the
# signed 2 GiB reach for other constants/alignment in the same object. This is
# an admission budget, not an estimate of available host or device memory.
HOST_CONSTANT_BUDGET_BYTES = 1 << 30


def streamed_compile_policy(*, physical_sequences, batch_size, vocabulary_size):
    """Use actual tokenized geometry, never the user's maximum context ceiling.

    The public shifted CE lowering can hoist a float32 [B*(S-1), V] constant.
    Avoid that placement when its byte extent exceeds the host-object budget.
    Precision, optimization level and the loss computation are unchanged.
    Small jobs retain the exact previous compile-option mapping.
    """
    for name, value in (("batch_size", batch_size), ("vocabulary_size", vocabulary_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    sequences = tuple(physical_sequences)
    if not sequences or any(isinstance(s, bool) or not isinstance(s, int) or s < 32 or s % 32
                            for s in sequences):
        raise ValueError("actual physical sequences must be nonempty positive tile multiples")
    sequences = sorted(set(sequences))
    estimate = batch_size * (max(sequences) - 1) * vocabulary_size * 4
    options = dict(optimization_level=1, math_fidelity="hifi4", fp32_dest_acc_en=True)
    avoid_host_constant = estimate >= HOST_CONSTANT_BUDGET_BYTES
    if avoid_host_constant:
        options["enable_const_eval_on_cpu"] = False
    return dict(options=options, physical_sequence_buckets=sequences,
                batch_size=batch_size, vocabulary_size=vocabulary_size,
                estimated_shifted_loss_constant_bytes=estimate,
                host_constant_budget_bytes=HOST_CONSTANT_BUDGET_BYTES,
                reason=("shifted_loss_constant_exceeds_host_object_budget" if avoid_host_constant
                        else "preserve_default_constant_placement"))
