"""Frozen affine prefix placement for the actual raw compiled-TT contract.

BF16 CPU constant folding and TT add/mul need not produce the same tie word.
Replay only the observed, input-independent frozen prefix on TT when CPU
constant evaluation is explicitly disabled. Never move evolving state here.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass, field, replace
import hashlib

import torch

from .dense_native_affine_layer_norm import prepare_frozen_affine
from .dense_native_layer_norm_caller import _decode, _OPS


def _hash(value):
    return None if value is None else hashlib.sha256(
        value.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class PreparedFrozenAffine:
    caller_sha256: str
    raw_weight: object = field(repr=False, compare=False)
    raw_bias: object = field(repr=False, compare=False)
    raw_hashes: tuple
    effective_weight: torch.Tensor = field(repr=False, compare=False)
    effective_bias: object = field(repr=False, compare=False)
    effective_hashes: tuple

    def validate(self, caller, weight, bias):
        if (caller.sha256 != self.caller_sha256 or weight is not self.raw_weight
                or bias is not self.raw_bias):
            raise ValueError('prepared frozen affine belongs to different actual raw state/caller')
        # Also check mutations, learned state and dtype/device before hashes.
        prepare_frozen_affine(caller, weight, bias)
        values = self.effective_weight, self.effective_bias
        if (any(not isinstance(v, torch.Tensor) or v.device.type != 'cpu'
                or v.dtype != torch.bfloat16 or v.requires_grad
                or v.shape != (caller.hidden_width,) for v in values if v is not None)
                or values[0] is None or (values[1] is not None) != caller.has_bias
                or tuple(map(_hash, (weight, bias))) != self.raw_hashes
                or tuple(map(_hash, values)) != self.effective_hashes):
            raise ValueError('prepared frozen affine changed its frozen BF16 words/geometry')
        return values

    def provenance(self):
        return dict(contract='actual_TT_observed_BF16_frozen_affine_prefix_v1',
            caller_sha256=self.caller_sha256, raw_affine_sha256=list(self.raw_hashes),
            effective_affine_sha256=list(self.effective_hashes),
            frozen_prefix_producer='TT_BF16_add_mul_detach_observed_DAG',
            CPU_constant_evaluation=False, retained_XLA_initialization_tensors=False,
            no_evolving_host_arithmetic=True, model_numerical_acceptance=False)


@torch.no_grad()
def prepare_tt_frozen_affine(norm, *, device):
    caller, weight, bias = norm.native_caller, norm.weight, norm.bias
    prepare_frozen_affine(caller, weight, bias)  # Established frozen CPU grammar guard only.
    device = torch.device(device)
    if device.type != 'xla':
        raise ValueError('TT frozen affine placement cannot use a CPU fallback')
    from .segmented_resident_engine import _device_data_leaves
    def retire(values):
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)
    operands = tuple(v for v in (weight, bias) if v is not None)
    raw = retire(v.to(device) for v in operands)
    bindings = {1: raw[0], 2: raw[1] if bias is not None else None}
    for node in caller.nodes[:caller.norm_node_index]:
        value = _OPS[node.operator](*(_decode(v, bindings) for v in node.args),
            **{k: _decode(v, bindings) for k, v in node.kwargs})
        if value.dtype != node.dtypes[0] or value.device != device or value.requires_grad:
            raise ValueError('TT frozen affine prefix changed an observed BF16 boundary')
        bindings[node.outputs[0]] = value
    values = tuple(_decode(v, bindings) for v in caller.nodes[caller.norm_node_index].args[2:4])
    roots = retire(v for v in values if v is not None)
    cpu = tuple(v.detach().cpu().contiguous() for v in roots)
    effective = cpu[0], cpu[1] if values[1] is not None else None
    if any(not bool(torch.isfinite(v).all()) for v in cpu):
        raise ValueError('TT frozen affine prefix returned nonfinite constants')
    result = PreparedFrozenAffine(caller.sha256, weight, bias, tuple(map(_hash, (weight, bias))),
        *effective, tuple(map(_hash, effective)))
    result.validate(caller, weight, bias)
    return result  # No device tensor, producer closure or evolving operand survives.


def bind_raw_gqa_affine_placement(canonical, profile, *, device, compile_options, memory_admission):
    from .dense_raw_affine_profile import DenseRawAffineNormProfile
    from .compiled_bf16_rotary_materialization import requires_tt_rotary_materialization
    if (torch.device(device).type != 'xla' or not isinstance(profile, DenseRawAffineNormProfile)
            or not profile.compact_gqa_geometry or not profile.compiled_gqa_adjoint):
        return profile, {}
    if compile_options is not None and not isinstance(compile_options, dict):
        raise ValueError('frozen affine placement needs actual selected compile options')
    options = None if compile_options is None else dict(compile_options)
    selected = options is not None and requires_tt_rotary_materialization(options)
    audit = dict(dense_raw_frozen_affine_compile_contract=dict(selected_worker_options=options,
        selected_producer='actual_TT_BF16_frozen_prefix' if selected else 'historical_CPU_frozen_prefix',
        no_model_or_sequence_dispatch=True, no_precision_option_change=True))
    if not selected:
        return profile, audit
    if profile.canonical is not canonical or profile.prepared_forward_affines:
        raise ValueError('frozen affine placement needs an unbound same-canonical profile')
    profile.validate(canonical, profile.physical_sequence_buckets[0])
    from .dense_raw_gqa_memory import raw_gqa_frozen_initialization_admission
    estimate,budget=raw_gqa_frozen_initialization_admission(canonical,profile,memory_admission)
    norms = [canonical.final_norm] + [n for layer in canonical.layers for n in (layer.input_norm, layer.post_norm)]
    # Only one norm prefix is live at a time, before decoder upload. Account
    # for tiled raw/temporary/output transports; never sum layer scratch peaks.
    reserve = max(64 * ((n.native_caller.hidden_width + 31) // 32 * 32)
        * (n.native_caller.norm_node_index + 4) for n in norms)
    if estimated_memory_rejected(max(estimate, reserve),budget):
        raise MemoryError('frozen affine startup exceeds unchanged guarded DRAM; NOT measured capacity')
    prepared = tuple((n.path, prepare_tt_frozen_affine(n, device=device)) for n in norms)
    result = replace(profile, prepared_forward_affines=prepared)
    result.validate(canonical, profile.physical_sequence_buckets[0])
    audit['dense_raw_frozen_affine_initialization'] = dict(source_derived_startup_reserve_bytes=reserve,
        estimated_phase_MAX_not_SUM_bytes=max(estimate, reserve), guarded_dram_bytes=budget,
        mutually_exclusive_with_decoder_upload_and_training=True, serial_norm_prefix_initialization=True,
        no_new_budget_or_runtime_reserve_credit=True, physical_peak_proven=False,
        all_normalization_scalar_formulas_UNCHANGED=True,
        historical_CPU_folded_FP32_unit_offset_owner_PRESERVED=True,
        selected_adjoint_affine_prefix='TT_BF16_forward_weight_then_FP32_widen',
        prepared_norms=[dict(path=path, **v.provenance()) for path, v in prepared])
    return result, audit
