"""Typed flat projected-channel Q/K norms, distinct from per-head norms."""
from dataclasses import dataclass

import torch
from torch import nn

from .dense_rms_norm_caller import DenseRMSNormCaller, observe_rms_norm_caller


@dataclass(frozen=True)
class DenseFlatQKNormObservation:
    query_attribute: str
    key_attribute: str
    query_caller: DenseRMSNormCaller
    key_caller: DenseRMSNormCaller

    def __post_init__(self):
        if (not self.query_attribute or not self.key_attribute or self.query_attribute == self.key_attribute
                or not isinstance(self.query_caller, DenseRMSNormCaller)
                or not isinstance(self.key_caller, DenseRMSNormCaller)):
            raise ValueError('flat Q/K norm needs distinct actual typed callers')

    def provenance(self):
        return dict(contract='actual_flat_projected_qk_rms_before_head_reshape_v1',
            query_attribute=self.query_attribute, key_attribute=self.key_attribute,
            query_width=self.query_caller.hidden_width, key_width=self.key_caller.hidden_width,
            query_caller_sha256=self.query_caller.sha256, key_caller_sha256=self.key_caller.sha256,
            native_numerical_accepted=False)


class _ObservedFlatNorm(nn.Module):
    """Structural identity ONLY after separately capturing the real norm DAG.

    No live model is patched. Constant-projection lineage must reach this norm
    DIRECTLY at (B,T,heads*D), not after a head view, RoPE or other arithmetic.
    The containing attention observer still owns its actual SDPA arithmetic.
    """
    def __init__(self, observer, role, width):
        super().__init__()
        self.observer, self.role, self.width = observer, role, width

    def forward(self, value):
        if (value is not self.observer.flat_projected.get(self.role)
                or value.ndim != 3 or value.shape[0] != 1 or value.shape[-1] != self.width
                or value.dtype != torch.bfloat16):
            raise ValueError('flat Q/K norm must directly consume its full projected channels before head reshape')
        self.observer.flat_norm_calls[self.role] += 1
        return value


def observe_mapped_flat_qk_norm(model, mapping, descriptor):
    if not mapping.query_norm_path or not mapping.key_norm_path:
        raise ValueError('flat Q/K norm observation requires both actual mapped consumers')
    query = observe_rms_norm_caller(model.get_submodule(mapping.query_norm_path),
        hidden_width=descriptor.attention_heads * descriptor.head_dimension)
    key = observe_rms_norm_caller(model.get_submodule(mapping.key_norm_path),
        hidden_width=descriptor.kv_heads * descriptor.head_dimension)
    return DenseFlatQKNormObservation(mapping.query_norm_path.removeprefix(mapping.attention_path + '.'),
        mapping.key_norm_path.removeprefix(mapping.attention_path + '.'), query, key)
