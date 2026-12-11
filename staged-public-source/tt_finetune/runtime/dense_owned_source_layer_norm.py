"""Private algorithm/statistics ownership for the actual BF16 LayerNorm graph.

TTNN BatchNormTraining updates running statistics in place. Original implicit
cached zero/one values can also be its affine identities. Keep immutable affine
row DATA and writable statistics separate, reusing qualified raw transport and
the original installed-device batch-normalization input VJP. No new numerical
kernel or distinct raw native_layer_norm_backward adjoint is substituted.
"""
import torch
from torch import nn

from .dense_input_edges import _isolated_modules
from .dense_native_affine_layer_norm import (
    DenseNativeAffineLayerNorm, DenseNativeAffineNormCheckpoint,
)
from .dense_native_layer_norm_caller import observe_native_layer_norm_caller


class OwnedSourceBF16LayerNorm(DenseNativeAffineLayerNorm):
    safe_default = False

    def __init__(self, module, *, rows, device, destinations, prefix, boundary):
        if (type(module) is not nn.LayerNorm or module.weight is None
                or module.weight.dtype != torch.bfloat16
                or module.bias is not None and module.bias.dtype != torch.bfloat16):
            raise ValueError("Owned source norm needs the actual direct BF16 affine LayerNorm")
        self._source_boundary = boundary
        # Discover the same actual callable on an isolated frozen metadata view.
        # Current model Parameters remain trainable and their original names/
        # identities are never replaced by these diagnostic affine operands.
        view = _isolated_modules(module)
        for name, value in module.named_parameters(recurse=False):
            view._parameters[name] = nn.Parameter(value.detach(), requires_grad=False)
        caller = observe_native_layer_norm_caller(view, hidden_width=module.normalized_shape[0])
        super().__init__(caller, module.weight.detach(),
            None if module.bias is None else module.bias.detach(), rows=rows,
            device=device, destinations=destinations, prefix=prefix)
        if self.device.type == "cpu":
            self.algorithm_scale = torch.ones(rows, dtype=torch.bfloat16)
            self.algorithm_offset = torch.zeros(rows, dtype=torch.bfloat16)
        self.statistic_sources = {}
        self.statistic_backings = {}
        self.running_mean = self.running_var = None
        self.statistic_snapshots = {}
        self.statistic_snapshot_sources = {}
        self.statistic_snapshot_backings = {}
        self._prepare_private_statistics()
        self.epsilon_rows, self.epsilon_scalar, self.width_scalar = self._boundary((
            torch.full((rows,), self.caller.epsilon, dtype=torch.bfloat16).to(self.device),
            torch.tensor(self.caller.epsilon, dtype=torch.bfloat16).to(self.device),
            torch.tensor(self.width, dtype=torch.bfloat16).to(self.device)))

    def _boundary(self, values):
        old = tuple(values)
        new = tuple(self._source_boundary(old))
        if len(new) != len(old) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                                     for a, b in zip(old, new, strict=True)):
            raise ValueError("Owned source norm boundary changed original typed operands")
        return new

    def _prepare_private_statistics(self):
        # A 32-row backing gives the existing qualified tile transport a real
        # physical matrix. Only its first row is the original logical vector.
        # The independently seeded DPS outputs distinguish writable stats even
        # when their initial words equal immutable algorithm zero/one DATA.
        values = {"running_mean": torch.zeros(32, self.rows, dtype=torch.bfloat16),
                  "running_var": torch.ones(32, self.rows, dtype=torch.bfloat16)}
        sources = self._boundary(tuple(value.to(self.device) for value in values.values()))
        self.statistic_sources = dict(zip(values, sources, strict=True))
        for name, source in self.statistic_sources.items():
            key = self.prefix + "." + name + "_private_matrix"
            destination = self.destinations.buffer(key, tuple(source.shape))
            if self.device.type == "cpu":
                destination.copy_(source)
                copied = destination
            else:
                from ..kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
                copied = build_tt_lang_dense_column_transport(rows=32, source_columns=self.rows,
                    order=tuple(range(self.rows)))(source, destination)
            source, copied, destination = self._boundary((source, copied, destination))
            self.statistic_sources[name] = source
            self.statistic_backings[name] = copied
            self.destinations.values[key] = destination
            logical, = self._boundary((copied[0, :],))
            setattr(self, name, logical)

    def bind_affine(self, weight, bias):
        for name, value in (("weight", weight), ("bias", bias)):
            if value is None and name == "bias" and not self.caller.has_bias:
                continue
            if (not isinstance(value, torch.Tensor) or value.shape != (self.width,)
                    or value.dtype != torch.bfloat16 or value.device != self.device):
                raise ValueError("Owned source norm needs actual current BF16 affine aliases")
        self.effective_weight, self.effective_bias = weight, bias

    def normalized_source(self, source):
        self._check(source)
        working = self._normalization_input(source)
        normalized, mean, rstd = torch.ops.aten.native_batch_norm.default(
            working.reshape(1, self.rows, self.width), self.algorithm_scale, self.algorithm_offset,
            self.running_mean, self.running_var, True, 1.0, self.caller.epsilon)
        # Momentum1 is the original actual TT BatchNormTraining descriptor.
        # Only the ownership of its otherwise-unobserved writable stats changes.
        if any(value.dtype != torch.bfloat16 or value.device != self.device
               for value in (normalized, mean, rstd)):
            raise ValueError("Owned source normalization changed original BF16 result/statistic types")
        return normalized.reshape(self.rows, self.width), mean.reshape(self.rows, 1), rstd.reshape(self.rows, 1)

    @torch.no_grad()
    def forward_source(self, source):
        self._check(source)
        widened = self._widen(source, "source_fp32")
        normalized, mean, rstd = self.normalized_source(source)
        # Actual14245 F.layer_norm affine descriptor: BF16 Multiply, then BF16
        # Add with bias on the left. Do not substitute a fused addcmul contract.
        output = normalized * self.effective_weight
        if self.effective_bias is not None:
            output = self.effective_bias + output
        saved = DenseNativeAffineNormCheckpoint(source, widened, mean, rstd, self.caller.sha256)
        return output, saved

    def _snapshot_statistic(self, name, value):
        if value.shape != (self.rows,) or value.dtype != torch.bfloat16 or value.device != self.device:
            raise ValueError("Source normalization statistic changed its actual typed vector port")
        padded = torch.nn.functional.pad(value.reshape(1, self.rows), (0, 0, 0, 31))
        key = self.prefix + ".input_vjp_" + name + "_snapshot"
        destination = self.destinations.buffer(key, tuple(padded.shape))
        if self.device.type == "cpu":
            destination.copy_(padded)
            copied = destination
        else:
            from ..kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
            copied = build_tt_lang_dense_column_transport(rows=32, source_columns=self.rows,
                order=tuple(range(self.rows)))(padded, destination)
        padded, copied, destination = self._boundary((padded, copied, destination))
        self.destinations.values[key] = destination
        snapshot, = self._boundary((copied[0, :],))
        self.statistic_snapshot_sources[name] = padded
        self.statistic_snapshot_backings[name] = copied
        self.statistic_snapshots[name] = snapshot
        return snapshot

    @torch.no_grad()
    def input_gradient(self, source, weight, bias, gradient, *, input_shape):
        """Replay exact saved source BF16 VJP with immutable constant ports.

        TT-XLA discards explicit running-stat inputs and introduces cached0/1;
        its generated backward aliases literal1 with writable variance. The
        exact original expression is retained, but immutable1/eps/width DATA
        and copied current mean/rstd cannot acquire that alias.
        """
        from .dense_source_batch_norm_adjoint import source_bf16_batch_norm_input_vjp
        _normalized, mean, rstd = self.normalized_source(source.reshape(self.rows, self.width))
        mean = self._snapshot_statistic("mean", mean.reshape(self.rows))
        rstd = self._snapshot_statistic("rstd", rstd.reshape(self.rows))
        result = source_bf16_batch_norm_input_vjp(source.reshape(1, self.rows, self.width), mean, rstd,
            weight, gradient.reshape(1, self.rows, self.width), one_rows=self.algorithm_scale,
            epsilon_rows=self.epsilon_rows, epsilon_scalar=self.epsilon_scalar, width_scalar=self.width_scalar)
        return result.reshape(input_shape)

    def boundary_tensors(self):
        return (*super().boundary_tensors(), *self.statistic_sources.values(),
                *self.statistic_backings.values(), self.running_mean, self.running_var,
                self.epsilon_rows, self.epsilon_scalar, self.width_scalar,
                *self.statistic_snapshots.values(), *self.statistic_snapshot_sources.values(),
                *self.statistic_snapshot_backings.values())

    def rebind_leaves(self, mapping):
        super().rebind_leaves(mapping)
        self.statistic_sources = {key: mapping[id(value)] for key, value in self.statistic_sources.items()}
        self.statistic_backings = {key: mapping[id(value)] for key, value in self.statistic_backings.items()}
        self.running_mean, self.running_var = mapping[id(self.running_mean)], mapping[id(self.running_var)]
        self.epsilon_rows, self.epsilon_scalar, self.width_scalar = (
            mapping[id(value)] for value in (self.epsilon_rows, self.epsilon_scalar, self.width_scalar))
        self.statistic_snapshots = {key: mapping[id(value)] for key, value in self.statistic_snapshots.items()}
        self.statistic_snapshot_sources = {key: mapping[id(value)] for key, value in self.statistic_snapshot_sources.items()}
        self.statistic_snapshot_backings = {key: mapping[id(value)] for key, value in self.statistic_snapshot_backings.items()}

    def provenance(self):
        return dict(contract="SOURCE_LAYER_NORM_PRIVATE_MUTABLE_STATISTICS_V1",
            caller=self.caller.provenance(), private_statistics=True,
            immutable_affine_identity_separate_from_writable_statistics=True,
            normalization_owner="existing_owned_source_BF16_normalization",
            input_VJP="literal_saved_original_TT_BF16_batch_norm_VJP_with_private_immutable_constant_ports",
            compiler_synthetic_running_statistics_not_trusted_immutable=True,
            current_mean_rstd_copied_before_reuse=True,
            distinct_raw_native_layer_norm_adjoint_used=False,
            affine_epilogue="literal_actual_source_BF16_multiply_then_bias_left_add",
            transport="existing_raw_word_column_transport_with_distinct_DPS_seeds",
            physical_statistics_logical_shape=[self.rows],
            retained_statistics_backing_shape=[32, self.rows],
            actual_physical_peak_and_alias_acceptance="PENDING", numerical_accepted=False)
