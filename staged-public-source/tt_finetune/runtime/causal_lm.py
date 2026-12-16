"""Real causal-LM edges for the experimental resident runtime resident stack.

The resident runtime core owns the homogeneous decoder-layer stack.  This module owns
the deliberately small model-facing boundary that was previously represented
by a synthetic ``dHidden`` seed:

``token embedding -> resident layers -> final RMSNorm -> LM head -> loss``.

Only the gradient with respect to the final hidden state is requested from
autograd.  Frozen embedding, normalization and vocabulary weights therefore
do not acquire parameter gradients or duplicate optimizer state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def causal_evaluation_loss(edges, hidden, labels, *, materialize=None):
    """Run the original read-only head and next-token loss on committed parameters."""
    from .public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY

    logits = (edges.project_logits(hidden) if hasattr(edges, "project_logits") else
              F.linear(edges.final_norm(hidden), edges.lm_head_weight))
    nll = getattr(edges, "_public_bf16_nll_binding", None)
    if nll is not None and nll.policy == BATCHED_WORD_HANDOFF_POLICY:
        prepared = nll.prepare_evaluation(logits, labels)
        del logits
        return nll.finish_evaluation(prepared)

    loss = F.cross_entropy(logits[:, :-1].reshape(-1, edges.vocabulary_size),
                           labels[:, 1:].reshape(-1), ignore_index=edges.ignored_index)
    if materialize is not None:
        materialize(loss)
    return loss


def _decoder(model: nn.Module) -> nn.Module:
    candidates = (
        "base_model.model.model",
        "model.model",
        "model",
    )
    for path in candidates:
        value: object = model
        try:
            for component in path.split("."):
                value = getattr(value, component)
        except AttributeError:
            continue
        if isinstance(value, nn.Module) and hasattr(value, "layers"):
            return value
    raise ValueError("could not locate the decoder model")


@dataclass(frozen=True)
class CausalLMHostEdges:
    """Detached host representation of the frozen model edges."""

    embedding_weight: torch.Tensor
    final_norm_weight: torch.Tensor
    lm_head_weight: torch.Tensor
    lm_head_weight_t: torch.Tensor | None
    final_norm_epsilon: float
    ignored_index: int = -100
    final_norm_kind: str = "rms_norm"
    final_norm_bias: torch.Tensor | None = None

    @classmethod
    def from_model(
        cls, model: nn.Module, *, ignored_index: int = -100, host_lookup_only: bool = False,
    ) -> "CausalLMHostEdges":
        if type(host_lookup_only) is not bool:
            raise ValueError("Causal-edge HOST lookup selection must be boolean")
        decoder = _decoder(model)
        input_embedding = model.get_input_embeddings()
        output_embedding = model.get_output_embeddings()
        final_norm = getattr(decoder, "norm", None)
        if not isinstance(input_embedding, nn.Module):
            raise ValueError("model has no input embedding module")
        if not isinstance(output_embedding, nn.Module):
            raise ValueError("model has no output embedding module")
        if not isinstance(final_norm, nn.Module):
            raise ValueError("decoder has no final normalization module")
        try:
            embedding_weight = input_embedding.weight.detach()
            lm_head_weight = output_embedding.weight.detach()
            final_norm_weight = final_norm.weight.detach()
            if hasattr(final_norm,"variance_epsilon"):
                norm_kind,epsilon = "rms_norm",float(final_norm.variance_epsilon)
            elif hasattr(final_norm,"normalized_shape") and hasattr(final_norm,"eps"):
                norm_kind,epsilon = "layer_norm",float(final_norm.eps)
            else:
                raise ValueError("unsupported final normalization semantic")
            norm_bias = getattr(final_norm,"bias",None)
        except AttributeError as exc:
            raise ValueError("unsupported causal-LM edge modules") from exc
        if embedding_weight.ndim != 2 or lm_head_weight.ndim != 2:
            raise ValueError("embedding and LM-head weights must be matrices")
        if embedding_weight.shape[1] != lm_head_weight.shape[1]:
            raise ValueError("input embedding and LM head hidden sizes differ")
        if final_norm_weight.shape != (embedding_weight.shape[1],):
            raise ValueError("final RMSNorm weight has the wrong hidden size")
        dtype = embedding_weight.dtype
        if dtype != torch.bfloat16:
            raise ValueError("resident runtime causal-LM edges require BF16 weights")
        if lm_head_weight.dtype != dtype or final_norm_weight.dtype != dtype:
            raise ValueError("resident runtime causal-LM edge dtypes differ")
        if norm_kind == "rms_norm" and norm_bias is not None:
            raise ValueError("final RMSNorm bias is not represented")
        if norm_bias is not None and (norm_bias.shape != final_norm_weight.shape or norm_bias.dtype != dtype):
            raise ValueError("final normalization bias has inconsistent geometry/dtype")
        embedding_weight = embedding_weight.cpu().contiguous()
        lm_head_weight = lm_head_weight.cpu().contiguous()
        return cls(
            embedding_weight=embedding_weight,
            final_norm_weight=final_norm_weight.cpu().contiguous(),
            lm_head_weight=lm_head_weight,
            lm_head_weight_t=None if host_lookup_only else lm_head_weight.transpose(0, 1).contiguous(),
            final_norm_epsilon=epsilon,
            ignored_index=ignored_index,
            final_norm_kind=norm_kind,
            final_norm_bias=norm_bias.detach().cpu().contiguous() if norm_bias is not None else None,
        )

    def to(self, device: torch.device, *, include_transposed_head: bool = True,
           host_lookup_only: bool = False) -> "CausalLMDeviceEdges":
        from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input

        symbolic = building_symbolic_streamed_graph()
        if type(host_lookup_only) is not bool:
            raise ValueError("Causal-edge HOST lookup selection must be boolean")
        if host_lookup_only and (symbolic or device.type != "xla" or self.final_norm_kind != "rms_norm"
                                 or self.final_norm_bias is not None or self.lm_head_weight_t is not None):
            raise ValueError("HOST lookup-only storage requires the actual streamed XLA RMS head")
        if not host_lookup_only and include_transposed_head and self.lm_head_weight_t is None:
            raise ValueError("Legacy full causal-edge upload requires its original transposed head")
        if type(include_transposed_head) is not bool or not (include_transposed_head or symbolic):
            raise ValueError("The saved-head symbolic upload must explicitly bind its head storage")

        # Keep one copy when input embeddings and the LM head are tied.  The
        # identity is detected before either host tensor is transferred.
        tied = (
            self.embedding_weight.untyped_storage().data_ptr()
            == self.lm_head_weight.untyped_storage().data_ptr()
        )
        if device.type == "xla" and not symbolic:
            # Individual ``Tensor.to(xla)`` calls synchronize their own XLA
            # transfer graphs.  For a vocabulary edge this can leave a later
            # transfer waiting behind hundreds of thousands of tiled pages;
            # Qwen's tied embedding plus transposed LM head did not complete
            # in twenty minutes.  PJRT's batched ATen transfer API admits the
            # same immutable buffers as one device-data transaction (under a
            # second on the same P150a geometry) and does not alter their
            # values or physical consumer ABI.
            import torch_xla

            if host_lookup_only:
                host_values = [self.final_norm_weight, self.lm_head_weight]
            else:
                host_values = [self.embedding_weight, self.final_norm_weight]
                if not tied:
                    host_values.append(self.lm_head_weight)
                host_values.append(self.lm_head_weight_t)
            device_values = torch_xla._XLAC._xla_tensors_from_aten(
                host_values,
                [str(device)] * len(host_values),
            )
            if host_lookup_only:
                final_norm, lm_head = device_values
                embedding = lm_head_t = None
            else:
                embedding, final_norm = device_values[:2]
                lm_head = embedding if tied else device_values[2]
                lm_head_t = device_values[-1]
        else:
            embedding = stream_initialized_input("causal.embedding", self.embedding_weight, device)
            final_norm = stream_initialized_input("causal.final_norm.weight", self.final_norm_weight, device)
            lm_head = embedding if tied else stream_initialized_input("causal.head", self.lm_head_weight, device)
            lm_head_t = None
            if include_transposed_head:
                lm_head_t = stream_initialized_input("causal.head_transposed", self.lm_head_weight_t, device)
        return CausalLMDeviceEdges(
            embedding_weight=embedding,
            embedding_weight_host=self.embedding_weight,
            final_norm_weight=final_norm,
            lm_head_weight=lm_head,
            lm_head_weight_t=lm_head_t,
            final_norm_epsilon=self.final_norm_epsilon,
            ignored_index=self.ignored_index,
            final_norm_kind=self.final_norm_kind,
            final_norm_bias=(None if self.final_norm_bias is None else
                             stream_initialized_input("causal.final_norm.bias", self.final_norm_bias, device)),
        )


@dataclass(frozen=True)
class CausalLMDeviceEdges:
    """Frozen device tensors and the exact Hugging Face causal-loss spelling."""

    embedding_weight: torch.Tensor | None
    embedding_weight_host: torch.Tensor | None
    final_norm_weight: torch.Tensor
    lm_head_weight: torch.Tensor
    lm_head_weight_t: torch.Tensor | None
    final_norm_epsilon: float
    ignored_index: int = -100
    final_norm_kind: str = "rms_norm"
    final_norm_bias: torch.Tensor | None = None

    @property
    def vocabulary_size(self) -> int:
        return int(self.lm_head_weight.shape[0])

    @property
    def hidden_features(self) -> int:
        return int(self.lm_head_weight.shape[1])

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embedding_weight is None:
            raise RuntimeError("This streamed Layerwise executor requires the admitted HOST row lookup")
        return F.embedding(input_ids, self.embedding_weight)

    def embed_host(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Gather the frozen token edge before the bounded device stack.

        TT-XLA's generic gather of a vocabulary-scale embedding table creates
        a disproportionately large standalone compilation boundary.  The
        embedding is frozen and a gather performs no arithmetic, so selecting
        the same BF16 rows on the host is bit-identical.  Only the compact
        ``B x S x H`` activation is then admitted to the native resident
        stack; decoder forward/backward and all trainable state remain owned
        by the accelerator runtime.
        """

        if self.embedding_weight_host is None:
            raise RuntimeError("resident host embedding table is unavailable")
        if input_ids.device.type != "cpu":
            raise ValueError("resident host embedding requires host token IDs")
        return F.embedding(input_ids, self.embedding_weight_host)

    def final_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.final_norm_kind == "layer_norm":
            from tt_finetune.integration.stable_layer_norm import _StableLayerNormFunction
            beta = self.final_norm_bias
            if beta is None:
                beta = torch.zeros_like(self.final_norm_weight)
            return _StableLayerNormFunction.apply(hidden_states,self.final_norm_weight,beta,self.final_norm_epsilon)
        if self.final_norm_kind != "rms_norm":
            raise ValueError("unknown frozen final normalization semantic")
        # This is the literal Qwen2/SmolLM2 RMSNorm order in the installed
        # Transformers version.  In particular, the reduction and rsqrt are
        # FP32 and the result is rounded back to BF16 before multiplication by
        # the BF16 gamma vector.
        input_dtype = hidden_states.dtype
        value = hidden_states.to(torch.float32)
        variance = value.pow(2).mean(-1, keepdim=True)
        value = value * torch.rsqrt(variance + self.final_norm_epsilon)
        return self.final_norm_weight * value.to(input_dtype)

    def loss_and_top_gradient(
        self,
        final_hidden: torch.Tensor,
        labels: torch.Tensor,
        *,
        loss_contract: str = "hf_float32",
        backward_hidden: torch.Tensor | None = None,
        compiled_backward_math: bool = False,
        loss_divisor: int = 1,
        deferred_backward_hidden=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .loss_backward import loss_for_backward, loss_divisor_options
        divisor_options = loss_divisor_options(loss_divisor)
        if loss_contract not in {"hf_float32", "public_logits"}:
            raise ValueError(f"unknown causal loss contract: {loss_contract}")
        nll_binding = getattr(self, '_public_bf16_nll_binding', None)
        deferred = deferred_backward_hidden is not None
        if deferred and (not callable(deferred_backward_hidden) or backward_hidden is not None
                or not compiled_backward_math or loss_contract != "public_logits"
                or nll_binding is None or not nll_binding.loss_before_decoder_replay):
            raise ValueError('deferred decoder replay requires the selected bounded public loss')
        replayed_head = deferred or backward_hidden is not None
        if compiled_backward_math and not replayed_head:
            raise ValueError("compiled backward math requires recomputed hidden")
        if final_hidden.shape[-1] != self.hidden_features:
            raise ValueError("final hidden size does not match the LM head")
        if labels.shape != final_hidden.shape[:-1]:
            raise ValueError("labels must match the hidden token dimensions")
        if backward_hidden is not None and (
            backward_hidden.shape != final_hidden.shape
            or backward_hidden.dtype != final_hidden.dtype
            or backward_hidden.device != final_hidden.device
        ):
            raise ValueError("recomputed hidden must preserve shape, dtype and device")

        # The resident core has a manually owned backward, so this is an
        # intentional local autograd leaf.  It builds only the final
        # RMSNorm/head/loss -> dHidden graph and never traverses decoder layers.
        hidden_leaf = final_hidden.detach().requires_grad_(True)
        coupled_head = getattr(self, '_coupled_norm_head_logits', None)
        select_coupled_head = getattr(self, '_select_coupled_norm_head', None)
        if select_coupled_head is not None:
            coupled_head = select_coupled_head(final_hidden)
        if coupled_head is None:
            # Retain these existing locals and their lifetime in the default
            # path: factoring through another Tensor-returning helper can
            # change which rounding boundaries the compiler materializes.
            normalized = self.final_norm(hidden_leaf)
            logits = F.linear(normalized, self.lm_head_weight)
        else:
            logits = coupled_head(hidden_leaf, save_backward=not replayed_head)
        if replayed_head:
            import os
            if os.environ.get("TT_FINETUNE_DIAGNOSTIC_HEAD_FENCE") == "1":
                # Match the unmodified reference's materialized full-logit
                # boundary. Diagnostic only: do not admit a host round-trip
                # as the eventual native training solution.
                logits = logits.detach().cpu().to(final_hidden.device)
            # Original forward logits determine the public loss. The compiler
            # may use numerically different rematerialized hidden values for
            # final-normalization backward; never replace the reported loss
            # with the loss of that replay.
            logits = logits.detach().requires_grad_(True)

        if nll_binding is not None:
            if loss_contract != "public_logits":
                raise ValueError("selected private NLL requires the public BF16 loss contract")
            if getattr(nll_binding, 'requires_reported_logit_handoff', False):
                if not replayed_head or not compiled_backward_math:
                    raise ValueError('reported-logit handoff cannot replace a non-replayed head graph')
                prepared = nll_binding.prepare_logprob(logits, labels, loss_contract=loss_contract,
                    backward_hidden=final_hidden if deferred else backward_hidden,
                    before_decoder_replay=deferred, **divisor_options)
                del logits
                # Reported LP is complete. Its old head/norm graph has no
                # backward consumer: the paired replay owns that derivative.
                # Preserve these exact locals in every unselected path.
                del hidden_leaf
                if coupled_head is None:
                    del normalized
                loss, logit_gradient = nll_binding.finish_prepared(prepared)
                if deferred:
                    backward_hidden = deferred_backward_hidden()
                    nll_binding.require_completed_decoder_replay(backward_hidden, reported=final_hidden)
            else:
                loss, logit_gradient = nll_binding.loss_and_logit_gradient(
                    logits, labels, loss_contract=loss_contract, **divisor_options,
                )
            if backward_hidden is None:
                top_gradient, = torch.autograd.grad(logits, hidden_leaf, grad_outputs=logit_gradient)
                return loss, top_gradient
        elif loss_contract == "public_logits":
            # TorchXlaTrainingOps computes CE itself, not ForCausalLMLoss.
            # Preserve its logit dtype and S-1 reduction geometry exactly.
            # Resident labels include the first ignored position, unlike the
            # safe worker's already-shifted label tensor.
            loss_logits = logits[..., :-1, :].contiguous().reshape(
                -1, self.vocabulary_size
            )
            shifted_labels = labels[..., 1:].contiguous().reshape(-1)
        else:
            # Preserve the existing standalone HF ForCausalLMLoss contract.
            loss_logits = logits.float().reshape(-1, self.vocabulary_size)
            padded_labels = F.pad(labels, (0, 1), value=self.ignored_index)
            shifted_labels = padded_labels[..., 1:].contiguous().reshape(-1)
        if nll_binding is None:
            loss = F.cross_entropy(
                loss_logits,
                shifted_labels,
                ignore_index=self.ignored_index,
                reduction="mean",
            )
        if backward_hidden is None:
            top_gradient, = torch.autograd.grad(loss_for_backward(loss, loss_divisor), hidden_leaf)
        else:
            if nll_binding is None:
                logit_gradient, = torch.autograd.grad(loss_for_backward(loss, loss_divisor), logits)
            import os
            norm_probe = os.environ.get("TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM")
            if self.final_norm_kind == "rms_norm" and (norm_probe in {"scalar", "tensor"} or (
                compiled_backward_math and norm_probe is None
            )):
                from .rmsnorm_contract import compiled_rmsnorm_backward
                normalized_gradient = (
                    logit_gradient.reshape(-1, self.vocabulary_size) @ self.lm_head_weight
                )
                top_gradient = compiled_rmsnorm_backward(
                    normalized_gradient, backward_hidden, self.final_norm_weight,
                    self.final_norm_epsilon, tensor_power=norm_probe != "scalar",
                )
                return loss, top_gradient
            replay_leaf = backward_hidden.detach().requires_grad_(True)
            if norm_probe == "compiled":
                from .diagnostic_recomputation import compiled_head_replay
                replay_logits = compiled_head_replay(self.final_norm_epsilon)(
                    replay_leaf, self.final_norm_weight, self.lm_head_weight,
                )
            else:
                if coupled_head is None:
                    replay_logits = F.linear(self.final_norm(replay_leaf), self.lm_head_weight)
                else:
                    replay_logits = coupled_head(replay_leaf)
            top_gradient, = torch.autograd.grad(
                replay_logits, replay_leaf, grad_outputs=logit_gradient,
            )
        return loss, top_gradient

    def streamed_loss_and_top_gradient(
        self,
        final_hidden: torch.Tensor,
        labels: torch.Tensor,
        *,
        token_block_size: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact deterministic causal loss without a full ``T x V`` tensor.

        Each ascending token block owns its final RMSNorm, frozen LM-head
        projection, FP32 cross entropy, and dHidden production.  Only block
        loss scalars and the final hidden gradient survive the block boundary.
        The accumulation order and final mean division define the scalable
        native numerical contract.
        """

        if final_hidden.shape[-1] != self.hidden_features:
            raise ValueError("final hidden size does not match the LM head")
        if labels.shape != final_hidden.shape[:-1]:
            raise ValueError("labels must match the hidden token dimensions")
        if token_block_size <= 0 or token_block_size % 32:
            raise ValueError("loss token block must be a positive tile multiple")

        flat_hidden = final_hidden.detach().reshape(-1, self.hidden_features)
        padded_labels = F.pad(labels, (0, 1), value=self.ignored_index)
        shifted_labels = padded_labels[..., 1:].contiguous().reshape(-1)
        valid_count = (shifted_labels != self.ignored_index).sum().float()

        block_losses: list[torch.Tensor] = []
        block_gradients: list[torch.Tensor] = []
        for start in range(0, flat_hidden.shape[0], token_block_size):
            end = min(flat_hidden.shape[0], start + token_block_size)
            hidden_block = flat_hidden[start:end].requires_grad_(True)
            normalized = self.final_norm(hidden_block)
            logits = F.linear(normalized, self.lm_head_weight)
            block_loss = F.cross_entropy(
                logits.float(),
                shifted_labels[start:end],
                ignore_index=self.ignored_index,
                reduction="sum",
            )
            block_gradient, = torch.autograd.grad(block_loss, hidden_block)
            if final_hidden.device.type == "xla":
                # A lazy-XLA graph otherwise keeps every token-block logits
                # allocation live until the outer training-step marker.  At
                # Qwen B2/S4096 that recreates the T*V footprint as dozens of
                # separate 77.8 MB buffers and fragments device DRAM.  This is
                # the exact safe/reference boundary: only one loss block is
                # materialized at a time, and no tensor is copied to the host.
                import torch_xla
                import torch_xla.core.xla_model as xm

                xm.mark_step()
                torch_xla.sync(wait=True)
            block_losses.append(block_loss)
            block_gradients.append(block_gradient)

        loss_sum = block_losses[0]
        for block_loss in block_losses[1:]:
            loss_sum = loss_sum + block_loss
        loss = loss_sum / valid_count
        top_gradient = torch.cat(block_gradients, dim=0) / valid_count
        return loss, top_gradient.reshape_as(final_hidden)

    def allocate_native_workspace(
        self,
        sequence_length: int,
        *,
        forward_reduction_tiles_per_phase: int = 2,
        backward_reduction_tiles_per_phase: int = 1,
    ) -> "CausalLMNativeWorkspace":
        """Allocate the explicit DPS buffers for the bounded native bridge."""

        dimensions = (
            sequence_length, self.hidden_features, self.vocabulary_size,
        )
        if any(value <= 0 or value % 32 for value in dimensions):
            raise ValueError("native causal-LM bridge requires 32-aligned shapes")
        return CausalLMNativeWorkspace(
            logits=self.lm_head_weight.new_zeros(
                (sequence_length, self.vocabulary_size)
            ),
            normalized_gradient=self.lm_head_weight.new_zeros(
                (sequence_length, self.hidden_features)
            ),
            forward_reduction_tiles_per_phase=(
                forward_reduction_tiles_per_phase
            ),
            backward_reduction_tiles_per_phase=(
                backward_reduction_tiles_per_phase
            ),
        )

    def native_bounded_loss_and_top_gradient(
        self,
        final_hidden: torch.Tensor,
        labels: torch.Tensor,
        workspace: "CausalLMNativeWorkspace",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compile-bounded exact bridge while the fully resident edge lands.

        The two vocabulary matmuls are native bounded custom operations.  The
        accepted cross-entropy and RMSNorm spellings remain ordinary device
        operations for now, so logits/dLogits still materialize in DRAM.  This
        method is deliberately separate from the safe default and is used to
        unblock matched full-model resident runtime qualification; the final owner will
        replace these materialized tensors with distributed L1 shards.
        """

        if self.lm_head_weight_t is None:
            raise RuntimeError("Native bounded head requires the original transposed device head")
        from tt_finetune.kernels.tt_lang_frozen_linear_backward import (
            build_tt_lang_frozen_linear_backward_dx,
        )
        from tt_finetune.kernels.tt_lang_frozen_linear_forward import (
            build_tt_lang_frozen_linear_forward,
        )

        if final_hidden.shape[-1] != self.hidden_features:
            raise ValueError("final hidden size does not match the LM head")
        if labels.shape != final_hidden.shape[:-1]:
            raise ValueError("labels must match the hidden token dimensions")
        tokens = final_hidden.numel() // self.hidden_features
        if tuple(workspace.logits.shape) != (tokens, self.vocabulary_size):
            raise ValueError("native logits workspace has the wrong shape")
        if tuple(workspace.normalized_gradient.shape) != (
            tokens, self.hidden_features,
        ):
            raise ValueError("native dNormalized workspace has the wrong shape")

        hidden_leaf = final_hidden.detach().requires_grad_(True)
        normalized = self.final_norm(hidden_leaf)
        forward = build_tt_lang_frozen_linear_forward(
            tokens=tokens,
            input_features=self.hidden_features,
            output_features=self.vocabulary_size,
            reduction_tiles_per_phase=(
                workspace.forward_reduction_tiles_per_phase
            ),
        )
        logits = forward(
            normalized.reshape(tokens, self.hidden_features),
            self.lm_head_weight_t,
            workspace.logits,
        )

        # Treat the exact native logits as the explicit top-loss leaf.  The
        # vocabulary-weight path is frozen and dHidden is owned below.
        logits_leaf = logits.detach().requires_grad_(True)
        logits_f32 = logits_leaf.float().reshape(-1, self.vocabulary_size)
        padded_labels = F.pad(labels, (0, 1), value=self.ignored_index)
        shifted_labels = padded_labels[..., 1:].contiguous().reshape(-1)
        loss = F.cross_entropy(
            logits_f32,
            shifted_labels,
            ignore_index=self.ignored_index,
            reduction="mean",
        )
        dlogits, = torch.autograd.grad(loss, logits_leaf)

        backward = build_tt_lang_frozen_linear_backward_dx(
            tokens=tokens,
            input_features=self.hidden_features,
            output_features=self.vocabulary_size,
            reduction_tiles_per_phase=(
                workspace.backward_reduction_tiles_per_phase
            ),
        )
        dnormalized = backward(
            dlogits.reshape(tokens, self.vocabulary_size),
            self.lm_head_weight,
            workspace.normalized_gradient,
        )
        top_gradient, = torch.autograd.grad(
            normalized,
            hidden_leaf,
            grad_outputs=dnormalized.reshape_as(normalized),
        )
        return loss, top_gradient


@dataclass(frozen=True)
class CausalLMNativeWorkspace:
    logits: torch.Tensor
    normalized_gradient: torch.Tensor
    forward_reduction_tiles_per_phase: int
    backward_reduction_tiles_per_phase: int


__all__ = [
    "CausalLMDeviceEdges",
    "CausalLMHostEdges",
    "CausalLMNativeWorkspace",
]
