"""Torch/XLA implementation of the backend-neutral training operation contract."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from time import perf_counter
from typing import Any


def _tt_xla_clip_grad_norm_(
    torch: Any,
    parameters: list[Any],
    maximum: float,
    gradient_unscale_factor: float = 1.0,
) -> tuple[float, float, float, list[dict[str, Any]]]:
    """Clip dense gradients with an exact host-controlled TT-XLA fallback.

    PyTorch's generic implementation takes a vector norm of every gradient,
    stacks the scalar results, and takes a second vector norm.  The resulting
    TT-XLA graph currently reaches an invalid reshape in TT-Metal for the two
    large token-row gradients used by foundation warm-up.  A device-side
    squared reduction has the same backend issue when its scalar is broadcast
    back over those gradients.

    The training loop has already synchronized the backward pass before this
    method runs.  Copying only the trainable gradients to the host therefore
    adds a small bounded transfer (2 MiB for the Router foundation), computes
    the exact combined FP32 L2 norm without entering the TT graph, and sends a
    plain Python scalar multiply back into the optimizer graph.
    """

    gradients = [
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        return 0.0, 1.0, 1.0, []

    with torch.no_grad():
        total_squared = 0.0
        diagnostics = []
        for index, gradient in enumerate(gradients):
            host_gradient = gradient.detach().cpu().float()
            finite = torch.isfinite(host_gradient)
            finite_count = int(finite.sum().item())
            element_count = host_gradient.numel()
            finite_values = host_gradient[finite]
            diagnostics.append(
                {
                    "index": index,
                    "shape": list(host_gradient.shape),
                    "elements": element_count,
                    "nonfinite": element_count - finite_count,
                    "max_abs_finite": (
                        float(finite_values.abs().max().item())
                        if finite_count
                        else None
                    ),
                }
            )
            if finite_count != element_count:
                raise FloatingPointError(
                    "Non-finite TT gradient before clipping: "
                    f"{diagnostics[-1]}"
                )
            # Accumulate in FP64 on the host. Squaring a large but finite BF16
            # gradient in FP32 can overflow and falsely report an infinite
            # combined norm.
            host_gradient64 = host_gradient.double()
            total_squared += float(
                torch.sum(host_gradient64 * host_gradient64).item()
            )
        scaled_norm = total_squared**0.5
        total_norm = scaled_norm * gradient_unscale_factor
        coefficient = min(float(maximum) / (total_norm + 1e-6), 1.0)
        applied_multiplier = gradient_unscale_factor * coefficient
        if applied_multiplier != 1.0:
            for gradient in gradients:
                gradient.mul_(applied_multiplier)
    return total_norm, coefficient, applied_multiplier, diagnostics


class TorchXlaTrainingOps:
    """Connect a compiled causal LM to :class:`TrainingLoop`.

    Imports stay inside construction so the host-side notebook package remains
    importable without installing the TT runtime into the host interpreter.
    """

    def __init__(
        self,
        *,
        model: Any,
        optimizer: Any,
        device_manager: Any,
        scheduler: Any = None,
        ignored_index: int = -100,
        tt_clip_mode: str = "native",
        audit_device_inputs: bool = False,
        record_batch_signatures: bool = True,
        backward_loss_scale: float = 1.0,
        right_padding_safe_attention: bool = False,
        host_master_parameters: list[Any] | None = None,
        profile_phases: bool = False,
        profile_ir_dir: str | Path | None = None,
        ttnn_forward_graph_path: str | Path | None = None,
        ttnn_forward_graph_capture_after: int = 0,
        split_clip_optimizer: bool = False,
        split_after_forward: bool = False,
        split_after_loss: bool = False,
        audit_gradients: bool = False,
        training_dropout: Any = None,
    ):
        import torch
        import torch.nn.functional as functional

        self.torch = torch
        self.functional = functional
        self.model = model
        self.optimizer = optimizer
        self.device_manager = device_manager
        self.scheduler = scheduler
        self.ignored_index = ignored_index
        if tt_clip_mode not in {"native", "host", "packed_exact_norm"}:
            raise ValueError(
                "tt_clip_mode must be native, host, or packed_exact_norm"
            )
        self.tt_clip_mode = tt_clip_mode
        self.audit_device_inputs = audit_device_inputs
        self.record_batch_signatures = record_batch_signatures
        if backward_loss_scale < 1.0:
            raise ValueError("backward_loss_scale must be at least 1")
        self.backward_loss_scale = backward_loss_scale
        self.right_padding_safe_attention = right_padding_safe_attention
        self.profile_phases = profile_phases
        self.profile_ir_dir = (
            Path(profile_ir_dir) if profile_ir_dir is not None else None
        )
        self._captured_ir_phases: set[str] = set()
        self.ttnn_forward_graph_path = (
            Path(ttnn_forward_graph_path)
            if ttnn_forward_graph_path is not None
            else None
        )
        if ttnn_forward_graph_capture_after < 0:
            raise ValueError(
                "ttnn_forward_graph_capture_after must be non-negative"
            )
        self.ttnn_forward_graph_capture_after = int(
            ttnn_forward_graph_capture_after
        )
        self.ttnn_forward_graph_captured = False
        self._forward_invocations = 0
        self.split_clip_optimizer = split_clip_optimizer
        self.split_after_forward = split_after_forward
        self.split_after_loss = split_after_loss
        self.audit_gradients = audit_gradients
        self.gradient_audit: dict[str, Any] | None = None
        self.evolving_audit: list[dict[str, Any]] = []
        self._audit_raw_gradients: dict[str, str] | None = None
        self._audit_clipped_gradients: dict[str, str] | None = None
        self._audit_pending_loss: Any | None = None
        self.training_dropout = training_dropout
        self.phase_seconds: dict[str, list[float]] = {}
        self.trainable_named_parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        self.trainable_parameters = [
            parameter for _name, parameter in self.trainable_named_parameters
        ]
        self.host_master_parameters = host_master_parameters
        if (
            self.host_master_parameters is not None
            and len(self.host_master_parameters)
            != len(self.trainable_parameters)
        ):
            raise ValueError(
                "host_master_parameters must match trainable parameters"
            )
        self.last_gradient_norm: float | None = None
        self.last_clip_coefficient: float | None = None
        self.last_gradient_multiplier: float | None = None
        self.last_gradient_diagnostics: list[dict[str, Any]] = []
        self.last_host_batch_signature: str | None = None
        self.last_device_batch_signature: str | None = None

    def zero_grad(self) -> None:
        started = perf_counter()
        self.optimizer.zero_grad()
        if self.host_master_parameters is not None:
            for parameter in self.trainable_parameters:
                parameter.grad = None
        self._record_phase("zero_grad", started)

    def forward_loss(self, batch: Any) -> Any:
        if self.record_batch_signatures or self.audit_device_inputs:
            self.last_host_batch_signature = self._batch_signature(batch)
        started = perf_counter()
        batch = self.device_manager.prepare_batch(batch)
        self._record_phase("prepare_batch", started)
        if self.audit_device_inputs:
            roundtrip = {
                name: tensor.detach().cpu()
                for name, tensor in batch.items()
                if name in {"input_ids", "labels"}
            }
            self.last_device_batch_signature = self._batch_signature(
                roundtrip
            )
            if (
                self.last_host_batch_signature
                != self.last_device_batch_signature
            ):
                raise RuntimeError(
                    "TT input round-trip changed the training batch: "
                    f"host={self.last_host_batch_signature}, "
                    f"device={self.last_device_batch_signature}"
                )
        started = perf_counter()
        self.device_manager.shard_model(self.model)
        attention_mask = batch["attention_mask"]
        if self.right_padding_safe_attention:
            # Every causal dataset handled by this worker is right padded.
            # Real positions cannot attend to later padding under the causal
            # mask, so marking pad queries valid leaves supervised logits
            # unchanged. It does prevent all-masked padded query rows, whose
            # TT backward currently propagates NaNs through zero loss grads.
            attention_mask = self.torch.ones_like(attention_mask)
        training = bool(self.model.training)
        if self.training_dropout is not None:
            dropout_started = perf_counter()
            self.training_dropout.prepare(training=training)
            if self.profile_phases and self.device_manager.config.use_tt:
                import torch_xla

                torch_xla.sync(wait=True)
            self._record_phase("prepare_dropout", dropout_started)
        capture_ttnn_graph = bool(
            self.ttnn_forward_graph_path is not None
            and not self.ttnn_forward_graph_captured
            and self._forward_invocations
            >= self.ttnn_forward_graph_capture_after
        )
        self._forward_invocations += 1
        if capture_ttnn_graph:
            # TTNN graph capture is intentionally started after model/device
            # creation and after the requested warmup forwards.  It records
            # the compiler-selected steady-state runtime operations without
            # enabling per-op blocking or requiring a Tracy-enabled build.
            import ttnn

            self.ttnn_forward_graph_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        diagnostic_path = os.environ.get(
            "TT_FINETUNE_DEBUG_SAFE_FORWARD_BOUNDARIES_PATH"
        )
        diagnostic_step = int(os.environ.get(
            "TT_FINETUNE_DEBUG_SAFE_FORWARD_BOUNDARIES_STEP", "1"
        ))
        capture_boundaries = bool(
            diagnostic_path
            and self._forward_invocations == diagnostic_step
        )
        boundary_values: dict[str, Any] = {}
        boundary_parameters: dict[str, Any] = {}
        boundary_hooks = []
        backward_edge_path = os.environ.get("TT_FINETUNE_DIAGNOSTIC_BACKWARD_EDGE_DUMP")
        edge_step = os.environ.get("TT_FINETUNE_DIAGNOSTIC_BACKWARD_EDGE_STEP")
        self._capture_backward_edges = bool(backward_edge_path and (
            edge_step is None or self._forward_invocations == int(edge_step)))
        if self._capture_backward_edges:
            uncompiled = getattr(self.model, "_orig_mod", self.model)
            modules = dict(uncompiled.named_modules())
            layer_ids = [int(m.group(1)) for name in modules
                         if (m := re.search(r"\.layers\.(\d+)$", name))]
            if not layer_ids:
                raise RuntimeError("backward edge diagnostic found no decoder layers")
            last_layer = int(os.environ.get("TT_FINETUNE_DIAGNOSTIC_BACKWARD_EDGE_LAYER", max(layer_ids)))
            if last_layer not in layer_ids:
                raise ValueError("backward edge diagnostic layer does not exist")
            self._diagnostic_backward_edges = {"layer": last_layer, "tensors": {}}
            self._diagnostic_backward_edge_hooks = []

            def edge_hook(role: str):
                def capture(module: Any, inputs: Any, output: Any) -> None:
                    tensors = self._diagnostic_backward_edges["tensors"]
                    tensors[f"{role}.input"] = inputs[0]
                    tensors[f"{role}.output"] = output
                    for name, parameter in module.named_parameters():
                        tensors[f"{role}.parameter.{name}"] = parameter

                    def capture_gradient(gradient: Any) -> None:
                        tensors[f"{role}.output_gradient"] = gradient

                    output.register_hook(capture_gradient)
                return capture

            for name, module in modules.items():
                roles = {role: f"mlp.{role}" for role in ("down_proj", "gate_proj", "up_proj")}
                roles.update({"post_norm": "post_attention_layernorm", "o_proj": "self_attn.o_proj"})
                for role, suffix in roles.items():
                    if name.endswith(f".layers.{last_layer}.{suffix}"):
                        self._diagnostic_backward_edge_hooks.append(
                            module.register_forward_hook(edge_hook(role))
                        )
        if capture_boundaries:
            # This diagnostic is intentionally architecture-semantic: locate
            # the first decoder layer by canonical module roles rather than
            # a checkpoint or model-family name.  It is used to compare the
            # safe graph against the resident owner's published arena stages.
            uncompiled = getattr(self.model, "_orig_mod", self.model)

            def tensor_output(value: Any) -> Any:
                if isinstance(value, (tuple, list)):
                    return value[0]
                return value

            def save_output(name: str):
                def hook(_module: Any, _inputs: Any, value: Any) -> None:
                    boundary_values[name] = tensor_output(value)
                return hook

            def save_input(name: str):
                def hook(_module: Any, inputs: Any) -> None:
                    boundary_values[name] = inputs[0]
                return hook

            suffixes = {
                "layer0": ".layers.0",
                "input_rmsnorm": ".layers.0.input_layernorm",
                "q_projection": ".layers.0.self_attn.q_proj",
                "k_projection": ".layers.0.self_attn.k_proj",
                "v_projection": ".layers.0.self_attn.v_proj",
                "q_norm": ".layers.0.self_attn.q_norm",
                "k_norm": ".layers.0.self_attn.k_norm",
                "attention_output_projection": ".layers.0.self_attn.o_proj",
                "post_attention_rmsnorm": (
                    ".layers.0.post_attention_layernorm"
                ),
                "mlp_gate": ".layers.0.mlp.gate_proj",
                "mlp_up": ".layers.0.mlp.up_proj",
                "mlp_down": ".layers.0.mlp.down_proj",
            }
            found: set[str] = set()
            for module_name, module in uncompiled.named_modules():
                layer_match = re.search(r"\.layers\.(\d+)$", module_name)
                if layer_match and layer_match.group(1) != "0":
                    layer_name = f"layer{layer_match.group(1)}"
                    boundary_hooks.append(module.register_forward_pre_hook(
                        save_input(f"{layer_name}_input")
                    ))
                    boundary_hooks.append(module.register_forward_hook(
                        save_output(f"{layer_name}_output")
                    ))
                for role, suffix in suffixes.items():
                    if module_name.endswith(suffix):
                        found.add(role)
                        if role == "layer0":
                            boundary_hooks.append(
                                module.register_forward_pre_hook(
                                    save_input("layer0_input")
                                )
                            )
                            boundary_hooks.append(
                                module.register_forward_hook(
                                    save_output("layer0_output")
                                )
                            )
                        else:
                            boundary_hooks.append(
                                module.register_forward_hook(
                                    save_output(role)
                                )
                            )
                            if role in {
                                "q_projection", "k_projection", "v_projection",
                                "attention_output_projection", "mlp_gate",
                                "mlp_up", "mlp_down",
                            }:
                                boundary_hooks.append(
                                    module.register_forward_pre_hook(
                                        save_input(f"{role}_input")
                                    )
                                )
                                base = getattr(module, "base_layer", module)
                                if hasattr(base, "weight"):
                                    boundary_parameters[f"{role}.weight"] = (
                                        base.weight
                                    )
                                if getattr(base, "bias", None) is not None:
                                    boundary_parameters[f"{role}.bias"] = base.bias
            # Q/K normalization is an optional architecture semantic (Qwen3
            # has it; Qwen2.5 does not).  Every other role is required for a
            # dense decoder-layer boundary audit.
            missing = set(suffixes) - {"q_norm", "k_norm"} - found
            if missing:
                raise RuntimeError(
                    "safe forward diagnostic could not find canonical roles: "
                    f"{sorted(missing)}"
                )

        output = self.model(
            input_ids=batch["input_ids"],
            attention_mask=attention_mask,
        )
        shadow_path = os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_SIGMOID")
        if shadow_path:
            if not self.audit_gradients or self.training_dropout is not None:
                raise ValueError("Shadow sigmoid diagnostic requires audit and no dropout")
            from tt_finetune.runtime.diagnostic_recomputation import shadow_sigmoid_forward

            # Fence the original forward before constructing the counterfactual
            # graph. Its logits remain the sole source of the public loss.
            original_logits = output.logits.detach().cpu()
            self._diagnostic_shadow_top = (
                {} if os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_TOP", "0") in {"1", "retain"} else None
            )
            shadow, retained = shadow_sigmoid_forward(
                self.torch, self.model, input_ids=batch["input_ids"],
                attention_mask=attention_mask,
                native_activation=os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_NATIVE_SILU") == "1",
                retain_boundary=os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_TOP") == "retain",
                boundary_capture=self._diagnostic_shadow_top,
            )
            self._diagnostic_shadow_logits = shadow.logits
            self._diagnostic_shadow_sigmoids = retained
            self._diagnostic_original_logits = original_logits
            output.logits = original_logits.to(shadow.logits.device).requires_grad_(True)
            self._diagnostic_original_logit_leaf = output.logits
        if capture_boundaries:
            import torch_xla

            torch_xla.sync(wait=True)
            for hook in boundary_hooks:
                hook.remove()
            destination = Path(str(diagnostic_path))
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.torch.save(
                {
                    "step": self._forward_invocations,
                    "preceding_evolving_audit": list(self.evolving_audit),
                    "input_ids": batch["input_ids"].detach().cpu(),
                    "labels": batch["labels"].detach().cpu(),
                    "attention_mask": attention_mask.detach().cpu(),
                    "boundaries": {
                        name: value.detach().cpu()
                        for name, value in boundary_values.items()
                    },
                    "trainable_parameters": {
                        name: value.detach().cpu()
                        for name, value in uncompiled.named_parameters()
                        if value.requires_grad
                    },
                    "parameters": {
                        name: value.detach().cpu()
                        for name, value in boundary_parameters.items()
                    },
                    "logits": output.logits.detach().cpu(),
                },
                destination,
            )
            raise RuntimeError(
                "safe forward boundary diagnostic captured at "
                f"{destination}"
            )
        if self.training_dropout is not None:
            self.training_dropout.finish(training=training)
        self._capture_ir("forward", [output.logits])
        if (
            (
                self.profile_phases
                or self.split_after_forward
                or capture_ttnn_graph
            )
            and self.device_manager.config.use_tt
        ):
            import torch_xla

            torch_xla.sync(wait=True)
        if capture_ttnn_graph:
            ttnn.graph.end_graph_capture_to_file(
                str(self.ttnn_forward_graph_path)
            )
            self.ttnn_forward_graph_captured = True
        self._record_phase("forward", started)
        shift_logits = output.logits[:, :-1, :].contiguous()
        started = perf_counter()
        loss = self.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            batch["labels"].reshape(-1),
            ignore_index=self.ignored_index,
        )
        # The public worker intentionally computes causal CE itself. Include
        # installed MoE router regularization here as part of that same device
        # loss graph; otherwise auxiliary/z-loss semantics would be silently
        # dropped even though expert routing itself executed correctly.
        from tt_finetune.integration.sparse_moe import (
            sparse_moe_regularization_loss,
        )
        router_regularization = sparse_moe_regularization_loss(
            self.model,
            attention_mask=batch.get("attention_mask"),
        )
        if router_regularization is not None:
            loss = loss + router_regularization
        self._capture_ir("cross_entropy", [loss])
        if (
            (self.profile_phases or self.split_after_loss)
            and self.device_manager.config.use_tt
        ):
            import torch_xla

            torch_xla.sync(wait=True)
        self._record_phase("cross_entropy", started)
        if self.audit_gradients:
            self._audit_pending_loss = loss
        return loss

    def _tensor_hash(self, tensor: Any) -> str:
        host = tensor.detach().cpu().contiguous()
        return hashlib.sha256(
            host.reshape(-1).view(self.torch.uint8).numpy().tobytes()
        ).hexdigest()

    def _named_hashes(self, values: list[tuple[str, Any]]) -> dict[str, str]:
        return {
            name: self._tensor_hash(value)
            for name, value in sorted(values)
        }

    def _audit_sync(self) -> None:
        if self.device_manager.config.use_tt:
            import torch_xla

            torch_xla.sync(wait=True)

    def _logical_optimizer_moments(
        self,
    ) -> tuple[dict[str, str], dict[str, str]]:
        state_dict = self.optimizer.state_dict()
        decoder = getattr(
            self.optimizer, "logical_state_tensors_from_state_dict", None
        )
        first: list[tuple[str, Any]] = []
        second: list[tuple[str, Any]] = []
        names = [name for name, _parameter in self.trainable_named_parameters]
        if callable(decoder):
            for key, value in decoder(state_dict):
                parts = key.split(".")
                if len(parts) != 3 or parts[0] != "parameter":
                    continue
                index = int(parts[1])
                if parts[2] == "exp_avg":
                    first.append((names[index], value))
                elif parts[2] == "exp_avg_sq":
                    second.append((names[index], value))
        else:
            state = state_dict.get("state", {})
            parameter_ids = [
                value
                for group in state_dict.get("param_groups", [])
                for value in group.get("params", [])
            ]
            if len(parameter_ids) != len(names):
                raise RuntimeError(
                    "optimizer-state audit cannot map physical parameters to logical names"
                )
            for name, state_id in zip(names, parameter_ids, strict=True):
                values = state.get(state_id, state.get(str(state_id), {}))
                if "exp_avg" in values:
                    first.append((name, values["exp_avg"]))
                if "exp_avg_sq" in values:
                    second.append((name, values["exp_avg_sq"]))
        if len(first) != len(names) or len(second) != len(names):
            raise RuntimeError(
                "optimizer-state audit did not recover every logical AdamW moment"
            )
        return self._named_hashes(first), self._named_hashes(second)

    @staticmethod
    def _batch_signature(batch: Any) -> str:
        digest = hashlib.sha256()
        for name in ("input_ids", "labels"):
            tensor = batch.get(name)
            if tensor is None:
                continue
            host = tensor.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(host.shape)).encode("utf-8"))
            digest.update(host.numpy().tobytes())
        return digest.hexdigest()[:20]

    def backward(self, loss: Any, divisor: int) -> None:
        started = perf_counter()
        diagnostic_graph_path = os.environ.get(
            "TT_FINETUNE_DIAGNOSTIC_BACKWARD_GRAPH"
        )
        diagnostic_ttnn = None
        if diagnostic_graph_path:
            import ttnn

            diagnostic_ttnn = ttnn
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        scaled_loss = loss / (divisor * self.backward_loss_scale)
        if os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_SIGMOID"):
            logit_gradient, = self.torch.autograd.grad(
                scaled_loss, self._diagnostic_original_logit_leaf,
            )
            self._diagnostic_shadow_logits.backward(logit_gradient)
        else:
            scaled_loss.backward()
        self._capture_ir(
            "backward",
            [
                parameter.grad
                for parameter in self.trainable_parameters
                if parameter.grad is not None
            ],
        )
        self._profile_barrier()
        if diagnostic_ttnn is not None:
            import torch_xla

            torch_xla.sync(wait=True)
            destination = Path(diagnostic_graph_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            diagnostic_ttnn.graph.end_graph_capture_to_file(
                str(destination)
            )
        if self.audit_gradients:
            self._audit_sync()
            shadow_path = os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_SIGMOID")
            if shadow_path:
                if (self._diagnostic_shadow_top is not None
                        and os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_TOP") == "retain"):
                    top_hidden = self._diagnostic_shadow_top["hidden"]
                    if top_hidden.grad is not None:
                        self._diagnostic_shadow_top["gradient"] = top_hidden.grad
                self.torch.save({
                    "diagnostic_only": True,
                    "original_logits": self._diagnostic_original_logits,
                    "shadow_logits": self._diagnostic_shadow_logits.detach().cpu(),
                    "retained_sigmoids": len(self._diagnostic_shadow_sigmoids),
                    "native_activation": os.environ.get("TT_FINETUNE_DIAGNOSTIC_SHADOW_NATIVE_SILU") == "1",
                    "top_boundary": (
                        {name: value.detach().cpu() for name, value in self._diagnostic_shadow_top.items()}
                        if self._diagnostic_shadow_top is not None else None
                    ),
                }, shadow_path)
            edge_path = os.environ.get("TT_FINETUNE_DIAGNOSTIC_BACKWARD_EDGE_DUMP")
            if edge_path and self._capture_backward_edges:
                edges = self._diagnostic_backward_edges
                self.torch.save({
                    "layer": edges["layer"],
                    "tensors": {name: value.detach().cpu()
                                for name, value in edges["tensors"].items()},
                }, edge_path)
                for hook in self._diagnostic_backward_edge_hooks:
                    hook.remove()
            diagnostic_path = os.environ.get(
                "TT_FINETUNE_DIAGNOSTIC_GRADIENT_DUMP"
            )
            if diagnostic_path:
                selected = {
                    name: parameter.grad.detach().cpu().clone()
                    for name, parameter in self.trainable_named_parameters
                    if parameter.grad is not None
                    and ".mlp." in name
                }
                Path(diagnostic_path).parent.mkdir(
                    parents=True, exist_ok=True
                )
                self.torch.save(selected, diagnostic_path)
            self._audit_raw_gradients = self._named_hashes([
                (name, parameter.grad)
                for name, parameter in self.trainable_named_parameters
                if parameter.grad is not None
            ])
        self._record_phase("backward", started)

    def sync(self) -> None:
        started = perf_counter()
        if self.device_manager.config.use_tt:
            import torch_xla

            torch_xla.sync(wait=True)
        self._record_phase("post_backward_sync", started)

    def audit_gradient_state(self) -> None:
        """Capture the first accumulated pre-clipping gradient authority."""

        if not self.audit_gradients or self.gradient_audit is not None:
            return
        named_gradients = [
            (name, parameter.grad.detach())
            for name, parameter in self.trainable_named_parameters
            if parameter.grad is not None
        ]
        gradients = [gradient for _name, gradient in named_gradients]
        # Do not transfer full XLA gradient buffers for this audit.  Large
        # strided/autograd views can be materialized through a different
        # layout on the host and have produced false all-zero/Inf reports even
        # while the packed optimizer moments remain finite.  Reduce the facts
        # on device and transfer only scalar authorities.
        finite_scalars = [
            self.torch.isfinite(gradient).all() for gradient in gradients
        ]
        nonzero_scalars = [
            gradient.count_nonzero() > 0 for gradient in gradients
        ]
        finite_max_scalars = [
            self.torch.where(
                self.torch.isfinite(gradient),
                gradient.abs(),
                self.torch.zeros((), dtype=gradient.dtype, device=gradient.device),
            ).max()
            for gradient in gradients
        ]
        finite_sum_scalars = [
            self.torch.where(
                self.torch.isfinite(gradient),
                gradient.abs(),
                self.torch.zeros((), dtype=gradient.dtype, device=gradient.device),
            ).sum()
            for gradient in gradients
        ]
        scalar_authorities = (
            finite_scalars
            + nonzero_scalars
            + finite_max_scalars
            + finite_sum_scalars
        )
        if scalar_authorities and self.device_manager.config.use_tt:
            import torch_xla

            torch_xla._XLAC._xla_sync_multi(
                scalar_authorities,
                devices=[],
                wait=True,
                sync_xla_data=True,
            )
        finite = [bool(value.cpu().item()) for value in finite_scalars]
        nonzero = [bool(value.cpu().item()) for value in nonzero_scalars]
        maxima = [float(value.cpu().item()) for value in finite_max_scalars]
        sums = [float(value.cpu().item()) for value in finite_sum_scalars]
        nonfinite_names = [
            name
            for (name, _gradient), is_finite in zip(named_gradients, finite)
            if not is_finite
        ]
        zero_names = [
            name for (name, _gradient), has_values in zip(named_gradients, nonzero)
            if not has_values
        ]
        self.gradient_audit = {
            "boundary": "accumulated_pre_clip",
            "tensor_count": len(gradients),
            "nonzero_tensor_count": sum(
                nonzero
            ),
            "nonfinite_tensor_count": sum(
                not value for value in finite
            ),
            "nonfinite_tensor_names": nonfinite_names,
            "zero_tensor_count": len(zero_names),
            "zero_tensor_names": zero_names,
            "max_abs": max(
                maxima,
                default=0.0,
            ),
            "sum_abs": sum(sums),
        }

    def clip_grad_norm(self, maximum: float) -> None:
        started = perf_counter()
        if (
            self.device_manager.config.use_tt
            and self.tt_clip_mode == "host"
        ):
            (
                self.last_gradient_norm,
                self.last_clip_coefficient,
                self.last_gradient_multiplier,
                self.last_gradient_diagnostics,
            ) = _tt_xla_clip_grad_norm_(
                self.torch,
                self.trainable_parameters,
                maximum,
                gradient_unscale_factor=self.backward_loss_scale,
            )
            self._record_phase("clip_grad_norm", started)
            if self.audit_gradients:
                self._audit_sync()
                self._audit_clipped_gradients = self._named_hashes([
                    (name, parameter.grad)
                    for name, parameter in self.trainable_named_parameters
                    if parameter.grad is not None
                ])
            return
        if self.tt_clip_mode == "packed_exact_norm":
            if self.backward_loss_scale != 1.0:
                with self.torch.no_grad():
                    for parameter in self.trainable_parameters:
                        if parameter.grad is not None:
                            parameter.grad.mul_(self.backward_loss_scale)
            gradients = [
                parameter.grad
                for parameter in self.trainable_parameters
                if parameter.grad is not None
            ]
            total_norm = self.torch.nn.utils.get_total_norm(gradients)
            self.optimizer.pack_gradients()
            self.torch.nn.utils.clip_grads_with_norm_(
                self.optimizer.packed_parameters,
                maximum,
                total_norm,
            )
            if (
                (self.profile_phases or self.split_clip_optimizer)
                and self.device_manager.config.use_tt
            ):
                import torch_xla

                torch_xla.sync(wait=True)
            self._record_phase("clip_grad_norm", started)
            if self.audit_gradients:
                self._audit_sync()
                logical_gradients = self.optimizer.logical_gradient_tensors()
                self._audit_clipped_gradients = self._named_hashes(list(zip(
                    (
                        name
                        for name, _parameter in self.trainable_named_parameters
                    ),
                    logical_gradients,
                    strict=True,
                )))
            return
        if self.backward_loss_scale != 1.0:
            with self.torch.no_grad():
                for parameter in self.trainable_parameters:
                    if parameter.grad is not None:
                        parameter.grad.mul_(self.backward_loss_scale)
        self.torch.nn.utils.clip_grad_norm_(
            self.trainable_parameters,
            max_norm=maximum,
        )
        if (
            (self.profile_phases or self.split_clip_optimizer)
            and self.device_manager.config.use_tt
        ):
            import torch_xla

            torch_xla.sync(wait=True)
        self._record_phase("clip_grad_norm", started)
        if self.audit_gradients:
            self._audit_sync()
            self._audit_clipped_gradients = self._named_hashes([
                (name, parameter.grad)
                for name, parameter in self.trainable_named_parameters
                if parameter.grad is not None
            ])

    def optimizer_step(self) -> None:
        started = perf_counter()
        # Fused-loop variants can skip the ordinary pre-optimizer boundary;
        # keep the same audit contract as a safe fallback in that case.
        self.audit_gradient_state()
        if self.host_master_parameters is not None:
            for device_parameter, master_parameter in zip(
                self.trainable_parameters,
                self.host_master_parameters,
            ):
                if device_parameter.grad is None:
                    master_parameter.grad = None
                else:
                    master_parameter.grad = (
                        device_parameter.grad.detach().cpu().float()
                    )
            self.optimizer.step()
            with self.torch.no_grad():
                for device_parameter, master_parameter in zip(
                    self.trainable_parameters,
                    self.host_master_parameters,
                ):
                    device_parameter.copy_(
                        master_parameter.detach().to(
                            device=device_parameter.device,
                            dtype=device_parameter.dtype,
                        )
                    )
            if self.device_manager.config.use_tt:
                import torch_xla

                torch_xla.sync(wait=True)
            self._record_phase("optimizer_step", started)
            self._capture_evolving_audit()
            return
        self.device_manager.optimizer_step(self.optimizer)
        self._capture_evolving_audit()
        self._record_phase("optimizer_step", started)

    def _capture_evolving_audit(self) -> None:
        if not self.audit_gradients:
            return
        config=getattr(self.device_manager,'config',None)
        unclipped=getattr(config,'max_grad_norm',1.0) is None
        if unclipped and self._audit_raw_gradients is not None and self._audit_clipped_gradients is None:
            # Actual loop omitted clipping. Reuse the already captured raw
            # signed-word hashes; never execute a clip just to populate audit.
            self._audit_clipped_gradients=dict(self._audit_raw_gradients)
        if (
            self._audit_pending_loss is None
            or self._audit_raw_gradients is None
            or self._audit_clipped_gradients is None
        ):
            raise RuntimeError("safe evolving-state audit is missing a step phase")
        self._audit_sync()
        first, second = self._logical_optimizer_moments()
        self.evolving_audit.append({
            "step": len(self.evolving_audit) + 1,
            "loss": self._tensor_hash(self._audit_pending_loss),
            "loss_value": float(self._audit_pending_loss.detach().cpu().item()),
            "raw_gradients": self._audit_raw_gradients,
            "clipped_gradients": self._audit_clipped_gradients,
            **({"gradient_processing":"disabled_raw_passthrough"} if unclipped else {}),
            "parameters": self._named_hashes(self.trainable_named_parameters),
            "first_moment": first,
            "second_moment": second,
        })
        self._audit_pending_loss = None
        self._audit_raw_gradients = None
        self._audit_clipped_gradients = None

    def scheduler_step(self) -> None:
        if self.scheduler is not None:
            self.scheduler.step()

    def loss_value(self, loss: Any) -> float:
        started = perf_counter()
        # Scalar reporting is an explicit host transfer, not an ATen scalar
        # fallback inside the compiled training contract. Detach only the
        # reporting view; preserve the original loss and training graph.
        value = float(loss.detach().cpu().item())
        self._record_phase("loss_read", started)
        return value

    def learning_rate(self) -> float | None:
        scheduled_learning_rate = getattr(
            self.optimizer,
            "scheduled_learning_rate",
            None,
        )
        if scheduled_learning_rate is not None:
            value = scheduled_learning_rate()
            if value is not None:
                return value
        value = self.optimizer.param_groups[0]["lr"]
        if isinstance(value, self.torch.Tensor):
            return float(value.item())
        return float(value)

    def _profile_barrier(self) -> None:
        if self.profile_phases and self.device_manager.config.use_tt:
            import torch_xla

            torch_xla.sync(wait=True)

    def _record_phase(self, name: str, started: float) -> None:
        if self.profile_phases:
            self.phase_seconds.setdefault(name, []).append(
                perf_counter() - started
            )

    def _capture_ir(self, name: str, tensors: list[Any]) -> None:
        if (
            self.profile_ir_dir is None
            or name in self._captured_ir_phases
            or not self.device_manager.config.use_tt
        ):
            return
        from torch_xla.core import xla_model as xm

        self.profile_ir_dir.mkdir(parents=True, exist_ok=True)
        stablehlo = xm.get_stablehlo(tensors)
        (self.profile_ir_dir / f"{name}.stablehlo.mlir").write_text(
            stablehlo,
            encoding="utf-8",
        )
        self._captured_ir_phases.add(name)
