"""Explicit deterministic dropout buffers for TT-XLA training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


def config_has_training_dropout(config: Any) -> bool:
    """Detect positive training-dropout fields without family allowlists."""

    for name, value in vars(config).items():
        lowered = name.lower()
        if lowered.startswith("summary_"):
            continue
        if not (
            "dropout" in lowered
            or "layerdrop" in lowered
            or lowered.endswith("_pdrop")
        ):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if float(value) > 0.0:
            return True
    return False


def instantiated_has_training_dropout(model: nn.Module) -> bool:
    """Inspect instantiated dropout owners, not unused task-head defaults.

    This is a coarse actual-owner signal, not evidence that probability
    dropout is active. Native loader spelling selection separately observes
    attention consumers; residual dropout alone must not force eager attention.
    It is not native admission: actual attention/layer consumer probes still
    reject unrepresented functional dropout and opaque execution semantics.
    The conservative config detector remains available to mask installation.
    """
    for module in model.modules():
        if isinstance(module, nn.Dropout) and float(module.p) > 0.0:
            return True
        # Functional attention/layer dropout is commonly a scalar attribute,
        # not an nn.Dropout child. Do not use module/class/checkpoint names.
        if config_has_training_dropout(module):
            return True
    return False


class ExplicitMaskDropout(nn.Module):
    """Inverted dropout whose mask is an ordinary lifted module buffer."""

    def __init__(self, probability: float, shape: tuple[int, ...]):
        super().__init__()
        if not 0.0 < probability < 1.0:
            raise ValueError("explicit dropout probability must be in (0, 1)")
        self.p = float(probability)
        self.shape = tuple(int(value) for value in shape)
        self.register_buffer(
            "mask",
            torch.ones(self.shape, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return value
        return value * self.mask


class ExplicitCallsiteDropout(nn.Module):
    """Static repeated owner, with a distinct lifted mask for each invocation.

    The controller arms once before a forward and validates the complete call
    sequence immediately after it, before loss/backward/optimizer execution.
    Python ordinals are static compile guards, never device tensor counters.
    Recompute/dynamic call schedules are not silently treated as this contract.
    """

    def __init__(self, probability: float, shapes: tuple[tuple[int, ...], ...]):
        super().__init__()
        if len(shapes) < 2:
            raise ValueError("shared dropout needs at least two observed calls")
        self.p = float(probability)
        self.calls = nn.ModuleList(ExplicitMaskDropout(probability, shape) for shape in shapes)
        self._prepared = False
        self._next_call = 0

    def prepare_forward(self) -> None:
        if self._prepared:
            raise RuntimeError("shared dropout has an unfinished forward")
        self._next_call = 0
        self._prepared = True

    def validate_forward(self) -> None:
        if not self._prepared or self._next_call != len(self.calls):
            raise RuntimeError("shared dropout invocation count differs from observed static forward")

    def finish_forward(self) -> None:
        self._prepared = False

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return value
        if not self._prepared or self._next_call >= len(self.calls):
            raise RuntimeError("shared dropout needs its prepared static call sequence")
        site = self.calls[self._next_call]
        if tuple(value.shape) != site.shape:
            raise RuntimeError("shared dropout invocation geometry differs from observation")
        self._next_call += 1
        return site(value)


@dataclass(frozen=True)
class DropoutInstallReport:
    installed_paths: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    probabilities: tuple[float, ...]
    shared_paths: tuple[str, ...] = ()

    @property
    def installed_count(self) -> int:
        return len(self.installed_paths)


def install_explicit_training_dropout(
    model: nn.Module,
    *,
    batch_size: int,
    sequence_length: int,
) -> DropoutInstallReport:
    """Discover static dropout shapes on CPU and install buffer-backed ops."""

    candidates = [
        (path, module)
        for path, module in model.named_modules()
        if path
        and isinstance(module, nn.Dropout)
        and float(module.p) > 0.0
    ]
    if not candidates:
        return DropoutInstallReport((), (), ())
    observed: dict[str, list[tuple[int, ...]]] = {
        path: [] for path, _module in candidates
    }
    hooks = []
    for path, module in candidates:
        def record(_module, inputs, *, path=path):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(
                    f"dropout {path} did not receive a tensor input"
                )
            observed[path].append(tuple(inputs[0].shape))
        hooks.append(module.register_forward_pre_hook(record))
    was_training = model.training
    model.eval()
    try:
        parameter = next(model.parameters())
        input_ids = torch.zeros(
            (batch_size, sequence_length),
            dtype=torch.long,
            device=parameter.device,
        )
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    # named_modules normally deduplicates aliases. If the same dropout is
    # reachable at two attributes, both must use the SAME replacement owner.
    aliases = {}
    for path, module in model.named_modules(remove_duplicate=False):
        if path and isinstance(module, nn.Dropout) and float(module.p) > 0:
            aliases.setdefault(id(module), []).append(path)
    replacements, shared, sites = [], [], []
    for path, module in candidates:
        calls = observed[path]
        if not calls:
            raise RuntimeError(
                f"dropout {path} is not called by the observed static forward"
            )
        if len(calls) == 1:
            replacement = ExplicitMaskDropout(float(module.p), calls[0])
            sites.append((path, calls[0], float(module.p)))
        else:
            if type(module) is not nn.Dropout:
                raise RuntimeError("shared dropout requires actual standard nn.Dropout forward semantics")
            if module.inplace:
                raise RuntimeError("shared inplace dropout has no qualified callsite contract")
            replacement = ExplicitCallsiteDropout(float(module.p), tuple(calls))
            shared.append(path)
            sites.extend((f"{path}.calls.{index}", shape, float(module.p))
                for index, shape in enumerate(calls))
        replacement.train(was_training)
        replacements.append((aliases[id(module)], replacement))
    for paths, replacement in replacements:
        for path in paths:
            parent_path, _, child_name = path.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, child_name, replacement)
    report = DropoutInstallReport(
        installed_paths=tuple(item[0] for item in sites),
        shapes=tuple(item[1] for item in sites),
        probabilities=tuple(item[2] for item in sites),
        shared_paths=tuple(shared),
    )
    model._tt_dropout_install_report = report
    return report


class DropoutMaskController:
    """Populate fresh explicit masks while retaining no mask history."""

    def __init__(
        self,
        model: nn.Module,
        seed: int,
        *,
        initial_micro_step: int = 0,
    ):
        self.seed = int(seed)
        self.micro_step = int(initial_micro_step)
        self.modules = tuple(
            (path, module)
            for path, module in model.named_modules()
            if isinstance(module, ExplicitMaskDropout)
        )
        self.shared_modules = tuple(module for module in model.modules()
            if isinstance(module, ExplicitCallsiteDropout))
        self.contract = ("explicit_stateless_inverted_dropout_shared_callsites_v2"
            if self.shared_modules else "explicit_stateless_inverted_dropout_v1")
        self.packed_mask: torch.Tensor | None = None

    def _seed_for(self, index: int) -> int:
        value = (
            self.seed
            + 0x1E3779B97F4A7C15 * (self.micro_step + 1)
            + 0x0BF58476D1CE4E5B9 * (index + 1)
        )
        return value & ((1 << 63) - 1)

    def prepare(self, *, training: bool) -> None:
        if not training:
            return
        for module in self.shared_modules:
            module.prepare_forward()
        host_masks = []
        for index, (_path, module) in enumerate(self.modules):
            generator = torch.Generator().manual_seed(self._seed_for(index))
            keep = torch.rand(module.shape, generator=generator) >= module.p
            mask = keep.to(dtype=module.mask.dtype) / (1.0 - module.p)
            host_masks.append(mask.reshape(-1))
        if not host_masks:
            return
        device = self.modules[0][1].mask.device
        self.packed_mask = torch.cat(host_masks).to(device)
        offset = 0
        for _path, module in self.modules:
            length = module.mask.numel()
            # A compiled module lifts registered buffers by object identity.
            # Rebinding ``module.mask`` would leave the executable reading the
            # first mask it captured.  Preserve the buffer and mutate its
            # contents so every forward consumes the current micro-step mask.
            module.mask.copy_(
                self.packed_mask[
                    offset : offset + length
                ].reshape(module.shape)
            )
            offset += length

    def finish(self, *, training: bool) -> None:
        if training:
            for module in self.shared_modules:
                module.validate_forward()
            for module in self.shared_modules:
                module.finish_forward()
            self.micro_step += 1


__all__ = [
    "config_has_training_dropout",
    "instantiated_has_training_dropout",
    "DropoutInstallReport",
    "DropoutMaskController",
    "ExplicitMaskDropout",
    "ExplicitCallsiteDropout",
    "install_explicit_training_dropout",
]
