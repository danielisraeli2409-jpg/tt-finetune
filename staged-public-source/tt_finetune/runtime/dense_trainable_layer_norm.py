"""Actual nn.LayerNorm source callable and affine VJP for cold preparation.

CPU dispatch traces lower LayerNorm to a raw native_layer_norm tuple that is
not the qualified high-level TT contract. Preserve F.layer_norm and its original
TT autograd instead. Native compilation must capture these complete programs;
this owner is never a HOST-autograd implementation of steady Native training.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import itertools

import torch
from torch import nn
from torch.nn import functional as F


# Separate private destination domain for these source-owned norm copies.
# Existing dense owner namespaces occupy the lower layer/profile domains.
_NORMALIZATION_NAMESPACES = itertools.count((1 << 47) + (1 << 46))


def _source_uses_private_bf16_statistics(module, input_dtype):
    """Exact default Source owner predicate, shared with typed metadata.

    A separately loaded compiler capability still takes precedence at the
    existing caller. This predicate does not load or qualify that capability.
    """
    affine = tuple(module.parameters(recurse=False))
    return (input_dtype == torch.bfloat16 and module.weight is not None
            and module.weight.dtype == torch.bfloat16
            and all(value.dtype == torch.bfloat16 for value in affine))


def _version(value):
    return int(value._version)


@dataclass(frozen=True)
class SourceTTLayerNormCheckpoint:
    owner: object
    generation: int
    authority: object
    source: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    versions: tuple[int, ...]

    @property
    def tensors(self):
        return tuple(value for value in (self.source, self.weight, self.bias) if value is not None)

    def require_unchanged_runtime_inputs(self):
        if tuple(_version(value) for value in self.tensors) != self.versions:
            raise RuntimeError("Trainable LayerNorm checkpoint operand mutated before its VJP")

    def rebind(self, boundary):
        self.require_unchanged_runtime_inputs()
        old = self.tensors
        new = tuple(boundary(old))
        if (len(new) != len(old) or any(
                a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                or a.stride() != b.stride() for a, b in zip(old, new, strict=True))):
            raise ValueError("Trainable LayerNorm boundary changed a source/affine contract")
        values = iter(new)
        source = next(values)
        weight = next(values) if self.weight is not None else None
        bias = next(values) if self.bias is not None else None
        return replace(self, source=source, weight=weight, bias=bias,
                       versions=tuple(_version(value) for value in new))


@dataclass(frozen=True)
class SourceTTCompletedAffineGeneration:
    """Exact already-completed affine roots retained through local remat.

    This is an ownership lease, not alias inference. Current and saved affine
    objects remain identical; source/scratch/gradient outputs still cross their
    original completion boundaries. No HOST read, new wait or arithmetic.
    """
    owner: object
    generation: int
    authority: object
    roots: tuple
    keys: tuple

    def require_current(self):
        owner=self.owner
        if (owner._completed_affine_generation is not self
                or owner.generation!=self.generation or owner.authority is not self.authority
                or owner.current is None or tuple(owner.current)!=tuple(name for name,_ in self.roots)
                or any(owner.current[name]is not value for name,value in self.roots)
                or tuple((_version(value),tuple(value.shape),value.dtype,value.device,
                          tuple(value.stride()),value.requires_grad)for _,value in self.roots)!=self.keys):
            raise RuntimeError('Completed Source norm affine generation was refreshed/substituted/mutated')
        if owner.device.type=='xla':
            import torch_xla
            from .segmented_resident_engine import _is_single_device_data_root
            if any(not _is_single_device_data_root(torch_xla._XLAC._get_xla_tensors_text([value]))
                   for _,value in self.roots):
                raise RuntimeError('Retained Source norm affine root is no longer completed device DATA')


class SourceTTTrainableLayerNormBinding:
    """Same public dense-norm ABI, actual source operation and current affine.

    Backward rematerializes ONLY this deterministic LayerNorm from its saved
    source and same-generation gamma/beta. It never retains an opaque autograd
    graph across a device-data boundary. No raw tuple, analytical derivative,
    scalar precision change or CPU tensor transfer is used.
    """
    owns_source_module_parameters = True
    safe_default = False

    def __init__(self, module, *, parameter_names, input_shape, input_dtype,
                 device, boundary=lambda values: values, allow_frozen=False,
                 compiler_statistics_ownership=None, frozen_pool=None):
        shape = tuple(input_shape)
        if (type(module) is not nn.LayerNorm or len(module.normalized_shape) != 1
                or not shape or len(shape) < 2 or any(type(v) is not int or v <= 0 for v in shape)
                or tuple(module.normalized_shape) != shape[-1:]
                or not math.isfinite(module.eps) or module.eps <= 0
                or input_dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("Source LayerNorm needs the actual one-hidden-axis module and typed geometry")
        self.device = torch.device(device)
        if type(allow_frozen) is not bool:
            raise ValueError("Frozen LayerNorm selection must be explicit boolean")
        self.allow_frozen = allow_frozen
        if self.device.type not in ("cpu", "xla") or not callable(boundary):
            raise ValueError("Source LayerNorm requires its actual execution device/boundary")
        if compiler_statistics_ownership is None and self.device.type == "xla":
            from .dense_compiler_statistics_ownership import selected_source_compiler_statistics_ownership
            compiler_statistics_ownership = selected_source_compiler_statistics_ownership()
        self.compiler_statistics_ownership = None
        if compiler_statistics_ownership is not None:
            from .dense_compiler_statistics_ownership import ExperimentalCompilerStatisticsOwnership
            if (type(compiler_statistics_ownership) is not ExperimentalCompilerStatisticsOwnership
                    or self.device.type != "xla"):
                raise ValueError("Compiler-owned norm statistics require their explicit XLA candidate capability")
            self.compiler_statistics_ownership = compiler_statistics_ownership.require_loaded()
        self.input_shape, self.input_dtype = shape, input_dtype
        self.width, self.epsilon = shape[-1], float(module.eps)
        affine = {name: value for name, value in module.named_parameters(recurse=False)}
        self.trainable_local = tuple(name for name, value in affine.items() if value.requires_grad)
        if ((not self.trainable_local and not allow_frozen) or set(parameter_names) != set(self.trainable_local)
                or any(not isinstance(value, str) or not value for value in parameter_names.values())
                or len(set(parameter_names.values())) != len(parameter_names)
                or any(name not in ("weight", "bias") or value.shape != (self.width,)
                       or value.dtype not in (torch.bfloat16, torch.float32) for name, value in affine.items())):
            raise ValueError("Source LayerNorm needs exact real trainable-affine parameter identities")
        self.names = dict(parameter_names)
        self.parameter_names = tuple(self.names[name] for name in self.trainable_local)
        self.affine_metadata = {name: (tuple(value.shape), value.dtype, tuple(value.stride()))
                                for name, value in affine.items()}
        self.frozen_pool = frozen_pool
        self.frozen = {name: (value.detach().to(self.device) if frozen_pool is None else
            frozen_pool.acquire(value, value.detach()))
                       for name, value in affine.items() if not value.requires_grad}
        if self.frozen:
            keys = tuple(self.frozen)
            self.frozen = dict(zip(keys, boundary(tuple(self.frozen.values())), strict=True))
        from .dense_compiler_statistics_ownership import source_scope_preserves_owned_bf16
        if (source_scope_preserves_owned_bf16() and self.device.type=='xla'
                and input_dtype==torch.bfloat16 and module.weight is not None
                and module.weight.dtype==torch.bfloat16
                and all(value.dtype==torch.bfloat16 for value in affine.values())):
            self.compiler_statistics_ownership=None
        self.boundary = boundary
        self.current = self.pending = self._gradients = self.authority = None
        self._completed_affine_generation = None
        self.generation = self.forward_calls = self.rematerializations = self.completed_backwards = 0
        self.algorithm_scale = self.algorithm_offset = self.destinations = None
        self.owned_bf16_algorithm = None
        self.rows = math.prod(self.input_shape[:-1])
        self.prefix = "source_trainable_layer_norm"
        if self.compiler_statistics_ownership is not None:
            # Qualified compiler candidate owns every mutable BN statistic.
            # Reuse the unchanged high-level callable+actual source autograd
            # below, including gamma. No alternate norm math or steady HOST path.
            pass
        elif (self.device.type == "xla" and _source_uses_private_bf16_statistics(module, input_dtype)):
            from .dense_projection import DenseDestinations
            from .dense_owned_source_layer_norm import OwnedSourceBF16LayerNorm
            self.destinations = DenseDestinations(self.device, namespace=next(_NORMALIZATION_NAMESPACES))
            self.owned_bf16_algorithm = OwnedSourceBF16LayerNorm(module, rows=self.rows, device=self.device,
                destinations=self.destinations, prefix=self.prefix, boundary=self.boundary)
            self.algorithm_scale = self.owned_bf16_algorithm.algorithm_scale
            self.algorithm_offset = self.owned_bf16_algorithm.algorithm_offset
        elif self.device.type == "xla" and "weight" in self.trainable_local:
            if self.rows % 32 or self.width % 32:
                raise ValueError("Owned SourceTT norm statistics need the actual physical tile geometry")
            from .dense_projection import DenseDestinations
            self.destinations = DenseDestinations(self.device, namespace=next(_NORMALIZATION_NAMESPACES))
            # Reuse the existing qualified BF16/FP32 row-normalization identity
            # mechanism. Literal expand(1)/expand(0) corrupt repeated norm gamma
            # replay in this XLA runtime; these are immutable device DATA.
            self.algorithm_scale, self.algorithm_offset = self.boundary((
                torch.ones(self.rows, dtype=input_dtype).to(self.device),
                torch.zeros(self.rows, dtype=input_dtype).to(self.device)))

    def refresh(self, logical):
        if self._completed_affine_generation is not None:
            raise RuntimeError('Release completed Source norm affine generation before refresh')
        if self.frozen_pool is not None:self.frozen_pool.require_unchanged()
        if self.pending is not None or self._gradients is not None:
            raise RuntimeError("Consume trainable LayerNorm backward/gradients before refresh")
        current = dict(self.frozen)
        for name in self.trainable_local:
            if self.names[name] not in logical:
                raise ValueError("Current packed state omits LayerNorm parameter: " + self.names[name])
            value = logical[self.names[name]]
            shape, dtype, stride = self.affine_metadata[name]
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != dtype or value.device != self.device
                    or tuple(value.stride()) != stride):
                raise ValueError("Current LayerNorm parameter changed its source type/layout")
            current[name] = value  # Actual packed tensor alias; no clone/cast.
        self.current, self.authority = current, object()
        if self.owned_bf16_algorithm is not None:
            self.owned_bf16_algorithm.bind_affine(current.get("weight"), current.get("bias"))
        self.generation += 1

    def retain_completed_affine_generation(self, *, completed_boundary):
        if (completed_boundary is not True or self._completed_affine_generation is not None
                or self.input_dtype!=torch.float32 or self.owned_bf16_algorithm is not None
                or not (self.parameter_names or self.allow_frozen and self.frozen_pool is not None)
                or self.current is None or self._gradients is not None
                or self.pending is None or self.pending.owner is not self
                or self.pending.generation!=self.generation or self.pending.authority is not self.authority):
            raise RuntimeError('Source affine retention requires its actual completed ordinal forward generation')
        self.pending.require_unchanged_runtime_inputs()
        roots=tuple(self.current.items())
        if any(value.requires_grad or value.device!=self.device for _,value in roots):
            raise ValueError('Retained Source affine roots must be actual immutable packed parameter views')
        if any(getattr(self.pending,name)is not value for name,value in roots):
            raise RuntimeError('Source norm saved affine differs from its actual completed current root')
        keys=tuple((_version(value),tuple(value.shape),value.dtype,value.device,
                    tuple(value.stride()),value.requires_grad)for _,value in roots)
        pin=SourceTTCompletedAffineGeneration(self,self.generation,self.authority,roots,keys)
        self._completed_affine_generation=pin
        try:pin.require_current()
        except BaseException:
            self._completed_affine_generation=None
            raise
        return pin

    def release_completed_affine_generation(self,pin,*,completed_boundary):
        if (completed_boundary is not True or pin is not self._completed_affine_generation
                or self.pending is not None or self._gradients is not None):
            raise RuntimeError('Release Source affine generation only after completed local VJP and gradient consumption')
        pin.require_current()
        self._completed_affine_generation=None

    def _input(self, value):
        if (not isinstance(value, torch.Tensor) or value.device != self.device
                or value.dtype != self.input_dtype or not value.is_contiguous()
                or tuple(value.shape) not in (self.input_shape, (math.prod(self.input_shape[:-1]), self.width))):
            raise ValueError("LayerNorm operand differs from its actual source geometry/type/layout")
        return value.reshape(self.input_shape)

    @torch.no_grad()
    def forward(self, source, *, save_backward=True):
        if self.current is None or self.pending is not None or self._gradients is not None:
            raise RuntimeError("Source LayerNorm needs a healthy refreshed idle generation")
        if type(save_backward) is not bool:
            raise ValueError("LayerNorm checkpoint selection must be boolean")
        value = self._input(source)
        weight, bias = self.current.get("weight"), self.current.get("bias")
        if self.owned_bf16_algorithm is not None:
            result, _ = self.owned_bf16_algorithm.forward_source(value.reshape(self.rows, self.width))
            result = result.reshape_as(source)
        else:
            result = F.layer_norm(value, (self.width,), weight, bias, self.epsilon).reshape_as(source)
        self.forward_calls += 1
        saved = None
        if save_backward:
            values = tuple(t for t in (source, weight, bias) if t is not None)
            saved = SourceTTLayerNormCheckpoint(self, self.generation, self.authority,
                source, weight, bias, tuple(_version(t) for t in values))
            self.pending = saved
        return result, saved

    def backward(self, saved, gradient):
        if (not isinstance(saved, SourceTTLayerNormCheckpoint) or saved.owner is not self
                or saved.generation != self.generation or saved.authority is not self.authority
                or self.pending is None or self.pending.authority is not saved.authority
                or self._gradients is not None):
            raise RuntimeError("LayerNorm VJP needs its same-owner unconsumed generation")
        saved.require_unchanged_runtime_inputs()
        if tuple(gradient.shape) != tuple(saved.source.shape):
            raise ValueError("LayerNorm output gradient changed the caller shape")
        actual_gradient = self._input(gradient)
        if self.owned_bf16_algorithm is not None:
            # Rematerialize the SAME source arithmetic with private mutable
            # statistics. No unsafe implicit cached identities or new adjoint.
            dx = self.owned_bf16_algorithm.input_gradient(saved.source, saved.weight, saved.bias,
                actual_gradient, input_shape=self.input_shape)
            gradients = {}
            if "weight" in self.trainable_local:
                gradients[self.names["weight"]] = self._owned_gamma_gradient(saved, gradient)
            if "bias" in self.trainable_local:
                gradients[self.names["bias"]] = actual_gradient.sum(
                    list(range(len(self.input_shape) - 1)), keepdim=True).reshape(self.width)
            for name, value in gradients.items():
                local = next(key for key in self.trainable_local if self.names[key] == name)
                shape, dtype, _ = self.affine_metadata[local]
                if tuple(value.shape) != shape or value.dtype != dtype or value.device != self.device:
                    raise ValueError("Owned source LayerNorm VJP changed an affine gradient contract")
            self.pending, self._gradients = None, gradients
            self.rematerializations += 1
            self.completed_backwards += 1
            return dx.reshape_as(saved.source)
        # Original high-level SourceTT callable and VJP, intentionally NOT
        # torch.ops.aten.native_layer_norm(_backward). This is cold preparation.
        with torch.enable_grad():
            source = self._input(saved.source).detach().requires_grad_(True)
            actual = {}
            for name, value in (("weight", saved.weight), ("bias", saved.bias)):
                if value is not None:
                    actual[name] = value.detach().requires_grad_(name in self.trainable_local)
            result = F.layer_norm(source, (self.width,), actual.get("weight"),
                                  actual.get("bias"), self.epsilon)
            targets = (source, *(actual[name] for name in self.trainable_local))
            values = torch.autograd.grad(result, targets, actual_gradient,
                retain_graph=False, create_graph=False, allow_unused=False)
        dx, *affine = values
        gradients = {self.names[name]: value for name, value in zip(self.trainable_local, affine, strict=True)}
        if self.algorithm_scale is not None:
            gradients[self.names["weight"]] = self._owned_gamma_gradient(saved, gradient)
        for name, value in gradients.items():
            local = next(key for key in self.trainable_local if self.names[key] == name)
            shape, dtype, _ = self.affine_metadata[local]
            if tuple(value.shape) != shape or value.dtype != dtype or value.device != self.device:
                raise ValueError("Original LayerNorm VJP changed an affine gradient contract")
        self.pending, self._gradients = None, gradients
        self.rematerializations += 1
        self.completed_backwards += 1
        return dx.reshape_as(saved.source)

    def backward_with_residual(self, saved, gradient, residual_gradient):
        """Actual source joint norm/identity-output VJP, not completed dx+skip.

        This additive candidate is for actual FP32 trainable affine Source
        modules only. Existing frozen promoted pieces and BF16 private owner
        remain unchanged. The enclosing layer owns the returned joined input
        derivative and consumes affine gradients separately through take_gradients.
        """
        if (self.input_dtype!=torch.float32 or not self.trainable_local
                or self.owned_bf16_algorithm is not None):
            raise ValueError('Joint source norm requires actual FP32 trainable highlevel affine semantics')
        if self.device.type=='xla' and self.compiler_statistics_ownership is None:
            raise ValueError('Joint source norm requires its real compiler-owned private statistics capability')
        if (not isinstance(saved,SourceTTLayerNormCheckpoint) or saved.owner is not self
                or saved.generation!=self.generation or saved.authority is not self.authority
                or self.pending is None or self.pending.authority is not saved.authority
                or self._gradients is not None):
            raise RuntimeError('Joint source norm VJP needs its same-owner unconsumed generation')
        saved.require_unchanged_runtime_inputs()
        if (tuple(gradient.shape)!=tuple(saved.source.shape)
                or tuple(residual_gradient.shape)!=tuple(saved.source.shape)):
            raise ValueError('Joint norm and direct residual cotangents must preserve the actual caller shape')
        actual_gradient=self._input(gradient)
        actual_residual=self._input(residual_gradient)
        # Original tuple-output source graph: (LayerNorm(x), x). Both original
        # cotangents enter the SAME autograd invocation. Never add a completed
        # isolated norm derivative after the original reduction has finished.
        with torch.enable_grad():
            source=self._input(saved.source).detach().requires_grad_(True)
            actual={name:value.detach().requires_grad_(name in self.trainable_local)
                for name,value in(('weight',saved.weight),('bias',saved.bias))if value is not None}
            normalized=F.layer_norm(source,(self.width,),actual.get('weight'),actual.get('bias'),self.epsilon)
            targets=(source,*(actual[name]for name in self.trainable_local))
            values=torch.autograd.grad((normalized,source),targets,(actual_gradient,actual_residual),
                retain_graph=False,create_graph=False,allow_unused=False)
        joined,*affine=values
        gradients={self.names[name]:value for name,value in zip(self.trainable_local,affine,strict=True)}
        for name,value in gradients.items():
            local=next(key for key in self.trainable_local if self.names[key]==name)
            shape,dtype,_=self.affine_metadata[local]
            if tuple(value.shape)!=shape or value.dtype!=dtype or value.device!=self.device:
                raise ValueError('Actual joint Source norm changed its affine VJP precision/layout')
        self.pending,self._gradients=None,gradients
        self.rematerializations+=1;self.completed_backwards+=1
        return joined.reshape_as(saved.source)

    def _boundary(self, values):
        return tuple(self.boundary(tuple(values)))

    def _owned_gamma_gradient(self, saved, gradient):
        # This is the LITERAL actual source gamma graph captured in14144:
        # native_batch_norm -> view -> mul(alpha1) -> dy*value -> sum(B,S).
        # Only its implicit, incorrectly retained identity operands become
        # the existing qualified private device-data row identities.
        from .dense_native_affine_layer_norm import DenseNativeAffineLayerNorm
        flat = saved.source.reshape(self.rows, self.width)
        if self.owned_bf16_algorithm is not None:
            normalized, _mean, _rstd = self.owned_bf16_algorithm.normalized_source(flat)
        else:
            working = DenseNativeAffineLayerNorm._normalization_input(self, flat)
            normalized, _mean, _rstd = torch.ops.aten.native_batch_norm.default(
                working.reshape(1, self.rows, self.width),
                self.algorithm_scale, self.algorithm_offset, None, None, True, 0.0, self.epsilon)
        normalized = normalized.reshape(self.input_shape) * 1.0
        weighted = self._input(gradient) * normalized
        axes = list(range(len(self.input_shape) - 1))
        return weighted.sum(axes, keepdim=True).reshape(self.width).to(saved.weight.dtype)

    def take_gradients(self):
        if self._gradients is None:
            raise RuntimeError("LayerNorm gradients are absent or already consumed")
        result, self._gradients = self._gradients, None
        return result

    def boundary_tensors(self):
        values = list(self.frozen.values())
        values.extend(value for value in (self.algorithm_scale, self.algorithm_offset) if value is not None)
        if self.destinations is not None:
            values.extend(self.destinations.values.values())
        if self.owned_bf16_algorithm is not None:
            values.extend(self.owned_bf16_algorithm.boundary_tensors())
        if self.current is not None:
            values.extend(self.current.values())
        if self.pending is not None:
            values.extend(self.pending.tensors)
        if self._gradients is not None:
            values.extend(self._gradients.values())
        return tuple({id(value): value for value in values}.values())

    def rebind_leaves(self, mapping):
        pin=self._completed_affine_generation
        if pin is not None:pin.require_current()
        retained={}if pin is None else{id(value):value for _,value in pin.roots}
        # Only exact already-DATA objects protected by the completed-generation
        # pin are preserved. Other operands retain the existing mapped boundary.
        leaf = lambda value: retained.get(id(value),mapping[id(value)])
        if self.owned_bf16_algorithm is not None:
            self.owned_bf16_algorithm.rebind_leaves(mapping)
        if self.algorithm_scale is not None:
            self.algorithm_scale, self.algorithm_offset = leaf(self.algorithm_scale), leaf(self.algorithm_offset)
        if self.destinations is not None:
            self.destinations.values = {name: leaf(value) for name, value in self.destinations.values.items()}
        self.frozen = {name: leaf(value) for name, value in self.frozen.items()}
        if self.current is not None:
            self.current = {name: leaf(value) for name, value in self.current.items()}
        if self.pending is not None:
            self.pending = self.pending.rebind(lambda values: tuple(leaf(value) for value in values))
        if self._gradients is not None:
            self._gradients = {name: leaf(value) for name, value in self._gradients.items()}

    def provenance(self):
        result = dict(contract="actual_source_TT_trainable_LayerNorm_same_generation_remat_v1",
            input_shape=self.input_shape, input_dtype=str(self.input_dtype), epsilon=self.epsilon,
            parameter_names=self.parameter_names, trainable_affine=self.trainable_local,
            affine_dtypes={name:str(metadata[1])for name,metadata in self.affine_metadata.items()},
            frozen_only_explicitly_selected=self.allow_frozen and not self.trainable_local,
            forward_owner=("source_literal_norm_private_statistics" if self.owned_bf16_algorithm is not None
                           else "original_highlevel_F.layer_norm"),
            backward_owner=("literal_original_TT_BF16_input_VJP_private_immutable_constants_and_statistics" if self.owned_bf16_algorithm is not None
                            else "original_TT_highlevel_LayerNorm_input_bias_VJP_in_cold_preparation"),
            private_statistics=None if self.owned_bf16_algorithm is None else self.owned_bf16_algorithm.provenance(),
            gamma_owner="literal_source_native_batch_norm_mul1_dy_sum_with_existing_owned_identity_transport",
            owned_normalization_identity=self.algorithm_scale is not None,
            checkpoint="original_source_and_current_affine_aliases_with_generation_and_version_guards",
            rematerialization="one_deterministic_norm_forward_per_backward; no_saved_opaque_graph",
            rematerializations=self.rematerializations, completed_backwards=self.completed_backwards,
            steady_Native_HOST_autograd_allowed=False, numerical_accepted=False,
            physical_accepted=False, full_model_or_lifecycle_accepted=False)
        if self.compiler_statistics_ownership is not None:
            result["compiler_statistics_ownership"] = self.compiler_statistics_ownership.provenance()
            result["gamma_owner"] = "original_TT_highlevel_LayerNorm_actual_affine_VJP_in_cold_preparation"
        return result
