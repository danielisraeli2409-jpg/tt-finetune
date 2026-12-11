"""Actual observed fused SiLU gate/up owner; construction is not qualification.

One fused frozen projection and ONE A/B pair remain authoritative. Splitting
its result cannot turn the adapter or its reduction schedule into two owners.
Existing separate gate/up paths and their branch-arrival order are untouched.
"""
import torch
import torch.nn.functional as F

from .dense_fused_gate_up_observation import DenseFusedGateUpObservation
from .dense_gated_mlp import DenseGatedMLP
from .dense_projection import DenseDestinations, DenseProjectionOwner


class DenseFusedGatedMLP(DenseGatedMLP):
    def __init__(self, canonical, *, layer, tokens, device, observation, namespace=0,
                 shared_frozen_from=None, destinations=None):
        descriptor = canonical.architecture.for_layer(layer)
        if (descriptor.mlp_kind != 'swiglu' or descriptor.gate_up_layout != 'fused'
                or not isinstance(observation, DenseFusedGateUpObservation)):
            raise ValueError('fused gated MLP requires an actual observed SiLU fused caller')
        self.layer = canonical.layers[layer]
        fused, down = (self.layer.projection(role) for role in ('gate_up', 'down'))
        hidden, intermediate = descriptor.hidden_size, descriptor.intermediate_size
        mapping = canonical.mapping.layers[layer]
        if ((observation.mlp_path, observation.fused_path, observation.down_path,
                observation.hidden_features, observation.intermediate_features) != (
                    mapping.mlp_path, fused.path, down.path, hidden, intermediate)
                or fused.weight_out_in.shape != (2*intermediate, hidden)
                or down.weight_out_in.shape != (hidden, intermediate)):
            raise ValueError('actual fused gate/up owner differs from its observed projection geometry')
        self.observation = observation
        self.device = torch.device(device)
        self.tokens, self.hidden, self.intermediate = tokens, hidden, intermediate
        self.rows_per_chunk = (110*32//(intermediate//32))*32 if intermediate > 0 and intermediate%32 == 0 else 0
        if self.rows_per_chunk < 32:
            raise ValueError('fused gated MLP exceeds existing bounded activation geometry')
        if shared_frozen_from is not None and (
                not isinstance(shared_frozen_from, DenseFusedGatedMLP)
                or shared_frozen_from.layer is not self.layer or shared_frozen_from.device != self.device
                or shared_frozen_from.observation != observation):
            raise ValueError('shared fused gated MLP must have the same actual layer/device/caller')
        if destinations is not None and (not isinstance(destinations, DenseDestinations)
                or destinations.device != self.device or destinations.namespace != namespace):
            raise ValueError('fused gated MLP requires matching shared destination identity')
        self.destinations = destinations if destinations is not None else DenseDestinations(device, namespace=namespace)
        self.projections = {projection.role: DenseProjectionOwner(projection, tokens=tokens, device=device,
            destinations=self.destinations,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.projections[projection.role])
            for projection in (fused, down)}
        from .dense_fused_gate_up_words import DenseFusedGateUpWords
        self.half_words = DenseFusedGateUpWords(tokens=tokens, intermediate=intermediate,
            device=device, destinations=self.destinations)
        self.pending = None
        self.generation = 0

    @torch.no_grad()
    def forward(self, hidden, *, save_backward=True):
        if self.pending is not None or self.generation == 0:
            raise RuntimeError('fused gated MLP requires current parameters and an idle lifetime')
        fused = self.projections['gate_up'].forward(hidden, save_backward=save_backward)
        halves = self.half_words.split(fused, name='fused.gate_up')
        gate, up = halves[self.observation.gate_half], halves[1-self.observation.gate_half]
        if self.device.type == 'cpu':
            activated = F.silu(gate)
            product = up*activated if self.observation.product_order[0] == 'up' else activated*up
        elif getattr(self, '_cached_affine_replay_phase', False):
            from .dense_cached_affine_replay import cached_replay_product
            product = cached_replay_product(self, gate, up, save_backward=save_backward)
        elif getattr(self,'_original_replay_phase',False):
            if self.observation.product_order!=('activated_gate','up'):
                raise ValueError('compiled fused activation requires its observed product order')
            from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_replay
            if not hasattr(self,'_module_replay_product'):
                self._module_replay_product=build_compiled_replay(kind='swiglu',shape=tuple(gate.shape))
            product=self._module_replay_product(gate,up,
                self.destinations.buffer('fused.joint_product',tuple(gate.shape)))
        else:
            from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_forward
            parts = []
            for start in range(0, self.tokens, self.rows_per_chunk):
                stop = min(start+self.rows_per_chunk, self.tokens)
                operation = build_tt_lang_swiglu_forward(tokens=stop-start,
                    intermediate_features=self.intermediate, diagnostic_stage='full_builtin')
                parts.append(operation(gate[start:stop], up[start:stop],
                    self.destinations.buffer(f'fused.product.{start}', (stop-start, self.intermediate))))
            product = torch.cat(parts, dim=0)
        result = self.projections['down'].forward(product, save_backward=save_backward)
        if save_backward:
            self.pending = (gate, up, self.generation)
        return result

    @torch.no_grad()
    def backward(self, gradient, *, adapter_gradient_first=False):
        if type(adapter_gradient_first) is not bool:
            raise ValueError('fused projection adjoint arrival must be explicit')
        if self.pending is None or self.pending[2] != self.generation:
            raise RuntimeError('fused gated MLP backward requires its unchanged saved forward')
        gate, up, _ = self.pending
        dproduct, down_gradients = self.projections['down'].backward(gradient,
            **(dict(adapter_gradient_first=True) if adapter_gradient_first else {}))
        if self.device.type == 'cpu':
            dgate = torch.ops.aten.silu_backward.default(dproduct*up, gate)
            dup = dproduct*F.silu(gate)
        else:
            from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward
            gate_parts, up_parts = [], []
            for start in range(0, self.tokens, self.rows_per_chunk):
                stop = min(start+self.rows_per_chunk, self.tokens)
                operation = build_tt_lang_swiglu_backward(tokens=stop-start, intermediate_features=self.intermediate,
                    math_approx_mode=False, preserve_fp32_unpack=True, exact_bf16_multiply=True)
                pair = operation(dproduct[start:stop], gate[start:stop], up[start:stop],
                    self.destinations.buffer(f'fused.activation_pair.{start}', (2*(stop-start), self.intermediate)))
                gate_parts.append(pair[:stop-start])
                up_parts.append(pair[stop-start:])
            dgate, dup = torch.cat(gate_parts), torch.cat(up_parts)
        # The actual split's adjoint concatenates, never BF16-adds independent
        # input derivatives. ONE fused reduction consumes all 2I columns.
        dfused = self.half_words.join(*((dgate, dup) if self.observation.gate_half == 0 else (dup, dgate)),
            name='fused.gate_up.gradient')
        dx, fused_gradients = self.projections['gate_up'].backward(dfused,
            **(dict(adapter_gradient_first=True) if adapter_gradient_first else {}))
        self.pending = None
        return dx, {**down_gradients, **fused_gradients}
