"""Actual-role gated MLP component; not public model-family admission.

Reuse the qualified single-op SiLU forward and explicit native backward
contracts. Layer norm/attention/residual ownership is deliberately external.
CPU checks describe this component, never whole-model native qualification.
"""
from dataclasses import replace

import torch
import torch.nn.functional as F

from tt_finetune.kernels.interleaved_matmul_contract import shared_lhs_projection_widths
from .dense_projection import DenseDestinations, DenseProjectionOwner


class DenseGatedMLP:
    checkpoint_replay_same_generation = True
    # Existing fused owners have their own constructors and reuse only the
    # lifetime methods. They retain the legacy contract unless explicitly bound.
    activation_contract = None

    def __init__(self, canonical, *, layer, tokens, device, namespace=0, shared_frozen_from=None,
                 destinations=None, activation_contract=None, outer_result_reshape=False,batch_size=1):
        if type(outer_result_reshape) is not bool:
            raise ValueError('gated MLP linear-result reshape context must be boolean')
        self.outer_result_reshape = outer_result_reshape
        descriptor = canonical.architecture.for_layer(layer)
        if activation_contract is None:
            if (descriptor.mlp_kind != 'swiglu' or descriptor.mlp_activation != 'silu'
                    or descriptor.gate_up_layout != 'separate'):
                raise ValueError('gated MLP requires actual separate SiLU gate/up semantics')
        else:
            from .dense_separate_gated_observation import DenseSeparateGatedActivationObservation
            if (not isinstance(activation_contract, DenseSeparateGatedActivationObservation)
                    or descriptor.mlp_kind not in ('gated','swiglu') or descriptor.gate_up_layout != 'separate'):
                raise ValueError('observed gated MLP requires its actual separate unary consumer contract')
        self.activation_contract = activation_contract
        self.layer = canonical.layers[layer]
        selected = tuple(self.layer.projection(role) for role in ('gate','up','down'))
        gate, up, down = selected
        if activation_contract is not None and (
                (activation_contract.gate_path, activation_contract.up_path, activation_contract.down_path)
                != tuple(p.path for p in selected)):
            raise ValueError('observed gated activation and canonical projection paths differ')
        hidden, intermediate = descriptor.hidden_size, descriptor.intermediate_size
        if (gate.weight_out_in.shape != (intermediate,hidden)
                or up.weight_out_in.shape != gate.weight_out_in.shape
                or down.weight_out_in.shape != (hidden,intermediate)
                or (not any(p.trainable_source_module is not None for p in(gate,up))and (
                    gate.logical_rank != up.logical_rank or gate.lora_scale != up.lora_scale
                    or (gate.bias is None) != (up.bias is None)))):
            raise ValueError('gated MLP actual shapes/rank/scale/bias grouping are not represented')
        self.device = torch.device(device)
        self.tokens, self.hidden, self.intermediate = tokens, hidden, intermediate
        self.rows_per_chunk = (110*32//(intermediate//32))*32 if intermediate > 0 and intermediate%32 == 0 else 0
        if self.rows_per_chunk < 32:
            raise ValueError('gated MLP exceeds the existing bounded activation owner geometry')
        if shared_frozen_from is not None and (
                not isinstance(shared_frozen_from,DenseGatedMLP)
                or shared_frozen_from.layer is not self.layer or shared_frozen_from.device != self.device
                or shared_frozen_from.activation_contract != activation_contract
                or getattr(shared_frozen_from, 'outer_result_reshape', False) != outer_result_reshape):
            raise ValueError('shared gated MLP must have the same canonical layer and device')
        if destinations is not None and (not isinstance(destinations,DenseDestinations)
                or destinations.device != self.device or destinations.namespace != namespace):
            raise ValueError('gated MLP requires matching shared destination identity')
        # A containing layer shares one serial allocator. Independent allocators
        # with the same namespace would produce identical DPS marker tensors.
        self.destinations = destinations if destinations is not None else DenseDestinations(device, namespace=namespace)
        widths = None if gate.lora_a is None or up.lora_a is None else shared_lhs_projection_widths(output_features=(intermediate,intermediate),
            logical_rank=gate.logical_rank, scale=gate.lora_scale, base_has_bias=gate.bias is not None,
            outer_result_reshape=outer_result_reshape)
        self.projections = {}
        for index, projection in enumerate(selected):
            group = {} if projection.role == 'down'or widths is None else dict(
                reference_base_width=widths[index][0], reference_rank_width=widths[index][1])
            owner,options=DenseProjectionOwner,{}
            if projection.trainable_source_module is not None:
                from .dense_full_module_projection import DenseFullModuleProjection
                owner,options=DenseFullModuleProjection,dict(caller_shape=(batch_size,tokens//batch_size,projection.weight_out_in.shape[1]))
            elif projection.lora_a is None:
                from .dense_single_path_projection import DenseSinglePathProjection
                owner,options=DenseSinglePathProjection,dict(caller_shape=(batch_size,tokens//batch_size,projection.weight_out_in.shape[1]))
            elif projection.lora_dropout_source_module is not None and projection.dora_magnitude is None:
                if type(batch_size)is not int or batch_size<1 or tokens%batch_size:
                    raise ValueError('LoRA coefficient dropout needs its actual gated caller batch')
                from .dense_lora_input_dropout import DenseLoRAInputDropoutProjection
                owner,options=DenseLoRAInputDropoutProjection,dict(caller_shape=(batch_size,tokens//batch_size,projection.weight_out_in.shape[1]))
            elif projection.dora_magnitude is not None:
                if type(batch_size)is not int or batch_size<1 or tokens%batch_size:
                    raise ValueError('DoRA gated projection requires its actual physical caller batch')
                from .dense_dora_projection import DenseDoRAProjection
                owner,options=DenseDoRAProjection,dict(caller_shape=(batch_size,tokens//batch_size,projection.weight_out_in.shape[1]))
            self.projections[projection.role] = owner(projection,
                tokens=tokens, device=device, destinations=self.destinations,
                shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.projections[projection.role],
                **group,**options)
        self.pending = None
        self.generation = 0

    def _observed_product(self, left, right, *, name):
        """BF16 multiply boundary shared with the observed expression owner.

        Each operand is raw-word widened, each result rounded before the next
        consumer, and signed-zero words retained. This is not a relaxed native
        acceptance or permission to fuse the observed activation with product.
        Legacy qualified SiLU never calls this additive seam.
        """
        if self.device.type == 'cpu':
            return left*right
        from tt_finetune.kernels.tt_lang_bf16_widen import build_bf16_widen
        from tt_finetune.kernels.tt_lang_bf16_product_zero_sign import build_bf16_product_zero_sign
        from .segmented_resident_engine import _device_data_leaves
        wide = build_bf16_widen(rows=self.tokens, columns=self.intermediate)
        a = wide(left, self.destinations.buffer('observed_product.'+name+'.left', tuple(left.shape), torch.float32))
        b = wide(right, self.destinations.buffer('observed_product.'+name+'.right', tuple(right.shape), torch.float32))
        a,b = _device_data_leaves((a,b), allow_materialized_aliases=True)
        rounded, = _device_data_leaves(((a*b).bfloat16(),), allow_materialized_aliases=True)
        signs = build_bf16_product_zero_sign(rows=self.tokens, columns=self.intermediate)
        output = signs(left,right,rounded,self.destinations.buffer('observed_product.'+name+'.words',tuple(left.shape)))
        return _device_data_leaves((output,), allow_materialized_aliases=True)[0]

    def refresh(self, current_parameters):
        if self.pending is not None:
            raise RuntimeError('consume gated MLP backward before refreshing parameters')
        for owner in self.projections.values():
            owner.refresh(current_parameters)
        self.generation += 1

    def bucket_scratch_names(self):
        """The private outputs of the original chunked SiLU kernels."""
        if self.activation_contract is not None or getattr(self, '_original_replay_phase', False):
            return ()
        return tuple(f'{role}.{start}'
                     for start in range(0, self.tokens, self.rows_per_chunk)
                     for role in ('product', 'activation_pair'))

    @torch.no_grad()
    def forward(self, hidden, *, save_backward=True):
        if getattr(self, '_original_replay_phase', False):
            from .dense_compiled_replay import forward_replay_mlp
            return forward_replay_mlp(self, hidden, save_backward=save_backward)
        if self.pending is not None or self.generation == 0:
            raise RuntimeError('gated MLP requires current parameters and an idle lifetime')
        gate = self.projections['gate'].forward(hidden,save_backward=save_backward)
        up = self.projections['up'].forward(hidden,save_backward=save_backward)
        activation_saved = activated = None
        if self.activation_contract is not None:
            activated,activation_saved = self.activation_contract.expression.forward(gate,destinations=self.destinations)
            product = self._observed_product(activated,up,name='forward')
        elif self.device.type == 'cpu':
            # Single-op SiLU, not sigmoid/BF16 or FP32 decomposition.
            product = F.silu(gate)*up
        else:
            from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_forward
            parts = []
            for start in range(0,self.tokens,self.rows_per_chunk):
                stop = min(start+self.rows_per_chunk,self.tokens)
                operation = build_tt_lang_swiglu_forward(tokens=stop-start,
                    intermediate_features=self.intermediate,diagnostic_stage='full_builtin')
                parts.append(operation(gate[start:stop],up[start:stop],
                    self.destinations.buffer(f'product.{start}',(stop-start,self.intermediate))))
            product = torch.cat(parts,dim=0)
        result = self.projections['down'].forward(product,save_backward=save_backward)
        if save_backward:
            self.pending = (gate,up,self.generation)
            if self.activation_contract is not None:
                self.pending += (activation_saved,activated)
        return result

    @torch.no_grad()
    def backward(self, gradient, *, residual=None, adapter_gradient_first=False):
        if type(adapter_gradient_first) is not bool:
            raise ValueError('gated branch arrival selection must be an explicit Boolean')
        if adapter_gradient_first and self.activation_contract is not None:
            raise ValueError('original adapter-first arrivals require the qualified SiLU owner')
        if residual is not None:
            if adapter_gradient_first:
                raise ValueError('the original residual replay already owns its branch arrivals')
            from .dense_compiled_replay import backward_residual_mlp
            return backward_residual_mlp(self, gradient, residual=residual)
        if self.pending is None or self.pending[2] != self.generation:
            raise RuntimeError('gated MLP backward requires its unchanged saved forward')
        gate, up, _ = self.pending[:3]
        options = {'adapter_gradient_first': True} if adapter_gradient_first else {}
        product_gradient, down_gradients = self.projections['down'].backward(gradient, **options)
        if self.activation_contract is not None:
            activation_saved,activated = self.pending[3:]
            gate_gradient = self.activation_contract.expression.backward(activation_saved,
                self._observed_product(product_gradient,up,name='gate_adjoint'))
            up_gradient = self._observed_product(product_gradient,activated,name='up_adjoint')
        elif self.device.type == 'cpu':
            gate_gradient = torch.ops.aten.silu_backward.default(product_gradient*up,gate)
            up_gradient = product_gradient*F.silu(gate)
        else:
            from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward
            gate_parts, up_parts = [], []
            for start in range(0,self.tokens,self.rows_per_chunk):
                stop = min(start+self.rows_per_chunk,self.tokens)
                operation = build_tt_lang_swiglu_backward(tokens=stop-start,intermediate_features=self.intermediate,
                    math_approx_mode=False,preserve_fp32_unpack=True,exact_bf16_multiply=True)
                pair = operation(product_gradient[start:stop],gate[start:stop],up[start:stop],
                    self.destinations.buffer(f'activation_pair.{start}',(2*(stop-start),self.intermediate)))
                gate_parts.append(pair[:stop-start])
                up_parts.append(pair[stop-start:])
            gate_gradient, up_gradient = torch.cat(gate_parts), torch.cat(up_parts)
        # Preserve each BF16 arrival at the shared normalized input. The
        # original pre-norm profile places the adapter before the base in both
        # branches. Other callers keep the established base-first order.
        up_dx, up_gradients = self.projections['up'].backward(up_gradient, **options)
        dx, gate_gradients = self.projections['gate'].backward(gate_gradient,
            accumulated=up_dx, **options)
        self.pending = None
        return dx,{**down_gradients,**up_gradients,**gate_gradients}

    def boundary_tensors(self):
        tensors = [*self.destinations.values.values()]
        for owner in self.projections.values():
            if getattr(owner,'typed_projection_checkpoint',False):
                tensors.extend(owner.boundary_tensors())
                continue
            tensors.extend(value for value in (owner.weight,owner.bias,owner.a,owner.b) if value is not None)
            if owner.pending is not None:
                saved = owner.pending
                tensors.extend((saved.source,saved.rank_hidden,saved.lora_a,saved.lora_b))
        if self.pending is not None:
            tensors.extend(self.pending[:2])
            if self.activation_contract is not None:
                saved,activated = self.pending[3:]
                tensors.extend((saved.source, *(value for _,value in saved.saved), activated))
        return tuple(tensors)

    def rebind_leaves(self, mapping):
        leaf = lambda value: None if value is None else mapping[id(value)]
        self.destinations.values.update({name:leaf(value) for name,value in self.destinations.values.items()})
        for owner in self.projections.values():
            if getattr(owner,'typed_projection_checkpoint',False):
                owner.rebind_leaves(mapping)
                continue
            owner.weight,owner.bias,owner.a,owner.b = map(leaf,(owner.weight,owner.bias,owner.a,owner.b))
            if owner.pending is not None:
                saved = owner.pending
                owner.pending = replace(saved,source=leaf(saved.source),rank_hidden=leaf(saved.rank_hidden),
                    lora_a=leaf(saved.lora_a),lora_b=leaf(saved.lora_b))
        if self.pending is not None:
            previous = self.pending
            self.pending = (leaf(previous[0]),leaf(previous[1]),previous[2])
            if self.activation_contract is not None:
                saved,activated = previous[3:]
                self.pending += (replace(saved,source=leaf(saved.source),
                    saved=tuple((index,leaf(value)) for index,value in saved.saved)),leaf(activated))

    def rebind(self, boundary, extra=()):
        unique = tuple({id(value):value for value in (*self.boundary_tensors(),*extra)}.values())
        leaves = tuple(boundary(unique))
        if len(leaves) != len(unique) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a,b in zip(unique,leaves)):
            raise ValueError('gated MLP boundary changed its tensor contract')
        mapping = dict(zip(map(id,unique),leaves))
        self.rebind_leaves(mapping)
        leaf = lambda value: mapping[id(value)]
        return tuple(leaf(value) for value in extra)
