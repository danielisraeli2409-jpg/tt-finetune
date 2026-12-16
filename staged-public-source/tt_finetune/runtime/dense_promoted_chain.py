"""Distinct FP32 hidden / BF16 adapter native chain with explicit lifetimes.

The numerical block/projection bodies are the component and full-prototype
qualified expressions. This adapter supplies real packed-state authority,
actual geometry and shared frozen operands; it delegates no decoder autograd.
Construction is not emitted-program, model or lifecycle acceptance.
"""
import torch

from .dense_projection import DenseDestinations
from .dense_promoted_affine_block import PromotedAffineBlock
from .dense_promoted_lora_projection import PromotedLoRAProjection


ROLE = {'mlp_up': 'up', 'mlp_down': 'down'}


class PromotedLayerChain:
    projection_roles = ('qkv', 'o', 'mlp_up', 'mlp_down')
    actual_batch_owned = False

    def __init__(self, packed, profile, *, device, boundary, namespace=0, shared_frozen_from=None,global_edges=None):
        from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
        from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
        from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
        from .segmented_resident_engine import stream_initialized_input
        if packed.canonical is not profile.canonical or packed.abi_version not in('dense_adapters_v1','typed_matrix_parameters_v1','plural_typed_matrix_parameters_v1'):
            raise ValueError('promoted chain requires its actual canonical adapter ABI')
        if shared_frozen_from is not None and (type(shared_frozen_from) is not type(self)
                or shared_frozen_from.packed.canonical is not packed.canonical
                or shared_frozen_from.device != torch.device(device)):
            raise ValueError('promoted buckets may share only their same canonical frozen owner')
        self.packed, self.profile, self.device = packed, profile, torch.device(device)
        self.global_edges=global_edges
        if global_edges is not None:global_edges.validate_chain(packed,self.device)
        self._boundary, self.owner_ids = boundary, set()
        self._pending = self._failed = False
        self.layers = []
        tokens = packed.shape.sequence_length
        if packed.shape.batch_size != 1 and not self.actual_batch_owned:
            raise ValueError('promoted batching requires its explicit bounded actual-B chain')
        rows = packed.shape.batch_size*tokens
        if tokens not in profile.sites_by_sequence:
            raise ValueError('promoted chain physical geometry was not observed')
        self.sites = tuple({r['role']: r['path'] for r in profile.sites_by_sequence[tokens] if r['layer'] == i and r['role']!='projection_input'}
            for i in range(len(packed.canonical.layers)))
        self._prepare_attention_inputs(tokens)
        promoted=getattr(profile,'promoted_layer_bindings',None)
        if promoted is not None and (
                tokens not in promoted or len(promoted[tokens])!=len(packed.canonical.layers)):
            raise ValueError('promoted loaded affine bindings must cover the complete physical decoder')
        for index, layer in enumerate(packed.canonical.layers):
            descriptor = packed.canonical.architecture.for_layer(index)
            destinations = DenseDestinations(device, namespace=98200000 + namespace*2**24 + index)
            projections = {}
            for role in self.projection_roles:
                p = layer.projection(role)
                name = ROLE.get(role, role)
                callers=getattr(profile,'joint_projection_callers',None)
                if p.lora_dropout_source_module is not None or p.trainable_source_module is not None:
                    if callers is None or tokens not in callers or p.path not in callers[tokens]:
                        raise ValueError('Joint projection lost its observed actual caller precision')
                    from .dense_joint_stochastic import JointTypedProjectionPort
                    projections[name]=JointTypedProjectionPort(p,tokens=tokens,batch_size=packed.shape.batch_size,
                        device=device,destinations=destinations.scoped(role),caller=callers[tokens][p.path],
                        shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.layers[index].projections[name])
                    continue
                if shared_frozen_from is None:
                    weight, bias = boundary((
                        stream_initialized_input(f'{p.path}.weight', p.weight_out_in.T, device),
                        stream_initialized_input(f'{p.path}.bias', p.bias, device),
                    ))
                else:
                    prior = shared_frozen_from.layers[index].projections[name]
                    weight, bias = prior.weight, prior.bias
                inputs, outputs = weight.shape
                rank = p.logical_rank
                forward = build_tt_lang_native_lora_o_path(tokens=rows, hidden_features=inputs,
                    output_features=outputs, logical_rank=rank, scale=p.lora_scale, debug_stage='scaled',
                    memory_mode='all_dram', rank_k_tiles_per_phase=interleaved_matmul_k_phase(
                        rows=rows, reduction=inputs, columns=rank))
                backward = build_tt_lang_native_frozen_lora_backward(tokens=rows, input_features=inputs,
                    output_features=outputs, physical_rank=(rank+31)//32*32, logical_rank=rank,
                    scale=p.lora_scale, include_base_gradient=False, private_memory='clone')
                projections[name] = PromotedLoRAProjection(weight, bias, tokens=rows, rank=rank,
                    scale=p.lora_scale, destinations=destinations.scoped(role),
                    forward_lora=forward, backward_lora=backward, boundary=boundary,
                    **(dict(trainable_bias=True)if p.trainable_bias_parameter_name is not None else {}),
                    **(dict(linear_caller_shape=(packed.shape.batch_size,tokens,inputs)) if promoted is not None else {}))
                self.owner_ids.update((forward._tt_lang_operation_entry.operation_id,
                    backward._tt_lang_operation_entry.operation_id))
            source_norms=dict(getattr(packed.canonical,'source_norm_modules',()))
            required=frozenset(role for role,norm in(('input',layer.input_norm),('post',layer.post_norm))
                if norm.path in source_norms)
            if required and global_edges is None:
                raise ValueError('Actual trainable promoted norm requires its sole module-edge/optimizer authority')
            norms = ({role: ((None,None)if role in required or promoted is not None else
                    boundary((
                        stream_initialized_input(f'{norm.path}.weight', norm.weight, device),
                        stream_initialized_input(f'{norm.path}.bias', norm.bias, device),
                    )))
                for role,norm in(('input',layer.input_norm),('post',layer.post_norm))}
                if shared_frozen_from is None else {role:values for role,values in shared_frozen_from.layers[index].norms.items()})
            for role in required:norms.setdefault(role,(None,None))
            block = self._build_block(projections, norms, tokens=tokens, index=index,
                destinations=destinations, descriptor=descriptor)
            if required:block.required_source_norm_slots=required
            self.layers.append(block)
        self.layers = tuple(self.layers)

    def _prepare_attention_inputs(self, tokens):
        allowed = torch.ones(1, 1, tokens, tokens, dtype=torch.bool).tril()
        additive = torch.where(allowed, torch.tensor(0., dtype=torch.bfloat16),
            torch.tensor(torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16))
        self.allowed, self.additive = self._boundary((allowed.to(self.device), additive.to(self.device)))

    def _build_block(self, projections, norms, *, tokens, index, destinations, descriptor):
        return PromotedAffineBlock(projections, norms, tokens=tokens,
                query_heads=descriptor.attention_heads, head_dimension=descriptor.head_dimension,
                epsilon=self.packed.canonical.layers[index].input_norm.epsilon,
                matmul=self._matmul(destinations), boundary=self._boundary,
                allowed=self.allowed, additive_mask=self.additive)

    def _matmul(self, destinations):
        from tt_finetune.kernels.tt_lang_compiled_batched_matmul import (
            build_compiled_batched_matmul, batched_matmul_shape)
        def multiply(left, right, *, role, transpose_a=False, transpose_b=False):
            shape = batched_matmul_shape(tuple(left.shape), tuple(right.shape),
                transpose_a=transpose_a, transpose_b=transpose_b)
            operation = build_compiled_batched_matmul(lhs_shape=tuple(left.shape), rhs_shape=tuple(right.shape),
                dtype=torch.float32, transpose_a=transpose_a, transpose_b=transpose_b)
            self.owner_ids.add(operation._tt_lang_operation_entry.operation_id)
            return self._boundary((operation(left, right,
                destinations.buffer('attention.'+role, shape, torch.float32)),))[0]
        return multiply

    def _refresh_projections(self,layer,block,logical,masks,stochastic_frame):
        from .dense_joint_stochastic import JointTypedProjectionPort
        for role in self.projection_roles:
            p=layer.projection(role);port=block.projections[ROLE.get(role,role)]
            if isinstance(port,JointTypedProjectionPort)and port.complete_source_module:
                names=port.parameter_names
                values=self._boundary(tuple(logical[name]for name in names))if names else()
                port.refresh_module(dict(zip(names,values,strict=True)))
                if p.lora_dropout_source_module is not None:
                    port.bind_coefficient(masks[p.lora_dropout_source_path],stochastic_frame)
                continue
            names=(p.a_parameter_name,p.b_parameter_name,*((p.trainable_bias_parameter_name,)
                if p.trainable_bias_parameter_name is not None else()))
            magnitude={}
            if p.dora_magnitude_parameter_name is not None:
                magnitude['magnitude'],=self._boundary((logical[p.dora_magnitude_parameter_name],))
            port.refresh(*self._boundary(tuple(logical[name]for name in names)),**magnitude)
            if isinstance(port,JointTypedProjectionPort):
                port.bind_coefficient(masks[p.lora_dropout_source_path],stochastic_frame)

    @torch.no_grad()
    def forward_hidden(self, hidden, current_parameters, masks, *, save_backward=True,stochastic_frame=None):
        if self._failed or self._pending:
            raise RuntimeError('promoted chain requires healthy unconsumed state')
        tokens, width = self.packed.shape.sequence_length, self.packed.shape.hidden_features
        if hidden.shape != (1, tokens, width) or hidden.dtype != torch.float32 or hidden.device != self.device:
            raise ValueError('promoted chain requires its actual B1 FP32 hidden geometry')
        self._pending = save_backward
        try:
            logical = self.packed.logical_state(current_parameters)
            for layer, block, slots in zip(self.packed.canonical.layers, self.layers, self.sites, strict=True):
                self._refresh_projections(layer,block,logical,masks,stochastic_frame)
                hidden = block.forward(hidden, {role: masks[path] for role, path in slots.items()})
                if not save_backward:
                    block.pending = None
                    for projection in block.projections.values():
                        projection.pending = None
            return hidden
        except Exception:
            self._failed = True
            raise

    @torch.no_grad()
    def backward_raw(self, top):
        if self._failed or not self._pending:
            raise RuntimeError('promoted backward requires its healthy saved forward')
        try:
            gradient = top.reshape(1, self.packed.shape.sequence_length, self.packed.shape.hidden_features)
            named = {}
            for layer, block in reversed(tuple(zip(self.packed.canonical.layers, self.layers, strict=True))):
                gradient, values = block.backward(gradient)
                for role in self.projection_roles:
                    p = layer.projection(role)
                    from .dense_joint_stochastic import projection_parameter_names
                    names=projection_parameter_names(p)
                    named.update(zip(names,values[ROLE.get(role,role)],strict=True))
            arena=(self.packed.pack_logical_gradients(named)if self.global_edges is None else
                self.global_edges.merge_backward(named,gradient))
            arena, = self._boundary((arena,))
            self._pending = False
            return arena, gradient.reshape(-1, gradient.shape[-1])
        except Exception:
            self._failed = True
            raise
