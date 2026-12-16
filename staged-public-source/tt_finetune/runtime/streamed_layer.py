"""Explicit native forward consumer of the streamed packed-state interface.

Experimental integration component, not public native admission. Projection,
normalization and activation reuse existing native programs. Attention reuses
the qualified FlashAttention implementation; no new attention math lives here.
Backward integration and full-model qualification remain separate requirements.
"""
from __future__ import annotations

import torch

from .streamed_activation_policy import coalesced_replay_rows, record_coalesced_replay
from .packed_state import PackedTransformerStack
from .streamed_norm_seed import streamed_norm_seed_shape
from .streamed_state import StreamedLayerOperands, upload_streamed_seed
from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_geometry_lora_projection_forward
from tt_finetune.kernels.tt_lang_rmsnorm_forward import build_tt_lang_rmsnorm_forward
from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_forward
from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase, shared_lhs_projection_widths
from tt_finetune.kernels.native_composed_attention_autograd import (
    NativeStreamedComposedAttentionFunction,
)


class _StreamedAttentionContext:
    """Manual autograd context without a self-capturing stored callback.

    The layer owns this context until backward consumes its saved state. A
    lambda closing over the context creates a cycle and keeps device tensors
    alive past that boundary, potentially for many training steps.
    """

    def save_for_backward(self, *values):
        self.saved_tensors = values


def streamed_destination_tag(layer, namespace, serial):
    # Seven base-128 digits encode disjoint layer/local namespaces.
    marker = (layer << 32) | serial
    tag = [((marker >> (7 * digit)) & 127) / 128 for digit in range(7)]
    tag.append(1.0)
    tag.extend(((namespace >> (7 * digit)) & 127) / 128 for digit in range(3))
    return tag


def streamed_rotary_tables(packed):
    """Decode the original packed cosine and sine pages in row order."""
    sequence, width = packed.shape.sequence_length, packed.shape.head_dim
    values = packed.rotary_pages.reshape(2, sequence // 32, width // 32, 32, 32)
    return values.permute(0, 1, 3, 2, 4).reshape(2, sequence, width)


class StreamedLayerForward:
    def __init__(self, packed: PackedTransformerStack, *, layer: int, device,
                 shared_frozen=None, seed_namespace: int = 0, numerical_contract=None,
                 seed_input=None, placed_rotary=None, trainable_bank_owner=None):
        from .streamed_compiled_replay import is_original_compiled_contract,represented_shape,bounded_streamed_batch_contract
        if numerical_contract is not None and not is_original_compiled_contract(numerical_contract):
            raise ValueError('unknown streamed numerical contract')
        if numerical_contract is not None and (torch.device(device).type != 'xla'
                or not represented_shape(packed.shape,contract=numerical_contract,
                    allow_wide_rank=True,allow_tiled_sequence=True,allow_nonunit_scale=True,allow_partial_targets=True,
                    allow_batch=(packed.shape.batch_size == 1 or bounded_streamed_batch_contract(numerical_contract)))):
            raise ValueError('unrepresented original streamed replay geometry')
        self.numerical_contract=numerical_contract
        self.compiled_attention=None
        self.compiled_replay_active=False
        self.state = StreamedLayerOperands(packed,layer=layer,device=device,
            shared_frozen=shared_frozen,seed_namespace=seed_namespace,seed_input=seed_input,
            **({'trainable_bank_owner':trainable_bank_owner} if trainable_bank_owner is not None else {}))
        self._seed_input = seed_input
        self._seed_namespace = seed_namespace
        self.shape = packed.shape
        self.active_lora_roles = packed.shape.roles_for_layer(layer)
        self.device = torch.device(device)
        if self.shape.batch_size != 1 and numerical_contract is None:
            raise ValueError("streamed batches require their explicit compiled numerical contract")
        from .physical_geometry import PhysicalWorkloadGeometry, RankGeometry
        self.workload = PhysicalWorkloadGeometry(RankGeometry(self.shape.logical_rank),
            self.shape.batch_size,self.shape.sequence_length)
        self.position_mode = self.shape.position_mode(layer)
        s,d = self.shape.sequence_length,self.shape.head_dim
        if placed_rotary is not None:
            self.cosine, self.sine = placed_rotary
            if (self.position_mode != "split_half_rope"
                    or any(table.device != self.device or table.dtype != torch.bfloat16
                           or tuple(table.shape) != (s, d) for table in placed_rotary)):
                raise ValueError("Placed rotary inputs changed the original streamed table ABI")
        elif self.position_mode == 'none':
            self.cosine = self.sine = None
        else:
            if packed.rotary_pages is None:
                raise ValueError("streamed layer needs the shared rotary tables")
            self.cosine,self.sine = (value.contiguous().to(device)
                                     for value in streamed_rotary_tables(packed))
        self._buffers = {}
        self._backward_state = None
        self.replay_rank_only_calls = 0
        self._seed_serial = 0
        self.bf16_seed = self._seed("bf16_zero", (32, 32), torch.bfloat16, ())
        self.fp32_seed = self._seed("fp32_zero", (32, 32), torch.float32, ())
        if numerical_contract is not None:
            from .streamed_compiled_replay import StreamedCompiledAttention,is_safe_streamed_contract
            if is_safe_streamed_contract(numerical_contract):
                from .streamed_safe_attention import SafeStreamedCompiledAttention, BoundedSafeStreamedCompiledAttention
                factory = (BoundedSafeStreamedCompiledAttention if self.shape.batch_size != 1
                    else SafeStreamedCompiledAttention)
            else:
                from .streamed_two_axis_compiled_attention import streamed_compiled_attention_owner_class
                factory = streamed_compiled_attention_owner_class(StreamedCompiledAttention)
            if self.shape.batch_size == 1:
                self.compiled_attention = factory(self)
            else:
                from .streamed_batch_attention import StreamedBatchAttention
                self.compiled_attention = StreamedBatchAttention(self,factory)

    def bind_dynamic_tables(self,cosine,sine):
        if self._backward_state is not None:
            raise RuntimeError('Cannot replace rotary input during a live streamed backward')
        if self.position_mode=='none':return
        p=self.shape
        width=p.head_dim if p.rotary_dimension is None else p.rotary_dimension
        if (self.position_mode!='split_half_rope'
                or cosine.device!=self.device or sine.device!=self.device
                or cosine.dtype!=torch.bfloat16 or sine.dtype!=cosine.dtype
                or tuple(cosine.shape)!=(p.batch_size,p.sequence_length,width)or sine.shape!=cosine.shape):
            raise ValueError('Dynamic streamed rotary needs its actual batch/sequence split-half table contract')
        padding=p.head_dim-width
        tables=(cosine[0],sine[0])if p.batch_size==1 else(cosine,sine)
        self.cosine,self.sine=(torch.nn.functional.pad(table,(0,padding))if padding else table for table in tables)

    def _seed(self, name, shape, dtype, prefix):
        if self._seed_input is None:
            return upload_streamed_seed(self.device, shape, dtype, prefix)
        return self._seed_input(f"workspace.{name}", shape, dtype, prefix)

    def _buffer(self, name, shape, dtype=torch.bfloat16):
        if name not in self._buffers:
            self._seed_serial += 1
            if self._seed_serial >= 2**32 or self.state.layer >= 2**17:
                raise RuntimeError("streamed destination identity namespace exhausted")
            from ..kernels.original_ordered_attention.selection import compact_attention_seed
            seed_shape = compact_attention_seed(self, name, shape, dtype)
            if seed_shape == shape:
                seed_shape = streamed_norm_seed_shape(self, name, shape, dtype)
            if (name == "product.replay" and dtype == torch.bfloat16
                    and coalesced_replay_rows(self.device, *shape) == shape[0]):
                seed_shape = (1, 32)
            tag = streamed_destination_tag(self.state.layer, self._seed_namespace, self._seed_serial)
            seed = self._seed(name, seed_shape, dtype, tag)
            if seed_shape != shape:
                # Original streamed_device_seed_candidate_002 initializes the
                # same tagged destination with device-side constant padding.
                seed = torch.nn.functional.pad(seed, (0, shape[1] - 32, 0, shape[0] - 1),
                                               mode="constant", value=0.0)
            self._buffers[name] = seed
        elif tuple(self._buffers[name].shape) != tuple(shape) or self._buffers[name].dtype != dtype:
            raise ValueError("streamed destination geometry changed inside one owner")
        return self._buffers[name]

    def _norm(self, value, gamma, epsilon, name):
        if self.shape.norm_kind == "layer_norm" and name in ("input_norm","post_norm"):
            from .dense_layer_norm import frozen_layer_norm_forward
            slot = "input_beta" if name == "input_norm" else "post_beta"
            output,_ = frozen_layer_norm_forward(value,gamma[0],self.state.frozen[slot][0],epsilon=epsilon)
            return output
        shape = value.shape
        flat = value.reshape(-1,shape[-1])
        parts = []
        # Existing row-parallel RMSNorm has 110 workers. Reuse bounded chunks
        # for arbitrary S/head count instead of growing a resident row arena.
        for start in range(0,flat.shape[0],110*32):
            chunk = flat[start:start+110*32]
            op = build_tt_lang_rmsnorm_forward(
                sequence_length=chunk.shape[0],hidden_size=chunk.shape[1],
                epsilon=epsilon,stage="ttnn_fused_final")
            parts.append(op(chunk,gamma[:1],self.bf16_seed,self.fp32_seed,
                            self._buffer(f"{name}.{start}",chunk.shape)))
        return torch.cat(parts,dim=0).reshape(shape)

    def _projection(self, value, role, *, qkv_consumer=False, rank_only=False):
        w = self.state.frozen[role+"_weight"]
        a,b = self.state.trainable[role+"_a"],self.state.trainable[role+"_b"]
        has_bias = self.shape.has_bias and role in ("q", "k", "v")
        group = ("q","k","v") if qkv_consumer else (("gate","up") if role in ("gate","up") else (role,))
        active_roles=getattr(self,"active_lora_roles",self.shape.active_lora_roles)
        base_width,rank_width = w.shape[0],self.shape.logical_rank*(3 if qkv_consumer else 1)
        from .streamed_compiled_replay import is_original_compiled_contract
        widths = shared_lhs_projection_widths(
            output_features=tuple(self.state.frozen[member+"_weight"].shape[0] for member in group),
            logical_rank=self.shape.logical_rank,scale=self.shape.lora_scale,
            base_has_bias=has_bias,
            adapter_active=tuple(member in active_roles for member in group),
            # Original batched PEFT reshapes each linear result before
            # scale/add; the flat legacy caller has a different fusion.
            outer_result_reshape=(
                is_original_compiled_contract(getattr(self, "numerical_contract", None))
                and getattr(self.shape, "batch_size", 1) > 1))
        base_width,rank_width = widths[group.index(role)]
        op = build_tt_lang_geometry_lora_projection_forward(
            tokens=value.shape[0],input_features=value.shape[1],output_features=w.shape[0],
            logical_rank=self.shape.logical_rank,scale=self.shape.lora_scale,
            # Match the compiler's effective shared-input width, including
            # base/A grouping after unity-scale canonicalization. This only
            # selects reduction boundaries; native operands remain separate.
            rank_k_tiles_per_phase=interleaved_matmul_k_phase(
                rows=value.shape[0],reduction=value.shape[1],
                columns=rank_width),base_reduction_width=base_width,
            lora_active=role in active_roles,has_bias=has_bias,
            # This owner always supplies a BF16 DPS output. Reuse the
            # qualified epilogue when its geometry fits the local stage.
            fused_bf16_epilogue=True)
        if rank_only:
            from tt_finetune.kernels.tt_lang_native_lora_o_path import build_replay_rank_child

            rows = value.shape[0]
            child = build_replay_rank_child(op, tokens=rows, input_features=value.shape[1],
                                            rank=self.shape.physical_rank)
            return child(value, a, self._buffer(role+".rank", (rows, self.shape.physical_rank)))
        output,h = op(value,w,a,b,
            *((self.state.frozen[role+"_bias"][:1],) if has_bias else ()),
            self._buffer(role+".output",(value.shape[0],w.shape[0])),
            self._buffer(role+".rank",(value.shape[0],self.shape.physical_rank)))
        return output,h

    @torch.no_grad()
    def forward(self, hidden, *, capture=False, save_backward=False,
                retained_mlp=None, retained_projections=None, projection_adjoint_only=False):
        s = self.shape
        tokens = self.workload.projection_rows
        if self._backward_state is not None:
            raise RuntimeError("consume the pending streamed backward before reusing layer destinations")
        if tuple(hidden.shape) != (tokens,s.hidden_features):
            raise ValueError("streamed layer input does not match its physical geometry")
        if not self.state._frozen_loaded:
            raise RuntimeError("streamed frozen operands must be loaded before forward")
        if not self.state._trainables_loaded:
            raise RuntimeError("current packed LoRA state must be loaded before forward")
        if projection_adjoint_only and (
                retained_projections is None or s.logical_rank != s.physical_rank
                or "down" not in self.active_lora_roles):
            raise RuntimeError("Rank-only replay requires a matching active down-projection adjoint")
        checkpoints = {"input": hidden}
        if retained_projections is None:
            normalized = self._norm(hidden,self.state.frozen["input_gamma"],
                                    s.rmsnorm_epsilon,"input_norm")
            checkpoints["input_norm"] = normalized
            projections = {}
            for role in ("q","k","v"):
                projections[role],checkpoints[role+"_h"] = self._projection(normalized,role,qkv_consumer=True)
                checkpoints[role] = projections[role]
            query = projections["q"].reshape(s.batch_size,s.sequence_length,s.query_heads,s.head_dim)
            key = projections["k"].reshape(s.batch_size,s.sequence_length,s.kv_heads,s.head_dim)
            value = projections["v"].reshape(s.batch_size,s.sequence_length,s.kv_heads,s.head_dim).transpose(1,2)
            if s.qk_norm_epsilons is not None:
                query = self._norm(query,self.state.frozen["q_gamma"],s.qk_norm_epsilons[0],"q_norm")
                key = self._norm(key,self.state.frozen["k_gamma"],s.qk_norm_epsilons[1],"k_norm")
            checkpoints.update(q_norm=query,k_norm=key)
        else:
            from .streamed_checkpoint_retention import validate_projection_prefix

            if (not self.compiled_replay_active or not save_backward or capture
                    or retained_mlp is not None or s.qk_norm_epsilons is None):
                raise RuntimeError("Retained projections require their local Q/K-normalized replay owner")
            validate_projection_prefix(retained_projections, hidden)
            checkpoints.update(retained_projections)
            query, key = checkpoints["q_norm"], checkpoints["k_norm"]
            value = checkpoints["v"].reshape(s.batch_size,s.sequence_length,s.kv_heads,s.head_dim).transpose(1,2)
        attention_owner = NativeStreamedComposedAttentionFunction
        cosine,sine = self.cosine,self.sine
        if self.position_mode == 'none':
            from tt_finetune.kernels.native_unpositioned_attention_autograd import NativeStreamedUnpositionedAttentionFunction
            attention_owner = NativeStreamedUnpositionedAttentionFunction
        elif s.rotary_dimension is not None and s.rotary_dimension != s.head_dim:
            from tt_finetune.kernels.native_partial_attention_autograd import NativePartialStreamedAttentionFunction
            attention_owner = NativePartialStreamedAttentionFunction
            cosine,sine = cosine[...,:s.rotary_dimension],sine[...,:s.rotary_dimension]
        if self.position_mode == 'none':
            attention_args = (query,key,value,s.attention_scale)
            if self.compiled_attention is not None:
                attention_args = (query,key,value,None,None,None,s.attention_scale)
        else:
            attention_args = (query,key,value,self.cosine,self.sine,
                self._buffer("inverse_rope",((s.query_heads+s.kv_heads)*tokens,s.head_dim)),
                s.attention_scale)
            if attention_owner is not NativeStreamedComposedAttentionFunction:
                attention_args = (query,key,value,cosine,sine,*attention_args[5:])
        if self.compiled_attention is not None:
            context = _StreamedAttentionContext()
            head = self.compiled_attention.forward(context,*attention_args)
        elif save_backward:
            context = _StreamedAttentionContext()
            head = attention_owner.forward(context,*attention_args)
        else:
            head = attention_owner.apply(*attention_args)
        head = head.transpose(1,2).reshape(tokens,s.query_features)
        checkpoints["head"] = head
        attention,checkpoints["o_h"] = self._projection(head,"o")
        checkpoints["o"] = attention
        add = build_tt_lang_exact_residual_add(rows=tokens,columns=s.hidden_features)
        residual = add(hidden,attention,self._buffer("attention_residual",hidden.shape))
        checkpoints["attention_residual"] = residual
        if retained_mlp is not None:
            from .streamed_checkpoint_retention import retained_leaves

            if (not self.compiled_replay_active or not save_backward or capture
                    or retained_mlp["input"] is not hidden):
                raise RuntimeError("Retained MLP primals require the current local replay input")
            checkpoints.update({name: retained_mlp[name] for name in retained_leaves(self.state.layer)})
        self._finish_mlp_primals(checkpoints)
        output = self._finish_forward(checkpoints, add, adjoint_only=projection_adjoint_only
            or (save_backward and not capture and self._can_omit_replay_output()))
        if save_backward:
            self._backward_state = (checkpoints,context,self.state.trainable_generation)
        return (output,checkpoints) if capture else output

    def _finish_mlp_primals(self, checkpoints):
        s = self.shape
        if "post_norm" not in checkpoints:
            checkpoints["post_norm"] = self._norm(
                checkpoints["attention_residual"], self.state.frozen["post_gamma"],
                s.rmsnorm_epsilon, "post_norm",
            )
        for role in ("gate", "up"):
            if role not in checkpoints:
                checkpoints[role], checkpoints[role + "_h"] = self._projection(
                    checkpoints["post_norm"], role,
                )

    def _can_omit_replay_output(self):
        from .streamed_compiled_replay import SAFE_STREAMED_CONTRACT, requires_complete_source_replay

        return (self.compiled_replay_active and self.numerical_contract == SAFE_STREAMED_CONTRACT
                and self.shape.batch_size == 1 and "down" in self.active_lora_roles
                and not requires_complete_source_replay(self.numerical_contract, self.shape.batch_size))

    def _finish_forward(self, checkpoints, add, *, adjoint_only=False):
        s = self.shape
        hidden = checkpoints["input"]
        residual, gate, up = (checkpoints[name] for name in ("attention_residual", "gate", "up"))
        tokens = hidden.shape[0]
        # Reuse the exact activation program within its fixed 32-job CB
        # contract. Larger S adds chunks, not more resident staging pages.
        rows_per_chunk = (110*32//(s.intermediate_features//32))*32
        if rows_per_chunk < 32:
            raise ValueError("intermediate width exceeds the bounded activation owner")
        if self.compiled_replay_active:
            coalesced = coalesced_replay_rows(self.device, tokens, s.intermediate_features)
            if coalesced is not None:
                rows_per_chunk = coalesced
                record_coalesced_replay()
        else:
            coalesced = None
        products = []
        for start in range(0,tokens,rows_per_chunk):
            stop = min(start+rows_per_chunk,tokens)
            if self.compiled_replay_active:
                from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_replay
                op=build_compiled_replay(kind='swiglu',shape=(stop-start,s.intermediate_features))
            else:
                op = build_tt_lang_swiglu_forward(tokens=stop-start,
                    intermediate_features=s.intermediate_features,diagnostic_stage="full_builtin")
            name = "product.replay" if coalesced is not None else f"product.{start}"
            products.append(op(gate[start:stop],up[start:stop],
                self._buffer(name,(stop-start,s.intermediate_features))))
        product = products[0] if coalesced is not None else torch.cat(products,dim=0)
        checkpoints["product"] = product
        if adjoint_only:
            checkpoints.pop("output", None)
            checkpoints["down_h"] = self._projection(product, "down", rank_only=True)
            self.replay_rank_only_calls += 1
            return None
        down,checkpoints["down_h"] = self._projection(product,"down")
        checkpoints["down"] = down
        output = add(residual,down,self._buffer("output",hidden.shape))
        checkpoints["output"] = output
        return output

    def replay_retained_tail(self, checkpoints, attention, generation):
        """Run the existing replay suffix using retained, completed inputs."""
        if (not self.compiled_replay_active or self._backward_state is not None
                or generation != self.state.trainable_generation):
            raise RuntimeError("Retained replay tail requires the current backwards generation")
        s = self.shape
        hidden = checkpoints["input"]
        tokens = self.workload.projection_rows
        if self.position_mode != "none":
            # Keep the original backwards destination owner. The reported
            # arena is a different seed and is not an earlier numerical value.
            arena = self._buffer("inverse_rope", ((s.query_heads+s.kv_heads)*tokens,s.head_dim))
            if len(attention.saved_tensors) != 5:
                raise ValueError("Retained rotary context must not own the old inverse destination")
            attention.saved_tensors = (*attention.saved_tensors, arena)
        self._finish_mlp_primals(checkpoints)
        add = build_tt_lang_exact_residual_add(rows=tokens, columns=s.hidden_features)
        output = self._finish_forward(checkpoints, add, adjoint_only=self._can_omit_replay_output())
        self._backward_state = (checkpoints, attention, generation)
        return output
