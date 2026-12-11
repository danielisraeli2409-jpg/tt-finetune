"""Experimental complete layer backward using existing bounded native owners.

No new attention implementation. Each projection owns its frozen-base and
LoRA gradients; attention reuses the saved existing streamed autograd context.
This is not yet public training admission or a single monolithic Metal call.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from tt_finetune.kernels.native_composed_attention_autograd import NativeStreamedComposedAttentionFunction
from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
from tt_finetune.kernels.tt_lang_rmsnorm_backward import build_tt_lang_rmsnorm_backward
from tt_finetune.kernels.tt_lang_rmsnorm_forward import build_tt_lang_rmsnorm_forward
from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward
from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
from .streamed_activation_policy import select_streamed_swiglu_backward
from .streamed_batch_attention import StreamedBatchAttention


_original_projection_scope = ContextVar("original_projection_scope", default=(None, False))


@contextmanager
def original_projection_scale_scope(geometry, *, plain_batched=False):
    """Keep the original projection private owners in the selected Source frames."""
    frames = None if geometry is None else (geometry["R"], geometry["B"], geometry["S"])
    token = _original_projection_scope.set((frames, plain_batched))
    try:
        yield
    finally:
        _original_projection_scope.reset(token)


class StreamedLayerBackward:
    def __init__(self, forward_owner, *, tensor_power_norms=(), original_loss_projection=False):
        self.owner = forward_owner
        self.original_loss_projection = original_loss_projection
        self.tensor_power_norms = frozenset(tensor_power_norms)
        if not self.tensor_power_norms <= {"input","post","q","k"}:
            raise ValueError("unknown normalization derivative contract")

    def _add(self, left, right, name):
        op = build_tt_lang_exact_residual_add(rows=left.shape[0],columns=left.shape[1])
        return op(left,right,self.owner._buffer("backward."+name,left.shape))

    def _projection(self, x, dy, h, role, gradients, accumulated=None):
        o,s = self.owner,self.owner.shape
        w = o.state.frozen[role+"_weight"]
        if role not in getattr(o,"active_lora_roles",s.active_lora_roles):
            # Literal frozen Linear VJP. No absent adapter derivative or zero
            # branch is introduced. This compiles to the same TT matmul/add
            # primitives inside the preplanned Native numerical program.
            dx=torch.matmul(dy,w)
            return dx if accumulated is None else accumulated+dx
        a = o.state.trainable[role+"_a"][:s.logical_rank]
        b = o.state.trainable[role+"_b"][:,:s.logical_rank]
        from .streamed_compiled_replay import (
            SAFE_STREAMED_CONTRACT, is_original_compiled_contract, is_safe_streamed_contract,
            requires_complete_source_replay,
        )

        contract = getattr(o, "numerical_contract", None)
        frames, plain_batched = _original_projection_scope.get()
        original_scale = frames == (s.logical_rank, s.batch_size, s.sequence_length) and (
            not plain_batched or (contract == SAFE_STREAMED_CONTRACT and x.shape[0] == s.batch_size * s.sequence_length)
        )
        # A validated original single-bucket loss can retain its literal unit
        # multiply without changing the independent local-replay tail policy.
        loss_owns_projection = (
            self.original_loss_projection and contract == SAFE_STREAMED_CONTRACT
            and s.batch_size == 1 and x.shape[0] == dy.shape[0] == s.sequence_length
        )
        arrival = ({"adapter_gradient_first": True}
            if is_original_compiled_contract(contract) else {})
        op = build_tt_lang_native_frozen_lora_backward(
            scale=s.lora_scale,tokens=x.shape[0],input_features=x.shape[1],output_features=w.shape[0],
            physical_rank=s.physical_rank,logical_rank=s.logical_rank,
            private_memory="clone",use_saved_rank=True,
            canonical_unit_scale=(
                is_safe_streamed_contract(contract) and s.lora_scale == 1.0
                and not requires_complete_source_replay(contract, s.batch_size)
                and not original_scale and not loss_owns_projection),
            accumulate_input_gradient=accumulated is not None,**arrival)
        inputs = (x,dy,w,a,b,h[:,:s.logical_rank])
        if accumulated is not None:
            inputs += (accumulated,)
        dx,da,db = op(*inputs,
            o._buffer("backward."+role+".dx",x.shape),
            o._buffer("backward."+role+".da",a.shape),
            o._buffer("backward."+role+".db",b.shape))
        gradients[role+"_a"],gradients[role+"_b"] = da,db
        return dx

    def _norm(self, x, dy, gamma, epsilon, name):
        o = self.owner
        if o.shape.norm_kind == "layer_norm" and name in ("input","post"):
            from .dense_layer_norm import frozen_layer_norm_forward,frozen_layer_norm_backward
            _,checkpoint = frozen_layer_norm_forward(x,gamma[0],o.state.frozen[name+"_beta"][0],epsilon=epsilon)
            return frozen_layer_norm_backward(checkpoint,dy)
        shape = x.shape
        x,dy = x.reshape(-1,shape[-1]),dy.reshape(-1,shape[-1])
        parts = []
        for start in range(0,x.shape[0],110*32):
            source,gradient = x[start:start+110*32],dy[start:start+110*32]
            rstd = build_tt_lang_rmsnorm_forward(sequence_length=source.shape[0],hidden_size=source.shape[1],
                epsilon=epsilon,stage="backward_rstd_expanded_fp32")(
                source,gamma[:1],o.fp32_seed,o.fp32_seed,
                o._buffer(f"backward.{name}.{start}.rstd",source.shape,dtype=torch.float32))
            dx = build_tt_lang_rmsnorm_backward(sequence_length=source.shape[0],hidden_size=source.shape[1],
                stage="final",compact_l1=True,tensor_power_derivative=name in self.tensor_power_norms)(source,gradient,gamma[:1],rstd,o.bf16_seed,
                o._buffer(f"backward.{name}.{start}.dx",source.shape))
            parts.append(dx)
        return torch.cat(parts,dim=0).reshape(shape)

    def _activation_gradients(self, gate, up, dy):
        o = self.owner
        tokens, width = gate.shape
        if select_streamed_swiglu_backward(o.device, tokens, width):
            backward = build_tt_lang_swiglu_backward(tokens=tokens, intermediate_features=width,
                math_approx_mode=False, preserve_fp32_unpack=True, exact_bf16_multiply=True,
                streamed_inputs=True)
            pair = backward(dy, gate, up,
                o._buffer("backward.activation_pair.streamed", (2 * tokens, width)))
            return pair[:tokens], pair[tokens:]
        block_rows = (110 * 32 // (width // 32)) * 32
        gate_parts, up_parts = [], []
        for start in range(0, tokens, block_rows):
            stop = min(start + block_rows, tokens)
            pair = build_tt_lang_swiglu_backward(tokens=stop-start, intermediate_features=width,
                math_approx_mode=False, preserve_fp32_unpack=True, exact_bf16_multiply=True)(
                    dy[start:stop], gate[start:stop], up[start:stop],
                    o._buffer(f"backward.activation_pair.{start}", (2 * (stop-start), width)))
            gate_parts.append(pair[:stop-start])
            up_parts.append(pair[stop-start:])
        return torch.cat(gate_parts), torch.cat(up_parts)

    @torch.no_grad()
    def backward(self, output_gradient, *, capture=False):
        o,s = self.owner,self.owner.shape
        if o._backward_state is None:
            raise RuntimeError("backward requires one saved streamed forward")
        f,context,generation = o._backward_state
        if generation != o.state.trainable_generation:
            raise RuntimeError("trainable operands changed between forward and backward")
        # A local replay may omit its dead output. The reported input
        # carries the same hidden row and column geometry.
        if tuple(output_gradient.shape) != tuple(f.get("output", f["input"]).shape):
            raise ValueError("output gradient does not match the saved layer geometry")
        gradients,edges = {},{"output":output_gradient}
        dp = self._projection(f["product"],output_gradient,f["down_h"],"down",gradients)
        edges["product"] = dp
        dg,du = self._activation_gradients(f["gate"], f["up"], dp)
        edges.update(gate=dg,up=du)
        up_dx = self._projection(f["post_norm"],du,f["up_h"],"up",gradients)
        post = self._projection(f["post_norm"],dg,f["gate_h"],"gate",gradients,accumulated=up_dx)
        edges["post_norm"] = post
        post_dx = self._norm(f["attention_residual"],post,o.state.frozen["post_gamma"],s.rmsnorm_epsilon,"post")
        residual = self._add(output_gradient,post_dx,"residual")
        edges.update(attention_residual=residual,o=residual)
        dh = self._projection(f["head"],residual,f["o_h"],"o",gradients)
        edges["head"] = dh
        attention_owner = NativeStreamedComposedAttentionFunction
        if getattr(o,'compiled_attention',None) is not None:
            attention_owner=o.compiled_attention
        elif o.position_mode == 'none':
            from tt_finetune.kernels.native_unpositioned_attention_autograd import NativeStreamedUnpositionedAttentionFunction
            attention_owner = NativeStreamedUnpositionedAttentionFunction
        elif s.rotary_dimension is not None and s.rotary_dimension != s.head_dim:
            from tt_finetune.kernels.native_partial_attention_autograd import NativePartialStreamedAttentionFunction
            attention_owner = NativePartialStreamedAttentionFunction
        if isinstance(attention_owner, StreamedBatchAttention):
            dq,dk,dv,*_ = attention_owner.backward(context, dh, token_major=True)
        else:
            dq,dk,dv,*_ = attention_owner.backward(context,
                dh.reshape(s.batch_size,s.sequence_length,s.query_heads,s.head_dim).transpose(1,2))
        edges.update(q_norm=dq,k_norm=dk)
        if s.qk_norm_epsilons:
            dq = self._norm(f["q"].reshape(f["q_norm"].shape),dq,o.state.frozen["q_gamma"],s.qk_norm_epsilons[0],"q")
            dk = self._norm(f["k"].reshape(f["k_norm"].shape),dk,o.state.frozen["k_gamma"],s.qk_norm_epsilons[1],"k")
        # Plain projected Q/K/V are needed only by a Q/K normalization
        # adjoint. The safe attention context already owns the actual Q/K/V
        # values used by attention. Here only their projection sizes matter.
        rows = f["input"].shape[0]
        dq = dq.reshape(rows, s.query_features)
        dk = dk.reshape(rows, s.kv_features)
        dv = dv.transpose(1,2).reshape(rows, s.kv_features)
        edges.update(q=dq,k=dk,v=dv)
        # Preserve the existing V -> K -> Q projection accumulation order.
        dx = None
        for role,gradient in (("v",dv),("k",dk),("q",dq)):
            dx = self._projection(f["input_norm"],gradient,f[role+"_h"],role,gradients,accumulated=dx)
        edges["input_norm"] = dx
        norm_dx = self._norm(f["input"],dx,o.state.frozen["input_gamma"],s.rmsnorm_epsilon,"input")
        dx = self._add(residual,norm_dx,"input")
        edges["input"] = dx
        o._backward_state = None
        return (dx,gradients,edges) if capture else (dx,gradients)
