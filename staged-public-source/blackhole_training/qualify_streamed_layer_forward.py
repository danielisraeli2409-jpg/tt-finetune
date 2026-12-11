"""Compare a packed native layer with the explicit Flash-forward contract.

This is a forward integration gate, not evolving training acceptance.
"""
import argparse
import io
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
from peft import LoraConfig,get_peft_model
from transformers import AutoModelForCausalLM

from tt_finetune.runtime.packed_state import pack_transformer_stack
from tt_finetune.runtime.streamed_layer import StreamedLayerForward
from tt_finetune.kernels.full_attention_exact_math import rotate_half
from blackhole_training.sdpa_lowering_audit import audit_sdpa_lowering
from blackhole_training.compare_tensor_bits import compare
from blackhole_training.streamed_qualification_inputs import perturb_parameter_pages,compare_forward_boundaries


def inspect_attention_entries(cache, sequence, query_heads, output):
    from ttxla_tools.serialization import parse_executable
    entries = []
    for entry in cache.iterdir():
        if not entry.is_file():
            continue
        payload = entry.read_bytes()
        offset = payload.find(b"TTSERv00")
        if offset < 0:
            continue
        ttir,ttnn,_ = parse_executable(io.BytesIO(payload[offset:]))
        if '"ttir.scaled_dot_product_attention"' not in ttir:
            continue
        ir_path = output.with_name(output.stem+"_"+entry.name+".ttnn.mlir")
        ir_path.write_text(ttnn)
        entries.append(dict(entry=entry.name,lowered_ir=str(ir_path),
                            **audit_sdpa_lowering(ttnn,sequence,query_heads=query_heads)))
    return entries


def reference(owner,hidden, *, native_attention_backward=False, activation=None):
    s = owner.shape
    w,p = owner.state.frozen,owner.state.trainable
    def norm(x,gamma,epsilon):
        xf = x.float()
        return gamma[0]*(xf*torch.rsqrt(xf.square().mean(-1,keepdim=True)+epsilon)).to(x.dtype)
    values = {"input":hidden}
    def projection(x,role):
        h = F.linear(x,p[role+"_a"][:s.logical_rank])
        values[role+"_h"] = h
        bias = w[role+"_bias"][0] if s.has_bias and role in ("q", "k", "v") else None
        return F.linear(x,w[role+"_weight"],bias)+F.linear(h,p[role+"_b"][:,:s.logical_rank])*s.lora_scale
    x = norm(hidden,w["input_gamma"],s.rmsnorm_epsilon)
    values["input_norm"] = x
    q,k,v = [projection(x,role) for role in ("q","k","v")]
    values.update(q=q,k=k,v=v)
    q = q.reshape(1,s.sequence_length,s.query_heads,s.head_dim)
    k = k.reshape(1,s.sequence_length,s.kv_heads,s.head_dim)
    v = v.reshape(1,s.sequence_length,s.kv_heads,s.head_dim).transpose(1,2)
    if s.qk_norm_epsilons:
        q = norm(q,w["q_gamma"],s.qk_norm_epsilons[0])
        k = norm(k,w["k_gamma"],s.qk_norm_epsilons[1])
    values.update(q_norm=q,k_norm=k)
    if native_attention_backward:
        from tt_finetune.kernels.native_composed_attention_autograd import NativeStreamedComposedAttentionFunction
        head = NativeStreamedComposedAttentionFunction.apply(q,k,v,owner.cosine,owner.sine,
            owner._buffer("reference_inverse_rope",((s.query_heads+s.kv_heads)*s.sequence_length,s.head_dim)),
            s.attention_scale)
    else:
        cos,sin = [t.reshape(1,1,s.sequence_length,s.head_dim) for t in (owner.cosine,owner.sine)]
        q,k = q.transpose(1,2),k.transpose(1,2)
        q,k = q*cos+rotate_half(q)*sin,k*cos+rotate_half(k)*sin
        import tt_torch.custom_ops  # noqa: F401
        head = torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,s.attention_scale)
    head = head.transpose(1,2).reshape(s.sequence_length,s.query_features)
    values["head"] = head
    o = projection(head,"o")
    values["o"] = o
    residual = hidden+o
    values["attention_residual"] = residual
    post = norm(residual,w["post_gamma"],s.rmsnorm_epsilon)
    values["post_norm"] = post
    gate,up = projection(post,"gate"),projection(post,"up")
    values.update(gate=gate,up=up)
    product = F.silu(gate)*up if activation is None else activation(gate,up)
    values["product"] = product
    down = projection(product,"down")
    values["down"] = down
    values["output"] = residual+down
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="Qwen/Qwen3-1.7B")
    parser.add_argument("--sequence",type=int,default=320)
    parser.add_argument("--rank",type=int,default=32)
    parser.add_argument("--ordinary-lora",action="store_true")
    parser.add_argument("--initial-parameters",action="store_true",
                        help="use initial adapter state instead of deterministic nonzero-B perturbations")
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--capture",type=Path)
    parser.add_argument("--backward",action="store_true",
                        help="compare the complete native layer against the existing native SDPA backward contract")
    parser.add_argument("--optimization-level",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--cache",type=Path,
                        help="fresh diagnostic IR cache; not cross-process executable reuse")
    args = parser.parse_args()
    import torch_xla
    if args.cache:
        if args.cache.exists():
            parser.error("use a fresh diagnostic cache directory")
        import torch_xla.runtime as xr
        xr.initialize_cache(str(args.cache.resolve()))
    # Request the accepted matmul precision explicitly. This is not proof the
    # emitted IR honors it: v396/v397 still lost that config in the optimized
    # pipeline, so exact boundary comparison remains the acceptance gate.
    compile_options = {"optimization_level":args.optimization_level,
                       "math_fidelity":"hifi4", "fp32_dest_acc_en":True}
    torch_xla.set_custom_compile_options(compile_options)
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    activation = None
    if args.backward:
        # Use the actual public training frontend, not an eager BF16 SiLU
        # derivative or a hand-written replacement reference. v415 proves
        # this frontend's forward and backward match the existing native
        # activation on captured operands. Decomposition alone changes the
        # forward's fusion boundary, so it is not a substitute here.
        from blackhole_training.qualify_streamed_activation_reference import Activation
        activation = torch.compile(Activation(),backend="tt",options={
            "tt_legacy_compile":True,"tt_use_aot_autograd":False,
            "tt_enable_torch_fx_fusion_pass":True})
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True)
    model = get_peft_model(model,LoraConfig(r=args.rank,lora_alpha=args.rank,use_rslora=not args.ordinary_lora,
        lora_dropout=0,target_modules="all-linear",bias="none",task_type="CAUSAL_LM")).to(torch.bfloat16)
    decoder = model.base_model.model.model
    h = decoder.layers[0].self_attn.q_proj.in_features
    with torch.no_grad():
        cos,sin = decoder.rotary_emb(torch.zeros(1,args.sequence,h,dtype=torch.bfloat16),
                                    torch.arange(args.sequence).reshape(1,-1))
    packed = pack_transformer_stack(model,cosine=cos,sine=sin,attention_mask=None,
                                   sequence_length=args.sequence,abi_version="streamed_v2")
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    install_native_semantic_identity()
    device = torch_xla.device()
    owner = StreamedLayerForward(packed,layer=0,device=device)
    owner.state.load_frozen(packed.frozen_pages.to(device))
    torch_xla.sync(wait=True)
    report = dict(scope="first_layer_forward_only_not_training",model=args.model,
                  rank=args.rank,sequence=args.sequence,repeats=[],
                  use_rslora=not args.ordinary_lora,initial_parameters=args.initial_parameters,
                  compile_options=compile_options,
                  activation_reference="actual_tt_training_frontend" if args.backward else "eager_forward")
    for iteration in range(args.repeats):
        # Change the actual canonical source between forwards, with nonzero B.
        source = (packed.trainable_pages if args.initial_parameters else
                  perturb_parameter_pages(packed,(iteration+1)/1024))
        owner.state.refresh_trainables(source.to(device))
        hidden = (torch.randn(args.sequence,h,dtype=torch.bfloat16)/20).to(device)
        torch_xla.sync(wait=True)
        torch_xla.set_custom_compile_options(compile_options)
        actual_parameters = owner.state.trainable
        if args.backward:
            reference_parameters = {
                r.short_name:actual_parameters[r.short_name][
                    :r.logical_shape[0],:r.logical_shape[1]].detach().clone().requires_grad_(True)
                for r in packed.regions if r.layer == 0 and r.parameter_name is not None}
            owner.state.trainable = reference_parameters
            reference_hidden = hidden.detach().clone().requires_grad_(True)
        else:
            reference_hidden = hidden
        try:
            with torch.set_grad_enabled(args.backward):
                expected = reference(owner,reference_hidden,native_attention_backward=args.backward,
                                     activation=activation)
        finally:
            owner.state.trainable = actual_parameters
        torch_xla.sync(wait=True)
        if args.backward:
            top = (torch.randn_like(expected["output"].cpu())/32).to(device)
            edge_names = [k for k in expected if not k.endswith("_h")]
            differentiation_inputs = {**{k:expected[k] for k in edge_names},
                                      **{"parameter."+k:v for k,v in reference_parameters.items()}}
            reference_grads = torch.autograd.grad(expected["output"],list(differentiation_inputs.values()),top)
            import torch_xla.core.xla_model as xm
            args.output.with_name(args.output.stem+f"_reference_backward_{iteration}.stablehlo.mlir").write_text(
                xm.get_stablehlo(list(reference_grads)))
            torch_xla.sync(wait=True)
            reference_grads = dict(zip(differentiation_inputs,(g.cpu() for g in reference_grads)))
        expected = {name:value.cpu() for name,value in expected.items()}
        output,candidate = owner.forward(hidden,capture=True,save_backward=args.backward)
        torch_xla.set_custom_compile_options(compile_options)
        torch_xla.sync(wait=True)
        candidate = {name:value.cpu() for name,value in candidate.items()}
        if args.capture:
            torch.save(dict(expected=expected,candidate=candidate,
                trainables={k:v.cpu() for k,v in owner.state.trainable.items()},
                shape=packed.shape,iteration=iteration),args.capture)
        boundaries = compare_forward_boundaries(candidate,expected,
            logical_rank=packed.shape.logical_rank,physical_rank=packed.shape.physical_rank)
        row = dict(iteration=iteration,boundaries=boundaries,
                   first_divergence=next((name for name,r in boundaries.items() if not r["exact"]),None))
        report["repeats"].append(row)
        if args.cache:
            report["attention_lowering"] = inspect_attention_entries(
                args.cache,args.sequence,packed.shape.query_heads,args.output)
        args.output.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(row),flush=True)
        if row["first_divergence"]:
            raise AssertionError(f"first layer forward differs: {row['first_divergence']}")
        if args.backward:
            from tt_finetune.runtime.streamed_layer_backward import StreamedLayerBackward
            _,parameters,edges = StreamedLayerBackward(owner).backward(top,capture=True)
            values = {**edges,**{"parameter."+k:v for k,v in parameters.items()}}
            import torch_xla.core.xla_model as xm
            args.output.with_name(args.output.stem+f"_backward_{iteration}.stablehlo.mlir").write_text(
                xm.get_stablehlo(list(values.values())))
            torch_xla.sync(wait=True)
            values = {k:v.cpu() for k,v in values.items()}
            if args.capture:
                torch.save(dict(expected=expected,candidate=candidate,
                    backward_reference=reference_grads,backward_candidate=values,
                    trainables={k:v.cpu() for k,v in owner.state.trainable.items()},
                    shape=packed.shape,iteration=iteration),args.capture)
            row["backward"] = {k:compare(v,reference_grads[k]) for k,v in values.items()}
            row["first_backward_divergence"] = next((k for k,v in row["backward"].items() if not v["exact"]),None)
            report["scope"] = "first_layer_forward_backward_not_evolving_training"
            args.output.write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps({"backward":row["backward"]}),flush=True)
            if row["first_backward_divergence"]:
                raise AssertionError(f"first layer backward differs: {row['first_backward_divergence']}")
        if args.cache and args.optimization_level >= 1:
            entries = report["attention_lowering"]
            if len(entries) < 2 or not all(e["flash_ops"] == 1 and not e["full_scores"] for e in entries):
                raise AssertionError("reference and candidate must both retain native Flash attention")


if __name__ == "__main__":
    main()
