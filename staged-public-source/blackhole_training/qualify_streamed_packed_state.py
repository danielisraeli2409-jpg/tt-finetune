"""Qualify actual checkpoint packing for the streamed native owner interface.

This checks state transport, not full-model training or performance acceptance.
"""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from tt_finetune.runtime.packed_state import pack_transformer_stack, partition_packed_transformer_stack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--sequence", type=int, default=320)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--silicon", action="store_true")
    parser.add_argument("--device-operands", action="store_true")
    parser.add_argument("--projection-forward", action="store_true")
    args = parser.parse_args()
    if args.device_operands and not args.silicon:
        parser.error("--device-operands requires --silicon")
    if args.projection_forward and not args.device_operands:
        parser.error("--projection-forward requires --device-operands")
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True)
    model = get_peft_model(base, LoraConfig(
        r=args.rank, lora_alpha=args.rank, use_rslora=True, lora_dropout=0,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    )).to(torch.bfloat16)
    decoder = model.base_model.model.model
    hidden = int(decoder.layers[0].self_attn.q_proj.in_features)
    with torch.no_grad():
        cosine, sine = decoder.rotary_emb(
            torch.zeros(1,args.sequence,hidden,dtype=torch.bfloat16),
            torch.arange(args.sequence).reshape(1,-1))
    packed = pack_transformer_stack(
        model, cosine=cosine, sine=sine, attention_mask=None,
        sequence_length=args.sequence, abi_version="streamed_v2")
    expected = {name:value for name,value in model.named_parameters() if value.requires_grad}
    logical = packed.logical_state()
    if logical.keys() != expected.keys() or not all(torch.equal(logical[k],v) for k,v in expected.items()):
        raise AssertionError("streamed trainable packing mismatch")
    frozen_exact = 0
    for index,layer in enumerate(decoder.layers):
        for role in ("q","k","v","o","gate","up","down"):
            owner = layer.self_attn if role in ("q","k","v","o") else layer.mlp
            expected_weight = getattr(owner,role+"_proj").base_layer.weight
            if not torch.equal(packed.frozen_matrix(index,role+"_weight"),expected_weight):
                raise AssertionError("streamed frozen projection mismatch")
            frozen_exact += 1
        for role in ("q","k"):
            gamma = packed.frozen_matrix(index,role+"_gamma")
            if not torch.equal(gamma[0],getattr(layer.self_attn,role+"_norm").weight) or gamma[1:].count_nonzero():
                raise AssertionError("streamed gamma/padding mismatch")
            frozen_exact += 1
    partitions = partition_packed_transformer_stack(packed,layers_per_partition=4)
    merged = {k:v for p in partitions for k,v in p.logical_state().items()}
    if merged.keys()!=expected.keys() or not all(torch.equal(merged[k],v) for k,v in expected.items()):
        raise AssertionError("segmented state transport mismatch")
    report = dict(scope="packed_state_and_native_gamma_transport_only",
                  model=args.model, rank=args.rank, sequence=args.sequence,
                  abi=packed.abi_version, hidden=hidden, query=packed.shape.query_features,
                  qk_norm_epsilons=packed.shape.qk_norm_epsilons,
                  exact_trainables=len(logical), exact_frozen_weights=frozen_exact,
                  partitions=len(partitions), partition_state_exact=True,
                  frozen_bytes=packed.frozen_pages.numel()*2,
                  rotary_bytes=packed.rotary_pages.numel()*2,
                  full_sxs_tensor=False, native_gamma=[])
    print(json.dumps(report),flush=True)
    if args.silicon:
        import torch_xla
        from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm
        from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
        install_native_semantic_identity()
        device = torch_xla.device()
        if args.device_operands:
            from tt_finetune.runtime.streamed_state import StreamedLayerOperands
            owner = StreamedLayerOperands(packed,layer=0,device=device)
            frozen = owner.load_frozen(packed.frozen_pages.to(device))
            torch_xla.sync(wait=True)
            for name,value in frozen.items():
                actual = value.cpu()
                expected_operand = packed.frozen_matrix(0,name)
                if not torch.equal(actual,expected_operand):
                    print(json.dumps(dict(
                        operand=name, mismatches=int((actual!=expected_operand).sum()),
                        max_abs=float((actual.float()-expected_operand.float()).abs().max()),
                        matches_other=[other for other in frozen if
                            owner.frozen_shapes[other]==tuple(actual.shape) and
                            torch.equal(actual,packed.frozen_matrix(0,other))],
                    )),flush=True)
                    raise AssertionError(f"native frozen operand copy differs: {name}")
            # Update the canonical source between invocations, including all
            # padding. This is a transport check, not an optimizer qualification.
            regions = [r for r in packed.regions if r.layer == 0]
            for iteration in range(3):
                source = packed.trainable_pages.clone()
                if iteration:
                    source = (source.float()+iteration/128).to(torch.bfloat16)
                current = owner.refresh_trainables(source.to(device))
                torch_xla.sync(wait=True)
                for region in regions:
                    rows,columns = region.physical_shape
                    pages = source[region.page_offset*32:
                                   (region.page_offset+region.page_count)*32]
                    expected_matrix = pages.reshape(rows//32,columns//32,32,32).permute(
                        0,2,1,3).reshape(rows,columns)
                    if not torch.equal(current[region.short_name].cpu(),expected_matrix):
                        raise AssertionError(f"updated native operand copy differs: {region.short_name}")
            report["device_operands"] = dict(
                frozen_exact=len(frozen), trainable_exact_per_refresh=len(regions),
                refreshes=3, source_changed_between_refreshes=True,
                scope="bitwise_transport_not_optimizer_or_full_training")
            print(json.dumps(report["device_operands"]),flush=True)
            if args.projection_forward:
                from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_projection_forward
                # Keep B nonzero, so this checks the full rsLoRA path rather
                # than only the frozen base projection at initialization.
                current = owner.refresh_trainables(source.to(device))
                torch_xla.sync(wait=True)
                projection_reports = []
                for index,role in enumerate(("q","k","v","o")):
                    weight = frozen[role+"_weight"]
                    a, b = current[role+"_a"], current[role+"_b"]
                    out_features, in_features = weight.shape
                    xd = (torch.randn(args.sequence,in_features,dtype=torch.bfloat16)/20).to(device)
                    h_ref = torch.nn.functional.linear(xd,a[:args.rank])
                    y_ref = torch.nn.functional.linear(xd,weight)+torch.nn.functional.linear(
                        h_ref,b[:,:args.rank])*packed.shape.lora_scale
                    torch_xla.sync(wait=True)
                    expected_h, expected_y = h_ref.cpu(),y_ref.cpu()
                    op = build_tt_lang_native_lora_projection_forward(
                        tokens=args.sequence,input_features=in_features,output_features=out_features,
                        logical_rank=args.rank,scale=packed.shape.lora_scale)
                    y_seed = torch.full((args.sequence,out_features),(index+1)/128,
                                        dtype=torch.bfloat16).to(device)
                    h_seed = torch.full((args.sequence,packed.shape.physical_rank),(index+9)/128,
                                        dtype=torch.bfloat16).to(device)
                    y_native,h_native = op(xd,weight,a,b,y_seed,h_seed)
                    torch_xla.sync(wait=True)
                    actual_y,actual_h = y_native.cpu(),h_native.cpu()[:,:args.rank]
                    row = dict(role=role,input_features=in_features,output_features=out_features,
                               output_exact=torch.equal(expected_y,actual_y),
                               rank_hidden_exact=torch.equal(expected_h,actual_h),
                               output_mismatches=int((expected_y!=actual_y).sum()),
                               max_abs=float((expected_y.float()-actual_y.float()).abs().max()))
                    projection_reports.append(row)
                    print(json.dumps(row),flush=True)
                report["projection_forward"] = projection_reports
                if not all(row["output_exact"] and row["rank_hidden_exact"] for row in projection_reports):
                    args.output.write_text(json.dumps(report,indent=2)+"\n")
                    raise AssertionError("native packed projection forward differs from reference")
        for role,heads,epsilon in zip(("q","k"),
                (packed.shape.query_heads,packed.shape.kv_heads),packed.shape.qk_norm_epsilons):
            shape = (1,args.sequence,heads,packed.shape.head_dim)
            x = torch.randn(shape,dtype=torch.bfloat16)
            dy = torch.randn(shape,dtype=torch.bfloat16)
            results = []
            gammas = [getattr(decoder.layers[0].self_attn,role+"_norm").weight.detach(),
                      packed.frozen_matrix(0,role+"_gamma")[0].contiguous()]
            for gamma in gammas:
                xd = x.to(device).requires_grad_(True)
                out = native_qk_rmsnorm(
                    xd,gamma.to(device),epsilon=epsilon,
                    bf16_seed=torch.zeros(32,32,dtype=torch.bfloat16).to(device),
                    fp32_seed=torch.zeros(32,32,dtype=torch.float32).to(device),
                    token_major_heads=True,
                    backward_output=torch.zeros(args.sequence,heads*packed.shape.head_dim,
                                                dtype=torch.bfloat16).to(device))
                torch_xla.sync(wait=True)
                output = out.cpu()
                out.backward(dy.to(device))
                torch_xla.sync(wait=True)
                results.append((output,xd.grad.cpu()))
            exact = all(torch.equal(a.view(torch.uint8),b.view(torch.uint8))
                        for a,b in zip(*results))
            finite = all(bool(value.isfinite().all()) for pair in results for value in pair)
            report["native_gamma"].append(dict(role=role,exact=exact,finite=finite,shape=shape))
            if not exact or not finite:
                raise AssertionError("native Q/K gamma transport is not exact/finite")
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
