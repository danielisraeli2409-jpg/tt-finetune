"""Qualify chained native layers, without claiming optimizer/trainer acceptance."""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from peft import LoraConfig,get_peft_model
from transformers import AutoModelForCausalLM

from blackhole_training.qualify_streamed_activation_reference import Activation
from blackhole_training.qualify_streamed_layer_forward import reference
from blackhole_training.qualify_saved_rank_backward import compare
from blackhole_training.streamed_qualification_inputs import perturb_parameter_pages,compare_forward_boundaries
from tt_finetune.runtime.packed_state import pack_transformer_stack
from tt_finetune.runtime.streamed_layer_chain import StreamedLayerChain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="Qwen/Qwen3-1.7B")
    parser.add_argument("--layers",type=int,default=2,help="zero means the entire decoder")
    parser.add_argument("--sequence",type=int,default=320)
    parser.add_argument("--rank",type=int,default=32)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--capture-boundaries",action="store_true",
                        help="diagnostic: keep all forward intermediates alive; may change fusion")
    parser.add_argument("--capture-layer-backward",type=int)
    parser.add_argument("--tensor-output",type=Path,help="post-fence CPU evidence; not an extra graph output")
    parser.add_argument("--cache",type=Path,help="fresh diagnostic lowered-IR cache")
    args = parser.parse_args()
    import torch_xla
    import torch_xla.core.xla_model as xm
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    install_native_semantic_identity()
    if args.cache:
        if args.cache.exists():
            parser.error("use a fresh diagnostic cache")
        import torch_xla.runtime as xr
        xr.initialize_cache(str(args.cache.resolve()))
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    torch_xla.set_custom_compile_options({"optimization_level":1,"math_fidelity":"hifi4","fp32_dest_acc_en":True})
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True)
    model = get_peft_model(model,LoraConfig(r=args.rank,lora_alpha=args.rank,use_rslora=True,
        lora_dropout=0,target_modules="all-linear",bias="none",task_type="CAUSAL_LM")).to(torch.bfloat16)
    decoder = model.base_model.model.model
    total_layers = len(decoder.layers)
    if not 0 <= args.layers <= total_layers:
        parser.error("layer count is outside the real decoder")
    if args.layers:
        decoder.layers = torch.nn.ModuleList(decoder.layers[:args.layers])
    width = decoder.layers[0].self_attn.q_proj.in_features
    with torch.no_grad():
        cosine,sine = decoder.rotary_emb(torch.zeros(1,args.sequence,width,dtype=torch.bfloat16),
                                         torch.arange(args.sequence).reshape(1,-1))
    packed = pack_transformer_stack(model,cosine=cosine,sine=sine,attention_mask=None,
        sequence_length=args.sequence,abi_version="streamed_v2")
    chain = StreamedLayerChain(packed,device=torch_xla.device())
    activation = torch.compile(Activation(),backend="tt",options={
        "tt_legacy_compile":True,"tt_use_aot_autograd":False,"tt_enable_torch_fx_fusion_pass":True})
    report = {"scope":"native_layer_chain_not_evolving_training", "model":args.model,
              "layers":packed.shape.layers,"total_model_layers":total_layers,
              "sequence":args.sequence,"rank":args.rank,"repeats":[],
              "native_tensor_power_norms":chain.tensor_power_norms}
    for iteration in range(args.repeats):
        source = perturb_parameter_pages(packed,(iteration+1)/1024).to(chain.device)
        hidden = (torch.randn(args.sequence,width,dtype=torch.bfloat16)/20).to(chain.device)
        # Native execution first establishes the actual current canonical
        # operands. The reference reads copies, never mutates those operands.
        actual = chain.forward_hidden(hidden,source)
        actual_layers = [o._backward_state[0]["output"].cpu() for o in chain.layers]
        actual_boundaries = [{k:v.cpu() for k,v in o._backward_state[0].items()} for o in chain.layers] if args.capture_boundaries else None
        # XLA clone may share XLAData/TensorID metadata with its source (see
        # the installed dynamo_bridge extract_compiled_graph). Keep oracle
        # storage genuinely separate from the live native owner's handles.
        # These diagnostic host copies are never inside candidate execution.
        reference_hidden = hidden.cpu().clone().to(chain.device).requires_grad_(True)
        expected = reference_hidden
        reference_parameters = {}
        forward_comparisons = []
        reference_inputs = []
        boundary_comparisons = []
        backward_edges = {}
        for index,owner in enumerate(chain.layers):
            original = owner.state.trainable
            parameters = {
                r.short_name:original[r.short_name][:r.logical_shape[0],:r.logical_shape[1]].cpu().clone().to(
                    chain.device).requires_grad_(True)
                for r in packed.regions if r.layer == index and r.parameter_name is not None}
            owner.state.trainable = parameters
            try:
                reference_inputs.append(expected)
                if args.capture_boundaries or args.capture_layer_backward == index:
                    edges = reference(owner,expected,native_attention_backward=True,activation=activation)
                    expected = edges["output"]
                    if args.capture_layer_backward == index:
                        backward_edges = {k:v for k,v in edges.items() if not k.endswith("_h")}
                else:
                    expected = reference(owner,expected,native_attention_backward=True,activation=activation)["output"]
            finally:
                owner.state.trainable = original
            torch_xla.sync(wait=True)
            forward_comparisons.append(compare(actual_layers[index],expected.cpu()))
            if args.capture_boundaries:
                boundary_comparisons.append(compare_forward_boundaries(actual_boundaries[index],
                    {k:v.cpu() for k,v in edges.items()},logical_rank=packed.shape.logical_rank,
                    physical_rank=packed.shape.physical_rank))
            for region in packed.regions:
                if region.layer == index and region.parameter_name is not None:
                    reference_parameters[region.parameter_name] = parameters[region.short_name]
        top = (torch.randn(args.sequence,width,dtype=torch.bfloat16)/32).to(chain.device)
        grads = torch.autograd.grad(expected,(*reference_inputs,*reference_parameters.values(),*backward_edges.values()),top)
        args.output.with_name(args.output.stem+f"_reference_{iteration}.stablehlo.mlir").write_text(xm.get_stablehlo(list(grads)))
        torch_xla.sync(wait=True)
        expected_dx = grads[0].cpu()
        count = len(reference_inputs)
        expected_input_gradients = [v.cpu() for v in grads[:count]]
        parameter_stop = count+len(reference_parameters)
        expected_gradients = dict(zip(reference_parameters,(v.cpu() for v in grads[count:parameter_stop]),strict=True))
        expected_edges = dict(zip(backward_edges,(v.cpu() for v in grads[parameter_stop:]),strict=True))
        arena,dx = chain.backward_raw(top,capture_input_gradients=True,capture_layer=args.capture_layer_backward)
        actual_gradients = packed.logical_gradients(arena.cpu())
        comparisons = {}
        for region in packed.regions:
            if region.parameter_name is not None:
                r,c = region.logical_shape
                name = region.parameter_name
                comparisons[name] = compare(actual_gradients[name],expected_gradients[name][:r,:c])
        row = {"iteration":iteration,"forward_layers":forward_comparisons,
               "input_gradient":compare(dx.cpu(),expected_dx),"gradients":comparisons,
               "layer_input_gradients":[compare(chain.last_input_gradients[i].cpu(),v) for i,v in enumerate(expected_input_gradients)],
               "diagnostic_forward_boundaries":boundary_comparisons}
        if chain.last_backward_edges:
            row["diagnostic_backward_edges"] = {k:compare(v.cpu(),expected_edges[k]) for k,v in chain.last_backward_edges.items()}
        if args.tensor_output:
            torch.save({"native_gradients":actual_gradients,"reference_gradients":expected_gradients,
                "native_input_gradients":[chain.last_input_gradients[i].cpu() for i in range(count)],
                "reference_input_gradients":expected_input_gradients,"report":row},args.tensor_output)
        report["repeats"].append(row)
        args.output.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(row),flush=True)
        if not all(v["exact"] and v["finite"] for v in [*forward_comparisons,row["input_gradient"],*comparisons.values()]):
            raise AssertionError("native layer chain differs from reference")


if __name__ == "__main__":
    main()
