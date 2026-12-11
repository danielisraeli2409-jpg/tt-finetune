"""Compile existing training regions without executing model arithmetic.

Run in a host-only namespace with the pinned SDK on the Python and dynamic
library search paths. The supplied system descriptor describes hardware,
independently of any model, capture, or compiled training program.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from native_engine.direct_regions import (
    bind_compiled_edge,
    bind_compiled_ports,
    compile_region_image,
    open_compile_only_client,
    trace_region,
)


def trace_optimizer(parameter_shape=(32, 32)):
    import torch
    from tt_finetune.runtime.scheduled_adamw_math import scheduled_adamw_parameter_step

    inputs = {
        name: (parameter_shape, torch.bfloat16)
        for name in ("parameter", "gradient", "first_moment", "second_moment")
    }
    inputs.update(step=((), torch.float32), learning_rate=((), torch.float32))

    def optimizer(values):
        scheduled_adamw_parameter_step(
            *values.values(), beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01,
        )
        return {name: values[name] for name in ("parameter", "first_moment", "second_moment", "step")}

    return trace_region(inputs, optimizer)


def describe_checkpoint(checkpoint, *, lora_rank=None):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from tt_finetune.architecture import describe_model

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
        if lora_rank is not None:
            from blacksmith.experiments.torch.qwen.configs import TrainingConfig
            from blacksmith.models.torch.huggingface.hf_models import _apply_peft_adapter

            model = _apply_peft_adapter(model, TrainingConfig(
                model_name=str(checkpoint), lora_r=lora_rank, lora_alpha=lora_rank,
                lora_target_modules=["all-linear"], lora_dropout=0.0,
            ))
    model.to(dtype=torch.bfloat16)
    descriptor, mapping = describe_model(model, dtype="bfloat16")
    return model, descriptor, mapping


def trace_checkpoint_loss(checkpoint, *, batch_size, sequence_length, inference_only=False):
    from native_engine.direct_causal import trace_causal_loss

    model, descriptor, mapping = describe_checkpoint(checkpoint)
    graph, report = trace_causal_loss(model, descriptor, mapping, batch_size=batch_size,
                                      sequence_length=sequence_length, inference_only=inference_only)
    report["checkpoint"] = str(checkpoint)
    return graph, report


def trace_mlp(checkpoint, *, rank, batch_size, sequence_length, phase):
    """Stage the actual PEFT MLP and its autograd without model values."""
    import torch

    model, descriptor, mapping = describe_checkpoint(checkpoint, lora_rank=rank)
    module_path = mapping.layers[0].mlp_path
    if module_path is None:
        raise ValueError("The model does not have a separately callable MLP")
    module = model.get_submodule(module_path)
    if tuple(module.named_buffers()):
        raise ValueError("This direct MLP probe has no buffer producer")
    parameters = dict(module.named_parameters())
    trainable = tuple(name for name, parameter in parameters.items() if parameter.requires_grad)
    shape = (batch_size, sequence_length, descriptor.hidden_size)
    inputs = {"hidden": (shape, torch.bfloat16)}
    if phase != "forward":
        inputs["output_gradient"] = (shape, torch.bfloat16)
    inputs.update({f"parameter.{name}": (tuple(parameter.shape), parameter.dtype)
                   for name, parameter in parameters.items()})

    def mlp(values):
        hidden = values["hidden"]
        state = {name: values[f"parameter.{name}"] for name in parameters}
        if phase != "forward":
            hidden.requires_grad_(True)
            for name in trainable:
                state[name].requires_grad_(True)
        output = torch.func.functional_call(module, state, (hidden,), strict=True)
        if phase == "forward":
            return {"output": output}
        gradients = torch.autograd.grad(output, (hidden, *(state[name] for name in trainable)),
                                        grad_outputs=values["output_gradient"])
        names = ("hidden_gradient", *(f"gradient.{name}" for name in trainable))
        outputs = dict(zip(names, gradients, strict=True))
        return outputs if phase == "backward" else {"output": output, **outputs}

    unused_frozen_allowed = (
        tuple(f"parameter.{name}" for name in parameters if name not in trainable)
        if phase == "backward" else ()
    )
    graph, report = trace_region(inputs, mlp, optional_inputs=unused_frozen_allowed)
    report.update(checkpoint=str(checkpoint), module_path=module_path, lora_rank=rank, mlp_phase=phase)
    return graph, report


def lower_region(plugin, graph, *, directory, compiler_tools=None, client=None, region_compiler=None):
    started = monotonic()
    if region_compiler is None:
        if client is None:
            client = open_compile_only_client(plugin)
        image = compile_region_image(client, graph,
                                     compiler_options={"enable_trace": False, "enable_const_eval": False})
        reused = False
    else:
        image, reused = region_compiler.compile(graph)
    result = {"compile_seconds": monotonic() - started, "ttnn_image_bytes": len(image),
              "compiler_image_reused": reused}
    if compiler_tools is None:
        return result

    from native_engine.structural import verify_compiled_numerical_payloads
    from tt_finetune.native_compiler_metadata import extract
    from tt_finetune.runtime.native_input_tape import digest

    helper = json.loads(compiler_tools.read_text())["helpers"]["metadata"]
    binary = directory / "region.ttnn"
    binary.write_bytes(image)
    sha256 = digest(binary)
    request = directory / "metadata-request.json"
    metadata_directory = directory / "metadata"
    request.write_text(json.dumps({
        "helper": helper,
        "images": [{"path": str(binary), "sha256": sha256}],
        "output": str(metadata_directory),
    }))
    extract(request)
    metadata = json.loads((metadata_directory / f"{sha256}.json").read_text())
    (index, public), = [(index, program) for index, program in enumerate(metadata["programs"])
                        if not program["private"]]
    image_contract = {"binary_id": 0, "path": str(binary), "sha256": sha256}
    metadata_path = metadata_directory / f"{sha256}.json"
    module = {"image": image_contract, "metadata": {
        "path": str(metadata_path), "sha256": digest(metadata_path),
    }}
    continuity = verify_compiled_numerical_payloads({"modules": [module]}, [image_contract],
                                                  compiler_root=directory)
    result.update(
        image_sha256=sha256,
        schema_hash=metadata["schema_hash"],
        program_index=index,
        program_io={kind: public[kind] for kind in ("inputs", "outputs")},
        compiler_payload_continuity=continuity["images"][0]["continuity"],
        module=module,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--system-descriptor", required=True, type=Path)
    parser.add_argument("--compiler-tools", type=Path)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--evaluation-only", action="store_true", help="Trace the held-out scalar loss")
    parser.add_argument("--mlp-rank", type=int)
    parser.add_argument("--mlp-phase", choices=("forward", "backward", "joint"), default="joint")
    parser.add_argument("--adamw-parameter", help="Use the named parameter of the first mapped MLP")
    parser.add_argument("--lower", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if Path("/dev/tenstorrent").exists():
        parser.error("Use a host-only namespace with Tenstorrent device nodes hidden")
    from tt_finetune._runtime_bootstrap import activate_bundled_runtime

    activate_bundled_runtime()
    descriptor = args.system_descriptor.resolve(strict=True)
    plugin = args.plugin.resolve(strict=True)
    os.environ["TT_COMPILE_ONLY_SYSTEM_DESC"] = str(descriptor)
    os.environ["PJRT_DEVICE"] = "TT"
    os.environ["TT_PJRT_PLUGIN_DIR"] = str(plugin.parent)
    if args.lower:
        print(json.dumps(lower_region(plugin, sys.stdin.read(),
                                      directory=args.artifacts_dir or Path(os.environ["TMPDIR"]),
                                      compiler_tools=args.compiler_tools)))
        return
    if args.artifacts_dir is not None and args.compiler_tools is None:
        parser.error("Persisted compiler images require the schema-verifying metadata helper")
    if args.evaluation_only and (args.checkpoint is None or args.mlp_rank is not None
                                 or args.adamw_parameter is not None):
        parser.error("Read-only evaluation requires a checkpoint and no training-region options")

    is_optimizer = args.checkpoint is None or args.adamw_parameter is not None
    if args.adamw_parameter is not None:
        if args.checkpoint is None or args.mlp_rank is None:
            parser.error("An AdamW parameter requires a checkpoint and LoRA rank")
        checkpoint = args.checkpoint.resolve(strict=True)
        model, _, mapping = describe_checkpoint(checkpoint, lora_rank=args.mlp_rank)
        module = model.get_submodule(mapping.layers[0].mlp_path)
        parameter = module.get_parameter(args.adamw_parameter)
        if not parameter.requires_grad:
            raise ValueError("The requested AdamW operand is frozen")
        graph, report = trace_optimizer(tuple(parameter.shape))
        report.update(checkpoint=str(checkpoint), parameter=args.adamw_parameter, lora_rank=args.mlp_rank)
    elif args.checkpoint is None:
        graph, report = trace_optimizer()
    else:
        if args.batch_size < 1 or args.sequence_length < 2:
            parser.error("Causal loss requires at least one sequence of two tokens or more")
        checkpoint = args.checkpoint.resolve(strict=True)
        geometry = dict(batch_size=args.batch_size, sequence_length=args.sequence_length)
        if args.mlp_rank is None:
            graph, report = trace_checkpoint_loss(checkpoint, inference_only=args.evaluation_only, **geometry)
        else:
            graph, report = trace_mlp(checkpoint, rank=args.mlp_rank, phase=args.mlp_phase, **geometry)
    # PJRT writes the same descriptor filename for each client. Isolate the
    # compiler process so it cannot remove the tracing client's descriptor.
    with TemporaryDirectory(prefix="tt-direct-lowering-") as scratch:
        command = [sys.executable, "-B", __file__, "--plugin", str(plugin),
                   "--system-descriptor", str(descriptor), "--lower"]
        if args.compiler_tools is not None:
            command += ["--compiler-tools", str(args.compiler_tools.resolve(strict=True))]
        if args.artifacts_dir is not None:
            args.artifacts_dir.mkdir()
            command += ["--artifacts-dir", str(args.artifacts_dir.resolve())]
        compiled = subprocess.check_output(command, input=graph, text=True, env=dict(os.environ, TMPDIR=scratch))
    report.update(json.loads(compiled))
    if args.artifacts_dir is None:
        report.pop("module", None)
    if "program_io" in report:
        report["port_bindings"] = bind_compiled_ports(
            report, report.pop("program_io"),
            checked_i32_inputs=("labels",) if not is_optimizer and args.mlp_rank is None else (),
        )
        if is_optimizer:
            report["state_carry"] = [
                bind_compiled_edge(report, name, report, name)
                for name in ("parameter", "first_moment", "second_moment", "step")
            ]
    print(json.dumps(report))


if __name__ == "__main__":
    main()
