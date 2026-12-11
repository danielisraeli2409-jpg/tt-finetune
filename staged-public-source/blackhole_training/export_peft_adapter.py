#!/usr/bin/env python3
"""Convert a Blacksmith trainable-only checkpoint into a standard PEFT adapter."""

import argparse
import json
import os
from pathlib import Path
import uuid

import torch
from peft import IA3Config, LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


_TT_SPARSE_MOE_SUFFIXES = {
    "lora_A_gate_up",
    "lora_B_gate_up",
    "lora_A_down",
    "lora_B_down",
}
_TT_GENERIC_SPARSE_NAMESPACES = {
    "routed_lora_A",
    "routed_lora_B",
    "shared_lora_A",
    "shared_lora_B",
}


def _is_tt_sparse_moe_extension(name: str) -> bool:
    """Return whether ``name`` is a canonical TT sparse-expert adapter.

    PEFT cannot currently attach LoRA directly to the three-dimensional
    parallel-expert weights used by GraniteMoE.  The runtime therefore owns
    those four expert tensors per block.  They are preserved beside the
    ordinary PEFT adapter as an explicit extension, never silently discarded.
    """

    parts = name.split(".")
    return bool(
        parts[-1] in _TT_SPARSE_MOE_SUFFIXES
        or any(part in _TT_GENERIC_SPARSE_NAMESPACES for part in parts)
    )


def _preserve_adapted_projection_biases(model,source_state,output):
    """Keep real wrapped base biases in standard PEFT safetensors.

    Some PEFT versions derive ``projection.bias`` from a LoRA key, while the
    actual wrapped parameter is ``projection.base_layer.bias``. Verify the
    loaded checkpoint words and serialize that real key; stock PEFT's loader
    accepts it directly. No custom adapter format or numerical conversion.
    """
    if getattr(model.peft_config['default'],'bias',None)!='lora_only':return []
    from safetensors import safe_open
    from safetensors.torch import load_file
    names={id(value):name for name,value in model.named_parameters()};biases={}
    for module in model.modules():
        if not hasattr(module,'lora_A')or 'default'not in module.lora_A:continue
        bias=getattr(module.get_base_layer(),'bias',None)
        if bias is None:continue
        name=names[id(bias)];expected=source_state.get(name)
        if (not isinstance(expected,torch.Tensor)or tuple(expected.shape)!=tuple(bias.shape)
                or expected.dtype!=bias.dtype or not torch.equal(expected.contiguous().view(torch.uint8),
                    bias.detach().cpu().contiguous().view(torch.uint8))):
            raise ValueError('Exported projection bias is not the actual completed checkpoint: '+name)
        biases[name]=bias.detach().cpu().contiguous().clone()
    if not biases:return []
    target=Path(output)/'adapter_model.safetensors'
    with safe_open(target,framework='pt',device='cpu')as source:metadata=source.metadata()
    state=load_file(target)
    for name,value in biases.items():
        if name in state and (state[name].dtype!=value.dtype or not torch.equal(
                state[name].contiguous().view(torch.uint8),value.view(torch.uint8))):
            raise ValueError('PEFT serialized a different trained bias: '+name)
        state[name]=value
    temporary=target.with_name('.bias-complete-'+uuid.uuid4().hex+'.safetensors')
    try:
        save_file(state,temporary,metadata=metadata);os.replace(temporary,target)
    finally:temporary.unlink(missing_ok=True)
    return sorted(biases)


def _load_completed_parameter_words(model, state):
    """Restore CPU export parameters without rounding FP32 module roots.

    PEFT historically widens BF16 LoRA into FP32 during export; retain that
    exact widening contract. Actual FP32 checkpoint parameters must never be
    copied into BF16 destinations. No training arithmetic runs here.
    """
    parameters=dict(model.named_parameters())
    with torch.no_grad():
        for name,value in state.items():
            target=parameters.get(name)
            if target is None:
                continue
            if tuple(value.shape)!=tuple(target.shape):
                raise ValueError('Export checkpoint changed actual parameter shape: '+name)
            if value.dtype==torch.float32 and target.dtype==torch.bfloat16:
                target.data=target.detach().to(dtype=torch.float32)
    model.load_state_dict(state,strict=False)
    actual=model.state_dict()
    for name,expected in state.items():
        if expected.dtype not in(torch.bfloat16,torch.float32):
            continue  # Preserve pre-existing non-public legacy behavior.
        observed=actual[name]
        reference=expected
        if expected.dtype==torch.bfloat16 and observed.dtype==torch.float32:
            reference=expected.to(torch.float32)  # Exact historical widening.
        if (observed.dtype!=reference.dtype or observed.shape!=reference.shape
                or not torch.equal(observed.detach().cpu().contiguous().view(torch.uint8),
                                   reference.contiguous().view(torch.uint8))):
            raise ValueError('Export changed completed signed parameter words: '+name)


def _base_dtype(value):
    value=str(value).removeprefix('torch.')
    value={'bf16':'bfloat16','fp32':'float32'}.get(value,value)
    if value not in('bfloat16','float32'):
        raise argparse.ArgumentTypeError('base dtype must be bfloat16 or float32')
    return value


def _tokenizer_loading_settings(args):
    """Use the public saved-tokenizer contract, independently of model trust."""
    from blackhole_training.tt_trainer import TTModelConfig

    config = TTModelConfig(
        name_or_path=args.base_model,
        revision=args.model_revision,
        trust_remote_code=args.trust_remote_code,
        use_fast_tokenizer=not args.slow_tokenizer,
        tokenizer_name_or_path=args.tokenizer_name_or_path,
        tokenizer_revision=args.tokenizer_revision,
        tokenizer_trust_remote_code=(None if args.tokenizer_trust_remote_code is None
            else args.tokenizer_trust_remote_code == "true"),
        tokenizer_use_fast=(None if args.tokenizer_use_fast is None
            else args.tokenizer_use_fast == "true"),
    )
    selected = config.tokenizer_loading_settings()
    if not selected:
        return args.base_model, dict(revision=args.model_revision,
            trust_remote_code=args.trust_remote_code,
            use_fast=not args.slow_tokenizer), selected
    return selected['tokenizer_name_or_path'], dict(
        revision=selected['tokenizer_revision'],
        trust_remote_code=selected['tokenizer_trust_remote_code'],
        use_fast=selected['tokenizer_use_fast']), selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument(
        "--metadata-base-model",
        help=(
            "Portable model ID/path written to adapter_config.json. This "
            "prevents a container-only build path leaking into a "
            "standard PEFT export."
        ),
    )
    parser.add_argument("--model-revision")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--attn-implementation")
    parser.add_argument("--slow-tokenizer", action="store_true")
    parser.add_argument("--tokenizer-name-or-path")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--tokenizer-trust-remote-code", choices=("true", "false"))
    parser.add_argument("--tokenizer-use-fast", choices=("true", "false"))
    parser.add_argument("--dtype",type=_base_dtype,default="bfloat16")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter-type", choices=("lora", "ia3"), default="lora")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--alpha", type=int)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--bias", default="none")
    parser.add_argument("--modules-to-save", nargs="*")
    parser.add_argument("--use-rslora", action="store_true")
    parser.add_argument("--use-dora", action="store_true")
    parser.add_argument("--lora-plus-lr-ratio", type=float)
    parser.add_argument("--layers-to-transform", nargs="*", type=int)
    parser.add_argument("--layers-pattern")
    parser.add_argument("--init-weights", default="true")
    parser.add_argument("--feedforward-modules", nargs="*")
    parser.add_argument("--init-ia3-weights", default="true")
    parser.add_argument("--task-type", default="CAUSAL_LM")
    args = parser.parse_args()
    try:
        init_weights = json.loads(args.init_weights.lower())
    except (json.JSONDecodeError, AttributeError):
        init_weights = args.init_weights
    try:
        init_ia3_weights = json.loads(args.init_ia3_weights.lower())
    except (json.JSONDecodeError, AttributeError):
        init_ia3_weights = args.init_ia3_weights
    if args.adapter_type == "lora" and (args.rank is None or args.alpha is None):
        parser.error("--rank and --alpha are required for LoRA export")
    if args.adapter_type == "ia3" and not args.feedforward_modules:
        parser.error("--feedforward-modules is required for IA3 export")
    tokenizer_path, tokenizer_kwargs, tokenizer_selection = _tokenizer_loading_settings(args)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw_state = checkpoint["model_state_dict"]
    adapter_state = {
        key.removeprefix("_orig_mod."): value.to("cpu")
        for key, value in raw_state.items()
    }

    model_kwargs = {
        "low_cpu_mem_usage": True,
        "dtype": {"bfloat16":torch.bfloat16,"float32":torch.float32}[args.dtype],
        "use_cache": False,
        "revision": args.model_revision,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation
    # The public training loader already owns this import-only policy. Export
    # is a separate process and must honor the SAME explicit remote-code trust;
    # never supply removed-operation execution semantics or patch cached code.
    from tt_finetune.runtime.hf_import_compatibility import load_causal_model_with_import_guards
    model = load_causal_model_with_import_guards(
        AutoModelForCausalLM.from_pretrained, args.base_model, **model_kwargs)
    # Resolve the same semantic target policy used by training against the
    # actual foundation. PEFT treats "auto" as a literal module name.
    from transformers.pytorch_utils import Conv1D
    from tt_finetune.architecture import describe_model
    from blackhole_training.preflight_lora import resolve_targets
    architecture,mapping=describe_model(model)
    eligible={path:module for path,module in model.named_modules()
              if isinstance(module,(torch.nn.Linear,Conv1D))}
    if args.adapter_type == "ia3":
        # Public semantic policies must resolve against this actual model,
        # just as they do before training. PEFT does not understand role aliases.
        if args.layers_to_transform:
            from tt_finetune.targeting import select_ia3_layer_targets

            args.targets, args.feedforward_modules = select_ia3_layer_targets(model, architecture, mapping,
                targets=args.targets, feedforward=args.feedforward_modules,
                layers=args.layers_to_transform, pattern=args.layers_pattern)
        else:
            args.targets, _ = resolve_targets(args.targets, eligible, mapping)
            args.feedforward_modules, _ = resolve_targets(args.feedforward_modules, eligible, mapping)
        peft_config = IA3Config(
            target_modules=args.targets,
            feedforward_modules=args.feedforward_modules,
            task_type=args.task_type,
            modules_to_save=args.modules_to_save or None,
            init_ia3_weights=init_ia3_weights,
        )
    else:
        if args.targets != ["all-linear"] or args.layers_to_transform:
            from tt_finetune.capabilities import _resolve_targets
            from tt_finetune.targeting import select_canonical_layer_targets

            selected = _resolve_targets(model, args.targets, mapping)
            if args.layers_to_transform:
                selected = select_canonical_layer_targets(
                    selected, mapping, args.layers_to_transform, layer_count=architecture.layer_count,
                )
            args.targets = sorted(selected)
        peft_config = LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            target_modules=(
                "all-linear"
                if args.targets == ["all-linear"]
                else args.targets
            ),
            task_type=args.task_type,
            lora_dropout=args.dropout,
            bias=args.bias,
            modules_to_save=args.modules_to_save or None,
            use_rslora=args.use_rslora,
            use_dora=args.use_dora,
            layers_to_transform=args.layers_to_transform or None,
            layers_pattern=args.layers_pattern,
            init_lora_weights=init_weights,
        )
    model = get_peft_model(model, peft_config)
    exported_base_model = args.metadata_base_model or args.base_model
    exported_base_path = Path(exported_base_model).expanduser()
    if exported_base_path.exists():
        exported_base_model = str(exported_base_path.resolve())
    model.peft_config["default"].base_model_name_or_path = exported_base_model
    # This is the base-checkpoint revision, not the adapter or tokenizer
    # revision. Preserve an explicit pin for standard PEFT consumers too;
    # the tt-finetune sidecar alone cannot protect an ordinary PEFT reload.
    if args.model_revision is not None:
        model.peft_config["default"].revision = args.model_revision

    model_keys = set(model.state_dict())
    unexpected = sorted(set(adapter_state) - model_keys)
    tt_sparse_moe_state = {
        key: adapter_state[key]
        for key in unexpected
        if _is_tt_sparse_moe_extension(key)
    }
    unsupported_unexpected = sorted(
        set(unexpected) - set(tt_sparse_moe_state)
    )
    expected_trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing_trainable = sorted(expected_trainable - set(adapter_state))
    if unsupported_unexpected or missing_trainable:
        raise RuntimeError(
            "Checkpoint does not match requested PEFT topology.\n"
            "Unsupported unexpected keys "
            f"({len(unsupported_unexpected)}): {unsupported_unexpected[:10]}\n"
            f"Missing trainable keys ({len(missing_trainable)}): {missing_trainable[:10]}"
        )

    standard_adapter_state = {
        key: value
        for key, value in adapter_state.items()
        if key in model_keys
    }
    _load_completed_parameter_words(model,standard_adapter_state)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    completed_bias_names=_preserve_adapted_projection_biases(model,standard_adapter_state,args.output)
    AutoTokenizer.from_pretrained(
        tokenizer_path, **tokenizer_kwargs,
    ).save_pretrained(args.output)

    # LoRA+ is an optimizer policy and therefore is not represented by PEFT's
    # adapter_config.json.  Keep the portable PEFT adapter standard while
    # recording the continuation-training contract in a sidecar understood by
    # tt-finetune and harmless to ordinary PEFT consumers.
    adapter_features = (
        ["ia3"]
        if args.adapter_type == "ia3"
        else [
            name
            for enabled, name in (
                (args.use_rslora, "rslora"),
                (args.use_dora, "dora"),
                (args.lora_plus_lr_ratio is not None, "lora_plus"),
            )
            if enabled
        ]
    )
    (args.output / "tt_finetune_training.json").write_text(
        json.dumps(
            {
                "format": "tt-finetune-training-metadata-v1",
                "base_model_name_or_path": exported_base_model,
                "base_model_revision": args.model_revision,
                **({"base_model_dtype":args.dtype}if args.dtype!="bfloat16"else{}),
                "adapter_method": "+".join(adapter_features) or "lora",
                "adapter_features": adapter_features,
                "lora_plus_lr_ratio": args.lora_plus_lr_ratio,
                "layers_to_transform": args.layers_to_transform or None,
                "layers_pattern": args.layers_pattern,
                "ia3_feedforward_modules": (
                    args.feedforward_modules
                    if args.adapter_type == "ia3" else None
                ),
                **({'trained_projection_biases':completed_bias_names}if completed_bias_names else {}),
                **({"tokenizer_loading": tokenizer_selection}
                   if tokenizer_selection else {}),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if tt_sparse_moe_state:
        save_file(
            tt_sparse_moe_state,
            args.output / "tt_sparse_moe_adapter.safetensors",
        )
        extension = {
            "format": "tt-finetune-sparse-moe-v1",
            "base_model_name_or_path": exported_base_model,
            "rank": args.rank,
            "alpha": args.alpha,
            "tensor_count": len(tt_sparse_moe_state),
            "parameter_count": sum(
                tensor.numel() for tensor in tt_sparse_moe_state.values()
            ),
            "standard_peft_adapter": "adapter_model.safetensors",
            "extension_weights": "tt_sparse_moe_adapter.safetensors",
            "semantics": (
                "canonical selected-only routed/shared expert LoRA; "
                "fused or separate gate/up/down storage"
            ),
            "tensor_roles": sorted(
                {
                    part
                    for name in tt_sparse_moe_state
                    for part in name.split(".")
                    if part in _TT_GENERIC_SPARSE_NAMESPACES
                    or part in _TT_SPARSE_MOE_SUFFIXES
                }
            ),
        }
        (args.output / "tt_sparse_moe_config.json").write_text(
            json.dumps(extension, indent=2) + "\n",
            encoding="utf-8",
        )

    tensor_count = len(adapter_state)
    parameter_count = sum(tensor.numel() for tensor in adapter_state.values())
    print(f"Exported {tensor_count} tensors / {parameter_count:,} parameters")
    print(f"PEFT adapter: {args.output}")
    if tt_sparse_moe_state:
        print(
            "TT sparse-MoE extension: "
            f"{len(tt_sparse_moe_state)} tensors / "
            f"{sum(t.numel() for t in tt_sparse_moe_state.values()):,} "
            "parameters"
        )


if __name__ == "__main__":
    main()
