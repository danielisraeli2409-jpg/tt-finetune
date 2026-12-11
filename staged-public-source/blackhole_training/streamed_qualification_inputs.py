"""Host-only inputs/observations for qualification, never execution mathematics."""
import hashlib
import json
import math
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

from blackhole_training.compare_tensor_bits import compare


def perturb_parameter_pages(packed, offset):
    """Change actual adapter elements while preserving zero physical padding."""
    if not math.isfinite(offset):
        raise ValueError("fixture offset must be finite")
    source = packed.trainable_pages
    if source.device.type != "cpu":
        raise ValueError("qualification fixtures must be prepared on the host")
    logical = packed.logical_state()
    output = torch.zeros_like(source)
    for region in packed.regions:
        if region.parameter_name is None:
            continue
        rows,columns = region.physical_shape
        lr,lc = region.logical_shape
        matrix = source.new_zeros((rows,columns))
        matrix[:lr,:lc] = (logical[region.parameter_name].float()+offset).to(source.dtype)
        pages = matrix.reshape(rows//32,32,columns//32,32).permute(0,2,1,3).reshape(-1,32)
        output[region.page_offset*32:(region.page_offset+region.page_count)*32] = pages
    return output


def compare_forward_boundaries(candidate, expected, *, logical_rank, physical_rank):
    """Compare logical rank outputs and independently require zero tail lanes."""
    result = {}
    for name,value in expected.items():
        actual = candidate[name]
        if name.endswith("_h"):
            if (tuple(actual.shape) != (value.shape[0],physical_rank)
                or tuple(value.shape) != (value.shape[0],logical_rank)):
                raise ValueError("rank boundary differs from its physical/logical ABI")
            result[name] = compare(actual[:,:logical_rank],value)
            tail = actual[:,logical_rank:]
            result[name+".padding"] = compare(tail,torch.zeros_like(tail))
        else:
            result[name] = compare(actual,value)
    return result


def load_initial_adapter(base, directory, *, model_id, rank, alpha, use_rslora):
    """Mirror public PEFT reload, but reject a changed or inexact oracle input.

    Only local standard BF16 LoRA values are inputs to this diagnostic. The
    public exporter may store them widened to FP32; that is allowed only if
    BF16->original-dtype roundtrip is byte-exact, including signed zero.
    Optimizer state is deliberately NOT restored: PEFT reload starts step1
    with fresh moments, unlike checkpoint resume.
    """
    directory = Path(directory).resolve(strict=True)
    paths = {name: directory / name for name in (
        "adapter_config.json", "adapter_model.safetensors")}
    payloads = {name: path.read_bytes() for name, path in paths.items()}
    config = json.loads(payloads["adapter_config.json"])
    expected = dict(base_model_name_or_path=model_id, peft_type="LORA", task_type="CAUSAL_LM",
                    r=rank, lora_alpha=alpha, use_rslora=use_rslora,
                    lora_dropout=0, bias="none")
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"initial adapter contract differs: {field}")
    # These are not the ordinary/rsLoRA reference contract being qualified.
    for field in ("rank_pattern", "alpha_pattern", "use_dora", "use_qalora", "use_bdlora",
                  "lora_bias", "fan_in_fan_out", "modules_to_save", "target_parameters",
                  "trainable_token_indices", "layer_replication", "alora_invocation_tokens",
                  "arrow_config", "megatron_config"):
        if config.get(field):
            raise ValueError(f"initial adapter variant is not qualified: {field}")
    saved = load_file(str(paths["adapter_model.safetensors"]), device="cpu")
    if not saved or any(value.dtype not in (torch.bfloat16,torch.float32) or not bool(value.isfinite().all())
                        for value in saved.values()):
        raise ValueError("initial adapter must contain finite BF16 or widened FP32 tensors")
    canonical = {name:value.to(torch.bfloat16) for name,value in saved.items()}
    if not all(compare(canonical[name].to(value.dtype),value)["exact"] for name,value in saved.items()):
        raise ValueError("initial adapter storage cannot roundtrip through BF16 byte-exactly")
    # Same loader, adapter name, trainability and final dtype as the public worker.
    model = PeftModel.from_pretrained(base, str(directory), adapter_name="default",
                                      is_trainable=True).to(torch.bfloat16)
    loaded = get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
    if set(saved) != set(loaded):
        raise ValueError("initial adapter serialized tensor topology differs")
    comparisons = {name: compare(value.detach().cpu(), canonical[name]) for name, value in loaded.items()}
    if not all(row["exact"] and row["finite"] for row in comparisons.values()):
        raise ValueError("initial adapter did not reload byte-exactly")
    trainables = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if (len(trainables) != len(saved)
        or any(".lora_A.default.weight" not in name and ".lora_B.default.weight" not in name
               for name in trainables)):
        raise ValueError("initial adapter trainable topology is not ordinary LoRA")
    # Detect any input rewrite during load rather than sealing a stale identity.
    if any(path.read_bytes() != payloads[name] for name, path in paths.items()):
        raise ValueError("initial adapter files changed during load")
    return model, dict(
        path=str(directory),
        files_sha256={name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()},
        loaded_byte_exact=True, tensors=len(saved),
        serialized_dtypes=sorted({str(value.dtype) for value in saved.values()}),
        bf16_storage_roundtrip_byte_exact=True,
        optimizer_initialization="fresh_zero_moments_step1_not_checkpoint_resume")


def gradient_activity(gradients):
    """Observe already-captured CPU values; no device capture or norm oracle.

    Signed zero is inactive here, but remains distinct in the strict byte gate.
    This diagnostic cannot substitute for loss/state/reference comparisons.
    """
    if any(value.device.type != "cpu" for value in gradients.values()):
        raise ValueError("gradient activity requires already captured CPU tensors")
    counts = [int(torch.count_nonzero(value)) for value in gradients.values()]
    return dict(tensors=len(counts), nonzero_tensors=sum(count > 0 for count in counts),
                elements=sum(value.numel() for value in gradients.values()),
                nonzero_elements=sum(counts))
