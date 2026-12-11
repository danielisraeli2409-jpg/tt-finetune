"""Bound host checkpoint storage without changing constructor arithmetic.

Passing dtype=BF16 to HF also changes torch's default dtype while constructing
the model. That changes some unsaved position tables. Instead, retain the
historical FP32/meta construction and narrow only CPU checkpoint parameters
replacing an existing meta parameter. A single FP32 parameter can be transient;
the entire FP32 base need not coexist with its final BF16 representation.

This is a host storage policy, not native admission or a device capacity claim.
"""
from contextlib import contextmanager
from threading import get_ident

import torch
from torch.nn.modules.module import register_module_parameter_registration_hook


def bounded_bf16_loading_allowed(config, device):
    """Only the existing plain frozen-base native LoRA contract is narrowed."""
    return (
        # Native workers request an XLA execution device but load/retain the
        # PEFT source on CPU until the resident pack is built. Only CUDA sets
        # HF's device_map in the public getter; XLA is not a direct HF load.
        device.type in {'cpu', 'xla'}
        and config.use_tt
        and config.lora_backend == 'native_experimental'
        and config.training_model_type in {'lora', 'peft'}
        and config.adapter_type == 'lora'
        and config.torch_dtype() == torch.bfloat16
        and torch.get_default_dtype() == torch.float32
        and config.lora_init_weights is True
        and not config.lora_use_dora
        and not config.lora_modules_to_save
        and not getattr(config, 'unfreeze_embeddings', False)
        and config.lora_bias == 'none'
        # Reloaded PEFT metadata may select a weight-dependent initializer or
        # DoRA independently of the supplied training configuration.
        and not getattr(config, 'initial_adapter_path', None)
    )


@contextmanager
def bounded_bf16_checkpoint_parameters():
    """Narrow HF's assign-style meta -> CPU checkpoint parameter handoff.

The public PyTorch registration hook is scoped and thread-filtered. Fresh
constructor parameters, buffers, other threads, meta allocations and adapter
initialization are untouched. Missing checkpoint parameters keep HF's ordinary
FP32 initialization; they are not manufactured as BF16 random weights.
"""
    owner_thread = get_ident()
    report = dict(policy='fp32-construction-bf16-checkpoint-parameters-v1',
        constructor_default_dtype=str(torch.get_default_dtype()),
        checkpoint_storage_dtype=str(torch.bfloat16),
        materialized_parameter_count=0, materialized_parameter_elements=0,
        fp32_storage_bytes_avoided=0, largest_transient_fp32_parameter_bytes=0,
        accounting_scope='sum of narrowed assignments; not measured RSS or device memory',
        buffers_and_constructor_tensor_attributes_unchanged=True,
        numerical_or_device_capacity_acceptance=False)

    def narrow(module, name, parameter):
        if get_ident() != owner_thread or parameter is None:
            return None
        previous = module._parameters.get(name)
        if (previous is None or previous.device.type != 'meta'
                or previous.dtype != torch.float32
                # HF marks checkpoint-backed meta values initialized BEFORE
                # loading their bytes. Missing random values are allocated
                # before that marker phase; leave those FP32 for their actual
                # initialization. An unknown loader without the marker simply
                # retains historical storage (zero narrowing reported).
                or getattr(previous, '_is_hf_initialized', False) is not True
                or parameter.device.type != 'cpu'
                # A BF16 parameter already materialized elsewhere can be
                # assigned here by tie_weights(). Preserve its object identity.
                or parameter.dtype != torch.float32
                or type(parameter) is not torch.nn.Parameter):
            return None
        narrowed = torch.nn.Parameter(parameter.detach().to(torch.bfloat16),
            requires_grad=parameter.requires_grad)
        narrowed.__dict__.update(parameter.__dict__)
        count = parameter.numel()
        report['materialized_parameter_count'] += 1
        report['materialized_parameter_elements'] += count
        report['fp32_storage_bytes_avoided'] += count * 2
        report['largest_transient_fp32_parameter_bytes'] = max(
            report['largest_transient_fp32_parameter_bytes'], count * 4)
        return narrowed

    handle = register_module_parameter_registration_hook(narrow)
    try:
        yield report
    finally:
        handle.remove()
