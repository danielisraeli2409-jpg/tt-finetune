"""Metadata construction with real constructor constants, never fake weights.

The established all-meta path is tried first. Some unchanged constructors
explicitly materialize a constant on CPU; only that meta-copy failure permits
a parameter-only meta retry. Parameters are intercepted at registration BEFORE
their initialization, while the actual constant-producing CPU code is retained.
This is host preflight compatibility, not native/semantic/capacity admission.
"""
from threading import RLock, get_ident
from weakref import ref

import torch
from torch import nn
from torch.nn.modules.module import register_module_parameter_registration_hook

_LOCK = RLock()


def load_preflight_causal_model(loader, *args, maximum_cpu_constant_bytes=256 * 1024**2, **kwargs):
    if type(maximum_cpu_constant_bytes) is not int or maximum_cpu_constant_bytes <= 0:
        raise ValueError('Metadata constructor CPU constant budget must be positive')
    from .hf_import_compatibility import load_causal_model_with_import_guards
    report = dict(policy='all-meta-first-actual-cpu-constants-parameter-meta-retry-v1',
        retried_for_meta_materialization=False, checkpoint_weights_loaded=False,
        parameter_device='meta', constructor_default_dtype=str(torch.get_default_dtype()),
        cpu_constant_accounting='retained registered/direct tensor attributes; NOT measured peak RSS')
    with _LOCK, torch.random.fork_rng(devices=[]):
        initial_rng = torch.random.get_rng_state()
        try:
            with torch.device('meta'):
                model = load_causal_model_with_import_guards(loader, *args, **kwargs)
        except NotImplementedError as error:
            if 'Cannot copy out of meta tensor' not in str(error):
                raise
            report.update(retried_for_meta_materialization=True, original_error=str(error))
            torch.random.set_rng_state(initial_rng)
            owner_thread = get_ident()
            replacements = {}

            def parameter_to_meta(module, name, parameter):
                if get_ident() != owner_thread or parameter is None or parameter.device.type == 'meta':
                    return None
                if parameter.device.type != 'cpu' or type(parameter) is not nn.Parameter:
                    raise ValueError('Metadata retry requires ordinary CPU constructor parameters')
                previous = replacements.get(id(parameter))
                if previous is None or previous[0]() is not parameter:
                    replacement = nn.Parameter(parameter.detach().to('meta'), requires_grad=parameter.requires_grad)
                    replacement.__dict__.update(parameter.__dict__)
                    # Do not retain discarded CPU constructor storage, and do
                    # not confuse a reused Python id with a shared parameter.
                    replacements[id(parameter)] = (ref(parameter), replacement)
                return replacements[id(parameter)][1]

            handle = register_module_parameter_registration_hook(parameter_to_meta)
            try:
                with torch.device('cpu'):
                    model = load_causal_model_with_import_guards(loader, *args, **kwargs)
            finally:
                handle.remove()
            constants = {id(value): value for value in model.buffers()}
            for module in model.modules():
                constants.update({id(value): value for value in vars(module).values()
                    if isinstance(value, torch.Tensor) and not isinstance(value, nn.Parameter)})
            if any(value.device.type not in ('cpu', 'meta') for value in constants.values()):
                raise ValueError('Metadata retry may not retain accelerator constants')
            retained_bytes = sum(value.numel()*value.element_size() for value in constants.values()
                if value.device.type == 'cpu')
            report.update(retained_cpu_constant_bytes=retained_bytes,
                maximum_cpu_constant_bytes=maximum_cpu_constant_bytes,
                actual_cpu_constructor_arithmetic=True, manufactured_parameter_values=False)
            if retained_bytes > maximum_cpu_constant_bytes:
                raise RuntimeError('HOST RESOURCE LIMIT: metadata constructor retained CPU constants '
                    f'{retained_bytes} bytes exceed {maximum_cpu_constant_bytes}; not device capacity')
        if not isinstance(model, nn.Module) or any(parameter.device.type != 'meta' for parameter in model.parameters()):
            raise ValueError('Metadata construction must leave EVERY parameter on meta')
    return model, report
