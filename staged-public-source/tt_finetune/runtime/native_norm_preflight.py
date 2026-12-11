"""Observe typed Source norm callsites without loading model weights or TT.

Only a metadata model is accepted. The original loader's shared module cast
policy supplies the parameter types; actual meta forward pre-hooks supply
caller types and shapes. Constructor FP32 and requested global dtype are never
used as substitutes for observed activation metadata. The same structural
source-module route and LayerNorm owner selector are used by execution.

Ordinary HF dropout is not Source ordinal-product evidence. Known original
nn.Dropout module sites now execute the SAME ExplicitMaskDropout callable on
abstract FP32 coefficient ports. Functional-only or custom protocols still
require their actual Source consumer contract; no caller dtype is guessed.
"""
from __future__ import annotations

from collections import defaultdict
import inspect
import weakref
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

CONTRACT = 'ACTUAL_SOURCE_TYPED_META_NORM_OWNERS_V1'
OWNER = 'actual_source_TT_trainable_LayerNorm_same_generation_remat_v1'


class _NoModuleSourceRoute(BaseException):
    pass


class _UnresolvedModuleSourceNorm(BaseException):
    pass


def _actual_norms(model):
    from .dense_source_modules import active_source_module, source_layer_norm
    found, unresolved, seen = [], [], set()

    def visit(module, path):
        try:
            selected = active_source_module(module)
        except ValueError as error:
            unresolved.append(dict(callsite=path, reason=str(error)))
            return
        source = selected.module
        if id(source) in seen:
            unresolved.append(dict(callsite=path, reason='SHARED_CALLABLE_NEEDS_ITS_ACTUAL_SOURCE_CALLSITE_ROSTER'))
            return
        seen.add(id(source))
        if isinstance(source, nn.LayerNorm):
            try:
                if source_layer_norm(module) is None:
                    raise ValueError('Only the actual high-level nn.LayerNorm callable is represented')
            except ValueError as error:
                unresolved.append(dict(callsite=path, reason=str(error)))
                return
            found.append((path, module, source))
        prefix = (path+'.modules_to_save.'+selected.active_adapter
                  if selected.wrapper is not None else path)
        for name, child in source.named_children():
            visit(child, prefix+'.'+name if prefix else name)

    visit(model, '')
    return found, unresolved


def _loader_overrides(model, config):
    """The actual source .to(dtype), with its existing local adapter exceptions.

    This is transient meta tensor metadata. It neither casts the original
    Parameters nor implements optimizer precision/initialization arithmetic.
    """
    from blacksmith.models.torch.huggingface.hf_models import _source_module_training_dtype
    from .dense_ia3_module_geometry import known_ia3_scale_ids
    dtype = _source_module_training_dtype(config)
    ia3 = (set().union(*(known_ia3_scale_ids(module) for module in model.modules()))
           if getattr(config, 'adapter_type', 'lora') == 'ia3' else set())
    from blacksmith.models.torch.huggingface.hf_models import _source_capture_lora_input_dropout_candidate
    preserve_lora = _source_capture_lora_input_dropout_candidate(config)
    lora = set()
    if preserve_lora:
        for module in model.modules():
            for role in ('lora_A', 'lora_B'):
                container = getattr(module, role, None)
                if isinstance(container, nn.Module):
                    lora.update(id(value) for value in container.parameters() if value.requires_grad)
    from .training_dropout import ExplicitMaskDropout
    coefficient_buffers={id(module.mask)for module in model.modules()if type(module)is ExplicitMaskDropout}
    result, unique, rows = {}, {}, []
    for kind, iterator in (('parameter', model.named_parameters(remove_duplicate=False)),
                           ('buffer', model.named_buffers(remove_duplicate=False))):
        for name, value in iterator:
            target = value.dtype
            if value.is_floating_point() or value.is_complex():
                target = (torch.float32 if id(value) in ia3 or id(value)in coefficient_buffers else value.dtype
                          if id(value) in lora else dtype)
            key = (id(value), target)
            if key not in unique:
                # Parameters are required meta by the caller. Existing small
                # CPU constructor constants are moved to meta, never read.
                unique[key] = value.to(device='meta', dtype=target)
            result[name] = unique[key]
            if kind == 'parameter':
                rows.append(dict(name=name, constructor_dtype=str(value.dtype),
                                 source_dtype=str(target), trainable=bool(value.requires_grad)))
    return result, rows


def observe_typed_source_norm_owners(model, config, *, canonical_mapping):
    """Return actual deterministic typed metadata or precise missing evidence.

    ``canonical_mapping`` is the preflight's existing original-base mapping.
    PEFT nesting is resolved by module identity, never checkpoint name/suffix.
    Existing default execution and repair qualification are unchanged.
    """
    if any(value.device.type != 'meta' for value in model.parameters()):
        raise ValueError('Typed norm preflight accepts only an existing all-meta parameter model')
    if (type(config.batch_size) is not int or config.batch_size < 1
            or type(config.max_length) is not int or config.max_length < 1):
        raise ValueError('Typed norm preflight needs actual positive B/S geometry')
    from .dense_input_edges import _isolated_modules
    from .dense_trainable_bridge import requires_dense_module_state
    from .dense_trainable_layer_norm import _source_uses_private_bf16_statistics
    from .physical_geometry import SequenceGeometry
    view = _isolated_modules(model)
    # This is the same physical sequence geometry used by Source preparation;
    # it does not alter the public actual sequence or bypass context admission.
    sequence = SequenceGeometry.from_training_config(config).physical_sequence_length
    overrides, precision = _loader_overrides(view, config)
    norms, unresolved = _actual_norms(view)
    result = dict(contract=CONTRACT, owners=[], unresolved=unresolved,
                  physical_batch_size=config.batch_size, actual_sequence_length=config.max_length,
                  physical_sequence_length=sequence, checkpoint_weights_loaded=False,
                  source_model_mutated=False, accelerator_initialized=False,
                  numerical_or_physical_acceptance=False,
                  parameter_precision_authority='SHARED_ORIGINAL_HF_MODULE_TO_DTYPE_POLICY_V1',
                  parameter_precision=precision)
    if not norms and not unresolved:
        result['status'] = 'NO_ACTUAL_HIGHLEVEL_LAYERNORM_CALLSITES'
        return result
    base = view.get_base_model() if hasattr(view, 'get_base_model') else view
    outer = {id(module): name for name, module in view.named_modules()}
    try:
        first = outer[id(base.get_submodule(canonical_mapping.layers[0].path))]
        final = (None if canonical_mapping.final_norm_path is None else
                 outer[id(base.get_submodule(canonical_mapping.final_norm_path))])
        canonical_norms = set()
        from .dense_source_modules import mapping_norm_paths
        for path in mapping_norm_paths(canonical_mapping):
            canonical_norms.add(outer[id(base.get_submodule(path))])
    except (KeyError, AttributeError, IndexError) as error:
        result['unresolved'].append(dict(callsite='', reason='ACTUAL_CANONICAL_SOURCE_PATH_IDENTITY_MISSING',
                                         detail=str(error)))
        result['status'] = 'MISSING_ACTUAL_TYPED_SOURCE_OBSERVATION'
        return result
    calls, handles = defaultdict(list), []
    state = dict(module_route=None, decoder_started=False, decoder_dtype=None,
                 promoted_source_needed=False, original_HOST_scalar_random_calls=0,
                 source_dropout_stack=[], source_coefficient_observations=[])
    # Identity-checked weak references prevent id reuse from transferring an
    # unrelated dropout's dtype authority to a later independent activation.
    coefficient_origins = {}

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from tensors(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)

    def origins(value):
        result = set()
        for tensor in tensors(value):
            entry = coefficient_origins.get(id(tensor))
            if entry is not None and entry[0]() is tensor:
                result.update(entry[1])
        return frozenset(result)

    def bind_origins(value, ancestry):
        for tensor in tensors(value):
            coefficient_origins[id(tensor)] = (weakref.ref(tensor), frozenset(ancestry))

    # Only value-dependent source operators propagate coefficient ancestry.
    # Shape/dtype creators, module/functional_call wrappers, and unknown custom
    # operations are deliberately absent; their outputs need actual source
    # expression observations rather than a prior-dropout presence heuristic.
    coefficient_value_operations = frozenset((
        'add', '__add__', '__radd__', 'sub', '__sub__', '__rsub__',
        'mul', '__mul__', '__rmul__', 'div', '__truediv__', '__rtruediv__',
        'matmul', '__matmul__', 'mm', 'bmm', 'addmm', 'linear',
        'reshape', 'view', 'flatten', 'unflatten', 'transpose', 'permute',
        'contiguous', 'clone', 'detach', 'to', 'type_as', 'float', 'bfloat16',
        'squeeze', 'unsqueeze', 'expand', 'expand_as', 'repeat', 'split',
        'chunk', 'unbind', '__getitem__', 'cat', 'stack',
        'layer_norm', 'rms_norm', 'softmax', 'gelu', 'relu', 'silu', 'tanh',
        'pow', '__pow__', 'sqrt', 'rsqrt', 'mean', 'sum',
        'scaled_dot_product_attention', 'masked_fill', 'where'))

    def root(_module, _args, _kwargs):
        state['module_route'] = requires_dense_module_state(view)
        if not state['module_route']:
            raise _NoModuleSourceRoute()
        if unresolved:
            raise _UnresolvedModuleSourceNorm()

    def enter_decoder(_module, _args, _kwargs):
        value = _args[0] if _args else _kwargs.get('hidden_states')
        if not isinstance(value, torch.Tensor) or value.device.type != 'meta':
            raise ValueError('Actual Source decoder prefix did not produce a meta tensor')
        state['decoder_dtype'] = value.dtype
        state['decoder_started'] = True

    def enter_source_dropout(path):
        def enter(module,args):
            if(type(module)is not nn.Dropout or module.inplace
                    or getattr(module.forward,'__func__',None)is not nn.Dropout.forward):
                raise ValueError('Actual Source ordinal module needs its unchanged non-inplace nn.Dropout callable')
            state['source_dropout_stack'].append((path,module))
        return enter

    def leave_source_dropout(module,args,result):
        if not state['source_dropout_stack']or state['source_dropout_stack'][-1][1]is not module:
            raise ValueError('Source ordinal metadata lost its actual module call stack')
        state['source_dropout_stack'].pop()

    class ObserveFunctionalDropout(TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            if (function is torch.rand and len(args) == 1
                    and isinstance(args[0], (tuple, list)) and len(args[0]) == 0
                    and 'device' not in kwargs):
                # The unchanged source sometimes draws an ordinary HOST
                # scalar for control flow even when the probability is zero.
                # Preserve that actual bounded creator under fork_rng rather
                # than invent a meta scalar value or bypass its branch. No
                # parameter/activation, mask or DEVICE RNG is materialized.
                state['original_HOST_scalar_random_calls'] += 1
                return function(*args, **dict(kwargs, device='cpu'))
            if function is F.dropout:
                probability = kwargs.get('p', args[1] if len(args) > 1 else .5)
                training = kwargs.get('training', args[2] if len(args) > 2 else True)
                if training and probability > 0:
                    if not state['source_dropout_stack']:
                        # Functional-only sites need their actual existing
                        # Source consumer/ordinal roster, not an assumed mask.
                        state['promoted_source_needed'] = True
                    else:
                        path,module=state['source_dropout_stack'][-1]
                        if(probability!=module.p or kwargs.get('inplace',args[3]if len(args)>3 else False)):
                            raise ValueError('Actual dropout caller differs from its Source module contract')
                        from .dense_joint_stochastic import source_ordinal_product_for_metadata
                        value=args[0]if args else kwargs['input']
                        result=source_ordinal_product_for_metadata(value,probability)
                        ancestry = origins(value) | {len(state['source_coefficient_observations'])}
                        state['source_coefficient_observations'].append(dict(path=path,shape=list(value.shape),
                            input_dtype=str(value.dtype),coefficient_dtype='torch.float32',output_dtype=str(result.dtype),
                            source_callable='ExplicitMaskDropout.forward',RNG_words_generated=False))
                        bind_origins(result, ancestry)
                        return result
            result = function(*args, **kwargs)
            if getattr(function, '__name__', None) in coefficient_value_operations:
                bind_origins(result, origins((args, kwargs)))
            return result

    handles.append(view.register_forward_pre_hook(root, with_kwargs=True))
    handles.append(view.get_submodule(first).register_forward_pre_hook(enter_decoder, with_kwargs=True))
    from .training_dropout import ExplicitMaskDropout
    for path,module in view.named_modules():
        if isinstance(module,nn.Dropout)and float(module.p)>0:
            handles.append(module.register_forward_pre_hook(enter_source_dropout(path)))
            handles.append(module.register_forward_hook(leave_source_dropout))
        elif type(module)is ExplicitMaskDropout:
            if getattr(module.forward,'__func__',None)is not ExplicitMaskDropout.forward:
                raise ValueError('Explicit Source coefficient needs its original callable')
            def observe_explicit(_module,args,output,*,path=path):
                value=args[0]
                ancestry = origins(value) | {len(state['source_coefficient_observations'])}
                state['source_coefficient_observations'].append(dict(path=path,shape=list(value.shape),
                    input_dtype=str(value.dtype),coefficient_dtype=str(_module.mask.dtype),output_dtype=str(output.dtype),
                    source_callable='ExplicitMaskDropout.forward',RNG_words_generated=False))
                bind_origins(output, ancestry)
            handles.append(module.register_forward_hook(observe_explicit))
    for path, outer_module, source in norms:
        def record(_module, args, kwargs, *, path=path, source=source):
            value = args[0] if args else kwargs.get('input')
            if not isinstance(value, torch.Tensor) or value.device.type != 'meta':
                raise ValueError('Typed Source norm caller was not an actual meta tensor')
            # Only actual existing module-source slots use this high-level
            # owner. Other frozen decoder norms keep their accepted owners.
            trainable = any(p.requires_grad for p in source.parameters(recurse=False))
            source_slot = (not state['decoder_started'] or path == final or
                           path in canonical_norms and trainable)
            if not source_slot:
                return
            affine = {name: str(p.dtype) for name,p in source.named_parameters(recurse=False)}
            ancestry = origins(value)
            calls[path].append(dict(contract=OWNER, callsite=path,
                input_shape=list(value.shape), input_dtype=str(value.dtype), affine_dtypes=affine,
                forward_owner=('source_literal_norm_private_statistics'
                    if _source_uses_private_bf16_statistics(source, value.dtype)
                    else 'original_highlevel_F.layer_norm'),
                observation=('ACTUAL_SOURCE_ORDINAL_COEFFICIENT_META_FORWARD_PREHOOK'
                    if ancestry else'ACTUAL_DTYPE_CORRECT_META_FORWARD_PREHOOK'),
                source_slot=('input_prefix' if not state['decoder_started'] else
                             'final_prefix' if path == final else 'decoder_trainable_norm'),
                requires_original_source_promoted_caller=state['promoted_source_needed'],
                actual_source_coefficient_observed=bool(ancestry),
                actual_source_coefficient_input_ancestry=[state['source_coefficient_observations'][index]['path']
                    for index in sorted(ancestry)],
                decoder_caller_dtype_mismatch=(state['decoder_started'] and
                                              value.dtype != state['decoder_dtype'])))
        handles.append(outer_module.register_forward_pre_hook(record, with_kwargs=True))
    kwargs = dict(input_ids=torch.zeros((config.batch_size, sequence),device='meta',dtype=torch.int64),
                  attention_mask=None, use_cache=False)
    # Use only an actually accepted explicit position port, avoiding a
    # checkpoint-specific argument and data-dependent position reconstruction.
    if 'position_ids' in inspect.signature(base.forward).parameters:
        kwargs['position_ids'] = torch.arange(sequence,device='meta').reshape(1,-1)
    from .abstract_source_diagnostics import abstract_padding_diagnostics
    diagnostics=[]
    failed = None
    try:
        view.train()
        with abstract_padding_diagnostics(view)as diagnostics,torch.random.fork_rng(devices=[]), torch.no_grad(), torch.device('meta'), ObserveFunctionalDropout():
            torch.func.functional_call(view, overrides, (), kwargs, tie_weights=True, strict=False)
    except _NoModuleSourceRoute:
        # The original adapter-only path keeps its frozen normalization owners.
        # No high-level module owner or compiler repair is selected here.
        if unresolved:
            result['norms_outside_highlevel_source_execution'] = list(unresolved)
            result['unresolved'] = []
        result['status'] = 'NO_HIGHLEVEL_MODULE_SOURCE_EXECUTION_ROUTE'
        return result
    except _UnresolvedModuleSourceNorm:
        result['status'] = 'MISSING_ACTUAL_TYPED_SOURCE_OBSERVATION'
        return result
    except (ValueError, RuntimeError, TypeError, NotImplementedError) as error:
        failed = dict(callsite='', reason='META_FORWARD_REQUIRES_ACTUAL_SOURCE_CALLER_OBSERVATION',
                      error_type=type(error).__name__, detail=str(error))
    finally:
        for handle in reversed(handles):
            handle.remove()
    for path, rows in calls.items():
        mismatch = rows[0].pop('decoder_caller_dtype_mismatch')
        promoted = rows[0].pop('requires_original_source_promoted_caller')
        source_coefficient = rows[0].pop('actual_source_coefficient_observed')
        if len(rows) != 1:
            result['unresolved'].append(dict(callsite=path, reason='REPEATED_SOURCE_NORM_CALLSITE_NEEDS_ACTUAL_OWNER_ROSTER'))
        elif promoted:
            result['unresolved'].append(dict(callsite=path,
                reason='SOURCE_ORDINAL_FP32_PREFIX_OR_MODULE_CALLER_NOT_OBSERVED',
                HF_meta_input_dtype=rows[0]['input_dtype'], HF_meta_input_shape=rows[0]['input_shape']))
        elif mismatch and not source_coefficient:
            result['unresolved'].append(dict(callsite=path,
                reason='SOURCE_DECODER_OR_OUTPUT_TYPED_EXPRESSION_REQUIRED',
                HF_meta_input_dtype=rows[0]['input_dtype'],
                observed_decoder_prefix_dtype=str(state['decoder_dtype'])))
        elif failed is None:
            result['owners'].append(rows[0])
    if failed is not None:
        # A partial forward is not an authoritative complete source-path
        # observation, even if some early pre-hooks happened to execute.
        result['unresolved'].append(failed)
        result['owners'] = []
    result['abstract_logging_only_diagnostics']=diagnostics
    result['actual_source_ordinal_coefficient_observations']=state['source_coefficient_observations']
    result['source_ordinal_metadata_only']=dict(source_callable='ExplicitMaskDropout.forward',
        actual_coefficient_words_or_DEVICE_RNG_generated=False,Source_ordinal_counters_advanced=False,
        physical_attention_or_activation_buffers_allocated=False)
    result['bounded_original_HOST_scalar_control_flow'] = dict(
        random_scalar_calls=state['original_HOST_scalar_random_calls'],
        fork_rng_restored=True, source_DEVICE_RNG_acceptance=False)
    result['status'] = ('MISSING_ACTUAL_TYPED_SOURCE_OBSERVATION' if result['unresolved']
                        else 'ACTUAL_TYPED_META_NORM_OWNERS_OBSERVED')
    return result
