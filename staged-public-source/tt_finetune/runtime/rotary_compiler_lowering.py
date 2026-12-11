"""Avoid the SDK's corrupt FP32 single-tile split-half rotary fusion.

Install only at the TT compilation boundary. Match the actual helper's literal
slice/negate/concatenate graph, never a model name. The alternative permutation
preserves the original two products and addition in their original caller.
BF16 and other widths retain the literal helper. Selection is not model accuracy
qualification; runtime/program and evolving-state evidence remain separate.
"""
from functools import wraps
import hashlib
import inspect
import operator
from pathlib import Path

import torch


CONTRACT = 'tt_fp32_single_tile_split_half_fusion_lowering_v1'
_MARKER = '_tt_finetune_rotary_compiler_lowering'


def _literal_split_half(value):
    first = value[..., :value.shape[-1] // 2]
    second = value[..., value.shape[-1] // 2:]
    return torch.cat((-second, first), dim=-1)


def _helper_graph(function):
    """Require a literal permutation graph, not only agreement on sample values."""
    graph = torch.fx.symbolic_trace(function).graph
    inputs = [node for node in graph.nodes if node.op == 'placeholder']
    outputs = [node for node in graph.nodes if node.op == 'output']
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError('split helper must have one input and one output')
    allowed = (getattr, operator.getitem, operator.floordiv, operator.neg, torch.cat)
    visited = set()

    def encode(value):
        if isinstance(value, torch.fx.Node):
            visited.add(value)
            if value is inputs[0]:
                return ('input',)
            if value.op != 'call_function' or value.target not in allowed:
                raise ValueError('split helper contains an unrepresented operation')
            return (value.target, encode(value.args), encode(dict(value.kwargs)))
        if isinstance(value, (tuple, list)):
            return tuple(encode(x) for x in value)
        if isinstance(value, dict):
            return tuple((k, encode(v)) for k, v in sorted(value.items()))
        if isinstance(value, slice):
            return ('slice', encode(value.start), encode(value.stop), encode(value.step))
        if value is Ellipsis:
            return ('ellipsis',)
        if value is None or type(value) in (int, str):
            return value
        raise ValueError('split helper contains unrepresented captured state')

    result = encode(outputs[0].args)
    if visited != set(graph.nodes) - {outputs[0]}:
        raise ValueError('split helper contains unused or side-effectful graph nodes')
    return result


def _matches_split_half(function):
    try:
        return _helper_graph(function) == _helper_graph(_literal_split_half)
    except (TypeError, ValueError, RuntimeError, AttributeError, AssertionError, torch.fx.proxy.TraceError):
        return False


def _lowered_split_half(value):
    swapped = torch.cat((value[..., 16:], value[..., :16]), dim=-1)
    return torch.where(torch.arange(32, device=value.device) < 16, -swapped, swapped)


def _wrap(original, provenance):
    @wraps(original)
    def lowered(value):
        if value.dtype != torch.float32 or value.ndim < 1 or value.shape[-1] != 32:
            return original(value)
        return _lowered_split_half(value)

    setattr(lowered, _MARKER, dict(provenance))
    return lowered


def install_tt_rotary_compiler_lowering(model):
    """Bind proven helper semantics before TT tracing, with explicit provenance.

    Namespace aliases receive one idempotent wrapper. No counters, input reads,
    RNG, device allocation, option changes or tensor hooks are added to tracing.
    Other numerical families/geometry do not inherit an accuracy grant.
    """
    rows, seen = [], set()
    for module in model.modules():
        function = inspect.unwrap(getattr(module.forward, '__func__', module.forward))
        namespace = getattr(function, '__globals__', {})
        helper = namespace.get('rotate_half')
        if not callable(helper) or id(namespace) in seen:
            continue
        seen.add(id(namespace))
        installed = getattr(helper, _MARKER, None)
        if installed is not None:
            if installed.get('contract') != CONTRACT:
                raise RuntimeError('another split-half compiler lowering is already installed')
            rows.append(dict(installed, already_installed=True))
            continue
        if not _matches_split_half(helper):
            continue
        path = inspect.getsourcefile(helper)
        if not path or not Path(path).is_file():
            continue
        row = dict(contract=CONTRACT, original_module=helper.__module__, original_qualname=helper.__qualname__,
            original_source=str(Path(path).resolve()), original_source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            actual_literal_graph_proved=True,
            guard='actual float32 operand with last dimension32; all other calls delegate original',
            caller_multiply_add_order_and_dtype_unchanged=True)
        namespace['rotate_half'] = _wrap(helper, row)
        rows.append(dict(row, already_installed=False))
    return dict(contract=CONTRACT, helpers=rows, matched_helper_count=len(rows),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        selection_NOT_model_numerical_acceptance=True, actual_invocation_count_NOT_measured=True,
        original_compiler_options_and_runtime_unchanged=True)
