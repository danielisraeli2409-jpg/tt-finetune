"""Observed forwarded softcap -> explicit native eager selection (experimental).

An attribute/config is not mathematical proof. Only an actual registered SDPA
caller forwarding a positive softcap, yet exposing plain SDPA boundaries, can
request this selection. Its isolated eager alternative must execute the actual
typed BF16 prefix first. No checkpoint names, fallback, explicit-user override,
historical equivalence or model/native numerical acceptance.
"""
import ast
from copy import deepcopy
import hashlib
import inspect
import math
import sys
import textwrap

import torch

from .dense_attention_semantics import observe_attention_execution_contract
from .dense_input_edges import _isolated_modules
from .dense_softcap_attention import observe_softcap_attention_execution_contract


def _forwarded_softcap_probe(attention,geometry):
    function=inspect.unwrap(getattr(attention.forward,'__func__',attention.forward))
    # Screening only. A keyword in actual source is never native admission.
    try:
        tree=ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError,TypeError,SyntaxError):
        return None
    if not any(isinstance(node,ast.keyword) and node.arg=='softcap' for node in ast.walk(tree)):
        return None
    config=getattr(attention,'config',None)
    selected=getattr(config,'_attn_implementation',None)
    if selected=='eager':
        return None  # Actual eager admission independently owns its consumer.
    registry=getattr(function,'__globals__',{}).get('ALL_ATTENTION_FUNCTIONS')
    if selected!='sdpa' or registry is None:
        raise ValueError('softcap backend selection does not own an opaque/non-SDPA selected interface')
    interface=inspect.unwrap(registry[selected])
    code=getattr(interface,'__code__',None)
    if code is None or sys.getprofile() is not None:
        raise ValueError('softcap selection requires observable caller and an unoccupied profiler')
    calls=[]
    def profile(frame,event,result):
        if event=='call' and frame.f_code is code:
            kwargs=frame.f_locals.get('kwargs',{})
            if not isinstance(kwargs,dict):
                raise ValueError('selected attention interface has opaque forwarded kwargs')
            calls.append((frame.f_locals.get('softcap',kwargs.get('softcap')),
                frame.f_locals.get('sliding_window',kwargs.get('sliding_window'))))
    try:
        sys.setprofile(profile)
        contract=observe_attention_execution_contract(attention,**geometry)
    finally:
        sys.setprofile(None)
    if len(calls)!=1:
        raise ValueError('softcap selection needs exactly one actual selected interface caller')
    softcap,window=calls[0]
    if softcap is None:
        return None
    if (type(softcap) not in (int,float) or not math.isfinite(softcap) or softcap<=0
            or window is not None and (type(window) is not int or window<=0)):
        raise ValueError('actual forwarded softcap/window is not a represented positive literal')
    contract.requires_streamed_sdpa()
    candidate=_isolated_modules(attention)
    candidate.config=deepcopy(config)
    candidate.config._attn_implementation='eager'
    mask=torch.zeros(1,1,2,2,dtype=torch.bfloat16)
    mask[0,0,0,1]=torch.finfo(torch.bfloat16).min
    eager=observe_softcap_attention_execution_contract(candidate,probe_attention_mask=mask,**geometry)
    if eager.score_steps[-3:]!=(('div',softcap,torch.bfloat16),('tanh',None,torch.bfloat16),('mul',softcap,torch.bfloat16)):
        raise ValueError('actual eager prefix differs from its observed forwarded softcap')
    return dict(original_backend=selected,selected_backend='eager',softcap=softcap,sliding_window=window,
        original_interface_sha256=hashlib.sha256(inspect.getsource(interface).encode()).hexdigest(),
        actual_forward_sha256=hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
        original_consumer=contract.provenance(),selected_consumer=eager.provenance())


def observe_native_softcap_backend_policy(model,*,explicit_backend=None):
    """Read-only all-layer selection candidate; no original state mutation."""
    from tt_finetune.architecture import describe_model
    descriptor,mapping=describe_model(model,dtype='bfloat16')
    if descriptor.moe is not None or not mapping.layers:
        return None
    decisions=[]
    for layer in mapping.layers:
        attention=model.get_submodule(layer.attention_path)
        geometry=dict(projection_attributes={p.role:p.path.removeprefix(layer.attention_path+'.')
            for p in layer.projections if p.role in ('q','k','v','qkv','kv','qk')},
            query_heads=descriptor.attention_heads,kv_heads=descriptor.kv_heads,
            head_dimension=descriptor.head_dimension,hidden_dimension=descriptor.hidden_size,
            rotary_dimension=descriptor.rope.rotary_dimension)
        decision=_forwarded_softcap_probe(attention,geometry)
        if decision is not None:
            decisions.append(dict(layer_index=layer.index,attention_path=layer.attention_path,**decision))
    if not decisions:
        return None
    if explicit_backend:
        raise ValueError('explicit attention backend cannot silently drop the actual forwarded softcap; select eager explicitly')
    if len(decisions)!=len(mapping.layers):
        raise ValueError('mixed softcap/nonsoftcap backend selection requires per-layer ownership, not a global override')
    return dict(policy='actual_forwarded_softcap_requires_observed_eager_v1',original_backend='sdpa',
        selected_backend='eager',reason='actual registered SDPA boundary does not execute its forwarded softcap',
        layers=decisions,explicit_user_backend_overridden=False,native_numerical_accepted=False,
        model_admitted=False,source_selection_changes_historical_backend=True)


def select_native_softcap_backend(model,*,explicit_backend=None):
    """Deliberate loader mutation ONLY after the complete read-only proof."""
    decision=observe_native_softcap_backend_policy(model,explicit_backend=explicit_backend)
    if decision is None:
        return None
    if not callable(getattr(model,'set_attn_implementation',None)):
        raise ValueError('actual model has no owned attention-backend selection API')
    model.set_attn_implementation('eager')
    for item in decision['layers']:
        if model.get_submodule(item['attention_path']).config._attn_implementation!='eager':
            raise ValueError('actual model did not apply its proved attention-backend selection')
    model._tt_native_attention_backend_policy=decision
    return decision
