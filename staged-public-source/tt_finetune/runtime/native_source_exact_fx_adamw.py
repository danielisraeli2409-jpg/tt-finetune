"""Preserve original typed moment updates and compile surrounding FX regions.

No optimizer equation is copied or rewritten: phases are exact contiguous
statements of the unchanged source function. The literal XLA lerp boundary
prevents torch.export's FP32 opmath promotion changing original BF16 words.
"""
import ast
from copy import deepcopy
from functools import lru_cache
import hashlib
import inspect
import textwrap


@lru_cache(maxsize=1)
def source_adamw_phases():
    from .scheduled_adamw_math import scheduled_adamw_parameter_step as original
    text=textwrap.dedent(inspect.getsource(original));tree=ast.parse(text).body[0]
    expected=ast.parse('exp_avg.lerp_(gradient, 1 - beta1)').body[0]
    dump=lambda value:ast.dump(value,include_attributes=False)
    positions=[i for i,node in enumerate(tree.body)if dump(node)==dump(expected)]
    if positions!=[2]:raise ValueError('Original AdamW literal lerp/statement ordering changed')
    # Every statement belongs to exactly one adjacent phase, in original order.
    second=ast.parse('exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)').body[0]
    if dump(tree.body[3])!=dump(second):raise ValueError('Original second moment source changed')
    segments=(tree.body[:2],tree.body[2:4],tree.body[4:])
    if not segments[0]or not segments[2]or [dump(x)for part in segments for x in part]!=[dump(x)for x in tree.body]:
        raise ValueError('Original AdamW split omitted, duplicated or reordered work')
    namespace={};functions=[]
    for role,body in zip(('prefix','literal_moments','suffix'),segments,strict=True):
        fn=deepcopy(tree);fn.name='_source_exact_adamw_'+role;fn.body=deepcopy(body)
        module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
        exec(compile(module,inspect.getsourcefile(original)+':'+role,'exec'),dict(original.__globals__),namespace)
        functions.append(namespace[fn.name])
    proof=dict(schema='UNCHANGED_SOURCE_ADAMW_CONTIGUOUS_STATEMENT_SPLIT_V1',
        original_function_AST_sha256=hashlib.sha256(dump(tree).encode()).hexdigest(),
        phase_statement_AST_sha256=[hashlib.sha256(dump(ast.Module(body=part,type_ignores=[])).encode()).hexdigest()for part in segments],
        complete_original_statements_once_in_order=True,
        literal_lerp_source_AST_sha256=hashlib.sha256(dump(expected).encode()).hexdigest(),
        literal_second_moment_source_AST_sha256=hashlib.sha256(dump(second).encode()).hexdigest(),
        equations_copied_or_reassociated=False)
    return tuple(functions),proof


def source_exact_fx_step(owner,values,gradient,step,learning_rate,*,compiler=None,backend_lookup=None):
    import torch
    from .native_frontend_fx import receipt,FRONTEND
    active=receipt()
    if active is None or not active['requested']:raise RuntimeError('Exact FX phases escaped explicit Source scope')
    phases,proof=source_adamw_phases()
    if not hasattr(owner,'_native_fx_source_exact_phases'):
        compile_function=compiler or torch.compile
        if backend_lookup is None:
            from torch._dynamo.backends.registry import lookup_backend
            backend_lookup=lookup_backend
        tt_backend=backend_lookup('tt');backend_file=inspect.getsourcefile(tt_backend)
        backend_identity=dict(module=getattr(tt_backend,'__module__',None),source_file=backend_file)
        if backend_file is not None:
            from pathlib import Path
            backend_identity['source_sha256']=hashlib.sha256(Path(backend_file).read_bytes()).hexdigest()
        hyper=dict(owner.hyperparameters)
        owner._native_fx_source_exact_receipt=dict(schema='ACTUAL_SOURCE_EXACT_MOMENT_FX_OWNER_V1',
            state_dtype=str(values[1].dtype),source_split_proof=proof,frontend_options=dict(FRONTEND),graphs=[],literal_moment_calls=0)
        prefix_expression,_,suffix_expression=phases
        def prefix(parameter,raw,first,second,previous,rate):
            parameter,first,second,previous=parameter.clone(),first.clone(),second.clone(),previous.clone()
            prefix_expression(parameter,raw,first,second,previous,rate,**hyper)
            return parameter,first,second,previous
        def suffix(parameter,raw,first,second,previous,rate):
            suffix_expression(parameter,raw,first,second,previous,rate,**hyper)
            return parameter,first,second,previous
        def frontend_for(phase):
            def frontend(graph,example_inputs,**kwargs):
                observed=receipt()
                if observed is None or not observed['requested']:raise RuntimeError('Source FX phase escaped preparation scope')
                if not isinstance(graph,torch.fx.GraphModule):raise TypeError('Actual Source FX needs GraphModule')
                before=str(graph.graph);observed['eligible_source_fx_graphs_observed']+=1
                result=tt_backend(graph,example_inputs,options=dict(FRONTEND))
                observed['tt_frontend_backend_invocations']+=1
                observed['graphs'].append(dict(region='source_typed_scheduled_adamw',phase=phase,backend=backend_identity,
                    before_sha256=hashlib.sha256(before.encode()).hexdigest(),
                    after_frontend_sha256=hashlib.sha256(str(graph.graph).encode()).hexdigest(),
                    transformations_NOT_attributed_exclusively_to_fusion=True))
                owner._native_fx_source_exact_receipt['graphs'].append(dict(observed['graphs'][-1]))
                return result
            return frontend
        owner._native_fx_source_exact_phases=(
            compile_function(prefix,backend=frontend_for('original_prefix'),dynamic=False,fullgraph=True),
            compile_function(suffix,backend=frontend_for('original_suffix'),dynamic=False,fullgraph=True))
    prefix,suffix=owner._native_fx_source_exact_phases
    parameter,first,second,previous=prefix(values[0],gradient,values[1],values[2],step,learning_rate)
    # These are the exact adjacent original statements, outside export's
    # lerp promotion/addcmul decomposition. No completion/cast/HOST math.
    phases[1](parameter,gradient,first,second,previous,learning_rate,**owner.hyperparameters)
    interphase=active.setdefault('source_exact_interphase',dict(proof,original_XLA_lerp_calls=0,original_XLA_addcmul_calls=0,
        actual_first_moment_dtype=str(first.dtype),HOST_numerical_fallback=False,
        explicit_completion_or_materialization_added=False))
    interphase['original_XLA_lerp_calls']+=1;interphase['original_XLA_addcmul_calls']+=1
    owner._native_fx_source_exact_receipt['literal_moment_calls']+=1
    parameter,first,second,previous=suffix(parameter,gradient,first,second,previous,learning_rate)
    return [parameter,first,second],previous
