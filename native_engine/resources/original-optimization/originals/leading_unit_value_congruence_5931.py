"""Isolated leading-unit view congruence; no arithmetic tables are rewritten.

The scoped W-mean rule follows SDK unsqueeze_to_4D/ReduceOpDim::W with the
same width, scalar, dtype and compute options. Imports still require identical
ACTUAL descriptors. This is a candidate proof rule, not numerical acceptance.
Nonunit batching, other reductions and sharded storage receive no new credit.
"""
import ast
import copy
from pathlib import Path
import forward_shared_values_5909 as previous
from modular_shared_value_analysis_002 import stable, digest


def eligible(desc):
    shape = desc['shape']
    memory = desc['layout']['memory_desc']
    return (2 <= len(shape) <= 4 and shape == desc['local_shape']
        and memory['storage_type'] == 'Device'
        and memory['tile_shape'] == {'x': 32, 'y': 32}
        and memory['memory_config'] == {'buffer_type': 'DRAM', 'tensor_memory_layout': 'Interleaved'}
        and memory['data_type'] in ('BFloat16', 'Float32'))


def canonical(desc):
    result = copy.deepcopy(desc)
    if eligible(desc):
        n = 0
        while len(desc['shape'])-n > 2 and desc['shape'][n] == 1:
            n += 1
        for key in ('shape', 'local_shape'):
            result[key] = result[key][n:]
    return result


def signature(kind, p, deps, values, descriptors, attrs):
    attrs = copy.deepcopy(attrs)
    output = p['out']['desc']
    actual = [descriptors[g] for g in deps]
    if kind == 'ReshapeOp' and len(actual) == 1 and eligible(actual[0]) and eligible(output):
        if canonical(actual[0]) == canonical(output):
            return values[deps[0]]
    use_unit = kind in ('ToLayoutOp', 'TypecastOp')
    if kind == 'EltwiseBinaryOp':
        use_unit = p['type'] == 'Subtract'
    if kind == 'ReductionOp':
        shape = actual[0]['shape']
        use_unit = (eligible(actual[0]) and p['type'] == 'Mean' and p['keep_dim']
            and p['dim_arg'] == [len(shape)-1]
            and actual[0]['layout']['memory_desc']['data_type'] == 'Float32'
            and shape[-1] % 32 == 0 and shape[-2] % 32 == 0
            and len(canonical(actual[0])['shape']) == 2)
        if use_unit:
            attrs['dim_arg'] = [1]
    use_unit = use_unit and eligible(output) and all(eligible(d) for d in actual)
    attrs['exact_operand_descriptors'] = [canonical(d) if use_unit else d for d in actual]
    return digest((kind, tuple(values[g] for g in deps), stable(attrs),
        stable(canonical(output) if use_unit else output)))


source = previous.source
old = "        sig=digest((kind,tuple(values[g]for g in deps),stable(attrs),stable(p['out']['desc'])))"
assert source.count(old) == 1
source = source.replace(old, '        sig=unit_signature(kind,p,deps,values,descriptors,attrs)')
old = """    common={gid:a['by_signature'][sig][0]for gid,sig in b['values'].items()
            if gid in b['definitions']and b['definitions'][gid]in b['eligible']and sig in a['by_signature']}"""
new = """    common={}
    for gid,sig in b['values'].items():
        if gid not in b['definitions']or b['definitions'][gid]not in b['eligible']:continue
        exact=[g for g in a['by_signature'].get(sig,[])if a['descriptors'][g]==b['descriptors'][gid]]
        if exact:common[gid]=exact[0]"""
assert source.count(old) == 1
source = source.replace(old, new)
namespace = dict(previous.scope, unit_signature=signature)
exec(compile(source, str(Path(__file__).resolve()), 'exec'), namespace)
graph, plan = namespace['graph'], namespace['plan']
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'plan')
text = ast.get_source_segment(source, node)
text = text.replace('def plan(producer,consumer,producer_inputs,consumer_inputs):',
    'def plan_from_generations(producer,consumer,producer_inputs,consumer_inputs,producer_generations,consumer_generations):')
old = "    a=graph(producer,producer_inputs,'producer')"
assert text.count(old) == 1
text = text.replace(old, "    a=graph(producer,producer_inputs,'producer',overrides=producer_generations)")
old = "    b=graph(consumer,consumer_inputs,'consumer',overrides=post,prior_generic=a['generic_ledger'])"
assert text.count(old) == 1
text = text.replace(old, "    b=graph(consumer,consumer_inputs,'consumer',overrides=consumer_generations,prior_generic=a['generic_ledger'])")
exec(compile(text, str(Path(__file__).resolve()), 'exec'), namespace)
plan_from_generations = namespace['plan_from_generations']
