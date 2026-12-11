"""Reuse values while keeping every caller-visible Matmul destination write."""
import ast
from pathlib import Path
import full_writer_value_graph_5965 as original

source = original.source
old = '\n        eligible[i]=dict(kind=kind,signature=sig)'
assert source.count(old) == 1
source = source.replace(old, '''
        if not(kind=='MatmulOp' and optional is not None and optional['global_id']in root_cells):
            eligible[i]=dict(kind=kind,signature=sig)''')
namespace = dict(original.namespace)
exec(compile(source, str(Path(__file__).resolve()), 'exec'), namespace)
# Source initialization recreates READS; add this after exec, not before it.
namespace['READS']['ScaledDotProductAttentionOp'] = ('query', 'key', 'value')
graph = namespace['graph']
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'plan')
text = ast.get_source_segment(source, node)
text = text.replace('def plan(producer,consumer,producer_inputs,consumer_inputs):',
    'def plan_from_generations(producer,consumer,producer_inputs,consumer_inputs,producer_generations,consumer_generations):')
text = text.replace("    a=graph(producer,producer_inputs,'producer')",
    "    a=graph(producer,producer_inputs,'producer',overrides=producer_generations)")
text = text.replace("    b=graph(consumer,consumer_inputs,'consumer',overrides=post,prior_generic=a['generic_ledger'])",
    "    b=graph(consumer,consumer_inputs,'consumer',overrides=consumer_generations,prior_generic=a['generic_ledger'])")
exec(compile(text, str(Path(__file__).resolve()), 'exec'), namespace)
plan_from_generations = namespace['plan_from_generations']
