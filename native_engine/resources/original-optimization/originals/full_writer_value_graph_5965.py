"""HOST-only value propagation through literal complete writers and SDPA.

Caller-visible writes remain executed: content equality is not permission to
skip a mutation or alias a destination. Exact SDK scalar bits are mandatory.
"""
from pathlib import Path
import ast
import leading_unit_value_congruence_5931 as previous
from full_word_value_contracts_5964 import contract

source = previous.source
marker = '            contract=deterministic_contract(op)'
assert source.count(marker) == 1
addition = '''            full=full_writer_contract(op)
            if full is not None:
                io=[r['global_id']for r in p['io_tensors']]
                out=io[full['output_port']]
                if all(g in values for g in io):
                    deps=[io[j]for j in full['reads']]
                    sig=digest(('literal_full_writer_value',stable(p['program']),
                        stable(p.get('additional_args',[])),tuple(values[g]for g in deps),
                        tuple(stable(descriptors[g])for g in deps),stable(descriptors[out])))
                    invalidate(groups[out],i,'complete_literal_write',except_ids=[out])
                    values[out]=sig;definitions[out]=i;op_outputs[i]=[out];dependencies[out]=deps
                    mutation_log.append(dict(operation=i,kind=kind,destination=out,cell=root_cells.get(out)))
                    # A retained value may replace private work. It cannot make
                    # a caller-visible output mutation disappear.
                    if out not in root_cells:
                        eligible[i]=dict(kind=kind,signature=sig)
                        by_signature.setdefault(sig,[]).append(out)
                    continue
'''
source = source.replace(marker, addition+marker)
marker = "        if kind not in READS or 'out'not in p:"
assert source.count(marker) == 1
source = source.replace(marker, '''        if kind=='ScaledDotProductAttentionOp':
            ordinary=('query','key','value','out')
            if '_exact_scalar_bits' not in p or any(refs(v)for k,v in p.items()if k not in ordinary):
                gid=p['out']['global_id'];values[gid]=digest(('unqualified_SDPA',scope,i,gid))
                groups[gid]={('fresh',scope,i,gid)};continue
''' + marker)
namespace = dict(previous.namespace, full_writer_contract=contract)
namespace['READS'] = dict(namespace['READS'], ScaledDotProductAttentionOp=('query','key','value'))
exec(compile(source, str(Path(__file__).resolve()), 'exec'), namespace)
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
