"""Conservative caller value identities across original packing/layout calls.

Data equality and storage identity are deliberately separate. This analysis
grants no alias permission, no arithmetic rewrite and no execution permission.
Unknown mutations invalidate all possibly aliased caller generations.
"""
import copy
import hashlib
import inspect
import json
from pathlib import Path

import forward_shared_values_5909 as local
import inspect_shared_backward_model_5829 as effects
from decoder_prefix_write_contracts_4063 import contract as writer_contract, core_nodes
from decoder_retention_effects_4068 import generic_key, qualified_contracts, instantiate
from modular_shared_value_analysis_002 import digest, stable

PURE_TRANSPORT = {'GetDeviceOp', 'DeallocateOp', 'ToLayoutOp', 'TypecastOp',
    'SliceOp', 'ReshapeOp', 'PermuteOp', 'ConcatenateHeadsOp'}


def widen_contract(op):
    """Regenerate the accepted raw-word source and prove complete tile writes."""
    if op['type_type'] != 'GenericOp':
        return None
    p = op['type']
    kernels, io = p['program']['kernels'], p['io_tensors']
    if len(kernels) != 3 or len(io) != 2:
        return None
    if not kernels[0]['source'].startswith('// Widen exact live BF16 words;'):
        return None
    from tt_finetune.kernels.tt_lang_bf16_widen import bf16_widen_sources
    source, target = io
    sd, td = [x['desc'] for x in io]
    if len(sd['shape']) != 2 or sd['shape'] != td['shape']:
        return None
    if [x['layout']['memory_desc']['data_type'] for x in (sd, td)] != ['BFloat16', 'Float32']:
        return None
    rows, columns = sd['shape']
    expected = bf16_widen_sources(rows=rows, columns=columns)
    if [k['source'] for k in kernels] != [expected['reader'], 'void kernel_main() {}\n', expected['writer']]:
        return None
    if p['program'].get('semaphores') or p.get('additional_args'):
        return None
    if any(core_nodes(k) != set(range(110)) for k in kernels):
        return None
    for desc in (sd, td):
        memory = desc['layout']['memory_desc']
        if memory['tile_shape'] != {'x': 32, 'y': 32} or memory['storage_type'] != 'Device':
            return None
        if memory['memory_config'] != {'buffer_type': 'DRAM', 'tensor_memory_layout': 'Interleaved'}:
            return None
    # No SFPU arithmetic or RNG is used. Literal reader/writer partition every
    # physical tile over node+local*110, preserving signed zero and NaN words.
    assert rows % 32 == columns % 32 == 0
    return dict(reads=[0], writes=[1], unused_ports=[],
        source_bound_deterministic_full_physical_write=True,
        output_tiles=rows*columns//1024,
        source_hashes=[hashlib.sha256(k['source'].encode()).hexdigest() for k in kernels])


class CallerValues:
    def __init__(self, program, docs):
        self.program, self.docs = program, docs
        self.values, self.origins = {}, {}
        self.known = qualified_contracts()
        self.widen = {}
        self.certificates = []
        self.effects = {}
        self.functions = {}
        self.layouts = {x['label']: docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']['layout']['memory_desc']
            for x in program['layouts']}
        for bid, doc in docs.items():
            for index, root in enumerate(doc['programs']):
                for oi, op in enumerate(root['operations']):
                    if op['type_type'] != 'GenericOp':
                        continue
                    key = generic_key(op)
                    w = widen_contract(op)
                    if w:
                        self.widen[key] = w
                        self.known[key] = {k: w[k] for k in ('reads', 'writes', 'unused_ports')}
                        self.certificates.append(dict(binary=bid, program=index, operation=oi, contract=w))
                        continue
                    try:
                        c = writer_contract(op)
                    except (AssertionError, KeyError, AttributeError, TypeError, ValueError, IndexError):
                        continue
                    self.known[key] = {k: c[k] for k in ('reads', 'writes', 'unused_ports')}
        for bid, doc in docs.items():
            for index, root in enumerate(doc['programs']):
                if root.get('private', False):
                    continue
                key = bid, index
                self.effects[key] = effects.summarize(root, self.known)
                ops = [x for x in root['operations'] if x['type_type'] not in ('GetDeviceOp', 'DeallocateOp')]
                if all(x['type_type'] in PURE_TRANSPORT for x in root['operations']):
                    assert all(not x['type']['force'] for x in root['operations'] if x['type_type'] == 'DeallocateOp')
                    self.functions[key] = dict(kind='ORIGINAL_PURE_TRANSPORT', reads=list(range(len(root['inputs']))))
                elif len(ops) == 1 and ops[0]['type_type'] == 'GenericOp' and generic_key(ops[0]) in self.widen:
                    positions = {x['global_id']: i for i, x in enumerate(root['inputs'])}
                    io = ops[0]['type']['io_tensors']
                    if all(x['global_id'] in positions for x in io) and all(
                            x['global_id'] == io[1]['global_id'] for x in root['outputs']):
                        self.functions[key] = dict(kind='ORIGINAL_FULL_WORD_WIDEN', reads=[positions[io[0]['global_id']]])
        self.serial = 0

    def bind(self, rows, epoch):
        before_values, before_origins = dict(self.values), dict(self.origins)
        for row in rows:
            dest = row['destination']
            if row['kind'] == 'cell':
                self.values[dest], self.origins[dest] = before_values[row['source']], before_origins[row['source']]
            else:
                self.values[dest] = digest(('native_scalar_input', epoch, row['port']))
                self.origins[dest] = {('scalar', epoch, row['port'])}

    def snapshot(self, event):
        return {cell: self.values[cell] for cell in event['inputs']}

    def execute(self, event, scope, inject_write_to=None):
        self.serial += 1
        kind, inputs, outputs = event['kind'], event['inputs'], event['outputs']
        args = [self.origins[c] for c in inputs]
        vals = [self.values[c] for c in inputs]
        writes = set()
        if kind.startswith('create_'):
            result_origins = [{('HOST', scope, j)} for j in outputs]
            result_values = [digest(('original_HOST_generation', scope, j)) for j in outputs]
        elif kind == 'to_host':
            result_origins = [{('readback', scope, j)} for j in outputs]
            result_values = [digest(('readback', scope, j)) for j in outputs]
        elif kind == 'toLayout':
            layout = self.layouts[event['layout']]
            cpu = all(t[0] == 'HOST' for t in args[0])
            result_origins = [{('HOST_device', scope)}] if cpu and layout['storage_type'] == 'Device' else [args[0] | {('outer_layout', scope)}]
            result_values = [digest(('original_toLayout', vals[0], stable(layout), event['retain_option']))]
        else:
            key = event['binary_id'], event['program']
            root = self.docs[key[0]]['programs'][key[1]]
            effect = self.effects[key]
            writes = instantiate(effect['writes'], args, scope)
            if inject_write_to is not None:
                writes |= set(self.origins[inject_write_to])
            for cell, tokens in self.origins.items():
                if tokens & writes:
                    self.values[cell] = digest(('unknown_written_generation', scope, self.values[cell]))
            result_origins = [instantiate(x, args, scope) for x in effect['results']]
            function = self.functions.get(key)
            if function:
                desc = digest(stable(root))
                result_values = [digest((function['kind'], desc, tuple(vals[i] for i in function['reads']), n))
                    for n in range(len(outputs))]
            else:
                positions = {x['global_id']: i for i, x in enumerate(root['inputs'])}
                result_values = [self.values[inputs[positions[x['global_id']]]] if x['global_id'] in positions else
                    digest(('opaque_original_output', scope, n)) for n, x in enumerate(root['outputs'])]
        assert len(result_origins) == len(result_values) == len(outputs)
        self.origins.update(zip(outputs, result_origins, strict=True))
        self.values.update(zip(outputs, result_values, strict=True))


# The old local proof retains actual caller cells for alias/generation safety.
# Only value identities receive the independently derived caller generations.
import ast
tree = ast.parse(local.source)
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'plan')
text = ast.get_source_segment(local.source, node)
text = text.replace('def plan(producer,consumer,producer_inputs,consumer_inputs):',
    'def plan_from_generations(producer,consumer,producer_inputs,consumer_inputs,producer_generations,consumer_generations):')
old = "    a=graph(producer,producer_inputs,'producer')"
assert text.count(old) == 1
text = text.replace(old, "    a=graph(producer,producer_inputs,'producer',overrides=producer_generations)")
old = "    b=graph(consumer,consumer_inputs,'consumer',overrides=post,prior_generic=a['generic_ledger'])"
assert text.count(old) == 1
text = text.replace(old, "    b=graph(consumer,consumer_inputs,'consumer',overrides=consumer_generations,prior_generic=a['generic_ledger'])")
namespace = dict(local.scope)
exec(compile(text, str(Path(__file__).resolve()), 'exec'), namespace)
plan_from_generations = namespace['plan_from_generations']
