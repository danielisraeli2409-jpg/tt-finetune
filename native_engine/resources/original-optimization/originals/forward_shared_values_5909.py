"""Literal RMSNorm and projection-epilogue value reuse for captured graphs.

This isolated compiler analysis does not replace arithmetic. Projection writes
are reusable only at the same caller destination and unchanged generation.
The complete existing source generator certifies all three kernel sources.
Unknown owners and unrepresented side effects remain opaque.
"""
import copy
from pathlib import Path
import backward_shared_concat_4725 as previous
from decoder_prefix_write_contracts_4063 import contract as writer_contract
from decoder_retention_effects_4068 import generic_key

_previous_swiglu = previous.swiglu_contract
_certificates = {}


def deterministic_contract(op):
    old = _previous_swiglu(op)
    if old is not None:
        return dict(old, output_port=3)
    key = generic_key(op)
    if key not in _certificates:
        result = None
        try:
            proof = writer_contract(op)
            if proof['owner'] == 'QUALIFIED_PROJECTION_EPILOGUE_GENERATED_PROGRAM':
                assert proof['writes'] == [2] and proof['reads'] == [0, 1]
                assert not proof['unused_ports'] and proof['write_only_full_physical_tile_output']
                result = dict(reads=[0, 1], writes=[2], output_port=2,
                    source_bound_deterministic=True,
                    same_physical_destination_and_unchanged_generation_required=True,
                    full_physical_write_claim=True, literal_generator_certificate=proof)
        except (AssertionError, KeyError, AttributeError, TypeError, ValueError, IndexError):
            pass
        _certificates[key] = result
    return copy.deepcopy(_certificates[key])


source = Path(previous.__file__).with_name('backward_shared_values_4710.py').read_text()
# Apply the already-qualified ordered-Concat extension without modifying it.
source = source.replace("    'RepeatOp':('in',),'FullOp':(),",
    "    'RepeatOp':('in',),'FullOp':(),'ConcatOp':('inputs',),'RMSNormOp':('input','weight'),'PadOp':('in',),'ConcatenateHeadsOp':('in',),")
old = "        if any(k not in p or p[k]['global_id']not in values for k in ports):continue\n        gid=p['out']['global_id'];deps=[p[k]['global_id']for k in ports]"
new = """        if kind=='RMSNormOp' and any(refs(v) for k,v in p.items() if k not in ('input','weight','out')):
            # Unknown optional tensor operands must never disappear from a key.
            values[p['out']['global_id']]=digest(('unqualified_RMS_extra_port',scope,i))
            groups[p['out']['global_id']]={('fresh',scope,i,p['out']['global_id'])}
            continue
        if any(k not in p for k in ports):continue
        deps=[r['global_id']for k in ports for r in refs(p[k])]
        if any(g not in values for g in deps):continue
        gid=p['out']['global_id']"""
assert source.count(old) == 1
source = source.replace(old, new)
replacements = [
    ('            contract=swiglu_contract(op)', '            contract=deterministic_contract(op)'),
    ("io=[r['global_id']for r in p['io_tensors']];out=io[3]",
        "io=[r['global_id']for r in p['io_tensors']];out=io[contract['output_port']]"),
    ('dependencies[out]=io[:3]', "dependencies[out]=[io[j]for j in contract['reads']]")]
for old, new in replacements:
    assert source.count(old) == 1
    source = source.replace(old, new)
scope = dict(vars(previous), deterministic_contract=deterministic_contract)
exec(compile(source, str(Path(__file__).resolve()), 'exec'), scope)
graph, plan = scope['graph'], scope['plan']
refs = previous.refs
swiglu_contract = deterministic_contract
ordinary_dma_roles = previous.ordinary_dma_roles
