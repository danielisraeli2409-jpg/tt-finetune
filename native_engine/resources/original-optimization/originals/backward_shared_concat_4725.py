"""Exact ordered Concat coverage for the isolated backward value compiler.

Specialize the preserved4710 implementation without editing its hash-bound
history. Only operand-list representation and the pure Concat operation are
added. All mutation, idempotence, precision and generation checks remain.
"""
from pathlib import Path

template=Path(__file__).with_name('backward_shared_values_4710.py')
source=template.read_text()
old="    'RepeatOp':('in',),'FullOp':(),"
assert source.count(old)==1
source=source.replace(old,"    'RepeatOp':('in',),'FullOp':(),'ConcatOp':('inputs',),")
old="        if any(k not in p or p[k]['global_id']not in values for k in ports):continue\n        gid=p['out']['global_id'];deps=[p[k]['global_id']for k in ports]"
new="        if any(k not in p for k in ports):continue\n        deps=[r['global_id']for k in ports for r in refs(p[k])]\n        if any(g not in values for g in deps):continue\n        gid=p['out']['global_id']"
assert source.count(old)==1
source=source.replace(old,new)
exec(compile(source,str(Path(__file__).resolve()),'exec'))
