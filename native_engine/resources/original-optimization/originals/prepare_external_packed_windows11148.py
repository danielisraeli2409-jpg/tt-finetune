"""Conservative external-window effects contract; no alias/read-only credit.

Other inputs may alias the packed source. Until independently certified, reject
arithmetic or unknown operations that might mutate those aliases between the
original layout and its consumers. Keep the already tested pure-layout scope.
"""
from types import FunctionType
import prepare_direct_packed_windows11101 as base
import prepare_external_packed_windows11130 as previous


def geometry(doc):
    if len(doc['programs'])!=1:return None
    p=doc['programs'][0]
    if any(op['type_type']not in base.MOVEMENT for op in p['operations']):return None
    w=previous.geometry(doc)
    if w is None:return None
    src=w['old_input_id']
    for op in p['operations'][w['layout_index']+1:]:
        hits=[r for r in base.refs(op['type'])if r['global_id']==src]
        if not hits:continue
        if op['type_type']=='DeallocateOp'and len(hits)==1 and not op['type']['force']:continue
        return None
    return w


expected=previous.expected
main=FunctionType(base.main.__code__,dict(base.main.__globals__,geometry=geometry,expected=expected,__file__=__file__))
if __name__=='__main__':main()
