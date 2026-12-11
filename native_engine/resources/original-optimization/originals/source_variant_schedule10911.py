"""Enumerate actual startup and cycle variants for exact-generation analyses."""
def schedule(program,cycles=1):
    assert isinstance(cycles,int)and cycles>0
    variants=program['variant_schedule'];cycle=variants['cycle'];assert cycle
    result=[('initialization',[]),('first',[])]
    result += [(v['block'],v.get('entry_bindings',v['bindings']))for v in variants.get('startup',[])]
    result += [(v['block'],v.get('entry_bindings',v['bindings'])if i<len(cycle)else v['bindings'])for i,v in enumerate(cycle*cycles)]
    assert all(block in program['blocks']for block,_ in result)
    return result
