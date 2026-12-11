"""Separate runtime TensorRef construction from numerical read/write roles.

An optional matmul destination is not a mathematical input, but its TensorPool
object must already exist. Likewise, Generic output destinations are prebound
objects. This checks definition-before-use; aliasing, deallocation lifetimes,
value generations and physical ownership remain separate mandatory proofs.
"""
from review_selective_retention_cuts_5000 import refs


def definitions(root):
    known={r['global_id']for r in root['inputs']};missing=[]
    for i,op in enumerate(root['operations']):
        p=op['type'];kind=op['type_type']
        if kind=='GetDeviceOp':continue
        # Output TensorRef fields define objects. Optional destinations do not:
        # the runtime resolves those existing objects before entering matmul.
        required={r['global_id']for key,value in p.items()if key not in ('out','outputs')for r in refs(value)}
        absent=required-known
        if absent:missing.append(dict(operation=i,kind=kind,global_ids=sorted(absent)))
        known.update(r['global_id']for key in ('out','outputs')for r in refs(p.get(key,[])))
    return dict(all_tensor_objects_defined_before_use=not missing,missing=missing,
                scope='TENSOR_POOL_OBJECT_CONSTRUCTION_ONLY;NOT_ALIAS_LIFETIME_OR_NUMERICAL_DATAFLOW_PROOF')


def preserve_required_empty_objects(original,drop,extra_inputs):
    drop=set(drop);imports=set(extra_inputs)|{r['global_id']for r in original['inputs']}
    creators={}
    for i,o in enumerate(original['operations']):
        if o['type_type']=='EmptyOp':
            gid=o['type']['out']['global_id'];assert gid not in creators;creators[gid]=i
    def modified():
        result=dict(original);result['inputs']=list(original['inputs'])
        table={r['global_id']:r for r in refs(original)}
        result['inputs'].extend(table[g]for g in extra_inputs)
        result['operations']=[o for i,o in enumerate(original['operations'])if i not in drop]
        return result
    kept=[]
    while True:
        proof=definitions(modified())
        if proof['all_tensor_objects_defined_before_use']:break
        missing={g for row in proof['missing']for g in row['global_ids']}
        eligible={g:creators[g]for g in missing if g not in imports and g in creators and creators[g]in drop}
        assert set(eligible)==missing,('UNCONSTRUCTED_OBJECT_WITHOUT_LITERAL_EMPTY_REPAIR',proof['missing'])
        for gid,index in eligible.items():drop.remove(index);kept.append(dict(global_id=gid,original_EmptyOp=index))
    return sorted(drop),kept,proof


def negative_control():
    r=lambda g:dict(global_id=g,desc={})
    root=dict(inputs=[r(1),r(2)],operations=[
        dict(type_type='EmptyOp',type=dict(out=r(3))),
        dict(type_type='MatmulOp',type=dict(a=r(1),b=r(2),optional_output_tensor=r(3),out=r(4)))])
    broken=dict(root,operations=root['operations'][1:])
    assert definitions(root)['all_tensor_objects_defined_before_use']
    assert definitions(broken)['missing']==[dict(operation=0,kind='MatmulOp',global_ids=[3])]
    drop,kept,proof=preserve_required_empty_objects(root,[0],[])
    assert drop==[]and kept==[dict(global_id=3,original_EmptyOp=0)]and proof['all_tensor_objects_defined_before_use']
    return dict(missing_optional_destination_detected=True,literal_constructor_retained=True)
