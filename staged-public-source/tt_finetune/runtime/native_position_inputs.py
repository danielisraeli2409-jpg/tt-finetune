"""Exact frozen position-row producers for the pre-launched Native input tape.

Only observed integer indexing is performed here. BF16 model arithmetic stays
inside the unchanged numerical programs. Values are prepared before launch;
this finite input producer is not an ongoing HOST training callback.
"""
from pathlib import Path
import json


def _tuple(value):
    return tuple(map(_tuple,value)) if isinstance(value,list) else value


def export_position_binding(plan,index,*,job,shared=False):
    import torch
    from .native_input_tape import digest
    name,table,_=plan.lookups[index]
    expression=dict(plan.position_lookups)[index]
    if table.requires_grad or table.device.type!='cpu' or table.dtype!=torch.bfloat16 or table.ndim!=2:
        raise ValueError('Position input requires the actual frozen CPU BF16 table')
    role=f'position_lookup_rows_{index}'
    raw=table.contiguous().view(torch.uint8).numpy().tobytes()
    if shared:
        import hashlib
        target=Path(job)/('POSITION_TABLE_'+str(index)+'_'+hashlib.sha256(raw).hexdigest()+'.bin')
        if target.exists():
            if target.stat().st_size!=len(raw)or digest(target)!=hashlib.sha256(raw).hexdigest():
                raise ValueError('Shared frozen position table changed')
        else:
            with target.open('xb')as stream:stream.write(raw)
    else:
        target=Path(job)/f'POSITION_TABLE_{index}.bin'
        with target.open('xb')as stream:stream.write(raw)
    return dict(role=role,source_table=name,matrix=dict(path=str(target),sha256=digest(target)),
        shape=list(table.shape),dtype='BF16',indices_expression=expression,
        sequence_length=plan.sequence_length,batch_size=plan.batch_size,
        source_frozen_table=True,source_observed_index_expression=True,
        preparation_only=True,decoder_activation_or_device_readback=False)


class FrozenPositionInputs:
    def __init__(self,document):
        import torch
        from .native_input_tape import digest
        from .dense_input_edges import is_position_expression
        if document.get('schema')not in('native-frozen-position-inputs-v1','native-frozen-position-inputs-v2'):
            raise ValueError('Position input source contract differs')
        self.bindings=tuple(document['bindings']);self.tables=[];names=set();self.geometry_variants=document['schema'].endswith('-v2');groups={};cache={}
        if not self.bindings:raise ValueError('Position input has no observed consumers')
        for item in self.bindings:
            role=item['role'];shape=item['shape'];path=Path(item['matrix']['path'])
            geometry=(item.get('batch_size'),item.get('sequence_length'))
            if any(type(value)is not int or value<1 for value in geometry):
                raise ValueError('Position input needs its exact observed geometry')
            key=(geometry,role)if self.geometry_variants else role
            if (not role.startswith('position_lookup_rows_') or key in names
                    or item.get('dtype')!='BF16' or len(shape)!=2
                    or any(type(n)is not int or n<1 for n in shape)
                    or item.get('source_frozen_table')is not True
                    or item.get('source_observed_index_expression')is not True
                    or item.get('preparation_only')is not True
                    or item.get('decoder_activation_or_device_readback')is not False
                    or not is_position_expression(_tuple(item['indices_expression']))
                    or path.stat().st_size!=shape[0]*shape[1]*2
                    or digest(path)!=item['matrix']['sha256']):
                raise ValueError('Position input table or observed contract changed')
            names.add(key);groups.setdefault(geometry,[]).append(role)
            table_key=(str(path.resolve()),item['matrix']['sha256'],tuple(shape))
            if table_key not in cache:
                cache[table_key]=torch.from_file(str(path),shared=False,size=shape[0]*shape[1],dtype=torch.bfloat16).reshape(shape)
            self.tables.append(cache[table_key])
        self.roles=tuple(next(iter(groups.values())))
        if any(tuple(roles)!=self.roles for roles in groups.values()):
            raise ValueError('Position geometry variants must preserve their actual ordered roles')

    def for_positions(self,positions):
        import torch
        from .dense_input_edges import evaluate_position_expression
        if positions.device.type!='cpu' or positions.dtype!=torch.int64 or positions.ndim!=2:
            raise ValueError('Position input requires actual CPU int64 B/S')
        result={}
        selected=[(item,table)for item,table in zip(self.bindings,self.tables,strict=True)
                  if tuple(positions.shape)==(item['batch_size'],item['sequence_length'])]
        if not selected:raise ValueError('Position input geometry differs from the observed consumer')
        for item,table in selected:
            indices=evaluate_position_expression(_tuple(item['indices_expression']),positions)
            if indices.numel() and (indices.min()<0 or indices.max()>=table.shape[0]):
                raise ValueError('Position index is outside the actual pretrained table')
            result[item['role']]=torch.nn.functional.embedding(indices,table).contiguous()
        return result


def auxiliary_preparer(program,constant_inputs):
    from .native_input_tape import digest
    owner=None
    if 'experimental_position_inputs'in program:
        item=program['experimental_position_inputs']
        if digest(item['path'])!=item['sha256']:
            raise ValueError('Position input manifest changed')
        owner=FrozenPositionInputs(json.loads(Path(item['path']).read_text()))
        ports={port['role']for port in program['ports']}
        if not {'position_ids',*(item['role']for item in owner.bindings)}<=ports:
            raise ValueError('Position inputs lack their actual Native ports')
    def prepare(batch):
        result=dict(constant_inputs)
        if owner:
            import torch
            result.update(owner.for_positions(torch.tensor(batch.position_ids,dtype=torch.int64)))
        return result
    return prepare
