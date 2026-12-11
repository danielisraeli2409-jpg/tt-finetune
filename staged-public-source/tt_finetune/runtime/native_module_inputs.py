"""Typed IDs-only input contract for actual device module prefixes.

No pretrained HOST lookup, cached activation, or invented frozen producer.
The captured original gather/prefix remains numerical forward work and reads
the evolving packed parameter authority through ordinary source dataflow.
"""
CONTRACT='SOURCE_EVOLVING_MODULE_INPUT_V1'


def validate_document(document):
    if (document.get('contract')!=CONTRACT or document.get('runtime_token_port')!='input_ids'
            or document.get('HOST_lookup_or_activation_export')is not False
            or document.get('device_source_module_preserved')is not True
            or document.get('parameter_authority')!='SOLE_DENSE_PACKED_OPTIMIZER_STATE'
            or document.get('input_dtype')!='torch.int64'):
        raise ValueError('Native module input lacks the actual IDs-only source contract')
    shape=document.get('input_shape');hidden=document.get('hidden_shape')
    if (not isinstance(shape,list)or len(shape)!=2 or any(type(n)is not int or n<1 for n in shape)
            or not isinstance(hidden,list)or len(hidden)!=3 or hidden[:2]!=shape
            or type(hidden[2])is not int or hidden[2]<1):
        raise ValueError('Native module input changes its actual B/S/H geometry')
    order=document.get('source_parameter_order');roots=document.get('input_trainable_roots')
    if (not isinstance(order,list)or not order or len(order)!=len(set(order))
            or any(not isinstance(name,str)or not name for name in order)or not isinstance(roots,list)
            or len({row.get('name')for row in roots})!=len(roots)):
        raise ValueError('Native module input needs the original global trainable roster')
    for row in roots:
        if (row.get('name')not in order or row.get('dtype')not in('torch.bfloat16','torch.float32')
                or not isinstance(row.get('shape'),list)or not row['shape']
                or any(type(n)is not int or n<1 for n in row['shape'])):
            raise ValueError('Native input root changed actual parameter name/shape/precision')
    expression=document.get('input_expression_sha256')
    if (not isinstance(expression,str)or len(expression)!=64
            or any(c not in'0123456789abcdef'for c in expression)):
        raise ValueError('Native module input lacks its exact observed callable identity')
    if 'runtime_position_port'in document:
        from .dense_input_edges import is_position_expression
        from .native_position_inputs import _tuple
        if (document['runtime_position_port']!='position_ids'
                or document.get('position_input_dtype')!='torch.int64'
                or document.get('position_parameter_authority')!='SAME_SOURCE_MODULE_PARAMETER_OR_FROZEN_OWNER'):
            raise ValueError('Module positions require their actual typed DEVICE index consumer')
        bindings=document.get('position_lookups')
        if not isinstance(bindings,list)or not bindings:
            raise ValueError('Module position input has no actual observed lookup')
        seen=set()
        for row in bindings:
            key=(row.get('batch_size'),row.get('sequence_length'),row.get('lookup_index'))
            if (key in seen or any(type(value)is not int or value<1 for value in key[:2])
                    or type(key[2])is not int or key[2]<0
                    or not isinstance(row.get('source_table'),str)or not row['source_table']
                    or not is_position_expression(_tuple(row.get('indices_expression')))
                    or not isinstance(row.get('actual_trainable_parameter_names'),list)
                    or not set(row['actual_trainable_parameter_names']).issubset(order)
                    or row.get('HOST_lookup_or_row_export')is not False):
                raise ValueError('Module position source expression/parameter/geometry differs')
            seen.add(key)
    return document


def source_document(executor):
    edges=executor.edges
    if not getattr(edges,'requires_native_module_input',False):return None
    actual=getattr(edges,'native_input_source_document',None)
    if callable(actual):return validate_document(actual())
    packed=executor.packed;canonical=packed.canonical
    values=canonical.logical_state()
    engine=getattr(executor,'engine',None)
    shape=getattr(getattr(engine,'chain',None),'packed',packed).shape
    observation=getattr(getattr(edges,'host',None),'observations',{}).get(shape.sequence_length,
        (edges.input_observation,None))[0]
    names={name for _,name in observation.parameter_ports}
    result=dict(contract=CONTRACT,runtime_token_port='input_ids',input_dtype='torch.int64',
        input_shape=[shape.batch_size,shape.sequence_length],
        hidden_shape=[shape.batch_size,shape.sequence_length,shape.hidden_features],
        input_expression_sha256=observation.expression.sha256,
        source_parameter_order=list(canonical.parameter_order),
        input_trainable_roots=[dict(name=name,shape=list(values[name].shape),dtype=str(values[name].dtype))
            for name in canonical.parameter_order if name in names],
        parameter_authority='SOLE_DENSE_PACKED_OPTIMIZER_STATE',
        HOST_lookup_or_activation_export=False,device_source_module_preserved=True,
        numerical_or_physical_acceptance=False)
    if getattr(edges,'owns_native_module_position_inputs',False):
        host=edges.host;roster=canonical.trainable_roster
        names_by_id={id(item.value):item.name for item in roster.parameters};positions=[]
        for sequence,plan in sorted(host.plans.items()):
            for index,expression in plan.position_lookups:
                path=plan.lookups[index][0]
                module=host.model.get_submodule(path)
                names=[names_by_id[id(parameter)]for parameter in module.parameters()
                    if parameter.requires_grad]
                positions.append(dict(batch_size=plan.batch_size,sequence_length=sequence,
                    lookup_index=index,source_table=path,indices_expression=expression,
                    actual_trainable_parameter_names=names,HOST_lookup_or_row_export=False))
        result.update(runtime_position_port='position_ids',position_input_dtype='torch.int64',
            position_parameter_authority='SAME_SOURCE_MODULE_PARAMETER_OR_FROZEN_OWNER',position_lookups=positions)
    return validate_document(result)


def input_boundary(program,plan,block):
    """Select the original typed ID conversion, BEFORE actual module math."""
    proof=plan['source_evolving_module_input'];document=validate_document(proof['document'])
    sequence=program['blocks'][block]
    creator,=[op for op in sequence if op.get('dynamic_role')=='input_ids']
    root,=creator['outputs']
    index,conversion=next((i,op)for i,op in enumerate(sequence)
        if op['kind']=='toLayout'and op['inputs']==[root])
    if len(creator['shape'])!=2 or creator['data_type_enum']!=14:
        raise ValueError('Native module prefix requires its original actual int64 ID creator')
    if any(op.get('dynamic_role','').endswith('token_lookup_rows')for op in sequence):
        raise ValueError('Evolving input cannot admit a frozen or cached hidden-state port')
    hidden=[*creator['shape'],document['hidden_shape'][2]]
    return creator,index,hidden,dict(contract=CONTRACT,source_producer=proof['identity'],
        runtime_token_port='input_ids',source_creator=creator['source_call'],
        source_conversion=conversion['source_call'],
        source_instruction_order_preserved=True,
        actual_module_gather_and_prefix_remain_in_forward=True,
        numerical_prefix_replaced_or_HOST_materialized=False)


def loss_submit_index(sequence, plan, source_step, modules):
    """Locate the real Source loss producer for phase labels, not by shape.

    Trainable heads can return the loss and vocabulary gradient separately
    from the hidden gradient. Earlier scalar initializers are not the loss.
    Follow the recorded readback through its original layout conversions;
    leave every numerical instruction, order and output port unchanged.
    """
    rows = [row for row in plan['steps'] if row['step'] == source_step]
    if len(rows) != 1:
        raise ValueError('Module phase labels need the actual Source update')
    row, = rows
    calls = row.get('loss_readback_calls', [row['loss_readback_call']])
    readbacks = [(index, op) for index, op in enumerate(sequence)
                 if op['source_call'] == calls[0]]
    if len(readbacks) != 1:
        raise ValueError('Module phase labels need the actual first loss readback')
    before, readback = readbacks[0]
    if readback['kind'] != 'to_host' or len(readback['inputs']) != 1:
        raise ValueError('Module loss readback changed its original input ABI')
    root, = readback['inputs']
    while before:
        producers = [(index, op) for index, op in enumerate(sequence[:before])
                     if root in op['outputs']]
        if not producers:
            break
        index, producer = producers[-1]
        if producer['kind'] == 'submit':
            outputs = modules[producer['binary_id']]['programs'][producer['program']]['outputs']
            ports = [port for label, port in zip(producer['outputs'], outputs, strict=True)
                     if label == root]
            if len(ports) == 1 and ports[0]['desc']['shape'] == []:
                return index
            raise ValueError('Recorded Source loss producer is not a unique scalar port')
        if (producer['kind'] != 'toLayout' or len(producer['inputs']) != 1
                or len(producer['outputs']) != 1):
            break
        root, = producer['inputs']
        before = index
    raise ValueError('Source loss phase cannot cross an unproved producer')
