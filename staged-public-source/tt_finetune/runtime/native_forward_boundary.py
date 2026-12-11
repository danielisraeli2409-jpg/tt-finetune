"""Resolve diagnostic forward output from recorded head/loss dependencies.

Compiled forwards can return saved activations alongside the actual decoder
output. Shapes alone do not distinguish them. This changes only the observed
boundary label, never the original operations, ports, order or lifetimes.
"""

_TYPED_SINGLE_OUTPUT_OPERATIONS = {
    'ToLayoutOp', 'SliceOp', 'ReshapeOp', 'MatmulOp', 'ReductionOp',
    'EltwiseBinaryOp', 'EltwiseTernaryWhereOp', 'EltwiseUnaryOp',
    'EltwiseBinaryCompositeScalarOp', 'RepeatOp', 'PadOp', 'TypecastOp',
    'LayerNormOp', 'EmptyOp', 'FullOp',
}


def _input_labels_for_outputs(submit, program, output_labels):
    """Resolve specific returns of a simple typed TTNN program."""
    needed = {port['global_id'] for label, port in
              zip(submit['outputs'], program['outputs'], strict=True)
              if label in output_labels}
    for operation in reversed(program['operations']):
        kind = operation['type_type']
        operands = operation['type']
        if kind in ('DeallocateOp', 'GetDeviceOp'):
            continue
        if kind == 'LoadCachedOp' and not operands['inputs']:
            needed.difference_update(port['global_id'] for port in operands['outputs'])
            continue
        if kind == 'GenericOp':
            # Compact programs describe this operation's entire tensor
            # interface in io_tensors. All listed tensors may be read or
            # written, so retain every listed dependency when one is live.
            tensors = operands.get('io_tensors')
            if (operands.get('program_type') != 'ProgramDescriptor'
                    or operands.get('additional_args_type') != []
                    or operands.get('additional_args') != []
                    or not isinstance(tensors, list) or not tensors
                    or any(not isinstance(tensor, dict) or 'desc' not in tensor
                           or type(tensor.get('global_id')) is not int for tensor in tensors)):
                return submit['inputs']
            referenced = {tensor['global_id'] for tensor in tensors}
            if needed.intersection(referenced):
                needed.update(referenced)
            continue
        if kind not in _TYPED_SINGLE_OUTPUT_OPERATIONS:
            return submit['inputs']
        written = operands['out']['global_id']
        if written not in needed:
            continue
        needed.remove(written)
        needed.update(value['global_id'] for name, value in operands.items()
                      if name != 'out' and isinstance(value, dict)
                      and 'global_id' in value and 'desc' in value)
    if not needed <= {port['global_id'] for port in program['inputs']}:
        return submit['inputs']
    return [label for label, port in zip(submit['inputs'], program['inputs'], strict=True)
            if port['global_id'] in needed]


def forward_hidden_output(sequence, *, producer_index, loss_index, modules, hidden_shape):
    producer = sequence[producer_index]
    assert producer['kind'] == 'submit'

    def ports(operation):
        return modules[operation['binary_id']]['programs'][operation['program']]['outputs']

    candidates = list(dict.fromkeys(
        label for label, port in zip(producer['outputs'], ports(producer), strict=True)
        if port['desc']['shape'] == hidden_shape))
    if len(candidates) == 1:
        return candidates, None
    assert candidates and producer_index < loss_index, 'Source forward hidden boundary absent'
    loss = sequence[loss_index]
    assert loss['kind'] == 'submit', 'Source loss boundary is not a numerical submit'
    roots = list(dict.fromkeys(
        label for label, port in zip(loss['outputs'], ports(loss), strict=True)
        if port['desc']['shape'] == []))
    assert len(roots) == 1, 'Source loss needs its unique scalar output'
    def dependencies(*, separate_outputs):
        needed = set(roots)
        calls = []
        for operation in reversed(sequence[producer_index + 1:loss_index + 1]):
            used = needed.intersection(operation['outputs'])
            if not used:
                continue
            kind = operation['kind']
            assert kind in ('submit', 'toLayout') or (
                kind.startswith('create_') and not operation['inputs']), 'Unproved head/loss dependency'
            if kind == 'toLayout':
                assert len(operation['inputs']) == len(operation['outputs']) == 1
            inputs = operation['inputs']
            if separate_outputs and kind == 'submit' and len(used) != len(operation['outputs']):
                program = modules[operation['binary_id']]['programs'][operation['program']]
                inputs = _input_labels_for_outputs(operation, program, used)
            needed.difference_update(operation['outputs'])
            needed.update(inputs)
            calls.append(operation['source_call'])
        return needed, list(reversed(calls))

    needed, calls = dependencies(separate_outputs=False)
    selected = [label for label in candidates if label in needed]
    earlier_candidates = []
    if not selected:
        # A final submit may publish saved activations after the decoder's
        # real output was already produced. Observe that existing live value;
        # do not move the boundary or choose an unrelated same-shape output.
        earlier_candidates = list(dict.fromkeys(
            label for operation in sequence[:producer_index]
            if operation['kind'] == 'submit'
            for label, port in zip(operation['outputs'], ports(operation), strict=True)
            if port['desc']['shape'] == hidden_shape))
        selected = [label for label in earlier_candidates if label in needed]
    scalar_dependency_proof = len(selected) != 1
    if scalar_dependency_proof:
        needed, calls = dependencies(separate_outputs=True)
        shapes = [hidden_shape]
        if len(hidden_shape) == 3:
            batch, sequence_length, width = hidden_shape
            shapes.append([batch * sequence_length, width])
        selected = list(dict.fromkeys(
            label for operation in sequence[:producer_index + 1]
            if operation['kind'] == 'submit'
            for label, port in zip(operation['outputs'], ports(operation), strict=True)
            if label in needed and port['desc']['shape'] in shapes))
    assert len(selected) == 1, 'Source head/loss does not identify one forward hidden output'
    return selected, dict(
        contract='RECORDED_HEAD_LOSS_DEPENDENCY_FORWARD_BOUNDARY_V1',
        source_forward_call=producer['source_call'], source_loss_call=loss['source_call'],
        source_head_dependency_calls=calls,
        same_shape_output_candidates=candidates, selected_output=selected[0],
        earlier_forward_output_candidates=earlier_candidates,
        scalar_output_dependency_refinement=scalar_dependency_proof,
        original_operations_ports_order_and_lifetimes_unchanged=True,
        diagnostic_boundary_only=True)
