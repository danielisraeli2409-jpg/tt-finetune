"""Actual Dense SwiGLU/residual wrappers over the unchanged Source555 tables.

Preparation metadata only. The existing Source555 root predicate is unchanged;
this separate family requires its own reviewed wrapper and exact child tables.
It grants neither an enclosing decoder nor any numerical/physical instance.
"""
from .native_owner_families import canonical, fail, identity
from . import native_source555_children_family as original

FAMILY = 'ORIGINAL_SOURCE555_DENSE_SWIGLU_WRAPPER_COMPOSITION_V1'
PROGRAM = 'ORIGINAL_SOURCE555_DENSE_SWIGLU_RESIDUAL_TABLES_V1'
CLASS = ('tt_finetune.runtime.dense_gated_mlp', 'DenseGatedMLP')
DECODER = ('tt_finetune.runtime.dense_ordinary_layer', 'DenseOrdinaryLayer')
BF16 = 'torch.bfloat16'


def _kind(value):
    return type(value).__module__, type(value).__qualname__


def _tensor(value):
    return None if value is None else dict(shape=list(value.shape), dtype=str(value.dtype))


def dense_gated_mlp_metadata(value):
    """Observe selected objects and typed roots, without values or execution."""
    if _kind(value) != CLASS:
        return None
    projections = []
    for role, child in value.projections.items():
        p = child.projection
        projections.append(dict(role=role, path=p.path, owner=list(_kind(child)),
            tokens=child.tokens, weight=_tensor(p.weight_out_in),
            source_storage_layout=p.source_storage_layout,
            current_weight=_tensor(getattr(child, 'weight', None))))
    return dict(schema='ACTUAL_DENSE_SEPARATE_SILU_MLP_V1',
        tokens=value.tokens, hidden=value.hidden, intermediate=value.intermediate,
        rows_per_chunk=value.rows_per_chunk, device_type=value.device.type,
        activation_contract_none=value.activation_contract is None,
        original_replay_phase=getattr(value, '_original_replay_phase', False),
        outer_result_reshape=value.outer_result_reshape,
        current_generation=value.generation, projections=projections,
        metadata_is_NOT_physical_alias_or_completion_proof=True)


def dense_residual_metadata(value):
    if _kind(value) != DECODER or getattr(value, 'gated_mlp', None) is None:
        return None
    from .dense_compiled_dropout import uses_compiled_postnorm_profile
    from .dense_compiled_prenorm_profile import uses_compiled_prenorm_profile
    contract = value.contract
    return dict(schema='ACTUAL_DENSE_EXACT_RESIDUAL_CALLER_V1',
        tokens=value.tokens, hidden=value.descriptor.hidden_size,
        device_type=value.device.type, numerical_contract=value.numerical_contract,
        compiled_replay_selected=getattr(value, 'compiled_replay_owner', None) is not None,
        compiled_residual_profile=bool(uses_compiled_postnorm_profile(value.dropout_controller)
            or uses_compiled_prenorm_profile(value.dropout_controller)),
        residual_dropout=bool(value.residual_dropout), output_dropout=bool(value.output_dropout),
        post_norm=value.post_norm, output_tree=contract.output_tree,
        mlp_source_tree=contract.mlp_source_tree,
        block_contract=[type(contract).__module__, type(contract).__qualname__],
        mlp=dense_gated_mlp_metadata(value.gated_mlp))


def dense_projection_binding_contexts(executor):
    """Actual parent membership, avoiding object pointers in portable receipts."""
    result = {}
    for layer in getattr(getattr(executor.engine, 'chain', None), 'layers', ()):
        mlp = getattr(layer, 'gated_mlp', None)
        if mlp is None or _kind(mlp) != CLASS:
            continue
        meta = dense_gated_mlp_metadata(mlp)
        key = identity(meta)
        for role, child in mlp.projections.items():
            result[id(child)] = dict(parent_metadata_identity=key,
                role=role, path=child.projection.path)
    return result


def dense_gated_mlp_relation(owner):
    if (owner.get('module'), owner.get('qualname')) != CLASS:
        raise ValueError('Different actual Dense gated MLP class')
    m = owner.get('actual_dense_gated_mlp')
    if not isinstance(m, dict) or m.get('schema') != 'ACTUAL_DENSE_SEPARATE_SILU_MLP_V1':
        raise ValueError('Actual Dense MLP geometry/owner observation is absent')
    n, h, i, chunk = (m[k] for k in ('tokens', 'hidden', 'intermediate', 'rows_per_chunk'))
    if (any(type(v) is not int or v <= 0 or v % 32 for v in (n, h, i, chunk))
            or chunk != (110 * 32 // (i // 32)) * 32
            or m['device_type'] != 'xla' or m['activation_contract_none'] is not True
            or m['original_replay_phase'] is not False
            or type(m['outer_result_reshape']) is not bool
            or type(m['current_generation']) is not int or m['current_generation'] <= 0):
        raise ValueError('Different activation/replay/physical chunk/precision contract')
    rows = m['projections']
    if [p['role'] for p in rows] != ['gate', 'up', 'down'] or len({p['path'] for p in rows}) != 3:
        raise ValueError('Actual separate gate/up/down roster or order changed')
    for p, shape in zip(rows, ([i, h], [i, h], [h, i]), strict=True):
        if (p['tokens'] != n or p['weight'] != dict(shape=shape, dtype=BF16)
                or p['source_storage_layout'] != 'out_in'
                or not isinstance(p['owner'], list) or len(p['owner']) != 2
                or not all(isinstance(v, str) and v for v in (*p['owner'], p['path']))):
            raise ValueError('Actual projection typed source geometry changed')
        # Some source-expression owners retain their true weight in their
        # typed expression rather than a synthetic .weight member.
        if p['current_weight'] is not None and p['current_weight'] != p['weight']:
            raise ValueError('Actual bound projection weight differs from its source')
    return dict(tokens=n, hidden=h, intermediate=i, rows_per_chunk=chunk,
        chunks=[[start, min(start + chunk, n)] for start in range(0, n, chunk)],
        projection_paths=[p['path'] for p in rows],
        forward_order=['gate', 'up', 'swiglu', 'down'],
        backward_order=['down', 'swiglu_pair', 'up', 'gate_accumulated_up'],
        activation_contract_none=True, original_replay_phase=False,
        parent_metadata_identity=identity(m))


def _add_tree(tree):
    if isinstance(tree, (tuple, list)):
        if len(tree) == 1 and tree[0] in ('input', 'attention', 'mlp'):
            return [tree[0]]
        if len(tree) == 3 and tree[0] == 'add':
            return _add_tree(tree[1]) + _add_tree(tree[2])
    raise ValueError('Residual source contains a different scalar/dropout/operation')


def dense_residual_relation(owner):
    if (owner.get('module'), owner.get('qualname')) != DECODER:
        raise ValueError('Different residual decoder caller')
    m = owner.get('actual_dense_residual')
    if not isinstance(m, dict) or m.get('schema') != 'ACTUAL_DENSE_EXACT_RESIDUAL_CALLER_V1':
        raise ValueError('Actual residual caller observation is absent')
    if (m['device_type'] != 'xla' or m['numerical_contract'] is not None
            or any(m[k] is not False for k in ('compiled_replay_selected',
                'compiled_residual_profile', 'residual_dropout', 'output_dropout', 'post_norm'))
            or m['block_contract'] != ['tt_finetune.runtime.dense_unscaled_rms_block', 'DenseUnscaledRMSBlockContract']
            or sorted(_add_tree(m['output_tree'])) != ['attention', 'input', 'mlp']
            or sorted(_add_tree(m['mlp_source_tree'])) != ['attention', 'input']
            or not any(canonical(t) == canonical(m['mlp_source_tree']) for t in m['output_tree'][1:])):
        raise ValueError('Residual selected a different caller/profile or shared tree')
    mlp = dense_gated_mlp_relation(dict(module=CLASS[0], qualname=CLASS[1], actual_dense_gated_mlp=m['mlp']))
    if m['tokens'] != mlp['tokens'] or m['hidden'] != mlp['hidden']:
        raise ValueError('Residual/MLP actual geometry mismatch')
    return dict(tokens=m['tokens'], hidden=m['hidden'],
        output_tree=m['output_tree'], mlp_source_tree=m['mlp_source_tree'],
        mlp_parent_metadata_identity=mlp['parent_metadata_identity'],
        shared_residual_rounding_and_arrival_order_remain_parent_obligations=True)


def dense_gated_mlp_selector_matches(owner, rule):
    if rule.get('family') != FAMILY:
        return False
    try:
        dense_gated_mlp_relation(owner)
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def dense_child_source_contexts(record, owners):
    """A full-table SW/ADD observation must match an actual Dense caller."""
    if not any(row['module'] in (original.SW, original.ADD)
            for row in record['implementation']['functions']):
        return []
    module, parameters = original.source555_child_constructor(record)
    rows = []
    for owner in owners:
        if module == original.SW and dense_gated_mlp_selector_matches(owner, dict(family=FAMILY)):
            relation = dense_gated_mlp_relation(owner)
            if (parameters['intermediate_features'] == relation['intermediate']
                    and parameters['tokens'] in [stop - start for start, stop in relation['chunks']]):
                rows.append(dict(owner_role=owner['role'], relation=relation))
        elif module == original.ADD and owner.get('actual_dense_residual') is not None:
            try:
                relation = dense_residual_relation(owner)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if (parameters['rows'], parameters['columns']) == (relation['tokens'], relation['hidden']):
                rows.append(dict(owner_role=owner['role'], relation=relation))
    return rows


def verify_dense_numerical_child(record, rule, *, owners, current_source_files):
    if rule.get('family') != PROGRAM:
        raise ValueError('Different Dense child numerical table authority')
    contexts = dense_child_source_contexts(record, owners)
    if not contexts:
        fail('NATIVE_OWNER_CAPABILITY_PENDING', 'No actual typed Dense caller for this SwiGLU/residual artifact')
    # Reuse the complete original validator with identical proof/status/source,
    # constructor, ports, layout and table checks. Only this explicitly reviewed
    # new family's dispatch name differs; the Source555 root gate is untouched.
    delegated = dict(rule, family=original.FAMILY)
    result = original.verify_source555_numerical_child(record, delegated,
        current_source_files=current_source_files)
    return dict(family=PROGRAM, source_child=result, actual_dense_callers=contexts,
        observation_identity=identity(record['observation']), artifact_sha256=record['artifact']['sha256'],
        full_actual_source_factory_tables_and_typed_ports_verified=True,
        enclosing_parent_and_instance_acceptance_NOT_granted=True)


def verify_dense_gated_mlp_composition(owners, rules, *, reviewed_python,
        census, reviewed_custom, current_source_files):
    selected = [o for o in owners if (o.get('module'), o.get('qualname')) == CLASS]
    if not selected:
        return None
    accepted = {identity(row['actual_owner']): row for row in reviewed_python['owners']}
    actual_custom = {(r['operation_id'], identity(r['observation']), r['artifact']['sha256']): r
        for r in census.get('used_operations', ())}
    tables = []
    for row in reviewed_custom:
        key = (row['operation_id'], row.get('observation_identity'), row.get('artifact_sha256'))
        for family in row['families']:
            if family.get('family') != PROGRAM:
                continue
            if key not in actual_custom:
                raise ValueError('Dense child family borrowed another typed observation/artifact')
            if family.get('full_actual_source_factory_tables_and_typed_ports_verified') is not True:
                raise ValueError('Dense child lacks full original typed/table validation')
            tables.append((actual_custom[key], family))
    mlps = []
    for owner in selected:
        relation = dense_gated_mlp_relation(owner)
        receipt = accepted.get(identity(owner))
        applicable = [r for r in rules if r.get('family') == FAMILY
            and r.get('status') == 'ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            and r.get('independent_numerical_evidence') and r.get('parameterized_source_proof')
            and r.get('Source_transport_is_independent_numerical_reference') is False
            and r.get('implementation_sources')
            and all(current_source_files.get(k) == v for k, v in r['implementation_sources'].items())
            and all(owner.get(k) == r.get(k) for k in ('module', 'qualname', 'class_source_sha256', 'implementation_mro'))]
        allowed = {r['id'] for r in applicable}
        if receipt is None or not allowed.intersection(receipt['matched_owner_families']):
            fail('NATIVE_OWNER_CAPABILITY_PENDING', 'Actual Dense MLP wrapper awaits reviewed source-family binding')
        projections = []
        for projection in owner['actual_dense_gated_mlp']['projections']:
            binding = dict(parent_metadata_identity=relation['parent_metadata_identity'],
                role=projection['role'], path=projection['path'])
            children = [o for o in owners if o.get('actual_dense_gated_projection_binding') == binding
                and [o.get('module'), o.get('qualname')] == projection['owner']]
            if len(children) != 1 or identity(children[0]) not in accepted:
                fail('NATIVE_OWNER_CAPABILITY_PENDING', 'Actual Dense MLP projection child is missing/ambiguous/unreviewed')
            projections.append(dict(role=projection['role'], path=projection['path'],
                matched_owner_families=accepted[identity(children[0])]['matched_owner_families']))
        operations = []
        for length in sorted({stop - start for start, stop in relation['chunks']}):
            for backward in (False, True):
                found = [f for r, f in tables if any(c['relation'].get('parent_metadata_identity')
                    == relation['parent_metadata_identity'] for c in f['actual_dense_callers'])
                    and f['source_child']['source_module'] == original.SW
                    and f['source_child']['constructor_parameters']['tokens'] == length
                    and f['source_child']['constructor_parameters']['backward'] is backward]
                if not found:
                    fail('NATIVE_OWNER_CAPABILITY_PENDING', 'Actual Dense MLP chunk lacks full forward/backward source tables')
                operations.extend(found)
        mlps.append(dict(owner_role=owner['role'], relation=relation,
            matched_family=sorted(allowed.intersection(receipt['matched_owner_families'])),
            projections=projections, numerical_children=operations))
    residuals = []
    for owner in owners:
        if owner.get('actual_dense_residual') is None:
            continue
        relation = dense_residual_relation(owner)
        if relation['mlp_parent_metadata_identity'] not in {r['relation']['parent_metadata_identity'] for r in mlps}:
            raise ValueError('Residual is not bound to the reviewed actual Dense MLP')
        found = [f for r, f in tables if f['source_child']['source_module'] == original.ADD
            and any(c['relation'] == relation for c in f['actual_dense_callers'])]
        if not found:
            fail('NATIVE_OWNER_CAPABILITY_PENDING', 'Actual Dense residual lacks full original source table')
        residuals.append(dict(actual_decoder_role=owner['role'], relation=relation, numerical_children=found))
    return dict(schema='REVIEWED_SOURCE555_DENSE_GATED_MLP_RESIDUAL_CHILDREN_V1',
        mlps=mlps, residuals=residuals, source555_original_root_filter_unchanged=True,
        projection_specific_composition_still_required=True,
        parent_attention_norm_optimizer_SourceNative_fullstate_CQ_capacity_lifecycle_NOT_granted=True,
        exact_physical_peak='UNKNOWN')
