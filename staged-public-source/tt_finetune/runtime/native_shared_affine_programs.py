"""Actual Source228/229/557 shared callers and original complete child tables.

Metadata only. Every program still needs reviewed independent evidence, exact
current generators, actual used Source coverage and full Native instance gates.
No new execution, numerical algorithm, model selector or authority activation.
"""
from dataclasses import fields, is_dataclass
from functools import lru_cache
from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import struct
import tempfile

from .native_owner_families import canonical, identity, implementation_descriptor, sha, fail
from .native_frozen_profile_programs import operation_entry, reviewed
from .native_source555_projection_family import _normalized_implementation
from .native_used_owner_census import artifact_programs

ATTENTION = 'ORIGINAL_SOURCE228_557_SHARED_CANONICAL_ATTENTION_TABLES_V1'
WORDS = 'ORIGINAL_SOURCE228_557_SHARED_INTERLEAVED_WORD_TABLES_V1'
RESIDUAL = 'ORIGINAL_SOURCE228_557_SHARED_ORDERED_RESIDUAL_TABLES_V1'
MODULES = {
    ATTENTION: ('tt_lang_two_axis_native_forward', 'tt_lang_two_axis_native_backward',
        'tt_lang_two_axis_canonical_backward', 'tt_lang_two_axis_canonical_score'),
    WORDS: ('tt_lang_dense_column_transport', 'tt_lang_dense_column_permutation', 'tt_lang_fused_qkv_words'),
    RESIDUAL: ('tt_lang_exact_residual_add',),
}
PREFIX = 'tt_finetune.kernels.'
SCHEMA = 'ACTUAL_SOURCE228_SHARED_AFFINE_POST_UPDATE_V1'
_LOGS = {}


def _need(value, message):
    if not value:
        raise ValueError(message)


def _kind(value):
    return [type(value).__module__, type(value).__qualname__]


def _tensor(value):
    return dict(shape=list(value.shape), dtype=str(value.dtype), device_type=value.device.type,
        requires_grad=value.requires_grad)


def source_shared_program_metadata(layer):
    """Read existing actual owner/plan identities; never instantiate an owner."""
    from .native_owner_families import _metadata
    a = layer.eager_attention; core = a.owner; rope = a.position
    transports = {}
    for role in ('query', 'kv'):
        value = getattr(a, role + '_transport', None)
        if value is not None:
            transports[role] = dict(geometry=_metadata(value.geometry), tokens=value.tokens,
                pad=_metadata(value.pad_plan), unpad=_metadata(value.unpad_plan), device_type=value.device.type)
    qkv = getattr(layer, '_fused_qkv_words', None)
    return dict(schema='ACTUAL_SHARED_CANONICAL_AND_WORD_PLANS_V1',
        core=_kind(core), geometry=_metadata(core.geometry),
        plans=dict(forward=_metadata(core.forward_plan), row_correction=_metadata(core.correction_plan),
            **{phase: _metadata(plan) for phase, plan in core.backward_plans.items()}),
        device_type=core.device.type, compact_context_absent=getattr(core, 'batch_attention_context', None) is None,
        pending_absent=core.pending is None, complete_output_rows=core._schedule_complete_heads,
        ordered_additive=core.ordered_additive,
        wrapper_contract_is_layer=a.contract is layer.attention_execution_contract,
        wrapper_mask_is_layer=a.mask_contract is layer.attention_mask_contract,
        core_contract_is_wrapper=core.contract is a.contract,
        core_mask_is_wrapper=core.mask_contract is a.mask_contract,
        rope=dict(owner=_kind(rope), batch=rope.batch_size, sequence=rope.sequence,
            physical_dimension=rope.head_dimension, rotary_dimension=rope.rotary_dimension,
            split_prefix_tail=rope.split_prefix_tail, order=list(rope.order),
            tables=[_tensor(value) for value in rope.tensors], provenance=rope.provenance()),
        transports=transports,
        qkv=None if qkv is None else dict(owner=_kind(qkv), plan=_metadata(qkv.plan),
            same_layout=qkv.layout is layer.layout, same_projection=qkv.projection is layer.projections['qkv'],
            provenance=qkv.provenance()),
        fused_qkv_word_transport_enabled=getattr(layer, 'fused_qkv_word_transport_enabled', False),
        source_layout=_metadata(layer.layout), metadata_is_NOT_physical_or_numerical_acceptance=True)


def _decode(document):
    """Exact dataclass constructors only, with complete field rosters."""
    from .dense_two_axis_eager_attention import TwoAxisEagerPlan
    from .dense_qkv import FusedQKVLayout
    from .dense_head_geometry import DenseHeadGeometry
    from ..kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
    from ..kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
    from ..kernels.tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan
    from ..kernels.tt_lang_two_axis_canonical_score import (CanonicalScorePhases, CanonicalScoreForwardPlan,
        CanonicalScoreCorrectionPlan, CanonicalScoreBackwardPlan)
    from ..kernels.tt_lang_two_axis_output_schedule import (OutputNativeForward, OutputNativeBackward,
        OutputCanonicalBackward, OutputScoreForward, OutputScoreCorrection, OutputScoreBackward)
    from ..kernels.tt_lang_dense_column_transport import DenseColumnTransportPlan
    from ..kernels.tt_lang_fused_qkv_words import QKVWordPlan
    classes = (TwoAxisEagerPlan, FusedQKVLayout, DenseHeadGeometry, NativeLoopForwardPlan,
        NativeLoopBackwardPlan, CanonicalFP32BackwardPlan, CanonicalScorePhases, CanonicalScoreForwardPlan,
        CanonicalScoreCorrectionPlan, CanonicalScoreBackwardPlan, OutputNativeForward, OutputNativeBackward,
        OutputCanonicalBackward, OutputScoreForward, OutputScoreCorrection, OutputScoreBackward,
        DenseColumnTransportPlan, QKVWordPlan)
    names = {cls.__module__ + '.' + cls.__qualname__: cls for cls in classes}
    def decode(value):
        if isinstance(value, list):
            return tuple(decode(item) for item in value)
        if not isinstance(value, dict):
            return value
        if set(value) == {'ieee754_binary64'}:
            return struct.unpack('>d', bytes.fromhex(value['ieee754_binary64']))[0]
        if set(value) == {'torch_dtype'}:
            import torch
            _need(value['torch_dtype'] in ('torch.float32', 'torch.bfloat16'), 'Unsupported actual shared plan dtype')
            return {'torch.float32': torch.float32, 'torch.bfloat16': torch.bfloat16}[value['torch_dtype']]
        cls = names.get(value.get('type'))
        _need(cls is not None and set(value) == {'type', 'fields'}
            and set(value['fields']) == {field.name for field in fields(cls)},
            'Actual shared child changed its exact typed constructor/field roster')
        return cls(**{key: decode(item) for key, item in value['fields'].items()})
    return decode(document)


def shared_layer_relation(layer):
    """Bind real B/S/H, selected scalar/mask order and each position crossing."""
    a = layer['attention']; m = a['program_metadata']; b, s, h = [layer[key] for key in ('batch', 'sequence', 'hidden')]
    q, k, d = a['query_heads'], a['kv_heads'], a['logical_dimension']
    _need(m['schema'] == 'ACTUAL_SHARED_CANONICAL_AND_WORD_PLANS_V1'
        and all(type(v) is int and v > 0 for v in (b, s, h, q, k, d))
        and s % 32 == 0 and h == q * d and q == k and layer['rows'] == b * s,
        'Actual shared MHA B/S/H/logical head geometry changed')
    _need(m['core'] == ['tt_finetune.runtime.dense_two_axis_canonical_eager_attention', 'CanonicalTwoAxisEagerAttention']
        and m['device_type'] == 'xla' and m['compact_context_absent'] is True
        and m['pending_absent'] is True and m['complete_output_rows'] is True,
        'Original shared canonical authority needs the actual completed noncompact core')
    _need(all(m.get(key) is True for key in ('wrapper_contract_is_layer', 'wrapper_mask_is_layer',
        'core_contract_is_wrapper', 'core_mask_is_wrapper')), 'Actual shared source caller/bridge/core identity changed')
    g = _decode(m['geometry']); physical = (d + 31) // 32 * 32
    _need((g.batch_size, g.heads, g.tokens, g.dimension) == (b, q, s, physical)
        and g.causal is True, 'Canonical core physical B/S/head geometry changed')
    contract = a['contract']; mask = a['mask']; position = a['position']; rope = m['rope']
    divisor = struct.unpack('<f', struct.pack('<f', d ** .5))[0]
    _need(contract['algorithm'] == 'eager' and contract['query_scale_operations'] == []
        and contract['query_scale_phases'] == [] and contract['score_scale'] == 1. / divisor
        and contract['score_scale_operations'] == [['div', divisor, 'torch.float32']]
        and all(contract[key] == 'torch.float32' for key in ('score_operand_dtype', 'score_output_dtype', 'softmax_input_dtype', 'softmax_output_dtype'))
        and contract['probability_dtype'] == 'torch.bfloat16'
        and contract.get('eager_mask') == mask,
        'Actual shared score/softmax/BF16 probability or logical-D scale changed')
    _need(mask['kind'] in ('causal', 'causal_local') and mask['table_tokens'] == s
        and mask['window'] == g.window and mask['mask_fill'] == g.mask_fill
        and mask.get('clamp_min') is None,
        'Actual shared source causal/local mask grammar changed')
    _need(position['contract'] == 'actual_interleaved_bf16_input_fp32_table_caller_v1'
        and (position['observed_tokens'], position['head_dimension'], position['query_heads'], position['kv_heads']) == (s, d, q, k)
        and rope['owner'] == ['tt_finetune.runtime.dense_interleaved_rope', 'DenseInterleavedMixedRope']
        and (rope['batch'], rope['sequence'], rope['physical_dimension']) == (b, s, physical)
        and rope['rotary_dimension'] == position['rotary_dimension']
        and rope['split_prefix_tail'] == position['split_prefix_tail'],
        'Actual interleaved position owner/table caller changed')
    r = rope['rotary_dimension']
    _need(type(r) is int and 0 < r <= d and r % 2 == 0
        and rope['order'] == [c ^ 1 if c < r else c for c in range(physical)]
        and (rope['split_prefix_tail'] or r == d), 'Interleaved pair/prefix grammar changed')
    expected_tables = [([1, 1, s, physical], 'torch.float32')] * 2 + [([1, 1, 1, physical], 'torch.bool')] * 3
    _need([(row['shape'], row['dtype']) for row in rope['tables']] == expected_tables
        and all(row['device_type'] == 'xla' and row['requires_grad'] is False for row in rope['tables']),
        'Actual frozen expanded rotary table or Boolean slice-root precision changed')
    from ..kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
    from ..kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
    from ..kernels.tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan
    from ..kernels.tt_lang_two_axis_output_schedule import output_scheduled_plan
    if m['ordered_additive']:
        from ..kernels.tt_lang_two_axis_canonical_score import (CanonicalScorePhases, CanonicalScoreForwardPlan,
            CanonicalScoreCorrectionPlan, CanonicalScoreBackwardPlan)
        _need(mask['score_mask_operation'] == 'additive' and isinstance(mask['producer_sha256'], str)
            and len(mask['producer_sha256']) == 64 and mask['mask_after_phase'] == 0
            and mask['mask_dtype'] == 'torch.bfloat16', 'Actual original mask-before-FP32-divide source contract changed')
        import torch
        phases = CanonicalScorePhases(tuple((op, scalar, torch.float32) for op, scalar, dtype in contract['score_scale_operations']
            if dtype == 'torch.float32'), mask['mask_after_phase'])
        _need(len(phases.operations) == len(contract['score_scale_operations']), 'Shared scalar phase dtype changed')
        expected = dict(forward=CanonicalScoreForwardPlan(g, phases),
            row_correction=CanonicalScoreCorrectionPlan(g, 'row_correction', phases),
            **{phase: CanonicalScoreBackwardPlan(g, phase, phases) for phase in ('dq', 'dkdv')})
    else:
        _need(mask.get('score_mask_operation', 'where') == 'where' and mask.get('producer_sha256') is None
            and mask.get('mask_after_phase') is None and contract['score_scale_operations'] == []
            and contract['score_scale'] == 1., 'Nonadditive shared source scalar contract changed')
        expected = dict(forward=NativeLoopForwardPlan(g), row_correction=NativeLoopBackwardPlan(g, 'row_correction'),
            **{phase: CanonicalFP32BackwardPlan(g, phase) for phase in ('dq', 'dkdv')})
    actual = {phase: _decode(doc) for phase, doc in m['plans'].items()}
    _need(set(actual) == set(expected) and all(actual[phase] == output_scheduled_plan(value)
        and type(actual[phase]) is type(output_scheduled_plan(value)) for phase, value in expected.items()),
        'Actual canonical forward/row/dQ/dKdV typed plans or complete-row schedule changed')
    return dict(batch=b, sequence=s, hidden=h, query_heads=q, logical_dimension=d,
        physical_dimension=physical, rotary_dimension=r, context_identity=identity(m))


def _candidates(contexts, family):
    from .native_owner_families import _metadata
    from ..kernels.tt_lang_dense_column_transport import plan_dense_column_transport
    from .dense_head_geometry import DenseHeadGeometry
    for context in contexts:
        _need(context['schema'] == SCHEMA and context['origin'] == 'LIVE_SOURCE_POST_UPDATE_METADATA', 'Shared source context is not actual live metadata')
        for layer in context['layers']:
            relation = shared_layer_relation(layer); m = layer['attention']['program_metadata']; rope = m['rope']
            if family == ATTENTION:
                for phase, doc in m['plans'].items():
                    yield dict(kind='attention', phase=phase, plan=doc), relation
            elif family == WORDS:
                for role, transport in m['transports'].items():
                    _need(role in ('query', 'kv') and transport['device_type'] == 'xla'
                        and transport['tokens'] == relation['batch'] * relation['sequence'], 'Actual pad/unpad source caller changed')
                    g = _decode(transport['geometry'])
                    _need(g == DenseHeadGeometry.tiled(heads=relation['query_heads'], logical_dimension=relation['logical_dimension'])
                        and g.logical_dimension != g.physical_dimension, 'Actual per-head logical/physical padding changed')
                    for phase, source, order in (('pad', g.logical_columns, g.pad_order), ('unpad', g.physical_columns, g.unpad_order)):
                        plan = plan_dense_column_transport(rows=transport['tokens'], source_columns=source, order=order)
                        _need(_decode(transport[phase]) == plan, 'Actual per-head zero-word mapping changed')
                        yield dict(kind='transport', role=role, phase=phase, plan=_metadata(plan)), relation
                if relation['physical_dimension'] != relation['logical_dimension']:
                    _need(set(m['transports']) == {'query', 'kv'}, 'Padded shared caller omits real query/key transport')
                else:
                    _need(not m['transports'], 'Aligned shared caller unexpectedly inserts padding')
                yield dict(kind='permutation', rows=relation['batch'] * relation['query_heads'] * relation['sequence'],
                    columns=relation['physical_dimension'], order=rope['order']), relation
                if m['qkv'] is not None:
                    qkv = m['qkv']; p = _decode(qkv['plan'])
                    _need(qkv['owner'] == ['tt_finetune.runtime.dense_fused_qkv_words', 'FusedQKVWords']
                        and qkv['same_layout'] is True and qkv['same_projection'] is True
                        and _metadata(p.layout) == m['source_layout'] and p.batch == relation['batch']
                        and p.sequence == relation['sequence'] and p.layout.query_heads == p.layout.kv_heads == relation['query_heads']
                        and p.layout.head_dimension == relation['logical_dimension'], 'Actual fused QKV word-layout owner changed')
                    for phase in ('split', 'join'):
                        yield dict(kind='qkv', phase=phase, plan=qkv['plan']), relation
                _need((m['qkv'] is not None) == bool(m['fused_qkv_word_transport_enabled']
                    and relation['logical_dimension'] % 32 == 0),
                    'Actual aligned shared fused-QKV word owner was omitted or invented')
            elif family == RESIDUAL:
                # Shared output and input-adjoint residuals keep exact tree/operand order.
                f = layer['block']['fields']
                _need(f['parallel'] is True and f['attention_norm'] == f['mlp_norm'] == 'input'
                    and f['mlp_source_tree'] == ['input'] and f['dropout_sites'] == [], 'Shared residual source topology changed')
                def leaves(tree):
                    if tree in (['input'], ['attention'], ['mlp']): return list(tree)
                    _need(isinstance(tree, list) and len(tree) == 3 and tree[0] == 'add', 'Shared ordered residual tree changed')
                    return leaves(tree[1]) + leaves(tree[2])
                _need(sorted(leaves(f['output_tree'])) == ['attention', 'input', 'mlp'], 'Shared output residual leaves changed')
                yield dict(kind='residual', rows=layer['rows'], columns=layer['hidden'], output_tree=f['output_tree'],
                    backward_tree=['add', ['gradient'], ['normalized_shared_arrivals']]), relation
                yield dict(kind='residual', rows=relation['batch'] * relation['query_heads'] * relation['sequence'],
                    columns=relation['physical_dimension'], output_tree='original_interleaved_pair_then_product_then_optional_prefix',
                    backward_tree='unchanged_source228_individual_BF16_product_casts'), relation


def _operation(spec):
    import torch
    kind = spec['kind']; phase = spec.get('phase'); p = _decode(spec['plan']) if 'plan' in spec else None
    if kind == 'attention':
        if phase == 'forward':
            from ..kernels.tt_lang_two_axis_native_forward import build_native_loop_forward
            op = build_native_loop_forward(p); shapes = [list(p.vector_shape)] * 4 + [list(p.statistics_shape)] * 2
            dtypes = ['f32', 'f32', 'bf16', 'bf16', 'f32', 'f32']; roles = ['in'] * 3 + ['out'] * 3
        else:
            if phase == 'row_correction':
                from ..kernels.tt_lang_two_axis_native_backward import build_native_loop_backward
                op = build_native_loop_backward(p)
            else:
                from ..kernels.tt_lang_two_axis_canonical_score import CanonicalScoreBackwardPlan, build_canonical_score_backward
                from ..kernels.tt_lang_two_axis_canonical_backward import build_canonical_backward
                op = (build_canonical_score_backward if isinstance(p, CanonicalScoreBackwardPlan) else build_canonical_backward)(p)
            v, st = list(p.vector_shape), list(p.statistics_shape)
            shapes = [v] * 4 + [st] * 2 + ([] if phase == 'row_correction' else [st]) + ([st] if phase == 'row_correction' else [v] if phase == 'dq' else [v, v])
            dtypes = ['f32', 'f32', 'bf16', 'bf16', 'f32', 'f32'] + ([] if phase == 'row_correction' else ['f32']) + (['f32'] if phase != 'dkdv' else ['f32', 'bf16'])
            roles = list(p.arg_roles)
        table = dict(format_version=4, external_num_tensors=len(roles), num_tensors=len(roles), programs=[p.program()], internal_tensors=[])
    elif kind == 'qkv':
        from ..kernels.tt_lang_fused_qkv_words import build_qkv_word_operation
        op = build_qkv_word_operation(p, phase)
        shapes = ([list(p.fused_shape)] + [list(v) for v in p.head_shapes] if phase == 'split'
            else [list(v) for v in p.head_shapes] + [list(p.fused_shape)])
        roles = ['in'] + ['out'] * 3 if phase == 'split' else ['in'] * 3 + ['out']; dtypes = ['bf16'] * 4
        table = dict(format_version=4, external_num_tensors=4, num_tensors=4, programs=[p.program(phase)], internal_tensors=[])
    elif kind == 'transport':
        from ..kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
        op = build_tt_lang_dense_column_transport(rows=p.rows, source_columns=p.source_columns, order=p.order,
            source_rows=p.source_rows, row_start=p.row_start)
        shapes = [[p.source_rows, p.source_columns], [p.rows, p.output_columns]]; dtypes = ['bf16'] * 2; roles = ['in', 'out']; table = None
    elif kind == 'permutation':
        from ..kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
        op = build_tt_lang_dense_column_permutation(rows=spec['rows'], columns=spec['columns'], order=tuple(spec['order']), dtype=torch.bfloat16)
        shapes = [[spec['rows'], spec['columns']]] * 2; dtypes = ['bf16'] * 2; roles = ['in', 'out']; table = None
    elif kind == 'residual':
        from ..kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
        op = build_tt_lang_exact_residual_add(rows=spec['rows'], columns=spec['columns'])
        shapes = [[spec['rows'], spec['columns']]] * 3; dtypes = ['bf16'] * 3; roles = ['in', 'in', 'out']; table = None
    else:
        raise ValueError('Unknown shared original child kind')
    return op, shapes, dtypes, roles, table


@lru_cache(maxsize=128)
def _render(spec_json):
    """Same original device-less SDK renderer; private mutable compile caches."""
    from .native_source555_children_family import _no_client, _isolated_function
    _no_client()
    memory = {line.split(':', 1)[0]: int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    _need(memory['MemAvailable'] >= 10 * 1024 ** 3, 'HOST metadata needs10GiB headroom')
    from tt_torch import tt_lang as sdk
    op, shapes, dtypes, roles, _ = _operation(json.loads(spec_json)); entry = operation_entry(op)
    private = sdk.OperationEntry(operation_id=entry.operation_id, version_tag=entry.version_tag,
        arg_roles=entry.arg_roles, impl=_isolated_function(entry.impl))
    before = dict(sdk._RESOLVED_ARTIFACT_CACHE)
    args = sdk._make_deviceless_ttnn_args(shapes, dtypes, [''] * len(roles))
    with tempfile.NamedTemporaryFile(mode='w+', prefix='tt-finetune-shared-child-', suffix='.log', delete=False) as log:
        try:
            with redirect_stdout(log), redirect_stderr(log):
                result = json.loads(sdk._serialize_compiled_operation(sdk._drive_ttl_compile(private, args)))
        finally:
            log.flush(); os.fsync(log.fileno()); _LOGS[spec_json] = dict(path=log.name, sha256=sha(log.name))
    _need(sdk._RESOLVED_ARTIFACT_CACHE == before, 'Shared metadata renderer mutated the Source resolver cache')
    _no_client()
    return result


def verify_table(record, expected, shapes, dtypes, roles):
    """Complete original CPP/CB/core/NoC/config/port table comparison."""
    observation = record['observation']; ports = observation['ports']; attrs = observation['attributes']
    _need(record['arg_roles'] == roles and attrs.get('arg_roles') == ','.join(roles)
        and attrs.get('kernel_id') == record['operation_id'] and attrs.get('version_tag') == record['version_tag']
        and set(attrs) <= {'arg_roles', 'kernel_id', 'version_tag', 'shard_spec'} and attrs.get('shard_spec', '') == ''
        and [p['shape'] for p in ports] == shapes and [p['dtype'] for p in ports] == dtypes,
        'Actual shared child complete typed roles/shape/precision/sharding changed')
    item = record['artifact']; _need(sha(item['path']) == item['sha256'], 'Actual shared artifact changed')
    actual = json.loads(Path(item['path']).read_text()); metadata = actual.get('operand_metadata')
    _need(isinstance(metadata, dict) and metadata.get('shapes') == shapes and metadata.get('dtypes') == dtypes
        and metadata.get('arg_roles') == ','.join(roles) and metadata.get('mesh_shape') == [1, 1]
        and metadata.get('shard_spec') in (None, ''), 'Actual shared artifact typed operand metadata changed')
    typed = [dict(shape=shape, dtype='Float32' if dtype == 'f32' else 'BFloat16', memory='DRAM')
        for shape, dtype in zip(shapes, dtypes, strict=True)]
    _need(artifact_programs(actual, typed) == artifact_programs(expected, typed),
        'Shared complete original CPP/CB/core/NoC/config/operand tables changed')
    _need(bool(record.get('used_generic_indices')), 'Constructed shared child is not actual Source execution')


def shared_projection_group_relation(layer):
    """Recompute ONLY static source constructor expectations from typed metadata."""
    from types import SimpleNamespace
    import torch
    from .dense_shared_affine_profile import shared_input_projection_group, shared_output_gradient_group
    from .native_owner_families import _metadata
    rows = {row['role']: row for row in layer['projections']}
    _need(set(rows) == {'qkv', 'o', 'mlp_up', 'mlp_down'} and len(layer['projections']) == 4,
        'Shared projection source role roster changed')
    derived = {}
    for role, row in rows.items():
        meta = row['metadata']; roots = meta['source_roots']
        def tensor(name):
            value = roots[name]
            if value is None: return None
            _need(value['dtype'] == 'torch.bfloat16', 'Shared source group root dtype changed')
            return torch.empty(tuple(value['shape']), dtype=torch.bfloat16, device='meta')
        # These are typed metadata tensors, never model values/device operands.
        derived[role] = SimpleNamespace(role=role, path=row['path'], weight_out_in=tensor('weight'),
            lora_a=tensor('a'), lora_b=tensor('b'), bias=tensor('bias'),
            logical_rank=meta['logical_rank'], lora_scale=meta['scale'])
    view = SimpleNamespace(projection=lambda role: derived[role])
    forward = shared_input_projection_group(view, layer['rows'], batch_size=layer['batch'])
    backward = shared_output_gradient_group(view, layer['rows'], batch_size=layer['batch'])
    _need(canonical(_metadata(forward)) == canonical(layer['input_group'])
        and canonical(_metadata(backward)) == canonical(layer['output_group']),
        'Actual shared input/output source widths, compiler phases or ordered group changed')
    for member in forward['members']:
        p = rows[member['role']]['metadata']
        _need(p['reference_forward_input_group'] == [member['reference_base_columns'], member['reference_rank_columns']]
            and [p['reference_base_width'], p['reference_rank_width']] == p['reference_forward_input_group'],
            'Actual common normalized-input projections lost original selected source widths')
    for member in backward['members']:
        _need(rows[member['role']]['metadata']['reference_input_gradient_columns'] ==
            member.get('base_gradient_reference_columns', backward['physical_reference_columns']),
            'Actual common O/down input-adjoint source width changed')
    return dict(forward=forward, backward=backward,
        derived_from_actual_typed_metadata_only=True, no_model_values_or_device_operations=True)


def verify_shared_program(record, rule, *, current_source_files, parent_contexts):
    family = rule.get('family')
    if family not in MODULES or not reviewed(rule, current_source_files):
        fail('NATIVE_OWNER_CAPABILITY_PENDING', 'Shared typed tables need explicitly reviewed independent authority')
    from .native_source555_children_family import _no_client, sdk_metadata_dependencies
    from .native_streamed_attention_family import sdk_cpp_dependencies
    _no_client()
    _need(rule.get('sdk_metadata_dependencies') == sdk_metadata_dependencies(), 'Qualified shared SDK serializer changed')
    _need(rule.get('sdk_cpp_dependencies') == sdk_cpp_dependencies(), 'Qualified shared compute/NoC header dependency changed')
    impl = record['implementation']; seals = rule['implementation_sources']
    _need(all(seals.get(key) == value for key, value in impl['source_files'].items()), 'Shared factory complete source closure changed')
    import tt_finetune
    root = Path(tt_finetune.__file__).resolve().parent; matched = {}
    for spec, relation in _candidates(parent_contexts, family):
        op, shapes, dtypes, roles, table = _operation(spec); entry = operation_entry(op)
        if (entry.operation_id, entry.version_tag) != (record['operation_id'], record['version_tag']):
            continue
        _need(_normalized_implementation(impl) == _normalized_implementation(implementation_descriptor(entry, root)),
            'Actual shared original factory closure/semantic constants changed')
        # The SAME kernel legitimately serves Q and K, several layers and
        # multiple ordered residual sites. Keep all caller roles; uniqueness
        # is the numerical constructor/typed table, never a wrapper label.
        constructor = {key: value for key, value in spec.items()
            if key not in ('role', 'output_tree', 'backward_tree')}
        key = identity(dict(constructor=constructor, shapes=shapes, dtypes=dtypes))
        if key not in matched:
            matched[key] = (spec, relation, shapes, dtypes, roles, table, [])
        matched[key][-1].append(dict(spec=spec, relation=relation))
    _need(len(matched) == 1, 'Actual shared operation needs one exact selected typed plan/caller identity')
    spec, relation, shapes, dtypes, roles, table, callers = next(iter(matched.values()))
    rendered = table is None
    if rendered:
        table = _render(canonical(spec).decode())
    verify_table(record, table, shapes, dtypes, roles)
    result = dict(family=family, actual_constructor=spec, caller=relation, operation_id=record['operation_id'],
        actual_source_callers=callers,
        full_actual_source_factory_tables_and_typed_ports_verified=True,
        observation_identity=identity(record['observation']), artifact_sha256=record['artifact']['sha256'],
        complete_original_program_and_typed_ports_verified=True,
        source_native_transport_is_NOT_independent_reference=True)
    if rendered:
        # Raw pin stays in the child receipt. Only the existing, strictly
        # validated diagnostic namespace is normalized for semantic identity.
        result['metadata_compile_log'] = _LOGS[canonical(spec).decode()]
    return result
