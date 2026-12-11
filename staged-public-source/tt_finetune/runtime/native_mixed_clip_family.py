"""Join mixed logical clipping with separately reviewed raw publication.

14202 proved norm/coefficient/all named logical gradients, NOT physical padding.
This metadata-only composition never upgrades that failed whole-physical test.
Every selected instance still needs actual Source/Native full-word/CQ gates.
"""
import ast
from copy import deepcopy
import hashlib
import inspect
import json

from .native_owner_families import fail, identity, source_mixed_clip_relations

FAMILY = 'SOURCE_MIXED_LOGICAL_CLIP_COMPOSITION_V1'
LOGICAL_SCOPE = 'INDEPENDENT_LOGICAL_NORM_COEFFICIENT_AND_NAMED_GRADIENTS_ONLY'
IDENTITY_FAMILY = 'SOURCE_MIXED_DISABLED_CLIP_IDENTITY_V1'
IDENTITY_SCOPE = 'SOURCE_EXACT_DISABLED_RAW_GRADIENT_TUPLE_IDENTITY_ONLY'
REQUIRED_SOURCES = frozenset({
    'runtime/dense_mixed_lane_update.py', 'runtime/dense_typed_state.py',
    'runtime/dense_packed_state.py', 'runtime/packed_state.py',
    'kernels/optimizer_gradient_arena_planner.py',
})


def _pending(message):
    fail('NATIVE_OWNER_CAPABILITY_PENDING', message)


def mixed_clip_source_scope():
    """Actual AST partition; only an independently pinned review grants trust.

    Constructor/type validation and logical math stay source-exact. Publication
    routing is pinned separately from its raw-word numerical authority. A hash
    produced here is NOT self-qualification: the enclosing reviewed rule must
    already pin it with independent evidence and parameterized source proof.
    """
    from .dense_mixed_lane_update import MixedSourceTypedGradientClip, _validate_planes
    functions = {}
    import textwrap
    for name in ('__init__', '__call__', '_publish', 'provenance'):
        functions[name] = ast.parse(textwrap.dedent(inspect.getsource(getattr(MixedSourceTypedGradientClip, name)))).body[0]
    call = functions['__call__']
    assignments = {}
    for node in ast.walk(call):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assignments.setdefault(node.targets[0].id, []).append(node)
    names = ('logical_lanes', 'logical', 'norms', 'total', 'coefficient', 'scaled')
    if any(len(assignments.get(name, ())) != 1 for name in names):
        raise ValueError('Mixed clip logical AST scope is no longer represented')
    digest = lambda node: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    return dict(schema='MIXED_SOURCE_CLIP_AST_SCOPE_V1',
        logical_arithmetic_assignments={name: digest(assignments[name][0]) for name in names},
        fixed_composition_methods={name: digest(node) for name, node in functions.items()},
        actual_plane_validator=digest(ast.parse(textwrap.dedent(inspect.getsource(_validate_planes))).body[0]),
        HOST_mask_branch_is_NOT_device_publication_authority=True,
        source_AST_identity_is_NOT_independent_numerical_acceptance=True)


def verify_mixed_clip_composition(owners, rules, *, layout, source_result,
        census, reviewed_custom, current_source_files):
    selected = [owner for owner in owners if owner.get('role') == 'gradient_processing'
        and owner.get('module') == 'tt_finetune.runtime.dense_mixed_lane_update'
        and owner.get('qualname') == 'MixedSourceTypedGradientClip']
    if not selected:
        return None
    if len(selected) != 1:
        raise ValueError('Mixed source clipping has duplicate actual gradient owners')
    owner, = selected
    selector = owner.get('selector', {})
    live = owner.get('actual_live_clip_provenance')
    if not isinstance(live, dict) or live.get('maximum') != owner.get('actual_clipping_maximum'):
        raise ValueError('Mixed clipping requires its actual post-update live maximum')
    if (selector.get('contract') != 'SOURCE_ORDERED_MIXED_PRECISION_LOGICAL_CLIP_V1'
            or selector.get('clipping_enabled') is not (live.get('maximum') is not None)):
        raise ValueError('Mixed clipping selector differs from actual enabled/disabled owner')
    if (type(source_result.get('global_steps')) is not int or source_result['global_steps'] < 1
            or source_result.get('optimizer_tile_packed') is not True):
        _pending('Mixed clipping needs actual packed Source updates')
    disabled = live.get('maximum') is None
    family = IDENTITY_FAMILY if disabled else FAMILY
    reference_scope = IDENTITY_SCOPE if disabled else LOGICAL_SCOPE
    matches = [rule for rule in rules if rule.get('family') == family
        and rule.get('module') == owner['module'] and rule.get('qualname') == owner['qualname']
        and rule.get('selector') == selector
        and rule.get('status') == 'ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
    if len(matches) != 1:
        _pending('Mixed logical clipping lacks a unique separately reviewed arithmetic scope')
    rule, = matches
    if (not rule.get('independent_numerical_evidence') or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference') is not False
            or rule.get('independent_reference_scope') != reference_scope
            or rule.get('historical_14202_full_physical_result') != 'FAILED_UNWAIVED'):
        _pending('Mixed logical arithmetic evidence must not claim the failed physical scope')
    seals = rule.get('implementation_sources', {})
    if not REQUIRED_SOURCES <= set(seals) or any(current_source_files.get(name) != value for name, value in seals.items()):
        _pending('Mixed logical clip/typed packing implementation seals changed')
    if rule.get('mixed_clip_source_scope') != mixed_clip_source_scope():
        _pending('Mixed logical arithmetic or raw publication routing AST changed')
    # Never trust the pre-update construction report's None maximum.
    derived = deepcopy(source_result)
    derived['execution']['resident']['packing_audit']['dense_gradient_norm_contract'] = live
    manifest = layout['source_typed_optimizer_lanes']
    if disabled:
        # No logical norm or publisher is executed by the source early return.
        # Requiring a measured scalar order here would fabricate unused math.
        from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
        SerializedMixedLaneTerminalLayout(manifest)
        dtypes = [lane['dtype'] for lane in manifest['lanes']]
        order = live.get('source_norm_parameter_order')
        audit = derived['execution']['resident']['packing_audit']
        if (len(dtypes) != 2 or set(dtypes) != {'torch.bfloat16','torch.float32'}
                or live.get('original_dtypes') != dtypes
                or live.get('source_parameter_order') != manifest['source_global_parameter_order']
                or not isinstance(order, list) or len(order) != len(set(order))
                or set(order) != set(manifest['source_global_parameter_order'])
                or audit.get('dense_typed_optimizer_lanes') != manifest):
            raise ValueError('Disabled mixed identity lost original typed regions or parameter roster')
        relation = dict(contract='SOURCE_EXACT_DISABLED_RAW_GRADIENT_TUPLE_IDENTITY_V1',
            original_parameter_order_and_typed_region_bijection_verified=True,
            no_norm_coefficient_or_publication_executed=True,
            actual_Source_native_full_physical_state_gates_still_required=True)
    else:
        relation = source_mixed_clip_relations(derived, layout)
    if selector.get('actual_lane_dtypes') != [lane['dtype'] for lane in manifest['lanes']]:
        raise ValueError('Actual mixed clip lane selector differs from validated terminal owners')
    # One operation ID can legally have several typed SDK observations. Bind
    # each qualification to the actual observation AND immutable artifact; do
    # not let another variant with the same ID lend its family authority.
    reviewed = {}
    for record in reviewed_custom:
        key = (record['operation_id'], record.get('observation_identity'), record.get('artifact_sha256'))
        reviewed.setdefault(key, []).extend(record['families'])
    lanes = []
    for lane in manifest['lanes']:
        rows = lane['shape'][0] // 3
        regions = [[r['page_offset'], *r['physical_shape'], *r['logical_shape']]
                   for r in lane['regions'] if r['parameter_name'] is not None]
        dtype = lane['dtype']
        wanted = 'BF16_PHYSICAL_WORD_PUBLICATION_V1' if dtype == 'torch.bfloat16' else 'FP32_PHYSICAL_WORD_PUBLICATION_V1'
        module = ('tt_finetune.kernels.tt_lang_physical_state_merge' if dtype == 'torch.bfloat16'
                  else 'tt_finetune.kernels.tt_lang_fp32_physical_state_merge')
        plan_type = module + ('.PhysicalStateMergePlan' if dtype == 'torch.bfloat16' else '.FP32PhysicalStateMergePlan')
        publishers = []
        if live['maximum'] is not None:
            for operation in census['used_operations']:
                key = (operation['operation_id'], identity(operation['observation']), operation['artifact']['sha256'])
                reviewed_here = [item for item in reviewed.get(key, ())
                    if item.get('family') == wanted
                    and item.get('original_constructor_and_raw_NoC_source_verified') is True]
                if not reviewed_here or not operation.get('used_generic_indices'):
                    continue
                for plan in operation['implementation']['constructor_plans']:
                    if (plan.get('type') == plan_type and plan.get('existing_constructor_validation_passed') is True
                            and plan.get('fields') == dict(rows=rows, regions=regions)):
                        publishers.append(operation['operation_id'])
            if not publishers:
                _pending('Mixed clip lane lacks its actual separately qualified full one-plane raw publisher: ' + dtype)
        lanes.append(dict(lane=lane['lane'], dtype=dtype, parameter_names=lane['parameter_names'],
            actual_gradient_rows=rows, actual_logical_regions=regions,
            raw_publication_operations=sorted(set(publishers))))
    return dict(schema='REVIEWED_SOURCE_MIXED_LOGICAL_CLIP_COMPOSITION_V1',
        matched_owner_family=rule['id'], actual_live_maximum=live['maximum'],
        disabled_is_original_raw_passthrough=live['maximum'] is None,
        original_logical_order_and_typed_regions=relation, lanes=lanes,
        independent_reference_scope=reference_scope,
        actual_typed_observation_and_artifact_qualification_bound=True,
        historical_14202_full_physical_failure_UNWAIVED=True,
        raw_publication_has_separate_independent_family_authority=True,
        actual_Source_native_full_physical_words_loss_CQ_ownership_still_required=True,
        whole_model_optimizer_lifecycle_or_physical_peak_acceptance=False,
        model_names_R_B_S_and_parameter_count_are_NOT_admission_bounds=True)
