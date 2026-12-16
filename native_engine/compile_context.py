"""Original Source compiler-option scope, relocated from control154.

The frozen historical controller remains evidence. This is its same option
binding implementation for the callable engine, with no model-name selection.
The complete default profile is an integration candidate until its affected
Source/Native contracts are verified; installed accepted prefixes are intact.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path


FROZEN_POSITION_POLICY = 'ORIGINAL_AFFINE_FROZEN_POSITION_SDK_DEFAULT_V1'
PAGED_PROJECTION_SCALE_FIELD = 'original_paged_projection_unit_scale'
PLAIN_BATCHED_PROJECTION_SCALE_FIELD = 'original_plain_batched_projection_unit_scale'
_frozen_position_scope = ContextVar('original_frozen_position_compiler_scope', default=None)


def uses_outer_options_for_affine_frozen_position(descriptor):
    """Keep the outer compiler context for unpadded affine partial RoPE."""
    if not descriptor:
        return False
    rope = descriptor.get('rope') or {}
    rotary = rope.get('rotary_dimension')
    head = descriptor.get('head_dimension')
    return (descriptor.get('dtype') == 'bfloat16'
            and descriptor.get('block_norm_placement') == 'sequential_pre_norm'
            and descriptor.get('norm_kind') == 'layer_norm'
            and descriptor.get('qkv_projection_layout') == 'separate'
            and descriptor.get('mlp_kind') == 'swiglu'
            and descriptor.get('mlp_activation') == 'silu'
            and descriptor.get('gate_up_layout') == 'separate'
            and type(descriptor.get('attention_heads')) is int
            and descriptor.get('attention_heads') == descriptor.get('kv_heads')
            and descriptor.get('attention_qk_norm') is None
            and descriptor.get('attention_window') is None
            and not descriptor.get('local_attention_layers') and not descriptor.get('moe')
            and rope.get('kind') == 'standard'
            and type(head) is int and head > 0 and head % 32 == 0
            and type(rotary) is int and 0 < rotary < min(head, 32) and rotary % 2 == 0)


@contextmanager
def original_frozen_position_options(descriptor):
    """Apply the established SDK default scope for padded affine partial RoPE."""
    scope = _frozen_position_scope.get()
    if scope is None or uses_outer_options_for_affine_frozen_position(descriptor):
        yield
    else:
        with scope():
            yield


@contextmanager
def bound_options(backend, expected, calls):
    original = backend.set_custom_compile_options
    expected = dict(expected)
    assert expected.get('enable_trace', False) is False
    def select(requested):
        selected = dict(requested)
        for key, value in expected.items():
            assert key not in selected or (type(selected[key]) is type(value) and selected[key] == value), ('QUALIFIED_OPTION_CONFLICT', key)
            selected[key] = value
        assert selected.get('enable_trace', False) is False
        calls.append(dict(requested=dict(requested), selected=selected))
        return original(selected)

    @contextmanager
    def frozen_position_defaults():
        if not calls:
            raise ValueError('Frozen position preparation requires active Source compiler options')
        prior = calls[-1]
        option = 'enable_const_eval_on_cpu'
        if option in prior['requested'] or option not in prior['selected']:
            yield
            return
        selected = dict(prior['selected'])
        # The original frozen producer inherits the SDK default for this option.
        # Remove only the canonical engine's outer override for this compile.
        del selected[option]
        original(selected)
        calls.append(dict(requested=prior['requested'], selected=selected,
                          scope='ORIGINAL_FROZEN_POSITION_PREPARATION'))
        try:
            yield
        finally:
            original(prior['selected'])
            calls.append(dict(requested=prior['requested'], selected=prior['selected'],
                              scope='RESTORE_SOURCE_COMPILER_OPTIONS'))

    scope_token = _frozen_position_scope.set(frozen_position_defaults)
    backend.set_custom_compile_options = select
    try:
        yield
    finally:
        backend.set_custom_compile_options = original
        _frozen_position_scope.reset(scope_token)


def uses_original_canonical_bf16_output_rows(geometry, descriptor):
    """Select the witnessed additive BF16 owner of a fused parallel decoder."""
    if not geometry or geometry["B"] != 1 or geometry["S"] % 32 or not descriptor:
        return False
    required = dict(dtype="bfloat16", block_norm_placement="parallel_pre_norm",
                    norm_kind="layer_norm", attention_kind="mha",
                    qkv_projection_layout="fused_linear", mlp_kind="swiglu",
                    mlp_activation="silu", gate_up_layout="fused", causal=True)
    if any(descriptor.get(key) != value for key, value in required.items()):
        return False
    heads = descriptor.get("attention_heads")
    width = descriptor.get("head_dimension")
    rope = descriptor.get("rope") or {}
    rotary = rope.get("rotary_dimension")
    return (
        type(heads) is int and 0 < heads == descriptor.get("kv_heads")
        and type(width) is int and width > 0 and width % 32 == 0
        and rope.get("kind") == "standard"
        and type(rotary) is int and 0 < rotary < width and rotary % 32 == 0
        and not rope.get("scaling")
        and descriptor.get("attention_qk_norm") is None
        and descriptor.get("attention_window") is None
        and not any(descriptor.get(key) for key in ("local_attention_layers", "layer_geometries", "moe"))
        and all(descriptor.get("biases", {}).get(role) is False for role in
                ("query", "key", "value", "output", "mlp_input", "mlp_output"))
    )


def uses_original_variable_width_fused_scope(geometry, descriptor):
    """Use the witnessed Source scope for a tiled variable-width fused decoder."""
    if not geometry or geometry.get('B') != 1 or geometry.get('S', 0) % 32 or not descriptor:
        return False
    required = dict(dtype='bfloat16', block_norm_placement='sequential_pre_norm',
                    norm_kind='rms_norm', attention_kind='gqa', attention_qk_norm='rms_norm',
                    qkv_projection_layout='fused_linear', mlp_kind='swiglu',
                    mlp_activation='silu', gate_up_layout='fused', causal=True)
    if any(descriptor.get(key) != value for key, value in required.items()):
        return False
    rope = descriptor.get('rope') or {}
    width = descriptor.get('head_dimension')
    layers = descriptor.get('layer_geometries') or []
    if (type(width) is not int or width <= 0 or width % 32
            or rope.get('kind') != 'standard' or rope.get('rotary_dimension') != width
            or rope.get('scaling') or descriptor.get('attention_window') is not None
            or descriptor.get('local_attention_layers') or descriptor.get('moe')
            or len(layers) != descriptor.get('layer_count')
            or not all(descriptor.get('biases', {}).get(role) is False for role in
                       ('query', 'key', 'value', 'output', 'mlp_input', 'mlp_output'))):
        return False
    return (all(
                layer.get('head_dimension') == width
                and type(layer.get('attention_heads')) is int
                and type(layer.get('kv_heads')) is int
                and 0 < layer['kv_heads'] < layer['attention_heads']
                and layer['attention_heads'] % layer['kv_heads'] == 0
                and type(layer.get('intermediate_size')) is int
                and layer['intermediate_size'] > 0 and layer['intermediate_size'] % 32 == 0
                for layer in layers)
            and len({(layer['attention_heads'], layer['kv_heads']) for layer in layers}) > 1
            and len({layer['intermediate_size'] for layer in layers}) > 1)


def original_native_options(checkpoint=None, *, geometry=None, source_descriptor=None, source_weight_map=None):
    """Original ordinary Source compiler-option scope recorded by control 155.

    The source configuration and its numerical owner choose constant evaluation
    and retention before the planner consumes the compiled graph.
    """
    options = dict(optimization_level=1, math_fidelity='hifi4', fp32_dest_acc_en=True,
                   enable_trace=False)
    if original_wide_phased_loss_compile_inputs(checkpoint, geometry):
        return dict(options, enable_const_eval=False, enable_const_eval_on_cpu=False,
                    **{'experimental-enable-dram-space-saving-optimization': True})
    if original_compact_compile_inputs(checkpoint, geometry=geometry, source_descriptor=source_descriptor,
                                       source_weight_map=source_weight_map):
        return dict(options, enable_const_eval=False,
                    **{'experimental-enable-dram-space-saving-optimization': True})
    # Both Source owners used SDK constant placement. The specific compact
    # and phased policies above take precedence.
    if (uses_original_canonical_bf16_output_rows(geometry, source_descriptor)
            or uses_original_variable_width_fused_scope(geometry, source_descriptor)):
        return options
    return dict(options, enable_const_eval_on_cpu=False)


def _recorded_paged_source_contract(descriptor, geometry, *, observations=None):
    if not descriptor:
        return False
    semantic = {key: value for key, value in descriptor.items()
                if key not in ('diagnostics', 'semantic_fingerprint')}
    digest = sha256(json.dumps(semantic, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    catalog = Path(__file__).with_name('resources') / 'normalization' / 'original-v3-contracts.json'
    scopes = json.loads(catalog.read_text())['original_complete_normalization_scopes']
    return any(scope['geometry'] == geometry
               and 'original_paged_recorded_Full' in scope
               and (observations is None or 1 <= observations <= scope['maximum_steps'])
               and scope.get('original_paged_source_semantics_sha256') == digest
               for scope in scopes)



def recorded_paged_projection_scale(config, descriptor, geometry, source_policy, source_request):
    """Restore the BF16 unit multiply in the recorded paged Source program."""
    policy = source_policy or {}
    request = source_request or {}
    observations = request.get('steps')
    if (request.get('initial_optimizer_step') != 0 or request.get('resume_identity') is not None
            or request.get('native_fit_save_strategy') != 'none'
            or type(observations) is not int
            or any(request.get(key) for key in ('source_evaluation_events', 'terminal_evaluation',
                'first_gradient_observation', 'selected_adapter_identity'))):
        return None
    loss = policy.get('original_batched_loss_candidate')
    if (loss is None or policy.get('original_safe_reference_for_bounded_loss') is not True
            or not _recorded_paged_source_contract(descriptor, geometry, observations=observations)):
        return None

    return paged_projection_scale(config, descriptor, geometry, loss)


def paged_projection_scale(config, descriptor, geometry, loss, *, resolved_targets=None):
    roles = {role + '_proj' for role in descriptor['lora_roles']}
    targets = config.lora_target_modules if resolved_targets is None else resolved_targets
    if (config.gradient_accumulation_steps != 1 or config.adapter_type != 'lora'
            or config.lora_alpha != geometry['R'] or config.lora_use_rslora or config.lora_use_dora
            or config.lora_dropout != 0.0 or config.lora_bias != 'none'
            or config.lora_modules_to_save or config.lora_layers_to_transform is not None
            or not isinstance(targets, (tuple, list)) or set(targets) != roles):
        return None

    from tt_finetune.runtime.public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY

    if (loss['policy'] == BATCHED_WORD_HANDOFF_POLICY
            and (loss['batch'], loss['sequence']) == (geometry['B'], geometry['S'])):
        return 'ORIGINAL_PAGED_PROJECTION_BF16_UNIT_SCALE_V1'
    return None


def declares_scaled_rms_source(checkpoint, hidden_size):
    """Identify the source scalars that require the loaded dense RMS owner."""
    topology = json.loads((Path(checkpoint) / 'config.json').read_text())
    return (any(topology.get(name, 1.0) != 1.0 for name in ('scale_emb', 'scale_depth'))
            or topology.get('dim_model_base', hidden_size) != hidden_size)


def _plain_batched_public_logits(config, descriptor, geometry, source_policy, source_request, *,
                                resolved_targets, accumulation=1):
    """Shared predicates for the original fixed-batch public logits workload."""
    from tt_finetune.runtime.public_bf16_nll_storage import POLICY_ENV

    if not descriptor or not geometry or geometry['B'] <= 1 or geometry['S'] % 32:
        return False
    if any(descriptor.get(key) != value for key, value in {
        'dtype': 'bfloat16', 'norm_kind': 'rms_norm', 'qkv_projection_layout': 'separate',
        'block_norm_placement': 'sequential_pre_norm', 'mlp_kind': 'swiglu', 'mlp_activation': 'silu',
    }.items()) or descriptor.get('attention_qk_norm') not in (None, 'rms_norm'):
        return False
    # These declared scalar transforms precede the actual layer observer.
    # Their original dense owner is outside the ordinary public-logit scope.
    if declares_scaled_rms_source(config.model_name, descriptor['hidden_size']):
        return False
    policy = source_policy or {}
    if (policy.get('actual_geometries') != [[geometry['B'], geometry['S']]]
            or any(policy.get(name) for name in ('original_batched_loss_candidate',
                'original_single_batch_loss_candidate', 'original_safe_reference_for_bounded_loss'))
            or os.environ.get(POLICY_ENV) not in (None, '')):
        return False
    request = source_request or {}
    if (request.get('initial_optimizer_step') != 0 or request.get('resume_identity') is not None
            or request.get('native_fit_save_strategy') != 'none'
            or request.get('native_fit_eval_strategy') != 'none'
            or any(request.get(key) for key in ('source_evaluation_events', 'terminal_evaluation',
                'source_loss_host_pressure', 'first_gradient_observation', 'selected_adapter_identity'))):
        return False
    roles = {role + '_proj' for role in descriptor.get('lora_roles', ())}
    targets = config.lora_target_modules if resolved_targets is None else resolved_targets
    if (type(accumulation) is not int or accumulation < 1
            or config.gradient_accumulation_steps != accumulation or config.adapter_type != 'lora'
            or config.lora_alpha != geometry['R'] or config.lora_use_rslora or config.lora_use_dora
            or config.lora_dropout != 0.0 or config.lora_bias != 'none'
            or config.lora_modules_to_save or config.lora_layers_to_transform is not None
            or len(roles) != 7 or not isinstance(targets, (tuple, list)) or set(targets) != roles):
        return False
    return True


def plain_batched_projection_scale(config, descriptor, geometry, source_policy, source_request, *,
                                   resolved_targets=None):
    """Keep the original saved-rank BF16 owner for non-head-normalized replay."""
    if (descriptor and descriptor.get('attention_qk_norm') is None
            and _plain_batched_public_logits(config, descriptor, geometry, source_policy, source_request,
                                            resolved_targets=resolved_targets)):
        return 'ORIGINAL_PUBLIC_LOGITS_BATCHED_PROJECTION_BF16_UNIT_SCALE_V1'
    return None


def direct_plain_batched_public_logits(config, descriptor, geometry, args, *, resolved_targets):
    """Admit this original loss route independently of the optional projection scope."""
    return _plain_batched_public_logits(config, descriptor, geometry,
        {"actual_geometries": [[geometry["B"], geometry["S"]]]},
        {"initial_optimizer_step": 0, "native_fit_save_strategy": args.save_strategy,
         "native_fit_eval_strategy": "none"}, resolved_targets=resolved_targets,
        accumulation=args.gradient_accumulation_steps)


def source_compile_context(checkpoint, geometry, *, source_policy=None, frozen_loss=None,
                           source_descriptor=None, source_weight_map=None):
    """Bind the original Source compiler options to the selected loss owner."""
    options = original_native_options(checkpoint, geometry=geometry, source_descriptor=source_descriptor,
                                      source_weight_map=source_weight_map)
    compact_frozen = (frozen_loss or {}).get("original_wide_frozen_compiler_options")
    if compact_frozen is not None:
        # The historical compact frozen controller kept the model constructor's
        # constant policy and scoped only the XLA compiler options.
        return dict(options, **compact_frozen), True
    batched = (source_policy or {}).get('original_batched_loss_candidate')
    if geometry is None or batched is None:
        return options, False

    from tt_finetune.runtime.public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY
    from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

    if (batched['policy'] != BATCHED_WORD_HANDOFF_POLICY
            or (batched['batch'], batched['sequence']) != (geometry['B'], geometry['S'])):
        raise ValueError('Original batched loss compiler scope differs from the Source frames')
    if (batched.get('complete_plan_estimate') is None
            and not _recorded_paged_source_contract(source_descriptor, geometry)):
        return options, False
    # A recorded paging scope needs the original directly emitted Full owner.
    # Its graph and physical runtime checks still run after Source compilation.
    # The original wide Source controller inherited the compact compiler
    # options and applied the existing streamed policy on actual frames. This
    # compiler scope left the model construction's enable_const_eval intact.
    options.update(enable_const_eval=False,
                   **{'experimental-enable-dram-space-saving-optimization': True})
    options.update(streamed_compile_policy(physical_sequences=(batched['sequence'],),
        batch_size=batched['batch'], vocabulary_size=batched['vocabulary'])['options'])
    return options, True


def original_compact_compile_inputs(checkpoint, *, geometry=None, source_descriptor=None, source_weight_map=None):
    """Return the inputs that selected the original compact compiler profile."""
    return (original_wide_phased_loss_compile_inputs(checkpoint, geometry)
            or original_four_boundary_compile_inputs(checkpoint)
            or original_square_grouped_qk_compile_inputs(checkpoint)
            or original_branch_norm_compile_inputs(checkpoint, geometry, source_descriptor, source_weight_map)
            or original_three_queries_per_kv_compile_inputs(checkpoint)
            or original_wide_four_query_rotary_compile_inputs(checkpoint, geometry)
            or original_projected_postnorm_compile_inputs(checkpoint)
            or original_square_prenorm_compile_inputs(checkpoint, geometry)
            or original_wide_scaled_position_compile_inputs(checkpoint, geometry)
            or original_periodic_rotary_compile_inputs(checkpoint, geometry)
            or original_partial_rotary_squared_relu_compile_inputs(checkpoint, geometry)
            or original_biased_grouped_rotary_compile_inputs(checkpoint, geometry)
            or original_frequency_scaled_grouped_compile_inputs(checkpoint, geometry)
            or original_mixed_attention_compile_inputs(checkpoint, geometry)
            or original_parallel_affine_rotary_compile_inputs(checkpoint, geometry, source_descriptor)
            or original_wide_absolute_position_compile_inputs(checkpoint, geometry)
            or original_fused_source_compile_inputs(checkpoint, geometry))


def original_branch_norm_compile_inputs(checkpoint, geometry, descriptor, weight_map):
    """Retain the compact compiler scope of the original aligned branch RMS owner."""
    if checkpoint is None or not geometry or geometry.get('B') != 1 or not descriptor or not weight_map:
        return ()
    if (any(descriptor.get(name) != value for name, value in dict(
            dtype='bfloat16', block_norm_placement='branch_post_norm', norm_kind='rms_norm',
            attention_kind='mha', attention_qk_norm='rms_norm', qkv_projection_layout='separate',
            mlp_kind='swiglu', mlp_activation='silu', gate_up_layout='separate',
            causal=True, tied_embeddings=False, lm_head_layout='linear').items())
            or descriptor.get('attention_window') is not None or descriptor.get('local_attention_layers')
            or descriptor.get('layer_geometries') or descriptor.get('moe')
            or not all(descriptor.get('biases', {}).get(role) is False for role in
                ('query', 'key', 'value', 'output', 'mlp_input', 'mlp_output'))):
        return ()
    heads = descriptor.get('attention_heads')
    width = descriptor.get('head_dimension')
    layers = descriptor.get('layer_count')
    rope = descriptor.get('rope') or {}
    if (not all(type(value) is int and value > 0 for value in (heads, width, layers))
            or heads != descriptor.get('kv_heads') or (heads * width) % 32
            or descriptor.get('hidden_size') != heads * width
            or rope.get('kind') != 'standard' or rope.get('rotary_dimension') != width
            or rope.get('scaling')):
        return ()

    from tt_finetune.runtime.dense_compiled_attention import compiled_attention_geometry_matches
    from tt_finetune.runtime.dense_head_geometry import DenseHeadGeometry
    from tt_finetune.runtime.training_dropout import config_has_training_dropout
    from types import SimpleNamespace

    head = DenseHeadGeometry.tiled(heads=heads, logical_dimension=width)
    if not compiled_attention_geometry_matches(head, head, tokens=geometry.get('S'),
                                               scale=head.attention_scale):
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    topology = SimpleNamespace(**json.loads(config.read_text()))
    if getattr(topology, 'attention_dropout', None) != 0.0 or config_has_training_dropout(topology):
        return ()
    keys, metadata = _checkpoint_weight_index(root)
    mapped_layers = weight_map.get('layers', ())
    if (metadata is None or len(mapped_layers) != layers or weight_map.get('global_projections')
            or weight_map.get('tied_embeddings') is not False):
        return ()
    norm_roles = ('input_norm_path', 'post_attention_norm_path', 'query_norm_path', 'key_norm_path')
    projection_roles = {'q', 'k', 'v', 'o', 'gate', 'up', 'down'}
    final_norm = weight_map.get('final_norm_path')
    lm_head = weight_map.get('lm_head_path')
    if final_norm == lm_head:
        return ()
    paths = [final_norm, lm_head]
    for layer in mapped_layers:
        projections = layer.get('projections', ())
        if len(projections) != len(projection_roles) or {p.get('role') for p in projections} != projection_roles:
            return ()
        paths.extend(layer.get(role) for role in norm_roles)
        paths.extend(projection.get('path') for projection in projections)
    if not all(paths):
        return ()

    # A loaded PEFT model names the same frozen modules under its wrapper.
    # Resolve the entire map in one namespace against the pinned checkpoint.
    def matches_checkpoint(paths):
        return all(path + '.weight' in keys and path + '.bias' not in keys for path in paths)

    prefix = 'base_model.model.'
    if not matches_checkpoint(paths) and not (
            all(path.startswith(prefix) for path in paths)
            and matches_checkpoint([path.removeprefix(prefix) for path in paths])):
        return ()
    return config, metadata


def original_parallel_affine_rotary_compile_inputs(checkpoint, geometry, descriptor):
    """Retain the witnessed compact compiler profile for parallel affine MHA."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128) or not descriptor:
        return ()
    if (any(descriptor.get(name) != value for name, value in dict(
            dtype='bfloat16', block_norm_placement='parallel_pre_norm', norm_kind='layer_norm',
            attention_kind='mha', qkv_projection_layout='separate', mlp_kind='ordinary',
            mlp_activation='gelu_new', gate_up_layout='none', head_dimension=80,
            norm_epsilon=1e-5, tied_embeddings=False).items())
            or descriptor.get('attention_qk_norm') is not None
            or descriptor.get('attention_window') is not None
            or descriptor.get('local_attention_layers') or descriptor.get('layer_geometries')
            or descriptor.get('moe') or not all(descriptor.get('biases', {}).get(role) is True
                for role in ('query', 'key', 'value', 'output', 'mlp_input', 'mlp_output'))):
        return ()
    rope = descriptor.get('rope') or {}
    if (rope.get('kind') != 'standard' or rope.get('theta') != 10000.0
            or rope.get('rotary_dimension') != 32 or rope.get('scaling')):
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    if (topology.get('partial_rotary_factor') != 0.4 or topology.get('qk_layernorm') is not False
            or topology.get('attention_dropout') != 0.0 or topology.get('resid_pdrop') != 0.1
            or topology.get('embd_pdrop') != 0.0):
        return ()
    keys, metadata = _checkpoint_weight_index(root)
    roles = ('input_layernorm', 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
             'self_attn.dense', 'mlp.fc1', 'mlp.fc2')
    layers = descriptor['layer_count']
    if metadata is None or not all(f'model.layers.{layer}.{role}.{part}' in keys
                                   for layer in range(layers) for role in roles
                                   for part in ('weight', 'bias')):
        return ()
    return config, metadata


def original_wide_phased_loss_compile_inputs(checkpoint, geometry):
    """Select the original compact options for the wide phased FP32 loss."""
    if checkpoint is None or not geometry or geometry.get('B') != 1:
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    sequence = geometry['S']
    vocabulary = topology.get('vocab_size')
    position_limit = topology.get('max_position_embeddings')
    if (type(vocabulary) is not int or vocabulary <= 0
            or type(position_limit) is not int or position_limit <= 0
            or sequence % 32 or sequence <= position_limit
            or topology.get('scale_embedding') is not True
            or topology.get('activation_function') != 'gelu'
            or topology.get('dropout') != 0.1
            or topology.get('attention_dropout') != 0.1
            or topology.get('activation_dropout') != 0
            or topology.get('layerdrop') != 0):
        return ()
    from tt_finetune.runtime.streamed_compile_policy import HOST_CONSTANT_BUDGET_BYTES

    return (config,) if 4 * (sequence - 1) * vocabulary >= HOST_CONSTANT_BUDGET_BYTES else ()


def original_wide_four_query_rotary_compile_inputs(checkpoint, geometry):
    """Restore compact DRAM preparation for the witnessed wide GQA layouts."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    architecture = json.loads(config.read_text())
    dimensions = tuple(architecture.get(key) for key in (
        'hidden_size', 'num_attention_heads', 'num_key_value_heads',
        'num_hidden_layers', 'intermediate_size',
    ))
    if (dimensions != (4096, 32, 8, 32, 14336)
            or architecture.get('hidden_act') != 'silu'
            or architecture.get('attention_dropout') != 0.0):
        return ()

    parallel_shared_norm = (
        architecture.get('use_parallel_block') is True
        and architecture.get('use_embedding_sharing') is True
        and architecture.get('use_gated_activation') is True
        and architecture.get('layer_norm_eps') == 1e-5
        and architecture.get('head_dim') == 128
        and architecture.get('position_embedding_type') == 'rope_gptj'
        and architecture.get('rope_theta') == 50000
        and architecture.get('sliding_window') == 4096
        and architecture.get('sliding_window_pattern') == 4
        and architecture.get('attention_bias') is False
    )
    sequential_two_norms = (
        architecture.get('tie_word_embeddings') is False
        and architecture.get('rms_norm_eps') == 1e-5
        and architecture.get('rope_theta') == 1000000.0
        and architecture.get('sliding_window') is None
    )
    if not (parallel_shared_norm or sequential_two_norms):
        return ()
    keys, metadata = _checkpoint_weight_index(root)
    if metadata is None:
        return ()
    roles = ('input_layernorm', 'self_attn.q_proj', 'self_attn.k_proj',
             'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj',
             'mlp.up_proj', 'mlp.down_proj')
    if sequential_two_norms:
        roles += ('post_attention_layernorm',)
    for layer in range(dimensions[3]):
        stem = f'model.layers.{layer}.'
        if any(stem + role + '.weight' not in keys or stem + role + '.bias' in keys
               for role in roles):
            return ()
        if parallel_shared_norm and stem + 'post_attention_layernorm.weight' in keys:
            return ()
    if ('lm_head.weight' in keys) != sequential_two_norms:
        return ()
    return config, metadata


def fixed_lora_geometry(rank, frame_shapes):
    """Use the actual Source frames for geometry-scoped compiler contracts."""
    shapes = set(frame_shapes)
    if type(rank) is not int or rank <= 0 or len(shapes) != 1:
        return None
    (batch, sequence), = shapes
    return dict(R=rank, B=batch, S=sequence)


def original_expanded_grouped_qk_compile_inputs(checkpoint, geometry):
    """Recognize the witnessed compact compiler profile for expanded QK-norm GQA."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in (
        'hidden_size', 'num_attention_heads', 'num_key_value_heads', 'head_dim',
        'num_hidden_layers', 'intermediate_size', 'vocab_size',
    ))
    if (
        dimensions != (2560, 32, 8, 128, 36, 9728, 151936)
        or topology.get('rope_theta') != 5_000_000
        or topology.get('rms_norm_eps') != 1e-6
        or topology.get('tie_word_embeddings') is not True
        or topology.get('attention_bias') is not False
        or topology.get('attention_dropout') != 0.0
        or topology.get('hidden_act') != 'silu'
    ):
        return ()
    keys, metadata = _checkpoint_weight_index(root)
    if metadata is None or not all(
        f'model.layers.{layer}.self_attn.{role}.weight' in keys
        for layer in range(dimensions[4]) for role in ('q_norm', 'k_norm')
    ):
        return ()
    return config, metadata


def original_wide_affine_prenorm_compile_inputs(checkpoint, geometry):
    """Recognize the witnessed compact profile for wide affine absolute attention."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in (
        'hidden_size', 'word_embed_proj_dim', 'num_attention_heads',
        'num_hidden_layers', 'ffn_dim', 'max_position_embeddings', 'vocab_size',
    ))
    if (
        dimensions != (4096, 4096, 32, 32, 16384, 2048, 50272)
        or topology.get('do_layer_norm_before') is not True
        or topology.get('_remove_final_layer_norm') is not False
        or topology.get('activation_function') != 'relu'
        or topology.get('dropout') != 0.1
        or topology.get('attention_dropout') != 0.0
        or topology.get('layerdrop') != 0.0
    ):
        return ()
    # This original checkpoint uses the framework's legacy shard index.
    metadata = root / 'pytorch_model.bin.index.json'
    if not metadata.is_file():
        return ()
    keys = json.loads(metadata.read_text())['weight_map']
    roots = ('decoder.embed_positions.weight', 'decoder.embed_tokens.weight',
             'decoder.final_layer_norm.weight', 'decoder.final_layer_norm.bias')
    roles = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
             'self_attn.out_proj', 'self_attn_layer_norm', 'final_layer_norm', 'fc1', 'fc2')
    if not all(key in keys for key in roots) or not all(
        f'decoder.layers.{layer}.{role}.{part}' in keys
        for layer in range(dimensions[3]) for role in roles for part in ('weight', 'bias')
    ):
        return ()
    return config, metadata


def original_fused_source_compile_inputs(checkpoint, geometry):
    return (original_expanded_grouped_qk_compile_inputs(checkpoint, geometry)
            or original_wide_affine_prenorm_compile_inputs(checkpoint, geometry))


def original_fused_source_worker_options(config, geometry):
    """Select the original automatic Source graph and optimizer packing."""
    if (
        not original_fused_source_compile_inputs(config.model_name, geometry)
        or getattr(config, 'execution_graph_layout', 'auto') != 'auto'
        or getattr(config, 'optimizer_layout', 'auto') != 'auto'
        or getattr(config, 'optimizer_pack_bytes', 1024 * 1024) != 1024 * 1024
        or getattr(config, 'optimizer_packing_strategy', 'contiguous') != 'contiguous'
        or getattr(config, 'tt_enable_torch_fx_fusion_pass', False)
        or getattr(config, 'gradient_accumulation_steps', 1) != 1
    ):
        return None
    return dict(fuse_step=True, optimizer_tile_packed=False)


def original_frequency_scaled_grouped_compile_inputs(checkpoint, geometry):
    """Restore the recorded compact compiler profile for frequency-scaled GQA."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in (
        'hidden_size', 'num_attention_heads', 'num_key_value_heads',
        'num_hidden_layers', 'intermediate_size', 'vocab_size',
    ))
    scaling = topology.get('rope_scaling')
    if (
        dimensions != (4096, 32, 8, 32, 14336, 128256)
        or topology.get('rms_norm_eps') != 1e-5
        or topology.get('rope_theta') != 500000.0
        or scaling != dict(rope_type='llama3', factor=8.0, low_freq_factor=1.0,
                           high_freq_factor=4.0, original_max_position_embeddings=8192)
        or topology.get('hidden_act') != 'silu'
        or topology.get('attention_dropout') != 0.0
        or topology.get('attention_bias') is not False
        or topology.get('mlp_bias') is not False
        or topology.get('tie_word_embeddings') is not False
    ):
        return ()
    return (config,)


def original_partial_rotary_squared_relu_compile_inputs(checkpoint, geometry):
    """Select the recorded compact profile for the partial-RoPE squared-ReLU decoder."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in (
        'hidden_size', 'num_attention_heads', 'num_key_value_heads', 'kv_channels',
        'num_hidden_layers', 'intermediate_size', 'max_position_embeddings', 'vocab_size',
    ))
    if (
        dimensions != (3072, 24, 8, 128, 32, 9216, 4096, 256000)
        or topology.get('norm_eps') != 1e-5
        or topology.get('partial_rotary_factor') != 0.5
        or topology.get('rope_theta') != 10000
        or topology.get('hidden_act') != 'relu2'
        or topology.get('tie_word_embeddings') is not False
    ):
        return ()
    return (config,)


def original_compact_alibi_guard_inputs(checkpoint, geometry):
    """Recognize the ALiBi decoder topology covered by the original Small-L1 guard."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    expected = {
        'model_type': 'bloom',
        'hidden_size': 4096,
        'n_layer': 30,
        'n_head': 32,
        'vocab_size': 250880,
        'layer_norm_epsilon': 1e-5,
        'apply_residual_connection_post_layernorm': False,
        'hidden_dropout': 0.0,
        'attention_dropout': 0.0,
        'slow_but_exact': False,
        'pretraining_tp': 1,
    }
    if any(topology.get(key) != value for key, value in expected.items()):
        return ()
    return (config,)


def original_biased_grouped_rotary_compile_inputs(checkpoint, geometry):
    """Select the original compact profile for the witnessed biased GQA contract."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in (
        'hidden_size', 'num_attention_heads', 'num_key_value_heads',
        'num_hidden_layers', 'intermediate_size', 'vocab_size',
    ))
    if (
        dimensions != (2048, 16, 2, 36, 11008, 151936)
        or topology.get('rms_norm_eps') != 1e-6
        or topology.get('rope_theta') != 1000000.0
        or topology.get('hidden_act') != 'silu'
        or topology.get('attention_dropout') != 0.0
        or topology.get('use_sliding_window') is not False
        or topology.get('tie_word_embeddings') is not True
    ):
        return ()
    keys, metadata = _checkpoint_weight_index(root)
    if metadata is None or not all(
        f'model.layers.{layer}.self_attn.{projection}_proj.bias' in keys
        for layer in range(dimensions[3]) for projection in ('q', 'k', 'v')
    ):
        return ()
    return config, metadata


def original_periodic_rotary_compile_inputs(checkpoint, geometry):
    """Restore the original compact profile for periodic RoPE and grouped attention."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in (
        'hidden_size', 'num_attention_heads', 'num_key_value_heads',
        'num_hidden_layers', 'intermediate_size',
    ))
    if (dimensions != (2048, 16, 4, 36, 11008)
            or topology.get('no_rope_layers') != [1, 1, 1, 0] * 9
            or topology.get('layer_types') != ['full_attention'] * 36
            or topology.get('hidden_act') != 'silu'
            or topology.get('tie_word_embeddings') is not True
            or topology.get('attention_dropout') != 0.0
            or topology.get('attention_bias') is not False):
        return ()
    return (config,)


def original_wide_scaled_position_compile_inputs(checkpoint, geometry):
    """Restore the original compact profile for verified scaled-position decoders."""
    if checkpoint is None or geometry != dict(R=8, B=1, S=128):
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in (
        'd_model', 'attention_heads', 'num_layers', 'ffn_dim',
        'max_position_embeddings', 'vocab_size',
    ))
    if (dimensions not in (
            (1024, 16, 24, 4096, 2048, 256008),
            (2048, 16, 48, 8192, 2048, 256008),
            (4096, 32, 32, 16384, 2048, 256008),
        )
            or topology.get('scale_embedding') is not True
            or topology.get('activation_function') != 'gelu'
            or topology.get('dropout') != 0.1
            or topology.get('attention_dropout') != 0.1
            or topology.get('activation_dropout') != 0
            or topology.get('layerdrop') != 0):
        return ()
    return (config,)


def original_mixed_attention_compile_inputs(checkpoint, geometry):
    """Retain the original compact affine profile when the window spans the input."""
    if checkpoint is None or geometry is None:
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    if (topology.get('hidden_size') != 768 or topology.get('num_heads') != 12
            or topology.get('num_layers') != 12 or topology.get('window_size') != 256
            or topology.get('attention_layers') != ['global', 'local'] * 6
            or topology.get('activation_function') != 'gelu_new'
            or topology.get('layer_norm_epsilon') != 1e-5
            or not 0 < geometry['S'] <= topology['window_size']):
        return ()
    return (config,)


def original_wide_absolute_position_compile_inputs(checkpoint, geometry):
    """Restore the witnessed compact DRAM profile for wide absolute-position attention."""
    if checkpoint is None or geometry != dict(R=8, B=32, S=128):
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    topology = json.loads(config.read_text())
    dimensions = tuple(topology.get(key) for key in ('n_embd', 'n_head', 'n_layer', 'n_positions'))
    if (dimensions != (768, 12, 12, 1024)
            or topology.get('activation_function') != 'gelu_new'
            or topology.get('layer_norm_epsilon') != 1e-5):
        return ()
    return (config,)


def original_square_prenorm_compile_inputs(checkpoint, geometry):
    """Return the witnessed compact DRAM profile for affine prenorm."""
    if checkpoint is None or not geometry:
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    architecture = json.loads(config.read_text())
    dimensions = tuple(architecture.get(key) for key in (
        'hidden_size', 'word_embed_proj_dim', 'num_attention_heads',
        'num_hidden_layers', 'ffn_dim', 'max_position_embeddings',
    ))
    if (architecture.get('do_layer_norm_before') is not True
            or architecture.get('activation_function') != 'relu'):
        return ()
    if dimensions == (2560, 2560, 32, 32, 10240, 2048) and geometry == dict(R=8, B=1, S=128):
        return (config,)

    # The same compact compiler profile leaves the frozen learned-position
    # gather in the graph. Keep its original FP/BF16 casts and allow the
    # compiler's existing physical layout and DRAM planning to bind them.
    if not all(type(v) is int and v > 0 for v in (*dimensions, *(geometry.get(k) for k in ('R', 'B', 'S')))):
        return ()
    hidden, projection, heads, _, _, limit = dimensions
    if (projection != hidden or hidden % heads or (hidden // heads) % 32 == 0
            or architecture.get('_remove_final_layer_norm') is not False
            or architecture.get('rope_theta') is not None or architecture.get('rope_scaling') is not None
            or architecture.get('attention_dropout') != 0 or architecture.get('layerdrop') != 0
            or geometry['S'] % 32 or geometry['S'] > limit):
        return ()
    return (config,)


def original_four_boundary_compile_inputs(checkpoint):
    """Resolve the existing compact DRAM profile from the checkpoint topology."""
    if checkpoint is None:
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    architecture = json.loads(config.read_text())
    score_caps = [architecture.get(k) for k in ('attn_logit_softcapping', 'final_logit_softcapping')]
    layers = architecture.get('num_hidden_layers')
    if (not all(type(v) in (int, float) and v > 0 for v in score_caps) or
            type(layers) is not int or layers <= 0 or not architecture.get('rms_norm_eps')):
        return ()
    keys, metadata_path = _checkpoint_weight_index(root)
    if metadata_path is None:
        return ()
    roles = ('input_layernorm', 'post_attention_layernorm',
             'pre_feedforward_layernorm', 'post_feedforward_layernorm')
    if not all(f'model.layers.{layer}.{role}.weight' in keys
               for layer in range(layers) for role in roles):
        return ()
    return config, metadata_path


def original_square_grouped_qk_compile_inputs(checkpoint):
    """Recognize the original compact profile for tied, square QK-normalized GQA."""
    if checkpoint is None:
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    architecture = json.loads(config.read_text())
    heads, kv_heads, head_width, hidden, layers = (
        architecture.get(key) for key in (
            'num_attention_heads', 'num_key_value_heads', 'head_dim',
            'hidden_size', 'num_hidden_layers',
        )
    )
    if (not all(type(v) is int and v > 0 for v in (heads, kv_heads, head_width, hidden, layers))
            or heads != 2 * kv_heads or hidden != heads * head_width
            or architecture.get('tie_word_embeddings') is not True
            or not architecture.get('rms_norm_eps')):
        return ()
    keys, metadata_path = _checkpoint_weight_index(root)
    if metadata_path is None:
        return ()
    roles = ('q_norm', 'k_norm')
    if not all(f'model.layers.{layer}.self_attn.{role}.weight' in keys
               for layer in range(layers) for role in roles):
        return ()
    return config, metadata_path


def original_three_queries_per_kv_compile_inputs(checkpoint):
    """Recognize the original compact DRAM profile for tied three-query GQA."""
    if checkpoint is None:
        return ()
    root = Path(checkpoint)
    config = root / 'config.json'
    if not config.is_file():
        return ()
    architecture = json.loads(config.read_text())
    heads, kv_heads, head_width, hidden, layers = (
        architecture.get(key) for key in (
            'num_attention_heads', 'num_key_value_heads', 'head_dim',
            'hidden_size', 'num_hidden_layers',
        )
    )
    rotary = architecture.get('rope_scaling')
    if (not all(type(value) is int and value > 0
                for value in (heads, kv_heads, head_width, hidden, layers))
            or heads != 3 * kv_heads or hidden != heads * head_width
            or architecture.get('tie_word_embeddings') is not True
            or architecture.get('attention_bias') is not False
            or not architecture.get('rms_norm_eps')
            or not isinstance(rotary, dict) or rotary.get('rope_type') != 'llama3'):
        return ()
    keys, metadata_path = _checkpoint_weight_index(root)
    if metadata_path is None:
        return ()
    roles = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
             'input_layernorm', 'post_attention_layernorm')
    if not all(f'model.layers.{layer}.{role}.weight' in keys
               for layer in range(layers) for role in roles):
        return ()
    return config, metadata_path


def original_projected_postnorm_compile_inputs(checkpoint):
    """Recognize the compact profile for projected embeddings and affine postnorm."""
    if checkpoint is None:
        return ()
    config = Path(checkpoint) / 'config.json'
    if not config.is_file():
        return ()
    architecture = json.loads(config.read_text())
    projection, hidden, heads, positions = (
        architecture.get(key) for key in (
            'word_embed_proj_dim', 'hidden_size', 'num_attention_heads',
            'max_position_embeddings',
        )
    )
    if (not all(type(value) is int and value > 0
                for value in (projection, hidden, heads, positions))
            or projection >= hidden or hidden % heads
            or architecture.get('do_layer_norm_before') is not False
            or architecture.get('activation_function') != 'relu'):
        return ()
    return (config,)


def _checkpoint_weight_index(root):
    """Read tensor names without materializing the foundation weights."""
    index = root / 'model.safetensors.index.json'
    if index.is_file():
        keys = json.loads(index.read_text())['weight_map']
        metadata_path = index
    else:
        weights = root / 'model.safetensors'
        if not weights.is_file():
            return (), None
        from safetensors import safe_open
        with safe_open(weights, framework='pt', device='cpu') as reader:
            keys = set(reader.keys())
        metadata_path = weights
    return keys, metadata_path
