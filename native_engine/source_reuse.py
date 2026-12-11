"""Reuse an immutable, completed Source reference after orchestration relocation.

This is compiler input lookup, not execution admission or a new numerical owner.
A hit preserves the old reference verbatim. Current Native lowering, planning,
resource checks and the exact compiler-transport comparison still execute.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text())


def _pin(path):
    path = Path(path)
    with path.open('rb') as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, 'sha256').hexdigest())


def seal_source_images(job, lineage):
    """Pin the ordered numerical image roster when Source capture completes."""
    directory = Path(job) / 'binaries'
    images = []
    observed_ids = set()
    observed_names = set()
    for row in lineage['immutable_binaries']:
        binary_id, filename = row['binary_id'], row['filename']
        if (type(binary_id) is not int or binary_id in observed_ids
                or Path(filename).name != filename or filename in ('', '.', '..')
                or filename in observed_names):
            raise ValueError('Invalid immutable Source binary roster')
        image = directory / filename
        if image.stat().st_size != row['bytes']:
            raise ValueError('Saved Source image length changed: ' + str(image))
        images.append(dict(binary_id=binary_id, filename=filename, bytes=row['bytes'],
                           sha256=_pin(image)['sha256']))
        observed_ids.add(binary_id)
        observed_names.add(filename)
    if not images:
        raise ValueError('Saved Source image roster is empty')
    return images


def _file_identity(value):
    if isinstance(value, list):
        return [_file_identity(v) for v in value]
    if not isinstance(value, dict):
        return value
    return {k: _file_identity(v) for k, v in value.items()
            if not (k == 'path' and 'sha256' in value)}


def _reference_request(value):
    # Execution locations/source-code provenance do not change already saved
    # reference words. All remaining numerical/policy fields compare exactly.
    ignored = {'job', 'config', 'batches', 'inputs', 'lease_descriptors', 'lease_paths',
               'capture_helper', 'metadata_helper', 'device', 'expected_lease_paths',
               'source_identity_schema', 'package_sources', 'source_sha256', 'xla_cache',
               'first_gradient_observation', 'sdk_repair_requirements_observation',
               'native_frozen_position_policy', 'source_allocator_preflight'}
    return _file_identity({k: v for k, v in value.items() if k not in ignored})


_FROZEN_AFFINE_SELECTOR_SEAL = {
    'native_engine:original_frozen_loss.py': (
        '3f0dd99308c1a35d4a3c01989ba7e54a204866e348b2f8e01521aea60480afc2',
        '16e9b04d3e8316e328a5fbaa519f16e7ab381b6a5554727d3f867e65dd4652a7'),
    'package:tt_finetune/runtime/dense_compiled_frozen_profile.py': (
        'd8c18f334d9aa18fb49ae0d799dba697ce72642f3a73c57a62657da6ae48b6c6',
        '13bd2d1da04fdf3acda953b3e9a00d473800897645592ac3ee1d6d6a247da9a5'),
}


def _same_completed_frozen_affine_selection(old_request, request, old, current, result):
    """Verify a capture from before the two frozen-affine selectors were added to the seal."""
    key = 'original_source_kernel_selection'
    if {name for name in old.keys() | current.keys() if old.get(name) != current.get(name)} != {key}:
        return False
    before, after = old.get(key), current.get(key)
    if not before or not after or before['contract'] != 'ORIGINAL_FROZEN_SCORE_COMPLETE_OUTPUT_ROWS_2565_V1':
        return False
    for name, (historical, sealed) in _FROZEN_AFFINE_SELECTOR_SEAL.items():
        if (old_request['package_sources'].get(name) != historical
                or request['package_sources'].get(name) != sealed):
            return False
    added = [{'sha256': sealed} for _, sealed in _FROZEN_AFFINE_SELECTOR_SEAL.values()]
    if after != dict(before, sources=before['sources'][:-2] + added + before['sources'][-2:]):
        return False

    frozen = result.get('native_source_original_frozen_loss') or {}
    audit = result['execution']['resident']['packing_audit']
    frontend = audit.get('dense_compiled_frozen_frontend') or {}
    loss_contract = 'compact_frozen_saved_head_existing_completed_loss_lifetime_v3'
    sequences = frontend.get('physical_sequence_buckets', ())
    if (frozen.get('actual_frozen_owner_selected') is not True
            or frozen.get('contract') != loss_contract
            or _file_identity(frozen['sources']) != before['sources'][-2:]
            or frontend.get('saved_head_loss_contract') != loss_contract
            or frontend.get('estimated_device_bytes') != frozen['selected_reservation_bytes']
            or len(sequences) != 1):
        return False

    from types import SimpleNamespace
    from .original_frozen_loss import loss_pressure
    from tt_finetune.runtime.dense_compiled_frozen_profile import FROZEN_AFFINE_NORM_KIND

    preflight = Path(request['config']).with_name('preflight_adapter.json')
    if request['inputs'].get(str(preflight)) != _pin(preflight)['sha256']:
        return False
    norm = _read(preflight)['architecture_descriptor']['norm_kind']
    if norm != FROZEN_AFFINE_NORM_KIND:
        return False
    pressure = loss_pressure(SimpleNamespace(**_config(request['config'])),
                             {'B': frontend['physical_batch_size'], 'S': sequences[0]},
                             source_norm_kind=norm)
    return pressure == {name: frozen[name] for name in ('ordinary_loss_reservation_bytes', 'planning_capacity_bytes')}


def _same_kernel_sources(old_request, request):
    # Equal RNG words do not establish that the compiled transport and
    # numerical kernels have the same layout or executable instructions.
    recorded = old_request.get('package_sources', {})
    current = request.get('package_sources', {})
    graph_producers = {
        'package:tt_finetune/runtime/dense_compiled_dropout.py',
        'package:tt_finetune/runtime/dense_qkv.py',
    }
    return all(recorded.get(key) == current.get(key) for key in recorded.keys() | current.keys()
               if key in graph_producers or key.startswith('package:tt_finetune/kernels/'))


def _same_reference_request(old_request, request, result):
    if not _same_kernel_sources(old_request, request):
        return False
    resident = ((result.get("execution") or {}).get("resident") or {})
    audit = resident.get("packing_audit") or {}
    parallel = audit.get("dense_compiled_parallel_memory") or {}
    if parallel.get("selected_parallel_public_loss") and parallel.get("completed_layer_destination_cache"):
        # Both owners are needed to exercise the automatic loss reconsideration.
        policy = "package:tt_finetune/runtime/dense_parallel_training_memory.py"
        old_policy = old_request.get("package_sources", {}).get(policy)
        if not old_policy or old_policy != request.get("package_sources", {}).get(policy):
            return False
    old, current = _reference_request(old_request), _reference_request(request)
    if old == current:
        return True
    if _same_completed_frozen_affine_selection(old_request, request, old, current, result):
        return True
    context = 'original_stochastic_source_context'
    before, after = old.pop(context, None), current.pop(context, None)
    if (old != current or not before or not after
            or any(os.environ.get(key) is not None for key in (
                'TT_FINETUNE_DENSE_COMPILED_DROPOUT_SCHEDULE',
                'TT_FINETUNE_DENSE_PHASED_DROPOUT_SCHEDULE'))):
        return False
    resource = 'source-rng-clocks.json'
    if (before['inputs'].pop(resource, None) is None
            or after['inputs'].pop(resource, None) is None or before != after):
        return False
    from tt_finetune.runtime.native_threefry_inputs import FIXED_PHASED_CONTRACT, completed_capture_clock
    identity = completed_capture_clock(result, initial=request['initial_optimizer_step'],
                                       steps=request['steps'],
                                       expected_input_decoder_clock=after.get('input_decoder_contract_sha256'))
    selected = (result.get('native_source_stochastic_context') or {}).get('selected') or {}
    return (identity is not None and identity.get('contract') == FIXED_PHASED_CONTRACT
            and bool(selected.get('schedule', {}).get('regimes')))


def _compatible_frozen_position(old_request, request, result):
    policy = 'native_frozen_position_policy'
    if old_request.get(policy) == request.get(policy):
        return True
    # A changed producer policy applies only where the original execution
    # recorded the affected owner. Missing owner evidence requires a fresh run.
    execution = result.get('execution') or {}
    resident = execution.get('resident') or {}
    packing = resident.get('packing_audit')
    return (isinstance(packing, dict)
            and 'dense_affine_gated_numerical_identity' not in packing)


def _math_request(value):
    from tt_finetune.runtime.native_data_binding import numerical_request
    # The saved binding uses JSON arrays for the tuples in a live request.
    # Compare both sides in the same representation as the binding writer.
    result = numerical_request(json.loads(json.dumps(value, default=str)))
    result.pop('source_observation_profile', None)
    return result


def _config(path):
    import yaml
    value = yaml.safe_load(Path(path).read_text())
    # This is the Source worker's output destination, not a training setting.
    value.pop('project_dir', None)
    # Generated dataset paths relocate between preparations. Compare their
    # actual contents as well as the exact prepared tensor words below.
    for name in ('train_files', 'validation_files'):
        if isinstance(value.get(name), list):
            value[name] = [_pin(path)['sha256'] for path in value[name]]
    return value


def _same_batches(left, right):
    import torch
    a = torch.load(left, map_location='cpu', weights_only=True)
    b = torch.load(right, map_location='cpu', weights_only=True)
    if len(a) != len(b):
        return False
    for one, two in zip(a, b, strict=True):
        if one.keys() != two.keys():
            return False
        for key, x in one.items():
            y = two[key]
            if isinstance(x, torch.Tensor):
                if (not isinstance(y, torch.Tensor) or x.dtype != y.dtype
                        or x.shape != y.shape or x.stride() != y.stride()
                        or not torch.equal(x.contiguous().reshape(-1).view(torch.uint8),
                                           y.contiguous().reshape(-1).view(torch.uint8))):
                    return False
            elif x != y:
                return False
    return True


def _verify_captured_images(capture_path, request_path, capture, lineage, owner):
    source = capture_path.parent
    binaries = lineage['immutable_binaries']
    if 'complete_used_GenericOp_census' in owner:
        census = _read(owner['complete_used_GenericOp_census']['path'])
        census_pin = owner['complete_used_GenericOp_census']
        if _pin(census_pin['path']) != census_pin:
            raise ValueError('Saved Source image census changed')
        images = {item['image']['binary_id']: item['image'] for item in census['source_modules']}
        if images.keys() != {item['binary_id'] for item in binaries}:
            raise ValueError('Saved Source image census is incomplete')
        for image in binaries:
            if _pin(source/'binaries'/image['filename'])['sha256'] != images[image['binary_id']]['sha256']:
                raise ValueError('Saved Source numerical image changed')
        return census_pin
    if 'immutable_source_images' in capture:
        if (owner['status'] != 'NATIVE_OWNER_DESCRIPTOR_PENDING'
                or owner['actual_source_events_and_images_unchanged'] is not True):
            raise ValueError('Saved Source owner status changed')
        if capture['immutable_source_images'] != seal_source_images(source, lineage):
            raise ValueError('Saved Source image seal differs from observed binaries')
        return _pin(capture_path)
    # Some adapter-only Source recordings reach executable metadata and
    # lowering without emitting the separate high-level owner census.
    stage = source.parent
    worker = stage/'metadata-worker'
    request = worker/'request.json'
    result = _read(worker/'supervision.json')
    prior = _read(stage/'lowered/BEFORE_OWNERSHIP.json')
    if (owner['status'] != 'NATIVE_OWNER_DESCRIPTOR_PENDING'
            or owner['actual_source_events_and_images_unchanged'] is not True
            or result['returncode'] != 0 or result['safety_event'] is not None
            or prior['source'] != _pin(request_path)
            or prior['source_compilation_capture'] != _pin(capture_path)):
        raise ValueError('Saved Source lacks its completed original metadata boundary')
    metadata = _read(request)
    index = _read(Path(metadata['output'])/'index.json')
    if set(index) != {image['sha256'] for image in metadata['images']}:
        raise ValueError('Saved compiled image decoder index is incomplete')
    for original, recorded in zip(binaries, metadata['images'], strict=True):
        if _pin(source/'binaries'/original['filename']) != recorded:
            raise ValueError('Saved Source numerical image changed')
        entry = index[recorded['sha256']]
        if _pin(entry['path']) != entry:
            raise ValueError('Saved Source decoded image changed')
    return _pin(request)


def _verify_same_checkout_source_inputs(old_request, request, changed_inputs, checkout):
    """Recover exact old bytes for changed post-capture placement functions."""
    import ast
    import subprocess

    from .bindings import source_fingerprint

    namespace = 'native_engine:'
    # These functions run after Source publishes the captured numerical images.
    # Retain top-level executable code, imports and existing function signatures.
    bodies = {
        'assembly.py': {'lower_capture'},
        'bindings.py': set(),
        'deferred_phi_reservation.py': {'prepare_original_state_transfer'},
        'interface_owner_retirement.py': {'prepare_before_linking'},
        'memory_policy.py': {'select'},
        'optimization_continuity.py': {'_replay_compact_initialization', '_verify_recorded_retirement'},
        'preparation_lifetimes.py': {'restore_disjoint_epoch_reset_targets'},
        'source_prefix_initialization.py': {'prepare_original_source_prefix', 'original_source_prefix_retry'},
        'source_reuse.py': {'_reuse_completed_source_preparation'},
        'tiled_concat.py': {'restore'},
        'original_runtime_authority.py': {'matches_recorded_paged_runtime', 'matches_retained_preparation_runtime'},
    }
    new_functions = {
        'memory_policy.py': {'pre_model_command_capacity'},
        'source_prefix_initialization.py': {'compose_scoped_prefix_retirement'},
        'original_runtime_authority.py': {'matches_retained_preparation_runtime', '_matches_preparation_scope'},
        'source_reuse.py': {'_verify_same_checkout_source_inputs'},
    }
    new_constants = {
        '_RETAINED_PREPARATION_MANIFEST', '_RETAINED_COMPATIBLE_MANIFEST',
    }

    def outside_placement(name, data):
        tree = ast.parse(data, filename=name)
        definitions = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                if name == 'bindings.py' and node.name == 'compile_binding':
                    # This branch is reached only after Source capture and an
                    # actual Native preparation worker allocation failure.
                    condition = ast.parse(
                        'isinstance(error, TTOutOfMemoryError) and '
                        'warm_forward_allocator_boundary(program, failure, worker_log)',
                        mode='eval').body
                    matches = [item for item in ast.walk(node)
                               if isinstance(item, ast.If) and ast.dump(item.test) == ast.dump(condition)]
                    if len(matches) != 1:
                        raise ValueError('Cannot isolate the post-capture warm-forward placement choice')
                    matches[0].body = []
                if (node.name in new_functions.get(name, ())
                        and not node.decorator_list and not getattr(node, 'type_params', ())
                        and not node.args.defaults and not any(node.args.kw_defaults)
                        and node.returns is None
                        and all(arg.annotation is None for arg in (
                            *node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                            *filter(None, (node.args.vararg, node.args.kwarg))))):
                    continue
                if node.name in bodies.get(name, ()):
                    node.body = []
            if (name == 'original_runtime_authority.py' and isinstance(node, ast.Assign)
                    and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in new_constants and isinstance(node.value, ast.Constant)
                    and type(node.value.value) is str and len(node.value.value) == 64
                    and all(v in '0123456789abcdef' for v in node.value.value)):
                continue
            definitions.append(ast.dump(node))
        return definitions

    schema = 'PORTABLE_PACKAGE_SOURCE_SHA256_V1'
    before, after = old_request['package_sources'], request['package_sources']
    if (before.keys() != after.keys()
            or any(value['source_identity_schema'] != schema
                   or source_fingerprint(value['package_sources']) != value['source_sha256']
                   for value in (old_request, request))):
        raise ValueError('Source package closure is not sealed under one identity schema')
    different = {key for key in before if before[key] != after[key]}
    names = {key.removeprefix(namespace) for key in different if key.startswith(namespace)}
    # This exact restoration reinstates the original shared-wrapper analysis
    # after capture. Other normalization changes can alter Source code that
    # the same module exports, so never exempt the file as a whole.
    reviewed_transitions = {
        'normalization.py': (
            'a00df1a2ff23851c1242c1f5f461eb208ffc2b308a8e2d23916b5f9c21452723',
            '504eef99b9a32cea4d7cbb83eeabf8308d58229f7b17212df01c0b8ed67382d3',
        ),
        # The command-capacity check runs only in Native preparation.
        # Source kernels and capture inputs are unchanged by this handoff.
        'bindings.py': (
            'e996998f19204e8e71bd12a56f7d96d91edc714e1a77a6e6e44793fce80cfeb7',
            'fa75de67ffae0c719c80e4a3e1e6f1d32336018bd82fd299fbeac5229a3955c1',
        ),
        'memory_policy.py': (
            '173fcf071dafb1cc4d61fd5533db5890e04b249f4246879f81692760f668f499',
            'bd61c49a8760f0ad4f9410f8e92fb2fd66c79ae932ad133969b089c734ebc6f9',
        ),
        # The same idle proof is required before opening an endpoint. This
        # transition only waits for a brief foreign telemetry handle to close.
        'launch.py': (
            '75ee365fc76cc0e7ffd49354b0547345558c4e737e98fc76bf2f9576d5006c5f',
            '1c547998ead37637186c107d34be16c1f44b75d633a902d9c0cb57878290c7f1',
        ),
    }
    reviewed = {name for name, transition in reviewed_transitions.items()
                if (before.get(namespace + name), after.get(namespace + name)) == transition}
    if (len(different) != len(names) or not names <= bodies.keys() | new_functions.keys() | reviewed
            or not names):
        raise ValueError('Source package changed outside the reviewed post-capture placement functions')

    paths = {name: checkout/'native_engine'/name for name in names}
    if set(changed_inputs) != {str(path) for path in paths.values()}:
        raise ValueError('A changed Source input is outside the same canonical checkout')
    live = {}
    for name, path in paths.items():
        key = namespace + name
        if (path.is_symlink() or old_request['inputs'][str(path)] != before[key]
                or request['inputs'][str(path)] != after[key] or changed_inputs[str(path)] != before[key]):
            raise ValueError('Source input map differs from its portable package seal')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != after[key]:
            raise ValueError('Current placement source differs from its seal')
        live[name] = None if name in reviewed else outside_placement(name, data)

    git = ['git', '-C', str(checkout)]
    relative = [str(paths[name].relative_to(checkout)) for name in sorted(names)]
    try:
        if Path(subprocess.check_output(
                [*git, 'rev-parse', '--show-toplevel'], text=True).strip()) != checkout:
            raise ValueError('Source Git checkout does not own the captured paths')
        head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
        subprocess.run([*git, 'diff', '--quiet', head, '--', *relative], check=True)
        commits = subprocess.check_output(
            [*git, 'log', '--first-parent', '--format=%H', head, '--', *relative], text=True)
        for commit in commits.splitlines():
            for name in sorted(names):
                old = subprocess.check_output(
                    [*git, 'cat-file', 'blob', f'{commit}:{paths[name].relative_to(checkout)}'],
                    stderr=subprocess.DEVNULL)
                if (hashlib.sha256(old).hexdigest() != before[namespace + name]
                        or name not in reviewed and outside_placement(name, old) != live[name]):
                    break
            else:
                return dict(verified_old_source_git_commit=commit, verified_placement_inputs=relative,
                            historical_source_sha256=old_request['source_sha256'],
                            current_source_sha256=request['source_sha256'])
    except (OSError, subprocess.CalledProcessError, SyntaxError) as error:
        raise ValueError('Cannot verify the captured Source bytes in canonical Git') from error
    raise ValueError('No canonical Git revision matches the sealed pre-placement Source bytes')


def _reuse_completed_source_preparation(root, job, request, rejected):
    """Resume after a lowering failure without repeating completed Source work.

    CAPTURE.json is the existing atomic Source completion record. Reusing it
    does not assert Native correctness: lowering, ownership and the exact
    Native transport/state comparison must still complete normally.
    """
    from tt_finetune.runtime.native_source_capture import validate_source_completion

    for path in sorted(root.glob('compilations/*/capture/CAPTURE.json')):
        if (path.parent.parent/'DIAGNOSTIC_OUTPUTS_INVALIDATED.json').exists():
            rejected.append(dict(path=str(path),reason='EXPLICITLY_INVALIDATED_GENERATED_SOURCE_OUTPUTS'))
            continue
        source = path.parent
        if source.resolve() == job.resolve():
            continue
        try:
            old_request_path = source/'request.json'
            old_request = _read(old_request_path)
            if (_config(old_request['config']) != _config(request['config'])
                    or not _same_batches(old_request['batches'], request['batches'])):
                continue
            capture = _read(path)
            if bool(request.get('first_gradient_observation')) != bool(capture.get('first_gradient_observation')):
                continue
            lineage = _read(source/'LINEAGE.json')
            if (lineage['recording_failed'] or lineage['trace_replay']
                    or lineage.get('numerical_reference_only', False)):
                raise ValueError('Saved Source recording did not complete safely')
            source_result = _read(capture['source_result']['path'])
            if not _same_reference_request(old_request, request, source_result):
                continue
            validate_source_completion(source_result, old_request, lineage)
            for item in capture.values():
                if isinstance(item, dict) and {'path', 'sha256'} <= item.keys():
                    if _pin(item['path'])['sha256'] != item['sha256']:
                        raise ValueError('Saved Source artifact changed: '+item['path'])
            if not _compatible_frozen_position(old_request, request, source_result):
                continue
            # This also verifies the original checkpoint, adapter and sealed
            # Source worker inputs. A failed Native lowering is not permission
            # to borrow a recording whose actual inputs have since changed.
            changed = {name: expected for name, expected in old_request['inputs'].items()
                       if _pin(name)['sha256'] != expected}
            placement_proof = (_verify_same_checkout_source_inputs(
                old_request, request, changed, Path(__file__).resolve().parents[1]) if changed else None)
            raw = source/'binaries/HOST_BOUNDARY_WORDS.bin'
            if raw.stat().st_size != lineage['host_boundary_payload_bytes']:
                raise ValueError('Saved Source word recording is incomplete')
            owner = _read(capture['source_owner_descriptors']['path'])
            image_identity = _verify_captured_images(path, old_request_path, capture, lineage, owner)
            for entry in source.iterdir():
                # A new reuse receipt belongs to this request, not its parent.
                if entry.name in ('SOURCE_REUSE.json', 'SOURCE_REUSE_MISSES.json'):
                    continue
                target = job/entry.name
                if not target.exists() and not target.is_symlink():
                    target.symlink_to(entry, target_is_directory=entry.is_dir())
            receipt = dict(contract='EXACT_COMPLETED_SOURCE_REFERENCE_REUSE_V1',
                source_capture=_pin(path), source_request=_pin(old_request_path),
                verified_source_image_identity=image_identity,
                exact_Source_configuration=True, exact_SDK_and_policy=True,
                same_policy_for_all_captured_rng_frames=True,
                latest_runtime_clock_separately_verified_against_recorded_input_words=True,
                exact_input_words_including_signed_zero=True,
                all_original_Source_input_files_reverified=True,
                discarded_Source_updates_repeated=0, current_Source_execution=False,
                prior_Native_lowering_success_required=False,
                current_Native_lowering_and_transport_verification_required=True,
                Native_numerical_or_physical_acceptance=False,
                original_reference_modified=False, rejected_candidates=rejected)
            if placement_proof is not None:
                receipt['exact_previous_placement_source_bytes'] = placement_proof
            with (job/'SOURCE_REUSE.json').open('x') as stream:
                json.dump(receipt, stream, indent=2);stream.write('\n')
            return deepcopy(capture)
        except (OSError, ValueError, KeyError, TypeError) as error:
            rejected.append(dict(capture=str(path), reason=f'{type(error).__name__}: {error}'))
    return None


def reuse_source_capture(*, root, job, request, public_request):
    """Return a matching saved capture or None; never deny a cold request.

    Prefer completed Native bindings. A complete, sealed Source preparation
    also survives a later lowering failure; it still needs the current Native
    transport/state proof. Diagnostic boundaries and compiler options must match.
    """
    from .bindings import verify_completed_binding
    from tt_finetune.runtime.native_source_capture import validate_source_completion
    from tt_finetune.runtime.native_source_policy import (
        SOURCE_ALLOCATOR_AVAILABLE, SOURCE_REPLAY_CONTRACT_FIELD,
    )

    root, job = Path(root), Path(job)
    rejected = []
    for binding_path in sorted(root.glob('*/binding.json')):
        try:
            manifest = _read(binding_path)
            if manifest.get('status') not in ('COMPILED_NATIVE_EXECUTION',
                                               'QUALIFIED_PUBLIC_NATIVE_EXECUTION'):
                continue
            if _math_request(manifest['request']) != _math_request(public_request):
                continue
            capture = manifest['compilation_capture']
            if bool(request.get('first_gradient_observation')) != bool(capture.get('first_gradient_observation')):
                continue
            source = Path(capture['source_result']['path']).parent
            old_request_path = source/'request.json'
            old_request = _read(old_request_path)
            if _config(old_request['config']) != _config(request['config']):
                continue
            # Replaying a completed binding is expensive. A kernel-source
            # mismatch already makes the saved capture ineligible.
            if not _same_kernel_sources(old_request, request):
                continue
            if (old_request.get("source_numerical_policy", {}).get(SOURCE_REPLAY_CONTRACT_FIELD)
                    != request.get("source_numerical_policy", {}).get(SOURCE_REPLAY_CONTRACT_FIELD)):
                continue
            if old_request.get(SOURCE_ALLOCATOR_AVAILABLE) != request.get(SOURCE_ALLOCATOR_AVAILABLE):
                continue
            program = _read(manifest['template']['path'])
            if (program['source'] != _pin(old_request_path)
                    or program['source_compilation_capture'] != _pin(source/'CAPTURE.json')
                    or _pin(manifest['template']['path']) != manifest['template']):
                raise ValueError('Saved Source request/capture/template identity changed')
            verify_completed_binding(manifest)
            for item in capture.values():
                if isinstance(item, dict) and {'path', 'sha256'} <= item.keys():
                    if _pin(item['path'])['sha256'] != item['sha256']:
                        raise ValueError('Saved Source artifact changed: '+item['path'])
            source_result = _read(capture['source_result']['path'])
            if not _same_reference_request(old_request, request, source_result):
                continue
            if not _compatible_frozen_position(old_request, request, source_result):
                continue
            validate_source_completion(source_result, old_request,
                                       _read(capture['lineage']['path']))
            # Recheck the actual old config and frame files against the request
            # that the completed compiler artifact sealed, not mutable Python.
            for path in (old_request['config'], old_request['batches']):
                if _pin(path)['sha256'] != old_request['inputs'][path]:
                    raise ValueError('Saved Source input changed: '+path)
            if not _same_batches(old_request['batches'], request['batches']):
                continue
            # The current request/config/frames remain a separate preparation
            # record. Only missing immutable outputs are borrowed by reference.
            for entry in source.iterdir():
                # A new reuse receipt belongs to this request, not its parent.
                if entry.name in ('SOURCE_REUSE.json', 'SOURCE_REUSE_MISSES.json'):
                    continue
                target = job/entry.name
                if not target.exists() and not target.is_symlink():
                    target.symlink_to(entry, target_is_directory=entry.is_dir())
            receipt = dict(contract='EXACT_COMPLETED_SOURCE_REFERENCE_REUSE_V1',
                source_binding=_pin(binding_path), source_request=program['source'],
                source_capture=program['source_compilation_capture'],
                exact_numerical_request=True, exact_Source_configuration=True,
                exact_input_words_including_signed_zero=True, exact_SDK_and_policy=True,
                same_policy_for_all_captured_rng_frames=True,
                latest_runtime_clock_separately_verified_against_recorded_input_words=True,
                discarded_Source_updates_repeated=0, current_Source_execution=False,
                current_Native_lowering_and_transport_verification_required=True,
                original_reference_modified=False, rejected_candidates=rejected)
            with (job/'SOURCE_REUSE.json').open('x') as stream:
                json.dump(receipt, stream, indent=2);stream.write('\n')
            return deepcopy(capture)
        except (OSError, ValueError, KeyError, TypeError) as error:
            rejected.append(dict(binding=str(binding_path), reason=f'{type(error).__name__}: {error}'))
    completed = _reuse_completed_source_preparation(root, job, request, rejected)
    if completed is not None:
        return completed
    if rejected:
        with (job/'SOURCE_REUSE_MISSES.json').open('x') as stream:
            json.dump(rejected, stream, indent=2);stream.write('\n')
    return None
