"""Automatically compose existing original passes from actual program contracts.

All transforms and ownership/effect proofs are the original implementations.
This is preparation orchestration, never a model-name or saved-program lookup.
The result is a candidate, not permission to bypass numerical/physical guards.
"""

from .original_optimizer_loader import original_module
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic


def pin(path):
    path = Path(path).absolute()
    with path.open('rb') as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, 'sha256').hexdigest())


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def checked_reference(item):
    actual = pin(item["path"])
    if actual["sha256"] != item["sha256"]:
        raise ValueError(f"Original component dependency changed: {item['path']}")
    return actual


def serialized_module_abi(document):
    """Compare signed, typed external ports without comparing private operations."""
    ports = [[program["private"], program["inputs"], program["outputs"]]
             for program in document["programs"]]
    return json.dumps([document["schema_hash"], ports], sort_keys=True, allow_nan=False)


PACKED_WINDOW_CONTRACT = 'ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED'
EXACT_LAYERNORM_VALUE_REUSE = 'original_exact_layernorm_value_reuse'


def verify_layernorm_value_reuse(receipt):
    """Keep the original positive and negative owner proofs in the plan."""
    isolation = read(checked_reference(receipt)['path'])
    private_inputs = read(checked_reference(isolation['parent'])['path'])
    lowering = read(checked_reference(private_inputs['gradient_reuse_lowering'])['path'])
    ownership = read(checked_reference(lowering['HOST_proof'])['path'])
    if (isolation['status'] != 'HOST_SOURCE_PROVEN_PRIVATE_COPIES;DEVICE_UNTESTED'
            or not isolation['changes'] or not isolation['effect_checks']
            or private_inputs['program'] != isolation['parent_program']
            or private_inputs['program'] != lowering['candidate_program']
            or lowering['all_kept_operations_and_outputs_literal'] is not True
            or ownership['positive']['all_intervening_writes_disjoint'] is not True
            or ownership['negative']['injected'] is not True
            or not ownership['negative']['violations']):
        raise ValueError('Original LayerNorm reuse is missing its exact generation or isolation proof')

def original_packed_reader_scope(program):
    """Select the original window transport owner from its complete source set."""
    if program['schema'] != 'experimental_compact_training_program_variants_v3':
        return None
    catalog = read(Path(__file__).parent / 'resources/original-packed-reader-scopes.json')
    used = {op['binary_id'] for block in program['blocks'].values()
            for op in block if op['kind'] == 'submit'}
    images = {row['image']['sha256'] for row in program['modules']
              if row['image']['binary_id'] in used}
    scopes = [row for row in catalog if row['geometry'] == program['geometry']
              and images >= set(row['source_window_images'])]
    if len(scopes) > 1:
        raise ValueError('Ambiguous original packed-reader ownership')
    return scopes[0] if scopes else None


def original_deferred_direct_window_scope(program):
    """Preserve direct windows for the original shared-backward composition."""
    if (program['schema'] != 'experimental_compact_training_program_variants_v3'
            or program['trace_replay'] or program['numerical_images_modified']
            or program.get('ordinal_inputs') is not None or program['variant_schedule']['startup']
            or not program.get('source_compilation_capture')):
        return False

    from .compile_context import uses_original_variable_width_fused_scope
    request = read(checked_reference(program['source'])['path'])
    preflight = Path(request['config']).with_name('preflight_adapter.json')
    sealed = request.get('inputs', {}).get(str(preflight))
    if sealed is None or pin(preflight)['sha256'] != sealed:
        return False
    descriptor = read(preflight).get('architecture_descriptor')
    if not uses_original_variable_width_fused_scope(program['geometry'], descriptor):
        return False

    return original_shared_packed_windows(program)


def original_shared_packed_windows(program):
    """Prove that the early and late original linkers see the same row owners."""
    direct_window = original_module('prepare_direct_packed_windows11101').geometry
    early_window = original_module('prepare_packed_reader_transport_2421').window

    found = False
    for module in program['modules']:
        document = read(checked_reference(module['metadata'])['path'])
        early = early_window(document)
        if early is None:
            continue
        direct = direct_window(document)
        if (direct is None or (early['start'], early['end']) != (direct['start'], direct['end'])
                or early['uses'] != direct['uses']
                or [early['original_rows'], early['columns']] != direct['shape']):
            return False
        found = True
    return found


def original_direct_dense_window_scope(program):
    """Identify the original early window contract on fresh dense scratch."""
    return (
        'direct_placement_scope' in program
        and program['trace_replay'] is False
        and program['numerical_images_modified'] is False
        and any(item['kind'] == 'source_defined_dense_identity_v1'
                for item in program['initializers'].values())
        and original_shared_packed_windows(program)
    )


def select_callsite_private_returns(census, program):
    """Keep only reuse pairs whose public returns can retain private storage."""
    from functools import cache
    prefix = original_module('prepare_private_import_copies11262').prefix

    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}

    @cache
    def public_returns(path, digest):
        root = read(checked_reference(dict(path=path, sha256=digest))["path"])["programs"][0]
        return root, {row["global_id"]: row for row in root["outputs"]}

    @cache
    def transport(path, digest, gid):
        root, outputs = public_returns(path, digest)
        # A retained public result becomes an additional caller input in the
        # original linker. Apply the exact existing private-copy check to it.
        probe = dict(root, inputs=[*root["inputs"], outputs[gid]])
        try:
            prefix(probe, [gid])
        except AssertionError as error:
            return repr(error)
        return None

    selected, declined = [], []
    for pair in census["pairs"]:
        binary = pair["consumer_binary"]
        metadata = modules[binary]
        authority = metadata["path"], metadata["sha256"]
        _, outputs = public_returns(*authority)
        unsuitable = []
        for seam in pair["proposal"]["seams"]:
            gid = seam["consumer_value"]
            if gid in outputs:
                if seam["descriptor"] != outputs[gid]["desc"]:
                    raise ValueError("Original retained public return descriptor changed")
                reason = transport(*authority, gid)
                if reason is not None:
                    unsuitable.append(dict(gid=gid, descriptor=seam["descriptor"], reason=reason))
        if unsuitable:
            declined.append(dict(block=pair["block"], producer_event=pair["producer_event"],
                consumer_event=pair["consumer_event"], consumer_binary=binary, ports=unsuitable))
        else:
            selected.append(pair)
    return selected, declined


def packed_matrix_transport_root(document):
    roots = document['programs']
    if len(roots) != 1:
        return None
    root, = roots
    allowed = {'ToLayoutOp', 'DeallocateOp', 'PadOp', 'ReshapeOp', 'PermuteOp', 'ConcatOp'}
    kinds = {op['type_type'] for op in root['operations']}
    if (root['inputs'] and len(root['outputs']) == 1
            and 'ConcatOp' in kinds and kinds <= allowed):
        return root
    return None


def original_direct_window_modules(program):
    geometry = original_module('prepare_direct_packed_windows11101').geometry

    active = {op['binary_id'] for block in program['blocks'].values()
              for op in block if op['kind'] == 'submit'}
    return {module['image']['binary_id'] for module in program['modules']
            if module['image']['binary_id'] in active
            and geometry(read(module['metadata']['path'])) is not None}


def original_aligned_ordinal_packing(program):
    """Keep the original aligned route where the sealed compact owner applies."""
    if (program['schema'] != 'experimental_compact_training_program_variants_v3'
            or program['trace_replay'] or not program.get('ordinal_inputs')
            or program['variant_schedule']['startup'] or not program.get('source_compilation_capture')):
        return set()
    from .compile_context import original_native_options, original_parallel_affine_rotary_compile_inputs
    aligned = original_module('prepare_packed_window_candidate_663').window
    external = original_module("prepare_external_packed_windows11148").geometry

    request = read(checked_reference(program['source'])['path'])
    options = request.get('native_compile_options', {})
    if (options.get('enable_const_eval') is not False
            or options.get('experimental-enable-dram-space-saving-optimization') is not True):
        return set()
    preflight = Path(request['config']).with_name('preflight_adapter.json')
    sealed = request.get('inputs', {}).get(str(preflight))
    if sealed is None or pin(preflight)['sha256'] != sealed:
        return set()
    descriptor = read(preflight).get('architecture_descriptor')
    capture = read(checked_reference(program['source_compilation_capture'])['path'])
    checkpoint = capture['checkpoint']
    geometry = program['geometry']
    inputs = original_parallel_affine_rotary_compile_inputs(checkpoint, geometry, descriptor)
    if (not inputs or any(request['inputs'].get(str(path)) != pin(path)['sha256'] for path in inputs)
            or options != original_native_options(checkpoint, geometry=geometry, source_descriptor=descriptor)):
        return set()

    roots = {}
    has_smaller_window = False
    for module in program['modules']:
        document = read(checked_reference(module['metadata'])['path'])
        packer = packed_matrix_transport_root(document)
        if packer is not None:
            roots[module['image']['binary_id']] = packer
        wide = external(document)
        if wide is None:
            continue
        tight = aligned(document)
        if (tight is None or tight['shape'] != wide['shape']
                or not (wide['start'] <= tight['start'] < tight['end'] <= wide['end'])):
            return set()
        has_smaller_window |= tight['end'] - tight['start'] < wide['end'] - wide['start']
    return set(roots) if has_smaller_window else set()


def packed_window_runtime_contract(program, report):
    """Bind the original literal transport proof to the actual module images."""
    changed = report['changed']
    if (not changed or report['changed_modules'] != len(changed)
            or report['no_numerical_operation_rewrite'] is not True
            or report['signed_zero_JSON_attributes_preserved'] is not True):
        raise ValueError('Original packed-window effect proof is incomplete')
    modules = {row['image']['binary_id']: row['image'] for row in program['modules']}
    rows = []
    for row in changed:
        binary_id = row['binary_id']
        source = row['original']['image']
        selected = row['candidate']
        if (source['binary_id'] != binary_id or source['sha256'] == selected['sha256']
                or modules[binary_id] != dict(binary_id=binary_id, **selected)):
            raise ValueError('Original packed-window result differs from the executable module')
        rows.append(dict(binary_id=binary_id, source_sha256=source['sha256'],
                         selected_sha256=selected['sha256']))
    if len({row['binary_id'] for row in rows}) != len(rows):
        raise ValueError('Ambiguous original packed-window module')
    return dict(contract='SOURCE_VERIFIED_ALIGNED_PACKED_WINDOW_TRANSPORT_V1', modules=rows)


def phased_packed_window_sources(report):
    """Bind the original aligned-window worker and binary rewriter used by its receipt."""
    producer = original_module('prepare_generic_packed_window_701')
    selector = original_module('prepare_packed_window_candidate_663')

    root = Path(producer.__file__).resolve().parent
    parent = read(checked_reference(report['parent_run'])['path'])
    if (report['producer'] != pin(producer.__file__)
            or report['rewriter'] != pin(root / 'packed_window_before_layout_662')
            or parent['program'] != checked_reference(parent['program'])):
        raise ValueError('Phased packed windows lost their original compiler or input identity')
    return [report[key] for key in ('parent_run', 'program', 'producer', 'rewriter')] + [
        pin(root / 'packed_window_before_layout_662.cpp'), pin(selector.__file__)]


def original_single_return_layout_pairs(program, pairs, selections):
    """Admit verified single-return layout fanout to the original writer proof."""
    from collections import defaultdict
    from functools import cache

    from .bf16_shared_slice_layout import _slice_port

    scope = program.get('direct_physical_boundaries')
    if scope is None or program['variant_schedule']['startup'] or len(program['variant_schedule']['cycle']) != 1:
        return set()
    modules = {row['image']['binary_id']: row for row in program['modules']}
    layouts = {row['label']: row for row in program['layouts']}
    packed_ports = set()
    backward_producers = set()
    backward_consumers = set()
    for row in selections:
        if row['pass_name'] == 'original_direct_packed_windows':
            review = read(checked_reference(row['result'])['path'])
            for change in review['changes']:
                image = change['after']['image']
                if modules.get(image['binary_id'], {}).get('image') == image:
                    packed_ports.add((image['binary_id'], change['window']['old_input_id']))
        if row['pass_name'] == 'original_shared_backward_value_reuse':
            linked = program.get('experimental_shared_backward_reuse', {}).get('proof')
            if linked is None:
                continue
            proof = read(checked_reference(linked)['path'])
            positive, negative = proof.get('positive', {}), proof.get('negative', {})
            if (positive.get('all_intervening_writes_disjoint') is not True
                    or positive.get('three_evolving_cycles_checked') is not True
                    or negative.get('injected') is not True
                    or negative.get('all_intervening_writes_disjoint') is not False
                    or 'source_binding' not in proof):
                continue
            link_input = read(checked_reference(proof['source_binding'])['path'])
            role_review = link_input.get('caller_role_review')
            if role_review is None:
                continue
            roles = read(checked_reference(role_review)['path'])
            if (roles.get('candidate_program') != link_input['program']
                    or roles.get('no_numerical_image_or_arithmetic_change') is not True):
                continue
            for callsite in proof.get('selections', ()):
                name = callsite['block']
                backward_consumers.add((name, callsite['consumer_event'], callsite['consumer_binary'], 0))
                backward_producers.update((name, seam['producer_event'], seam['producer_binary'], 0)
                                          for seam in callsite['imports'])

    @cache
    def layout_port(label):
        layout = layouts[label]
        binary = layout['binary_id']
        document = read(checked_reference(modules[binary]['metadata'])['path'])
        root = document['programs'][layout['program']]
        return layout, root, root['inputs'][layout['port']]

    @cache
    def transport_role(label):
        layout, root, port = layout_port(label)
        binary = layout['binary_id']
        memory = port['desc']['layout']['memory_desc']
        if (memory['storage_type'] != 'Device' or memory['tile_shape'] != {'y': 1, 'x': 1}
                or memory['memory_config'] != {'tensor_memory_layout': 'Interleaved', 'buffer_type': 'DRAM'}):
            return None
        if (binary, port['global_id']) in packed_ports:
            return 'forward'
        if memory['data_type'] == 'Int32':
            loss = _slice_port(root)
            if loss is not None and layout['port'] != loss[0]['port']:
                return 'head_loss_and_top_gradient'
        return None

    accepted = set()
    by_block = scope['phase_partitions']
    definitions = {}
    submit_uses = defaultdict(list)
    for name in by_block:
        owners = defaultdict(list)
        for index, event in enumerate(program['blocks'][name]):
            for cell in event['outputs']:
                owners[cell].append((index, event['kind']))
            if backward_producers and event['kind'] == 'submit':
                for cell in event['inputs']:
                    submit_uses[name, cell].append((name, index, event['binary_id'], event['program']))
        definitions[name] = owners
    for pair in pairs:
        name, cell = pair['block'], pair['consumer_input']
        if name not in by_block:
            continue
        leader, follower = pair['producer_event'], pair['consumer_event']
        block = program['blocks'][name]
        first, later = block[leader], block[follower]
        owners = definitions[name][cell]
        if (len(owners) != 1 or owners[0][1] != 'submit'
                or first['kind'] != 'toLayout' or later['kind'] != 'toLayout'
                or first['inputs'] != [cell] or later['inputs'] != [cell]
                or first['retain_option'] != 1 or later['retain_option'] != 1):
            continue
        role = transport_role(first['layout'])
        if role is not None and role != transport_role(later['layout']):
            continue
        if role is None and backward_producers:
            first_uses = submit_uses[name, pair['producer_cell']]
            later_uses = submit_uses[name, pair['consumer_output']]
            first_desc = layout_port(first['layout'])[2]['desc']
            memory = first_desc['layout']['memory_desc']
            if (len(first_uses) == len(later_uses) == 1 and first_uses[0] in backward_producers
                    and later_uses[0] in backward_consumers
                    and first_desc == layout_port(later['layout'])[2]['desc']
                    and memory['data_type'] == 'BFloat16' and memory['storage_type'] == 'Device'
                    and memory['tile_shape'] == {'y': 1, 'x': 1}
                    and memory['memory_config'] == {'tensor_memory_layout': 'Interleaved', 'buffer_type': 'DRAM'}):
                role = 'backward_with_rematerialization'
        if role is not None and any(
                phase['phase'] == role
                and phase['start_event'] <= owners[0][0] < leader < follower < phase['end_event_exclusive']
                for phase in by_block[name]):
            accepted.add((name, follower))
    return accepted


class OriginalOptimizationPipeline:
    """Internal fixed pipeline; applicability comes from original proofs."""

    def __init__(self, *, source_root, directory, metadata_helper=None, isolated_runtime=True,
                 supervised=False, environment=None):
        self.source_root = Path(source_root).resolve(strict=True)
        self.directory = Path(directory).absolute()
        self.directory.mkdir(exist_ok=False)
        self.records = []
        self.metadata_helper = metadata_helper
        self.isolated_runtime = isolated_runtime
        self.supervised = supervised
        self.environment = environment
        self.package_helpers = None
        if (self.source_root / "PACKAGE_BINDING.json").is_file():
            from native_engine.original_optimizer_loader import OriginalHelpers

            self.package_helpers = OriginalHelpers(self.source_root)

    def command(self, name, *arguments, timeout=600, proof_runner=None, proof_runner_args=(), bound_original=None):
        source = self.source_root / name
        if name == 'prepare_native_private_pure_reuse10918.py' and proof_runner is None:
            proof_runner = Path(__file__).with_name('outer_layout_proof.py').resolve()
        if self.package_helpers is not None and bound_original is not None:
            if proof_runner or proof_runner_args:
                raise ValueError("Bound optimizer adapter does not admit a second wrapper")
            command = self.package_helpers.bound_command(source, original=bound_original, arguments=arguments)
        elif self.package_helpers is not None:
            command = self.package_helpers.child_command(source, arguments,
                wrapper=proof_runner, wrapper_arguments=proof_runner_args)
        else:
            command = [sys.executable, "-B"]
            if proof_runner is not None:
                command += [str(proof_runner), *proof_runner_args]
            command += [str(source), *map(str, arguments)]
        log = self.directory / (f"{len(self.records):02d}-" + source.stem + ".log")
        before = pin(source)
        before_runner = None if proof_runner is None else pin(proof_runner)
        started = monotonic()
        with log.open("x") as stream:
            result = subprocess.run(command, cwd=self.source_root,
                                    stdout=stream, stderr=subprocess.STDOUT, timeout=timeout,
                                    env=self.environment)
        command_seconds = monotonic() - started
        if pin(source) != before:
            raise RuntimeError("Original optimization source changed during preparation")
        record = dict(source=before, command=command, log=pin(log), exit_code=result.returncode,
                      command_wall_seconds=command_seconds)
        if before_runner is not None:
            if pin(proof_runner) != before_runner:
                raise RuntimeError("Original proof runner changed during preparation")
            record['proof_runner'] = before_runner
        self.records.append(record)
        save(self.directory / f"COMMAND-{len(self.records):02d}.json", record)
        if result.returncode:
            raise RuntimeError(f"Original pass failed: {source.name}; preserved log: {log}")

    def _binding(self, program, name, *, previous_binding=None):
        folder = self.directory / name
        folder.mkdir()
        save(folder / "PROGRAM.json", program)
        request = read(previous_binding) if previous_binding is not None else {}
        request["program"] = pin(folder / "PROGRAM.json")
        save(folder / "RUN.json", request)
        return folder / "RUN.json"

    def _opaque_value_runner(self, binding):
        from . import cached_destination_census

        program = read(checked_reference(read(binding)["program"])["path"])
        for module in program['modules']:
            metadata = read(checked_reference(module['metadata'])['path'])
            if any(cached_destination_census.has_cached_destination(body)
                   for body in metadata['programs'] if not body.get('private', False)):
                return Path(cached_destination_census.__file__).resolve()
        return None

    def _value_census(self, name, binding, output):
        timeout = 600
        if name == 'inspect_native_repeated_math10913.py':
            # Keep the complete per-callsite proof for deeper schedules. A
            # valid multi-batch graph can exceed the usual ten-minute limit
            # even when immutable metadata is loaded only once.
            runner = Path(__file__).with_name('outer_layout_proof.py').resolve()
            timeout = 1800
        else:
            runner = self._opaque_value_runner(binding)
        self.command(name, '--binding', binding, '--output', output, proof_runner=runner, timeout=timeout)

    def repeated_value_census(self, program, binding, output):
        """Select the original census for the actual recurring schedule."""
        has_startup = bool(program['variant_schedule']['startup'])
        name = ('inspect_native_repeated_math10913.py' if has_startup
                else 'inspect_native_repeated_reductions10570.py')
        self._value_census(name, binding, output)
        return read(output)

    def bind_direct_schedule_after_link(self, previous, current, binding, *, stage,
                                        rederive_completion=False):
        """Refresh the shared physical handoff after an instruction-preserving link."""
        if current is previous or 'direct_placement_scope' not in previous:
            return current, binding
        from .direct_placement import bind_optimized_phases
        from .planning import verify_direct_placement

        phases = previous['direct_physical_boundaries']['phase_partitions']
        blocks = {name: previous['blocks'][name] for name in phases}
        verify_direct_placement(previous, phases, blocks)
        if any(len(block) != len(current['blocks'][name]) for name, block in blocks.items()):
            raise ValueError('Original link requires an explicit remap of the compiler phase boundaries')
        current = bind_optimized_phases(previous, current, rederive_completion=rederive_completion)
        return current, self._binding(current, stage, previous_binding=binding)

    def compose(self, program, *, complete_private_layout=False, host_replay_guard=None):
        """Run and seal the original passes using the verified program interface."""
        from .normalization import DIRECT_PRIVATE_PREFIX, POSTLINK_PRIVATE_PREFIX
        from .original_direct_paged import BINDING

        prefix = program.get(DIRECT_PRIVATE_PREFIX)
        typed_private_prefix = (prefix is not None and POSTLINK_PRIVATE_PREFIX not in program
                                and read(checked_reference(prefix)["path"]).get("trusted_metal_root") is not None)
        if BINDING in program:
            from .original_direct_paged import verified_recording

            recording = verified_recording(program)
            initial = self._binding(program, 'input')
            result = self.restore_original_paged_attention(program, initial, recording, direct=True)
        elif 'direct_placement_scope' in program and (prefix is None or typed_private_prefix):
            if original_direct_dense_window_scope(program):
                # A declined compound rewrite can leave intermediate files.
                # Keep its receipts separate from the other applicable passes.
                dense = OriginalOptimizationPipeline(source_root=self.source_root,
                    directory=self.directory.with_name(self.directory.name + '-original-dense'),
                    metadata_helper=self.metadata_helper, isolated_runtime=self.isolated_runtime,
                    supervised=self.supervised)
                current = dict(program)
                current.setdefault('image_replacement_scope', 'FRESH_COMPILED_TYPED_TRAINING_BINDING')
                result = dense.restore_direct_dense_composition(current, dense._binding(current, 'input'))
                if result is not None:
                    result = _seal_composition(dense, result, host_replay_guard=host_replay_guard)
                    return self.restore_direct_phased_coefficients(result, host_replay_guard=host_replay_guard)
            result = self._compose_typed_schedule(program, complete_private_layout=complete_private_layout,
                                                  host_replay_guard=host_replay_guard)
            return self.restore_direct_phased_coefficients(result, host_replay_guard=host_replay_guard)
        else:
            result = self.apply(program)
        return _seal_composition(self, result, host_replay_guard=host_replay_guard)

    def _compose_typed_schedule(self, program, *, complete_private_layout, host_replay_guard):
        """Optimizations with the compiler's explicit fixed phase boundaries."""
        from .adjacent_backward_reuse import PASS_NAME as adjacent_pass
        from .source_prefix_initialization import DIRECT_STREAMED_PASS, bind_direct_streamed_prefixes
        current = dict(program)
        current.setdefault('image_replacement_scope', 'FRESH_COMPILED_TYPED_TRAINING_BINDING')
        original_binding = binding = self._binding(current, 'input')
        selections = []
        directory, metadata_helper = self.directory, self.metadata_helper
        current, binding = self.restore_packed_matrix_transports(current, binding, selections)
        adjacent = self.restore_original_adjacent_backward(current, binding)
        if adjacent is not None:
            current, review = adjacent
            binding = self._binding(current, 'after-original-adjacent-direct-bindings',
                                        previous_binding=binding)
            selections.append(dict(pass_name=adjacent_pass, result=pin(review)))
        else:
            census = directory / 'exact-generation-census.json'
            candidates = self.repeated_value_census(current, binding, census)
            retained = None
            if (candidates['pairs'] and not current['variant_schedule']['startup']
                    and current.get('original_compiled_threefry_inputs') is None):
                retained = self.reuse_exact_callsite_values(binding, compiled_roles=True)
            if retained is None:
                current, binding = self.restore_shared_backward(current, binding, selections,
                    census=census, candidates=candidates)
            else:
                previous = current
                current = read(retained / 'PROGRAM.json')
                binding = self._binding(current, 'after-original-callsite-value-reuse')
                current, binding = self.bind_direct_schedule_after_link(
                    previous, current, binding, stage='after-original-callsite-value-bindings',
                    rederive_completion=True)
                selections.append(dict(pass_name='original_shared_backward_value_reuse',
                                       result=pin(retained / 'ISOLATION_REVIEW.json')))
        current, binding = self.restore_FP32_handoffs(current, binding, selections)
        current, binding = self.restore_direct_packed_windows(current, binding, selections)
        layout_result, layout_binding = current, binding
        layout_passes = {'original_FP32_layout_flow', 'original_packed_matrix_transport',
                         'original_direct_packed_windows'}
        current, binding = self.restore_outer_layout_reuse(current, binding, selections,
            has_startup=bool(current['variant_schedule']['startup']), repeated_outputs=not complete_private_layout)
        if any(row['pass_name'] == 'original_outer_layout_generation_reuse' for row in selections):
            # The original linker has already proved the selected generations.
            # Keep its result if the independent long-attention owner declines.
            layout_result, layout_binding = current, binding
            layout_passes.add('original_outer_layout_generation_reuse')
        placement_input = current
        current, binding = self.restore_rectangular_attention(current, binding, selections)
        if not any(row['pass_name'] == 'original_resident_attention_backward' for row in selections):
            passes = {row['pass_name'] for row in selections}
            if (current.get('original_finite_streamed_reset_horizon') is True
                    and not current['variant_schedule']['startup']
                    and {'original_rectangular_attention_output_rows',
                         'original_attention_statistics_rematerialization',
                         'original_shared_backward_value_reuse'} <= passes):
                # This invocation already proved the original row kernels and
                # observable statistics. Preserve them if the independent long
                # backward route declines. Keep the exact generated reset owners.
                staged, prefix = bind_direct_streamed_prefixes(
                    current, directory=directory, require_generated_startup=True)
                if prefix is not None:
                    staged['experimental_owned_forward'] = dict(staged['experimental_owned_forward'],
                        original_numerical_contract_retained_by_component_evidence=True)
                    current, binding = self.bind_direct_schedule_after_link(
                        placement_input, staged, binding, stage='after-original-rectangular-streamed-binding')
                    selections.append(dict(pass_name=DIRECT_STREAMED_PASS, result=prefix))
                    self.record_selection(original_binding, binding, selections)
                    return _seal_composition(self, current, host_replay_guard=host_replay_guard,
                                             preceding=program.get('original_optimization_composition'))
            if not program['variant_schedule']['startup'] and any(
                    row['pass_name'] == 'original_shared_backward_value_reuse' for row in selections):
                # The original single-body linker proves backward reuse without
                # requiring the separate long-attention numerical owner.
                selected = [row for row in selections if row['pass_name'] in
                            layout_passes | {'original_shared_backward_value_reuse'}]
                layout_result, layout_binding = self.restore_direct_shared_loss(
                    layout_result, layout_binding, selected)
                # A private loss predicate can be compacted independently of
                # attention. Seal it before ordinal readers certify the module
                # roster so their proof covers the final loss images as well.
                layout_result, layout_binding = self.restore_head_loss_compaction(
                    layout_result, layout_binding, selected, cached_only=True)
                if layout_result['numerical_images_modified'] is False:
                    # This staging transport depends on the typed creator and
                    # actual destination layout, independent of attention owners.
                    staged, prefix = bind_direct_streamed_prefixes(
                        layout_result, directory=directory, require_generated_startup=True)
                    if prefix is not None:
                        layout_result, layout_binding = self.bind_direct_schedule_after_link(
                            layout_result, staged, layout_binding, stage='after-original-streamed-prefix')
                        selected.append(dict(pass_name=DIRECT_STREAMED_PASS, result=prefix))
                self.record_selection(original_binding, layout_binding, selected)
                return _seal_composition(self, layout_result, host_replay_guard=host_replay_guard,
                                         preceding=program.get('original_optimization_composition'))
            if not any(row['pass_name'] in (adjacent_pass, 'original_shared_backward_value_reuse')
                       for row in selections):
                selected_layout = [row for row in selections if row['pass_name'] in layout_passes]
                layout_result, layout_binding = self.restore_phased_packed_windows(
                    layout_result, layout_binding, selected_layout)
                self.record_selection(original_binding, layout_binding, selected_layout)
                if selected_layout:
                    return _seal_composition(self, layout_result, host_replay_guard=host_replay_guard)
                return program
            reuse = 'original_shared_backward_value_reuse'
            compatible = [row for row in selections
                          if row['pass_name'] in layout_passes | {reuse}]
            if ('direct_phased_input_completion' in layout_result
                    and any(row['pass_name'] == reuse for row in compatible)
                    and not any(row['pass_name'] == 'original_outer_layout_generation_reuse'
                                for row in compatible)):
                # The phased packed route owns a different transport proof
                # from whole-attention. Keep the original backward link if
                # its callsites survive that independently verified transport.
                phased = OriginalOptimizationPipeline(source_root=self.source_root,
                    directory=directory / 'phased-shared-backward', metadata_helper=metadata_helper,
                    isolated_runtime=self.isolated_runtime, supervised=self.supervised)
                phased.records.extend(self.records)
                candidate, linked = phased.restore_phased_packed_windows(
                    layout_result, layout_binding, compatible)
                if candidate.get('original_packed_window_transport') is not None:
                    phased.record_selection(original_binding, linked, compatible)
                    return _seal_composition(phased, candidate, host_replay_guard=host_replay_guard)
            # Without the original whole-attention contract, keep the standalone
            # FP32 handoff on the unmodified numerical inputs.
            self.record_selection(original_binding, binding, [])
            fallback = OriginalOptimizationPipeline(source_root=self.source_root,
                directory=directory / 'standalone-FP32-handoffs', metadata_helper=self.metadata_helper,
                isolated_runtime=self.isolated_runtime, supervised=self.supervised)
            return fallback._compose_layout_only(program, host_replay_guard=host_replay_guard)
        current, prefix = bind_direct_streamed_prefixes(current, directory=directory)
        if prefix is not None:
            binding = self._binding(current, 'original-streamed-prefix')
            selections.append(dict(pass_name=DIRECT_STREAMED_PASS, result=prefix))
        current, binding = self.restore_projection_output_layouts(current, binding, selections)
        current, binding = self.restore_head_loss_compaction(current, binding, selections)
        current, binding, _, _ = self.restore_optimizer_handoff(
            current, binding, selections, compiled_ports=True)
        current, binding = self.restore_attention_variants(current, binding, selections)
        from .direct_placement import bind_optimized_phases

        current = bind_optimized_phases(placement_input, current)
        binding = self._binding(current, 'after-original-direct-attention-bindings', previous_binding=binding)
        self.record_selection(original_binding, binding, selections)
        return _seal_composition(self, current, host_replay_guard=host_replay_guard,
                                 preceding=program.get('original_optimization_composition'))

    def _compose_layout_only(self, program, *, host_replay_guard):
        """Keep the separately proven FP32 handoff when a compound link declines."""
        current = dict(program)
        current.setdefault('image_replacement_scope', 'FRESH_COMPILED_TYPED_TRAINING_BINDING')
        original_binding = self._binding(current, 'input')
        selections = []
        current, binding = self.restore_FP32_handoffs(current, original_binding, selections)
        current, binding = self.restore_phased_packed_windows(current, binding, selections)
        self.record_selection(original_binding, binding, selections)
        if selections:
            return _seal_composition(self, current, host_replay_guard=host_replay_guard)
        return program

    def apply(self, program):
        current = deepcopy(program)
        # Older pass1067 appends a descriptive lineage string. Newer compiler
        # IRs omit that optional field; adding its description grants no image,
        # alias, numerical or execution permission.
        current.setdefault('image_replacement_scope',
            'ORIGINAL_SOURCE_NUMERICAL_BODY_WITH_TYPED_INTERFACE_PREPARATION')
        original = self._binding(current, "input")
        binding = original
        selections = []
        if original_direct_dense_window_scope(current):
            dense = self.restore_direct_dense_composition(current, original)
            if dense is None:
                raise ValueError('Recorded original dense composition did not reproduce')
            return dense
        recording = current.get('source_HOST_creation_lowering', {}).get('original_paged_recorded_Full')
        if recording is not None:
            return self.restore_original_paged_attention(current, original, recording)
        from .original_attention_variants import READER_TRANSPORT_PASS, restore_reader_transport

        reader_transport = restore_reader_transport(current, source_root=self.source_root,
            directory=self.directory / 'original-attention-reader-transport')
        if reader_transport is not None:
            current, review = reader_transport
            binding = self._binding(current, 'after-original-attention-reader-transport')
            selections.append(dict(pass_name=READER_TRANSPORT_PASS, result=pin(review)))
            # The original reader composition used the original FP32 layout
            # flow without promoting private backward values into forward DRAM.
            current, binding = self.restore_original_FP32_layout(current, binding, selections)
            self.record_selection(original, binding, selections)
            return current
        scope = current.get('original_packed_reader_scope')
        aligned_ordinal_packing = scope is None and original_aligned_ordinal_packing(current)
        if not aligned_ordinal_packing and scope is None and current.get('ordinal_inputs') is not None and not current['variant_schedule']['startup']:
            ordinal = self.restore_grouped_ordinal_attention(current, binding)
            if ordinal is not None:
                current, binding, selections = ordinal
                return self.finish_optimizations(current, binding, selections, original,
                                                 preserve_ordinal_row_layout=True)
        # The original packed-window passes consume the captured images before
        # matrix and backward rewrites can change the typed window operations.
        transport = (scope or {}).get('transport', 'packed_reader')
        if transport not in {'packed_reader', 'aligned_window_before_layout'}:
            raise ValueError('Unknown original packed-window transport')
        # This Source owner kept the direct BF16 windows intact through
        # exact shared-backward linking and outer-layout reuse.
        defer_direct = scope is None and original_deferred_direct_window_scope(current)
        packed_window = (None if defer_direct else
                         self.restore_packed_windows(current, packed_reader=transport == 'packed_reader'))
        if scope is not None:
            if packed_window is None:
                raise ValueError('Original packed-window transport was not selected')
            current, packed_window_receipt = packed_window
            report = read(packed_window_receipt)
            source_images = {row['original']['image']['sha256'] for row in report['changed']}
            selected_images = {row['candidate']['sha256'] for row in report['changed']}
            if (source_images != set(scope['source_window_images'])
                    or selected_images != set(scope['optimized_window_images'])):
                raise ValueError('Original packed-reader source or optimized image set differs')
            current['original_packed_window_transport'] = packed_window_runtime_contract(current, report)
            binding = self._binding(current, 'original-qualified-direct-packed-readers')
            selections.append(dict(pass_name='original_packed_window_before_layout',
                                   result=pin(packed_window_receipt)))
            self.record_selection(original, binding, selections)
            return current
        if packed_window is not None:
            current, packed_window_receipt = packed_window
            binding = self._binding(current, 'after-packed-readers')
            selections.append(dict(pass_name='original_packed_window_before_layout',
                result=pin(packed_window_receipt)))
            adjoint = self.restore_original_attention_adjoint(current, binding)
            if adjoint is not None:
                current, binding, receipt = adjoint
                selections.append(dict(pass_name='original_exact_attention_adjoint_reuse',
                    result=pin(receipt)))
            biased = self.restore_original_biased_linear(current, binding)
            if biased is not None:
                current, binding, receipt = biased
                selections.append(dict(pass_name='original_exact_biased_linear_reuse',
                    result=pin(receipt)))
                # Compose the existing layout-only pass with the exact reuse
                # overlays. Keep the original linked producer/consumer ABIs.
                current, binding = self.restore_original_FP32_layout(current, binding, selections)
                self.record_selection(original, binding, selections)
                return current
        # The original ordinal path sliced external packed windows with SDK
        # operations before linking exact callsite values. A preceding opaque
        # transport rewrite can invalidate the original writer-effect proof.
        ordinal_reuse = (
            not aligned_ordinal_packing and packed_window is None
            and current.get('ordinal_inputs') is not None
            and not current['variant_schedule']['startup']
        )
        if ordinal_reuse:
            external_window = original_module("prepare_external_packed_windows11148").geometry

            if any(external_window(read(row['metadata']['path'])) is not None
                   for row in current['modules']):
                output = self.directory / 'original-external-packed-windows'
                self.command('prepare_external_packed_windows11148.py',
                             '--binding', binding, '--output', output)
                binding = output / 'RUN.json'
                current = read(read(binding)['program']['path'])
                selections.append(dict(pass_name='original_external_packed_windows',
                                       result=pin(output / 'REVIEW.json')))
            retained = self.reuse_exact_callsite_values(binding)
            if retained is not None:
                current = read(retained / 'PROGRAM.json')
                binding = self._binding(current, 'after-original-ordinal-callsite-reuse')
                selections.append(dict(pass_name='original_shared_backward_value_reuse',
                                       result=pin(retained / 'ISOLATION_REVIEW.json')))
                scheduled = self.schedule_attention_output_tiles(current, binding, selections)
                if scheduled is not None:
                    current, binding = scheduled
                self.record_selection(original, binding, selections)
                return current
        current, binding = self.restore_packed_matrix_transports(current, binding, selections)

        if packed_window is None:
            packed_window = self.restore_packed_windows(current)
            if packed_window is not None:
                current, packed_window_receipt = packed_window
                binding = self._binding(current, 'after-packed-windows')
                selections.append(dict(pass_name='original_packed_window_before_layout',
                    result=pin(packed_window_receipt)))
                docs = {row['image']['binary_id']: read(row['metadata']['path'])
                        for row in current['modules']}

        has_startup = bool(current['variant_schedule']['startup'])
        census = self.directory / 'exact-generation-census.json'
        # The original compiled Threefry route prepared the source callsites
        # without cross-callsite private imports. Measure the exact restored
        # profile before expanding live producer/import owners on that route.
        preserve_source_callsites = (
            current.get('original_compiled_threefry_inputs') is not None
            and current['geometry'] == {'R': 8, 'B': 1, 'S': 128}
        )
        isolated = None
        candidates = None
        if preserve_source_callsites:
            save(self.directory / 'SOURCE_CALLSITE_OWNERSHIP.json', dict(
                contract=current['original_compiled_threefry_inputs']['contract'],
                scope='RESTORE_ORIGINAL_NO_CROSS_CALLSITE_IMPORTS',
                graph=pin(self._binding(current, 'original-source-callsites')),
                cross_callsite_reuse_applied=False,
            ))
        else:
            adjacent = self.restore_original_adjacent_backward(current, binding)
            if adjacent is not None:
                from .adjacent_backward_reuse import PASS_NAME as adjacent_pass

                previous = current
                current, review = adjacent
                binding = self._binding(current, 'after-original-adjacent-backward-reuse')
                current, binding = self.bind_direct_schedule_after_link(
                    previous, current, binding, stage='after-original-adjacent-direct-bindings')
                selections.append(dict(pass_name=adjacent_pass, result=pin(review)))
            else:
                isolated = (None if has_startup or ordinal_reuse or aligned_ordinal_packing
                            else self.reuse_exact_callsite_values(binding))
                if isolated is None:
                    candidates = self.repeated_value_census(current, binding, census)
        if isolated is not None:
            previous = current
            current = read(isolated / 'PROGRAM.json')
            binding = self._binding(current, 'after-callsite-value-reuse')
            current, binding = self.bind_direct_schedule_after_link(
                previous, current, binding, stage='after-direct-callsite-retention')
            selections.append(dict(pass_name='original_shared_backward_value_reuse',
                                   result=pin(isolated / 'ISOLATION_REVIEW.json')))
        current, binding = self.restore_shared_backward(current, binding, selections,
            census=census, candidates=candidates)

        return self.finish_optimizations(current, binding, selections, original,
            packed_window_receipt=packed_window_receipt if packed_window is not None else None,
            original_direct_window_composition=defer_direct)

    def restore_shared_backward(self, current, binding, selections, *, census, candidates):
        """Apply the original exact-generation linker and private-import proof."""
        if not candidates or not candidates['pairs']:
            return current, binding
        has_startup = bool(current['variant_schedule']['startup'])
        reuse_linker = ('prepare_native_private_pure_reuse10918.py' if has_startup
                        else 'prepare_native_private_pure_reuse10639.py')
        if has_startup and candidates.get('producer') == pin(
                self.source_root / 'inspect_native_repeated_math10913.py'):
            proof_runner = Path(__file__).with_name('retained_backward_generations.py')
            expanded = self.directory / 'retained-destination-census.json'
            self.command(proof_runner, 'extend', '--census', census, '--output', expanded,
                         '--source-root', self.source_root)
            census, candidates = expanded, read(expanded)
        docs = {row['image']['binary_id']: read(row['metadata']['path'])
                for row in current['modules']}
        # Preserve the original10640 rule: extend an existing repeated-
        # value pair only for beneficial complete private subgraph replay;
        # introduce no new consumer public input/output alias. The original
        # census, literal writer certificate and linker still own the math.
        extended_path = census
        if not has_startup:
            extended_path = self.directory / 'private-generation-census.json'
            self._value_census('inspect_native_exact_pure_reuse10631.py', binding, extended_path)
        writer_contract = original_module('pure_tiled_writer_contract10630').contract
        refs = original_module('backward_shared_concat_4725').refs
        key = lambda row: (row['block'], row['producer_event'], row['consumer_event'])
        extended = {key(row): row for row in read(extended_path)['pairs']}
        picked = []
        for previous in candidates['pairs']:
            proposed = extended.get(key(previous), previous)
            root = docs[previous['consumer_binary']]['programs'][0]
            public = {value['global_id'] for value in root['inputs'] + root['outputs']}
            old_drop = set(previous['proposal']['consumer_drop_ops'])
            new_drop = set(proposed['proposal']['consumer_drop_ops'])
            additions = new_drop - old_drop
            # The original10640 accepted extension added private matrix
            # replay. Do not broaden that acceptance to newly elided
            # Generic-only regions merely because the census finds them.
            before_counts = previous['proposal']['elided_numeric_operations']
            after_counts = proposed['proposal']['elided_numeric_operations']
            matrix_extension = any(after_counts.get(kind, 0) > before_counts.get(kind, 0)
                                   for kind in ('MatmulOp', 'LinearOp'))
            private = old_drop <= new_drop and bool(additions) and matrix_extension
            for index in additions:
                operation = root['operations'][index]
                if operation['type_type'] == 'GenericOp':
                    certificate = writer_contract(operation)
                    if certificate is None:
                        private = False
                        break
                    outputs = [operation['type']['io_tensors'][certificate['output_port']]]
                else:
                    outputs = refs(operation['type'].get('out', {}))
                if any(value['global_id'] in public for value in outputs):
                    private = False
                    break
            picked.append(proposed if private else previous)
        # Original10639 requires disjoint producer/consumer module roles.
        # Its census describes possible seams, not permission to bypass
        # that linker's ABI precondition. Keep terminal-consumer groups
        # when a shared binary appears in both roles; all original effect,
        # writer, negative-control and numerical guards still execute.
        producer_modules = {row['producer_binary'] for row in picked}
        consumer_modules = {row['consumer_binary'] for row in picked}
        overlap = producer_modules & consumer_modules
        rejected_role_pairs = []
        if overlap:
            terminal_consumers = consumer_modules - producer_modules
            rejected_role_pairs = [row for row in picked
                if row['consumer_binary'] not in terminal_consumers]
            picked = [row for row in picked
                if row['consumer_binary'] in terminal_consumers]
        from .linker_applicability import compatible_consumer_pairs
        picked, consumer_abi = compatible_consumer_pairs(picked, current['modules'],
            self.source_root/reuse_linker)
        save(self.directory / 'SHARED_LINKER_APPLICABILITY.json', dict(
            original_linker_precondition='DISJOINT_PRODUCER_AND_CONSUMER_MODULE_ABIS',
            overlapping_module_ids=sorted(overlap),
            selected_pairs=len(picked), excluded_role_conflicts=len(rejected_role_pairs),
            original_consumer_ABI_precondition=consumer_abi,
            selection='ORIGINAL_LINKER_COMPATIBLE_TERMINAL_CONSUMER_GROUPS',
            original_safety_checks_unchanged=True))
        if picked:
            selected = deepcopy(candidates)
            selected['pairs'] = picked
            selected['selection_rule'] = ('ORIGINAL10913_MATMUL_REUSE_WITH_STARTUP'
                if has_startup else 'ORIGINAL10640_PRIVATE_ONLY_EXTENSIONS_OF_EXISTING_PAIRS')
            selected['base_census'] = pin(census)
            selected['private_census'] = pin(extended_path)
            census = self.directory / 'selected-generation-census.json'
            save(census, selected)
            output = self.directory / 'shared-backward'
            try:
                self.link_shared_backward(reuse_linker, census, output, picked)
            except RuntimeError:
                # The original census proposes seams; its actual writer
                # proof decides applicability. A rejected optimization
                # must not replace the unchanged valid program or weaken
                # the original check. Preserve the complete failed proof.
                proof_path=output/'HOST_PROOF.json'
                if not proof_path.is_file():raise
                rejected=read(proof_path)
                if (rejected.get('producer')!=pin(self.source_root/reuse_linker)
                        or rejected.get('census')!=pin(census)
                        or rejected.get('positive',{}).get('all_intervening_writes_disjoint')is not False
                        or not rejected['positive'].get('violations')):raise
                save(self.directory/'SHARED_LINKER_REJECTED.json',dict(
                    reason='ORIGINAL_INTERVENING_WRITER_GUARD_REJECTED_CANDIDATE',
                    original_proof=pin(proof_path),unchanged_input_program_retained=True,
                    mathematical_or_ownership_guard_bypassed=False))
                output = self.retry_startup_reuse(rejected, selected) if has_startup else None
            isolate = has_startup or 'direct_placement_scope' in current
            if output is not None and isolate:
                output = self.isolate_retained_imports(output)
            if output is not None:
                previous = current
                current = read(output / 'PROGRAM.json')
                binding = self._binding(current, 'after-shared-backward')
                current, binding = self.bind_direct_schedule_after_link(
                    previous, current, binding, stage='after-direct-shared-backward-bindings')
                result = output / ('ISOLATION_REVIEW.json' if isolate else 'RESULT.json')
                selections.append(dict(pass_name='original_shared_backward_value_reuse',
                    result=pin(result)))
        return current, binding

    def restore_direct_dense_composition(self, program, original):
        """Run the original window, callsite, layout and attention owners in order."""
        from .normalization import (INITIAL_PACKER_PASS, original_loss_compaction_prefix_ports,
                                    restore_initial_packer)
        from .original_attention_variants import READER_TRANSPORT_PASS, restore_reader_transport

        selections = []
        reader = restore_reader_transport(program, source_root=self.source_root,
                                          directory=self.directory / 'original-attention-reader-transport')
        if reader is not None:
            program, review = reader
            selections.append(dict(pass_name=READER_TRANSPORT_PASS, result=pin(review)))
        packed = self.restore_packed_windows(program, packed_reader=True)
        if packed is None:
            return None
        current, review = packed
        binding = self._binding(current, 'after-original-early-window')
        current, binding = self.bind_direct_schedule_after_link(
            program, current, binding, stage='after-original-early-window-bindings')
        selections.append(dict(pass_name='original_packed_window_before_layout', result=pin(review)))
        initializer = restore_initial_packer(current, directory=self.directory / 'original-private-initialization-packer')
        if initializer is not None:
            current, proof = initializer
            binding = self._binding(current, 'after-original-private-initialization-packer', previous_binding=binding)
            selections.append(dict(pass_name=INITIAL_PACKER_PASS, result=proof))
        current, binding = self.restore_packed_matrix_transports(current, binding, selections)
        # The original frozen loss composition kept these backward temporaries
        # local. Their exported generations compete with the private head owners
        # before the stock allocator can prepare either recurring body.
        frozen_loss_ports = original_loss_compaction_prefix_ports(current)
        linked = None if frozen_loss_ports else self.reuse_exact_callsite_values(binding)
        if linked is None:
            # Callsite splitting can be unnecessary for separately compiled
            # producer and consumer regions. Prove those existing generations
            # with the original exact reuse and private-import checks.
            previous = current
            if not frozen_loss_ports:
                census = self.directory / 'exact-generation-census.json'
                candidates = self.repeated_value_census(current, binding, census)
                current, binding = self.restore_shared_backward(
                    current, binding, selections, census=census, candidates=candidates)
            if current is previous:
                # The window rewrite has its own movement and ABI proof.
                # A failed backward ownership proof does not invalidate it.
                current['original_packed_window_transport'] = packed_window_runtime_contract(current, read(review))
                binding = self._binding(current, 'after-independent-packed-window-proof', previous_binding=binding)
        else:
            previous = current
            current = read(linked / 'PROGRAM.json')
            binding = self._binding(current, 'after-original-callsite-value-reuse')
            current, binding = self.bind_direct_schedule_after_link(
                previous, current, binding, stage='after-original-callsite-value-bindings',
                rederive_completion=True)
            selections.append(dict(pass_name='original_shared_backward_value_reuse',
                                   result=pin(linked / 'ISOLATION_REVIEW.json')))
        current, binding = self.apply_layernorm_reuse(current, binding, selections)
        current, binding = self.restore_original_FP32_layout(current, binding, selections)
        current, binding = self.restore_outer_layout_reuse(
            current, binding, selections, has_startup=bool(current['variant_schedule']['startup']))
        scheduled = self.schedule_attention_output_tiles(current, binding, selections)
        if scheduled is not None:
            previous = current
            current, binding = scheduled
            current, binding = self.bind_direct_schedule_after_link(
                previous, current, binding, stage='after-original-dense-attention-bindings')
        else:
            attention = []
            reviewed, review = self.restore_original_rectangular_rows(
                current, binding, attention, direct_input=original)
            if attention:
                reviewed, review = self.restore_original_attention_statistics(reviewed, review, attention)
            if any(row['pass_name'] == 'original_attention_statistics_rematerialization' for row in attention):
                current, binding = self.bind_direct_schedule_after_link(
                    current, reviewed, review, stage='after-original-dense-rectangular-bindings')
                selections.extend(attention)
        current, binding = self.restore_direct_shared_loss(current, binding, selections)
        current, binding = self.restore_head_loss_compaction(current, binding, selections)
        self.record_selection(original, binding, selections)
        return current

    def restore_head_loss_compaction(self, current, binding, selections, *, cached_only=False):
        from .original_head_loss_compaction import (
            PASS_NAME as compaction_pass, POINTWISE_PASS_NAME as pointwise_pass, restore as compact_head,
            restore_pointwise,
        )

        if self.metadata_helper is None:
            return current, binding
        directory, metadata_helper = self.directory, self.metadata_helper
        compacted = compact_head(current, source_root=self.source_root,
            directory=directory / 'original-head-loss-compaction', metadata_helper=metadata_helper,
            cached_only=cached_only)
        if compacted is not None:
            current, review = compacted
            binding = self._binding(current, 'after-original-head-loss-compaction')
            selections.append(dict(pass_name=compaction_pass, result=pin(review)))
            pointwise = restore_pointwise(current, compaction=pin(review), source_root=self.source_root,
                directory=directory / 'original-head-loss-pointwise', metadata_helper=metadata_helper,
                isolated_runtime=self.isolated_runtime)
            if pointwise is not None:
                current, review = pointwise
                binding = self._binding(current, 'after-original-head-loss-pointwise')
                selections.append(dict(pass_name=pointwise_pass, result=pin(review)))
        return current, binding

    def restore_direct_shared_loss(self, current, binding, selections):
        from .bf16_loss_layout import DIRECT_PASS as tiled_pass, PROOF, link as link_tiled
        from .direct_bf16_shared_slices import PASS as slice_pass, prepare as prepare_slices
        from .original_head_loss_transport import PASS_NAME as head_loss_pass

        if self.metadata_helper is None:
            return current, binding
        layout = prepare_slices(current, source_root=self.source_root,
            directory=self.directory / 'original-shared-bf16-loss', metadata_helper=self.metadata_helper)
        if layout is None:
            return current, binding
        current, review = layout
        binding = self._binding(current, 'after-original-shared-bf16-loss')
        selections.append(dict(pass_name=slice_pass, result=pin(review)))
        from .normalization import original_loss_compaction_prefix_ports

        if original_loss_compaction_prefix_ports(current):
            # The original private copy keeps the callee's independent
            # compaction and softmax lifetimes. Preserve both inputs for it.
            return current, binding
        tiled, review = link_tiled(current, self.directory / 'original-bf16-tiled-loss',
            source_root=self.source_root, metadata_helper=self.metadata_helper)
        if review is not None:
            receipt = pin(review)
            current = dict(tiled, **{PROOF: receipt})
            binding = self._binding(current, 'after-original-bf16-tiled-loss')
            selections.append(dict(pass_name=tiled_pass, result=receipt))
        if not any(row['pass_name'] == head_loss_pass for row in selections):
            current, binding = self.restore_head_loss_transport(
                current, binding, selections, stage='original-shared-loss-head-transport')
        return current, binding

    def link_shared_backward(self, linker, census, output, pairs):
        runner = Path(__file__).with_name('retained_backward_generations.py') if any(
            row.get('retained_destination_proof') for row in pairs) else None
        self.command(linker, '--census', census, '--output', output, proof_runner=runner)

    def restore_outer_layout_reuse(self, current, binding, selections, *,
                                   has_startup, repeated_outputs=False, packed_window_inputs=False,
                                   reserve_shared_loss_inputs=True):
        use_generation_proof = has_startup or repeated_outputs or packed_window_inputs
        if packed_window_inputs:
            window = original_module('prepare_packed_window_candidate_663').window

            windows = {row['image']['binary_id'] for row in current['modules']
                       if window(read(checked_reference(row['metadata'])['path'])) is not None}
            if not windows:
                return current, binding

        if repeated_outputs:
            # The compiler has proved two return positions are one logical
            # generation. Reconnect the original layout pass at those sites.
            # Other exact-value sites can have different capture lifetimes.
            owners = {}
            for block, instructions in current['blocks'].items():
                produced = set()
                for op in instructions:
                    if op['kind'] != 'submit':
                        continue
                    cells = op['outputs']
                    produced.update(cell for cell in cells if cells.count(cell) > 1)
                if produced:
                    owners[block] = produced
            if not owners and 'direct_physical_boundaries' not in current:
                return current, binding

        census_name = 'packed-input-outer-layout-census.json' if packed_window_inputs else 'outer-layout-census.json'
        outer = self.directory / census_name
        opaque_runner = self._opaque_value_runner(binding)
        if use_generation_proof:
            self.command('inspect_outer_layout_generation_reuse10912.py',
                         '--binding', binding, '--output', outer,
                         proof_runner=Path(__file__).with_name('outer_layout_proof.py').resolve(),
                         proof_runner_args=('--index-only',) if opaque_runner is None else ())
        else:
            # Original10667 was a top-level HOST census with two fixed I/O paths.
            # Bind those locations and preserve its original resource root without
            # changing a single decision or
            # effect-analysis statement. Original10668 still owns every transform.
            census_source = self.source_root / 'inspect_repeated_outer_layout10667.py'
            text = census_source.read_text()
            old_binding = "binding=M/'gptneo125-post50-FP32-layout-flow10648/RUN.json'"
            old_output = "(M/'GPTNEO125_POST50_REPEATED_LAYOUT_CENSUS10667.json')"
            old_root = 'R=Path(__file__).resolve().parent'
            original_caller = 'from exact_caller_values_5967 import ExactCallerValues'
            if any(text.count(value) != 1
                   for value in (old_binding, old_output, old_root, original_caller)):
                raise RuntimeError('Original outer-layout census I/O contract changed')
            adapted = text.replace(old_binding, 'binding=Path(' + repr(str(binding)) + ')')
            adapted = adapted.replace(old_output, '(Path(' + repr(str(outer)) + '))')
            adapted = adapted.replace(old_root, 'R=Path(' + repr(str(self.source_root)) + ')')
            adapted = adapted.replace(original_caller, original_caller + '\n'
                'from native_engine.outer_layout_proof import indexed_caller\n'
                f'ExactCallerValues = indexed_caller(ExactCallerValues, Path({str(census_source)!r}))')
            adapter = self.directory / 'bound-outer-layout-census.py'
            adapter.write_text(adapted)
            log = self.directory / 'outer-layout-census.log'
            if self.package_helpers is not None:
                command = self.package_helpers.bound_command(adapter, original=census_source,
                                                             wrapper=opaque_runner)
            else:
                command = [sys.executable, '-B']
                if opaque_runner is not None:
                    command.append(str(opaque_runner))
                command.append(str(adapter))
            with log.open('x') as stream:
                result = subprocess.run(command, cwd=self.source_root,
                                        stdout=stream, stderr=subprocess.STDOUT, timeout=600)
            save(self.directory / 'OUTER_CENSUS_IO_BINDING.json', dict(original=pin(census_source),
                bound_source=pin(adapter), binding=pin(binding), output=str(outer),
                **(dict(proof_runner=pin(opaque_runner)) if opaque_runner is not None else {}),
                replacements=4, original_resource_root_preserved=True,
                original_decisions_and_effect_analysis_unchanged=True,
                exit_code=result.returncode, log=pin(log)))
            if result.returncode:
                raise RuntimeError(f'Original outer-layout census failed; preserved log: {log}')
        matches = read(outer)
        if repeated_outputs:
            typed = original_single_return_layout_pairs(current, matches['pairs'], selections)
            pairs = [row for row in matches['pairs']
                     if (row['block'], row['consumer_event']) in typed
                     or (row['consumer_input'] in owners.get(row['block'], ())
                         and current['blocks'][row['block']][row['producer_event']]['inputs']
                         == [row['consumer_input']])]
            original_census = pin(outer)
            outer = self.directory / 'repeated-output-outer-layout-census.json'
            save(outer, dict(matches, pairs=pairs, complete_census=original_census))
            matches = read(outer)
        if packed_window_inputs:
            def feeds_original_window(block, event):
                instructions = current['blocks'][block]
                layout = instructions[event]
                if event + 1 == len(instructions):
                    return False
                reader = instructions[event + 1]
                return (layout['kind'] == 'toLayout' and reader['kind'] == 'submit'
                        and reader['binary_id'] in windows and reader['program'] == 0
                        and reader['inputs'] == layout['outputs'])

            pairs = [pair for pair in matches['pairs']
                     if current['blocks'][pair['block']][pair['producer_event']]['inputs']
                        == [pair['consumer_input']]
                     and feeds_original_window(pair['block'], pair['producer_event'])
                     and feeds_original_window(pair['block'], pair['consumer_event'])]
            complete = pin(outer)
            outer = self.directory / 'original-packed-window-input-layout-census.json'
            save(outer, dict(matches, pairs=pairs, complete_census=complete))
            matches = read(outer)
        if matches['pairs'] and 'direct_placement_scope' in current and reserve_shared_loss_inputs:
            from .direct_bf16_shared_slices import independent_outer_layout_pairs

            independent = independent_outer_layout_pairs(current, matches['pairs'])
            if len(independent) != len(matches['pairs']):
                matches = dict(matches, pairs=independent, complete_census=pin(outer))
                outer = self.directory / 'independent-outer-layout-census.json'
                save(outer, matches)
        if matches['pairs']:
            from contextlib import nullcontext
            from native_engine import outer_layout_proof
            from .cached_destination_census import immutable_caller_metadata, opaque_cached_destinations
            # Original transform has its own full-write guard and negative
            # control. Avoid invoking its mandatory nonempty transform when
            # that same guard proves every candidate inapplicable.
            if use_generation_proof:
                exact_docs = original_module("prepare_outer_layout_generation_reuse10914").exact_docs
                guard = original_module("prepare_outer_layout_generation_reuse10914").guard
                layout_linker = 'prepare_outer_layout_generation_reuse10914.py'
            else:
                exact_docs = original_module('prepare_outer_layout_generation_reuse10668').exact_docs
                guard = original_module('prepare_outer_layout_generation_reuse10668').guard
                layout_linker = 'prepare_outer_layout_generation_reuse10668.py'
            census_docs = outer_layout_proof.reuse_layout_documents(exact_docs)(current)
            indexed = outer_layout_proof.indexed_guard(guard)
            typed = None
            if packed_window_inputs:
                from .packed_optimizer_layout import MANIFEST, NONALIAS, terminal_scope, scope_guard

                if MANIFEST in current:
                    typed = terminal_scope(current, matches['pairs'])
                    indexed = scope_guard(indexed, typed)
            scope = opaque_cached_destinations() if opaque_runner is not None else nullcontext()
            with immutable_caller_metadata(), scope:
                check = indexed(current, census_docs, matches['pairs'])
            bad = {tuple(value) for value in check['rejected_producer_keys']}
            safe = [pair for pair in matches['pairs']
                    if (pair['block'], pair['producer_event']) not in bad]
            # The isolated linker verifies its own input. Release the
            # parent's decoded metadata before starting that process.
            del census_docs, check
            if typed is not None and len(safe) != len(matches['pairs']):
                # Only grant this scoped owner when every one of its inferred
                # body occurrences passes the unchanged full-span guard.
                return current, binding
            if safe:
                link_name = 'packed-input-outer-layout-reuse' if packed_window_inputs else 'outer-layout-reuse'
                output = self.directory / link_name
                # The original linker validates the full source image and lifetime
                # table; long geometry can hit the shorter HOST tool budget.
                proof_runner = Path(outer_layout_proof.__file__).resolve() if indexed is not guard else opaque_runner
                proof_args = ('--reuse-positive-layout-proof',) if indexed is not guard else ()
                typed_receipt = {}
                if typed is not None:
                    scope_path = self.directory / 'packed-optimizer-layout-scope.json'
                    save(scope_path, {NONALIAS: typed[0], MANIFEST: checked_reference(current[MANIFEST])})
                    identity = pin(scope_path)
                    proof_args += ('--packed-optimizer-layout-scope', identity['path'], identity['sha256'])
                    typed_receipt['packed_optimizer_layout_scope'] = identity
                self.command(layout_linker, '--census', outer, '--output', output, timeout=900,
                             proof_runner=proof_runner, proof_runner_args=proof_args)
                binding = output / 'RUN.json'
                previous = current
                current = read(read(binding)['program']['path'])
                if typed is not None:
                    current[NONALIAS] = typed[0]
                stage = ('after-packed-input-outer-layout-bindings' if packed_window_inputs
                         else 'after-direct-outer-layout-bindings')
                current, binding = self.bind_direct_schedule_after_link(
                    previous, current, binding, stage=stage,
                    rederive_completion=True)
                selections.append(dict(pass_name='original_outer_layout_generation_reuse',
                    result=pin(output / 'REUSE_REVIEW.json'), **typed_receipt))
        return current, binding

    def finish_optimizations(self, current, binding, selections, original, *,
                             packed_window_receipt=None, preserve_ordinal_row_layout=False,
                             original_direct_window_composition=False):
        has_startup = bool(current['variant_schedule']['startup'])
        current, binding = self.apply_layernorm_reuse(current, binding, selections)
        current, binding = self.restore_original_FP32_layout(
            current, binding, selections, preserve_ordinal_row_layout=preserve_ordinal_row_layout,
            original_direct_window_composition=original_direct_window_composition)

        current, binding = self.restore_outer_layout_reuse(
            current, binding, selections, has_startup=has_startup)
        # The direct slice variant was qualified with the existing exact
        # shared-backward layout contract. Keep the same runtime precondition.
        current, binding = self.restore_direct_packed_windows(current, binding, selections)
        scheduled = self.schedule_attention_output_tiles(current, binding, selections)
        if scheduled is not None:
            current, binding = scheduled
        else:
            current, binding = self.restore_rectangular_attention(current, binding, selections)
        current, binding = self.restore_projection_output_layouts(current, binding, selections)
        replica = self.restore_original_rms_row_replicas(current, binding)
        if replica is not None:
            binding = replica / 'RUN.json'
            current = read(read(binding)['program']['path'])
            selections.append(dict(pass_name='original_exact_RMS_backward_row_replicas',
                                   result=pin(replica / 'ROW_REPLICA_REVIEW.json')))
        if has_startup and current.get('experimental_shared_backward_reuse'):
            normalized = self.reuse_repeated_normalization(binding, current)
            if normalized is not None:
                current, result = normalized
                binding = self._binding(current, 'after-normalization-reuse')
                selections.append(dict(pass_name='original_repeated_normalization_reuse',
                    result=pin(result)))
        current, binding = self.restore_original_stochastic_mask(current, binding, selections)
        current, binding = self.restore_original_standalone_rng(current, binding, selections)
        if packed_window_receipt is not None and current.get('layout_transport_contract') == PACKED_WINDOW_CONTRACT:
            current['original_packed_window_transport'] = packed_window_runtime_contract(
                current, read(packed_window_receipt))
            binding = self._binding(current, 'packed-window-runtime-contract')
        from .tiled_concat import restore as restore_tiled_concat, restore_literal

        tiled_concat = restore_tiled_concat(self, current)
        if tiled_concat is not None:
            binding = self._binding(current, 'after-tiled-column-concat')
            selections.append(dict(pass_name='original_BF16_tiled_column_concat', result=pin(tiled_concat)))
        current, binding, literal_concat = restore_literal(self, current, binding)
        if literal_concat is not None:
            selections.append(dict(pass_name='original_BF16_tiled_column_concat', result=pin(literal_concat)))
        if self.metadata_helper is not None:
            current, binding = self.restore_original_attention_rng_indices(current, binding, selections)
            current, assembly_review = self.rewrite_row_assembly(current)
            if assembly_review is not None:
                binding = self._binding(current, "after-balanced-fp32-row-assembly")
                selections.append(dict(pass_name="balanced_fp32_row_assembly",
                                       result=pin(assembly_review)))
        from .original_head_loss_owner import PASS_NAME as head_loss_pass, restore as restore_head_loss

        head_loss = None
        if self.isolated_runtime:
            head_loss = restore_head_loss(current, source_root=self.source_root,
                directory=self.directory / 'original-head-loss-owners')
        if head_loss is not None:
            current, review = head_loss
            binding = self._binding(current, 'after-original-head-loss-owners')
            selections.append(dict(pass_name=head_loss_pass, result=pin(review)))
        current, binding, grouped, bounded_optimizer = self.restore_optimizer_handoff(
            current, binding, selections)
        if head_loss is not None and grouped and bounded_optimizer:
            from .original_decoder_retention import PASS_NAME as retention_pass, restore as restore_retention

            current, binding = self.restore_attention_variants(current, binding, selections)
            retained = restore_retention(current, source_root=self.source_root,
                directory=self.directory / 'original-retained-decoder-prefix',
                input_identity=read(binding)['program'], supervised=self.supervised)
            if retained is not None:
                current, review = retained
                binding = self._binding(current, 'after-original-retained-decoder-prefix')
                selections.append(dict(pass_name=retention_pass, result=pin(review)))
        self.record_selection(original, binding, selections)
        return current

    def restore_optimizer_handoff(self, current, binding, selections, *, compiled_ports=False):
        from .original_fp32_group_handoff import PASS_NAME as group_pass, restore as restore_group
        from .original_bounded_optimizer import PASS_NAME as optimizer_pass, restore as restore_optimizer

        grouped = restore_group(current, source_root=self.source_root,
            directory=self.directory / 'original-FP32-group-handoff', metadata_helper=self.metadata_helper)
        if grouped is not None:
            current, review = grouped
            binding = self._binding(current, 'after-original-FP32-group-handoff')
            selections.append(dict(pass_name=group_pass, result=pin(review)))
        bounded = restore_optimizer(current, source_root=self.source_root,
            directory=self.directory / 'original-bounded-optimizer', match_executable=compiled_ports)
        if bounded is not None:
            current, review = bounded
            binding = self._binding(current, 'after-original-bounded-optimizer')
            selections.append(dict(pass_name=optimizer_pass, result=pin(review)))
        return current, binding, grouped is not None, bounded is not None

    def restore_rectangular_attention(self, current, binding, selections):
        current, binding = self.restore_original_rectangular_rows(current, binding, selections)
        current, binding = self.restore_original_attention_statistics(current, binding, selections)
        return self.restore_original_resident_backward(current, binding, selections)

    def restore_attention_variants(self, current, binding, selections):
        from .original_attention_variants import PASS_NAME as attention_pass, restore as restore_attention

        directory = self.directory
        attention = restore_attention(current, source_root=self.source_root,
            directory=directory / 'original-attention-score-and-bounds')
        if attention is not None:
            current, review = attention
            binding = self._binding(current, 'after-original-attention-score-and-bounds')
            selections.append(dict(pass_name=attention_pass, result=pin(review)))
        return current, binding

    def restore_original_paged_attention(self, current, original, recording, *, direct=False):
        """Compose the original two attention-image passes for the measured paged program."""
        from .ownership import original_paged_phase_partitions

        owner = checked_reference(current['experimental_owned_forward']['phase_plan'])
        partitions = read(owner['path'])['phase_partitions']
        names = [row['phase'] for row in partitions['first']]
        if direct:
            from .planning import verify_direct_placement

            verify_direct_placement(current, partitions, {name: current['blocks'][name] for name in partitions})
        elif original_paged_phase_partitions(current, partitions, names, recording) != partitions:
            raise ValueError('Original paged attention needs its measured Source phase partitions')
        binding = original
        selections = []
        for name, producer, option, binding_name, report, changes in (
            ('original_paged_rectangular_output_rows', 'prepare_literal_query_output_rows12400.py',
             '--run', 'RUN.json', 'ATTENTION_OUTPUT_ROWS_REVIEW.json', 'changed'),
            ('original_paged_forward_mask_cache', 'prepare_mask_page_cache13700.py',
             '--binding', 'RESULT.json', 'MASK_CACHE_PROOF.json', 'changes'),
        ):
            directory = self.directory / name
            self.command(producer, option, binding, '--output', directory)
            receipt = pin(directory / report)
            rows = read(receipt['path'])[changes]
            images = sorted((row['original']['image']['sha256'], row['candidate']['image']['sha256']) for row in rows)
            identity = hashlib.sha256(json.dumps(images, separators=(',', ':')).encode()).hexdigest()
            if direct:
                from .original_direct_paged import verify_attention_roster

                verify_attention_roster(name, rows, recording)
            elif identity != recording['measured_attention_images'][name]:
                raise ValueError('Original paged attention image selection did not reproduce: ' + name)
            binding = directory / binding_name
            selections.append(dict(pass_name=name, result=receipt))
        self.record_selection(original, binding, selections)
        return read(checked_reference(read(binding)['program'])['path'])

    def rewrite_row_assembly(self, program):
        from .row_assembly_placement import rewrite_program

        return rewrite_program(program, self.directory / "balanced-fp32-row-assembly",
                               tool_authority=self.source_root / "modular-compiled-training-20261028-001"
                               / "literal-reader-tool12935" / "BUILD.json",
                               metadata_helper=self.metadata_helper)

    def restore_FP32_handoffs(self, current, binding, selections, *,
                              preserve_ordinal_row_layout=False, original_direct_window_composition=False):
        from native_engine import fp32_layout_flow

        docs = fp32_layout_flow.module_documents(current)
        if original_direct_window_composition:
            # The late direct-window composition used the single-entry
            # reader proof before exact outer-layout reuse.
            proof = original_module('prepare_native_FP32_layout_flow10567').proof

            eligible = {}
            for binary, document in docs.items():
                programs = document['programs']
                if len(programs) == 1:
                    candidate = proof(programs[0])
                    if candidate is not None:
                        eligible[binary] = candidate
            linker = 'prepare_native_FP32_layout_flow10567.py'
        else:
            eligible = fp32_layout_flow.eligible_programs(current, docs)
            linker = Path(fp32_layout_flow.__file__).resolve()
        chosen, conversions, rejected = fp32_layout_flow.plan(current, docs, eligible)
        save(self.directory / 'FP32_APPLICABILITY.json', dict(
            selected=chosen, conversions=conversions, rejected=rejected,
            original_ordinal_row_layout_retained=preserve_ordinal_row_layout))
        # The original grouped ordinal lowering retained the source layout.
        # Hoisting FP32 tilization can expand its coalesced RNG writes.
        if chosen and conversions and not preserve_ordinal_row_layout:
            output = self.directory / 'fp32-layout-flow'
            self.command(linker, '--parent', binding, '--output', output)
            binding = output / 'RUN.json'
            linked = read(read(binding)['program']['path'])
            current, binding = self.bind_direct_schedule_after_link(
                current, linked, binding, stage='after-original-direct-FP32-bindings')
            selections.append(dict(pass_name='original_FP32_layout_flow',
                result=pin(output / 'FP32_LAYOUT_FLOW_REVIEW.json')))
        return current, binding

    def restore_original_FP32_layout(self, current, binding, selections, *,
                                     preserve_ordinal_row_layout=False, original_direct_window_composition=False):
        current, binding = self.restore_FP32_handoffs(current, binding, selections,
            preserve_ordinal_row_layout=preserve_ordinal_row_layout,
            original_direct_window_composition=original_direct_window_composition)
        return self.restore_head_loss_transport(current, binding, selections)

    def restore_head_loss_transport(self, current, binding, selections, *, stage='original-head-loss-transport'):
        from .original_head_loss_transport import PASS_NAME, restore as restore_head_loss_transport

        transport = restore_head_loss_transport(current, source_root=self.source_root,
            directory=self.directory / stage, metadata_helper=self.metadata_helper)
        if transport is not None:
            current, report = transport
            binding = self._binding(current, 'after-' + stage)
            selections.append(dict(pass_name=PASS_NAME, result=pin(report)))
        return current, binding

    def restore_original_rectangular_rows(self, current, binding, selections, *, direct_input=None):
        select = original_module('prepare_rectangular_output_rows_2969').select

        if current['trace_replay']:
            return current, binding
        composed = current['numerical_images_modified']
        source_capture = current.get('source_compilation_capture')
        source_images = set()
        fresh = None
        if composed and source_capture is None:
            if direct_input is None or 'direct_placement_scope' not in current:
                return current, binding
            direct_binding = read(direct_input)
            original = read(checked_reference(direct_binding['program'])['path'])
            if 'direct_placement_scope' not in original or original['numerical_images_modified']:
                return current, binding
            fresh = {row['image']['binary_id']: row for row in original['modules']}
            if len(fresh) != len(original['modules']):
                raise ValueError('Direct rectangular compiler input has repeated module identities')
        elif composed:
            captured = read(checked_reference(source_capture)['path'])
            if 'immutable_source_images' not in captured:
                # Legacy captures do not carry the unchanged-image certificate
                # required to apply a second row scheduler after composition.
                save(self.directory / 'RECTANGULAR_ROWS_APPLICABILITY.json', dict(
                    status='DECLINED_NO_SEALED_SOURCE_IMAGE_TABLE',
                    capture=source_capture))
                return current, binding
            source_images = {(row['binary_id'], row['sha256'])
                             for row in captured['immutable_source_images']}
        matched = {}
        try:
            for module in current['modules']:
                image = module['image']
                binary_id = image['binary_id']
                # Compiled Direct parents bind both the image and the full typed
                # metadata. Packed image replacements never enter this view.
                if fresh is not None:
                    if fresh.get(binary_id) != module:
                        continue
                elif composed and (binary_id, image['sha256']) not in source_images:
                    continue
                document = read(module['metadata']['path'])
                matches = sum(select(operation) is not None
                              for root in document['programs']
                              for operation in root['operations'])
                if matches > 1 or (matches and binary_id in matched):
                    raise AssertionError('ONE_REVIEWED_RECTANGULAR_OWNER_PER_IMAGE')
                if matches:
                    if fresh is not None:
                        checked_reference(image)
                        checked_reference(module['metadata'])
                    matched[binary_id] = module
        except AssertionError as error:
            save(self.directory / 'RECTANGULAR_ROWS_APPLICABILITY.json',
                 dict(status='ORIGINAL_LITERAL_SCHEDULER_DECLINED', reason=str(error)))
            return current, binding
        if not matched:
            return current, binding

        row_input = binding
        if composed:
            # The original linker reads only modules. Give it a view containing
            # unchanged Source images so its original whole-input guard holds.
            row_input = self._binding(dict(
                modules=list(matched.values()), numerical_images_modified=False,
                trace_replay=False), 'unchanged-source-rectangular-rows')
        output = self.directory / 'rectangular-attention-rows'
        self.command('prepare_rectangular_output_rows_2969.py', '--run', row_input,
                     '--output', output)
        review_path = output / 'ATTENTION_OUTPUT_ROWS_REVIEW.json'
        if composed:
            binding, current, review_path = self.compose_original_rectangular_rows(
                current, binding, row_input, output, matched)
        else:
            binding = output / 'RUN.json'
            current = read(read(binding)['program']['path'])
        selections.append(dict(pass_name='original_rectangular_attention_output_rows',
                               result=pin(review_path)))
        return current, binding

    def compose_original_rectangular_rows(self, current, binding, row_input, output, matched):
        """Apply the original scheduler's verified image replacements to the full plan."""
        row_run = read(output / 'RUN.json')
        proof_identity = row_run['attention_output_rows_review']
        proof = read(checked_reference(proof_identity)['path'])
        rows = proof['changed']
        replacements = {row['binary_id']: row['candidate'] for row in rows}
        component = read(checked_reference(row_run['program'])['path'])
        if (proof['parent_run'] != pin(row_input) or proof['program'] != row_run['program']
                or proof['changed_modules'] != len(matched) or len(rows) != len(matched)
                or replacements.keys() != matched.keys()
                or any(row['original'] != matched[row['binary_id']]
                       or row['candidate']['image']['binary_id'] != row['binary_id']
                       or row['all_inner_reduction_mask_scalar_CB_and_tensor_port_fields_unchanged'] is not True
                       for row in rows)
                or component['modules'] != list(replacements.values())):
            raise ValueError('Original rectangular row scheduler changed a different module scope')
        current = dict(current, modules=[
            replacements.get(module['image']['binary_id'], module)
            for module in current['modules']])
        for key in ('experimental_attention_output_rows', 'attention_output_rows_contract'):
            current[key] = component[key]

        folder = self.directory / 'composed-rectangular-attention-rows'
        folder.mkdir()
        program_path = folder / 'PROGRAM.json'
        save(program_path, current)
        program_identity = pin(program_path)
        parent = pin(binding)
        review_path = folder / 'ATTENTION_OUTPUT_ROWS_REVIEW.json'
        save(review_path, dict(proof, parent_run=parent, program=program_identity,
                               unchanged_source_module_scope=proof_identity))
        run = read(binding)
        run.update(program=program_identity, attention_output_rows_parent_run=parent,
                   attention_output_rows_review=pin(review_path))
        binding = folder / 'RUN.json'
        save(binding, run)
        return binding, current, review_path

    @staticmethod
    def attention_output_tiles_applicable(program):
        from .attention_output_applicability import scheduled

        return any(scheduled(operation) is not None
                   for module in program['modules']
                   for root in read(module['metadata']['path'])['programs']
                   for operation in root['operations'])

    def schedule_attention_output_tiles(self, program, binding, selections):
        """Run the original equal-QKV linker against the final numerical owners."""
        if not self.attention_output_tiles_applicable(program):
            return None
        output = self.directory / 'attention-output-tiles'
        self.command(Path(__file__).with_name('attention_output_applicability.py').resolve(),
                     '--run', binding, '--output', output)
        binding = output / 'RUN.json'
        selections.append(dict(pass_name='original_BF16_attention_output_tiles',
                               result=pin(output / 'ATTENTION_SCHEDULE_REVIEW.json')))
        return read(read(binding)['program']['path']), binding

    def restore_grouped_ordinal_attention(self, program, binding):
        """Compose the original grouped reuse with the exact ordinal dataflow."""
        from .original_ordinal_dataflow import module_chain

        if program['trace_replay'] or not any(
                module_chain(read(module['metadata']['path'])) for module in program['modules']):
            return None
        selections = []
        # The grouped producer proof consumes the original aligned windows.
        packed_window = self.restore_packed_windows(program, stage='before-grouped-')
        if packed_window is not None:
            windowed, review = packed_window
            binding = self._binding(windowed, 'windowed-grouped-input')
            selections.append(dict(pass_name='original_packed_window_before_layout',
                                   result=pin(review)))
        census = self.directory / 'original-grouped-backward-census.json'
        self.command('inspect_post50_gradient_reuse10473.py',
                     '--binding', binding, '--output', census)
        if not read(census)['pairs']:
            return None

        linker = 'prepare_post50_gradient_reuse10476.py'
        output = self.directory / 'original-grouped-backward'
        try:
            self.command(linker, '--census', census, '--output', output)
        except RuntimeError:
            proof_path = output / 'HOST_PROOF.json'
            if not proof_path.is_file():
                raise
            proof = read(proof_path)
            if (proof.get('producer') != pin(self.source_root / linker)
                    or proof.get('census') != pin(census)
                    or proof.get('source_binding') != pin(binding)
                    or proof['positive']['all_intervening_writes_disjoint'] is not False
                    or not proof['positive']['violations']):
                raise
            return None
        isolated = self.isolate_retained_imports(output, stage='ordinal-')
        if isolated is None:
            return None
        current = read(isolated / 'PROGRAM.json')
        current, qualified = self.restore_ordinal_attention_images(current)
        if not qualified:
            return None
        selections.extend((
            dict(pass_name='original_shared_backward_value_reuse',
                 result=pin(isolated / 'ISOLATION_REVIEW.json')),
            dict(pass_name='original_ordinal_attention_dataflow', modules=qualified),
        ))
        return current, self._binding(current, 'after-original-ordinal-attention'), selections

    def restore_ordinal_attention_images(self, program):
        """Apply the original dataflow linkers to the actual ordinal descriptors."""
        from .original_ordinal_dataflow import module_chain

        current = dict(program, modules=[dict(module) for module in program['modules']])
        qualified = []
        for module in current['modules']:
            metadata = module['metadata']
            chain = module_chain(read(checked_reference(metadata)['path']))
            if not chain:
                continue
            binary_id = module['image']['binary_id']
            image = {key: value for key, value in module['image'].items() if key != 'binary_id'}
            receipts = []
            for stage in chain:
                checked_reference(image)
                output = self.directory / f'ordinal-attention-{binary_id}-{Path(stage).stem}'
                self.command(stage, '--image', image['path'], '--metadata', metadata['path'],
                             '--output', output)
                receipt = output / 'RESULT.json'
                reviewed = read(receipt)
                if reviewed['original_image'] != image or reviewed['original_metadata'] != metadata:
                    raise ValueError('Original ordinal dataflow proof did not bind actual inputs')
                receipts.append(pin(receipt))
                image = checked_reference(reviewed['candidate_image'])
                metadata = checked_reference(reviewed['candidate_metadata'])
            module.update(image=dict(image, binary_id=binary_id), metadata=metadata)
            qualified.append(dict(binary_id=binary_id, proofs=receipts))
        if qualified:
            current['numerical_images_modified'] = True
        return current, qualified

    def restore_original_attention_statistics(self, current, binding, selections):
        if (self.metadata_helper is None
                or not current.get('experimental_attention_output_rows')
                or not read(binding).get('attention_output_rows_review')):
            return current, binding
        from . import attention_statistics_rematerialization

        output = self.directory / 'original-attention-statistics'
        helper = self.directory / 'attention-statistics-metadata-helper.json'
        save(helper, self.metadata_helper)
        self.command(Path(attention_statistics_rematerialization.__file__).resolve(),
                     '--binding', binding, '--metadata-helper', helper, '--output', output)
        review = output / 'REVIEW.json'
        if read(review)['selected']:
            binding = output / 'RUN.json'
            current = read(read(binding)['program']['path'])
            selections.append(dict(pass_name='original_attention_statistics_rematerialization',
                                   result=pin(review)))
        return current, binding

    def restore_original_resident_backward(self, current, binding, selections):
        from .resident_attention_backward import restore
        from .resident_backward_transport import restore as restore_transport

        if not current.get('experimental_normalization_only_rematerialization'):
            return current, binding
        linked = restore(self, current, binding)
        if linked is None:
            return current, binding
        selections.append(dict(pass_name='original_resident_attention_backward', result=pin(linked)))
        prepared = read(read(linked)['program']['path'])
        transported = restore_transport(self, prepared, linked)
        if transported is None:
            return prepared, linked
        current, binding, review = transported
        selections.append(dict(pass_name='original_resident_backward_distributed_KV_and_column_DQ',
                               result=pin(review)))
        return current, binding

    def restore_projection_rows(self, current, binding, selections):
        from .projection_row_schedule import PASS_NAME, restore

        if self.metadata_helper is None:
            return current, binding
        chosen = restore(current, source_root=self.source_root,
            directory=self.directory / 'original-projection-rows', metadata_helper=self.metadata_helper)
        if chosen is not None:
            current, review = chosen
            binding = self._binding(current, 'after-original-projection-rows')
            selections.append(dict(pass_name=PASS_NAME, result=pin(review)))
        return current, binding

    def restore_projection_output_layouts(self, current, binding, selections):
        from .head_tile_transport import PASS_NAME, restore

        if self.metadata_helper is None:
            return current, binding
        current, binding = self.restore_projection_rows(current, binding, selections)
        head_tiles = restore(current, source_root=self.source_root,
            directory=self.directory / 'original-head-tile-transport', metadata_helper=self.metadata_helper)
        if head_tiles is not None:
            current, review = head_tiles
            binding = self._binding(current, 'after-original-head-tile-transport')
            selections.append(dict(pass_name=PASS_NAME, result=pin(review)))
        return current, binding

    def record_selection(self, original, binding, selections):
        save(self.directory / 'SELECTION.json', dict(
            schema='ORIGINAL_CONTRACT_DRIVEN_OPTIMIZATION_COMPOSITION_V1',
            source_root=str(self.source_root),
            metadata_helper=self.metadata_helper,
            isolated_runtime=self.isolated_runtime,
            input=pin(original), output=pin(binding), selections=selections,
            commands=[row for row in self.records if row['exit_code']==0],
            rejected_commands=[row for row in self.records if row['exit_code']!=0],
            model_names_consulted=False,
            historical_controllers_or_saved_training_programs_consulted=False,
            numerical_and_physical_acceptance_from_HOST_selection=False))

    def original_image_pair(self, program, catalog_key):
        catalog = read(Path(__file__).parent / 'resources/original-linear-reuse-contracts.json')
        if catalog['schema'] != 'ORIGINAL_QUALIFIED_BIASED_LINEAR_IMAGE_PAIR_V1':
            raise ValueError('Original shared-value contract catalog changed')
        images = {m['image']['binary_id']: m['image']['sha256'] for m in program['modules']}
        first = {images[e['binary_id']]: e['binary_id']
                 for e in reversed(program['blocks']['first']) if e['kind'] == 'submit'}
        eligible = [c for c in catalog[catalog_key]
                    if c['producer_sha256'] in first and c['consumer_sha256'] in first]
        if not eligible:
            return None
        contract, = eligible
        return contract, first[contract['producer_sha256']], first[contract['consumer_sha256']]

    def restore_original_attention_adjoint(self, program, binding):
        """Reapply the original source-bound attention-backward value proof."""
        match = self.original_image_pair(program, 'attention_adjoint_contracts')
        if match is None:
            return None
        contract, producer, consumer = match
        source = self.directory / 'attention-adjoint-captured-input.json'
        save(source, dict(program=read(binding)['program'], model=program['model'],
                          geometry=program['geometry']))
        anchor = self.directory / 'attention-adjoint-proof'
        self.command('inspect_shared_backward_model_5829.py', '--run', source,
            '--producer', producer, '--consumer', consumer, '--output', anchor)
        proof_path = anchor / 'HOST_PROOF.json'
        proof = read(proof_path)
        if (not proof['generation_guard']['all_intervening_writes_disjoint']
                or not proof['intervening_mutation_negative']['violations']
                or not proof['imported_values_not_written_by_remaining_consumer']
                or proof['proposal']['reuse']['elided_numeric_operations']
                   != contract['elided_operations_per_consumer']):
            raise ValueError('Original attention-backward reuse proof differs from the selected contract')
        output = self.directory / 'attention-adjoint-original-link'
        self.command('prepare_model_shared_backward_5842.py', '--proof', proof_path, '--output', output)
        return self.read_original_reuse(output)

    def restore_original_biased_linear(self, program, binding):
        """Reapply the qualified literal image-class proof to actual call owners."""
        match = self.original_image_pair(program, 'contracts')
        if match is None:
            return None
        contract, producer, consumer = match
        source = self.directory / 'biased-linear-captured-input.json'
        save(source, dict(program=read(binding)['program'], model=program['model'],
                          geometry=program['geometry']))
        anchor = self.directory / 'biased-linear-anchor'
        self.command('inspect_linear_shared_model_6013.py', '--run', source,
            '--producer', producer, '--consumer', consumer, '--output', anchor)
        classes = self.directory / 'biased-linear-classes'
        self.command('expand_linear_pair_proof_6014.py',
            '--proof', anchor / 'HOST_PROOF.json', '--output', classes)
        proof = read(classes / 'HOST_PROOF.json')
        if (not proof['generation_guard']['all_intervening_writes_disjoint']
                or not all(proof['linear_specific_negatives'].values())
                or any(proof[key] != contract[key] for key in
                       ('removed_linears_per_step', 'removed_matmuls_per_step'))):
            raise ValueError('Original biased-linear reuse proof differs from the selected contract')
        output = self.directory / 'biased-linear-original-link'
        self.command('prepare_linear_image_class_reuse_6017.py',
            '--proof', classes / 'HOST_PROOF.json', '--output', output)
        return self.read_original_reuse(output)

    def read_original_reuse(self, output):
        review = output / 'SHARED_BACKWARD_REVIEW.json'
        receipt = read(review)
        if (not receipt['all_other_events_kernel_bytes_precision_RNG_optimizer_and_original_outputs_preserved']
                or not receipt['no_new_HOST_numerical_boundary_fence_or_allocator_alias_credit']
                or pin(receipt['new_program']['path']) != receipt['new_program']):
            raise ValueError('Original reuse overlay changed an unowned boundary')
        return read(receipt['new_program']['path']), output / 'RUN.json', review

    def packed_window_modules(self, program):
        window = original_module('prepare_packed_window_candidate_663').window

        movement = {'ToLayoutOp', 'SliceOp', 'DeallocateOp', 'ReshapeOp',
                    'ConcatenateHeadsOp', 'TransposeOp', 'PermuteOp', 'GetDeviceOp'}
        for module in program['modules']:
            doc = read(module['metadata']['path'])
            if window(doc) is not None and all(
                    op['type_type'] in movement for root in doc['programs'] for op in root['operations']):
                yield module['image']['binary_id']

    def restore_packed_windows(self, program, *, packed_reader=False, stage=''):
        if packed_reader:
            window = original_module('prepare_packed_reader_transport_2421').window

            docs = (read(row['metadata']['path']) for row in program['modules'])
            producer = 'prepare_packed_reader_transport_2421.py'
            applicable = (not program['numerical_images_modified'] and not program['trace_replay']
                          and any(window(doc) is not None for doc in docs))
        else:
            producer = 'prepare_generic_packed_window_701.py'
            applicable = next(self.packed_window_modules(program), None) is not None
        if not applicable:
            return None

        # The original rewriter consumes an explicitly unqualified trial.
        # Preserve the caller's report fields after the checked rewrite.
        trial_fields = dict(exploratory_candidate=True,
                            accuracy_status='NOT_QUALIFIED_EXPLORATION')
        binding = self._binding(dict(program, **trial_fields), stage + 'packed-window-input')
        output = self.directory / (stage + 'packed-windows')
        self.command(producer, '--run', binding, '--output', output)
        planned = read(read(output / 'RUN.json')['program']['path'])
        for key in trial_fields:
            if key in program:
                planned[key] = program[key]
            else:
                planned.pop(key)
        return planned, output / 'TRANSPORT_REVIEW.json'

    def restore_phased_packed_windows(self, current, binding, selections):
        """Restore original aligned windows after other direct image compositions decline."""
        from .stochastic_attention import (ROW_ASSEMBLY_PASS, phased_backward_dependencies,
                                           ordered_stochastic_window, verify_window_keys)

        prior = {row['pass_name'] for row in selections}
        backward = [row['result'] for row in selections
                    if row['pass_name'] == 'original_shared_backward_value_reuse']
        allowed = {'original_outer_layout_generation_reuse', 'original_FP32_layout_flow',
                   'original_packed_matrix_transport'}
        if backward:
            allowed.add('original_shared_backward_value_reuse')
        ordered = ordered_stochastic_window(current)
        if (('direct_phased_input_completion' not in current and not ordered)
                or current['numerical_images_modified'] or prior - allowed or (ordered and backward)):
            return current, binding
        if ordered:
            verify_window_keys(current)
        # The original reader windows share a pre-tilize row-major input
        # generation. Recover its existing layout owner before rewriting the
        # images. All actual writers and evolving epochs still go through 10914.
        if 'direct_packed_optimizer_descriptor_manifest' in current:
            current, binding = self.restore_outer_layout_reuse(current, binding, selections,
                has_startup=bool(current['variant_schedule']['startup']), packed_window_inputs=True)
        if backward:
            backward_review, = backward
            if phased_backward_dependencies(current, backward_review) is None:
                return current, binding
        packed = self.restore_packed_windows(current, stage='phased-')
        if packed is None:
            return current, binding
        current, receipt = packed
        report = read(receipt)
        phased_packed_window_sources(report)
        current['original_packed_window_transport'] = packed_window_runtime_contract(current, report)
        binding = self._binding(current, 'after-phased-packed-windows', previous_binding=binding)
        selections.append(dict(pass_name='original_packed_window_before_layout', result=pin(receipt)))
        if self.metadata_helper is not None:
            current, binding = self.restore_head_loss_transport(current, binding, selections)
        current, binding = self.restore_original_stochastic_mask(current, binding, selections)
        current, binding = self.restore_original_standalone_rng(
            current, binding, selections, phased_packed_ids={row['binary_id'] for row in report['changed']})
        current, binding = self.restore_original_attention_rng_indices(current, binding, selections)
        if self.metadata_helper is not None:
            current, assembly = self.rewrite_row_assembly(current)
            if assembly is not None:
                binding = self._binding(current, 'after-balanced-fp32-row-assembly', previous_binding=binding)
                selections.append(dict(pass_name=ROW_ASSEMBLY_PASS, result=pin(assembly)))
        if backward and phased_backward_dependencies(current, backward_review) is None:
            raise ValueError('Original phased transport changed a retained backward callsite')
        return current, binding

    def restore_packed_matrix_transports(self, current, binding, selections):
        derive = original_module('inspect_packed_matrix_transport10541').derive

        for module in tuple(current['modules']):
            root = packed_matrix_transport_root(read(module['metadata']['path']))
            if root is None:
                continue
            try:
                contract = derive(root)
            except AssertionError:
                # Only this pure HOST applicability proof can decline.
                continue
            binary = module['image']['binary_id']
            output = self.directory / f"packed-{binary}"
            self.command('prepare_packed_matrix_transport10543.py',
                         '--binding', binding, '--binary-id', binary, '--output', output)
            binding = output / 'RUN.json'
            current = read(read(binding)['program']['path'])
            selections.append(dict(pass_name='original_packed_matrix_transport',
                binary_id=binary, proof=contract, result=pin(output / 'PACK_TRANSPORT_REVIEW.json')))
        return current, binding

    def restore_direct_packed_windows(self, current, binding, selections):
        if (current.get('layout_transport_contract') != 'ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1'
                or not original_direct_window_modules(current)):
            return current, binding
        output = self.directory / 'direct-packed-windows'
        self.command('prepare_direct_packed_windows11101.py',
                     '--binding', binding, '--output', output)
        binding = output / 'RUN.json'
        linked = read(read(binding)['program']['path'])
        linked, binding = self.bind_direct_schedule_after_link(
            current, linked, binding, stage='after-direct-packed-window-bindings')
        selections.append(dict(pass_name='original_direct_packed_windows',
            result=pin(output / 'REVIEW.json')))
        return linked, binding

    def restore_direct_phased_coefficients(self, program, *, host_replay_guard):
        """Select the original SFPU mask after independent Direct linking decisions."""
        if (self.metadata_helper is None or program['numerical_images_modified'] is not False
                or not self.attention_mask_coverage(program, promoted_only=True)):
            return program
        from .private_l1_preparation import _geometry
        from tt_finetune.runtime.native_l1_plan import normal_l1_cb_ceiling

        geometry, authority, sdk_sources = _geometry()
        budget = normal_l1_cb_ceiling(geometry)
        count = self.attention_mask_coverage(program, promoted_only=True, promoted_cb_budget=budget)
        if count == 0:
            return program
        pipeline = OriginalOptimizationPipeline(source_root=self.source_root,
            directory=self.directory.with_name(self.directory.name + '-direct-phased-coefficients'),
            metadata_helper=self.metadata_helper, isolated_runtime=self.isolated_runtime,
            supervised=self.supervised)
        original = pipeline._binding(program, 'input')
        selections = []
        linked, binding = pipeline.restore_original_stochastic_mask(
            program, original, selections, promoted_budget=budget, mask_count=count)
        selections[0].update(normal_L1_CB_ceiling_bytes=budget,
                             allocator_geometry_sources=[authority, *sdk_sources])
        pipeline.record_selection(original, binding, selections)
        return _seal_composition(pipeline, linked, host_replay_guard=host_replay_guard,
                                 preceding=program.get('original_optimization_composition'))

    def restore_original_stochastic_mask(self, current, binding, selections, *,
                                         promoted_budget=None, mask_count=None):
        """Use the existing word-qualified dropout linker with the active call ABI."""
        from .stochastic_attention import BINDING_FIELDS, MASK_PASS

        if mask_count is None:
            mask_count = self.attention_mask_coverage(current)
        if mask_count:
            output = self.directory / 'sfpu-attention-masks'
            previous = current
            inputs = binding
            optional = ()
            direct = 'direct_placement_scope' in current
            if direct:
                # The original linker checks legacy empty lists alongside the
                # actual variant bindings. Only supply absent legacy fields.
                optional = tuple(key for key in BINDING_FIELDS if key not in current)
                if optional:
                    inputs = self._binding({**current, **{key: [] for key in optional}},
                                           'sfpu-mask-typed-binding', previous_binding=binding)
            source = 'prepare_attention_mask_candidate_6282.py'
            arguments = ('--run', inputs, '--output', output)
            if promoted_budget is not None:
                source = Path(__file__).with_name('sfpu_attention_mask_selection.py')
                arguments += ('--promoted-cb-budget', promoted_budget)
            self.command(source, *arguments)
            binding = output / 'RUN.json'
            current = read(read(binding)['program']['path'])
            if direct:
                for key in optional:
                    if current.pop(key) != []:
                        raise ValueError('Original stochastic linker introduced a legacy binding')
                current, binding = self.bind_direct_schedule_after_link(
                    previous, current, binding, stage='after-direct-sfpu-mask')
            review_path = output / 'SFPU_ATTENTION_MASK_REVIEW.json'
            review = read(review_path)
            if sum(row['receipt']['changed_Generic_programs']
                   for row in review['module_changes']) != mask_count:
                raise ValueError('Original word-qualified attention mask coverage changed')
            selections.append(dict(pass_name=MASK_PASS,
                generic_operations=mask_count, result=pin(review_path)))
        return current, binding

    def restore_original_standalone_rng(self, current, binding, selections, *, phased_packed_ids=None):
        from .stochastic_attention import BINDING_FIELDS, RNG_PASS, phased_standalone_modules
        from native_engine import sfpu_rng_selection

        modules = (current['modules'] if phased_packed_ids is None else
                   phased_standalone_modules(current, phased_packed_ids))
        rng_count = sum(sfpu_rng_selection.recognize(operation) is not None
                        for module in modules
                        for root in read(module['metadata']['path'])['programs']
                        for operation in root['operations'])
        if rng_count:
            previous = current
            if phased_packed_ids is not None:
                # The original module linker accepts an independent image
                # roster. Keep the complete recording and compiler markers.
                optional = {key: [] for key in BINDING_FIELDS if key not in previous}
                binding = self._binding({**previous, **optional, 'modules': modules},
                                        'sfpu-rng-typed-binding', previous_binding=binding)
            output = self.directory / 'sfpu-rng'
            self.command(Path(sfpu_rng_selection.__file__).resolve(),
                         '--run', binding, '--output', output)
            binding = output / 'RUN.json'
            current = read(read(binding)['program']['path'])
            if phased_packed_ids is not None:
                candidates = {row['image']['binary_id']: row for row in current['modules']}
                if list(candidates) != [row['image']['binary_id'] for row in modules]:
                    raise ValueError('Original SFPU linker changed its eligible module roster')
                current = dict(previous, modules=[candidates.get(row['image']['binary_id'], row)
                                                  for row in previous['modules']])
                current, binding = self.bind_direct_schedule_after_link(
                    previous, current, binding, stage='after-direct-sfpu-rng')
            review_path = output / 'SFPU_RNG_REVIEW.json'
            review = read(review_path)
            if sum(row['receipt']['changed_Generic_programs']
                   for row in review['module_changes']) != rng_count:
                raise ValueError('Original word-qualified SFPU RNG coverage changed')
            selections.append(dict(pass_name=RNG_PASS,
                generic_operations=rng_count, result=pin(review_path)))
        return current, binding

    def restore_original_attention_rng_indices(self, current, binding, selections):
        from .attention_rng_row_indices import rewrite_program
        from .stochastic_attention import READER_PASS

        if self.metadata_helper is not None:
            previous = current
            current, review = rewrite_program(
                current, self.directory / "attention-rng-row-indices",
                tool_authority=self.source_root / "modular-compiled-training-20261028-001"
                / "literal-reader-tool12935" / "BUILD.json",
                metadata_helper=self.metadata_helper,
            )
            if review is not None:
                if 'direct_placement_scope' in current:
                    current, binding = self.bind_direct_schedule_after_link(
                        previous, current, binding, stage='after-direct-attention-rng-row-indices')
                else:
                    binding = self._binding(current, "after-attention-rng-row-indices")
                selections.append(dict(pass_name=READER_PASS, result=pin(review)))
        return current, binding

    def attention_mask_coverage(self, program, *, promoted_only=False, promoted_cb_budget=None):
        """Select only plans wholly accepted by the original literal recognizer."""
        if not promoted_only:
            recognize = original_module("sfpu_attention_mask_6269").recognize
        else:
            from functools import partial
            from .sfpu_attention_mask_selection import recognize as recognize_coefficients

            recognize = partial(recognize_coefficients, promoted_only=True,
                                promoted_cb_budget=promoted_cb_budget)

        try:
            return sum(recognize(operation) is not None
                       for module in program['modules']
                       for root in read(module['metadata']['path'])['programs']
                       for operation in root['operations'])
        except AssertionError as error:
            # The original linker applies the recognizer to the whole plan.
            # A different CB, reader, or numerical contract retains its baseline.
            save(self.directory / 'ATTENTION_MASK_APPLICABILITY.json', dict(
                selected=False, original_recognizer_rejection=str(error)))
            return 0

    def retry_startup_reuse(self, proof, census):
        """Keep only consumer ABIs untouched by the original writer proof."""
        consumers = {(row['block'], row['consumer_event']): row['consumer_binary']
                     for row in proof['selections']}
        conflicting = set()
        for row in proof['positive']['violations']:
            epoch, producer, consumer = row['producer']
            key = row['block'], consumer
            if epoch != row['epoch'] or not producer < row['event'] < consumer or key not in consumers:
                raise ValueError('Original writer violation does not identify one guarded consumer')
            conflicting.add(consumers[key])
        pairs = [row for row in census['pairs'] if row['consumer_binary'] not in conflicting]
        if not pairs:
            return None
        selected = self.directory / 'writer-disjoint-generation-census.json'
        save(selected, dict(census, pairs=pairs, excluded_consumer_ABIs=sorted(conflicting),
                            selection_rule='ORIGINAL_WRITER_PROOF_EXCLUDING_CONFLICTING_CONSUMER_ABI_GROUPS'))
        output = self.directory / 'shared-backward-writer-disjoint'
        self.link_shared_backward('prepare_native_private_pure_reuse10918.py', selected, output, pairs)
        return output

    def restore_original_rms_row_replicas(self, program, binding=None):
        """Reuse the original literal RMS backward schedule and linker."""
        source = program.get('source')
        direct = 'direct_placement_scope' in program
        starting_step = program.get('initial_optimizer_step', 0 if direct else None)
        if direct:
            if source is not None or program.get('trace_replay') is not False:
                return None
            initial = starting_step
            updates = program['experimental_owned_forward']['training_steps']
            planned = initial + updates if type(initial) is int and type(updates) is int else None
        else:
            if program['geometry'] != dict(R=8, B=1, S=128) or source is None:
                return None
            request = read(checked_reference(source)['path'])
            initial = request.get('initial_optimizer_step')
            planned = request.get('planned_optimizer_steps')
        if (type(initial) is not int or initial < 0 or type(planned) is not int
                or starting_step != initial or planned <= initial):
            return None
        # The discarded Source verification remains separate from historical
        # 4/24 update callers. Direct proves the selected destination per submit.
        if not direct and planned - initial not in (4, 24):
            return None

        transform = original_module('prepare_rms_backward_row_replicas11887').transform

        used = {(op['binary_id'], op['program']) for block in program['blocks'].values()
                for op in block if op['kind'] == 'submit'}
        compatible = []
        for module in program['modules']:
            binary = module['image']['binary_id']
            for index, root in enumerate(read(module['metadata']['path'])['programs']):
                for operation in root['operations']:
                    if operation['type_type'] != 'GenericOp':
                        continue
                    operands = operation['type']
                    if transform(deepcopy(operands['program'])) is None:
                        continue
                    # The historical linker requires a unique public target
                    # for every changed descriptor, including dormant roots.
                    tensors = operands['io_tensors']
                    if len(tensors) != 6 or sum(
                        port['global_id'] == tensors[5]['global_id'] for port in root['inputs']
                    ) != 1:
                        return None
                    compatible.append((binary, index))
        if not used.intersection(compatible):
            return None
        if binding is None:
            binding = self._binding(program, 'input')
        output = self.directory / 'rms-backward-row-replicas'
        self.command('prepare_rms_backward_row_replicas11887.py',
                     '--binding', binding, '--output', output)
        return output

    def apply_layernorm_reuse(self, current, binding, selections):
        """Both callers must refresh the exact phase proof after private import rewrites."""
        layernorm = self.restore_original_layernorm_reuse(current, binding)
        if layernorm is not None:
            previous = current
            binding = layernorm / 'RUN.json'
            current = read(read(binding)['program']['path'])
            current, binding = self.bind_direct_schedule_after_link(
                previous, current, binding, stage='after-original-layernorm-reuse', rederive_completion=True)
            selections.append(dict(pass_name=EXACT_LAYERNORM_VALUE_REUSE,
                                   result=pin(layernorm / 'ISOLATION_REVIEW.json')))
        return current, binding

    def restore_original_layernorm_reuse(self, program, binding):
        """Apply the original exact LayerNorm linker and private-import proof."""
        from .compile_context import original_partial_rotary_squared_relu_compile_inputs

        source = program.get('source_compilation_capture')
        if source is None:
            # The explicit FP32 affine initializer identifies the actual
            # compiler owner. The literal-value census proves eligible sites.
            if ('direct_placement_scope' not in program or not any(
                    name.startswith('dense.native_affine.adjoint_weight_fp32.')
                    and recipe['kind'] == 'CPU_creator_segment'
                    for name, recipe in program['initializers'].items())):
                return None
        else:
            capture = read(source['path'])
            if not original_partial_rotary_squared_relu_compile_inputs(capture['checkpoint'], program['geometry']):
                return None
        census = self.directory / 'exact-layernorm-census.json'
        self._value_census('inspect_native_layernorm_math11211.py', binding, census)
        if not read(census)['counts_before_union'].get('LayerNormOp'):
            return None
        roles = self.directory / 'exact-layernorm-callsite-roles'
        self.command('prepare_exact_callsite_roles11049.py', '--census', census, '--output', roles)
        linked = self.directory / 'exact-layernorm-reuse'
        self.command('prepare_native_layernorm_reuse11218.py',
                     '--census', roles / 'CENSUS.json', '--output', linked)
        lowering = linked / 'RESULT.json'
        private_inputs = self.directory / 'exact-layernorm-private-inputs.json'
        save(private_inputs, dict(program=read(lowering)['candidate_program'],
                                  gradient_reuse_lowering=pin(lowering)))
        isolated = self.directory / 'exact-layernorm-private-imports'
        self.command('prepare_private_import_copies11226.py',
                     '--binding', private_inputs, '--output', isolated)
        return isolated

    def restore_original_adjacent_backward(self, program, binding):
        from .adjacent_backward_reuse import eligible, restore, restore_direct

        if self.metadata_helper is None:
            return None
        if 'direct_placement_scope' in program:
            return restore_direct(program, source_root=self.source_root,
                directory=self.directory / 'original-adjacent-backward-reuse',
                metadata_helper=self.metadata_helper)
        roles = eligible(program)
        if roles is None:
            return None
        census = self.directory / 'adjacent-exact-math-census.json'
        self._value_census('inspect_native_repeated_math10913.py', binding, census)
        return restore(program, source_root=self.source_root,
                       directory=self.directory / 'original-adjacent-backward-reuse',
                       metadata_helper=self.metadata_helper, census=census, roles=roles)

    def reuse_exact_callsite_values(self, binding, *, compiled_roles=False):
        """Apply the original exact callsite pass, separating roles when needed."""
        from .callsite_census import callsite_index

        source = self.directory / 'callsite-exact-math-census.json'
        self._value_census('inspect_native_repeated_math10913.py', binding, source)
        indexed, offsets = callsite_index(source)
        pairs = indexed['pairs']
        producer_binaries = {row['producer_binary'] for row in pairs}
        callsites = {}
        for row in pairs:
            callsites.setdefault(row['consumer_binary'], set()).add(
                (row['block'], row['consumer_event']))
        needs_roles = any(binary in producer_binaries or len(sites) > 1
                          for binary, sites in callsites.items())
        has_pairs = bool(pairs)
        del indexed, offsets, pairs, callsites, producer_binaries
        if needs_roles:
            roles = self.directory / 'exact-callsite-roles'
            self.command('prepare_exact_callsite_roles11049.py', '--census', source, '--output', roles,
                         proof_runner=Path(__file__).with_name('outer_layout_proof.py').resolve())
            census = roles / 'CENSUS.json'
            role_binding = roles / 'RUN.json'
        elif compiled_roles and has_pairs:
            # Fresh compilation can already assign a distinct consumer ABI
            # to each callsite. The same effect and private-copy proofs apply.
            census = source
            role_binding = binding
        else:
            return None
        output = self.directory / 'exact-callsite-values'
        role_link = read(role_binding)
        role_program = read(checked_reference(role_link['program'])['path'])
        if 'direct_placement_scope' in role_program:
            document = read(census)
            if document['binding'] != pin(role_binding):
                raise ValueError("Original callsite census binding changed")
            selected, declined = select_callsite_private_returns(document, role_program)
            if declined:
                report = self.directory / 'CALLSITE_PUBLIC_RETURN_ISOLATION.json'
                save(report, dict(original_census=pin(census), declined=declined,
                    surviving_pairs=len(selected), unchanged_copy_and_writer_proofs_required=True))
                if not selected:
                    return None
                census = self.directory / 'exact-callsite-census-private-returns.json'
                save(census, dict(document, pairs=selected, public_return_isolation=pin(report),
                    binary_pairs=sorted({(pair["producer_binary"], pair["consumer_binary"])
                                         for pair in selected})))
        linker = 'prepare_native_private_pure_reuse10918.py'
        try:
            self.command(linker, '--census', census, '--output', output)
        except RuntimeError:
            proof_path = output / 'HOST_PROOF.json'
            if not proof_path.is_file():
                raise
            proof = read(proof_path)
            if (proof.get('producer') != pin(self.source_root / linker)
                    or proof.get('census') != pin(census)
                    or proof['positive']['all_intervening_writes_disjoint'] is not False
                    or not proof['positive']['violations']):
                raise
            return None
        return self.isolate_retained_imports(output)

    def isolate_retained_imports(self, linked, *, stage=''):
        """Bind the literal linker's receipt to its original private-copy preparer."""
        from .outer_layout_proof import reuse_private_import_metadata

        tiled_bf16 = original_module('prepare_private_import_copies10749')
        tiled_bf16_fp32 = original_module('prepare_private_import_copies11262')

        receipt = linked / 'RESULT.json'
        result = read(receipt)
        program = read(result['candidate_program']['path'])
        required, _ = reuse_private_import_metadata(tiled_bf16.required_copies)(program, result['patches'])
        modules = {row['image']['binary_id']: row for row in program['modules']}
        roots = {binary: read(modules[binary]['metadata']['path'])['programs'][0]
                 for binary in required}
        for original in (tiled_bf16, tiled_bf16_fp32):
            try:
                for binary, ports in required.items():
                    original.prefix(roots[binary], ports)
            except AssertionError as rejection:
                save(self.directory / (stage + Path(original.__file__).stem + '-INAPPLICABLE.json'),
                     dict(original_link=pin(receipt), original_prefix_rejection=repr(rejection)))
            else:
                break
        else:
            return None
        parent = self.directory / (stage + 'private-input-binding.json')
        save(parent, dict(program=result['candidate_program'], gradient_reuse_lowering=pin(receipt)))
        output = self.directory / (stage + 'shared-backward-private-imports')
        self.command(Path(original.__file__).resolve(), '--binding', parent, '--output', output,
                     proof_runner=Path(__file__).with_name('outer_layout_proof.py').resolve())
        return output

    def reuse_repeated_normalization(self, binding, program):
        """Reuse the original caller-role separation and exact-generation linker."""
        census = self.directory / 'normalization-census.json'
        self.command('inspect_native_repeated_reductions10924.py', '--binding', binding,
                     '--output', census)
        pairs = read(census)['pairs']
        same_binary = {row['consumer_binary'] for row in pairs
                       if row['producer_binary'] == row['consumer_binary']}
        # Original10948 only accepts a same-binary normalization with no
        # matmul, opaque Generic, or collective owner in that module.
        normalizations = {'ReductionOp', 'RMSNormOp', 'LayerNormOp'}
        other_math = {'MatmulOp', 'LinearOp', 'GenericOp', 'AllReduceOp'}
        for module in program['modules']:
            if module['image']['binary_id'] not in same_binary:
                continue
            root = read(module['metadata']['path'])['programs'][0]
            kinds = {op['type_type'] for op in root['operations']}
            if kinds & normalizations and not kinds & other_math:
                break
        else:
            return None
        roles = self.directory / 'normalization-roles'
        self.command('prepare_repeated_normalization_roles10948.py', '--census', census,
                     '--output', roles)
        output = self.directory / 'normalization-reuse'
        self.command('prepare_native_private_pure_reuse10918.py', '--census', roles / 'CENSUS.json',
                     '--output', output)
        result = output / 'RESULT.json'
        candidate = read(output / 'PROGRAM.json')
        required_copies = original_module('prepare_private_import_copies10749').required_copies
        copies, checks = required_copies(candidate, read(result)['patches'])
        save(self.directory / 'NORMALIZATION_IMPORT_EFFECTS.json', dict(
            original_link=pin(result), checked_ports=len(checks),
            all_imports_private_and_read_only=bool(copies) and not any(copies.values())))
        if not copies or any(copies.values()):
            return None
        return candidate, result


def original_pass_root():
    import inspect
    original = original_module('inspect_native_repeated_reductions10570')

    return Path(inspect.getfile(original)).resolve(strict=True).parent


def optimize_original_program(program, *, directory, runtime=None, preparation_execution=None,
                              metadata_helper=None, isolated_runtime=True, complete_private_layout=False):
    """Compiler-owned invocation; callers do not choose passes or file paths."""
    source_root = original_pass_root()
    if preparation_execution is not None:
        # Reuse the compiler's already-owned preparation lease/supervisor and
        # private SDK environment. HOST linking must not depend on the user's
        # shell LD_LIBRARY_PATH or import an accelerator client in the parent.
        from types import SimpleNamespace
        from .launch import worker_environment, supervise
        directory = Path(directory)
        directory.mkdir(exist_ok=False)
        save(directory/'INPUT.json', program)
        request = directory/'REQUEST.json'
        execution = preparation_execution
        profile = execution['profile']
        host_replay_guard = dict(timeout_seconds=profile.get('timeout_seconds', 86400),
                                 minimum_host_headroom_gib=profile.get('minimum_host_headroom_gib', 10))
        save(request, dict(program=pin(directory/'INPUT.json'),source_root=str(source_root),
            output=str(directory/'passes'), metadata_helper=metadata_helper, isolated_runtime=isolated_runtime,
            host_replay_guard=host_replay_guard, complete_private_layout=complete_private_layout,
            **({'original_optimizer_resources': pin(source_root / 'PACKAGE_BINDING.json')}
               if (source_root / 'PACKAGE_BINDING.json').is_file() else {})))
        environment = worker_environment(SimpleNamespace(manifest=dict(
            runtime=runtime,status='INTEGRATION_CANDIDATE')), execution['lane'],
            execution['profile'],job=directory)
        environment.pop('LD_PRELOAD',None)
        environment.update(PJRT_DEVICE='CPU',TORCH_DEVICE_BACKEND_AUTOLOAD='0',USE_TORCH_XLA='0')
        code = supervise([sys.executable,'-B','-m','native_engine.optimization',
                          '--request',str(request),'--host-supervised'],environment=environment,
            descriptors=execution['descriptors'],job=directory,lane=execution['lane'],
            profile=execution['profile'])
        if code:
            raise RuntimeError('Original optimization preparation failed; inspect '+str(directory/'runtime.log'))
        result = read(directory/'passes/OUTPUT.json')
        return result
    pipeline = OriginalOptimizationPipeline(source_root=source_root, directory=directory,
                                            metadata_helper=metadata_helper, isolated_runtime=isolated_runtime)
    return pipeline.compose(program, complete_private_layout=complete_private_layout)


def _seal_composition(pipeline, result, *, host_replay_guard=None, preceding=None):
    """Publish the same original pass dependencies for both callers."""
    selection=read(pipeline.directory/'SELECTION.json')
    if host_replay_guard is not None:
        selection['host_replay_guard']=host_replay_guard
    dependencies={}
    if pipeline.package_helpers is not None:
        binding = pipeline.package_helpers.reference
        dependencies[binding['path']] = checked_reference(binding)
    if preceding is not None:
        # Both stages belong to one preparation. Keep the original input as
        # the proof root and seal the actual intermediate artifacts.
        previous = read(checked_reference(preceding)['path'])
        intermediate = (previous['output'], selection['input'])
        for item in (preceding, *previous['implementation_sources'], *intermediate,
                     *(read(checked_reference(row)['path'])['program'] for row in intermediate)):
            value = checked_reference(item)
            dependencies[value['path']] = value
        selection['input'] = previous['input']
        for field in ('selections', 'commands', 'rejected_commands'):
            selection[field] = previous[field] + selection[field]
    for module in tuple(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path is None:continue
        path=Path(path)
        if path.is_file() and (path.resolve().is_relative_to(pipeline.source_root)
                or path.resolve().is_relative_to(Path(__file__).resolve().parent)):
            dependencies[str(path.resolve())]=pin(path.resolve())
    from .adjacent_backward_reuse import PASS_NAME as adjacent_pass
    from .bf16_loss_layout import DIRECT_PASS as tiled_loss_pass, PROOF as tiled_loss_proof, proof_dependencies
    from .direct_bf16_shared_slices import PASS as slice_pass
    from .head_tile_transport import PASS_NAME as head_tile_pass
    from .original_head_loss_compaction import (
        PASS_NAME as head_loss_compaction_pass, POINTWISE_PASS_NAME as head_loss_pointwise_pass,
    )
    from .original_head_loss_owner import PASS_NAME as literal_owner_pass
    from .original_fp32_group_handoff import PASS_NAME as group_pass
    from .original_head_loss_transport import PASS_NAME as head_loss_transport_pass
    from .original_bounded_optimizer import PASS_NAME as optimizer_pass
    from .original_decoder_retention import DIRECT_PASS_NAME as direct_retention_pass, PASS_NAME as retention_pass
    from .original_attention_variants import PASS_NAME as attention_variant_pass, READER_TRANSPORT_PASS
    from .projection_row_schedule import PASS_NAME as projection_pass
    from .source_prefix_initialization import DIRECT_STREAMED_PASS
    from .stochastic_attention import (MASK_PASS, PASS_ORDER, phased_backward_dependencies,
                                       review_dependencies, ordered_stochastic_window)

    for row in selection['selections']:
        mask_geometry = row.get('allocator_geometry_sources', ()) if row['pass_name'] == MASK_PASS else ()
        if row['pass_name'] in PASS_ORDER and (
                'direct_phased_input_completion' in result or ordered_stochastic_window(result) or mask_geometry):
            for item in (*review_dependencies(row['pass_name'], row['result']), *mask_geometry):
                value = checked_reference(item)
                dependencies[value['path']] = value
        if row['pass_name'] == tiled_loss_pass:
            if result[tiled_loss_proof] != checked_reference(row['result']):
                raise ValueError('Direct BF16 tiled loss receipt differs from its linked program')
            for path, digest in proof_dependencies(result).items():
                dependencies[path] = dict(path=path, sha256=digest)
        if row['pass_name'] == 'original_shared_backward_value_reuse' and 'direct_placement_scope' in result:
            review = checked_reference(row['result'])
            record = read(review['path'])
            if record['status'] != 'HOST_SOURCE_PROVEN_PRIVATE_COPIES;DEVICE_UNTESTED':
                raise ValueError('Direct backward reuse lacks original isolated-import proof')
            for item in (review, *(record[key] for key in ('parent', 'producer', 'tool'))):
                value = checked_reference(item)
                dependencies[value['path']] = value
            if 'original_packed_window_transport' in result and 'direct_phased_input_completion' in result:
                scope = phased_backward_dependencies(result, review)
                if scope is None:
                    raise ValueError('Phased composition lost the original retained backward calls')
                for item in scope:
                    dependencies[item['path']] = item
        if row['pass_name'] == 'original_packed_window_before_layout' and 'direct_placement_scope' in result:
            review = checked_reference(row['result'])
            record = read(review['path'])
            if (record['no_numerical_operation_rewrite'] is not True
                    or record['signed_zero_JSON_attributes_preserved'] is not True
                    or not record['changed']):
                raise ValueError('Direct packed window lacks the original movement proof')
            if (('direct_phased_input_completion' in result or ordered_stochastic_window(result))
                    and 'original_packed_window_transport' in result):
                sources = phased_packed_window_sources(record)
            else:
                sources = [record[key] for key in ('parent_run', 'program', 'producer', 'rewriter',
                                                   'rewriter_source', 'existing_window_mechanism')]
            for item in (review, *sources):
                value = checked_reference(item)
                dependencies[value['path']] = value
        if row['pass_name'] == 'original_BF16_attention_output_tiles' and 'direct_placement_scope' in result:
            review = checked_reference(row['result'])
            record = read(review['path'])
            if (record['all_math_kernels_inner_loops_IO_CB_formats_and_capacities_unchanged'] is not True
                    or not record['module_changes']):
                raise ValueError('Direct attention tile schedule lacks the original kernel contract')
            for item in (review, *record['scheduling_dependencies'], *(record[key] for key in (
                    'parent_program', 'candidate_program', 'producer', 'overlay_build'))):
                value = checked_reference(item)
                dependencies[value['path']] = value
        if row['pass_name'] == 'original_outer_layout_generation_reuse' and 'direct_placement_scope' in result:
            review = checked_reference(row['result'])
            record = read(review['path'])
            census = read(checked_reference(record['census'])['path'])
            if (not record['pairs'] or record['positive']['rejected_producer_keys']
                    or not record['negative']['injected'] or not record['negative']['rejected_producer_keys']
                    or record['all_original_arithmetic_descriptors_options_and_kernels_literal'] is not True
                    or record['not_general_alias_permission'] is not True):
                raise ValueError('Direct outer reuse lacks its original complete write proof')
            complete_census = (census['complete_census'],) if 'complete_census' in census else ()
            if 'packed_optimizer_layout_scope' in row:
                from .packed_optimizer_layout import MANIFEST, NONALIAS

                scope = checked_reference(row['packed_optimizer_layout_scope'])
                authority = read(scope['path'])
                bundle = checked_reference(authority[MANIFEST])
                if result.get(NONALIAS) != authority[NONALIAS] or result.get(MANIFEST) != bundle:
                    raise ValueError('Lost direct optimizer physical scope in composed layout link')
                from .packed_optimizer_effects import authority_dependencies

                complete_census += (scope, bundle, *authority_dependencies())
                from tt_finetune.kernels.adamw_descriptor_bundle import load_exact_adamw_descriptor_bundle
                root = Path(bundle['path']).parent
                verified = load_exact_adamw_descriptor_bundle(root)
                complete_census += tuple(pin(root / f'{name}.json') for name in verified.hashes)
            for item in (review, *complete_census, census['producer'],
                         *(record[key] for key in ('parent', 'parent_program', 'candidate_program', 'census', 'producer'))):
                value = checked_reference(item)
                dependencies[value['path']] = value
        if row['pass_name'] in (head_tile_pass, adjacent_pass, literal_owner_pass, group_pass, optimizer_pass,
                               retention_pass, direct_retention_pass, attention_variant_pass, READER_TRANSPORT_PASS,
                               head_loss_transport_pass, head_loss_compaction_pass, head_loss_pointwise_pass,
                               DIRECT_STREAMED_PASS, projection_pass, slice_pass):
            review = row['result']
            for item in [review, *read(review['path'])['implementation_dependencies']]:
                if pin(item['path']) != item:
                    raise ValueError('Original module selection dependency changed')
                dependencies[item['path']] = item
    selection['implementation_sources']=sorted(dependencies.values(),key=lambda item:item['path'])
    (pipeline.directory/'SELECTION.json').write_text(json.dumps(selection,indent=2)+'\n')
    result['original_optimization_composition']=pin(pipeline.directory/'SELECTION.json')
    return result


def _main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--host-supervised', action='store_true')
    options=parser.parse_args()
    request=read(options.request)
    if pin(request['program']['path'])!=request['program']:
        raise ValueError('Original optimization input changed before preparation')
    pipeline=OriginalOptimizationPipeline(source_root=request['source_root'],directory=request['output'],
                                          metadata_helper=request.get('metadata_helper'),
                                          isolated_runtime=request.get('isolated_runtime', True),
                                          supervised=options.host_supervised)
    from .original_optimizer_loader import original_scope

    with original_scope(request.get('original_optimizer_resources')):
        result=pipeline.compose(read(request['program']['path']),
                                host_replay_guard=request.get('host_replay_guard'),
                                complete_private_layout=request.get('complete_private_layout', False))
    save(pipeline.directory/'OUTPUT.json',result)


if __name__=='__main__':
    _main()
